"""Train a polarization network on the RGC MC (mc_generation/stage5_generate.py). Adapted from ml/train_cnn_v2.py.

- splits from the dataset's `split` column (by tune segment): val for early stopping / model choice, test =
  held-out tunes, evaluated once at the end
- target P (vector polarization), output P and log sigma_P^2; loss L1 for the first WARMUP epochs, then
  Gaussian NLL + L1 (keeps the mean sharp while the uncertainty is learned)
- AdamW, cosine warm restarts (as v2), early stopping on val MAE; checkpoint + resume as upstream
- bf16 autocast on CUDA (RTX 5080), plain fp32 on MPS / CPU

v2 options (2026-11-30), all OFF by default so the original recipe and old runs stay reproducible. Motivation, from
the cnn_both_1m log: (1) the warm restart at epoch 10 threw the lr from 8e-6 back to 3e-4 and undid the progress,
and early stopping (patience 12) ended the run before the next low-lr phase; (2) switching on the NLL at the end of
warm-up pushed train MAE from 0.005 to 0.018, because the NLL gradient also moves P; (3) val MAE jumps around from
epoch to epoch (only 2 val tunes).
  --sched cosine     linear lr warm-up over --lr-warmup epochs, then ONE cosine decay to --lr-min over all epochs,
                     stepped every batch (no restarts). Default 'restarts' = original CosineAnnealingWarmRestarts.
  --nll-detach       the NLL term sees p.detach(): it trains only the sigma head, the L1 term alone trains P. Removes
                     the MAE jump when the NLL switches on. Default off = original NLL + L1 on both heads.
                     !! TESTED 2026-11-30, WORSE (cnn_both_300k_smooth: MC test rms 0.034 vs 0.008): the sigma head
                     saturated at LOGVAR_MAX (clamp -> zero gradient), and once sigma got small, its 1/sigma^2 NLL
                     gradient through the shared trunk drowned the L1 signal under grad clipping. In the original
                     loss the NLL is what trains P sharply. Do not use without a soft clamp + beta-NLL weighting.
  --ema DECAY        keep an exponential moving average of the weights (incl. BatchNorm statistics), validate and
                     save the average instead of the raw weights. ~0.999 averages over the last ~1000 batches. 0 = off.
  --dropout P        dropout at the end of the cnn trunk (models.py); with --weight-decay, regularisation against
                     fitting the training tunes. 0 = off.
v2 recipe (no early stop needed, the cosine schedule ends at a low lr by itself). At 300k (cnn_both_300k_cosema) it
trains smoothly (val MAE flat from epoch 16 on, no restart spikes) and ties the original recipe in accuracy:
  python train.py --data ../mc_generation/mc_data/mc1m --version cnn_both_1m_cosema --sched cosine --ema 0.999 \
      --epochs 30 --patience 30
  At 800k (cnn_both_1m_cosema, 2026-11-30) val MAE was best at epoch 6 (0.0065) and then rose slowly to 0.0084 while
  train MAE kept falling (overfitting the 16 training tunes); accuracy again a tie with the original recipe. With the
  full 800k, use fewer epochs (~10) so the lr decay ends near the val optimum.

Usage (from RGC_Pol_Analysis/ml):
  python train.py --data ../mc_generation/mc_data/mc1m --version cnn_both_1m
  python train.py --data ../mc_generation/mc_data/mc1m --version cnn_both_100k --max-train 100000   # learning curve
  python train.py --data ../mc_generation/mc_data/test10k --version smoke --epochs 2                  # quick test
Outputs: Models/<version>/ (best_model.pth, checkpoint.pth, config.yaml),
         Model_Performance/<version>/ (loss.csv, metrics.yaml, test_predictions.csv, plots)
"""
import argparse
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml
from torch.optim.swa_utils import AveragedModel, get_ema_multi_avg_fn
from torch.utils.data import DataLoader, TensorDataset

import data as D
import evaluate as E
from models import build_model

HERE = Path(__file__).resolve().parent


def device_auto(name="auto"):
    if name != "auto":
        return torch.device(name)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def loss_fn(p, logvar, y, nll, nll_detach=False):
    l1 = F.l1_loss(p, y)
    if not nll:
        return l1
    # v2 --nll-detach: the NLL only sees a detached P, so its gradient reaches the sigma head but not the P head
    pm = p.detach() if nll_detach else p
    return 0.5 * (logvar + (y - pm) ** 2 * torch.exp(-logvar)).mean() + l1


def run_epoch(model, loader, device, opt=None, nll=True, amp=False, max_grad_norm=1.0,
              nll_detach=False, step_sched=None, ema=None):
    """step_sched (v2): an lr scheduler stepped after every batch (--sched cosine); ema (v2): AveragedModel updated
    after every optimizer step. Both None = original behaviour."""
    train = opt is not None
    model.train(train)
    tot, mae, n = 0.0, 0.0, 0
    for x, y in loader:
        x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
        with torch.set_grad_enabled(train), torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            p, lv = model(x)
        p, lv = p.float(), lv.float()
        loss = loss_fn(p, lv, y, nll, nll_detach)
        if train and (not torch.isfinite(loss) or loss.item() > 1e3):
            opt.zero_grad(set_to_none=True)   # guard (MPS glitch): skip a blown-up batch instead of stepping
            continue
        if train:
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
            opt.step()
            if step_sched is not None:
                step_sched.step()
            if ema is not None:
                ema.update_parameters(model)
        tot += loss.item() * len(y)
        mae += (p - y).abs().sum().item()
        n += len(y)
    return tot / n, mae / n


@torch.no_grad()
def predict(model, X, device, batch=4096, amp=False):
    model.eval()
    P, S = [], []
    for i in range(0, len(X), batch):
        x = torch.from_numpy(X[i:i + batch]).to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=amp):
            p, lv = model(x)
        P.append(p.float().cpu().numpy())
        S.append(torch.exp(0.5 * lv.float()).cpu().numpy())
    return np.concatenate(P), np.concatenate(S)


def cosine_with_warmup(opt, warmup_steps, total_steps, lr_min_ratio):
    """v2 --sched cosine: lr factor rises linearly 0 -> 1 over warmup_steps, then follows one cosine 1 -> lr_min_ratio
    until total_steps. Stepped per batch."""
    def f(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        t = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return lr_min_ratio + (1 - lr_min_ratio) * 0.5 * (1 + math.cos(math.pi * t))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--version", required=True)
    ap.add_argument("--model", default="cnn", choices=["cnn", "inception"])
    ap.add_argument("--input", default="both", choices=["both", "raw", "wingsub"])
    ap.add_argument("--max-train", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--weight-decay", type=float, default=1e-5)
    ap.add_argument("--warmup", type=int, default=3, help="epochs of pure L1 before the NLL term")
    ap.add_argument("--patience", type=int, default=12)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--workers", type=int, default=0)
    ap.add_argument("--seed", type=int, default=42)
    # v2 options (see docstring); defaults reproduce the original recipe
    ap.add_argument("--sched", default="restarts", choices=["restarts", "cosine"],
                    help="restarts = original CosineAnnealingWarmRestarts(T_0=10, T_mult=2); "
                         "cosine = linear warm-up + one cosine decay, stepped per batch")
    ap.add_argument("--lr-warmup", type=float, default=1.0, help="[cosine] lr warm-up length in epochs")
    ap.add_argument("--lr-min", type=float, default=1e-6, help="[cosine] final lr")
    ap.add_argument("--nll-detach", action="store_true", help="NLL trains only the sigma head; P is trained by L1")
    ap.add_argument("--ema", type=float, default=0.0, help="EMA decay of the weights per step (e.g. 0.999); 0 = off")
    ap.add_argument("--dropout", type=float, default=0.0, help="dropout at the end of the cnn trunk; 0 = off")
    a = ap.parse_args()

    random.seed(a.seed)
    np.random.seed(a.seed)
    torch.manual_seed(a.seed)
    dev = device_auto(a.device)
    amp = dev.type == "cuda"
    model_dir, perf_dir = HERE / "Models" / a.version, HERE / "Model_Performance" / a.version
    model_dir.mkdir(parents=True, exist_ok=True)
    perf_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    freq = D.load_freq(a.data)
    Xtr, mtr = D.read_split(a.data, "train", a.max_train, a.seed)
    Xva, mva = D.read_split(a.data, "val")
    Xte, mte = D.read_split(a.data, "test")
    Xtr, Xva, Xte = (D.preprocess(X, freq, a.input) for X in (Xtr, Xva, Xte))
    ytr, yva, yte = (np.array(m["P"], dtype=np.float32) for m in (mtr, mva, mte))   # copy: pandas CoW views are read-only
    print(f"data: train {len(ytr):,}  val {len(yva):,}  test {len(yte):,}  input {a.input} {Xtr.shape[1:]}  "
          f"({time.time() - t0:.0f} s)  device {dev}", flush=True)
    print(f"  train segments {sorted(mtr['segment'].unique())}\n  val {sorted(mva['segment'].unique())}  "
          f"test {sorted(mte['segment'].unique())}", flush=True)

    pin = dev.type == "cuda"
    tl = DataLoader(TensorDataset(torch.from_numpy(Xtr), torch.from_numpy(ytr)), batch_size=a.batch_size,
                    shuffle=True, pin_memory=pin, num_workers=a.workers, drop_last=True)
    vl = DataLoader(TensorDataset(torch.from_numpy(Xva), torch.from_numpy(yva)), batch_size=4096, pin_memory=pin)

    model = build_model(a.model, D.n_channels(a.input), a.dropout).to(dev)
    print(f"model {a.model}: {sum(p.numel() for p in model.parameters()):,} parameters", flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    if a.sched == "cosine":   # v2: per-batch warm-up + single cosine decay
        steps = len(tl)
        sched = cosine_with_warmup(opt, int(a.lr_warmup * steps), a.epochs * steps, a.lr_min / a.lr)
    else:                     # original: per-epoch warm restarts
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(opt, T_0=10, T_mult=2, eta_min=1e-6)
    # v2 --ema: averaged copy of the model; use_buffers=True also averages the BatchNorm running statistics, so the
    # averaged model can be evaluated directly. Its .module has the same state_dict keys as the plain model.
    ema = AveragedModel(model, multi_avg_fn=get_ema_multi_avg_fn(a.ema), use_buffers=True) if a.ema > 0 else None
    cfg = vars(a) | {"in_channels": D.n_channels(a.input), "n_train": int(len(ytr))}
    (model_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))

    ck = model_dir / "checkpoint.pth"
    start, best, bad, hist = 0, float("inf"), 0, []
    if ck.exists():
        c = torch.load(ck, map_location=dev, weights_only=False)
        model.load_state_dict(c["model"])
        opt.load_state_dict(c["opt"])
        sched.load_state_dict(c["sched"])
        if ema is not None and c.get("ema") is not None:
            ema.load_state_dict(c["ema"])
        start, best, bad, hist = c["epoch"], c["best"], c["bad"], c["hist"]
        print(f"resuming at epoch {start}", flush=True)

    for ep in range(start, a.epochs):
        te = time.time()
        nll = ep >= a.warmup
        tr_loss, tr_mae = run_epoch(model, tl, dev, opt, nll, amp, nll_detach=a.nll_detach,
                                    step_sched=sched if a.sched == "cosine" else None, ema=ema)
        # v2: with --ema, validation (and the saved best model) use the averaged weights
        eval_model = ema.module if ema is not None else model
        va_loss, va_mae = run_epoch(eval_model, vl, dev, None, nll, amp, nll_detach=a.nll_detach)
        if a.sched == "restarts":
            sched.step()
        hist.append({"epoch": ep + 1, "train_loss": tr_loss, "val_loss": va_loss, "train_mae": tr_mae,
                     "val_mae": va_mae, "lr": opt.param_groups[0]["lr"], "seconds": time.time() - te})
        # only epochs with the NLL term count: during the L1 warm-up the sigma head is still untrained
        improved = nll and va_mae < best
        if improved:
            best, bad = va_mae, 0
            torch.save(eval_model.state_dict(), model_dir / "best_model.pth")
        elif nll:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "ema": ema.state_dict() if ema is not None else None,
                    "epoch": ep + 1, "best": best, "bad": bad, "hist": hist}, ck)
        print(f"epoch {ep + 1:03d} | train loss {tr_loss:.5f} mae {tr_mae:.4f} | val loss {va_loss:.5f} "
              f"mae {va_mae:.4f}{' *' if improved else ''} | lr {opt.param_groups[0]['lr']:.1e} | "
              f"{time.time() - te:.0f} s", flush=True)
        if bad >= a.patience:
            print(f"early stop: val MAE has not improved for {a.patience} epochs", flush=True)
            break
    pd.DataFrame(hist).to_csv(perf_dir / "loss.csv", index=False)

    best_path = model_dir / "best_model.pth"
    if not best_path.exists():   # run ended inside the L1 warm-up (epochs <= warmup): keep the last weights
        print(f"warning: no NLL epoch ran (epochs {a.epochs} <= warmup {a.warmup}); using last-epoch weights, "
              f"sigma head is untrained", flush=True)
        torch.save((ema.module if ema is not None else model).state_dict(), best_path)
    model.load_state_dict(torch.load(best_path, map_location=dev, weights_only=True))
    for name, X, m in (("val", Xva, mva), ("test", Xte, mte)):
        p, s = predict(model, X, dev, amp=amp)
        E.report(m.assign(P_pred=p, sigma_pred=s), perf_dir, f"mc_{name}", title=f"{a.version}: MC {name} (held-out tunes)")
    E.plot_loss(perf_dir / "loss.csv", perf_dir / "loss.png")
    print(f"done in {(time.time() - t0) / 60:.1f} min -> {model_dir}, {perf_dir}", flush=True)


if __name__ == "__main__":
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    main()
