"""Ensemble of networks + calibration of sigma_P (Stage 7b).

Ensemble: K networks that differ only in their random seed, run on the same sweep.
  P       = mean of the K predictions
  sigma^2 = mean of the K predicted sigma^2  (what each network sees in the sweep: noise, signal size)
          + variance of the K predictions    (disagreement between networks: grows on unfamiliar sweeps)
Calibration, on the val-tune MC only (never used for training weights):
  1. scale: one factor per predicted-|P| bin makes the pull rms = 1, pull = (P - P_true) / sigma
  2. tune term: on a tune the networks have never seen, the error is mostly a shift common to the whole tune
     (MC: 0.002-0.008), which a per-sweep sigma cannot know. sigma_tune = rms of the per-tune mean error over the
     val tunes; final sigma = sqrt((scale x sigma)^2 + sigma_tune^2).
Checked on data the calibration never saw: the test-tune MC and the real lineshape labels.

Real labels: the network and the label share the physics model (the MC was built with it), so the labels' model
and circuit systematics cancel in network - label. The pull against a label uses sigma_net (+) the label's own
fit error (err_fit, its statistical part).

Usage: python ensemble.py --name ens5 --members cnn_both_1m_v2 cnn_both_1m_v2_s1 ... [--data ../mc_generation/mc_data/mc1m]
Outputs: Models/<name>/calibration.yaml; Model_Performance/<name>/: ensemble_metrics.yaml, ensemble_calibration.png,
         predictions per data set (csv)
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

import data as D

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
REAL = HERE / "data_real" / "real_labels.parquet"
CAL_BINS = [0.0, 0.15, 0.25, 0.40, 0.55, 0.70]


def load_member(version, dev):
    import torch
    from models import build_model
    cfg = yaml.safe_load((HERE / "Models" / version / "config.yaml").read_text())
    m = build_model(cfg["model"], cfg["in_channels"]).to(dev)
    m.load_state_dict(torch.load(HERE / "Models" / version / "best_model.pth", map_location=dev, weights_only=True))
    return m, cfg["input"]


def run_members(members, X_raw, freq, dev):
    from train import predict
    P, S2 = [], []
    for v in members:
        m, mode = load_member(v, dev)
        p, s = predict(m, D.preprocess(X_raw, freq, mode), dev, amp=dev.type == "cuda")
        P.append(p)
        S2.append(s**2)
    return np.array(P), np.array(S2)


def combine(P, S2):
    alea, epi = S2.mean(0), P.var(0, ddof=1) if len(P) > 1 else np.zeros(P.shape[1])
    return P.mean(0), np.sqrt(alea + epi), np.sqrt(alea), np.sqrt(epi)


def fit_calibration(p, sigma, y):
    """Scale per predicted-|P| bin so that the pull rms is 1."""
    a, scales, centres = np.abs(p), [], []
    for lo, hi in zip(CAL_BINS[:-1], CAL_BINS[1:]):
        m = (a >= lo) & (a < hi)
        scales.append(float(np.sqrt(np.mean(((p[m] - y[m]) / sigma[m]) ** 2))))
        centres.append(0.5 * (lo + hi))
    return centres, scales


def apply_calibration(p, sigma, centres, scales):
    return sigma * np.interp(np.abs(p), centres, scales)


def stats(p, y, s):
    pull = (p - y) / s
    return {"n": int(len(y)), "bias": float(np.mean(p - y)), "rms": float(np.sqrt(np.mean((p - y) ** 2))),
            "pull_rms": float(np.sqrt(np.mean(pull**2))), "within_1sigma": float(np.mean(np.abs(pull) < 1)),
            "within_2sigma": float(np.mean(np.abs(pull) < 2)), "sigma_median": float(np.median(s))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--members", nargs="+", required=True)
    ap.add_argument("--data", default=str(ROOT / "mc_generation/mc_data/mc1m"))
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()
    from train import device_auto
    dev = device_auto(a.device)
    out, mdir = HERE / "Model_Performance" / a.name, HERE / "Models" / a.name
    out.mkdir(parents=True, exist_ok=True)
    mdir.mkdir(parents=True, exist_ok=True)
    freq = np.load(Path(a.data) / "freq.npy")

    sets = {}
    for split in ("val", "test"):
        X, meta = D.read_split(a.data, split)
        P, S2 = run_members(a.members, X, freq, dev)
        sets[f"mc_{split}"] = (P, S2, meta["P"].to_numpy(), None, meta)
        print(f"mc_{split}: {len(X)} sweeps", flush=True)
    real = pd.read_parquet(REAL)
    lab = pd.read_csv(ROOT / "label_dataset/results/stage3/labels_final.csv", usecols=["time", "err_fit"])
    real = real.merge(lab, on="time", how="left")
    Xr = real[[str(i) for i in range(D.N_BINS)]].to_numpy(np.float32)
    Pr, S2r = run_members(a.members, Xr, freq, dev)
    for split in ("test", "val", "train"):
        m = (real["split"] == split).to_numpy()
        sets[f"real_{split}"] = (Pr[:, m], S2r[:, m], real["P"].to_numpy()[m], real["err_fit"].to_numpy()[m],
                                 real[m].reset_index(drop=True))

    # calibration on the val-tune MC
    p, s, _, _ = combine(*sets["mc_val"][:2])
    centres, scales = fit_calibration(p, s, sets["mc_val"][2])
    seg_val = sets["mc_val"][4]["segment"].to_numpy()
    tune_bias = {int(t): float(np.mean((p - sets["mc_val"][2])[seg_val == t])) for t in np.unique(seg_val)}
    sigma_tune = float(np.sqrt(np.mean(np.square(list(tune_bias.values())))))
    cal = {"members": a.members, "bins_absP_predicted": CAL_BINS, "bin_centres": centres, "scales": scales,
           "sigma_tune": sigma_tune, "val_tune_bias": tune_bias, "fitted_on": "mc_val (tunes 105, 135)",
           "sigma": "sqrt((sqrt(mean member sigma^2 + variance of member P) x scale(|P|))^2 + sigma_tune^2)"}
    (mdir / "calibration.yaml").write_text(yaml.safe_dump(cal, sort_keys=False))

    res = {"sigma_tune": sigma_tune, "calibration_scales": dict(zip([f"{lo:.2f}-{hi:.2f}" for lo, hi in zip(CAL_BINS[:-1], CAL_BINS[1:])],
                                          [round(x, 3) for x in scales]))}
    rows = []
    for name, (P, S2, y, lerr, meta) in sets.items():
        p, s, sa, se = combine(P, S2)
        sw = apply_calibration(p, s, centres, scales)          # within-tune (scaled)
        sc = np.sqrt(sw**2 + sigma_tune**2)                    # + tune term
        single = stats(P[0], y, np.sqrt(S2[0]))
        r = {"single_model": single, "ensemble_raw_sigma": stats(p, y, s), "ensemble_scaled_only": stats(p, y, sw),
             "ensemble_calibrated": stats(p, y, sc),
             "sigma_parts_median": {"within_network": float(np.median(sa)), "between_networks": float(np.median(se))}}
        if lerr is not None:
            r["ensemble_calibrated_plus_label_fit_error"] = stats(p, y, np.sqrt(sc**2 + lerr**2))
        res[name] = r
        rows.append((name, p, y, sc, lerr))
        d = pd.DataFrame({"P": y, "P_pred": p, "sigma_pred": sc, "sigma_raw": s, "sigma_within": sa, "sigma_between": se})
        if "segment" in meta:
            d["segment"] = meta["segment"].to_numpy()
        if lerr is not None:
            d["label_err_fit"] = lerr
        d.to_csv(out / f"{name}_predictions.csv", index=False)
        print(f"{name:10s} single: rms {single['rms']:.4f} pull {single['pull_rms']:.2f} | ensemble: bias {r['ensemble_calibrated']['bias']:+.4f} "
              f"rms {r['ensemble_calibrated']['rms']:.4f} | pull raw {r['ensemble_raw_sigma']['pull_rms']:.2f}, scaled "
              f"{r['ensemble_scaled_only']['pull_rms']:.2f}, + tune term "
              f"{r['ensemble_calibrated']['pull_rms']:.2f}, within 1/2 sigma {r['ensemble_calibrated']['within_1sigma']:.2f}/"
              f"{r['ensemble_calibrated']['within_2sigma']:.2f}"
              + (f" | with label fit err: pull {r['ensemble_calibrated_plus_label_fit_error']['pull_rms']:.2f}" if lerr is not None else ""),
              flush=True)
    (out / "ensemble_metrics.yaml").write_text(yaml.safe_dump(res, sort_keys=False))

    # plot: calibration factor, pull distributions, sigma vs |P|
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    ax[0].plot(centres, scales, "o-", lw=2)
    ax[0].axhline(1, color="k", lw=0.8)
    ax[0].set_xlabel("predicted |P|")
    ax[0].set_ylabel("sigma scale factor")
    ax[0].set_title("Calibration (val-tune MC): pull rms -> 1")
    ax[0].grid(alpha=0.3)
    xs = np.linspace(-5, 5, 201)
    for name, p, y, sc, lerr in rows:
        if name in ("mc_test", "real_test", "real_val"):
            s_use = np.sqrt(sc**2 + lerr**2) if lerr is not None else sc
            ax[1].hist(np.clip((p - y) / s_use, -5, 5), bins=40, range=(-5, 5), density=True, histtype="step", lw=2,
                       label=f"{name} (rms {np.sqrt(np.mean(((p - y) / s_use) ** 2)):.2f})")
    ax[1].plot(xs, np.exp(-xs**2 / 2) / np.sqrt(2 * np.pi), "k--", lw=1, label="unit Gaussian")
    ax[1].set_xlabel("pull = (P_pred − P) / sigma")
    ax[1].set_title("Pulls on data the calibration never saw")
    ax[1].legend(fontsize=9)
    ax[1].grid(alpha=0.3)
    name, p, y, sc, _ = next(r for r in rows if r[0] == "mc_test")
    b = np.digitize(np.abs(y), CAL_BINS) - 1
    cen = [0.5 * (lo + hi) for lo, hi in zip(CAL_BINS[:-1], CAL_BINS[1:])]
    ax[2].plot(cen, [np.sqrt(np.mean((p - y)[b == i] ** 2)) for i in range(len(cen))], "s-", lw=2, label="actual rms error")
    ax[2].plot(cen, [np.sqrt(np.mean(sc[b == i] ** 2)) for i in range(len(cen))], "o--", lw=2, label="calibrated sigma (rms)")
    ax[2].set_xlabel("|P| (MC test tunes)")
    ax[2].set_ylabel("P error")
    ax[2].set_title("Test-tune MC: predicted sigma vs actual error")
    ax[2].legend()
    ax[2].grid(alpha=0.3)
    fig.suptitle(f"{a.name}: {len(a.members)}-network ensemble", weight="bold")
    fig.tight_layout()
    fig.savefig(out / "ensemble_calibration.png", dpi=140)
    print(f"wrote {mdir / 'calibration.yaml'}, {out}")


if __name__ == "__main__":
    main()
