"""Gallery of real sweeps from held-out tunes: signal + online P, lineshape label P, network P.

Picks events from the real test tunes (never used in training in any form): for each (tune, sign) group the events
closest to the group's 25 % and 75 % |P| quantiles, up to 6 panels.
Signal shown = raw sweep - fitted circuit (what the PSD sees: chi'' part + small chi' admixture), with the fitted model.

Usage: python plot_real_examples.py [--version cnn_both_1m_v2] [--split test]
Output: Model_Performance/<version>/real_examples.png
"""
import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
NPZ = ROOT / "label_dataset/results/stage2/npz_full"


def npz_path(row):
    return NPZ / f"event_{row['file'][:19]}_{int(row['index'])}.npz"


def pick(d, n=6):
    picks = []
    groups = [g for _, g in d.groupby(["segment", np.sign(d["P"])])]
    for q in (0.5, 0.95, 0.05):           # every (tune, sign) group first, then spread in |P|
        for g in groups:
            a = g["P"].abs()
            picks.append(g.loc[(a - a.quantile(q)).abs().idxmin()])
    out = pd.DataFrame(picks).drop_duplicates("time").head(n)
    return out.sort_values(["segment", "P"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="cnn_both_1m_v2")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    perf = HERE / "Model_Performance" / a.version
    pred = pd.read_csv(perf / f"real_{a.split}_predictions.csv")
    lab = pd.read_csv(ROOT / "label_dataset/results/stage3/labels_final.csv",
                      usecols=["time", "file", "index", "err_total", "ref_online_P", "ref_online_cc"])
    d = pred.merge(lab, on="time")
    d = d[[npz_path(r).exists() for _, r in d.iterrows()]]
    sel = pick(d)

    fig, axes = plt.subplots(2, 3, figsize=(16, 8.4), sharex=True)
    for ax, (_, r) in zip(axes.flat, sel.iterrows()):
        z = np.load(npz_path(r))
        f0 =np.sum(z["f"] * np.abs(z["absorb"])) / np.sum(np.abs(z["absorb"]))
        x = (z["f"] - f0) * 1e3
        sig, fit = (z["raw"] - z["background"]) * 1e3, (z["model"] - z["background"]) * 1e3
        ax.plot(x, sig, ".", ms=3, color="0.25", label="real signal (raw − fitted circuit)")
        ax.plot(x, fit, "-", lw=1.6, color="tab:blue", label="lineshape fit")
        ax.axhline(0, color="k", lw=0.5)
        ax.set_xlim(-300, 300)
        ax.set_title(f"tune {int(r['segment'])}   {r['time'][:16]}", fontsize=11)
        txt = (f"online (cc {r['ref_online_cc']:.2f}):  P = {r['ref_online_P']:+.3f}\n"
               f"lineshape label:  P = {r['P']:+.3f} ± {r['err_total']:.3f}\n"
               f"network:  P = {r['P_pred']:+.3f} ± {r['sigma_pred']:.3f}")
        # numbers in the empty corner: top right for P < 0 (positive signal), bottom left for P > 0 (inverted)
        lo, hi = min(sig.min(), fit.min()), max(sig.max(), fit.max())
        pad = 0.35 * (hi - lo)
        if r["P"] < 0:
            ax.set_ylim(lo - 0.05 * (hi - lo), hi + pad)
            ax.text(0.98, 0.97, txt, transform=ax.transAxes, fontsize=9.5, family="monospace", va="top", ha="right",
                    bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.95))
        else:
            ax.set_ylim(lo - pad, hi + 0.05 * (hi - lo))
            ax.text(0.02, 0.03, txt, transform=ax.transAxes, fontsize=9.5, family="monospace", va="bottom", ha="left",
                    bbox=dict(boxstyle="round", fc="white", ec="0.7", alpha=0.95))
        ax.grid(alpha=0.25)
    for ax in axes[1]:
        ax.set_xlabel("f − f₀ [kHz]")
    for ax in axes[:, 0]:
        ax.set_ylabel("signal [mV]")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=10, frameon=False)
    fig.suptitle(f"Real RG-C sweeps from tunes never used in training ({a.version})", weight="bold")
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    out = perf / "real_examples.png"
    fig.savefig(out, dpi=150)
    print(sel[["segment", "time", "ref_online_P", "P", "err_total", "P_pred", "sigma_pred"]].to_string(index=False))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
