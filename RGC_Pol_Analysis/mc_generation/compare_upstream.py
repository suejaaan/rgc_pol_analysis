"""Real-vs-MC realism test: upstream RGC generator vs ours, on the same real events.

Events: the upstream templates themselves (data_creation/fitting/dulya_fits_highest.yaml, the strongest +/- Polarize
event of every data-d file), restricted to events whose raw sweep is in our candidate list.

  upstream twin  data_creation/signal_generator_rgc.py exactly: DulyaFit (fitted P, online cc, 2 Gaussians,
                 powder average) x QmeterGain(xi) + Baseline(the file's baseline fit) + white noise 2.7e-5 V
  our twin       only for events in our tune segments: the event fitted with its segment's shared circuit
                 (label_dataset/stage2_full.fit_event), then mc_generation make_sweep() from that fit +
                 draw_noise() of the segment (its own noise sample excluded)
Both are compared with the real raw sweep using the model-free features of stage5_check.py and a 5-fold
cross-validated logistic-regression classifier (AUC 0.5 = indistinguishable, 1 = always recognisable).

Output: plots/compare_upstream.png, mc_data/compare_upstream.yaml
"""
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DC = ROOT.parent / "data_creation"
sys.path.insert(0, str(DC))
sys.path.insert(0, str(ROOT / "label_dataset"))
import rgc_ranges as RR  # noqa: E402
from signal_generator_rgc import RGCSignalGenerator  # noqa: E402
import segment_fit as SF  # noqa: E402
import stage2_full as S2F  # noqa: E402
import stage5_check as C  # noqa: E402
import stage5_generate as G  # noqa: E402

SEED = 11


def read_event(fname, idx):
    with open(DC / "data-d" / fname) as fh:
        recs = [json.loads(l) for l in fh if l.strip()]
    return recs[idx]


def our_fit(job):
    S2F.NPZ = HERE / "mc_data" / "npz_compare"
    return S2F.fit_event(job)


def main():
    (HERE / "mc_data" / "npz_compare").mkdir(parents=True, exist_ok=True)
    dul = yaml.safe_load((DC / "fitting/dulya_fits_highest.yaml").read_text())
    base = yaml.safe_load((DC / "fitting/baseline_fits_data_d.yaml").read_text())
    ev = pd.read_csv(ROOT / "label_dataset/results/events.csv")
    cand = ev[ev["candidate"]].set_index(["file", "index"])
    gen = RGCSignalGenerator(add_noise=True, noise_level=2.7e-5, seed=SEED, output_dir=str(HERE / "mc_data" / "upstream_tmp"))
    rows = []
    for fname, blk in dul.items():
        if not isinstance(blk, dict) or fname not in base:
            continue
        bpar = RR._baseline_event_to_params(next(iter(base[fname]["events"].values())))
        for eid, e in (blk.get("events") or {}).items():
            d = read_event(fname, int(eid))
            if abs(float(d.get("pol", np.nan)) - float(e["pol_true"])) > 1e-6:
                continue  # index mismatch: skip
            params = RR._dulya_event_to_params(e) | bpar
            params["Q"] = 2 - np.sqrt(4 - 3 * params["P"] ** 2)
            up = gen.generate_one(params)["signal"]
            key = (fname, int(eid))
            rows.append({"file": fname, "index": int(eid), "raw": np.asarray(d["phase"]), "f": np.asarray(d["freq_list"]),
                         "up": up, "P_up": params["P"], "pol_online": float(d["pol"]),
                         "segment": int(cand.loc[key, "segment"]) if key in cand.index else -1})
    print(f"{len(rows)} upstream template events with matching raw sweeps", flush=True)

    # our twins: events in our segments, fitted with the segment's shared circuit
    L = G.load_library()
    segs = {s["segment"]: s["solutions"][0] for s in yaml.safe_load((ROOT / "label_dataset/results/stage2/segments.yaml").read_text())}
    for s in yaml.safe_load((HERE / "library/segments_extra.yaml").read_text()):
        if s["segment"] in L["noise_pool_seg"]:
            segs[s["segment"]] = s["solutions"][0]
    jobs, which = [], []
    for i, r in enumerate(rows):
        s = r["segment"]
        if s in segs and s in L["noise_pool_seg"]:
            b = segs[s]
            sh = np.array([b["shared"][SF.M.CIRCUIT_NAMES[k]] for k in SF.SHARED_C] + [b["shared"]["sigma_kHz"] / 1e3])
            e = min(b["events"], key=lambda q: abs(np.datetime64(q["time"]) - np.datetime64(cand.loc[(r["file"], r["index"]), "time"])))
            ev_row = cand.loc[(r["file"], r["index"])].to_dict() | {"file": r["file"], "index": r["index"], "plateau": -1}
            scale = ev_row["area_online"] / e["area_online"] if abs(e["area_online"]) > 1e-9 else 1.0
            jobs.append((ev_row, sh, [np.array([e["U"], e["phi_deg"], e["DC_offset"], e["A"] * scale, e["P"], e["f0"], max(e["g"], 0.002)])]))
            which.append(i)
    print(f"fitting {len(jobs)} of them with our segment circuits", flush=True)
    with Pool(SF.N_WORKERS) as pool:
        fits = pool.map(our_fit, jobs, chunksize=1)
    rng = np.random.default_rng(SEED)
    for i, ft, job in zip(which, fits, jobs):
        r = rows[i]
        sh = job[1]
        c = np.empty(9)
        c[SF.SHARED_C] = sh[:6]
        c[SF.OWN_C] = [ft["U"], ft["phi_deg"], ft["DC_offset"]]
        k = ft["A"] * (SF.M.p_to_r(ft["P"]) + 1) / ft["P"]
        clean, *_ = G.make_sweep(r["f"], c, ft["P"], ft["f0"], ft["g"], sh[6], k, L["template_x"], L["template"])
        r["ours"] = clean + G.draw_noise(rng, L, r["segment"])[0]
        r["P_ours"] = ft["P"]

    out = {}
    feats = {}
    for name in ("up", "ours"):
        sub = [r for r in rows if name in r]
        R = pd.DataFrame([C.features(r["f"], r["raw"])[0] for r in sub])
        T = pd.DataFrame([C.features(r["f"], r[name])[0] for r in sub])
        X = np.vstack([R[C.FEATS], T[C.FEATS]])
        y = np.r_[np.ones(len(R)), np.zeros(len(T))]
        auc = C.logreg_auc(X, y)[0]
        single = {k: round(float(C.logreg_auc(X[:, [j]], y)[0]), 3) for j, k in enumerate(C.FEATS)}
        rms = [np.sqrt(np.mean((r["raw"] - r[name]) ** 2)) * 1e6 for r in sub]
        out[name] = {"n": len(sub), "auc_all_features": round(float(auc), 3), "auc_single": single,
                     "rms_real_minus_twin_uV_median": round(float(np.median(rms)), 1),
                     "feature_median_real_vs_twin": {k: [float(R[k].median()), float(T[k].median())] for k in C.FEATS}}
        feats[name] = (R, T)
    # same-event comparison for the events that have both twins
    both = [r for r in rows if "ours" in r]
    R = pd.DataFrame([C.features(r["f"], r["raw"])[0] for r in both])
    for name in ("up", "ours"):
        T = pd.DataFrame([C.features(r["f"], r[name])[0] for r in both])
        X = np.vstack([R[C.FEATS], T[C.FEATS]])
        y = np.r_[np.ones(len(R)), np.zeros(len(T))]
        out[f"{name}_same_events"] = {"n": len(both), "auc_all_features": round(float(C.logreg_auc(X, y)[0]), 3)}
    out["P_upstream_minus_online_median_abs"] = float(np.median([abs(r["P_up"] - r["pol_online"]) for r in rows]))
    out["n_upstream_templates_absP_gt_0.55"] = int(sum(abs(r["P_up"]) > 0.55 for r in rows))
    ex_rows = [both[0], both[len(both) // 2], both[-1]]
    np.savez(HERE / "mc_data" / "compare_upstream_examples.npz",
             f=np.array([r["f"] for r in ex_rows]), raw=np.array([r["raw"] for r in ex_rows]),
             up=np.array([r["up"] for r in ex_rows]), ours=np.array([r["ours"] for r in ex_rows]),
             pol_online=np.array([r["pol_online"] for r in ex_rows]), P_ours=np.array([r["P_ours"] for r in ex_rows]),
             label=np.array([f"{r['file'][:16]} #{r['index']}" for r in ex_rows]))
    (HERE / "mc_data" / "compare_upstream.yaml").write_text(yaml.safe_dump(out, sort_keys=False))
    print(yaml.safe_dump({k: (v if not isinstance(v, dict) else {kk: vv for kk, vv in v.items() if kk != "feature_median_real_vs_twin"}) for k, v in out.items()}, sort_keys=False))

    # ---- plot ----
    fig = plt.figure(figsize=(20, 10.5))
    gs = fig.add_gridspec(2, 4)
    ex = [both[0], both[len(both) // 2], both[-1]]
    for j, r in enumerate(ex):
        a = fig.add_subplot(gs[0, j])
        x = (r["f"] - 32.685) * 1e3
        for key, col, lab in (("raw", "k", "real"), ("up", "tab:orange", "upstream MC"), ("ours", "tab:blue", "our MC")):
            sub = C.features(r["f"], r[key])[1]
            a.plot(x, sub * 1e3, color=col, lw=1.3 if key == "raw" else 1.0, alpha=0.9, label=lab)
        a.set_xlim(-400, 400)
        a.set_title(f"{r['file'][:16]} #{r['index']}  P_online {r['pol_online']:+.2f}", fontsize=10)
        a.set_xlabel("f − 32.685 MHz [kHz]")
        a.set_ylabel("raw − cubic on wings [mV]")
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    a = fig.add_subplot(gs[0, 3])
    names = ["all"] + C.FEATS
    xs = np.arange(len(names))
    a.bar(xs - 0.2, [out["up"]["auc_all_features"]] + [out["up"]["auc_single"][k] for k in C.FEATS], 0.4,
          color="tab:orange", label=f"upstream (n={out['up']['n']})")
    a.bar(xs + 0.2, [out["ours"]["auc_all_features"]] + [out["ours"]["auc_single"][k] for k in C.FEATS], 0.4,
          color="tab:blue", label=f"ours (n={out['ours']['n']})")
    a.axhline(0.5, color="k", ls="--", lw=1)
    a.set_xticks(xs)
    a.set_xticklabels(names, rotation=50, fontsize=8)
    a.set_ylim(0, 1.05)
    a.set_ylabel("real-vs-MC classifier AUC (0.5 = indistinguishable)")
    a.set_title("Classifier AUC: all features and each single feature", fontsize=10)
    a.legend(fontsize=8)
    a.grid(alpha=0.3, axis="y")
    for j, k in enumerate(["wing_rms", "wing_ac1", "horn_ratio", "bg_c2"]):
        a = fig.add_subplot(gs[1, j])
        Ru, Tu = feats["up"]
        Ro, To = feats["ours"]
        v = np.r_[Ru[k], Tu[k], To[k]]
        bins = np.linspace(np.quantile(v, 0.01), np.quantile(v, 0.99), 40)
        a.hist(Ru[k], bins=bins, histtype="step", lw=2, color="k", density=True, label="real")
        a.hist(Tu[k], bins=bins, histtype="step", lw=1.5, color="tab:orange", density=True, label="upstream MC")
        a.hist(To[k], bins=bins, histtype="step", lw=1.5, color="tab:blue", density=True, label="our MC")
        a.set_title(k, fontsize=10)
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    fig.suptitle(f"Real vs MC on the same real events — classifier AUC: upstream {out['up']['auc_all_features']:.2f}, "
                 f"ours {out['ours']['auc_all_features']:.2f} (0.5 = indistinguishable)", weight="bold")
    fig.tight_layout()
    fig.savefig(HERE / "plots" / "compare_upstream.png", dpi=130)
    print(f"wrote {HERE / 'plots' / 'compare_upstream.png'}")


if __name__ == "__main__":
    main()
