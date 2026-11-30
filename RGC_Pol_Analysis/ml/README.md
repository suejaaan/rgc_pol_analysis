# ml

**Purpose:** train a network that reads P from a raw NMR sweep, on the cc-free MC of `../mc_generation/`, and
validate it on the real lineshape labels of `../label_dataset/`. The models are adapted from the upstream
`ml/` folder (`train_cnn_v2.py`, `pol_cnn.py`).

## What changed vs upstream

| | Upstream `ml/` | Here |
|---|---|---|
| Data | one parquet file, random train/val/test split | MC shards with a `split` column **by tune segment**; val and test tunes never appear in training |
| Target | P (and Q), from online-cc-scaled MC | P from the cc-free MC |
| Input | raw trace standardized (`train_cnn_v2`) | 2 channels: raw standardized + **wing-subtracted** (cubic background from the wings removed, i.e. the signal shape). `--input raw` reproduces upstream. |
| Output | P (and Q) | **P and σ_P** (log-variance head), Gaussian NLL + L1 loss after an L1 warm-up |
| Models | CNN v2, Inception-ResNet | the same two (`--model cnn` / `inception`); linear output, so negative P works |
| Evaluation | random test split | MC held-out tunes **and** real lineshape labels (`eval_real.py`); bias, rms, pulls, per \|P\| bin and per segment |

## Files

| File | Content |
|---|---|
| `data.py` | read MC shards by split, input preprocessing (`raw`, `wingsub`, `both`) |
| `models.py` | `PolarizationCNN` (from `train_cnn_v2.py`), `InceptionResNet` (from `pol_cnn.py`), both with P and log σ² heads |
| `train.py` | training: AdamW, cosine warm restarts, early stopping on val MAE, checkpoint/resume, bf16 on CUDA |
| `evaluate.py` | metrics and plots (pred vs true, bias/rms vs \|P\|, pull distribution, loss curves) |
| `eval_real.py` | `export`: real label sweeps → `data_real/real_labels.parquet` (once, on the analysis machine). `eval`: run a model on them, per split. |
| `ensemble.py` | ensemble of K networks (different seeds) + calibration of σ_P on the val-tune MC; writes `Models/<name>/calibration.yaml` |
| `run_desktop.sh` | example runs for the GPU desktop (main model + learning curve) |

**Real-data test:** the 478 labels carry the same tune split as the MC.
- **Test tunes (96, 118, 119): 89 labels.** Never seen in any form during training, so this is the real-data test.
- **Val tunes (105, 135): 72 labels.**
- **Train tunes: 317 labels.** These share circuit and noise with the training MC, but the sweeps themselves were never used.

## Run

```bash
# environment: python with torch, pandas, pyarrow, numpy, matplotlib, pyyaml
cd RGC_Pol_Analysis/ml
python train.py --data ../mc_generation/mc_data/mc1m --version cnn_both_1m_v2       # main run
python eval_real.py eval --version cnn_both_1m_v2                                  # real labels
python train.py --data ../mc_generation/mc_data/test10k --version smoke --epochs 2 --device cpu   # quick check
```

Options: `--model cnn|inception`, `--input both|raw|wingsub`, `--max-train N` (learning curve), `--epochs`,
`--batch-size`, `--lr`, `--patience`, `--device auto|cuda|mps|cpu`.

Outputs:
- `Models/<version>/`: `best_model.pth`, `checkpoint.pth` (resume), `config.yaml`.
- `Model_Performance/<version>/`:
  - `loss.csv`, `loss.png`;
  - `mc_val`, `mc_test`, `real_test`, `real_val`, `real_train`, each as `.png`, `_metrics.yaml` and `_predictions.csv`.

**Data on the desktop:** copy `../mc_generation/mc_data/mc1m/` (~2.9 GB) and `data_real/` (~2 MB). Both are
gitignored, because they contain real CLAS data (noise and sweeps). You can also regenerate the MC there with
`python stage5_generate.py 1000000 mc1m`, which needs `mc_generation/library/param_library.npz` (15 MB, also
gitignored).

**Mac note:** with the PyTorch 2.6 nightly in `torch_env`, the first validation pass on MPS can blow up
(a BatchNorm glitch). Training itself recovers, but use `--device cpu` for smoke tests on the Mac. CUDA is not affected.

## Results: `cnn_both_1m_v2` (current MC: 478 labels, zero-sum template; Mac M4 Max GPU, 800k train sweeps, 11 min, early stop at epoch 20, best epoch 8)

| Test | n | Bias | rms | Notes |
|---|---|---|---|---|
| MC val (unseen tunes 105, 135) | 100k | +0.0019 | 0.0101 | \|P\| ≥ 0.3: rms 0.0062; pull rms 0.89 |
| MC test (unseen tunes 96, 118, 119) | 100k | −0.0046 | 0.0103 | \|P\| ≥ 0.3: bias −0.0038, rms 0.0075; pull rms 1.54 |
| **Real labels, test tunes** | 89 | **−0.0023** | **0.0043** | pull rms 0.42 |
| Real labels, val tunes | 72 | −0.0004 | 0.0052 | |
| Real labels, train tunes | 317 | +0.0031 | 0.0054 | |

**Comparison with the previous model `cnn_both_1m`** (trained on the MC before the two fixes), both evaluated on the same 478 labels:

| Real labels | `cnn_both_1m` bias / rms | `cnn_both_1m_v2` bias / rms |
|---|---|---|
| test tunes (89) | +0.0021 / 0.0049 | −0.0023 / 0.0043 |
| val tunes (72) | −0.0018 / 0.0057 | −0.0004 / 0.0052 |
| train tunes (317) | +0.0028 / 0.0041 | +0.0031 / 0.0054 |

The data fixes (transient cut, zero-sum template: effects of ~0.3 % of P) are below the network's precision and well
below its run-to-run noise: the val MAE jumps between 0.009 and 0.035 from epoch to epoch in both runs. The two
models are equivalent; the next gain has to come from training stability.

- **What the real-data agreement means:** the network reproduces the lineshape-fit labels on unseen real tunes to ~0.005 in P (~1.3 % at P = 0.35), in milliseconds instead of minutes per event. The labels' own error (3.6 %, Stage 3) is not included in this comparison: the network learned the same physics model as the labels, so their shared model systematics still apply to its output.
- **Tune gap:** train MAE 0.003–0.004 vs val 0.006–0.009. The network is better on tunes it has seen, which is the expected limit from 16 training tunes.
- **σ_P is not calibrated.** Pull rms 1.5 on unseen MC tunes (3.1 in the previous run), 0.3–0.4 against the real labels: it changes from run to run, so it needs a calibration on the val tunes, or an ensemble.
- **Training is unstable.** Val MAE and the val NLL loss jump by large factors between epochs. Lower lr, longer cosine cycles, a smaller NLL weight or a fixed σ head during warm-up should help.

## Ensemble and σ_P calibration: `ens5_v2` (`ensemble.py`)

**Training fix first.** During the 3 L1 warm-up epochs the σ head is untrained, but the best model could still be
picked from them: seeds 1 and 3 saved a warm-up epoch (σ ≈ 1, useless). Now only epochs with the NLL term can be
saved and count for early stopping (`train.py`). Seeds 1 and 3 were retrained.

**Ensemble:** 5 networks, identical except the random seed (`cnn_both_1m_v2`, `_s1` … `_s4`).
P = mean of the 5; σ² = mean of their σ² + variance of their P (networks disagree more on unfamiliar sweeps).

**Calibration, on the val-tune MC only** (tunes 105, 135):
1. **Scale per predicted |P|:** 1.40 (|P| < 0.15), 1.17, 0.95, 0.79, 0.83 (|P| > 0.55), so the pull rms is 1.
2. **Tune term σ_tune = 0.0027:** on an unseen tune most of the error is a shift common to the whole tune (MC: val
   +0.002 / −0.003, test −0.002 / −0.008 / −0.006). Within a tune the scaled σ is right (pull rms 0.77–0.86 after
   removing each tune's mean shift). Final σ = √((scale·σ)² + σ_tune²).

| | Single model rms | Ensemble bias / rms | Pull rms: raw → final | Within 1σ / 2σ (ideal 0.68 / 0.95) |
|---|---|---|---|---|
| MC val (calibration set) | 0.0101 | −0.0004 / 0.0087 | 1.02 → 0.92 | 0.68 / 0.99 |
| **MC test (unseen)** | 0.0103 | −0.0048 / **0.0090** | 1.35 → **1.21** | 0.62 / 0.89 |
| **Real test (89)** | 0.0043 | −0.0024 / **0.0037** | 0.75 → **0.71** (0.57 with label fit error) | 0.82 / 1.00 |
| Real val (72) | 0.0052 | −0.0012 / 0.0045 | 0.74 → 0.71 | 0.76 / 1.00 |
| Real train (317) | 0.0054 | +0.0005 / 0.0032 | 0.57 → 0.57 | 0.91 / 1.00 |

- **Accuracy:** the ensemble is better than any single network everywhere (real test 0.0043 → 0.0037).
- **σ on unseen MC tunes is still ~20 % small:** the tune shifts of the test tunes 118/119 (−0.006…−0.008) are
  larger than those of the two val tunes (σ_tune from only 2 tunes). A better σ_tune needs more held-out tunes:
  rotate the split (k-fold over tune groups).
- **σ on the real labels is conservative** (pull 0.6–0.7, σ ≈ 0.006 vs actual 0.004): safe to use, slightly too large.
- **Final uncertainty of a network P on real data:** σ_P (calibrated) ⊕ the labels' model uncertainty (3.6 %, shared
  by the MC and so not in σ_P).

Outputs: `Models/ens5_v2/calibration.yaml`; `Model_Performance/ens5_v2/`: `ensemble_metrics.yaml`,
`ensemble_calibration.png` (scale vs |P|, pulls on unseen data, σ vs actual error), predictions per data set.

```bash
python ensemble.py --name ens5_v2 --members cnn_both_1m_v2 cnn_both_1m_v2_s1 cnn_both_1m_v2_s2 cnn_both_1m_v2_s3 cnn_both_1m_v2_s4
```

## Smoke test (Mac, CPU, 8k MC sweeps, 3 epochs)
- The pipeline runs end to end.
- MC val MAE: 0.030.
- Real test tunes, 2 epochs: bias −0.004, rms 0.015.

These numbers only show that the plumbing works. They are not results.
