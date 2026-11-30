#!/usr/bin/env bash
# v2 recipe test (2026-11-30): same 300k training sweeps as cnn_both_300000 (old recipe), two new variants.
#   smooth      = per-batch cosine lr (no restarts) + NLL trains only sigma + EMA weights
#   smooth_reg  = smooth + weight decay 1e-3 + dropout 0.2 (regularisation against fitting the training tunes)
# Run from RGC_Pol_Analysis/ml in torch_env. ~7 min per model on the RTX 5080.
set -e
DATA=../mc_generation/mc_data/mc1m
V2="--sched cosine --nll-detach --ema 0.999 --warmup 1 --epochs 30 --patience 30"
if [ "$1" != "step2" ]; then
python train.py --data $DATA --version cnn_both_300k_smooth --max-train 300000 $V2
python eval_real.py eval --version cnn_both_300k_smooth
python train.py --data $DATA --version cnn_both_300k_smooth_reg --max-train 300000 $V2 --weight-decay 1e-3 --dropout 0.2
python eval_real.py eval --version cnn_both_300k_smooth_reg
fi

# Result (2026-11-30): both variants above were WORSE than the old recipe; --nll-detach made training unstable (sigma
# head stuck at LOGVAR_MAX, then L1 drowned by the NLL gradient through the shared trunk under grad clipping).
# Isolating run: cosine schedule + EMA only, original NLL + L1 on both heads, original 3-epoch L1 warm-up.
#   bash run_v2_300k.sh step2      (runs only this one)
python train.py --data $DATA --version cnn_both_300k_cosema --max-train 300000 --sched cosine --ema 0.999 --warmup 3 --epochs 30 --patience 30
python eval_real.py eval --version cnn_both_300k_cosema
# Result (2026-11-30): smooth training (val MAE flat at 0.0053-0.0057 from epoch 16 to 30, no spikes); accuracy a tie
# with the old recipe within run-to-run noise (MC test rms 0.0097 vs 0.0083, real test 0.0055 vs 0.0043, real val
# 0.0060 vs 0.0078, real train tunes 0.0041 vs 0.0064); MC test pull 1.40 vs 1.73.
