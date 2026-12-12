#!/usr/bin/env bash
# run.sh — end-to-end driver: splits -> hparam selection -> main experiment.
#
# Usage:
#   ./run.sh                          # defaults below (citeseer, all models)
#   DATASET=cora ./run.sh             # override a single setting
#   MODELS="ours" ./run.sh            # only one model
#   PROP=30-40-30-0 N_FOLDS=5 N_PERMS=20 ./run.sh
#
# Requires: pip install -r requirements.txt
# (PYTHONPATH is set below so `python -m linkpred.*` finds the package.)

set -euo pipefail
cd "$(dirname "$0")"
export PYTHONPATH=.

# ---- config (override via environment) ----
DATASET="${DATASET:-citeseer}"
PROP="${PROP:-30-40-30-0}"        # onlyA-both-onlyX-test percentages
N_FOLDS="${N_FOLDS:-5}"
N_PERMS="${N_PERMS:-20}"
MODELS="${MODELS:-ours vgnae}"    # space-separated; add baselines here
NETWORK_CSV="${NETWORK_CSV:-data/raw/network_${DATASET}.csv}"

# split the percentage string for make_cvsplits (a b c d)
IFS='-' read -r PA PB PX PT <<< "$PROP"

echo "=================================================="
echo " dataset=$DATASET  prop=$PROP  folds=$N_FOLDS  perms=$N_PERMS"
echo " models: $MODELS"
echo "=================================================="

# ---- 1. CV splits (once per dataset x prop) ----
SPLIT_FILE="processed/cvsplits_${DATASET}_${N_FOLDS}folds_prop${PROP}.txt"
if [[ -f "$SPLIT_FILE" ]]; then
  echo "[1/3] splits exist: $SPLIT_FILE (skipping)"
else
  echo "[1/3] generating splits -> $SPLIT_FILE"
  python scripts/make_cvsplits.py "$NETWORK_CSV" "$PA" "$PB" "$PX" "$PT" "$N_FOLDS"
fi

# ---- 2 + 3. per model: select hparams, then run main ----
for M in $MODELS; do
  echo ""
  echo "########## $M ##########"
  echo "[2/3] selecting hyperparameters ($M)"
  python -m linkpred.select_hparams \
      --model "$M" --dataset "$DATASET" --prop "$PROP" \
      --n-folds "$N_FOLDS" --n-perms "$N_PERMS"

  echo "[3/3] main experiment ($M)"
  python -m linkpred.run_main \
      --model "$M" --dataset "$DATASET" --prop "$PROP" \
      --n-folds "$N_FOLDS" --n-perms "$N_PERMS"
done

echo ""
echo "done. results in results/hparams/ and results/tables/"
