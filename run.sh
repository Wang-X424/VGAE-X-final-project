#!/usr/bin/env bash
# run.sh — end-to-end driver: splits -> cv -> select -> run, for every model.
#
#   ./run.sh                          # defaults below
#   DATASET=cora MODELS="ours1" ./run.sh
#   PROP=30-40-30-0 N_FOLDS=5 N_PERMS=20 ./run.sh
#
# Requires: pip install -e .   (the same steps are available as `make all`)
set -euo pipefail
cd "$(dirname "$0")"

DATASET="${DATASET:-citeseer}"
PROP="${PROP:-30-40-30-0}"
N_FOLDS="${N_FOLDS:-5}"
N_PERMS="${N_PERMS:-20}"
MODELS="${MODELS:-ours1 vgnae}"      # put llp_teacher before llp
ARGS=(--dataset "$DATASET" --prop "$PROP" --n-folds "$N_FOLDS" --n-perms "$N_PERMS")

SPLIT_FILE="processed/cvsplits_${DATASET}_${N_FOLDS}folds_prop${PROP}.txt"
if [[ -f "$SPLIT_FILE" ]]; then
  echo "[splits] exist: $SPLIT_FILE"
else
  python -m linkpred splits --dataset "$DATASET" --prop "$PROP" --n-folds "$N_FOLDS"
fi

for M in $MODELS; do
  echo "########## $M ##########"
  python -m linkpred cv     --model "$M" "${ARGS[@]}"
  python -m linkpred select --model "$M" "${ARGS[@]}"
  python -m linkpred run    --model "$M" "${ARGS[@]}"
done
echo "done. results in results/hparams/ and results/tables/"
