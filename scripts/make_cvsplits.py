"""
make_cvsplits.py  —  generate the CV split file read by the pipeline.

Produces a pickle `num_cv` (list of n_folds dicts) at:
    ./processed/cvsplits_{dataset}_{n_folds}folds_prop{a}-{b}-{c}-{d}.txt

Layout (positions into the permuted data, identical across permutations):
    onlyA = head ~prop_onlyA% , onlyX = tail ~prop_onlyX% , both = the middle.
`both` is split into n_folds contiguous folds; fold i is num_both_val.
Each dict: num_onlyA, num_onlyX, num_both, num_both_train, num_both_val.

Usage:
    python -m scripts.make_cvsplits.py data/raw/network_flickr.csv 30 40 30 0 5
    python -m scripts.make_cvsplits.py data/raw/network_flickr.csv 60 10 30 0 5
"""

import os
import sys
import pickle
import numpy as np

net_path = sys.argv[1]
pA, pB, pX, pT = int(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
n_folds = int(sys.argv[6]) if len(sys.argv) > 6 else 5

# exact size overrides (else round from proportions). To reproduce onlyA=0..992,
# onlyX=2318..N-1 for N=3312: N_ONLYA = 993 ; N_ONLYX = 994
N_ONLYA = None
N_ONLYX = None

base = os.path.basename(net_path)
stem = base[:-4] if base.lower().endswith('.csv') else base
dataset = stem[len('network_'):] if stem.startswith('network_') else stem

with open(net_path) as f:
    N = sum(1 for line in f if line.strip()) - 1
print(f'dataset={dataset}  N={N}')

n_onlyA = N_ONLYA if N_ONLYA is not None else int(round(N * pA / 100.0))
n_onlyX = N_ONLYX if N_ONLYX is not None else int(round(N * pX / 100.0))
n_both = N - n_onlyA - n_onlyX
assert n_both > 0, (n_onlyA, n_onlyX, N)

onlyA = np.arange(0, n_onlyA, dtype=np.int64)
both  = np.arange(n_onlyA, n_onlyA + n_both, dtype=np.int64)
onlyX = np.arange(n_onlyA + n_both, N, dtype=np.int64)
print(f'onlyA [{onlyA[0]}..{onlyA[-1]}] ({len(onlyA)})  '
      f'both [{both[0]}..{both[-1]}] ({len(both)})  '
      f'onlyX [{onlyX[0]}..{onlyX[-1]}] ({len(onlyX)})')

folds = np.array_split(both, n_folds)
num_cv = []
for i in range(n_folds):
    val = folds[i].copy()
    train = (np.concatenate([folds[j] for j in range(n_folds) if j != i])
             if n_folds > 1 else np.array([], dtype=np.int64))
    assert np.array_equal(np.sort(np.concatenate([train, val])), both)
    num_cv.append({'num_onlyA': onlyA.copy(), 'num_onlyX': onlyX.copy(), 'num_both': both.copy(),
                   'num_both_train': train.astype(np.int64), 'num_both_val': val.astype(np.int64)})
    print(f'  fold {i}: both_val [{val[0]}..{val[-1]}] ({len(val)}) | train {len(train)}')

os.makedirs('./processed', exist_ok=True)
out = f'./processed/cvsplits_{dataset}_{n_folds}folds_prop{pA}-{pB}-{pX}-{pT}.txt'
with open(out, 'wb') as fp:
    pickle.dump(num_cv, fp)
print(f'saved {out}')
