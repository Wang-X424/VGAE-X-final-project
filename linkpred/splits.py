"""
Cross-validation split files (`linkpred splits`, formerly scripts/make_cvsplits.py).

Positions refer to the PERMUTED node order (each column of the permutation
file reorders the nodes; the same positions then define a different split):

    [0, n_onlyA)                       onlyA  (links only)
    [n_onlyA, n_onlyA + n_both)        both   (links and features)
    [n_onlyA + n_both, N)              onlyX  (features only)

with n_onlyA = round(N * a / 100), n_onlyX = round(N * x / 100) (Python
rounding, halves to even) and both taking the rest, as in the original
scripts/make_cvsplits.py. Like that script, the two sizes can be set by hand
(n_onlyA, n_onlyX); the 10-fold 30-40-30 files used in the experiments were
made that way (both = round(N * 0.4), onlyA = the rest).

Output: processed/cvsplits_{dataset}_{k}folds_prop{a}-{b}-{x}-{t}.txt, a pickled
list of n_folds dicts with keys num_onlyA, num_onlyX, num_both,
num_both_train, num_both_val (the format preprocess.load_cvsplits reads).
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional

import numpy as np

from .preprocess import cvsplits_path


def parse_prop(prop: str):
    parts = [int(x) for x in prop.split('-')]
    if len(parts) != 4:
        raise ValueError(f'prop must look like 30-40-30-0, got {prop!r}')
    return parts


def make_cvsplits(n_nodes: int, prop: str, n_folds: int, n_onlyA: Optional[int] = None,
                  n_onlyX: Optional[int] = None) -> List[Dict[str, np.ndarray]]:
    pa, pb, px, pt = parse_prop(prop)
    if pa + pb + px + pt != 100:
        raise ValueError(f'percentages must add up to 100, got {prop}')
    if pt != 0:
        raise NotImplementedError('a test share other than 0 is not supported')
    n_oA = int(round(n_nodes * pa / 100.0)) if n_onlyA is None else int(n_onlyA)
    n_oX = int(round(n_nodes * px / 100.0)) if n_onlyX is None else int(n_onlyX)
    n_b = n_nodes - n_oA - n_oX
    if n_b < max(n_folds, 1):
        raise ValueError(f'{n_b} both nodes cannot be split into {n_folds} folds')
    onlyA = np.arange(n_oA, dtype=np.int64)
    both = np.arange(n_oA, n_oA + n_b, dtype=np.int64)
    onlyX = np.arange(n_oA + n_b, n_nodes, dtype=np.int64)
    blocks = np.array_split(both, n_folds)
    folds = []
    for i, val in enumerate(blocks):
        train = (np.concatenate([blocks[j] for j in range(n_folds) if j != i])
                 if n_folds > 1 else np.array([], dtype=np.int64))
        folds.append({'num_onlyA': onlyA.copy(), 'num_onlyX': onlyX.copy(), 'num_both': both.copy(),
                      'num_both_train': train.astype(np.int64), 'num_both_val': val.astype(np.int64)})
    return folds


def count_nodes(network_csv: str) -> int:
    with open(network_csv) as f:
        f.readline()                       # header row
        return sum(1 for line in f if line.strip())


def write_cvsplits(dataset: str, n_nodes: int, prop: str, n_folds: int,
                   processed_dir: str = './processed', n_onlyA: Optional[int] = None,
                   n_onlyX: Optional[int] = None) -> str:
    path = cvsplits_path(dataset, n_folds, prop, processed_dir)
    os.makedirs(processed_dir, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(make_cvsplits(n_nodes, prop, n_folds, n_onlyA, n_onlyX), f)
    return path
