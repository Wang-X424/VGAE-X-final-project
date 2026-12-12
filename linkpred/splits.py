"""
Cross-validation split files (`linkpred splits`, formerly scripts/make_cvsplits.py).

Positions refer to the PERMUTED node order (each column of the permutation
file reorders the nodes; the same positions then define a different split):

    [0, n_onlyA)                       onlyA  (links only)
    [n_onlyA, n_onlyA + n_both)        both   (links and features)
    [n_onlyA + n_both, N)              onlyX  (features only)

with n_onlyA = round(N * a / 100), n_onlyX = round(N * x / 100) (NumPy rounding,
halves to even) and both taking the rest. This reproduces the 5-fold split
files used in the paper's experiments. `both` is cut into n_folds contiguous validation blocks
(np.array_split); each fold's training block is the rest of `both`.

Output: processed/cvsplits_{dataset}_{k}folds_prop{a}-{b}-{x}-{t}.txt, a pickled
list of n_folds dicts with keys num_onlyA, num_onlyX, num_both,
num_both_train, num_both_val (the format preprocess.load_cvsplits reads).
"""

from __future__ import annotations

import os
import pickle
from typing import Dict, List

import numpy as np

from .preprocess import cvsplits_path


def parse_prop(prop: str):
    parts = [int(x) for x in prop.split('-')]
    if len(parts) != 4:
        raise ValueError(f'prop must look like 30-40-30-0, got {prop!r}')
    return parts


def make_cvsplits(n_nodes: int, prop: str, n_folds: int) -> List[Dict[str, np.ndarray]]:
    pa, pb, px, pt = parse_prop(prop)
    if pa + pb + px + pt != 100:
        raise ValueError(f'percentages must add up to 100, got {prop}')
    if pt != 0:
        raise NotImplementedError('a test share other than 0 is not supported')
    n_oA = int(np.round(n_nodes * pa / 100))      # round half to even
    n_oX = int(np.round(n_nodes * px / 100))
    n_b = n_nodes - n_oA - n_oX
    if n_b < n_folds:
        raise ValueError(f'{n_b} both nodes cannot be split into {n_folds} folds')
    onlyA = np.arange(n_oA, dtype=np.int64)
    both = np.arange(n_oA, n_oA + n_b, dtype=np.int64)
    onlyX = np.arange(n_oA + n_b, n_nodes, dtype=np.int64)
    folds = []
    for val in np.array_split(both, n_folds):
        folds.append({'num_onlyA': onlyA, 'num_onlyX': onlyX, 'num_both': both,
                      'num_both_train': np.setdiff1d(both, val).astype(np.int64),
                      'num_both_val': val.astype(np.int64)})
    return folds


def count_nodes(network_csv: str) -> int:
    with open(network_csv) as f:
        f.readline()                       # header row
        return sum(1 for line in f if line.strip())


def write_cvsplits(dataset: str, n_nodes: int, prop: str, n_folds: int,
                   processed_dir: str = './processed') -> str:
    path = cvsplits_path(dataset, n_folds, prop, processed_dir)
    os.makedirs(processed_dir, exist_ok=True)
    with open(path, 'wb') as f:
        pickle.dump(make_cvsplits(n_nodes, prop, n_folds), f)
    return path
