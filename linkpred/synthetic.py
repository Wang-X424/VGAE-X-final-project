"""
A small synthetic network for tests and the demo: no downloads, no GPU.

Stochastic block model: nodes are split into equal groups; two nodes in the
same group are linked with probability p_in, two nodes in different groups
with the (smaller) probability p_out. Each node also gets binary features:
every group has its own block of features that are likely to be 1, so
features carry information about links, as in the real data.

Files are written in exactly the layout the pipeline reads:
    {root}/data/raw/covariates_{name}.csv        N x p, header row
    {root}/data/raw/network_{name}.csv           N x N, header row
    {root}/processed/permutations_30_{name}.csv  N x n_perms, 0-based
    {root}/processed/cvsplits_{name}_{k}folds_prop{prop}.txt
"""

from __future__ import annotations

import os
from typing import Dict

import numpy as np

from .splits import write_cvsplits


def make_sbm(n_nodes: int = 60, n_groups: int = 3, n_features: int = 20,
             p_in: float = 0.3, p_out: float = 0.02, seed: int = 0):
    rng = np.random.default_rng(seed)
    group = np.arange(n_nodes) % n_groups
    same = group[:, None] == group[None, :]
    prob = np.where(same, p_in, p_out)
    upper = np.triu(rng.random((n_nodes, n_nodes)) < prob, k=1)
    A = (upper | upper.T).astype(np.int32)

    block = np.array_split(np.arange(n_features), n_groups)
    feat_prob = np.full((n_nodes, n_features), 0.05)
    for g in range(n_groups):
        feat_prob[np.ix_(group == g, block[g])] = 0.6
    X = (rng.random((n_nodes, n_features)) < feat_prob).astype(np.int32)
    return X, A


def write_dataset(root: str, name: str = 'synthetic', n_nodes: int = 60, n_groups: int = 3,
                  n_features: int = 20, n_perms: int = 3, prop: str = '30-40-30-0',
                  n_folds: int = 3, seed: int = 0) -> Dict[str, str]:
    """Write a synthetic dataset; returns the raw and processed directories."""
    X, A = make_sbm(n_nodes, n_groups, n_features, seed=seed)
    raw_dir = os.path.join(root, 'data', 'raw')
    processed_dir = os.path.join(root, 'processed')
    os.makedirs(raw_dir, exist_ok=True)
    os.makedirs(processed_dir, exist_ok=True)
    np.savetxt(os.path.join(raw_dir, f'covariates_{name}.csv'), X, fmt='%d', delimiter=',',
               header=','.join(f'x{j}' for j in range(n_features)), comments='')
    np.savetxt(os.path.join(raw_dir, f'network_{name}.csv'), A, fmt='%d', delimiter=',',
               header=','.join(f'n{j}' for j in range(n_nodes)), comments='')
    rng = np.random.default_rng(seed + 1)
    perms = np.stack([rng.permutation(n_nodes) for _ in range(n_perms)], axis=1)
    np.savetxt(os.path.join(processed_dir, f'permutations_30_{name}.csv'), perms,
               fmt='%d', delimiter=',')
    write_cvsplits(name, n_nodes, prop, n_folds, processed_dir)
    return {'raw_dir': raw_dir, 'processed_dir': processed_dir}
