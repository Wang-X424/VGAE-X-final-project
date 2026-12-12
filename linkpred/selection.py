"""
Hyperparameter selection: the SELECTION half, with no training.

Reads the validation curves saved by `linkpred cv` as one array
S[split, fold, config, metric, checkpoint], then, for each split:
  average the curves over folds,
  pick the configuration by its peak PRIMARY metric,
  record a per-metric early-stop iteration.

The selection rule (select_iter, select_config, earlystop_tags) is copied
unchanged from the original select_hparams.py; tests/test_select.py checks
that both give identical output. The output file has the same path and format
as before, so `linkpred run` and every existing results/hparams/*.json keep
working.

Changing PRIMARY, PATIENCE or MIN_ITER only reruns this step: no training.
"""

from __future__ import annotations

import json
import os
import time
from typing import Dict, List, Optional, Sequence

import numpy as np

from .engine import CVStudy


def earlystop_tags(ks):
    # tag -> curve key. Only metrics that actually exist in metric_keys().
    m = {'auc': 'avg_auc', 'ap': 'avg_ap'}
    for k in ks:
        m[f'hits{k}'] = f'hits{k}'
    return m


def hparams_path(dataset, prop, model, n_folds, hparams_dir='./results/hparams'):
    return f'{hparams_dir}/{dataset}_prop{prop}_{model}_{n_folds}fold.json'


# given metric
def select_iter(curve, iters, patience=None, min_iter=0):
    """Early stop on the fold-mean curve; patience=None -> argmax.
    For a single-point curve (classical models) this returns iteration 0."""
    best_j, best_v, since = None, -np.inf, 0
    pat = float('inf') if patience is None else patience
    for j, it in enumerate(iters):
        v = curve[j]
        if it < min_iter or np.isnan(v):
            continue
        if v > best_v:
            best_v, best_j, since = v, j, 0
        else:
            since += 1
            if since >= pat:
                break
    if best_j is None:
        valid = [j for j in range(len(iters)) if not np.isnan(curve[j])]
        best_j = valid[-1] if valid else len(iters) - 1
    return int(iters[best_j]), float(curve[best_j])


def _peak(c):
    return float('nan') if np.all(np.isnan(c)) else float(np.nanmax(c))


def select_config(mean_curves, primary):
    scores = np.array([_peak(c[primary]) for c in mean_curves])
    return int(np.nanargmax(scores))


def select_from_scores(S: np.ndarray, iters: Sequence[int], keys: Sequence[str],
                       grid: List[Dict], primary: str, patience: Optional[int],
                       min_iter: int, ks: Sequence[int], verbose: bool = False) -> List[Dict]:
    """The original per-split selection loop, applied to the saved array."""
    tags = earlystop_tags(ks)
    iters = list(iters)
    per_perm = []
    for nperm in range(S.shape[0]):
        mean_curves = [{m: np.nanmean(S[nperm, :, ci, mi, :], 0) for mi, m in enumerate(keys)}
                       for ci in range(len(grid))]
        ci = select_config(mean_curves, primary)
        best_cfg, bc = grid[ci], mean_curves[ci]

        best_iter, val = {}, {}
        for tag, ck in tags.items():
            it, v = select_iter(bc[ck], iters, patience, min_iter)
            best_iter[tag], val[tag] = it, v

        entry = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                 for k, v in best_cfg.items()}
        entry['best_iter'] = best_iter
        entry['val'] = val
        per_perm.append(entry)
        if verbose:
            print(f'  split {nperm:2d} | {best_cfg} | '
                  + ' '.join(f'{t}@{best_iter[t]}={val[t]:.3f}' for t in best_iter))
    return per_perm


def run(study: CVStudy, n_perms: int = 20, primary: Optional[str] = None,
        patience='keep', min_iter: Optional[int] = None,
        hparams_dir: str = './results/hparams', verbose: bool = True) -> Dict:
    Cls = study.Cls
    primary = Cls.PRIMARY if primary is None else primary
    min_iter = Cls.MIN_ITER if min_iter is None else min_iter
    patience = Cls.PATIENCE if patience == 'keep' else patience

    start = time.perf_counter()
    S, iters, keys = study.load_scores(n_perms)
    if primary not in keys:
        raise ValueError(f'--primary must be one of {keys}, got {primary!r}')
    if verbose:
        print(f'[select] {study.study_id} | array {S.shape} (split, fold, config, metric, '
              f'checkpoint) | primary={primary} patience={patience} min_iter={min_iter}')
    per_perm = select_from_scores(S, iters, keys, study.grid, primary, patience, min_iter,
                                  study.ks, verbose=verbose)

    out = {'meta': {'model': study.model, 'dataset': study.dataset, 'prop': study.prop,
                    'n_folds': study.n_folds, 'n_perms': n_perms, 'n_iter': study.n_iter,
                    'ks': list(study.ks), 'primary': primary, 'patience': patience,
                    'min_iter': min_iter, 'filtered': study.filtered,
                    'study_id': study.study_id, 'master_seed': study.master_seed},
           'per_perm': per_perm}
    os.makedirs(hparams_dir, exist_ok=True)
    path = hparams_path(study.dataset, study.prop, study.model, study.n_folds, hparams_dir)
    with open(path, 'w') as fp:
        json.dump(out, fp, indent=2)
    if verbose:
        print(f'[select] saved {path} ({time.perf_counter() - start:.2f}s, no training)')
    return out
