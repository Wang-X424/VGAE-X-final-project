"""
Reference copy of the ORIGINAL selection code (select_hparams.py before this
project), used only by tests/test_select.py to show that the new `linkpred
select` chooses exactly the same hyperparameters.

The four functions below are copied verbatim from the original file. The
loop in `original_select` is the original per-split loop from run(), with the
call to train_and_eval replaced by reading the same curves from an array.
"""

from __future__ import annotations

import numpy as np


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



def original_select(S, niter, keys, grid, primary, patience, min_iter, ks):
    """The original run() loop; S[split, fold, config, metric, checkpoint]."""
    tags = earlystop_tags(ks)
    per_perm = []
    for nperm in range(S.shape[0]):
        accum = [{m: [] for m in keys} for _ in grid]
        for f in range(S.shape[1]):
            for ci, hp in enumerate(grid):
                curves = {m: S[nperm, f, ci, mi] for mi, m in enumerate(keys)}
                for m in keys:
                    accum[ci][m].append(curves[m])

        mean_curves = [{m: np.nanmean(np.vstack(accum[ci][m]), 0) for m in keys}
                       for ci in range(len(grid))]
        ci = select_config(mean_curves, primary)
        best_cfg, bc = grid[ci], mean_curves[ci]

        best_iter, val = {}, {}
        for tag, ck in tags.items():
            it, v = select_iter(bc[ck], niter, patience, min_iter)
            best_iter[tag], val[tag] = it, v

        # hyperpara
        entry = {k: (float(v) if isinstance(v, (int, float, np.floating)) else v)
                 for k, v in best_cfg.items()}
        entry['best_iter'] = best_iter
        entry['val'] = val
        per_perm.append(entry)
    return per_perm
