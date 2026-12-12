"""
Reusable hyperparameter selection.

For each permutation:
  for each fold:  build the validation Setup (both_val -> A), train each config
  average the validation curves over folds
  pick the config by PRIMARY, and record a per-metric early-stop iteration.

Per-model n_iter / primary / patience / ks / filtered come from the MODEL CLASS
(N_ITER, PRIMARY, ...). A classical baseline has N_ITER == 1 and PATIENCE == None,
so its "schedule" is the single checkpoint [0] and selection reduces to picking
the best config at iteration 0.

Output: results/hparams/{dataset}_prop{prop}_{model}_{k}fold.json
  list of n_perms entries; each = chosen hparams + 'best_iter' (per metric) + 'val'.

Run (all perms, single aggregate file — unchanged default behaviour):
  python -m linkpred.select_hparams --model nrcl --dataset citeseer --prop 30-40-30-0 --n-folds 5

Run one perm (writes a shard *_perm{N}.json), then gather the shards:
  python -m linkpred.array_select_hparams --model nrcl --dataset cora --prop 30-40-30-0 --n-folds 5 --perm 0
  python -m linkpred.array_select_hparams --model nrcl --dataset cora --prop 30-40-30-0 --n-folds 5 --gather --cleanup
"""

from __future__ import annotations

import argparse
import gc
import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import torch

from .models import MODELS
from .preprocess import load_dataset, load_cvsplits, permute, build_validation_fold
from .train import train_and_eval, metric_keys, make_niter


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


def run(model, dataset, prop, n_folds, n_perms=20,
        n_iter=None, step=50, ks=None, primary=None, patience='keep', min_iter=None, filtered=None,
        max_folds=None, raw_dir='./data/raw', processed_dir='./processed',
        hparams_dir='./results/hparams', llp_dir='./results/llp', device=None, perm=None):

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Cls = MODELS[model]
    # per-model defaults from the class (override only if explicitly passed)
    #n_iter   = Cls.N_ITER   if n_iter   is None else n_iter
    n_iter   = Cls.n_iter_for(dataset) if n_iter is None else n_iter
    ks       = Cls.KS       if ks       is None else tuple(ks)
    primary  = Cls.PRIMARY  if primary  is None else primary
    min_iter = Cls.MIN_ITER if min_iter is None else min_iter
    filtered = Cls.FILTERED if filtered is None else filtered
    patience = Cls.PATIENCE if patience == 'keep' else patience

    #grid = Cls.hparam_grid()
    grid = Cls.grid_for(dataset)  
    keys = metric_keys(ks)
    niter = make_niter(n_iter, step)
    tags = earlystop_tags(ks)

    X, A, perms = load_dataset(dataset, raw_dir, processed_dir)
    num_cv = load_cvsplits(dataset, n_folds, prop, processed_dir)
    n_use = min(max_folds or len(num_cv), len(num_cv))

    print(f'[select] {model} {dataset} prop={prop} | grid={len(grid)} folds={n_use} '
          f'perms={n_perms} n_iter={n_iter} primary={primary} patience={patience} '
          f'gradient_based={getattr(Cls, "GRADIENT_BASED", True)}')

    per_perm = []
    for nperm in (range(n_perms) if perm is None else [perm]):
        Xp, Ap = permute(X, A, perms[:, nperm])

        if model == 'llp':
            Cls.TEACHER_CKPT_PATH = os.path.join(
                llp_dir, f'{dataset}_prop{prop}_perm{nperm}_ckpt.pt')
            Cls.TEACHER_FEAT_PATH = os.path.join(
                llp_dir, f'{dataset}_prop{prop}_perm{nperm}_feat.pt')

        accum = [{m: [] for m in keys} for _ in grid]
        for f in range(n_use):
            setup = build_validation_fold(Xp, Ap, num_cv[f], device)
            for ci, hp in enumerate(grid):
                # dict: curves = {k: np.full(len(logged), np.nan) for k in keys}
                curves, _ = train_and_eval(Cls, hp, setup, n_iter, niter, ks, filtered)
                for m in keys:
                    accum[ci][m].append(curves[m])
            del setup; gc.collect()
            if device.type == 'cuda':
                torch.cuda.empty_cache()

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
        print(f'  perm {nperm:2d} | {best_cfg} | '
              + ' '.join(f'{t}@{best_iter[t]}={val[t]:.3f}' for t in best_iter))

    out = {'meta': {'model': model, 'dataset': dataset, 'prop': prop, 'n_folds': n_use,
                    'n_perms': n_perms, 'n_iter': n_iter, 'ks': list(ks),
                    'primary': primary, 'patience': patience, 'min_iter': min_iter,
                    'filtered': filtered},
           'per_perm': per_perm}
    os.makedirs(hparams_dir, exist_ok=True)
    path = hparams_path(dataset, prop, model, n_use, hparams_dir)
    if perm is not None:                          # write a per-perm shard
        path = path[:-5] + f'_perm{perm}.json'
    with open(path, 'w') as fp:
        json.dump(out, fp, indent=2)
    print(f'[select] saved {path}')
    return out


def gather(model, dataset, prop, n_folds, hparams_dir='./results/hparams', cleanup=False):
    """Merge the *_perm{N}.json shards written by run(perm=...) into the single
    aggregate file that run(perm=None) would have produced. Shards are ordered by
    their numeric perm index so per_perm[nperm] stays aligned for downstream code."""
    pattern = f'{hparams_dir}/{dataset}_prop{prop}_{model}_*fold_perm*.json'
    shards = glob.glob(pattern)
    if not shards:
        raise FileNotFoundError(f'no shards matching {pattern}')
    shards.sort(key=lambda p: int(p[:-5].rsplit('_perm', 1)[1]))
    per_perm, meta = [], None
    for sh in shards:
        with open(sh) as fp:
            d = json.load(fp)
        meta = d['meta']
        per_perm.extend(d['per_perm'])
    base = shards[0][:-5].rsplit('_perm', 1)[0] + '.json'
    with open(base, 'w') as fp:
        json.dump({'meta': meta, 'per_perm': per_perm}, fp, indent=2)
    print(f'[gather] merged {len(shards)} shards -> {base}')
    if cleanup:
        for sh in shards:
            os.remove(sh)
    return base


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=list(MODELS))
    p.add_argument('--dataset', required=True)
    p.add_argument('--prop', required=True, help='e.g. 30-40-30-0')
    p.add_argument('--n-folds', type=int, default=5)
    p.add_argument('--n-perms', type=int, default=20)
    # optional overrides (default: take from the model class)
    p.add_argument('--n-iter', type=int, default=None)
    p.add_argument('--step', type=int, default=50)
    p.add_argument('--patience', type=int, default=None, help='<0 disables patience')
    p.add_argument('--max-folds', type=int, default=None)
    p.add_argument('--raw-dir', default='./data/raw')
    p.add_argument('--processed-dir', default='./processed')
    p.add_argument('--hparams-dir', default='./results/hparams')
    p.add_argument('--llp-dir', default='./results/llp',
                   help='directory containing LLP teacher artifacts (required for --model llp)')
    p.add_argument('--perm', type=int, default=None,
                   help='run only this perm index; writes a *_perm{N}.json shard')
    p.add_argument('--gather', action='store_true',
                   help='merge *_perm{N}.json shards into the aggregate file')
    p.add_argument('--cleanup', action='store_true',
                   help='with --gather: delete shards after merging')
    a = p.parse_args()

    if a.gather:
        gather(a.model, a.dataset, a.prop, a.n_folds,
               hparams_dir=a.hparams_dir, cleanup=a.cleanup)
        return

    patience = 'keep' if a.patience is None else (None if a.patience < 0 else a.patience)
    run(a.model, a.dataset, a.prop, a.n_folds, a.n_perms,
        n_iter=a.n_iter, step=a.step, patience=patience, max_folds=a.max_folds,
        raw_dir=a.raw_dir, processed_dir=a.processed_dir,
        hparams_dir=a.hparams_dir, llp_dir=a.llp_dir, perm=a.perm)


if __name__ == '__main__':
    main()
