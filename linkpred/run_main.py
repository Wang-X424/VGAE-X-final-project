"""
linkpred/run_main.py  —  reusable main experiment.

Reads the hyperparameters + per-metric early-stop iters from select_hparams,
trains on the FULL both set (same footing for every model), and reports
onlyX -> A for each metric at its own CV-selected iteration. n_iter / ks /
filtered come from the MODEL CLASS (same source as selection) so they match.

Works for both model families: train.train_and_eval dispatches on the model's
GRADIENT_BASED flag. For a classical baseline (N_ITER == 1) every best_iter is
0, and the single fitted checkpoint is reported.

LLP two-stage pipeline
──────────────────────
Step 1 — train the teacher and save artifacts to results/llp/:
  python -m linkpred.run_main --model llp_teacher --dataset citeseer --prop 30-40-30-0 --n-folds 5

Step 2 — train the student (paths resolved automatically from --llp-dir):
  python -m linkpred.run_main --model llp --dataset citeseer --prop 30-40-30-0 --n-folds 5

Output: results/tables/{dataset}_prop{prop}_{model}_{k}fold.json

Run:
  python -m linkpred.run_main --model ours1 --dataset citeseer --prop 30-40-30-0 --n-folds 5
  python -m linkpred.run_main --model vgnae --dataset citeseer --prop 30-40-30-0 --n-folds 5
"""

from __future__ import annotations

import argparse
import json
import os

import numpy as np
import torch

from .models import MODELS
from .preprocess import load_dataset, load_cvsplits, permute, build_report_run
from .train import train_and_eval, make_niter
from .select_hparams import hparams_path


def report_spec(ks):
    spec = [('node_auc', 'avg_auc', 'auc'), ('overall_auc', 'all_auc', 'auc'),
            ('node_ap', 'avg_ap', 'ap'), ('overall_ap', 'all_ap', 'ap')]
    for k in ks:
        spec.append((f'hits{k}', f'hits{k}', f'hits{k}'))
    return spec


def at_iter(curves, iters, key, target):
    if target in iters:
        return curves[key][iters.index(target)]
    # otherwise find the index close to target
    j = min(range(len(iters)), key=lambda i: abs(iters[i] - target))
    return curves[key][j]


def _make_teacher_saver(nperm, dataset, prop, llp_dir):
    """Return a post_train_fn that persists LLPTeacher artifacts for one permutation."""
    ckpt_path = os.path.join(llp_dir, f'{dataset}_prop{prop}_perm{nperm}_ckpt.pt')
    feat_path = os.path.join(llp_dir, f'{dataset}_prop{prop}_perm{nperm}_feat.pt')

    def _save(model):
        os.makedirs(llp_dir, exist_ok=True)
        ckpt_dict, feat_dict = model.get_teacher_artifacts()
        torch.save(ckpt_dict, ckpt_path)
        torch.save(feat_dict, feat_path)
        print(f'[llp_teacher] saved checkpoint → {ckpt_path}')
        print(f'[llp_teacher] saved embeddings → {feat_path}')

    return _save


def run(model, dataset, prop, n_folds, n_perms=20,
        n_iter=None, step=50, ks=None, filtered=None,
        raw_dir='./data/raw', processed_dir='./processed',
        hparams_dir='./results/hparams', tables_dir='./results/tables',
        llp_dir='./results/llp', device=None):

    device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    Cls = MODELS[model]  # class object
    #n_iter   = Cls.N_ITER   if n_iter   is None else n_iter
    n_iter   = Cls.n_iter_for(dataset) if n_iter is None else n_iter
    ks       = Cls.KS       if ks       is None else tuple(ks)
    filtered = Cls.FILTERED if filtered is None else filtered
    niter = make_niter(n_iter, step)
    spec = report_spec(ks)

    with open(hparams_path(dataset, prop, model, n_folds, hparams_dir)) as fp:
        sel = json.load(fp)
    per_perm_hp = sel['per_perm']

    X, A, perms = load_dataset(dataset, raw_dir, processed_dir)
    num_cv = load_cvsplits(dataset, n_folds, prop, processed_dir)
    fold0 = num_cv[0]                      # onlyA/onlyX/both shared across folds

    print(f'[main] {model} {dataset} prop={prop} perms={n_perms} n_iter={n_iter} '
          f'gradient_based={getattr(Cls, "GRADIENT_BASED", True)}')

    rows = []
    last = None
    for nperm in range(min(n_perms, len(per_perm_hp))):
        hp = per_perm_hp[nperm]
        Xp, Ap = permute(X, A, perms[:, nperm])
        setup = build_report_run(Xp, Ap, fold0, device)
        last = setup

        # ---- LLP two-stage pipeline wiring ----
        post_train_fn = None
        save_iter = None
        if model == 'llp_teacher':
            # After training completes, save GNN+predictor weights and embeddings.
            post_train_fn = _make_teacher_saver(nperm, dataset, prop, llp_dir)
            save_iter = int(hp['best_iter']['ap'])
        elif model == 'llp':
            # Point the student at the teacher artifacts produced in step 1.
            Cls.TEACHER_CKPT_PATH = os.path.join(
                llp_dir, f'{dataset}_prop{prop}_perm{nperm}_ckpt.pt')
            Cls.TEACHER_FEAT_PATH = os.path.join(
                llp_dir, f'{dataset}_prop{prop}_perm{nperm}_feat.pt')

        curves, iters = train_and_eval(Cls, hp, setup, n_iter, niter, ks, filtered,
                                       post_train_fn=post_train_fn, save_iter=save_iter) #
        row = {name: float(at_iter(curves, iters, ck, int(hp['best_iter'][tag])))
               for name, ck, tag in spec}
        rows.append(row)
        print(f"  perm {nperm:2d} | AP {row['node_ap']*100:.1f}/{row['overall_ap']*100:.1f} "
              f"AUC {row['node_auc']*100:.1f}/{row['overall_auc']*100:.1f} "
              + ' '.join(f"H@{k} {row[f'hits{k}']*100:.1f}" for k in ks))

    names = [s[0] for s in spec]
    summary = {n: {'mean': float(np.nanmean([r[n] for r in rows]) * 100),
                   'std':  float(np.nanstd([r[n] for r in rows]) * 100)} for n in names}
    pos_rate = float(last.data_A_all[np.ix_(last.id_eval, last.id_A)].mean() * 100)

    print('\n' + '=' * 56)
    print(f'{model}  {dataset}  prop={prop}  splits={len(rows)}  pos-rate {pos_rate:.2f}%')
    print('(each metric at its own CV early-stop iter)')
    print('=' * 56)
    for n in names:
        print(f'  {n:12s}: {summary[n]["mean"]:.1f} ± {summary[n]["std"]:.1f} %')
    print('=' * 56)

    out = {'meta': {'model': model, 'dataset': dataset, 'prop': prop, 'n_folds': n_folds,
                    'n_perms': len(rows), 'n_iter': n_iter, 'ks': list(ks),
                    'filtered': filtered, 'pos_rate': pos_rate},
           'per_perm': rows, 'summary': summary}
    os.makedirs(tables_dir, exist_ok=True)
    path = f'{tables_dir}/{dataset}_prop{prop}_{model}_{n_folds}fold.json'
    with open(path, 'w') as fp:
        json.dump(out, fp, indent=2)
    print(f'[main] saved {path}')
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, choices=list(MODELS))
    p.add_argument('--dataset', required=True)
    p.add_argument('--prop', required=True, help='e.g. 30-40-30-0')
    p.add_argument('--n-folds', type=int, default=5)
    p.add_argument('--n-perms', type=int, default=20)
    p.add_argument('--n-iter', type=int, default=None)
    p.add_argument('--step', type=int, default=50)
    p.add_argument('--raw-dir', default='./data/raw')
    p.add_argument('--processed-dir', default='./processed')
    p.add_argument('--hparams-dir', default='./results/hparams')
    p.add_argument('--tables-dir', default='./results/tables')
    p.add_argument('--llp-dir', default='./results/llp',
                   help='directory for LLP teacher artifacts (checkpoints + embeddings)')
    a = p.parse_args()
    run(a.model, a.dataset, a.prop, a.n_folds, a.n_perms, n_iter=a.n_iter, step=a.step,
        raw_dir=a.raw_dir, processed_dir=a.processed_dir,
        hparams_dir=a.hparams_dir, tables_dir=a.tables_dir, llp_dir=a.llp_dir)


if __name__ == '__main__':
    main()
