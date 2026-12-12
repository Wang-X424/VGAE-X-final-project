"""
The `linkpred` command.

    linkpred list                                   models and what they need
    linkpred splits  --dataset D --prop P           write the cross-validation split file
    linkpred cv      --model M --dataset D --prop P train and save every validation curve
    linkpred select  --model M --dataset D --prop P choose hyperparameters (no training)
    linkpred run     --model M --dataset D --prop P final report on onlyX -> A
    linkpred demo                                   everything above on synthetic data

`cv` and `select` must be given the same settings (--n-folds, --n-iter,
--step, --max-configs, --seed): together they name the same study folder.
"""

from __future__ import annotations

import argparse
import shutil
import sys
import time

from . import run as run_step
from . import selection
from .engine import CVStudy, MissingTasks
from .models import MODELS, _REGISTRY
from .provenance import DEFAULT_MASTER_SEED
from .splits import count_nodes, write_cvsplits


# --------------------------------------------------------------- helpers
def _data_args(p):
    p.add_argument('--dataset', required=True)
    p.add_argument('--prop', required=True, help='onlyA-both-onlyX-test percentages, e.g. 30-40-30-0')
    p.add_argument('--n-folds', type=int, default=5)
    p.add_argument('--raw-dir', default='./data/raw')
    p.add_argument('--processed-dir', default='./processed')


def _study_args(p):
    p.add_argument('--model', required=True, choices=list(MODELS))
    _data_args(p)
    p.add_argument('--n-perms', type=int, default=20, help='number of random splits')
    p.add_argument('--n-iter', type=int, default=None, help='default: the model class N_ITER')
    p.add_argument('--step', type=int, default=50, help='checkpoint every STEP iterations')
    p.add_argument('--max-configs', type=int, default=None,
                   help='use only the first K configurations of the grid (demos, quick checks)')
    p.add_argument('--seed', type=int, default=DEFAULT_MASTER_SEED, help='master seed')
    p.add_argument('--results-dir', default='./results')
    p.add_argument('--llp-dir', default='./results/llp')


def _study(a) -> CVStudy:
    return CVStudy(a.model, a.dataset, a.prop, a.n_folds, n_iter=a.n_iter, step=a.step,
                   master_seed=a.seed, max_configs=a.max_configs, raw_dir=a.raw_dir,
                   processed_dir=a.processed_dir, results_dir=a.results_dir, llp_dir=a.llp_dir)


# -------------------------------------------------------------- commands
def cmd_list(a):
    print(f'{"name":12s} {"family":10s} {"grid size":>9s} {"n_iter":>7s}  notes')
    for name in _REGISTRY:
        try:
            Cls = MODELS[name]
        except ImportError as e:
            print(f'{name:12s} {"?":10s} {"?":>9s} {"?":>7s}  needs optional package: {e.name}')
            continue
        family = 'neural' if getattr(Cls, 'GRADIENT_BASED', True) else 'classical'
        try:
            size = str(len(Cls.grid_for(a.dataset)))
        except KeyError:
            size = '?'
        try:
            n_iter = str(Cls.n_iter_for(a.dataset))
        except KeyError:
            n_iter = '?'
        note = 'run llp_teacher first' if name == 'llp' else ''
        print(f'{name:12s} {family:10s} {size:>9s} {n_iter:>7s}  {note}')


def cmd_splits(a):
    network = a.network or f'{a.raw_dir}/network_{a.dataset}.csv'
    path = write_cvsplits(a.dataset, count_nodes(network), a.prop, a.n_folds, a.processed_dir,
                          n_onlyA=a.n_onlya, n_onlyX=a.n_onlyx)
    print(f'[splits] saved {path}')


def cmd_cv(a):
    study = _study(a)
    start = time.perf_counter()
    n = study.run(a.n_perms, shard=a.shard, n_shards=a.n_shards, merge=not a.no_merge)
    left = len(study.missing(a.n_perms))
    print(f'[cv] ran {n} trainings in {time.perf_counter() - start:.1f}s; '
          f'{left} trainings of the study still to run. Folder: {study.study_dir}')


def cmd_select(a):
    patience = 'keep' if a.patience is None else (None if a.patience < 0 else a.patience)
    try:
        selection.run(_study(a), a.n_perms, primary=a.primary, patience=patience,
                      min_iter=a.min_iter, hparams_dir=a.hparams_dir)
    except MissingTasks as e:
        sys.exit(f'[select] {e}')


def cmd_run(a):
    run_step.run(a.model, a.dataset, a.prop, a.n_folds, a.n_perms, n_iter=a.n_iter, step=a.step,
                 raw_dir=a.raw_dir, processed_dir=a.processed_dir, hparams_dir=a.hparams_dir,
                 tables_dir=a.tables_dir, llp_dir=a.llp_dir, master_seed=a.seed)


def cmd_demo(a):
    """cv -> select -> run on a synthetic network, for two models, on CPU."""
    from .synthetic import write_dataset
    root = a.dir
    if a.fresh:
        shutil.rmtree(root, ignore_errors=True)
    t0 = time.perf_counter()
    dirs = write_dataset(root, 'synthetic', n_nodes=150, n_groups=3, n_features=30,
                         n_perms=3, prop='30-40-30-0', n_folds=3, seed=0)
    common = dict(dataset='synthetic', prop='30-40-30-0', n_folds=3, raw_dir=dirs['raw_dir'],
                  processed_dir=dirs['processed_dir'], n_perms=3, n_iter=200, step=20,
                  max_configs=4, seed=DEFAULT_MASTER_SEED, results_dir=f'{root}/results',
                  llp_dir=f'{root}/results/llp', hparams_dir=f'{root}/results/hparams',
                  tables_dir=f'{root}/results/tables')
    print(f'[demo] synthetic network: 150 nodes in 3 groups, 30 binary features, '
          f'3 random splits, 3 folds -> {root}/')
    for model in a.models:
        ns = argparse.Namespace(model=model, **common)
        print(f'\n========== {model}: cv -> select -> run ==========')
        cmd_cv(argparse.Namespace(shard=0, n_shards=1, no_merge=False, **vars(ns)))
        selection.run(_study(ns), ns.n_perms, hparams_dir=ns.hparams_dir)
        cmd_run(ns)
    # the selection rule changes without any training
    ns = argparse.Namespace(model=a.models[0], **common)
    print(f'\n[demo] change the selection rule for {a.models[0]}: pick configurations by hits10')
    t = time.perf_counter()
    selection.run(_study(ns), ns.n_perms, primary='hits10',
                  hparams_dir=f'{root}/results/hparams_hits10', verbose=False)
    print(f'[demo] re-selected in {time.perf_counter() - t:.2f}s with 0 trainings')
    print(f'\n[demo] done in {time.perf_counter() - t0:.1f}s. Outputs under {root}/results/')


# ------------------------------------------------------------------ main
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog='linkpred', description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)

    s = sub.add_parser('list', help='list registered models')
    s.add_argument('--dataset', default='cora', help='show grid size and n_iter for this dataset')
    s.set_defaults(func=cmd_list)

    s = sub.add_parser('splits', help='write the cross-validation split file')
    _data_args(s)
    s.add_argument('--network', default=None, help='default: RAW_DIR/network_DATASET.csv')
    s.add_argument('--n-onlya', type=int, default=None, help='set the onlyA size by hand')
    s.add_argument('--n-onlyx', type=int, default=None, help='set the onlyX size by hand')
    s.set_defaults(func=cmd_splits)

    s = sub.add_parser('cv', help='train every configuration on every fold and save the curves')
    _study_args(s)
    s.add_argument('--shard', type=int, default=0, help='this job (0-based)')
    s.add_argument('--n-shards', type=int, default=1, help='number of jobs sharing the work')
    s.add_argument('--no-merge', action='store_true', help='keep one file per training')
    s.set_defaults(func=cmd_cv)

    s = sub.add_parser('select', help='choose hyperparameters from the saved curves (no training)')
    _study_args(s)
    s.add_argument('--primary', default=None, help='metric that picks the configuration')
    s.add_argument('--patience', type=int, default=None, help='early-stop patience; <0 disables')
    s.add_argument('--min-iter', type=int, default=None)
    s.add_argument('--hparams-dir', default='./results/hparams')
    s.set_defaults(func=cmd_select)

    s = sub.add_parser('run', help='final experiment: train on all both nodes, score onlyX -> A')
    _study_args(s)
    s.add_argument('--hparams-dir', default='./results/hparams')
    s.add_argument('--tables-dir', default='./results/tables')
    s.set_defaults(func=cmd_run)

    s = sub.add_parser('demo', help='cv -> select -> run on synthetic data (CPU, minutes)')
    s.add_argument('--dir', default='./demo')
    s.add_argument('--models', nargs='+', default=['vgnae', 'ours1'])
    s.add_argument('--fresh', action='store_true', help='delete DIR first')
    s.set_defaults(func=cmd_demo)
    return p


def main(argv=None):
    a = build_parser().parse_args(argv)
    a.func(a)


if __name__ == '__main__':
    main()
