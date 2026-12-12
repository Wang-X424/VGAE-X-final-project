"""
Cross-validation engine: the TRAINING half of hyperparameter selection.

Unit of work ("task"): one training = (split, fold, configuration).
For our model on Cora: 20 splits x 5 folds x 72 configurations = 7,200 tasks.

What the engine guarantees
--------------------------
* Fixed seed per task.  Before each training every random generator is seeded
  from derive_seed(master_seed, dataset, prop, split, fold, 'cv'). The
  configuration is NOT part of the key, so all configurations of one fold see
  the same random stream: models of the same shape start from the same
  initialisation and configurations are compared in pairs.
* Save every training.  Each finished task is written at once to
  tasks/p{split}_f{fold}_c{config}.npz (temporary file, then rename). A crash
  or a cluster time limit loses at most the training in progress; a restart
  skips every task that already has a file.
* Merge per fold.  Once all configurations of a (split, fold) are saved they
  are merged into folds/p{split}_f{fold}.npz and the small files are deleted,
  so a finished study holds n_splits x n_folds files (100 for 20 x 5), not 7,200.
* Any number of jobs.  --shard i --n-shards N gives job i one contiguous slice
  of the sorted task list. Because seeds depend only on each task's identity,
  every N produces identical results.
* Provenance.  The study folder is named by a fingerprint of everything that
  determines training results (see provenance.py) and holds metadata.json.

Nothing here selects hyperparameters; select.py reads the saved curves.
"""

from __future__ import annotations

import gc
import inspect
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .models import MODELS
from .preprocess import (build_validation_fold, cvsplits_path, load_cvsplits,
                         load_dataset, permute)
from .provenance import (DEFAULT_MASTER_SEED, derive_seed, environment, fingerprint,
                         save_json_atomic, save_npz_atomic, seed_everything,
                         sha256_file, source_hashes)
from .train import make_niter, metric_keys, train_and_eval


@dataclass(frozen=True, order=True)
class Task:
    perm: int      # which random split (column of the permutation file)
    fold: int      # which cross-validation fold
    config: int    # index into the hyperparameter grid


class MissingTasks(RuntimeError):
    """Raised by load_scores when some trainings have not been run yet."""


def shard_slice(tasks: Sequence[Task], shard: int, n_shards: int) -> List[Task]:
    """Contiguous slice of the sorted task list for job `shard` of `n_shards`.
    Contiguous slices keep each fold's configurations together, so a job builds
    a fold's data once and can usually merge that fold itself."""
    if not 0 <= shard < n_shards:
        raise ValueError(f'shard must be in [0, {n_shards}), got {shard}')
    n = len(tasks)
    return list(tasks[shard * n // n_shards:(shard + 1) * n // n_shards])


class CVStudy:
    """All trainings needed to select one model's hyperparameters on one
    dataset and split ratio. Settings that change training results define the
    study; the number of splits does not (running 30 splits later reuses the
    first 20)."""

    def __init__(self, model: str, dataset: str, prop: str, n_folds: int = 5,
                 n_iter: Optional[int] = None, step: int = 50,
                 master_seed: int = DEFAULT_MASTER_SEED, max_configs: Optional[int] = None,
                 raw_dir: str = './data/raw', processed_dir: str = './processed',
                 results_dir: str = './results', llp_dir: str = './results/llp',
                 device: Optional[torch.device] = None):
        self.model, self.dataset, self.prop, self.n_folds = model, dataset, prop, int(n_folds)
        self.Cls = MODELS[model]
        self.n_iter = self.Cls.n_iter_for(dataset) if n_iter is None else int(n_iter)
        self.step = int(step)
        self.ks = tuple(self.Cls.KS)
        self.filtered = bool(self.Cls.FILTERED)
        self.keys = metric_keys(self.ks)
        self.niter = make_niter(self.n_iter, self.step)
        self.gradient_based = bool(getattr(self.Cls, 'GRADIENT_BASED', True))
        # the checkpoints train_and_eval logs (classical models: one, at 0)
        self.iters = [it for it in self.niter if it < self.n_iter] if self.gradient_based else [0]
        grid = self.Cls.grid_for(dataset)
        self.grid = list(grid[:max_configs]) if max_configs else list(grid)
        self.master_seed = int(master_seed)
        self.raw_dir, self.processed_dir = raw_dir, processed_dir
        self.results_dir, self.llp_dir = results_dir, llp_dir
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')

        self.data_files = {
            'covariates': f'{raw_dir}/covariates_{dataset}.csv',
            'network': f'{raw_dir}/network_{dataset}.csv',
            'permutations': f'{processed_dir}/permutations_30_{dataset}.csv',
            'cvsplits': cvsplits_path(dataset, n_folds, prop, processed_dir),
        }
        missing = [p for p in self.data_files.values() if not os.path.exists(p)]
        if missing:
            raise FileNotFoundError('missing input files: ' + ', '.join(missing))

        model_file = inspect.getsourcefile(self.Cls)
        self.config = {
            'model': model,
            'model_class': f'{self.Cls.__module__}.{self.Cls.__qualname__}',
            'dataset': dataset, 'prop': prop, 'n_folds': self.n_folds,
            'n_iter': self.n_iter, 'step': self.step, 'checkpoints': self.iters,
            'ks': list(self.ks), 'filtered': self.filtered, 'metrics': self.keys,
            'grid': self.grid, 'master_seed': self.master_seed,
            'seed_rule': "derive_seed(master_seed, dataset, prop, split, fold, 'cv')",
            'source_sha256': source_hashes([model_file]),
            'data_sha256': {k: sha256_file(p) for k, p in self.data_files.items()},
        }
        self.fingerprint = fingerprint(self.config)
        self.study_id = f'{dataset}_{prop}_{model}_{self.fingerprint}'
        self.study_dir = Path(results_dir) / 'studies' / self.study_id
        self._data = None

    # ------------------------------------------------------------ paths
    def task_path(self, t: Task) -> Path:
        return self.study_dir / 'tasks' / f'p{t.perm:03d}_f{t.fold:02d}_c{t.config:04d}.npz'

    def fold_path(self, perm: int, fold: int) -> Path:
        return self.study_dir / 'folds' / f'p{perm:03d}_f{fold:02d}.npz'

    def tasks(self, n_perms: int) -> List[Task]:
        return [Task(p, f, c) for p in range(n_perms) for f in range(self.n_folds)
                for c in range(len(self.grid))]

    def is_done(self, t: Task) -> bool:
        return self.fold_path(t.perm, t.fold).exists() or self.task_path(t).exists()

    def seed_for(self, perm: int, fold: int) -> int:
        return derive_seed(self.master_seed, self.dataset, self.prop, perm, fold, 'cv')

    # --------------------------------------------------------- metadata
    def write_metadata(self) -> None:
        meta_path = self.study_dir / 'metadata.json'
        if meta_path.exists():
            return
        save_json_atomic(meta_path, {'study_id': self.study_id, 'fingerprint': self.fingerprint,
                                     **self.config, 'environment': environment(),
                                     'created': time.strftime('%Y-%m-%dT%H:%M:%S%z')})

    # ------------------------------------------------------------- data
    def _load_data(self):
        if self._data is None:
            X, A, perms = load_dataset(self.dataset, self.raw_dir, self.processed_dir)
            num_cv = load_cvsplits(self.dataset, self.n_folds, self.prop, self.processed_dir)
            if len(num_cv) != self.n_folds:
                raise ValueError(f'{self.data_files["cvsplits"]} has {len(num_cv)} folds, '
                                 f'expected {self.n_folds}')
            self._data = (X, A, perms, num_cv)
        return self._data

    # --------------------------------------------------------- training
    def train_task(self, t: Task, setup) -> np.ndarray:
        """Train one configuration on one fold; return curves (n_metrics, n_checkpoints)."""
        if self.model == 'llp':      # the student reads this split's teacher artifacts
            self.Cls.TEACHER_CKPT_PATH = os.path.join(
                self.llp_dir, f'{self.dataset}_prop{self.prop}_perm{t.perm}_ckpt.pt')
            self.Cls.TEACHER_FEAT_PATH = os.path.join(
                self.llp_dir, f'{self.dataset}_prop{self.prop}_perm{t.perm}_feat.pt')
        seed_everything(self.seed_for(t.perm, t.fold))
        curves, logged = train_and_eval(self.Cls, self.grid[t.config], setup, self.n_iter,
                                        self.niter, self.ks, self.filtered)
        if list(logged) != list(self.iters):
            raise RuntimeError(f'unexpected checkpoints {logged[:5]}..., expected {self.iters[:5]}...')
        return np.stack([np.asarray(curves[k], dtype=np.float64) for k in self.keys])

    def save_task(self, t: Task, curves: np.ndarray) -> None:
        save_npz_atomic(self.task_path(t), curves=curves, iters=np.asarray(self.iters),
                        metrics=np.asarray(self.keys))

    def merge_fold(self, perm: int, fold: int) -> bool:
        """Merge a fold's per-configuration files once all exist. Safe to call
        from several jobs at once: each writes identical content atomically."""
        out = self.fold_path(perm, fold)
        if out.exists():
            return True
        paths = [self.task_path(Task(perm, fold, c)) for c in range(len(self.grid))]
        if not all(p.exists() for p in paths):
            return False
        try:
            curves = np.stack([np.load(p)['curves'] for p in paths])
        except FileNotFoundError:          # another job merged and cleaned up first
            return out.exists()
        save_npz_atomic(out, curves=curves, iters=np.asarray(self.iters),
                        metrics=np.asarray(self.keys))
        for p in paths:
            try:
                p.unlink()
            except FileNotFoundError:
                pass
        return True

    def run(self, n_perms: int = 20, shard: int = 0, n_shards: int = 1,
            max_tasks: Optional[int] = None, merge: bool = True, verbose: bool = True) -> int:
        """Run this job's unfinished tasks. Returns how many trainings it ran.
        max_tasks stops early (used by tests to imitate a crash)."""
        self.study_dir.mkdir(parents=True, exist_ok=True)
        self.write_metadata()
        mine = shard_slice(self.tasks(n_perms), shard, n_shards)
        todo = [t for t in mine if not self.is_done(t)]
        if verbose:
            print(f'[cv] {self.study_id} | job {shard + 1}/{n_shards}: {len(mine)} trainings, '
                  f'{len(mine) - len(todo)} already saved, {len(todo)} to run | '
                  f'grid={len(self.grid)} n_iter={self.n_iter} device={self.device}', flush=True)
        trained, setup, setup_key = 0, None, None
        for t in todo:
            if max_tasks is not None and trained >= max_tasks:
                break
            if self.is_done(t):            # another job may have finished it meanwhile
                continue
            if setup_key != (t.perm, t.fold):
                setup = None
                gc.collect()
                if self.device.type == 'cuda':
                    torch.cuda.empty_cache()
                X, A, perms, num_cv = self._load_data()
                Xp, Ap = permute(X, A, perms[:, t.perm])
                setup = build_validation_fold(Xp, Ap, num_cv[t.fold], self.device)
                setup_key = (t.perm, t.fold)
            start = time.perf_counter()
            curves = self.train_task(t, setup)
            self.save_task(t, curves)
            trained += 1
            if verbose:
                print(f'  split {t.perm:2d} fold {t.fold} config {t.config:3d} saved '
                      f'({time.perf_counter() - start:.1f}s)', flush=True)
            if merge:
                self.merge_fold(t.perm, t.fold)
        if merge:
            for p, f in sorted({(t.perm, t.fold) for t in mine}):
                self.merge_fold(p, f)
        return trained

    # ---------------------------------------------------------- reading
    def missing(self, n_perms: int) -> List[Task]:
        return [t for t in self.tasks(n_perms) if not self.is_done(t)]

    def load_scores(self, n_perms: int) -> Tuple[np.ndarray, List[int], List[str]]:
        """All saved validation curves as one array
        S[split, fold, config, metric, checkpoint]."""
        miss = self.missing(n_perms)
        if miss:
            raise MissingTasks(
                f'{len(miss)} of {len(self.tasks(n_perms))} trainings are not saved yet in '
                f'{self.study_dir} (first: split {miss[0].perm}, fold {miss[0].fold}, '
                f'config {miss[0].config}). Run `linkpred cv` with the same settings first.')
        n_cfg = len(self.grid)
        S = np.full((n_perms, self.n_folds, n_cfg, len(self.keys), len(self.iters)), np.nan)
        for p in range(n_perms):
            for f in range(self.n_folds):
                fp = self.fold_path(p, f)
                if fp.exists():
                    S[p, f] = np.load(fp)['curves']
                else:
                    for c in range(n_cfg):
                        S[p, f, c] = np.load(self.task_path(Task(p, f, c)))['curves']
        return S, list(self.iters), list(self.keys)
