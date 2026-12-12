"""Engine tests: fixed seeds, any number of jobs, resuming, merging, provenance."""

from __future__ import annotations

import json

import numpy as np
import pytest

from linkpred.engine import MissingTasks, Task, shard_slice
from linkpred.preprocess import build_validation_fold, load_cvsplits, load_dataset, permute
from linkpred.provenance import derive_seed

from conftest import DATASET, N_FOLDS, N_PERMS, PROP


@pytest.fixture
def full_scores(make_study, tmp_path):
    """Reference: the whole study run in one job, in order."""
    study = make_study(results_dir=tmp_path / 'reference')
    assert study.run(N_PERMS, verbose=False) == len(study.tasks(N_PERMS))
    return study.load_scores(N_PERMS)[0]


def _setup(study, perm, fold):
    X, A, perms = load_dataset(DATASET, study.raw_dir, study.processed_dir)
    folds = load_cvsplits(DATASET, N_FOLDS, PROP, study.processed_dir)
    Xp, Ap = permute(X, A, perms[:, perm])
    return build_validation_fold(Xp, Ap, folds[fold], study.device)


def test_same_training_twice_gives_identical_curves(make_study):
    study = make_study()
    setup = _setup(study, 0, 1)
    a = study.train_task(Task(0, 1, 2), setup)
    b = study.train_task(Task(0, 1, 2), setup)
    assert np.array_equal(a, b, equal_nan=True)


def test_seed_depends_only_on_identity():
    assert derive_seed(7, 'cora', '30-40-30-0', 3, 1, 'cv') == \
        derive_seed(7, 'cora', '30-40-30-0', 3, 1, 'cv')
    seeds = {derive_seed(7, 'cora', '30-40-30-0', p, f, 'cv') for p in range(20) for f in range(5)}
    assert len(seeds) == 100                                    # every split and fold differs
    assert derive_seed(7, 'cora', '30-40-30-0', 0, 0, 'cv') != \
        derive_seed(8, 'cora', '30-40-30-0', 0, 0, 'cv')        # master seed matters


def test_shard_slices_cover_every_task_once():
    tasks = [Task(p, f, c) for p in range(4) for f in range(5) for c in range(7)]
    for n in (1, 2, 3, 7, 200):
        parts = [shard_slice(tasks, i, n) for i in range(n)]
        assert sum(parts, []) == tasks


def test_number_of_jobs_does_not_change_results(make_study, tmp_path, full_scores):
    study = make_study(results_dir=tmp_path / 'three_jobs')
    for i in range(3):
        study.run(N_PERMS, shard=i, n_shards=3, verbose=False)
    S3 = study.load_scores(N_PERMS)[0]
    assert np.array_equal(S3, full_scores, equal_nan=True)


def test_resume_after_a_crash(make_study, tmp_path, full_scores):
    study = make_study(results_dir=tmp_path / 'crashed')
    total = len(study.tasks(N_PERMS))
    assert study.run(N_PERMS, max_tasks=5, verbose=False) == 5     # "crash" after 5 trainings
    assert len(study.missing(N_PERMS)) == total - 5
    with pytest.raises(MissingTasks):
        study.load_scores(N_PERMS)
    assert study.run(N_PERMS, verbose=False) == total - 5          # only the rest is trained
    assert study.run(N_PERMS, verbose=False) == 0                  # nothing left
    assert np.array_equal(study.load_scores(N_PERMS)[0], full_scores, equal_nan=True)


def test_merging_keeps_the_same_numbers(make_study, tmp_path, full_scores):
    study = make_study(results_dir=tmp_path / 'unmerged')
    study.run(N_PERMS, merge=False, verbose=False)
    n_tasks = len(study.tasks(N_PERMS))
    assert len(list((study.study_dir / 'tasks').glob('*.npz'))) == n_tasks
    unmerged = study.load_scores(N_PERMS)[0]
    assert np.array_equal(unmerged, full_scores, equal_nan=True)

    assert study.run(N_PERMS, verbose=False) == 0                  # merges, trains nothing
    assert len(list((study.study_dir / 'tasks').glob('*.npz'))) == 0
    assert len(list((study.study_dir / 'folds').glob('*.npz'))) == N_PERMS * N_FOLDS
    assert np.array_equal(study.load_scores(N_PERMS)[0], unmerged, equal_nan=True)


def test_fingerprint_names_the_settings(make_study):
    a, b = make_study(), make_study()
    assert a.study_dir == b.study_dir                              # same settings, same folder
    assert make_study(max_configs=2).fingerprint != a.fingerprint  # other grid
    assert make_study(n_iter=30).fingerprint != a.fingerprint      # other training length
    assert make_study(master_seed=1).fingerprint != a.fingerprint  # other seed


def test_metadata_records_settings_and_environment(make_study):
    study = make_study()
    study.run(1, max_tasks=1, verbose=False)
    meta = json.loads((study.study_dir / 'metadata.json').read_text())
    assert meta['fingerprint'] == study.fingerprint
    assert meta['grid'] == study.grid
    assert {'python', 'numpy', 'torch', 'device'} <= set(meta['environment'])
    assert 'linkpred/train.py' in meta['source_sha256']
    assert set(meta['data_sha256']) == {'covariates', 'network', 'permutations', 'cvsplits'}
