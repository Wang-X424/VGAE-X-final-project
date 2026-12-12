"""Selection equivalence: the new `linkpred select` chooses exactly what the
original select_hparams.py chose from the same validation curves, so results
selected with the old code remain valid."""

from __future__ import annotations

import json

import numpy as np
import pytest

from linkpred import selection
from linkpred.train import metric_keys, make_niter

from conftest import N_PERMS
from reference_select_hparams import original_select

RULES = [('avg_ap', None, 0), ('avg_auc', None, 0), ('hits20', None, 0),
         ('avg_ap', 2, 0), ('avg_ap', None, 40), ('all_ap', 3, 20)]


def _dump(per_perm):
    return json.dumps(per_perm, sort_keys=True)


@pytest.mark.parametrize('primary,patience,min_iter', RULES)
def test_same_choice_on_random_curves(primary, patience, min_iter):
    rng = np.random.default_rng(0)
    ks = (10, 20)
    keys = metric_keys(ks)
    niter = make_niter(200, 10)
    grid = [{'lr': lr, 'z_dim': z} for lr in (0.001, 0.01) for z in (16, 32, 64)]
    S = rng.random((4, 5, len(grid), len(keys), len(niter)))
    S[rng.random(S.shape) < 0.05] = np.nan                         # missing values, as in real runs
    old = original_select(S, niter, keys, grid, primary, patience, min_iter, ks)
    new = selection.select_from_scores(S, niter, keys, grid, primary, patience, min_iter, ks)
    assert _dump(new) == _dump(old)


def test_same_choice_on_real_training_curves(make_study, tmp_path):
    study = make_study()
    study.run(N_PERMS, verbose=False)
    S, iters, keys = study.load_scores(N_PERMS)
    for primary, patience, min_iter in RULES:
        old = original_select(S, study.niter, keys, study.grid, primary, patience, min_iter,
                              study.ks)
        new = selection.select_from_scores(S, iters, keys, study.grid, primary, patience,
                                           min_iter, study.ks)
        assert _dump(new) == _dump(old)


def test_select_writes_the_original_file_format(make_study, tmp_path):
    study = make_study()
    study.run(N_PERMS, verbose=False)
    out = selection.run(study, N_PERMS, hparams_dir=str(tmp_path / 'hparams'), verbose=False)
    path = selection.hparams_path(study.dataset, study.prop, study.model, study.n_folds,
                                  str(tmp_path / 'hparams'))
    saved = json.loads(open(path).read())
    assert saved == json.loads(json.dumps(out))
    assert len(saved['per_perm']) == N_PERMS
    for entry in saved['per_perm']:
        assert set(entry['best_iter']) == {'auc', 'ap', 'hits10', 'hits20'}
        assert set(entry['val']) == set(entry['best_iter'])
    for key in ('model', 'dataset', 'prop', 'n_folds', 'n_perms', 'n_iter', 'ks', 'primary',
                'patience', 'min_iter', 'filtered'):
        assert key in saved['meta']                                # every original meta field
