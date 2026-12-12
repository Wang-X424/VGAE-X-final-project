"""Shared fixtures: a small synthetic network written in the pipeline's file layout."""

from __future__ import annotations

import pytest
import torch

from linkpred.engine import CVStudy
from linkpred.synthetic import write_dataset

DATASET, PROP, N_FOLDS, N_PERMS = 'synthetic', '30-40-30-0', 3, 2


@pytest.fixture(scope='session')
def synth(tmp_path_factory):
    root = tmp_path_factory.mktemp('synthetic')
    dirs = write_dataset(str(root), DATASET, n_nodes=60, n_groups=3, n_features=20,
                         n_perms=N_PERMS, prop=PROP, n_folds=N_FOLDS, seed=0)
    return {'root': root, **dirs}


@pytest.fixture
def make_study(synth, tmp_path):
    """Small CPU study: 3 configurations x 3 folds x 2 splits = 18 trainings."""
    def _make(model='vgnae', results_dir=None, **kw):
        opts = dict(n_iter=20, step=10, max_configs=3)
        opts.update(kw)
        return CVStudy(model, DATASET, PROP, N_FOLDS, raw_dir=synth['raw_dir'],
                       processed_dir=synth['processed_dir'],
                       results_dir=str(results_dir or tmp_path / 'results'),
                       device=torch.device('cpu'), **opts)
    return _make
