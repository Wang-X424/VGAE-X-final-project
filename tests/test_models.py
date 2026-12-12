"""Interface test: every registered model builds, trains briefly and predicts.

Runs on a 60-node synthetic network on CPU. A model whose optional package is
not installed (scipy, scikit-learn, torch_geometric, torch_cluster) is skipped
with the package named in the reason.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from linkpred.models import MODELS, _REGISTRY
from linkpred.preprocess import build_validation_fold, load_cvsplits, load_dataset, permute
from linkpred.provenance import seed_everything

from conftest import DATASET, N_FOLDS, PROP


def _grid(Cls):
    for ds in (DATASET, 'default', 'cora'):
        try:
            return Cls.grid_for(ds)
        except KeyError:
            continue
    raise KeyError('no usable grid')


@pytest.mark.parametrize('name', list(_REGISTRY))
def test_model_interface(name, synth):
    try:
        Cls = MODELS[name]
    except ImportError as e:
        pytest.skip(f'optional package not installed: {e.name}')
    if name == 'llp':
        pytest.skip('the LLP student needs artifacts written by a full llp_teacher run')

    X, A, perms = load_dataset(DATASET, synth['raw_dir'], synth['processed_dir'])
    folds = load_cvsplits(DATASET, N_FOLDS, PROP, synth['processed_dir'])
    Xp, Ap = permute(X, A, perms[:, 0])
    setup = build_validation_fold(Xp, Ap, folds[0], torch.device('cpu'))
    hp = _grid(Cls)[0]

    seed_everything(0)
    if getattr(Cls, 'GRADIENT_BASED', True):
        model = Cls(setup.X_dim, hp, setup)
        opt = torch.optim.Adam(model.parameters(), lr=model.lr)
        for _ in range(2):
            model.train(); opt.zero_grad()
            loss = model.train_step()
            assert torch.isfinite(loss), 'training loss is not finite'
            loss.backward(); opt.step()
        model.eval()
        with torch.no_grad():
            A_pred = model.predict_A()
    else:
        model = Cls(setup.X_dim, hp, setup)
        model.fit()
        A_pred = model.predict_A()

    A_pred = np.asarray(A_pred)
    assert A_pred.ndim == 2
    block = A_pred[np.ix_(setup.id_eval, setup.id_A)]   # the block every metric scores
    assert block.shape == (len(setup.id_eval), len(setup.id_A))
    assert np.isfinite(block).all(), 'predictions contain missing or infinite values'
