"""
Training + Evaluation loop. (checkpoints)

Drives any model that satisfies the base contract. There are TWO procedures,
chosen by the model's GRADIENT_BASED flag (set in base.py):

  GRADIENT_BASED == True   (NeuralLinkPredModel)
      build Adam over model.parameters(), run the iterate loop, and evaluate at
      the scheduled checkpoints via train_step() + predict_A().

  GRADIENT_BASED == False  (ClassicalLinkPredModel)
      no optimizer, no loop: call fit() once, then evaluate predict_A() at a
      single checkpoint (logged iteration 0).

Both procedures score the same quantity (id_eval -> id_A) with the same metric
helpers, so everything downstream (select_hparams, run_main) is identical for
both families. The only model-specific calls are train_step(), fit(), predict_A().
"""

from __future__ import annotations

from typing import Callable, Dict, List, Optional, Sequence, Tuple, Type

import numpy as np
import torch
import copy

from .base import BaseLinkPredModel, Setup
from .metrics import (gpu_avg_row_auc, gpu_all_auc, gpu_avg_row_ap, gpu_all_ap,
                      gpu_hits_at_k)


def metric_keys(ks: Sequence[int]) -> List[str]:
    return ['avg_auc', 'all_auc', 'avg_ap', 'all_ap'] + [f'hits{k}' for k in ks]


def make_niter(n_iter: int, step: int = 50) -> List[int]:
    """Checkpoint schedule."""
    return [int(x) for x in np.insert(np.arange(step - 1, n_iter, step), 0, 0)]


def _eval_point(truth: torch.Tensor, A_pred: np.ndarray, setup: Setup,
                ks: Sequence[int], filtered: bool, device) -> Dict[str, float]:
    """Score one predicted adjacency on the held-out block. Shared by both
    procedures."""
    pred = torch.as_tensor(A_pred[np.ix_(setup.id_eval, setup.id_A)],
                           dtype=torch.float32, device=device)
    point = {
        'avg_auc': gpu_avg_row_auc(truth, pred),
        'all_auc': gpu_all_auc(truth, pred),
        'avg_ap':  gpu_avg_row_ap(truth, pred),
        'all_ap':  gpu_all_ap(truth, pred),
    }
    for k in ks:
        point[f'hits{k}'] = gpu_hits_at_k(truth, pred, k, filtered)
    return point


def _truth_tensor(setup: Setup, device) -> torch.Tensor:
    return torch.tensor(setup.data_A_all[np.ix_(setup.id_eval, setup.id_A)],
                        dtype=torch.float32, device=device)


# Gradient-based (neural) models
def _train_eval_gradient(model_cls: Type[BaseLinkPredModel], hparams: Dict, setup: Setup,
                         n_iter: int, niter: Sequence[int],
                         ks: Sequence[int], filtered: bool,
                         post_train_fn: Optional[Callable] = None, save_iter=None
                         ) -> Tuple[Dict[str, np.ndarray], List[int]]:
    device = setup.device
    model = model_cls(setup.X_dim, hparams, setup).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=model.lr)

    truth = _truth_tensor(setup, device)
    keys = metric_keys(ks)
    logged = [it for it in niter if it < n_iter]
    pos = {it: j for j, it in enumerate(logged)}
    curves = {k: np.full(len(logged), np.nan) for k in keys}

    saved_state = None 

    for it in range(n_iter):
        model.train(); opt.zero_grad()
        loss = model.train_step()
        loss.backward(); opt.step()
        if save_iter is not None and it == save_iter:
            saved_state = copy.deepcopy(model.state_dict())
        if it in pos:
            model.eval()
            with torch.no_grad():
                A_pred = model.predict_A()
            point = _eval_point(truth, A_pred, setup, ks, filtered, device)
            j = pos[it]
            for k in keys:
                curves[k][j] = point[k]

    if post_train_fn is not None:
        if saved_state is not None:
            model.load_state_dict(saved_state)
        post_train_fn(model)

    return curves, logged



# Non-gradient (classical / closed-form) models
def _fit_eval_classical(model_cls: Type[BaseLinkPredModel], hparams: Dict, setup: Setup,
                        ks: Sequence[int], filtered: bool
                        ) -> Tuple[Dict[str, np.ndarray], List[int]]:
    device = setup.device
    model = model_cls(setup.X_dim, hparams, setup)   # not a Module: no .to(device)
    model.fit()                                       # one closed-form estimate, no loop
    A_pred = model.predict_A()

    truth = _truth_tensor(setup, device)
    point = _eval_point(truth, A_pred, setup, ks, filtered, device)

    # single checkpoint, logged as iteration 0
    logged = [0]
    curves = {k: np.array([point[k]], dtype=float) for k in metric_keys(ks)}
    return curves, logged


# Dispatcher
def train_and_eval(model_cls: Type[BaseLinkPredModel], hparams: Dict, setup: Setup,
                   n_iter: int, niter: Sequence[int],
                   ks: Sequence[int],
                   filtered: bool = False,
                   post_train_fn: Optional[Callable] = None, save_iter=None
                   ) -> Tuple[Dict[str, np.ndarray], List[int]]:
    if getattr(model_cls, 'GRADIENT_BASED', True):
        return _train_eval_gradient(model_cls, hparams, setup, n_iter, niter, ks, filtered,
                                    post_train_fn=post_train_fn, save_iter=save_iter)
    return _fit_eval_classical(model_cls, hparams, setup, ks, filtered)
