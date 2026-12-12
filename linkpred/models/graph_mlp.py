"""
Graph-MLP (Ncontrast): pure-MLP encoder trained with neighbourhood-contrastive
loss; no graph convolution at inference; SEARCHED grid; 400 iters.

Preserves the exact model structure from Graph-MLP-original/models_new.py
(Mlp -> GMLP) and the Ncontrast loss from Graph-MLP-original/train_new.py.
"""

from __future__ import annotations

import itertools
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Dropout, LayerNorm, Linear

from ..base import NeuralLinkPredModel

def sym_normalize(A_plus_self: np.ndarray) -> np.ndarray:
    """D^{-1/2} (A + self_loop) D1^{-1/2}. The self-loop differs by model, so the
    model adds its own before calling this."""
    d = np.sum(A_plus_self, axis=1)
    d = np.where(d == 0, 1, d) 
    d1 = np.sum(A_plus_self, axis=0)
    d1 = np.where(d1 == 0, 1, d1) 
    d_inv_sqrt = 1.0 / np.power(d, 0.5)
    d1_inv_sqrt = 1.0 / np.power(d1, 0.5)
    return np.matmul(np.matmul(np.diag(d_inv_sqrt), A_plus_self), np.diag(d1_inv_sqrt))

# ---------------------------------------------------------------------------
# Internal helpers — exact copies of models_new.py / train_new.py logic
# ---------------------------------------------------------------------------

class _Mlp(nn.Module):
    # X: n x d
    # X^1 = Dropout(LN(sigma(XW^0))): n x h (W^0: d x h)
    # Z = X^1W^1: n x z (W^1: h x z)

    def __init__(self, input_dim, hid_dim, out_dim, dropout):
        super().__init__()
        self.fc1 = Linear(input_dim, hid_dim)
        self.fc2 = Linear(hid_dim, out_dim)
        self.act_fn = F.gelu
        self._init_weights()
        self.dropout = Dropout(dropout)
        self.layernorm = LayerNorm(hid_dim, eps=1e-6)

    def _init_weights(self):
        nn.init.xavier_uniform_(self.fc1.weight)
        nn.init.xavier_uniform_(self.fc2.weight)
        nn.init.normal_(self.fc1.bias, std=1e-6)
        nn.init.normal_(self.fc2.bias, std=1e-6)

    def forward(self, x):
        x = self.fc1(x)
        x = self.act_fn(x)
        x = self.layernorm(x)
        x = self.dropout(x)
        x = self.fc2(x)
        return x


class _GMLP(nn.Module):
    def __init__(self, nfeat, nhid, out_dim, dropout):
        super().__init__()
        self.mlp = _Mlp(nfeat, nhid, out_dim, dropout)

    def forward(self, x):
        x = self.mlp(x)
        Z = x
        if self.training:
            x_dis = _get_feature_dis(Z)
            return Z, x_dis
        else:
            return Z


def _get_feature_dis(x):
    """
    x:           n x nhid
    x_dis(i,j):  inner product between x(i) and x(j), diagonal zeroed out.
    """
    x_dis = x @ x.T
    mask = torch.eye(x_dis.shape[0], device=x.device)
    x_dis = (1 - mask) * x_dis
    return x_dis


def _get_A_r(A_norm: np.ndarray, r: int) -> np.ndarray:
    """r-th matrix power of the normalised adjacency (r in {1,2,3,4})."""
    if r == 1:
        return A_norm
    elif r == 2:
        return A_norm @ A_norm
    elif r == 3:
        return A_norm @ A_norm @ A_norm
    elif r == 4:
        return A_norm @ A_norm @ A_norm @ A_norm
    else:
        raise ValueError(f"order must be 1-4, got {r}")


# def _Ncontrast(x_dis, adj_label, tau: float = 1.0) -> torch.Tensor:
#     """Neighbourhood-contrastive loss (Ncontrast)."""
#     x_dis = torch.exp(tau * x_dis)
#     x_dis_sum = torch.sum(x_dis, 1)
#     x_dis_sum_pos = torch.sum(x_dis * adj_label, 1)
#     loss = -torch.log(x_dis_sum_pos * (x_dis_sum ** (-1)) + 1e-8).mean()
#     return loss

def _Ncontrast(x_dis, adj_label, tau: float = 1.0) -> torch.Tensor:
    """Numerically stable neighbourhood-contrastive loss."""
    scores = tau * x_dis

    log_den = torch.logsumexp(scores, dim=1)

    log_adj = torch.where(
        adj_label > 0,
        torch.log(adj_label),
        torch.full_like(adj_label, float('-inf')),
    )
    log_num = torch.logsumexp(scores + log_adj, dim=1)

    return -(log_num - log_den).mean()


# ---------------------------------------------------------------------------
# linkpred wrapper
# ---------------------------------------------------------------------------

class GraphMLP(NeuralLinkPredModel):
    """Graph-MLP adapted for cold-start link prediction.

    Training: Ncontrast loss on in-network nodes (id_A), using
    AugNormAdj^order as the soft neighbourhood label.
    Inference: encode all nodes with the frozen MLP; predict
    adjacency as sigmoid(Z @ Z^T).
    """
    #N_ITER = 400
    N_ITER = {'citeseer': 600, 'cora': 600, 'flickr': 800, 'default': 600}

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'lr':           [0.001, 0.01, 0.05],
            'weight_decay': [5e-5, 5e-4, 5e-3],
            'hidden':       [128, 256],
            'out_dim':      [16, 64],
            'order':        [2, 3, 4],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim: int, hparams: Dict, setup):
        super().__init__(X_dim, hparams, setup)
        self.lr           = float(hparams['lr'])
        self.weight_decay = float(hparams['weight_decay'])
        self.alpha        = 1.0
        self.tau          = 1.0
        order             = int(hparams['order'])

        self.gmlp = _GMLP(X_dim, int(hparams['hidden']), int(hparams['out_dim']), dropout=0.6)

        # Pre-compute AugNormAdj^order for in-network nodes (used as adj_label).
        # AugNormAdj = D^{-1/2}(A + I)D^{-1/2}, matching 'AugNormAdj' in utils.py.
        n_A = setup.n_A
        A_norm = sym_normalize(setup.data_A_obs + np.eye(n_A, dtype=float))
        adj_label = _get_A_r(A_norm, order)
        self.register_buffer('t_adj_label',
                            torch.tensor(adj_label, dtype=torch.float32))

    def train_step(self) -> torch.Tensor:
        s = self.setup
        # Train on in-network nodes only (observed edges available)
        X_A = s.t_X_fill[:s.n_A]
        _Z, x_dis = self.gmlp(X_A)          # train mode: returns (Z, x_dis)
        loss = self.alpha * _Ncontrast(x_dis, self.t_adj_label, tau=self.tau)
        # L2 regularisation (equivalent to Adam weight_decay in the original)
        l2 = sum(0.5 * p.pow(2).sum() for p in self.gmlp.parameters())
        return loss + self.weight_decay * l2

    def predict_A(self) -> np.ndarray:
        s = self.setup
        # Encode all in-network + onlyX nodes (eval mode: returns Z only)
        X_all = s.t_X_fill[:s.n_A + s.n_onlyX]
        Z = self.gmlp(X_all)
        return torch.sigmoid(Z @ Z.t()).detach().cpu().numpy()
