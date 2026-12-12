"""
VGAE baseline (Kipf & Welling 2017): two-layer GCN encoder, reconstructs A only.
Symmetric-normalized A + I self-loop. ReLU AFTER propagation (preserves two-hop
expressiveness). Shared first GCN layer feeding separate mu / logvar heads.
"""

from __future__ import annotations
import itertools
from typing import Dict, List

import numpy as np
import torch
import torch.nn.functional as F

from ..base import NeuralLinkPredModel


def xavier(i, o):
    return torch.randn(i, o) * (1.0 / (i / 2.0) ** 0.5)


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


class VGAE(NeuralLinkPredModel):
    N_ITER = {'citeseer': 300, 'cora': 300, 'flickr': 800, 'default': 600}

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'z_dim':       [16, 64],
            'h_dim':       [128, 256],
            'lr':          [1e-3, 5e-3, 1e-2],
            'l2_par':      [0.0],
            'self_weight': [1.0],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]
        #return [{'z_dim': 64, 'h_dim': 128, 'lr': 5e-3, 'l2_par': 0.0, 'self_weight': 1.0}]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        h = int(hparams['h_dim'])
        z = int(hparams['z_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        sw = float(hparams['self_weight'])
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        # shared first GCN layer (X_dim -> h), then separate mu / logvar second layers (h -> z)
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))
        A_tilde = setup.data_A_obs + np.eye(setup.n_A, dtype=int) * sw
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))

    def _Q(self):
        s = self.setup; X = s.t_X_fill
        X_A, X_oX = X[:s.n_A], X[s.n_A:s.n_A + s.n_onlyX]

        # onlyX nodes: MLP with the same weights (no propagation — these nodes have no edges)
        h_oX = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        # onlyA + both nodes: two-layer GCN, ReLU AFTER propagation => relu(AHat X W1) then AHat(.)W2
        h_A = F.relu(self.AHat @ (X_A @ self.Q_W1 + self.Q_b1))
        mu_A = (self.AHat @ h_A) @ self.Q_W2_mu + self.Q_b2_mu
        lv_A = (self.AHat @ h_A) @ self.Q_W2_sigma + self.Q_b2_sigma

        return torch.cat([mu_A, mu_oX], 0), torch.cat([lv_A, lv_oX], 0)

    def _PA(self, z): return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        lA = self._PA(z)[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) - 1.0 - lv)
        l2 = 0.5 * (self.Q_W1.pow(2).sum() + self.Q_W2_mu.pow(2).sum() + self.Q_W2_sigma.pow(2).sum())
        return recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()
