"""
Our VGAE (encoder1-nd): reconstructs X and A; MLP/GCN encoder;
degree-scaled self-loop; SEARCHED grid; 1500 iters.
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

def row_normalize(A_plus_self: np.ndarray) -> np.ndarray:
    """D^{-1} (A + self_loop). The self-loop differs by model, so the
    model adds its own before calling this."""
    d = np.sum(A_plus_self, axis=1) + 1
    d_inv = 1.0 / d
    return np.matmul(np.diag(d_inv), A_plus_self)

def _maybe_norm(x, do_norm, scaling):
    """L2-normalize rows and rescale, only if do_norm. Shared by all encoders."""
    return F.normalize(x, p=2, dim=1) * scaling if do_norm else x


# Encoder 1 — restructured: layer = (X@W) -> [norm] -> AHat.  2nd layer: AHat@h@W.
class Ours1(NeuralLinkPredModel):
    N_ITER = {'citeseer': 1200, 'cora': 1600, 'flickr': 400, 'default': 2000}
    TAU2 = 4

    PROP_STEPS = 2       # 1 or 2 hops on the A-side (mu and sigma share this)
    NORMALIZE  = False   # L2-normalize (X@W) before the FIRST propagation (VGNAE order)
    #SCALING    = 1.8
    USE_RELU   = True   # ReLU on the first linear, applied BEFORE normalization

    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                'citeseer': {
                                'z_dim': [16, 64], 
                                'h_dim': [128, 256], 
                                'lr': [1e-3, 5e-3, 1e-2],
                                'l2_par': [1e-2, 1e-1, 1.0], 
                                'self_weight': [1.0, 5.0],
                                #'scaling': [1.0, 1.8, 3.0],
                                                },
                'cora': {
                                'z_dim': [16, 64], 
                                'h_dim': [128, 256], 
                                'lr': [1e-3, 5e-3, 1e-2],
                                'l2_par': [1e-2, 1e-1, 1.0], 
                                'self_weight': [1.0, 5.0],
                                #'scaling': [1.0, 1.8, 3.0],
                                },
                'flickr': {
                                'z_dim': [16, 64], 
                                'h_dim': [128, 256], 
                                'lr': [1e-3, 5e-3, 1e-2],
                                'l2_par': [1e-2, 1e-1, 1.0], 
                                'self_weight': [1.0, 5.0],
                                #'scaling': [1.0, 1.8, 3.0],
                                },

        }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par']); self.lr = float(hparams['lr'])
        self.SCALING = float(hparams.get('scaling', 1.8))
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        # first-layer linear: X_dim -> h (applied BEFORE propagation now)
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        # second-layer linears: h -> z
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs, axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde = setup.data_A_obs + np.diag(sw * deg)
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))

    def _act(self, x):
        return F.relu(x) if self.USE_RELU else x

    def _Q(self):
        s = self.setup
        X = s.t_X_fill
        X_A  = X[:s.n_A, :]
        X_oX = X[s.n_A:s.n_A + s.n_onlyX, :]

        # ---- first layer: linear -> [relu] -> [norm] -> propagate ----
        # # onlyX: isolated, NO propagation (VGNAE treatment of degree-0 nodes)
        # h_oX = _maybe_norm(self._act(X_oX @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)
        # # A-side: propagate after norm
        # h_A_pre = _maybe_norm(self._act(X_A @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)
        # h_A = self.AHat @ h_A_pre

        # onlyX: isolated, NO propagation (VGNAE treatment of degree-0 nodes)
        h_oX = self._act(_maybe_norm(X_oX @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING))
        # A-side: propagate after norm
        h_A_pre = _maybe_norm(X_A @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING)
        h_A = self._act(self.AHat @ h_A_pre)

        # ---- second layer ----
        if self.PROP_STEPS >= 2:
            mu_A = self.AHat @ h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = self.AHat @ h_A @ self.Q_W2_sigma + self.Q_b2_sigma
        else:
            mu_A = h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = h_A @ self.Q_W2_sigma + self.Q_b2_sigma
        # onlyX second layer is always plain linear (never propagates)
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        return torch.cat([mu_A, mu_oX], 0), torch.cat([lv_A, lv_oX], 0)

    def _PA(self, z):
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2
        logits_A = self._PA(z)
        n_oA = s.n_onlyA
        lX = logits_X[n_oA:n_oA + s.n_X, :]; lA = logits_A[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        recon_X = F.binary_cross_entropy_with_logits(lX, s.t_X_obs, reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) / self.TAU2 - 1.0 - lv + np.log(self.TAU2))
        l2 = 0.5 * (self.PX_W1.pow(2).sum() + self.PX_W2.pow(2).sum() + self.Q_W1.pow(2).sum()
                    + self.Q_W2_mu.pow(2).sum() + self.Q_W2_sigma.pow(2).sum())
        return recon_X + recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()


class Ours1_1hop(Ours1):       PROP_STEPS = 1
class Ours1_1hop_norm(Ours1):  PROP_STEPS = 1; NORMALIZE = True
class Ours1_norm(Ours1):       
    NORMALIZE = True
    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                    'citeseer': {
                                    'z_dim': [16, 64], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-3, 5e-3, 1e-2],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [1.0, 1.8, 3.0],
                                                    },
                    'cora': {
                                    'z_dim': [16, 64], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-3, 5e-3, 1e-2],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [1.0, 1.8, 3.0],
                                    },
                    'flickr': {
                                    'z_dim': [8, 16], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-2, 5e-2, 1e-1],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [0.5, 1.0, 1.8],
                                    },
    
            }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out



# Encoder 2 — restructured. First prop uses Aavg (defining, always kept); second uses AHat.
class Ours2(NeuralLinkPredModel):
    N_ITER = {'citeseer': 1200, 'cora': 1000, 'flickr': 400, 'default': 1500}
    TAU2 = 4

    PROP_STEPS = 2       # 1 drops the SECOND (AHat) propagation; Aavg always applied
    NORMALIZE  = False
    #SCALING    = 1.8
    USE_RELU   = True

    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                        'citeseer': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                                        },
                        'cora': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                        },
                        'flickr': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                        },
        
                }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        self.SCALING = float(hparams.get('scaling', 1.8))
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs, axis=1); deg = np.where(deg == 0, 1, deg)
        A_tilde = setup.data_A_obs + np.diag(sw * deg)
        A_avg = setup.data_A_obs + np.diag(sw * deg)
        A_avg = A_avg[:, setup.id_both]
        D = np.sum(A_avg, axis=1); no_link = 1 * (D == 0)
        A_avg = np.concatenate((no_link.reshape(setup.n_A, 1), A_avg), axis=1)
        self.register_buffer('Aavg', torch.tensor(sym_normalize(A_avg), dtype=torch.float32))
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))

    def _act(self, x):
        return F.relu(x) if self.USE_RELU else x

    def _Q(self):
        s = self.setup
        t_X_obs_mean = torch.mean(s.t_X_obs, dim=0, keepdim=True)
        X = torch.cat([t_X_obs_mean, s.t_X_obs], dim=0)
        X_A  = X[:(s.n_both + 1), :]                       # [mean_row; X_both]
        X_oX = X[(s.n_both + 1):s.n_both + 1 + s.n_onlyX, :]

        # # onlyX: isolated, no propagation
        # h_oX = _maybe_norm(self._act(X_oX @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)

        # # A-side first layer: linear -> [relu] -> [norm] -> Aavg propagate (defining step)
        # h_A_pre = _maybe_norm(self._act(X_A @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)
        # h_A = self.Aavg @ h_A_pre

        # onlyX: isolated, no propagation
        h_oX = self._act(_maybe_norm(X_oX @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING))

        # A-side first layer: linear -> [relu] -> [norm] -> Aavg propagate (defining step)
        h_A_pre = _maybe_norm(X_A @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING)
        h_A = self._act(self.Aavg @ h_A_pre)

        # second layer: AHat only if PROP_STEPS==2
        if self.PROP_STEPS >= 2:
            mu_A = self.AHat @ h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = self.AHat @ h_A @ self.Q_W2_sigma + self.Q_b2_sigma
        else:
            mu_A = h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = h_A @ self.Q_W2_sigma + self.Q_b2_sigma
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        return torch.cat([mu_A, mu_oX], 0), torch.cat([lv_A, lv_oX], 0)

    def _PA(self, z):
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2
        logits_A = self._PA(z)
        n_oA = s.n_onlyA
        lX = logits_X[n_oA:n_oA + s.n_X, :]; lA = logits_A[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        recon_X = F.binary_cross_entropy_with_logits(lX, s.t_X_obs, reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) / self.TAU2 - 1.0 - lv + np.log(self.TAU2))
        l2 = 0.5 * (self.PX_W1.pow(2).sum() + self.PX_W2.pow(2).sum() + self.Q_W1.pow(2).sum()
                    + self.Q_W2_mu.pow(2).sum() + self.Q_W2_sigma.pow(2).sum())
        return recon_X + recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()


class Ours2_1hop(Ours2):       PROP_STEPS = 1
class Ours2_1hop_norm(Ours2):  PROP_STEPS = 1; NORMALIZE = True
class Ours2_norm(Ours2):       
    NORMALIZE = True
    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                    'citeseer': {
                                    'z_dim': [16, 64], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-3, 5e-3, 1e-2],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [1.0, 1.8, 3.0],
                                                    },
                    'cora': {
                                    'z_dim': [16, 64], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-3, 5e-3, 1e-2],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [0.5, 1.0, 1.8],
                                    },
                    'flickr': {
                                    'z_dim': [8, 16], 
                                    'h_dim': [128, 256], 
                                    'lr': [1e-2, 5e-2, 1e-1],
                                    'l2_par': [1e-2, 1e-1, 1.0], 
                                    'self_weight': [1.0, 5.0],
                                    'scaling': [0.5, 1.0, 1.8],
                                    },
    
            }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out




# Encoder 3 — restructured. Per-partition propagation; NO PROP_STEPS switch (asymmetric).
class Ours3(NeuralLinkPredModel):
    N_ITER = {'citeseer': 1000, 'cora': 1500, 'flickr': 500, 'default': 1500}
    TAU2 = 4

    NORMALIZE = False    # L2-normalize (X@W) before propagation, both branches
    #SCALING   = 1.8
    USE_RELU  = False

    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                        'citeseer': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                                        },
                        'cora': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                        },
                        'flickr': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        #'scaling': [1.0, 1.8, 3.0],
                                        },
        
                }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par']); self.lr = float(hparams['lr'])
        self.SCALING = float(hparams.get('scaling', 1.8))
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_onlyA)], axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde1 = setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_onlyA)] + np.diag(sw * deg)
        self.register_buffer('AHat_onlyA', torch.tensor(sym_normalize(A_tilde1), dtype=torch.float32))

        deg = np.sum(setup.data_A_obs[np.ix_(setup.id_both, setup.id_both)], axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde2 = setup.data_A_obs[np.ix_(setup.id_both, setup.id_both)] + np.diag(sw * deg)
        self.register_buffer('AHat_both', torch.tensor(sym_normalize(A_tilde2), dtype=torch.float32))

        A_avg = setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_both)]
        D = np.sum(A_avg, axis=1); no_link = 1 * (D == 0)
        A_avg = np.concatenate((no_link.reshape(setup.n_onlyA, 1), A_avg), axis=1)
        self.register_buffer('Aavg', torch.tensor(sym_normalize(A_avg), dtype=torch.float32))

    def _act(self, x):
        return F.relu(x) if self.USE_RELU else x

    def _Q(self):
        s = self.setup
        X = s.t_X_obs
        X_both = X[:s.n_both, :]
        X_oX   = X[s.n_both:s.n_both + s.n_onlyX, :]

        # onlyX: isolated
        #h_oX = _maybe_norm(self._act(X_oX @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)
        h_oX = self._act(_maybe_norm(X_oX @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING))
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        # both/onlyA first-layer pre-propagation representation: linear -> [relu] -> [norm]
        #h_both_pre = _maybe_norm(self._act(X_both @ self.Q_W1 + self.Q_b1), self.NORMALIZE, self.SCALING)
        h_both_pre = _maybe_norm(X_both @ self.Q_W1 + self.Q_b1, self.NORMALIZE, self.SCALING)

        # onlyA bootstrap from both's pre-prop representation (mean fallback), then Aavg propagate
        h_avg  = torch.mean(h_both_pre, dim=0)
        h_more = torch.cat([h_avg.unsqueeze(0), h_both_pre], dim=0)
        h_onlyA = self._act(self.Aavg @ h_more)

        # second-layer propagation, per partition (kept, as in original Ours3)
        mu_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_mu + self.Q_b2_mu
        lv_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_sigma + self.Q_b2_sigma
        mu_both = self.AHat_both @ h_both_pre @ self.Q_W2_mu + self.Q_b2_mu
        lv_both = self.AHat_both @ h_both_pre @ self.Q_W2_sigma + self.Q_b2_sigma

        return (torch.cat([mu_oA, mu_both, mu_oX], 0),
                torch.cat([lv_oA, lv_both, lv_oX], 0))

    def _PA(self, z):
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2
        logits_A = self._PA(z)
        n_oA = len(s.id_onlyA)
        lX = logits_X[n_oA:n_oA + len(s.id_X), :]; lA = logits_A[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        recon_X = F.binary_cross_entropy_with_logits(lX, s.t_X_obs, reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) / self.TAU2 - 1.0 - lv + np.log(self.TAU2))
        l2 = 0.5 * (self.PX_W1.pow(2).sum() + self.PX_W2.pow(2).sum() + self.Q_W1.pow(2).sum()
                    + self.Q_W2_mu.pow(2).sum() + self.Q_W2_sigma.pow(2).sum())
        return recon_X + recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()


class Ours3_norm(Ours3):  
    NORMALIZE = True
    @classmethod
    def hparam_grid(cls) -> Dict[str, List[Dict]]:
        grid = {
                        'citeseer': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        'scaling': [4.0, 6.0, 8.0], # 1.8, 3, 4
                                                        },
                        'cora': {
                                        'z_dim': [16, 64], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-3, 5e-3, 1e-2],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        'scaling': [4.0, 6.0, 8.0], # 1, 1.8, 3
                                        },
                        'flickr': {
                                        'z_dim': [8, 16], 
                                        'h_dim': [128, 256], 
                                        'lr': [1e-2, 5e-2, 1e-1],
                                        'l2_par': [1e-2, 1e-1, 1.0], 
                                        'self_weight': [1.0, 5.0],
                                        'scaling': [0.5, 1.0, 1.8],
                                        },
        
                }
        out = {}
        for ds, g in grid.items():
            keys = list(g)
            out[ds] = [dict(zip(keys, v)) for v in itertools.product(*g.values())]
        return out
    
    