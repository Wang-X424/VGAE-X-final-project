"""
Our GVAE (encoder1-nd): reconstructs X and A; MLP/GCN encoder;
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


# Encoder 1
class Ours1(NeuralLinkPredModel):
    N_ITER = {'citeseer': 2000, 'cora': 2400, 'flickr': 500, 'default': 2000}
    TAU2 = 4


    # --- architecture switches (class-level) ---
    PROP_STEPS   = 2       # A-side propagation hops, shared by mu and sigma.
                           # 2 = original; 1 drops the 2nd-layer propagation.
    NORMALIZE_MU = False   # L2-normalize the final mu embedding (VGNAE-inspired,
                           # NOTE: applied post-propagation, not mid-layer as in
                           # VGNAE proper -- see comment in _Q).
    SCALING      = 1.8     # scaling s applied with normalization; only used
                           # when NORMALIZE_MU. Interacts with PA_dens bias.
    NORM_ONLYX   = True    # also normalize the onlyX branch's mu, so both
                           # branches live on the same sphere (scale alignment).


    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'z_dim':       [16, 64],
            'h_dim':       [128, 256], 
            'lr':          [1e-3, 5e-3, 1e-2],
            'l2_par':      [1e-2, 1e-1, 1.0],
            'self_weight': [1.0, 5.0],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs, axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde = setup.data_A_obs + np.diag(sw * deg)
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))

    # def _Q(self):
    #     s = self.setup
    #     X = s.t_X_fill
    #     X_A = X[:s.n_A, :]
    #     X_oX = X[s.n_A:s.n_A + s.n_onlyX, :]
    #     h_oX = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
    #     mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma
    #     h_A = F.relu((self.AHat @ X_A) @ self.Q_W1 + self.Q_b1)
    #     mu_A = (self.AHat @ h_A) @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_A = (self.AHat @ h_A) @ self.Q_W2_sigma + self.Q_b2_sigma
    #     return torch.cat([mu_A, mu_oX], 0), torch.cat([lv_A, lv_oX], 0)

    def _Q(self):
        s = self.setup
        X = s.t_X_fill
        X_A  = X[:s.n_A, :]
        X_oX = X[s.n_A:s.n_A + s.n_onlyX, :]

        # ---- onlyX branch: pure MLP, no propagation regardless of PROP_STEPS ----
        h_oX  = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        # ---- A-side branch ----
        # first stage: one propagation is folded into the first layer (your
        # original design: AHat @ X then W1). This is kept for both settings.
        h_A = F.relu((self.AHat @ X_A) @ self.Q_W1 + self.Q_b1)

        # second stage: propagate again only when PROP_STEPS == 2.
        if self.PROP_STEPS >= 2:
            mu_A = (self.AHat @ h_A) @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = (self.AHat @ h_A) @ self.Q_W2_sigma + self.Q_b2_sigma
        else:  # PROP_STEPS == 1: second layer is plain linear, no aggregation
            mu_A = h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = h_A @ self.Q_W2_sigma + self.Q_b2_sigma

        mu = torch.cat([mu_A, mu_oX], 0)
        lv = torch.cat([lv_A, lv_oX], 0)

        # ---- optional L2 normalization of mu (both branches) ----
        # NOTE: VGNAE normalizes BEFORE propagation (linear -> normalize*s ->
        # propagate). Here we normalize the FINAL mu for minimal code change;
        # this is an approximation, not a strict reproduction of VGNAE.
        if self.NORMALIZE_MU:
            if self.NORM_ONLYX:
                mu = F.normalize(mu, p=2, dim=1) * self.SCALING
            else:
                # normalize only the A-side rows, leave onlyX untouched
                mu_A_n = F.normalize(mu[:s.n_A], p=2, dim=1) * self.SCALING
                mu = torch.cat([mu_A_n, mu[s.n_A:]], 0)

        return mu, lv

    def _PA(self, z): 
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2 # logit of P(X|Z)
        logits_A = self._PA(z)
        n_oA = s.n_onlyA
        lX = logits_X[n_oA:n_oA + s.n_X, :]
        lA = logits_A[:s.n_A, :s.n_A]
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
class Ours1_norm(Ours1):       NORMALIZE_MU = True
class Ours1_1hop_norm(Ours1):  PROP_STEPS = 1; NORMALIZE_MU = True




# Encoder 2
class Ours2(NeuralLinkPredModel):
    N_ITER = {'citeseer': 1500, 'cora': 2000, 'flickr': 500, 'default': 2000}
    TAU2 = 4


    # --- architecture switches (class-level) ---
    PROP_STEPS   = 2       # A-side hops, shared by mu and sigma.
                           # NOTE (Ours2-specific): the FIRST propagation uses
                           # Aavg (both -> id_A feature averaging) and is the
                           # defining step of Encoder 2 -- it is ALWAYS kept.
                           # PROP_STEPS=1 drops only the SECOND (AHat) propagation.
    NORMALIZE_MU = False   # L2-normalize final mu (VGNAE-inspired, post-prop
                           # approximation -- see comment in _Q).
    SCALING      = 1.8     # scaling s with normalization; only used if NORMALIZE_MU.
    NORM_ONLYX   = True    # normalize onlyX branch too (same-sphere alignment).

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'z_dim':       [16, 64],
            'h_dim':       [128, 256], 
            'lr':          [1e-3, 5e-3, 1e-2],
            'l2_par':      [1e-2, 1e-1, 1.0],
            'self_weight': [1.0, 5.0],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs, axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde = setup.data_A_obs + np.diag(sw * deg)
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))
        # network between id_A and id_both, for first layer averaging
        A_avg = setup.data_A_obs + np.diag(sw * deg)
        A_avg = A_avg[:, setup.id_both]
        D = np.sum(A_avg, axis=1)
        no_link = 1 * (D == 0)
        A_avg = np.concatenate((no_link.reshape(setup.n_A, 1), A_avg), axis=1)
        self.register_buffer('Aavg', torch.tensor(sym_normalize(A_avg), dtype=torch.float32)) # or row_normalize?

    # def _Q(self):
    #     s = self.setup
    #     # X = s.t_X_fill
    #     t_X_obs_mean = torch.mean(s.t_X_obs, dim=0, keepdim=True)
    #     X = torch.cat([t_X_obs_mean, s.t_X_obs], dim=0)
    #     X_A = X[:(s.n_both + 1), :] ### X_both
    #     X_oX = X[(s.n_both + 1):s.n_both + 1 + s.n_onlyX, :]
    #     h_oX = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
    #     mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma
    #     h_A = F.relu((self.Aavg @ X_A) @ self.Q_W1 + self.Q_b1)
    #     mu_A = (self.AHat @ h_A) @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_A = (self.AHat @ h_A) @ self.Q_W2_sigma + self.Q_b2_sigma
    #     return torch.cat([mu_A, mu_oX], 0), torch.cat([lv_A, lv_oX], 0)

    def _Q(self):
        s = self.setup
        t_X_obs_mean = torch.mean(s.t_X_obs, dim=0, keepdim=True)
        X = torch.cat([t_X_obs_mean, s.t_X_obs], dim=0)
        X_A  = X[:(s.n_both + 1), :]                       ### X_both (+ mean row)
        X_oX = X[(s.n_both + 1):s.n_both + 1 + s.n_onlyX, :]

        # ---- onlyX branch: pure MLP, no propagation ----
        h_oX  = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        # ---- A-side branch ----
        # first propagation (Aavg): defining step of Encoder 2, ALWAYS applied.
        h_A = F.relu((self.Aavg @ X_A) @ self.Q_W1 + self.Q_b1)

        # second propagation (AHat): only when PROP_STEPS >= 2.
        if self.PROP_STEPS >= 2:
            mu_A = (self.AHat @ h_A) @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = (self.AHat @ h_A) @ self.Q_W2_sigma + self.Q_b2_sigma
        else:  # PROP_STEPS == 1: second layer is plain linear, no AHat aggregation
            mu_A = h_A @ self.Q_W2_mu + self.Q_b2_mu
            lv_A = h_A @ self.Q_W2_sigma + self.Q_b2_sigma

        mu = torch.cat([mu_A, mu_oX], 0)
        lv = torch.cat([lv_A, lv_oX], 0)

        # ---- optional L2 normalization of mu (post-propagation approximation) ----
        # NOTE: VGNAE normalizes BEFORE propagation; here we normalize the FINAL
        # mu for minimal code change. Not a strict VGNAE reproduction.
        if self.NORMALIZE_MU:
            if self.NORM_ONLYX:
                mu = F.normalize(mu, p=2, dim=1) * self.SCALING
            else:
                mu_A_n = F.normalize(mu[:s.n_A], p=2, dim=1) * self.SCALING
                mu = torch.cat([mu_A_n, mu[s.n_A:]], 0)

        return mu, lv


    def _PA(self, z): 
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2
        logits_A = self._PA(z)
        n_oA = s.n_onlyA
        lX = logits_X[n_oA:n_oA + s.n_X, :]
        lA = logits_A[:s.n_A, :s.n_A]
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
class Ours2_norm(Ours2):       NORMALIZE_MU = True
class Ours2_1hop_norm(Ours2):  PROP_STEPS = 1; NORMALIZE_MU = True





 # Encoder 3
class Ours3(NeuralLinkPredModel):
    N_ITER = {'citeseer': 1500, 'cora': 2200, 'flickr': 600, 'default': 2000}
    TAU2 = 4

    # --- architecture switches (class-level) ---
    # NOTE (Ours3-specific): Ours3 does NOT expose PROP_STEPS. Its propagation
    # is per-partition and asymmetric (both = 1 hop via AHat_both; onlyA = 2 hops
    # via Aavg then AHat_onlyA), each with its own matrix. A single global hop
    # switch cannot express that without destroying the encoder's defining
    # structure. To compare against a shallower model, use Ours1_1hop.
    NORMALIZE_MU = False   # L2-normalize final mu (VGNAE-inspired, post-prop
                           # approximation -- see comment in _Q).
    SCALING      = 1.8     # scaling s with normalization; only used if NORMALIZE_MU.
    NORM_ONLYX   = True    # normalize onlyX branch too (same-sphere alignment).

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'z_dim':       [16, 64],
            'h_dim':       [128, 256], 
            'lr':          [1e-3, 5e-3, 1e-2],
            'l2_par':      [1e-2, 1e-1, 1.0],
            'self_weight': [1.0, 5.0],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        sw = float(hparams['self_weight'])

        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))
        self.Q_W1 = torch.nn.Parameter(xavier(X_dim, h)); self.Q_b1 = torch.nn.Parameter(torch.zeros(h))
        self.Q_W2_mu = torch.nn.Parameter(xavier(h, z)); self.Q_b2_mu = torch.nn.Parameter(torch.zeros(z))
        self.Q_W2_sigma = torch.nn.Parameter(xavier(h, z)); self.Q_b2_sigma = torch.nn.Parameter(torch.zeros(z))

        # network between id_onlyA, for averaging
        deg = np.sum(setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_onlyA)], axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde1 = setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_onlyA)] + np.diag(sw * deg)
        self.register_buffer('AHat_onlyA', torch.tensor(sym_normalize(A_tilde1), dtype=torch.float32))

        # network between id_both, for averaging
        deg = np.sum(setup.data_A_obs[np.ix_(setup.id_both, setup.id_both)], axis=1)
        deg = np.where(deg == 0, 1, deg) # turn 0 into 1
        A_tilde2 = setup.data_A_obs[np.ix_(setup.id_both, setup.id_both)] + np.diag(sw * deg)
        self.register_buffer('AHat_both', torch.tensor(sym_normalize(A_tilde2), dtype=torch.float32))

        # network between id_onlyA and id_both, for averaging
        A_avg = setup.data_A_obs[np.ix_(setup.id_onlyA, setup.id_both)]
        D = np.sum(A_avg, axis=1)
        no_link = 1 * (D == 0)
        A_avg = np.concatenate((no_link.reshape(setup.n_onlyA, 1), A_avg), axis=1)
        self.register_buffer('Aavg', torch.tensor(sym_normalize(A_avg), dtype=torch.float32)) # or row_normalize?
        

    # def _Q(self):
    #     s = self.setup
    #     # X = s.t_X_fill
    #     X = s.t_X_obs
    #     X_both = X[:s.n_both, :]
    #     X_oX = X[s.n_both:s.n_both + s.n_onlyX, :]

    #     # for id_onlyX nodes
    #     h_oX = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
    #     mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

    #     # for id_onlyA and id_both nodes
    #     h_both = F.relu(X_both @ self.Q_W1 + self.Q_b1)
    #     h_avg = torch.mean(h_both, dim=0) #this version average id_both, not involving id_onlyX
    #     h_more = torch.cat([h_avg.unsqueeze(0), h_both], dim=0)
    #     h_onlyA = self.Aavg @ h_more
    
    #     mu_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_sigma + self.Q_b2_sigma
    
    #     mu_both = self.AHat_both @ h_both @ self.Q_W2_mu + self.Q_b2_mu
    #     lv_both = self.AHat_both @ h_both @ self.Q_W2_sigma + self.Q_b2_sigma
    
    #     return torch.cat([mu_oA, mu_both, mu_oX], 0), torch.cat([lv_oA, lv_both, lv_oX], 0)


    def _Q(self):
        s = self.setup
        X = s.t_X_obs
        X_both = X[:s.n_both, :]
        X_oX = X[s.n_both:s.n_both + s.n_onlyX, :]

        # ---- onlyX branch: pure MLP, no propagation ----
        h_oX = F.relu(X_oX @ self.Q_W1 + self.Q_b1)
        mu_oX = h_oX @ self.Q_W2_mu + self.Q_b2_mu
        lv_oX = h_oX @ self.Q_W2_sigma + self.Q_b2_sigma

        # ---- both / onlyA branch ----
        h_both = F.relu(X_both @ self.Q_W1 + self.Q_b1)
        h_avg = torch.mean(h_both, dim=0)   # average id_both, not involving id_onlyX
        h_more = torch.cat([h_avg.unsqueeze(0), h_both], dim=0)
        h_onlyA = self.Aavg @ h_more

        # both: 1-hop (AHat_both). onlyA: 2-hop (Aavg above, then AHat_onlyA).
        # --- If you choose PROP_STEPS definition A (drop internal propagation),
        #     replace the four lines below with:
        #        mu_oA   = h_onlyA @ self.Q_W2_mu + self.Q_b2_mu
        #        lv_oA   = h_onlyA @ self.Q_W2_sigma + self.Q_b2_sigma
        #        mu_both = h_both  @ self.Q_W2_mu + self.Q_b2_mu
        #        lv_both = h_both  @ self.Q_W2_sigma + self.Q_b2_sigma
        mu_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_mu + self.Q_b2_mu
        lv_oA = self.AHat_onlyA @ h_onlyA @ self.Q_W2_sigma + self.Q_b2_sigma
        mu_both = self.AHat_both @ h_both @ self.Q_W2_mu + self.Q_b2_mu
        lv_both = self.AHat_both @ h_both @ self.Q_W2_sigma + self.Q_b2_sigma

        mu = torch.cat([mu_oA, mu_both, mu_oX], 0)
        lv = torch.cat([lv_oA, lv_both, lv_oX], 0)

        # ---- optional L2 normalization of mu (post-propagation approximation) ----
        # NOTE: VGNAE normalizes BEFORE propagation; here we normalize the FINAL
        # mu for minimal code change. Not a strict VGNAE reproduction.
        # Row order in mu is [onlyA, both, onlyX]; A-side = first n_A rows.
        if self.NORMALIZE_MU:
            if self.NORM_ONLYX:
                mu = F.normalize(mu, p=2, dim=1) * self.SCALING
            else:
                mu_A_n = F.normalize(mu[:s.n_A], p=2, dim=1) * self.SCALING
                mu = torch.cat([mu_A_n, mu[s.n_A:]], 0)

        return mu, lv


    def _PA(self, z): 
        return z @ z.t() + self.PA_dens

    def train_step(self):
        s = self.setup
        mu, lv = self._Q()
        z = mu + torch.exp(lv / 2.0) * torch.randn_like(mu)
        logits_X = F.relu(z @ self.PX_W1 + self.PX_b1) @ self.PX_W2 + self.PX_b2
        logits_A = self._PA(z)
        n_oA = len(s.id_onlyA)
        lX = logits_X[n_oA:n_oA + len(s.id_X), :]
        lA = logits_A[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        recon_X = F.binary_cross_entropy_with_logits(lX, s.t_X_obs, reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) / self.TAU2 - 1.0 - lv + np.log(self.TAU2))
        l2 = 0.5 * (self.PX_W1.pow(2).sum() + self.PX_W2.pow(2).sum() + self.Q_W1.pow(2).sum()
                    + self.Q_W2_mu.pow(2).sum() + self.Q_W2_sigma.pow(2).sum())
        return recon_X + recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()



class Ours3_norm(Ours3):   NORMALIZE_MU = True





# ours + vgnae
class OursVGNAE(NeuralLinkPredModel):
    N_ITER = {'citeseer': 2000, 'cora': 2400, 'flickr': 600, 'default': 2000}
    TAU2 = 4

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'z_dim':   [16, 64], # no 8
            'h_dim':   [128, 256],   # 
            'lr':      [1e-2, 5e-2, 0.1], # 5e-3, 1e-2, 5e-2
            'l2_par':  [1e-2, 1e-1, 1.0],
            'self_weight': [1.0],
            'scaling': [1.0, 1.8, 2.0], # 1.0, 1.8, 3.0
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim, hparams, setup):
        super().__init__(X_dim, hparams, setup)
        z, h = int(hparams['z_dim']), int(hparams['h_dim'])
        self.l2_par = float(hparams['l2_par'])
        self.lr = float(hparams['lr'])
        self.scaling = float(hparams.get('scaling', 1.8))
        sw = float(hparams['self_weight'])

        # decoder P(X|z): unchanged, still has a hidden layer h
        self.PX_W1 = torch.nn.Parameter(xavier(z, h)); self.PX_b1 = torch.nn.Parameter(torch.zeros(h))
        self.PX_W2 = torch.nn.Parameter(xavier(h, X_dim)); self.PX_b2 = torch.nn.Parameter(torch.zeros(X_dim))
        self.PA_dens = torch.nn.Parameter(torch.tensor(setup.logit_edge_prob, dtype=torch.float32))

        # VGNAE encoder: NO hidden layer. Two separate linears straight to z_dim.
        self.Q_mu_W    = torch.nn.Parameter(xavier(X_dim, z)); self.Q_mu_b    = torch.nn.Parameter(torch.zeros(z))
        self.Q_sigma_W = torch.nn.Parameter(xavier(X_dim, z)); self.Q_sigma_b = torch.nn.Parameter(torch.zeros(z))

        deg = np.sum(setup.data_A_obs, axis=1)
        deg = np.where(deg == 0, 1, deg)
        A_tilde = setup.data_A_obs + np.diag(sw * deg)
        self.register_buffer('AHat', torch.tensor(sym_normalize(A_tilde), dtype=torch.float32))

    def _Q(self):
        s = self.setup
        X = s.t_X_fill                       # [onlyA(imputed), both, onlyX]; onlyA filled like Ours1
        X_A  = X[:s.n_A, :]
        X_oX = X[s.n_A:s.n_A + s.n_onlyX, :]

        # ---- mu path: linear -> L2 normalize * s -> propagate (id_A only) ----
        mu_A_lin  = X_A  @ self.Q_mu_W + self.Q_mu_b
        mu_oX_lin = X_oX @ self.Q_mu_W + self.Q_mu_b
        mu_A  = self.AHat @ (F.normalize(mu_A_lin,  p=2, dim=1) * self.scaling)
        mu_oX =              F.normalize(mu_oX_lin, p=2, dim=1) * self.scaling   # isolated: no propagation

        # ---- logsigma path: linear -> propagate, NO normalization ----
        lv_A_lin  = X_A  @ self.Q_sigma_W + self.Q_sigma_b
        lv_oX_lin = X_oX @ self.Q_sigma_W + self.Q_sigma_b
        lv_A  = self.AHat @ lv_A_lin
        lv_oX = lv_oX_lin                     # isolated: no propagation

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
        lX = logits_X[n_oA:n_oA + s.n_X, :]
        lA = logits_A[:s.n_A, :s.n_A]
        recon_A = F.binary_cross_entropy_with_logits(lA[s.t_mask], s.t_A_obs[s.t_mask], reduction='sum')
        recon_X = F.binary_cross_entropy_with_logits(lX, s.t_X_obs, reduction='sum')
        kl = 0.5 * torch.sum(torch.exp(lv) + mu.pow(2) / self.TAU2 - 1.0 - lv + np.log(self.TAU2))
        # l2 updated for the new encoder params (Q_W1/Q_W2_* no longer exist)
        l2 = 0.5 * (self.PX_W1.pow(2).sum() + self.PX_W2.pow(2).sum()
                    + self.Q_mu_W.pow(2).sum() + self.Q_sigma_W.pow(2).sum())
        return recon_X + recon_A + kl + l2 * self.l2_par

    def predict_A(self):
        mu, _ = self._Q()
        return torch.sigmoid(self._PA(mu)).detach().cpu().numpy()