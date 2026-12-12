"""
LLP Student (MLP encoder + MLP predictor): knowledge-distillation student that
applies the LLP distributional + rank-matching loss from LLP/src/main.py.
The teacher GNN predictor and its pre-computed node embeddings are loaded from
user-specified paths and kept frozen throughout training.

Because the student is a pure MLP, it encodes cold-start (id_onlyX) nodes at
inference using only their features — no graph structure required.

Teacher configuration (set automatically by run_main.py, or manually):
    LLP.TEACHER_CKPT_PATH = "results/llp/{dataset}_prop{prop}_perm{n}_ckpt.pt"
    LLP.TEACHER_FEAT_PATH  = "results/llp/{dataset}_prop{prop}_perm{n}_feat.pt"

    These files are written by running linkpred.run_main with --model llp_teacher
    first.  run_main.py sets the paths automatically when --model llp is used.

    TEACHER_CKPT_PATH: dict with keys 'gnn' and 'predictor' (state_dicts).
    TEACHER_FEAT_PATH: dict with key 'features' — teacher node embeddings
                       of shape (n_A, 256).

Hyperparameters tuned in grid search:
    (α, β, γ) — (True_label, LLP_D, LLP_R) loss weights; listed as tuples
                 under 'alpha_beta_gamma' in hparam_grid.
    lr         — [0.001, 0.005, 0.01]
    hidden     — student MLP hidden dimension [128, 256]
    output     — student MLP output / predictor input dimension [16, 64]

Fixed defaults (from LLP/src/main.py):
    num_layers = 2
    dropout    = 0.5
    rw_step    = 3     (positive sampling rounds)
    hops       = 2     (walk length per round)
    ns_rate    = 1     (negative : positive sample ratio)
    margin     = 0.1   (δ for margin ranking loss)
    ps_method  = 'nb'  (neighbor-based positive sampling)

Reference: LLP/src/main.py, LLP/src/models.py
"""

from __future__ import annotations

import itertools
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_cluster import random_walk
from torch_geometric.utils import negative_sampling

from ..base import NeuralLinkPredModel
from .llp_teacher import _MLPPredictor


# ---------------------------------------------------------------------------
# Student MLP encoder (MLP from LLP/src/models.py)
# ---------------------------------------------------------------------------

class _StudentMLP(nn.Module):
    """Pure-feature MLP encoder for the LLP student."""

    def __init__(self, in_ch: int, hid_ch: int, out_ch: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.layers = nn.ModuleList()
        if num_layers == 1:
            self.layers.append(nn.Linear(in_ch, out_ch))
        else:
            self.layers.append(nn.Linear(in_ch, hid_ch))
            for _ in range(num_layers - 2):
                self.layers.append(nn.Linear(hid_ch, hid_ch))
            self.layers.append(nn.Linear(hid_ch, out_ch))
        self.num_layers = num_layers
        self.dropout    = dropout

    def reset_parameters(self):
        for layer in self.layers:
            layer.reset_parameters()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for layer in self.layers[:-1]:
            x = layer(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.layers[-1](x)


# ---------------------------------------------------------------------------
# LLP distillation losses (from LLP/src/main.py)
# ---------------------------------------------------------------------------

def _kl_loss(s: torch.Tensor, t: torch.Tensor, T: float = 1.0) -> torch.Tensor:
    """KL-divergence distribution-matching loss (LLP_D)."""
    y_s = F.log_softmax(s / T, dim=-1)
    y_t = F.softmax(t / T, dim=-1)
    return F.kl_div(y_s, y_t, reduction='sum') * (T ** 2) / y_s.size(0)


# ---------------------------------------------------------------------------
# linkpred wrapper
# ---------------------------------------------------------------------------

class LLP(NeuralLinkPredModel):
    """LLP student model wrapped for the linkpred pipeline.

    Teacher paths must be configured as class attributes before the model is
    instantiated.  See module docstring for details.
    """

    N_ITER = {'citeseer': 800, 'cora': 800, 'flickr': 400, 'default': 800} # test flickr
    PATIENCE = None   # global argmax

    # ---- Teacher checkpoint paths — USER MUST SET BEFORE RUNNING -----------
    TEACHER_CKPT_PATH: str = ""   # path to dict {'gnn': ..., 'predictor': ...}
    TEACHER_FEAT_PATH: str = ""   # path to dict {'features': Tensor[n_A, 256]}

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            'lr':               [0.001, 0.005, 0.01],
            'hidden':           [128, 256],
            'output':           [16, 64],
            'alpha_beta_gamma': [
                (0.048, 0.476, 0.476),  # original values (0.1 : 1 : 1)
                (0.75, 0.20, 0.05),
                (0.20, 0.75, 0.05),
                (0.20, 0.05, 0.75),
                (0.75, 0.05, 0.20),
                (0.05, 0.75, 0.20),
                (0.05, 0.20, 0.75),
                (0.60, 0.20, 0.20),
                (0.20, 0.60, 0.20),
                (0.20, 0.20, 0.60),
                (0.33, 0.33, 0.34),
            ],
        }
        keys = list(grid)
        configs = []
        for combo in itertools.product(*grid.values()):
            cfg = dict(zip(keys, combo))
            a, b, g = cfg.pop('alpha_beta_gamma')
            cfg['alpha'], cfg['beta'], cfg['gamma'] = a, b, g
            configs.append(cfg)
        return configs

    def __init__(self, X_dim: int, hparams: Dict, setup):
        super().__init__(X_dim, hparams, setup)

        # --- Tuned hyperparameters ---
        self.lr    = float(hparams['lr'])
        hidden     = int(hparams['hidden'])
        output     = int(hparams['output'])
        self.alpha = float(hparams.get('alpha', 0.1))   # True_label weight
        self.beta  = float(hparams.get('beta',  1.0))   # LLP_D weight
        self.gamma = float(hparams.get('gamma', 1.0))   # LLP_R weight

        # --- Fixed defaults ---
        num_layers   = 2
        dropout      = 0.5
        self.margin  = 0.1
        self.rw_step = 3
        self.hops    = 2
        self.ns_rate = 1
        self._n_A    = setup.n_A

        # --- Student models ---
        self.mlp       = _StudentMLP(X_dim, hidden, output, num_layers, dropout)
        self.predictor = _MLPPredictor(output, output, num_layers, dropout)

        # --- Teacher loading ---
        if not self.__class__.TEACHER_CKPT_PATH or not self.__class__.TEACHER_FEAT_PATH:
            raise RuntimeError(
                "Teacher paths not configured. Before running, set:\n"
                "  LLP.TEACHER_CKPT_PATH = '<path>/...-sage_transductive.pkl'\n"
                "  LLP.TEACHER_FEAT_PATH  = '<path>/...-sage_transductive.pkl'"
            )

        ckpt = torch.load(self.__class__.TEACHER_CKPT_PATH, map_location='cpu')
        teacher_pred = _MLPPredictor(256, 256, num_layers=2, dropout=dropout)
        teacher_pred.load_state_dict(ckpt['predictor'], strict=True)
        for p in teacher_pred.parameters():
            p.requires_grad_(False)
        self.teacher_predictor = teacher_pred

        feat = torch.load(self.__class__.TEACHER_FEAT_PATH, map_location='cpu')
        self.register_buffer('t_h', feat['features'])   # (n_A, 256), no grad

        # --- Graph structure buffers ---
        rows, cols = np.nonzero(setup.data_A_obs)
        edge_index  = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
        self.register_buffer('edge_index', edge_index)
        # Store as 1-D tensors for torch_cluster.random_walk (must be CPU)
        self._edge_row = torch.tensor(rows, dtype=torch.long)
        self._edge_col = torch.tensor(cols, dtype=torch.long)

        mask  = rows < cols
        pos_e = torch.tensor(np.stack([rows[mask], cols[mask]], axis=0),
                              dtype=torch.long).t()          # (E, 2)
        self.register_buffer('pos_train_edge', pos_e)

        # Precompute neighbour-pair indices for LLP_R (avoids recomputing each step)
        n_nbrs = self.rw_step * self.hops * (1 + self.ns_rate)
        self._n_nbrs = n_nbrs
        pairs     = list(itertools.combinations(range(n_nbrs), 2))
        dim_pairs = torch.tensor(np.array(pairs).T, dtype=torch.long)  # (2, C(n,2))
        self.register_buffer('_dim_pairs', dim_pairs)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _neighbor_sample(self, node_perm: torch.Tensor
                         ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Neighbor-based positive + random negative sampling.

        node_perm: 1-D LongTensor of anchor node indices (CPU).

        Returns (pos_batch, neg_batch) both on CPU:
            pos_batch: (N, rw_step * hops + 1)  — anchor column + walked neighbors
            neg_batch: (N, rw_step * hops * ns_rate) — random negatives
        """
        pos_batch = None
        for _ in range(self.rw_step):
            walk = random_walk(self._edge_row, self._edge_col,
                               node_perm, walk_length=self.hops, coalesced=False)
            pos_batch = walk if pos_batch is None else torch.cat([pos_batch, walk[:, 1:]], dim=1)

        neg_batch = torch.randint(
            0, self._n_A,
            (node_perm.numel(), self.rw_step * self.hops * self.ns_rate),
            dtype=torch.long,
        )
        return pos_batch, neg_batch

    # ------------------------------------------------------------------
    # NeuralLinkPredModel interface
    # ------------------------------------------------------------------

    def train_step(self) -> torch.Tensor:
        """One mini-batch: BCE label loss + LLP_D (KL) + LLP_R (margin rank)."""
        s   = self.setup
        dev = self.t_h.device
        X_A = s.t_X_fill[:s.n_A]

        h = self.mlp(X_A)   # (n_A, student_hidden)

        # --- Positive / negative link edges ---
        n_pos = self.pos_train_edge.size(0)
        bs    = min(64 * 1024, n_pos)
        perm  = torch.randperm(n_pos, device=dev)[:bs]
        pos_e = self.pos_train_edge[perm].t()               # (2, bs)
        neg_e = negative_sampling(
            self.edge_index, num_nodes=s.n_A,
            num_neg_samples=bs, method='dense',
        )

        # --- Anchor-node neighbourhood sampling (CPU → move to device after) ---
        node_bs   = min(64 * 1024, s.n_A)
        node_perm = torch.randperm(s.n_A)[:node_bs]        # CPU
        pos_samp, neg_samp = self._neighbor_sample(node_perm)
        # samples[:,0] = anchor; samples[:,1:] = neighbors (pos then neg)
        samples = torch.cat([pos_samp, neg_samp], dim=1).to(dev)   # (N, 1 + n_nbrs)

        anchor_idx = samples[:, 0]                          # (N,)
        nbr_idx    = samples[:, 1:]                         # (N, n_nbrs)

        # --- Student scores for LLP losses ---
        s_anchor = h[anchor_idx].unsqueeze(1).expand(-1, self._n_nbrs, -1)  # (N, nbrs, hid)
        s_nbr    = h[nbr_idx]                                                 # (N, nbrs, hid)
        s_r      = self.predictor(s_anchor, s_nbr).squeeze(-1)               # (N, nbrs)

        # --- Teacher scores for same pairs (frozen) ---
        t_h      = self.t_h
        t_anchor = t_h[anchor_idx].unsqueeze(1).expand(-1, self._n_nbrs, -1)
        t_nbr    = t_h[nbr_idx]
        t_r      = self.teacher_predictor(t_anchor, t_nbr).squeeze(-1)       # (N, nbrs)

        # LLP_D — KL distribution matching
        llp_d_loss = _kl_loss(s_r, t_r.detach(), T=1.0)

        # LLP_R — margin ranking loss over all neighbour pairs
        dp  = self._dim_pairs                                # (2, C(nbrs,2))
        t0  = t_r[:, dp[0]]; t1 = t_r[:, dp[1]]
        rank_target          = torch.zeros_like(t0)
        rank_target[t0 > t1 + self.margin]  =  1.0
        rank_target[t0 < t1 - self.margin]  = -1.0
        s0  = s_r[:, dp[0]]; s1 = s_r[:, dp[1]]
        llp_r_loss = nn.MarginRankingLoss(margin=self.margin)(s0, s1, rank_target.detach())

        # True-label BCE
        train_e  = torch.cat([pos_e, neg_e], dim=-1)
        labels   = torch.cat([
            torch.ones(pos_e.size(1)),
            torch.zeros(neg_e.size(1)),
        ]).to(dev)
        out      = self.predictor(h[train_e[0]], h[train_e[1]]).squeeze()
        bce_loss = F.binary_cross_entropy(out, labels)

        return self.alpha * bce_loss + self.beta * llp_d_loss + self.gamma * llp_r_loss

    def predict_A(self) -> np.ndarray:
        """Score all (n_A + n_onlyX) × (n_A + n_onlyX) pairs via student MLP.

        The student MLP encodes all nodes from features alone, making it
        directly applicable to cold-start (id_onlyX) nodes with no graph edges.
        """
        s       = self.setup
        n_total = s.n_A + s.n_onlyX
        X       = s.t_X_fill[:n_total]

        with torch.no_grad():
            h      = self.mlp(X)                                   # (n_total, hidden)
            n      = n_total
            scores = torch.empty(n, n, device=h.device)
            for i in range(n):
                hi        = h[i].unsqueeze(0).expand(n, -1)        # (n, hidden)
                scores[i] = self.predictor(hi, h).squeeze(-1)      # (n,)

        return scores.cpu().numpy()
