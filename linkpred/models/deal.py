"""
DEAL: Distance-aware Embedding for Attribute and Link prediction.

Inductive cold-start link prediction with three scoring branches:
  node  — learnable ID embeddings for in-network nodes (id_A only)
  attr  — feature-based embeddings via Emb encoder (X @ W)
  inter — attr_emb[i] · node_emb[j]; key branch for cold-start inference

Training uses Robust Logistic Loss (RLL) on mini-batches sampled from
in-network node pairs (id_A × id_A) with shortest-path proximity weights.
Inference scores all (id_A + id_onlyX) × (id_A + id_onlyX) pairs:
  id_A × id_A    : λ₁·node + λ₂·attr + λ₃·inter
  id_onlyX × id_A: λ₂·attr + λ₃·inter   (cold-start; no node_emb)
  * × id_onlyX   : λ₂·attr only          (target has no node_emb)

Train mode: dot product. Attr encoder: Emb (X @ W). epoch_num: 1000.
λ₁, λ₂, λ₃ = θ₁, θ₂, θ₃.

Reference: DEAL-original/model.py, DEAL-original/utils.py
"""

from __future__ import annotations

import itertools
import random
from typing import Dict, List

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
import torch
import torch.nn as nn
import torch.nn.functional as F

from ..base import NeuralLinkPredModel


# ---------------------------------------------------------------------------
# Internal components — ported from DEAL-original/model.py
# ---------------------------------------------------------------------------

class _AttrEmb(nn.Module):
    """Attribute encoder (Emb from DEAL-original/model.py): output = X @ W.

    Preserves the exact structure of the Emb class:
        self.attr_emb = nn.Embedding(input_dim, output_dim)
        forward: torch.mm(x, W)  where W = attr_emb(arange(attr_num))
    """
    def __init__(self, attr_num: int, emb_dim: int):
        super().__init__()
        self.attr_num = attr_num
        self.attr_emb = nn.Embedding(attr_num, emb_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        W = self.attr_emb(
            torch.arange(self.attr_num, device=self.attr_emb.weight.device)
        )
        return torch.mm(x, W)


class _DotLayer(nn.Module):
    """Pairwise dot-product scorer (Hidden_Layer with mode='dot', BCE_mode=True).

    Preserves only the dot-product branch of Hidden_Layer.evaluate / forward.
    The MLP sub-layers (Linear1/2/3) used in 'all' mode are omitted here
    since only dot-product mode is used.
    """
    def forward(self, f_embs: torch.Tensor, s_embs: torch.Tensor) -> torch.Tensor:
        # Returns per-pair scalar scores, shape [batch] (or scalar for batch=1)
        return torch.mul(f_embs, s_embs).sum(dim=1, keepdim=True).squeeze()

    def evaluate(self, f_embs: torch.Tensor, s_embs: torch.Tensor) -> torch.Tensor:
        return torch.mul(f_embs, s_embs).sum(dim=1)


def _precompute_dists(A_obs: np.ndarray) -> np.ndarray:
    """Build proximity matrix: dists[i,j] = 1 / (shortest_path(i,j) + 1).

    Disconnected pairs and the diagonal get dists = 0.
    Mirrors the distance precomputation in DEAL-original/dataset.py and
    the expected format of data.dists consumed by RLL_loss.
    """
    A_sp = sp.csr_matrix(A_obs)
    D = csgraph.shortest_path(A_sp, method='D', directed=False, unweighted=True)
    dists = np.zeros_like(D, dtype=np.float32)
    connected = np.isfinite(D) & (D > 0)          # exclude self (D=0) and unreachable (inf)
    dists[connected] = 1.0 / (D[connected] + 1.0)
    return dists


# ---------------------------------------------------------------------------
# linkpred wrapper
# ---------------------------------------------------------------------------

class DEAL(NeuralLinkPredModel):
    """DEAL wrapped for the linkpred cold-start pipeline (inductive setting).

    Inductive setting: only id_A (link-only + both) nodes are used during
    training. id_onlyX (feature-only) nodes are used only at inference.
    """

    #N_ITER = 2000   # epoch_num
    N_ITER = {'citeseer': 1200, 'cora': 2000, 'flickr': 2500, 'default': 2000}

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        grid = {
            # β: γ parameter in RLL_loss (sharpens margin between pos/neg)
            'beta':       [1, 2],

            # (θ₁, θ₂, θ₃): loss weights for node / attr / alignment branches.
            # Tuples are enumerated directly so θ₁ + θ₂ + θ₃ = 1 is always satisfied.
            # Columns: θ₁ (node), θ₂ (attr), θ₃ (alignment).
            'thetas': [
                (0.10, 0.85, 0.05), # original values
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

            # hidden dimension (kept for grid completeness; not used by Emb encoder)
            'hidden_dim': [128, 256],

            # learning rate
            'lr':         [0.001, 0.005, 0.01],

            # output dimension: emb_dim, i.e. size of node/attr embeddings
            'output_dim': [16, 64],
        }
        keys = list(grid)
        return [dict(zip(keys, v)) for v in itertools.product(*grid.values())]

    def __init__(self, X_dim: int, hparams: Dict, setup):
        super().__init__(X_dim, hparams, setup)
        n_A = setup.n_A

        # --- Hyperparameters ---

        self.lr      = float(hparams['lr'])          # learning rate
        self.beta    = float(hparams['beta'])         # β: γ in RLL_loss

        # (θ₁, θ₂, θ₃) guaranteed to sum to 1 by hparam_grid construction
        self.theta_1, self.theta_2, self.theta_3 = hparams['thetas']   # node / attr / alignment

        # λ_list = θ_list (inference weights equal training weights)
        self.lambda_1 = 0                            # λ₁ = 0
        self.lambda_2 = self.theta_2                 # λ₂ = θ₂
        self.lambda_3 = self.theta_3                 # λ₃ = θ₃

        emb_dim = int(hparams['output_dim'])         # output dimension (emb_dim)
        # hidden_dim is included in the grid but not consumed by Emb; it would
        # be used if the encoder were switched to MLP (feature_pre + hidden layers)
        _hidden_dim = int(hparams['hidden_dim'])     # hidden dimension (unused by Emb)

        self.emb_dim = emb_dim

        # --- DEAL model structure (preserved from DEAL-original/model.py) ---

        # Learnable node ID embeddings — in-network nodes only (size = n_A)
        self.node_emb = nn.Embedding(n_A, emb_dim)

        # Attribute encoder: Emb (output = X @ W, no hidden layers)
        self.attr_emb = _AttrEmb(X_dim, emb_dim)

        # Three independent pairwise scoring layers (dot-product mode)
        self.node_layer  = _DotLayer()
        self.attr_layer  = _DotLayer()
        self.inter_layer = _DotLayer()

        # Dropout (p=0.3, default from args.py)
        self.dropout = nn.Dropout(p=0.3)

        # Precomputed shortest-path proximity matrix (n_A × n_A)
        dists = _precompute_dists(setup.data_A_obs)
        self.register_buffer('t_dists', torch.tensor(dists, dtype=torch.float32))

        # Adjacency as lil for O(1) neighbor lookup and edge queries
        A_lil = sp.csr_matrix(setup.data_A_obs).tolil()
        self._A_lil = A_lil
        self._n_A   = n_A

        # Batch size: ~10 % of in-network nodes (mirrors train_ratio=0.1 default)
        self._batch_size = max(8, int(n_A * 0.1))

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _l2norm(emb: torch.Tensor) -> torch.Tensor:
        """L2-normalize embeddings along the last dim.

        Turns every subsequent dot product into a cosine similarity, matching
        the cosine similarity DEAL uses in the paper. This bounds all branch
        scores to [-1, 1] and, crucially, bounds the alignment term so it can
        no longer be minimised by inflating embedding norms.
        """
        return F.normalize(emb, p=2, dim=-1, eps=1e-12)

    def _rll_loss(
        self,
        scores: torch.Tensor,
        dists:  torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        """Robust logistic loss (RLL_loss from DEAL-original/model.py).

        Positive pairs weighted by standard logistic margin scaled by β (gamma).
        Negative pairs up-weighted by exp(dists) — closer negatives are penalised
        more heavily.
        """
        g = self.beta   # γ (β in our notation)
        b = 0.1         # margin offset (default in original)
        pos = F.softplus(-scores * g + b) / g
        neg = torch.exp(dists) * F.softplus(scores * g + b) / g
        return torch.where(labels > 0.5, pos, neg).mean()

    def _sample_batch(self):
        """Sample a mini-batch of node pairs from in-network nodes.

        Mirrors get_train_data(inductive=True) from DEAL-original/utils.py:
        for each random anchor node, append one random pair (with label from A)
        and one positive neighbor pair. Yield when batch is full.
        """
        n_A   = self._n_A
        A_lil = self._A_lil
        nodes, labels = [], []
        while len(labels) < self._batch_size:
            a = random.randint(0, n_A - 1)
            b = random.randint(0, n_A - 1)
            nodes.append([a, b])
            labels.append(int(bool(A_lil[a, b])))        # 1 if edge exists, else 0

            if len(A_lil.rows[a]):                        # sample a positive neighbor
                neigh = int(np.random.choice(A_lil.rows[a]))
                nodes.append([a, neigh])
                labels.append(1)

        return (
            torch.LongTensor(nodes[:self._batch_size]),
            torch.FloatTensor(labels[:self._batch_size]),
        )

    # ------------------------------------------------------------------
    # NeuralLinkPredModel interface
    # ------------------------------------------------------------------

    def train_step(self) -> torch.Tensor:
        """One training step on a sampled mini-batch of in-network node pairs.

        Loss = θ₁·node_RLL + θ₂·attr_RLL + θ₃·alignment
        Mirrors default_loss() from DEAL-original/model.py.

        Only id_A nodes participate; id_onlyX nodes are held out for inference.
        """
        s   = self.setup
        n_A = s.n_A

        nodes, labels = self._sample_batch()
        nodes  = nodes.to(s.device)
        labels = labels.to(s.device)

        dists = self.t_dists[nodes[:, 0], nodes[:, 1]]   # proximity weights

        # Attribute embeddings for all in-network nodes.
        # L2-normalize AFTER dropout: dropout rescales surviving units and would
        # otherwise break the unit norm.
        X_A      = s.t_X_fill[:n_A]
        attr_all = self._l2norm(self.dropout(self.attr_emb(X_A)))

        # Normalized node ID embeddings (unit vectors → dot product = cosine)
        node_all = self._l2norm(self.node_emb.weight)

        # Node branch — learnable ID embeddings
        node_scores = self.node_layer(
            node_all[nodes[:, 0]],
            node_all[nodes[:, 1]],
        )
        node_loss = self._rll_loss(node_scores, dists, labels)

        # Attr branch — attribute embeddings
        attr_scores = self.attr_layer(attr_all[nodes[:, 0]], attr_all[nodes[:, 1]])
        attr_loss   = self._rll_loss(attr_scores, dists, labels)

        # Alignment loss — cosine between attr_emb and node_emb (bounded in [-1, 1])
        unique_nodes = torch.unique(nodes)
        align_loss   = -(attr_all[unique_nodes] * node_all[unique_nodes]).sum(dim=1).mean()

        return self.theta_1 * node_loss + self.theta_2 * attr_loss + self.theta_3 * align_loss

    def predict_A(self) -> np.ndarray:
        """Score all (id_A + id_onlyX) × (id_A + id_onlyX) pairs.

        Scoring per block (dot-product mode → each branch = E_a @ E_b.T):
          [id_A    × id_A   ]: λ₁·(E_node @ E_node.T) + λ₂·(E_attr @ E_attr.T)
                               + λ₃·(E_attr @ E_node.T)
          [id_onlyX × id_A  ]: λ₂·(E_attr @ E_attr.T) + λ₃·(E_attr @ E_node.T)
          [*        × id_onlyX]: λ₂·(E_attr @ E_attr.T)   (no node_emb available)

        This matches the DEAL evaluate() / ind_eval() logic from
        DEAL-original/model.py and DEAL-original/utils.py.
        Returns sigmoid(scores) as a (n_A+n_onlyX) × (n_A+n_onlyX) numpy array.
        """
        s       = self.setup
        n_A     = s.n_A
        n_total = n_A + s.n_onlyX

        with torch.no_grad():
            X_all  = s.t_X_fill[:n_total]
            # L2-normalize so every block below is a cosine similarity, matching
            # the normalized (cosine) scoring used during training. Rows are
            # normalized independently, so id_onlyX attr rows are unit vectors too.
            E_attr = self._l2norm(self.attr_emb(X_all))   # (n_total) × emb_dim
            E_node = self._l2norm(self.node_emb.weight)   # n_A × emb_dim

            # Attr branch: all × all
            scores = self.lambda_2 * (E_attr @ E_attr.T)

            # Node branch: id_A × id_A only
            scores[:n_A, :n_A] += self.lambda_1 * (E_node @ E_node.T)

            # Inter branch: all rows × id_A cols (attr_emb[i] · node_emb[j])
            # id_onlyX cols are excluded since those nodes have no node_emb
            scores[:, :n_A] += self.lambda_3 * (E_attr @ E_node.T)

        return torch.sigmoid(scores).detach().cpu().numpy()
