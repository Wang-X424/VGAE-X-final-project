"""
LLP Teacher GNN (GraphSAGE + MLP predictor): transductive GNN backbone trained
with BCE on in-network edges; serves as the teacher in the LLP
knowledge-distillation pipeline.  Single fixed configuration — hparam_grid
returns [{}].

Default hyperparameters (matching LLP/src/train_teacher_gnn.py defaults):
  encoder:         sage
  num_layers:      2
  hidden_channels: 256
  dropout:         0.5
  predictor:       mlp (2-layer)
  lr:              0.005
  epochs:          20000  (exposed as N_ITER; pipeline drives the loop)
  patience:        100    (PATIENCE = None → global-argmax; pipeline decides)

Reference: LLP/src/train_teacher_gnn.py, LLP/src/models.py
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.utils import negative_sampling

from ..base import NeuralLinkPredModel


# ---------------------------------------------------------------------------
# Internal modules (adapted from LLP/src/models.py)
# ---------------------------------------------------------------------------

class _SAGE(nn.Module):
    """GraphSAGE encoder (SAGE class from LLP/src/models.py)."""

    def __init__(self, in_ch: int, hid_ch: int, out_ch: int,
                 num_layers: int, dropout: float):
        super().__init__()
        self.convs = nn.ModuleList()
        self.convs.append(SAGEConv(in_ch, hid_ch))
        for _ in range(num_layers - 2):
            self.convs.append(SAGEConv(hid_ch, hid_ch))
        self.convs.append(SAGEConv(hid_ch, out_ch))
        self.dropout = dropout

    def reset_parameters(self):
        for conv in self.convs:
            conv.reset_parameters()

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:
        for conv in self.convs[:-1]:
            x = conv(x, edge_index)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return self.convs[-1](x, edge_index)


class _MLPPredictor(nn.Module):
    """MLP link predictor (LinkPredictor with predictor='mlp' from LLP/src/models.py).

    forward(x_i, x_j): computes element-wise product x_i * x_j, passes it
    through MLP layers, returns sigmoid scores in [0, 1].
    """

    def __init__(self, in_ch: int, hid_ch: int, num_layers: int, dropout: float):
        super().__init__()
        self.lins = nn.ModuleList()
        self.lins.append(nn.Linear(in_ch, hid_ch))
        for _ in range(num_layers - 2):
            self.lins.append(nn.Linear(hid_ch, hid_ch))
        self.lins.append(nn.Linear(hid_ch, 1))
        self.dropout = dropout

    def reset_parameters(self):
        for lin in self.lins:
            lin.reset_parameters()

    def forward(self, x_i: torch.Tensor, x_j: torch.Tensor) -> torch.Tensor:
        x = x_i * x_j
        for lin in self.lins[:-1]:
            x = lin(x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        return torch.sigmoid(self.lins[-1](x))


# ---------------------------------------------------------------------------
# linkpred wrapper
# ---------------------------------------------------------------------------

class LLPTeacher(NeuralLinkPredModel):
    """LLP teacher GNN wrapped for the linkpred pipeline.

    Train:
        GraphSAGE encodes in-network nodes (id_A) using the observed graph.
        BCE loss over a random mini-batch of positive and sampled negative edges.

    Inference:
        All n_A + n_onlyX nodes are encoded together.  In-network nodes receive
        full neighbourhood aggregation; feature-only nodes (id_onlyX) are
        isolated in the edge_index so SAGEConv degrades to a linear feature
        projection for them — the natural behaviour when a cold-start node has
        no observed edges.

    After training, call get_teacher_artifacts() to obtain dicts ready for
    torch.save().  Artifacts are written to SAVE_DIR by run_main.py under the
    naming convention:
        {SAVE_DIR}/{dataset}_prop{prop}_perm{n}_ckpt.pt   ← gnn + predictor state dicts
        {SAVE_DIR}/{dataset}_prop{prop}_perm{n}_feat.pt   ← in-network GNN embeddings
    """

    N_ITER = {'citeseer': 2000, 'cora': 2000, 'flickr': 2500, 'default': 2000}
    PATIENCE = None   # global argmax over all training steps
    MIN_ITER = 50     # not select too early iters

    # Base directory for saved teacher artifacts (used by run_main.py)
    SAVE_DIR: str = 'results/llp'

    @classmethod
    def hparam_grid(cls) -> List[Dict]:
        return [{}]

    def __init__(self, X_dim: int, hparams: Dict, setup):
        super().__init__(X_dim, hparams, setup)

        hidden     = 256
        num_layers = 2
        self.lr    = 0.005

        self.gnn       = _SAGE(X_dim, hidden, hidden, num_layers, dropout=0.5)
        self.predictor = _MLPPredictor(hidden, hidden, num_layers, dropout=0.5)

        # Build edge_index from the observed in-network adjacency (numpy → LongTensor)
        rows, cols = np.nonzero(setup.data_A_obs)
        edge_index  = torch.tensor(np.stack([rows, cols], axis=0), dtype=torch.long)
        self.register_buffer('edge_index', edge_index)

        # Positive training edges (upper-triangle only, avoids double-counting)
        mask    = rows < cols
        pos_e   = torch.tensor(
            np.stack([rows[mask], cols[mask]], axis=0), dtype=torch.long
        ).t()                                                  # (E, 2)
        self.register_buffer('pos_train_edge', pos_e)

    # ------------------------------------------------------------------
    # NeuralLinkPredModel interface
    # ------------------------------------------------------------------

    def train_step(self) -> torch.Tensor:
        """One mini-batch BCE step on in-network nodes (id_A only)."""
        s   = self.setup
        h   = self.gnn(s.t_X_fill[:s.n_A], self.edge_index)   # (n_A, hidden)

        n_pos = self.pos_train_edge.size(0)
        bs    = min(64 * 1024, n_pos)
        perm  = torch.randperm(n_pos, device=h.device)[:bs]
        pos_e = self.pos_train_edge[perm].t()                  # (2, bs)

        neg_e = negative_sampling(
            self.edge_index,
            num_nodes=s.n_A,
            num_neg_samples=pos_e.size(1),
            method='dense',
        )

        edges  = torch.cat([pos_e, neg_e], dim=-1)             # (2, 2*bs)
        labels = torch.cat([
            torch.ones(pos_e.size(1)),
            torch.zeros(neg_e.size(1)),
        ], dim=0).to(h.device)

        out = self.predictor(h[edges[0]], h[edges[1]]).squeeze()
        return F.binary_cross_entropy(out, labels)

    def predict_A(self) -> np.ndarray:
        """Score all (n_A + n_onlyX) × (n_A + n_onlyX) pairs.

        id_onlyX nodes have no edges in edge_index, so their embedding is
        effectively a learned linear projection of their features (no graph
        aggregation), which is the best the transductive teacher can do for
        cold-start nodes.
        """
        s       = self.setup
        n_total = s.n_A + s.n_onlyX
        X       = s.t_X_fill[:n_total]

        with torch.no_grad():
            h      = self.gnn(X, self.edge_index)              # (n_total, hidden)
            n      = n_total
            scores = torch.empty(n, n, device=h.device)
            for i in range(n):
                hi        = h[i].unsqueeze(0).expand(n, -1)    # (n, hidden)
                scores[i] = self.predictor(hi, h).squeeze(-1)  # (n,)

        return scores.cpu().numpy()

    @torch.no_grad()
    def get_teacher_artifacts(self):
        """Return (ckpt_dict, feat_dict) for persisting teacher outputs.

        ckpt_dict — {'gnn': state_dict, 'predictor': state_dict}
                    compatible with LLP.TEACHER_CKPT_PATH loading.
        feat_dict — {'features': Tensor[n_A, hidden]} in-network GNN embeddings
                    compatible with LLP.TEACHER_FEAT_PATH loading.
        """
        self.eval()
        s = self.setup
        h = self.gnn(s.t_X_fill[:s.n_A], self.edge_index)   # (n_A, hidden)
        ckpt_dict = {
            'gnn':       self.gnn.state_dict(),
            'predictor': self.predictor.state_dict(),
        }
        feat_dict = {'features': h.cpu()}
        return ckpt_dict, feat_dict
