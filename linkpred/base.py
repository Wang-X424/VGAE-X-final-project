"""
The contract.

`Setup`
    One fold/run's model-agnostic data (partition, features, raw adjacency,
    eval truth, masks, ids). Built once by preprocess.build_setup and identical
    for every model.

Model contract — TWO families that share one base:

To add a NEURAL model   : subclass NeuralLinkPredModel, implement hparam_grid /
                          train_step / predict_A, register in MODELS.
To add a CLASSICAL model: subclass ClassicalLinkPredModel, implement hparam_grid /
                          fit / predict_A, register in MODELS.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, List, Optional

import numpy as np
import torch


@dataclass(frozen=True)
class Setup:
    X_dim: int
    device: torch.device
    t_X_fill: torch.Tensor      # imputed features, order [onlyA, both_net, eval, rest]
    t_X_obs:  torch.Tensor      # features of reconstructed nodes (id_X rows)
    t_A_obs:  torch.Tensor      # RAW adjacency among in-network nodes (id_A)
    t_mask:   torch.Tensor      # bool upper-triangle mask over id_A      
    data_A_obs: np.ndarray      # raw adjacency (numpy) — models build their own operator
    data_A_all: np.ndarray      # full true adjacency among all fold nodes (eval truth)
    logit_edge_prob: float
    id_onlyA: np.ndarray
    id_both:  np.ndarray
    id_A:     np.ndarray        # onlyA + both 
    id_X:     np.ndarray        # both + onlyX 
    id_onlyX: np.ndarray       
    id_eval:  np.ndarray      
    iu: tuple                 

    @property
    def n_A(self) -> int: return len(self.id_A)
    @property
    def n_X(self) -> int: return len(self.id_X)
    @property
    def n_onlyA(self) -> int: return len(self.id_onlyA)
    @property
    def n_both(self) -> int: return len(self.id_both)
    @property
    def n_onlyX(self) -> int: return len(self.id_onlyX)


# Shared base
class BaseLinkPredModel(ABC):
    # ---- per-model training/selection settings (override in subclasses) ----
    N_ITER:   Dict = {'default': 1000}
    PRIMARY:  str = 'avg_ap'     # metric used to pick the config
    PATIENCE: Optional[int] = None  # early-stop patience on the val curve; None = global argmax
    MIN_ITER: int = 0
    KS = (10, 20)                # Hits@K cutoffs
    FILTERED: bool = False       # raw (False) vs filtered per-edge ranks when computing Hits@K

    # the switch train.py reads to choose its procedure
    GRADIENT_BASED: bool = True

    def __init__(self, X_dim: int, hparams: Dict, setup: Setup):
        self.X_dim = X_dim
        self.hparams_ = dict(hparams)
        self.setup = setup

    @classmethod
    @abstractmethod
    def hparam_grid(cls) -> List[Dict] | Dict[str, List[Dict]]:
        """The search space. Two accepted forms, mirroring N_ITER:
          plain       -> List[Dict]              : one grid for every dataset
          per-dataset -> Dict[str, List[Dict]]   : {'citeseer': [...], 'default': [...]}
        Or [{}] when there is nothing to tune (CV then just evaluates the one
        configuration). Callers should go through grid_for(), not this directly."""
        raise NotImplementedError
    
    @classmethod
    def grid_for(cls, dataset: str) -> List[Dict]:
        """Resolve hparam_grid() for a dataset. Mirrors n_iter_for()."""
        g = cls.hparam_grid()
        if isinstance(g, dict):                      # per-dataset form
            if dataset in g:
                return g[dataset]
            if 'default' in g:
                return g['default']
            raise KeyError(
                f'{cls.__name__}.hparam_grid() has neither {dataset!r} nor default '
                f'(have: {sorted(g)})!')
        return g 

    
    @classmethod
    def n_iter_for(cls, dataset: str) -> int:
        """Different N_ITER for different datasets"""
        v = cls.N_ITER
        if isinstance(v, dict):
            if dataset in v:
                return int(v[dataset])
            if 'default' in v:
                return int(v['default'])
            raise KeyError(f'{cls.__name__}.N_ITER has neither {dataset!r} nor default!')
        return int(v)

    @abstractmethod
    def predict_A(self) -> np.ndarray:
        """Predicted full adjacency (n x n numpy) in eval mode."""
        raise NotImplementedError



# Gradient-based family: a trainable torch network.
class NeuralLinkPredModel(BaseLinkPredModel, torch.nn.Module):
    GRADIENT_BASED = True

    def __init__(self, X_dim: int, hparams: Dict, setup: Setup):
        # init the Module machinery first, then the shared attributes
        torch.nn.Module.__init__(self)
        BaseLinkPredModel.__init__(self, X_dim, hparams, setup)

    @abstractmethod
    def train_step(self) -> torch.Tensor:
        """One forward pass on self.setup -> scalar loss (pipeline does the step)."""
        raise NotImplementedError


# Non-gradient family: fit once, no optimizer, no training loop.
class ClassicalLinkPredModel(BaseLinkPredModel):
    GRADIENT_BASED = False
    N_ITER = {'default': 1} # fit once: a single evaluation checkpoint
    PATIENCE = None            # no early stopping over iterations

    @abstractmethod
    def fit(self) -> None:
        """Estimate everything once on self.setup. No gradients, no loop.
        After fit(), predict_A() must return the scored adjacency."""
        raise NotImplementedError

