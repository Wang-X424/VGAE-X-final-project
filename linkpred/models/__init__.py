"""
linkpred.models — one file per model, aggregated into MODELS here.

The pipeline does `from .models import MODELS` and never imports an individual
model. To add a baseline:
    1. write linkpred/models/<name>.py with a BaseLinkPredModel subclass
       (set N_ITER etc.; implement hparam_grid / train_step / predict_A),
    2. add one entry to _REGISTRY below.
Nothing else in the package changes.

Models are loaded on first use so optional deps (e.g. scipy for deal) are not
required unless that model is selected.
"""

from __future__ import annotations

import importlib
from typing import Dict, Iterator, Type

from ..base import BaseLinkPredModel

_REGISTRY: Dict[str, tuple[str, str]] = {
    'ours1':       ('.ours',        'Ours1'),
    'ours2':       ('.ours',        'Ours2'),
    'ours3':       ('.ours',        'Ours3'),
    'oursvgnae':   ('.ours',        'OursVGNAE'),
    'ours1norm':   ('.ours',        'Ours1_norm'),
    'ours2norm':   ('.ours',        'Ours2_norm'),
    'ours3norm':   ('.ours',        'Ours3_norm'),
    'ours1hop':    ('.ours',        'Ours1_1hop'),
    'ours2hop':    ('.ours',        'Ours2_1hop'),
    'ours1hnorm':  ('.ours',        'Ours1_1hop_norm'),
    'ours2hnorm':  ('.ours',        'Ours2_1hop_norm'),
    'ours1norm_':  ('.ours_',       'Ours1_norm'),
    'ours2norm_':  ('.ours_',       'Ours2_norm'),
    'ours3norm_':  ('.ours_',       'Ours3_norm'),
    'ours1hop_':   ('.ours_',       'Ours1_1hop'),
    'ours2hop_':   ('.ours_',       'Ours2_1hop'),
    'ours1hnorm_': ('.ours_',       'Ours1_1hop_norm'),
    'ours2hnorm_': ('.ours_',       'Ours2_1hop_norm'),
    'vgnae':       ('.vgnae',       'VGNAE'),
    'vgae':        ('.vgae',        'VGAE'),
    'graphmlp':    ('.graph_mlp',   'GraphMLP'),
    'deal':        ('.deal',        'DEAL'),
    'llp_teacher': ('.llp_teacher', 'LLPTeacher'),
    'llp':         ('.llp',         'LLP'),
    'nrcl':        ('.nrcl',        'NRCL'),
    'jlsm':        ('.jlsm',        'JLSM' )
}


def _load(name: str) -> Type[BaseLinkPredModel]:
    mod_path, cls_name = _REGISTRY[name]
    mod = importlib.import_module(mod_path, __package__)
    return getattr(mod, cls_name)


class _LazyModels:
    """Model name -> class, resolved on first access."""

    def __getitem__(self, name: str) -> Type[BaseLinkPredModel]:
        return _load(name)

    def __iter__(self) -> Iterator[str]:
        return iter(_REGISTRY)

    def __len__(self) -> int:
        return len(_REGISTRY)

    def keys(self):
        return _REGISTRY.keys()


MODELS = _LazyModels()
