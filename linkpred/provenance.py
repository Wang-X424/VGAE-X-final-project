"""
Seeds, fingerprints and safe file writes, shared by every pipeline step.

Three ideas from the course live here:

* Each training gets its own random stream. Its seed is computed from what the
  training *is* (dataset, split ratio, split, fold), never from when, where or
  in which order it runs. Resuming a stopped run or splitting the work across
  jobs therefore cannot change any number.
* Every study folder is named by a fingerprint: a hash of everything that
  determines its training results (settings, grid, training source code, data
  files). The same settings always map to the same folder; any change maps to
  a new one, so results are never overwritten or mixed.
* Files are written atomically: first to a temporary file in the same folder,
  then renamed. A crash leaves either the complete file or no file.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import random
import tempfile
from pathlib import Path
from typing import Any, Dict, Iterable

import numpy as np
import torch

DEFAULT_MASTER_SEED = 20261208

# Source files whose content changes TRAINING results. Their hashes enter the
# study fingerprint, together with the model's own file. Files that only
# select, report or parse arguments (select.py, run.py, cli.py, ...) are left
# out on purpose: editing them must not force 7,200 trainings to be redone.
TRAINING_SOURCES = ('base.py', 'preprocess.py', 'train.py', 'metrics.py', 'engine.py', 'provenance.py')

PACKAGE_DIR = Path(__file__).resolve().parent


# ---------------------------------------------------------------- seeds
def derive_seed(master_seed: int, *parts: Any) -> int:
    """Seed for one unit of work, from its identity alone.

    The parts are written as compact JSON, hashed with SHA-256, and the first
    16 bytes (four 32-bit words) are fed with the master seed to NumPy's
    SeedSequence. Unlike Python's hash(), this mapping is stable across runs,
    machines and Python versions.
    """
    label = json.dumps(list(parts), separators=(',', ':'))
    digest = hashlib.sha256(label.encode()).digest()[:16]
    words = np.frombuffer(digest, dtype='<u4').tolist()
    seq = np.random.SeedSequence([int(master_seed), *words])
    return int(seq.generate_state(1, dtype=np.uint32)[0])


def seed_everything(seed: int) -> None:
    """Seed every random number generator a model may use."""
    random.seed(seed)          # Python's random module (used by DEAL)
    np.random.seed(seed)       # NumPy's global generator
    torch.manual_seed(seed)    # PyTorch, CPU and every GPU


# ---------------------------------------------------------- fingerprints
def sha256_file(path: os.PathLike | str, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(chunk), b''):
            h.update(block)
    return h.hexdigest()


def source_hashes(extra_files: Iterable[os.PathLike | str] = ()) -> Dict[str, str]:
    files = [PACKAGE_DIR / name for name in TRAINING_SOURCES] + [Path(p) for p in extra_files]
    out = {}
    for p in files:
        p = Path(p).resolve()
        try:
            key = str(p.relative_to(PACKAGE_DIR.parent))
        except ValueError:
            key = p.name
        out[key] = sha256_file(p)
    return dict(sorted(out.items()))


def fingerprint(config: Dict[str, Any], length: int = 12) -> str:
    """Short, stable hash of a JSON-serialisable configuration."""
    blob = json.dumps(config, sort_keys=True, separators=(',', ':'), default=str)
    return hashlib.sha256(blob.encode()).hexdigest()[:length]


def environment() -> Dict[str, Any]:
    """Library versions and device, recorded (not hashed) in metadata.json."""
    env = {
        'python': platform.python_version(),
        'platform': platform.platform(),
        'numpy': np.__version__,
        'torch': torch.__version__,
        'cuda': torch.version.cuda,
        'device': (torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'),
    }
    for name in ('scipy', 'sklearn', 'torch_geometric'):
        try:
            env[name] = __import__(name).__version__
        except Exception:
            pass
    return env


# ----------------------------------------------------------- safe writes
def _atomic(path: os.PathLike | str, write) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f'.{path.name}.', suffix='.tmp')
    try:
        with os.fdopen(fd, 'wb') as f:
            write(f)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)          # atomic on POSIX and Windows
    except BaseException:
        try:
            os.unlink(tmp)
        except FileNotFoundError:
            pass
        raise
    return path


def save_npz_atomic(path: os.PathLike | str, **arrays: np.ndarray) -> Path:
    return _atomic(path, lambda f: np.savez(f, **arrays))


def save_json_atomic(path: os.PathLike | str, obj: Any) -> Path:
    data = (json.dumps(obj, indent=2, sort_keys=False, default=str) + '\n').encode()
    return _atomic(path, lambda f: f.write(data))
