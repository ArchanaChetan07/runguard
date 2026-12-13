"""Training state for checkpoints: what a rollback has to restore, and digests
that prove what was restored.

A rollback is only as good as the state it restores. Model weights and the
optimizer state are not enough for the run to continue as it would have: the
learning-rate scheduler, the AMP gradient scaler, every RNG (Python, NumPy,
torch CPU / CUDA, per rank) and the data position must come back too.

`RunGuard.capture()` collects them into one checkpoint payload with a manifest:
a SHA-256 digest of every component (over the exact bytes of every tensor) and
the list of required components that were not supplied. `RunGuard.restore()`
loads each component, re-computes its digest after loading and compares it
with the manifest, restores this rank's RNG, and returns this rank's data
position. Whether the restore reproduced the training state end to end is then
checked on the losses (policy.py, "rollback check").

Required for a complete checkpoint: model, optimizer, rng, data. The scheduler
and gradient scaler are saved when given; pass them whenever the run has one
(a schedule that is a pure function of the step needs no state).
"""

from __future__ import annotations

import hashlib
import pickle
import random

import numpy as np
import torch

COMPONENTS = ("model", "optimizer", "scheduler", "scaler", "rng", "data")
REQUIRED = ("model", "optimizer", "rng", "data")
PER_RANK = ("rng", "data")      # differ between data-parallel ranks: stored for every rank


def _feed(h, x) -> None:
    if torch.is_tensor(x):
        t = x.detach()
        if t.is_sparse:
            t = t.to_dense()
        h.update(f"T{t.dtype}{tuple(t.shape)}".encode())
        if t.numel():
            h.update(t.contiguous().reshape(-1).view(torch.uint8).cpu().numpy().tobytes())
    elif isinstance(x, np.ndarray):
        h.update(f"N{x.dtype}{x.shape}".encode())
        h.update(np.ascontiguousarray(x).tobytes())
    elif isinstance(x, dict):
        h.update(b"{")
        for k in sorted(x, key=repr):
            _feed(h, k)
            _feed(h, x[k])
        h.update(b"}")
    elif isinstance(x, (list, tuple)):
        h.update(b"[" if isinstance(x, list) else b"(")
        for v in x:
            _feed(h, v)
        h.update(b"]")
    elif x is None or isinstance(x, (str, int, float, bool, bytes, np.generic)):
        h.update(repr((type(x).__name__, x)).encode())
    else:
        h.update(pickle.dumps(x))


def digest(obj) -> str:
    """SHA-256 over a state dict (or any nesting of dicts, lists, tensors,
    arrays, numbers, strings): the exact bytes of every tensor, with dtype and shape."""
    h = hashlib.sha256()
    _feed(h, obj)
    return h.hexdigest()


def capture_rng() -> dict:
    st = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        st["cuda"] = torch.cuda.get_rng_state_all()
    return st


def to_cpu(x):
    """Host copy of a nesting of tensors (RNG states and data positions are host
    state, but `torch.load(map_location="cuda")` moves every tensor to the GPU)."""
    if torch.is_tensor(x):
        return x.cpu()
    if isinstance(x, dict):
        return {k: to_cpu(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return type(x)(to_cpu(v) for v in x)
    return x


def cuda_rng_mismatch(st: dict) -> str | None:
    """Why a saved CUDA RNG state cannot be restored exactly here, or None. Checked
    before anything is loaded, so a strict restore refuses without touching the run."""
    if "cuda" not in st:
        return None
    n_saved = len(st["cuda"])
    if not torch.cuda.is_available():
        return f"CUDA RNG saved for {n_saved} device(s), but CUDA is not available"
    if n_saved != torch.cuda.device_count():
        return f"CUDA RNG saved for {n_saved} device(s), {torch.cuda.device_count()} visible"
    return None


def restore_rng(st: dict) -> list[str]:
    """Restore the RNG states. Returns the problems, [] when every saved state was
    restored. A CUDA RNG saved for another device topology cannot be restored
    exactly: the current device's state is restored if it was saved, and the
    problem returned (strict restores check `cuda_rng_mismatch()` first and refuse)."""
    st = to_cpu(st)
    problems = []
    random.setstate(st["python"])
    np.random.set_state(st["numpy"])
    torch.set_rng_state(st["torch"])
    why = cuda_rng_mismatch(st)
    if "cuda" in st and why is None:
        torch.cuda.set_rng_state_all(st["cuda"])
    elif why is not None:
        if torch.cuda.is_available():
            dev = torch.cuda.current_device()
            if dev < len(st["cuda"]):
                torch.cuda.set_rng_state(st["cuda"][dev])
                why += ": restored the current device's state only"
        problems.append(why)
    return problems


def state_dict_of(obj):
    return obj.state_dict() if hasattr(obj, "state_dict") else obj


def load_into(obj, sd) -> None:
    obj.load_state_dict(sd)
