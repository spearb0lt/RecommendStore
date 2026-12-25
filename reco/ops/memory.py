"""How much memory a loaded model holds, for the monitor "memory per policy" (PLAN.md 12.3).

A process has one resident size, not one per policy, so the monitor has two parts:

    process_resident_mb   this process's resident memory, measured (the number a host's limit is about)
    policy_model_mb       per policy: the bytes of the arrays held by the models the policy uses

`model_bytes` walks a model object and adds up what it can see: NumPy arrays (a view counts its base
once), SciPy sparse matrices, byte strings (an ONNX model kept as bytes), and anything reachable
through attributes, dicts, lists and tuples of objects defined in this project. It is a lower bound.
Memory owned by a native library is counted only where the model also keeps the serialised form in
Python (the ONNX bytes); the working memory of an ONNX Runtime session, a FAISS index or a LightGBM
booster is not visible from here. The process reading is the one that includes everything.

Two policies that share a model each count it, so the per-policy numbers do not add up to the
process: they answer "what would this policy need if it were served alone".
"""

from __future__ import annotations

from typing import Any

import numpy as np
import scipy.sparse as sp

_MAX_DEPTH = 6


def object_bytes(obj: Any, _seen: set[int] | None = None, _depth: int = 0) -> int:
    """Bytes of the array data reachable from `obj` (see the module docstring for what is counted)."""
    seen = _seen if _seen is not None else set()
    if obj is None or _depth > _MAX_DEPTH or isinstance(obj, (str, int, float, bool, type)):
        return 0
    if isinstance(obj, np.ndarray):
        owner = obj
        while isinstance(owner.base, np.ndarray):
            owner = owner.base
        if id(owner) in seen:
            return 0
        seen.add(id(owner))
        return int(owner.nbytes)
    if id(obj) in seen:
        return 0
    seen.add(id(obj))
    if sp.issparse(obj):
        parts = [getattr(obj, name, None) for name in ("data", "indices", "indptr", "row", "col")]
        return sum(object_bytes(p, seen, _depth + 1) for p in parts)
    if isinstance(obj, (bytes, bytearray, memoryview)):
        return len(obj)
    if isinstance(obj, dict):
        return sum(object_bytes(v, seen, _depth + 1) for v in obj.values())
    if isinstance(obj, (list, tuple, set, frozenset)):
        if len(obj) > 10_000:  # a long plain list holds no arrays worth walking one by one
            return 0
        return sum(object_bytes(v, seen, _depth + 1) for v in obj)
    module = type(obj).__module__ or ""
    if module.startswith(("reco.", "recoapi.")) and hasattr(obj, "__dict__"):
        return sum(object_bytes(v, seen, _depth + 1) for v in vars(obj).values())
    return 0


def model_mb(model: Any) -> float:
    """`object_bytes` of one model, in MB (10^6 bytes, as the gate's resident memory is reported)."""
    return object_bytes(model) / 1e6
