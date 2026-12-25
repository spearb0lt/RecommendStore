"""Serving measurements for the promotion gate: p95 latency and resident memory.

The offline evaluation records neither, so two of the gate's rules stay "not checked" until this
has run for a model. `measure` loads the catalog and that one model into the real serving engine,
asks it for slates from sampled user histories, and reports the p95 of the engine time and the
process's resident memory afterwards. The result is stored under artifacts/ops/gate/ and read by
the gate from then on.

What the numbers are and are not: the latency is the engine time for one model behind the usual
exploration layer, with no HTTP and no database; the memory is this process with the catalog and
one model, not a serving process with the whole default policy set. Both depend on what else the
machine is doing, so the stored file says when it was measured.
"""

from __future__ import annotations

import ctypes
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco import config
from reco.ops.gate import MEASURED_DIR
from reco.ops.rollout import percentile


def resident_mb() -> float | None:
    """Resident memory of this process in MB, or None where it cannot be read without a new dependency."""
    if sys.platform == "win32":

        class Counters(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(Counters)
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        psapi = ctypes.WinDLL("psapi", use_last_error=True)
        kernel32.GetCurrentProcess.restype = ctypes.c_void_p
        psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong]
        handle = kernel32.GetCurrentProcess()
        if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return None
        return counters.WorkingSetSize / 1e6
    statm = Path("/proc/self/statm")
    if statm.is_file():
        return int(statm.read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 1e6
    return None


def sample_histories(n: int, seed: int = 0, max_len: int = 50, root: Path | None = None) -> list[list[int]]:
    """Histories of `n` users from the training and validation periods, read with DuckDB."""
    import duckdb

    path = str(Path(root or config.PROCESSED) / "interactions.parquet").replace("\\", "/").replace("'", "''")
    con = duckdb.connect()
    try:
        con.execute("SET threads = 2")
        con.execute("SET memory_limit = '512MB'")
        rows = con.execute(
            f"""
            WITH users AS (
                SELECT user_idx FROM (SELECT DISTINCT user_idx FROM read_parquet('{path}') WHERE split <= 1)
                USING SAMPLE reservoir({int(n)} ROWS) REPEATABLE ({int(seed) % 2**31})
            )
            SELECT list(item_idx ORDER BY ts) FROM read_parquet('{path}')
            WHERE split <= 1 AND user_idx IN (SELECT user_idx FROM users)
            GROUP BY user_idx ORDER BY user_idx
            """
        ).fetchall()
    finally:
        con.close()
    return [[int(i) for i in items[-max_len:]] for (items,) in rows]


def measure(
    model: str,
    requests: int = 300,
    warmup: int = 20,
    seed: int = 0,
    k: int = 20,
    surface: str = "home_for_you",
) -> dict[str, Any]:
    """Time `requests` slates of `k` items from one model in the serving engine."""
    from reco.serving.catalog import Catalog
    from reco.serving.engine import Engine, ModelStore, RecContext
    from reco.serving.policy import PolicyBook, PolicySpec, RetrieverSpec, load_policies

    book = load_policies()
    policy = PolicySpec(
        id=f"gate_{model}",
        name=f"Gate: {model}",
        family="gate",
        description="One model behind the default exploration layer, for the gate's serving measurement.",
        retrievers=(RetrieverSpec(model=model),),
        fallback=None,
    )
    engine = Engine(
        Catalog.load(), PolicyBook({**book.policies, policy.id: policy}, book.defaults), ModelStore()
    )
    if not engine.available(policy.id):
        raise FileNotFoundError(f"no saved artifact for {model} under artifacts/models")
    histories = sample_histories(requests + warmup, seed)
    if not histories:
        raise RuntimeError("no user histories could be read from data/processed")
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    latencies: list[float] = []
    served = 0
    for i, history in enumerate(histories):
        slate = engine.recommend(
            RecContext(surface=surface, history=history, k=k, policy_id=policy.id, now_ms=now_ms)
        )
        if i >= warmup:
            latencies.append(slate.latency_ms)
            served += int(bool(slate.items) and slate.policy.id == policy.id)
    return {
        "model": model,
        "serving_p50_ms": round(percentile(latencies, 0.50), 3),
        "serving_p95_ms": round(percentile(latencies, 0.95), 3),
        "resident_mb": None if (rss := resident_mb()) is None else round(rss, 1),
        "requests": len(latencies),
        "served_by_model": served,
        "k": k,
        "surface": surface,
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "what": "engine time for one slate (no HTTP, no database); resident memory of a process holding the "
        "catalog and this model only",
    }


def store(result: dict[str, Any], out_dir: Path | None = None) -> Path:
    out_dir = Path(out_dir or MEASURED_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{result['model']}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    return path
