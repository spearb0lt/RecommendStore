"""The response cache: an in-process LRU in front of an optional SQLite file.

Keys are built by `cache_key` from the task, the LLM mode, a hash of the provider-independent prompt
(template version plus the facts given to the model) and the item ids involved. The provider and
model are deliberately not part of the key: a cached sentence is as good whoever wrote it, and a
fallback to another provider must not turn every hit into a miss.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from collections.abc import Iterable
from pathlib import Path
from typing import Any


def prompt_hash(*parts: Any) -> str:
    raw = json.dumps(parts, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.blake2b(raw.encode("utf-8"), digest_size=12).hexdigest()


def cache_key(task: str, mode: str, prompt: str, item_ids: Iterable[int]) -> str:
    ids = ",".join(str(int(i)) for i in item_ids)
    return f"{task}:{mode}:{prompt}:{ids}"


class SqliteStore:
    """A tiny persistent key-value table. One connection, guarded by a lock."""

    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        with self._lock:
            self._db.execute(
                "CREATE TABLE IF NOT EXISTS llm_cache (key TEXT PRIMARY KEY, value TEXT NOT NULL, ts REAL NOT NULL)"
            )
            self._db.commit()

    def get(self, key: str, min_ts: float) -> str | None:
        with self._lock:
            row = self._db.execute("SELECT value, ts FROM llm_cache WHERE key = ?", (key,)).fetchone()
        return row[0] if row and row[1] >= min_ts else None

    def put(self, key: str, value: str, ts: float) -> None:
        with self._lock:
            self._db.execute(
                "INSERT OR REPLACE INTO llm_cache (key, value, ts) VALUES (?, ?, ?)", (key, value, ts)
            )
            self._db.commit()

    def count(self) -> int:
        with self._lock:
            return int(self._db.execute("SELECT COUNT(*) FROM llm_cache").fetchone()[0])

    def close(self) -> None:
        with self._lock:
            self._db.close()


class ResponseCache:
    def __init__(
        self, max_entries: int = 5000, ttl_s: float = 30 * 86_400.0, store: SqliteStore | None = None
    ) -> None:
        self.max_entries = max(int(max_entries), 1)
        self.ttl_s = float(ttl_s)
        self._store = store
        self._lock = threading.Lock()
        self._mem: OrderedDict[str, tuple[str, float]] = OrderedDict()
        self.hits = 0
        self.misses = 0
        self.writes = 0

    def _remember(self, key: str, value: str, ts: float) -> None:
        self._mem[key] = (value, ts)
        self._mem.move_to_end(key)
        while len(self._mem) > self.max_entries:
            self._mem.popitem(last=False)

    def get(self, key: str) -> str | None:
        now = time.time()
        with self._lock:
            hit = self._mem.get(key)
            if hit is not None and now - hit[1] <= self.ttl_s:
                self._mem.move_to_end(key)
                self.hits += 1
                return hit[0]
            if hit is not None:
                del self._mem[key]
        value = None
        if self._store is not None:
            try:
                value = self._store.get(key, now - self.ttl_s)
            except sqlite3.Error:
                value = None
        with self._lock:
            if value is None:
                self.misses += 1
                return None
            self._remember(key, value, now)
            self.hits += 1
            return value

    def put(self, key: str, value: str) -> None:
        now = time.time()
        with self._lock:
            self._remember(key, value, now)
            self.writes += 1
        if self._store is not None:
            with contextlib.suppress(sqlite3.Error):  # the entry still lives in memory
                self._store.put(key, value, now)

    def stats(self) -> dict[str, Any]:
        with self._lock:
            out = {
                "entries": len(self._mem),
                "max_entries": self.max_entries,
                "hits": self.hits,
                "misses": self.misses,
                "writes": self.writes,
                "persistent": self._store is not None,
            }
        return out

    def close(self) -> None:
        if self._store is not None:
            self._store.close()
