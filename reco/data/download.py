"""Resumable HTTP helpers.

`iter_gzip_lines` decompresses a remote .gz file as it downloads, so a multi-gigabyte file can be
filtered without ever being stored. If the connection drops, it reconnects with an HTTP Range
request and keeps feeding the same decompressor, so no work is repeated.
"""

from __future__ import annotations

import time
import zlib
from collections.abc import Callable, Iterator
from pathlib import Path

import httpx

_TIMEOUT = httpx.Timeout(connect=30.0, read=120.0, write=30.0, pool=30.0)
_HEADERS = {"User-Agent": "recommendstore-data-pipeline/0.1"}


def remote_size(url: str) -> int | None:
    with httpx.Client(timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=True) as client:
        r = client.head(url)
        r.raise_for_status()
        size = r.headers.get("content-length")
        return int(size) if size else None


def _iter_bytes_resumable(
    url: str,
    start: int = 0,
    chunk_size: int = 1 << 20,
    max_retries: int = 12,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[bytes]:
    """Yield the body of `url` from byte `start`, reconnecting with Range on failure."""
    offset = start
    retries = 0
    total: int | None = None
    with httpx.Client(timeout=_TIMEOUT, headers=_HEADERS, follow_redirects=True) as client:
        while True:
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with client.stream("GET", url, headers=headers) as r:
                    if r.status_code == 416:  # range past the end: we already have everything
                        return
                    r.raise_for_status()
                    if offset and r.status_code != 206:
                        raise RuntimeError(f"server ignored Range for {url}; cannot resume safely")
                    if total is None:
                        length = r.headers.get("content-length")
                        total = (int(length) + offset) if length else None
                    for chunk in r.iter_raw(chunk_size):
                        offset += len(chunk)
                        retries = 0
                        if on_progress:
                            on_progress(len(chunk))
                        yield chunk
                if total is None or offset >= total:
                    return
                # the stream ended early without an exception: resume
            except (httpx.TransportError, httpx.HTTPStatusError) as exc:
                retries += 1
                if retries > max_retries:
                    raise RuntimeError(f"giving up on {url} at byte {offset}: {exc}") from exc
                time.sleep(min(60.0, 2.0**retries))


def iter_gzip_lines(
    url: str,
    on_progress: Callable[[int], None] | None = None,
) -> Iterator[bytes]:
    """Stream a remote gzip file and yield its decompressed lines (without the newline)."""
    decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
    tail = b""
    for chunk in _iter_bytes_resumable(url, on_progress=on_progress):
        data = chunk
        while data:
            out = decomp.decompress(data)
            if out:
                buf = tail + out
                lines = buf.split(b"\n")
                tail = lines.pop()
                yield from lines
            if decomp.eof:
                # multi-member gzip: start a new member with whatever input is left over
                data = decomp.unused_data
                decomp = zlib.decompressobj(16 + zlib.MAX_WBITS)
            else:
                data = b""
    if tail:
        yield tail


def fetch_file(url: str, dest: Path, on_progress: Callable[[int], None] | None = None) -> Path:
    """Download `url` to `dest`, resuming a partial file. Returns `dest`."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    size = remote_size(url)
    if dest.exists() and size is not None and dest.stat().st_size == size:
        return dest
    part = dest.with_suffix(dest.suffix + ".part")
    have = part.stat().st_size if part.exists() else 0
    if size is not None and have > size:
        part.unlink()
        have = 0
    with part.open("ab") as fh:
        for chunk in _iter_bytes_resumable(url, start=have, on_progress=on_progress):
            fh.write(chunk)
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f"size mismatch for {url}: got {part.stat().st_size}, expected {size}")
    part.replace(dest)
    return dest
