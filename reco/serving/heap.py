"""Hand memory that was freed back to the operating system.

Loading the catalog and the models allocates far more than what is kept: a Parquet file is parsed,
titles are tokenised, archives are unpacked. The interpreter frees all of that, but the C allocator
keeps the pages for later use, so the process stays as large as its busiest moment. On a host with
a 512 MB limit that is the difference between fitting and being killed (docs/deploy.md has the
measurements). `release()` is called once after start-up loading, never per request.
"""

from __future__ import annotations

import ctypes
import gc
import sys


def release() -> bool:
    """Collect garbage, then ask glibc to return free heap pages (`malloc_trim`). Returns whether
    the allocator was asked: False on Windows, macOS and musl, where this does nothing."""
    gc.collect()
    if not sys.platform.startswith("linux"):
        return False
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
        return True
    except (OSError, AttributeError):  # not glibc
        return False
