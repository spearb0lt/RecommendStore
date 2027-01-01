"""Paths and environment loading shared by the library, the CLI and the API."""

from __future__ import annotations

import os
import re
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(os.environ.get("RECO_ROOT", Path(__file__).resolve().parents[1]))

# .env.local is gitignored and holds machine-specific settings (never secrets themselves).
load_dotenv(ROOT / ".env.local", override=False)


def _dir(env: str, default: Path) -> Path:
    raw = os.environ.get(env)
    p = Path(raw) if raw else default
    return p if p.is_absolute() else (ROOT / p)


DATA = _dir("RECO_DATA_DIR", ROOT / "data")
RAW = DATA / "raw"
INTERIM = DATA / "interim"
PROCESSED = DATA / "processed"
BENCH = DATA / "benchmarks"
ARTIFACTS = _dir("RECO_ARTIFACTS_DIR", ROOT / "artifacts")
CONFIGS = ROOT / "configs"
DOCS = ROOT / "docs"


_ENV_LINE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=\s*(.*?)\s*$")


def _parse_env_file(path: Path) -> dict[str, str]:
    """Read KEY=value lines and silently skip everything else.

    A hand-edited keys file can hold stray text (notes, pasted snippets). A strict parser would
    warn about each such line, and a warning that echoes a line could leak a key into a log, so
    lines that are not plain assignments are ignored without comment.
    """
    out: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.lstrip().startswith("#"):
            continue
        m = _ENV_LINE.match(line)
        if not m:
            continue
        key, value = m.group(1), m.group(2)
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
            value = value[1:-1]
        elif " #" in value:
            value = value.split(" #", 1)[0].rstrip()
        if value:
            out[key] = value
    return out


def local_setting(name: str) -> str | None:
    """A setting of this checkout: the process environment first, then `.env.local` (gitignored).
    For values a command needs to talk to the local gateway. Never printed by the caller."""
    value = os.environ.get(name, "").strip()
    if value:
        return value
    path = ROOT / ".env.local"
    return _parse_env_file(path).get(name) if path.is_file() else None


@lru_cache(maxsize=1)
def secrets() -> dict[str, str]:
    """Provider API keys, read from the file named by RECO_SECRETS_FILE.

    The file lives outside the repository. Values are returned to the caller and are never
    logged, printed or written anywhere by this project. Process environment variables take
    precedence, so a deployment can inject keys without any file. Empty values are dropped.
    """
    out: dict[str, str] = {}
    path = os.environ.get("RECO_SECRETS_FILE", "").strip().strip('"')
    if path and Path(path).is_file():
        out.update(_parse_env_file(Path(path)))
    for key, value in os.environ.items():
        if value.strip() and (
            key.endswith(("_API_KEY", "_API_TOKEN", "_KEY", "_BASE_URL", "_ACCOUNT_ID"))
            or key == "LLM_PROVIDER"
        ):
            out[key] = value.strip()
    return out


def secret(name: str) -> str | None:
    return secrets().get(name)
