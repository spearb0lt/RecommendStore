"""Refuse to commit what this public repository must never hold.

Run by pre-commit with the staged file names as arguments (and by CI over every tracked file):

    python scripts/check_staged.py FILE...

Three rules, from CLAUDE.md:
  1. Nothing derived from the dataset goes into git: no data, embeddings or model weights.
  2. No secrets file, and no key that looks like a real one.
  3. The location of the keys file stays out of committed files; it is read from RECO_SECRETS_FILE.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path, PurePosixPath

DATA_SUFFIXES = {
    ".parquet", ".npy", ".npz", ".onnx", ".faiss", ".lgb", ".pt", ".pth", ".ckpt", ".safetensors", ".pkl",
    ".pickle", ".joblib", ".duckdb", ".db", ".sqlite", ".h5", ".hdf5", ".feather", ".arrow", ".bin", ".gz",
    ".zip", ".tar",
}  # fmt: skip
DATA_DIRS = ("data", "artifacts", "mlruns", "mlartifacts")
ALLOWED_PREFIXES = ("tests/fixtures/",)
SECRET_NAMES = re.compile(r"(^|/)\.env(\..+)?$|\.(pem|key|p12|pfx)$|(^|/)id_(rsa|ed25519)$")
SECRET_ALLOWED = {".env.example"}
MAX_BYTES = 2_000_000  # a committed file larger than this is almost certainly data
TEXT_LIMIT = 1_500_000

# Provider key shapes (prefix and a long random tail). A placeholder such as sk-xxxx or sk-test-fake
# does not match: the tail must be long and must not be one repeated character.
KEY_PATTERNS = [
    re.compile(r"\bsk-ant-[A-Za-z0-9_\-]{32,}"),
    re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9_\-]{40,}"),
    re.compile(r"\bgsk_[A-Za-z0-9]{40,}"),
    re.compile(r"\bhf_[A-Za-z0-9]{30,}"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{35}\b"),
    re.compile(r"\bghp_[A-Za-z0-9]{36}\b"),
    re.compile(r"\bgithub_pat_[A-Za-z0-9_]{60,}"),
    re.compile(r"\bxai-[A-Za-z0-9]{40,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
]
# an absolute path to a .env file outside the repository, or an assignment that pins the secrets path
SECRETS_PATH = re.compile(
    r"RECO_SECRETS_FILE\s*[=:]\s*[\"']?(?:[A-Za-z]:[\\/]|/|~)[^\s\"']+"
    r"|[A-Za-z]:[\\/](?:[^\\/\s\"'<>|]+[\\/])+\.env\b"
)


def _is_placeholder(match: str) -> bool:
    tail = re.sub(r"^[A-Za-z_\-]+", "", match)
    return len(set(tail)) <= 4 or any(
        w in match.lower() for w in ("example", "placeholder", "fake", "dummy", "xxxx")
    )


def problems_of(path: str, root: Path | None = None) -> list[str]:
    """Why this file must not be committed (empty when it may be)."""
    posix = PurePosixPath(path.replace("\\", "/"))
    name = str(posix)
    out: list[str] = []
    allowed = name.startswith(ALLOWED_PREFIXES)
    if posix.parts and posix.parts[0] in DATA_DIRS:
        out.append(f"{name}: lives under {posix.parts[0]}/, which is never committed")
    if posix.suffix.lower() in DATA_SUFFIXES and not allowed:
        out.append(f"{name}: {posix.suffix} files (data, embeddings, weights) are never committed")
    if SECRET_NAMES.search(name) and posix.name not in SECRET_ALLOWED:
        out.append(f"{name}: looks like a secrets file")
    file = (root or Path.cwd()) / name
    if not file.is_file():
        return out  # deleted in this commit, or a name-only check
    size = file.stat().st_size
    if size > MAX_BYTES and not allowed and posix.suffix.lower() not in {".ipynb", ".lock", ".json"}:
        out.append(f"{name}: {size / 1e6:.1f} MB is too large for a source file")
    if size > TEXT_LIMIT:
        return out
    try:
        text = file.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError):
        return out  # binary: the suffix rules above are what applies
    keys = [m for pattern in KEY_PATTERNS for m in pattern.finditer(text) if not _is_placeholder(m.group(0))]
    if keys:  # one line per file is enough to stop the commit; the value itself is never printed
        line = text.count("\n", 0, min(m.start() for m in keys)) + 1
        out.append(f"{name}:{line}: looks like a real key or private key (value not shown)")
    if name != "scripts/check_staged.py" and (found := SECRETS_PATH.search(text)):
        line = text.count("\n", 0, found.start()) + 1
        out.append(f"{name}:{line}: names the location of a keys file; it belongs in .env.local only")
    return out


def main(argv: list[str]) -> int:
    found = [p for path in argv for p in problems_of(path)]
    for problem in found:
        print(problem, file=sys.stderr)
    if found:
        print(
            f"\n{len(found)} problem(s). Nothing derived from the data and no secret goes into this repository.",
            file=sys.stderr,
        )
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
