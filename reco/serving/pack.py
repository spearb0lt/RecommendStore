"""The serving pack: exactly the files an API process of one deployment profile reads.

The repository holds no data and no fitted model (the dataset states no licence), so a host cannot
be built from a clone alone. `reco serve pack` collects what the gateway needs into one directory
with the layout of the project root, so that directory can be mounted into the serving container,
baked into a private image, or uploaded to wherever the host pulls from:

    <out>/data/processed/items.parquet, categories.parquet, manifest.json     the catalog
    <out>/artifacts/models/<name>/...          one directory per model the profile publishes
    <out>/artifacts/serving/personas.json      the "shop as" personas, when they were built
    <out>/artifacts/lab/*.json                 the Lab's stored documents, when they exist
    <out>/pack.json                            what is in it: every file with its size and SHA-256

Nothing else is copied: no interactions, no users, no reviews, no training checkpoints, no logs and
no key. ("Pack", because a bundle in this project is a clubbed offer.) A pack is derived from the dataset and must stay out of git like everything under `data/`
and `artifacts/`; the default output directory is inside `artifacts/` for that reason.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco import config
from reco.serving.policy import PolicyBook, load_policies

CATALOG_FILES = ("items.parquet", "categories.parquet", "manifest.json")
MANIFEST = "pack.json"


@dataclass(frozen=True)
class Entry:
    source: Path
    target: str  # path inside the pack, with forward slashes


def models_of(book: PolicyBook) -> list[str]:
    """The models a gateway under this book may load: the profile's list, or every model any policy
    names when the profile publishes everything."""
    if book.published is not None:
        return sorted(book.published)
    return sorted({m for p in book.policies.values() for m in p.models})


def plan(
    book: PolicyBook, data: Path | None = None, artifacts: Path | None = None
) -> tuple[list[Entry], list[str]]:
    """The files to copy and the models that are named but not on the disk. The catalog is
    required (FileNotFoundError); a missing model is reported, because the engine serves without
    it: the policies that need it degrade or fall back, exactly as on a host where it is absent."""
    data = Path(data or config.DATA)
    artifacts = Path(artifacts or config.ARTIFACTS)
    entries: list[Entry] = []
    for name in CATALOG_FILES:
        source = data / "processed" / name
        if not source.is_file():
            raise FileNotFoundError(f"the catalog file {name} is missing from the processed data directory")
        entries.append(Entry(source, f"data/processed/{name}"))
    missing: list[str] = []
    for model in models_of(book):
        root = artifacts / "models" / model
        files = sorted(p for p in root.rglob("*") if p.is_file()) if root.is_dir() else []
        if not files:
            missing.append(model)
            continue
        entries += [Entry(p, f"artifacts/models/{model}/{p.relative_to(root).as_posix()}") for p in files]
    personas = artifacts / "serving" / "personas.json"
    if personas.is_file():
        entries.append(Entry(personas, "artifacts/serving/personas.json"))
    lab = artifacts / "lab"
    if lab.is_dir():
        entries += [Entry(p, f"artifacts/lab/{p.name}") for p in sorted(lab.glob("*.json"))]
    return entries, missing


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def build(
    out: Path,
    profile: str | None = None,
    data: Path | None = None,
    artifacts: Path | None = None,
    book: PolicyBook | None = None,
) -> dict[str, Any]:
    """Write the pack to `out` and return its manifest. `out` is replaced when it holds a pack
    of this tool (a `pack.json`), and refused when it holds anything else, so a mistyped path can
    never delete a directory that is not a pack."""
    out = Path(out)
    book = book or load_policies(profile=profile or None)
    entries, missing = plan(book, data, artifacts)
    if out.exists():
        if not out.is_dir() or (any(out.iterdir()) and not (out / MANIFEST).is_file()):
            raise FileExistsError(f"{out} exists and is not a serving pack; choose another directory")
        shutil.rmtree(out)
    files = []
    for entry in entries:
        target = out / entry.target
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(entry.source, target)
        files.append({"path": entry.target, "bytes": target.stat().st_size, "sha256": _sha256(target)})
    catalog = json.loads((out / "data" / "processed" / "manifest.json").read_text(encoding="utf-8"))
    models = sorted({f["path"].split("/")[2] for f in files if f["path"].startswith("artifacts/models/")})
    manifest = {
        "profile": profile or "",
        "created_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": catalog.get("dataset_version", "unknown"),
        "models": models,
        "missing_models": missing,
        "files": files,
        "bytes": sum(f["bytes"] for f in files),
    }
    (out / MANIFEST).write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    return manifest


def verify(out: Path) -> list[str]:
    """Problems of a pack on disk against its own manifest: files that are missing, of another
    size or with another hash, and files the manifest does not list. Empty when it is intact."""
    out = Path(out)
    path = out / MANIFEST
    if not path.is_file():
        return [f"no {MANIFEST}: not a serving pack"]
    manifest = json.loads(path.read_text(encoding="utf-8"))
    problems: list[str] = []
    listed = set()
    for row in manifest.get("files", []):
        listed.add(row["path"])
        target = out / row["path"]
        if not target.is_file():
            problems.append(f"missing: {row['path']}")
        elif target.stat().st_size != row["bytes"] or _sha256(target) != row["sha256"]:
            problems.append(f"changed: {row['path']}")
    on_disk = sorted(p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file())
    problems += [f"not in the manifest: {f}" for f in on_disk if f != MANIFEST and f not in listed]
    return problems
