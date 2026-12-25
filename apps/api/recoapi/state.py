"""Process-wide state: the catalog, the engine, personas and the database session factory."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from sqlalchemy.orm import Session, sessionmaker

from reco import config
from reco.serving.catalog import Catalog
from reco.serving.engine import Engine
from recoapi.settings import Settings


@dataclass
class PersonaData:
    id: int
    label: str
    description: str
    top_departments: list[str]
    n_interactions: int
    history: list[int]
    sample_items: list[int]


@dataclass
class AppState:
    settings: Settings
    catalog: Catalog
    engine: Engine
    db: sessionmaker[Session]
    personas: dict[int, PersonaData] = field(default_factory=dict)
    lab_dir: Path = field(default_factory=lambda: config.ARTIFACTS / "lab")
    started: float = field(default_factory=time.time)
    reviews_loaded: bool | None = None  # resolved lazily with one cheap query
    extras: dict[str, Any] = field(default_factory=dict)

    def persona(self, persona_id: int | None) -> PersonaData | None:
        return None if persona_id is None else self.personas.get(int(persona_id))


def load_personas(path: Path | None, catalog: Catalog) -> dict[int, PersonaData]:
    path = path or config.ARTIFACTS / "serving" / "personas.json"
    if not Path(path).is_file():
        return {}
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if doc.get("dataset_version") not in (None, catalog.version):
        return {}  # personas index a different catalog: refuse rather than show wrong products
    out: dict[int, PersonaData] = {}
    for p in doc.get("personas", []):
        history = [int(i) for i in p["history"] if catalog.valid(i)]
        out[int(p["id"])] = PersonaData(
            id=int(p["id"]),
            label=p["label"],
            description=p["description"],
            top_departments=list(p.get("top_departments", [])),
            n_interactions=int(p.get("n_interactions", len(history))),
            history=history,
            sample_items=[int(i) for i in p.get("sample_items", history[-4:]) if catalog.valid(i)],
        )
    return out
