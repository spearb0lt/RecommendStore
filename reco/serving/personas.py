"""Personas: real dataset shoppers a visitor can "shop as", to see recommendations for someone with a
long history without building one click by click.

A persona is a dataset user's item history up to the end of the validation period, which is exactly
what the served models were fitted on. Only item indices are stored; the dataset's user id is not.
"""

from __future__ import annotations

import json
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.data.store import VAL, Dataset
from reco.serving.catalog import DEPT_NAMES, Catalog

PER_DEPARTMENT = 3
EXPLORERS = 4


def _describe(catalog: Catalog, history: np.ndarray, ts: np.ndarray) -> tuple[str, str, list[str]]:
    depts = Counter(catalog.depts[int(d)] for d in catalog.dept_idx[history])
    l1 = Counter(int(c) for c in catalog.cat_l1[history])
    top_depts = [d for d, _ in depts.most_common(3)]
    top_cats = [catalog.cat_name[c] for c, _ in l1.most_common(2)]
    n = len(history)
    share = depts[top_depts[0]] / n
    first_year = datetime.fromtimestamp(int(ts.min()) / 1000, UTC).year
    if len(depts) >= 4 and share < 0.5:
        label = f"Cross-department shopper: {top_cats[0]}"
    else:
        label = " and ".join(top_cats) if len(top_cats) == 2 else top_cats[0]
    mix = ", ".join(f"{DEPT_NAMES.get(d, d)} {round(100 * depts[d] / n)}%" for d in top_depts)
    description = f"{n} purchases since {first_year}. {mix}."
    return label, description, top_depts


def build_personas(
    ds: Dataset | None = None, catalog: Catalog | None = None, seed: int = 11
) -> dict[str, Any]:
    ds = ds or Dataset.load()
    catalog = catalog or Catalog.load()
    assert ds.n_items == catalog.n_items
    hist = ds.histories(VAL)
    lens = hist.lengths()
    rng = np.random.default_rng(seed)
    cut = ds.cut_ts(VAL)
    year = 365 * 86_400_000
    pool = np.flatnonzero((lens >= 15) & (lens <= 60))
    rng.shuffle(pool)
    chosen: list[int] = []
    per_dept: Counter = Counter()
    explorers = 0
    want = PER_DEPARTMENT * len(catalog.depts) + EXPLORERS
    for u in pool:
        if len(chosen) >= want:
            break
        items, ts = hist.of(int(u)), hist.ts_of(int(u))
        if (ts > cut - year).sum() < 3:
            continue  # active in the year before the cut, so "recent" means something
        depts = Counter(int(d) for d in catalog.dept_idx[items])
        main, main_n = depts.most_common(1)[0]
        share = main_n / len(items)
        if share >= 0.6 and per_dept[main] < PER_DEPARTMENT:
            per_dept[main] += 1
            chosen.append(int(u))
        elif len(depts) >= 4 and share < 0.5 and explorers < EXPLORERS:
            explorers += 1
            chosen.append(int(u))
    personas = []
    for pid, u in enumerate(chosen, start=1):
        items, ts = hist.of(u), hist.ts_of(u)
        label, description, top_depts = _describe(catalog, items, ts)
        personas.append(
            {
                "id": pid,
                "label": label,
                "description": description,
                "top_departments": top_depts,
                "n_interactions": len(items),
                "history": [int(i) for i in items],
                "sample_items": [int(i) for i in items[-4:][::-1]],
            }
        )
    personas.sort(key=lambda p: (catalog.depts.index(p["top_departments"][0]), p["label"]))
    for pid, p in enumerate(personas, start=1):
        p["id"] = pid
    return {
        "dataset_version": catalog.version,
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "history_upto": "end of validation period",
        "personas": personas,
    }


def write_personas(path: Path | None = None, **kw: Any) -> Path:
    path = Path(path or config.ARTIFACTS / "serving" / "personas.json")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(build_personas(**kw), indent=1), encoding="utf-8")
    return path
