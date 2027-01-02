"""The Lab: see which policy serves each surface, switch it, compare two side by side, read the
offline results."""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query

from reco.rerank.rules import PRESETS
from reco.serving.engine import RecContext
from reco.serving.policy import SURFACES
from recoapi import schemas as S
from recoapi.deps import Db, Me, State, rate_limit
from recoapi.services import bandit, experiments, llm, monitors, recs, registry
from recoapi.services.shopper import load_shopper
from recoapi.state import AppState

router = APIRouter(prefix="/v1/lab", tags=["lab"], dependencies=[Depends(rate_limit)])

DOC_KINDS = {
    "ope",
    "bandits",
    "presets",
    "rl",
    "multitask",
    "experiments",
    "simulator",
    "model_cards",
    "data_card",
    "ablation",
    "cold_start",
    "rails",  # `reco eval similar`: the rails of similar products, and the promotion check's fill counts
    "complements",
    "tuning",  # `reco eval tuning-report`: trials per model, default against best, test before and after
    "health",
    # operations (docs/mlops.md): `gate`, `drift` and `loadtest` are written by `reco ops ...`;
    # `monitors` is computed from the event log when it is asked for
    "gate",
    "drift",
    "loadtest",
    "monitors",
    # the local MLOps profile: `registry` is what this gateway resolved (computed when asked for);
    # `pipeline` is written by `reco stream report` (event stream, lake, dbt models, feature store)
    "registry",
    "pipeline",
}
HEADLINE = ("ndcg@10", "recall@10", "recall@50", "coverage@10")


def _read_json(state: AppState, name: str) -> dict[str, Any] | None:
    path = state.lab_dir / name
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _offline(state: AppState) -> dict[str, dict[str, float]]:
    board = _read_json(state, "leaderboard_test.json") or {}
    out: dict[str, dict[str, float]] = {}
    for row in board.get("rows", []):
        out[row["model"]] = {m: row["metrics"][m]["value"] for m in HEADLINE if m in row.get("metrics", {})}
    return out


@router.get("/policies", response_model=S.PolicyList)
def policies(state: State):
    engine = state.engine
    offline = _offline(state)
    out = []
    for p in engine.book.policies.values():
        # offline numbers belong to a model; a single-model policy inherits its model's row
        metrics = offline.get(p.id) or (
            offline.get(p.retrievers[0].model, {}) if len(p.retrievers) == 1 else {}
        )
        out.append(
            {
                "id": p.id,
                "name": p.name,
                "family": p.family,
                "description": p.description,
                "retrievers": [r.model for r in p.retrievers],
                "ranker": p.ranker,
                "rerankers": list(p.rerankers),
                "exploration": p.explore.describe(),
                "surfaces": [s for s in SURFACES if engine.book.default_for(s) == p.id],
                "available": engine.available(p.id),
                "trained_on": p.trained_on
                if p.trained_on in ("amazon_reviews", "simulated", "benchmark", "none")
                else "none",
                "version": p.version,
                "offline": metrics,
            }
        )
    return {"policies": out, "defaults": {s: engine.book.default_for(s) for s in SURFACES}}


@router.get("/state", response_model=S.LabState)
def get_state_(me: Me):
    return recs.lab_of(me)


@router.put("/state", response_model=S.LabState)
def put_state(body: S.LabStateUpdate, me: Me, db: Db, state: State):
    lab = recs.lab_of(me)
    sent = body.model_fields_set
    if body.enabled is not None:
        lab["enabled"] = body.enabled
    if body.inspector is not None:
        lab["inspector"] = body.inspector
    if body.overrides is not None:
        for surface, policy_id in body.overrides.items():
            if surface not in SURFACES:
                raise HTTPException(400, f"Unknown surface: {surface}")
            if state.engine.book.get(policy_id) is None:
                raise HTTPException(400, f"Unknown policy: {policy_id}")
        lab["overrides"] = dict(body.overrides)
    if "reward_preset" in sent:
        if body.reward_preset is not None and body.reward_preset not in PRESETS:
            raise HTTPException(400, "Unknown reward preset.")
        lab["reward_preset"] = body.reward_preset
    if "llm_mode" in sent:
        lab["llm_mode"] = body.llm_mode
    me.user.lab = lab
    db.flush()
    return lab


@router.get("/compare", response_model=S.CompareResponse)
def compare(
    me: Me,
    db: Db,
    state: State,
    surface: S.Surface,
    policy_a: str,
    policy_b: str,
    item_id: int | None = None,
    k: Annotated[int, Query(ge=1, le=24)] = 12,
):
    """Two policies on the same shopper and surface. Nothing is logged: these slates are not shown in
    the store, so they must not enter the event log as impressions."""
    engine = state.engine
    for pid in (policy_a, policy_b):
        if engine.book.get(pid) is None:
            raise HTTPException(400, f"Unknown policy: {pid}")
    if item_id is not None and not state.catalog.valid(item_id):
        raise HTTPException(404, "This product does not exist.")
    shopper = load_shopper(db, state, me.user)
    _, preset, _ = recs.lab_choices(me, surface)
    now_ms = int(datetime.now(UTC).timestamp() * 1000)

    def run(pid: str):
        ctx = RecContext(
            surface=surface, history=shopper.history, viewed=shopper.viewed, cart=shopper.cart, wishlist=shopper.wishlist,
            purchased=shopper.purchased, anchor_item=item_id, k=k, policy_id=pid, reward_preset=preset, trace=True, now_ms=now_ms,
        )  # fmt: skip
        return engine.recommend(ctx)

    with llm.scope(llm.mode_of(state, me), shopper):  # the LLM re-ranker follows the session's mode
        a, b = run(policy_a), run(policy_b)
    sa, sb = set(a.items), set(b.items)
    union = sa | sb
    return {
        "a": recs.rec_response(state, a),
        "b": recs.rec_response(state, b),
        "overlap_at_k": round(len(sa & sb) / max(min(len(sa), len(sb)), 1), 4) if sa and sb else 0.0,
        "jaccard": round(len(sa & sb) / len(union), 4) if union else 0.0,
        "metrics_a": engine.slate_metrics(a.items),
        "metrics_b": engine.slate_metrics(b.items),
    }


@router.get("/leaderboard", response_model=S.Leaderboard)
def leaderboard(state: State, split: Annotated[str, Query(pattern="^(val|test)$")] = "test"):
    doc = _read_json(state, f"leaderboard_{split}.json")
    if doc is None:
        raise HTTPException(404, "The leaderboard has not been generated yet.")
    return doc


@router.get("/docs/{kind}", response_model=S.JsonDoc)
def lab_doc(kind: str, state: State, db: Db):
    if kind not in DOC_KINDS or not re.fullmatch(r"[a-z_]+", kind):
        raise HTTPException(404, "Unknown document.")
    if kind == "health":
        return {"kind": "health", "generated_at": datetime.now(UTC), "data": health_doc(state)}
    if kind == "monitors":
        return {"kind": "monitors", "generated_at": datetime.now(UTC), "data": monitors.lab_doc(db, state)}
    if kind == "registry":
        return {"kind": "registry", "generated_at": datetime.now(UTC), "data": registry.lab_doc(state)}
    doc = _read_json(state, f"{kind}.json")
    if doc is None:
        raise HTTPException(404, "This document has not been generated yet.")
    data = doc.get("data", doc)
    if kind == "experiments":  # the stored document is simulated; the live experiments are added here
        data = experiments.with_live(db, state, data)
    if kind == "bandits":  # likewise: the stored document is simulated, the live bandit's state is added here
        data = bandit.with_live(db, state, data)
    return {"kind": kind, "generated_at": doc.get("generated_at"), "data": data}


def health_doc(state: AppState) -> dict[str, Any]:
    engine = state.engine
    rows = [
        [
            p.id,
            p.family,
            "yes" if engine.available(p.id) else "no",
            ", ".join(engine.missing_models(p.id)) or "none",
        ]
        for p in engine.book.policies.values()
    ]
    loaded = engine.models.loaded()
    monitor_tiles = monitors.health_block(state)  # how many monitors are in alarm; None if unreadable
    return {
        "blocks": [
            {
                "type": "cards",
                "items": [
                    {"label": "Catalog items", "value": f"{state.catalog.n_items:,}"},
                    {"label": "Dataset version", "value": state.catalog.version},
                    {
                        "label": "Policies available",
                        "value": f"{sum(engine.available(p) for p in engine.book.policies)} of {len(engine.book.policies)}",
                    },
                    {"label": "Models in memory", "value": str(len(loaded))},
                    {"label": "Profile", "value": state.settings.reco_profile},
                ],
            },
            {
                "type": "table",
                "title": "Policies",
                "columns": ["Policy", "Family", "Available", "Missing models"],
                "rows": rows,
            },
            *([monitor_tiles] if monitor_tiles else []),
        ]
    }
