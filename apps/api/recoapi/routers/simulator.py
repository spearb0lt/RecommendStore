"""The simulator playground: run policies against simulated shoppers. Everything here is simulated."""

from __future__ import annotations

import threading
from typing import Any

from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel, Field

from reco.sim import playground
from reco.sim.world import WORLD_DIR, World
from recoapi import schemas as S
from recoapi.deps import State, rate_limit
from recoapi.state import AppState

router = APIRouter(prefix="/v1/lab/simulator", tags=["lab"], dependencies=[Depends(rate_limit)])

# One run at a time: a run is CPU-bound and the free hosting tier has a single small core.
_busy = threading.Lock()


class SimulatorRun(BaseModel):
    policies: list[str] = Field(min_length=1, max_length=playground.MAX_POLICIES)
    variant: str = "base"
    requests: int = Field(3000, ge=100, le=playground.MAX_REQUESTS)
    slate: int = Field(5, ge=1, le=12)
    pool: int = Field(20, ge=2, le=60)
    seed: int = Field(0, ge=0, le=2_147_483_647)


def world_of(state: AppState) -> World | None:
    """The simulated world of the served catalog, loaded once from the cache written by
    `reco sim fit-world`. It is never fitted inside a request: that reads the whole dataset."""
    if "sim_world" not in state.extras:
        path = WORLD_DIR / f"world_{state.catalog.version}_seed0.npz"
        world = World.load(path) if path.is_file() else None
        if world is not None and world.n_items != state.catalog.n_items:
            world = None
        state.extras["sim_world"] = world
    return state.extras["sim_world"]


def served_models(state: AppState) -> dict[str, Any]:
    """The retrievers the policy book names and this deployment has artifacts for, loaded once.
    These are the same objects the storefront serves from."""
    store = state.engine.models
    names = sorted({r.model for policy in state.engine.book.policies.values() for r in policy.retrievers})
    out: dict[str, Any] = {}
    for name in names:
        model = store.get(name)
        if model is not None:
            out[name] = model
    return out


@router.get("/options")
def options(state: State) -> dict[str, Any]:
    world = world_of(state)
    return playground.options(world, served_models(state) if world is not None else {})


@router.post("/run", response_model=S.JsonDoc)
def run(body: SimulatorRun, state: State):
    world = world_of(state)
    if world is None:
        raise HTTPException(
            409, "the simulated world has not been built for this catalog (reco sim fit-world)"
        )
    if body.slate > body.pool:
        raise HTTPException(422, "the slate cannot be larger than the candidate pool")
    if not _busy.acquire(blocking=False):
        raise HTTPException(429, "a simulation is already running; try again in a moment")
    try:
        return playground.run(
            world,
            body.policies,
            served_models(state),
            variant=body.variant,
            requests=body.requests,
            slate=body.slate,
            pool=body.pool,
            seed=body.seed,
        )
    except KeyError as exc:
        raise HTTPException(404, str(exc.args[0]) if exc.args else "unknown policy or variant") from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    finally:
        _busy.release()
