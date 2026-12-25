"""Lab, read-only: the experiments that are defined, who has been exposed, and what the event log
says so far. Nothing here starts, stops or edits an experiment; that is done in
configs/experiments.yaml. Results from real visitors are illustrative only."""

from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException

from recoapi import schemas as S
from recoapi.deps import Db, State, rate_limit
from recoapi.services import experiments as service

router = APIRouter(prefix="/v1/lab/experiments", tags=["lab"], dependencies=[Depends(rate_limit)])


@router.get("", response_model=S.ExperimentList)
def experiments(db: Db, state: State):
    """Definitions, exposure counts per variant and the sample-ratio check of every experiment."""
    return service.listing(db, state)


@router.get("/{experiment_id}", response_model=S.ExperimentResult)
def experiment(experiment_id: str, db: Db, state: State):
    """One experiment with its metric table (or, for an interleaving experiment, the preference test)."""
    exp = service.book(state).get(experiment_id)
    if exp is None:
        raise HTTPException(404, "Unknown experiment.")
    return service.result(db, state, exp)
