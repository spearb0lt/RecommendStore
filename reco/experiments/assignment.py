"""Assignment: a deterministic hash of visitor, experiment and salt into buckets.

    bucket = blake2b(salt | experiment id | purpose | visitor id) mod 10,000

Two independent hashes are taken per visitor and experiment. The `enrol` bucket decides whether the
visitor is held out; the `variant` bucket decides the variant by cumulative weight. Keeping them
apart means a holdout can be widened or narrowed without moving anyone between variants.

Nothing is stored to make this work: the same inputs give the same variant in every process and on
every machine (Python's own `hash()` is salted per process and is not used). The experiment id and
the salt are part of the hash input, so two experiments split the same visitors independently, and
changing the salt of an experiment re-randomises it.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable

from reco.experiments.config import HOLDOUT, INTERLEAVED, Experiment

N_BUCKETS = 10_000


def bucket(visitor_id: str, experiment_id: str, salt: str, purpose: str = "variant") -> int:
    """A bucket in [0, N_BUCKETS). 2^64 is not a multiple of 10,000; the bias is below 1e-15."""
    key = f"{salt}|{experiment_id}|{purpose}|{visitor_id}".encode()
    return int.from_bytes(hashlib.blake2b(key, digest_size=8).digest(), "big") % N_BUCKETS


def variant_of_bucket(exp: Experiment, b: int) -> str:
    """Variants own consecutive bucket ranges in the order they are listed, sized by weight."""
    edge = 0.0
    for name, share in exp.shares.items():
        edge += share * N_BUCKETS
        if b < round(edge):
            return name
    return exp.variants[-1].name


def assign(exp: Experiment, visitor_id: str) -> str:
    """The logged variant name for this visitor: a variant, "interleaved", or "holdout"."""
    if exp.holdout > 0 and bucket(visitor_id, exp.id, exp.salt, "enrol") < round(exp.holdout * N_BUCKETS):
        return HOLDOUT
    if exp.interleave:
        return INTERLEAVED
    return variant_of_bucket(exp, bucket(visitor_id, exp.id, exp.salt, "variant"))


def assign_many(exp: Experiment, visitor_ids: Iterable[str]) -> list[str]:
    return [assign(exp, v) for v in visitor_ids]
