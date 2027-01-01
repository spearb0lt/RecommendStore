"""Rail fill for a promotion: how often a policy cannot fill a surface's slate by itself.

The gate judges models from stored test rows. A surface serves a policy, though, and a policy can
be accurate where it has candidates and still have too few of them for this surface: the
interaction neighbours of a product nobody bought do not fill a rail restricted to its product
type, and the fallback's best-sellers take the empty places. No model row shows that. On
2027-01-01 the gate passed `rp3beta` as the challenger of the product page's "Similar items",
whose champion fills every rail; alone, `rp3beta` leaves most of them short.

So the promotion commands read one more stored measurement, next to the latency and memory ones.
`measure` serves a surface with one policy through the serving engine and counts the requests
where the policy's own candidates did not fill the slate. `rule` compares the challenger's share
with the champion's, measured on the same requests.

The requests. A surface seeded by the product on the page is asked for products drawn evenly from
the catalog, because every product has a page. Every other surface is asked with sampled shopper
histories that play each part a surface may seed from, as `reco ops measure-profile` does.

What it is not: a statement about quality. A rail filled with poor neighbours passes. It counts.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco.ops import gate as g

DEFAULT_REQUESTS = 2_000


def fill_dir(measured_dir: Path | None = None) -> Path:
    return Path(measured_dir or g.MEASURED_DIR) / "fill"


def _contexts(
    engine: Any, surface: str, policy_id: str, histories: Sequence[Sequence[int]], requests: int, seed: int
):
    """The requests of one measurement: the same ones for every policy, given the other arguments."""
    from reco.serving.engine import RecContext
    from reco.serving.policy import SURFACES

    spec = SURFACES[surface]
    n = engine.catalog.n_items
    rng = np.random.default_rng(seed)
    by_anchor = spec.seed == "anchor"
    if by_anchor:
        anchors = rng.choice(n, size=min(requests, n), replace=False)
    elif not histories:
        raise ValueError(f"{surface} is seeded by a shopper: sampled histories are needed")
    count = len(anchors) if by_anchor else min(requests, len(histories))
    now_ms = int(datetime.now(UTC).timestamp() * 1000)
    for row in range(count):
        history = [int(i) for i in histories[row % len(histories)]] if histories else []
        given = rng.choice(n, size=min(500, n), replace=False) if spec.scope == "given" else None
        yield RecContext(
            surface=surface,
            policy_id=policy_id,
            history=history,
            viewed=history[-5:],
            cart=history[-3:],
            wishlist=history[-3:],
            purchased=history[-5:],
            anchor_item=int(anchors[row]) if by_anchor else (history[-1] if history else None),
            candidates=None if given is None else given.astype(np.int64),
            shipping_gap=10.0,
            seed=row,
            now_ms=now_ms,
        )


def measure(
    engine: Any,
    surface: str,
    policy_id: str,
    histories: Sequence[Sequence[int]] = (),
    requests: int = DEFAULT_REQUESTS,
    seed: int = 0,
) -> dict[str, Any]:
    """Serve `surface` with `policy_id` and count the requests it could not fill by itself.

    short   the policy's own candidates were fewer than the slate: the fallback filled in, or the
            slate came back with fewer items than the surface shows (empty ones included)
    fewer   the slate came back with fewer items than the surface shows, fallback and all: the
            surface's scope does not hold enough products for this request, whatever the policy
    empty   nothing came back at all
    """
    from reco.serving.policy import SURFACES

    policy = engine.book.get(policy_id)
    if policy is None:
        raise KeyError(f"unknown policy {policy_id}")
    spec = SURFACES[surface]
    short = fewer = empty = served = 0
    for ctx in _contexts(engine, surface, policy_id, histories, requests, seed):
        slate = engine.recommend(ctx)
        served += 1
        own = bool(slate.items) and slate.policy.id == policy_id
        empty += not slate.items
        fewer += len(slate.items) < spec.k
        short += (not own) or bool(slate.fallback_used) or len(slate.items) < spec.k
    return {
        "surface": surface,
        "policy": policy_id,
        "config_hash": policy.config_hash(),
        "missing_models": sorted(engine.missing_models(policy_id)),
        "requests": served,
        "short": short / served if served else None,
        "short_requests": short,
        "fewer": fewer / served if served else None,
        "empty": empty / served if served else None,
        "k": spec.k,
        "seed": seed,
        "asked_with": "products drawn evenly from the catalog"
        if spec.seed == "anchor"
        else "sampled shopper histories",
        "measured_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "what": "share of requests where the policy's own candidates did not fill the slate, through the "
        "serving engine (no HTTP, no database)",
    }


def store(result: dict[str, Any], measured_dir: Path | None = None) -> Path:
    out = fill_dir(measured_dir)
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{result['surface']}__{result['policy']}.json"
    path.write_text(json.dumps(result, indent=1), encoding="utf-8", newline="\n")
    return path


def load(surface: str, policy_id: str, measured_dir: Path | None = None) -> dict[str, Any] | None:
    path = fill_dir(measured_dir) / f"{surface}__{policy_id}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


NAME = "fill: requests the policy cannot fill by itself"


def _usable(stored: dict[str, Any] | None, policy: Any, dataset_version: str, profile: str) -> str:
    """Why a stored measurement cannot be used for this policy; empty when it can."""
    if stored is None or stored.get("short") is None:
        return "is not measured"
    if stored.get("config_hash") != policy.config_hash():
        return "was measured with another configuration of the policy"
    if (stored.get("profile") or "local") != profile:
        return "was measured under another deployment profile"
    if dataset_version and stored.get("dataset_version") not in ("", None, dataset_version):
        return "was measured on another dataset version"
    return ""


def rule(
    surface: str,
    challenger: Any,
    champion: Any | None,
    cfg: g.GateConfig | None = None,
    *,
    measured_dir: Path | None = None,
    dataset_version: str = "",
    profile: str = "local",
) -> g.Rule:
    """The challenger may be short of a full slate at most `max_short_increase` more often than the
    champion, as a share of the same requests. `challenger` and `champion` are policy specs."""
    cfg = cfg or g.GateConfig()
    limit = cfg.max_short_increase
    if limit is None:
        return g.Rule(NAME, g.NOT_CHECKED, "no budget is configured for this rule")
    if champion is None:
        return g.Rule(NAME, g.NOT_CHECKED, f"{surface} has no champion policy to compare with")
    how = f"`reco ops measure-fill --surface {surface} --policy {champion.id} --policy {challenger.id}`"
    new, old = load(surface, challenger.id, measured_dir), load(surface, champion.id, measured_dir)
    for policy, stored in ((challenger, new), (champion, old)):
        if why := _usable(stored, policy, dataset_version, profile):
            return g.Rule(NAME, g.NOT_CHECKED, f"{policy.id} {why} on {surface}; run {how}", None, limit)
    assert new is not None and old is not None
    if (new["requests"], new["seed"]) != (old["requests"], old["seed"]):
        return g.Rule(
            NAME, g.NOT_CHECKED, f"the two policies were not measured on the same requests; run {how}", None, limit
        )  # fmt: skip
    more = float(new["short"]) - float(old["short"])
    ok = more <= limit
    detail = (
        f"{challenger.id} is short of a full slate on {new['short']:.1%} of {new['requests']:,} requests on "
        f"{surface}, {champion.id} on {old['short']:.1%}: {more * 100:+.1f} points "
        f"{'<=' if ok else '>'} {limit * 100:g} points allowed (measured {str(new['measured_at'])[:10]})"
    )
    return g.Rule(NAME, g.PASS if ok else g.FAIL, detail, more, float(limit))
