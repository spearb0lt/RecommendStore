"""The simulator playground: run policies against simulated shoppers and watch reward and regret.

Every number this module returns is SIMULATED. The result is a Lab document (docs/lab-documents.md),
so the web Lab renders it with the same component as every other analysis page.

How a run works. Requests arrive in batches of fresh shoppers. Every policy faces the same shoppers
and the same candidate pools, and the simulator's random numbers are restarted from the same seed
for each of them, so the policies differ only in what they show. For each slate the expected number
of clicks is computed exactly from the behaviour model; the curves are sums of those, which is why
they are smooth. Realised clicks, carts and purchases are sampled as well and reported in the table.

Regret is measured against a reference that reads the simulator's ground truth: the candidates
ranked by their true attraction. It is the best ranking under position-based examination, and a
strong (not provably best) one under the cascade and single-choice variants. No real policy can be
that reference; it is there to give the curves a zero line.
"""

from __future__ import annotations

import zlib
from datetime import UTC, datetime
from typing import Any

import numpy as np

from reco.explore.sampler import ExploreConfig
from reco.sim import labdoc
from reco.sim.policies import (
    ModelScorer,
    SlatePolicy,
    category_scorer,
    popularity_scorer,
    uniform_policy,
)
from reco.sim.variants import VARIANTS, make_env
from reco.sim.world import World

MAX_REQUESTS = 20_000
MAX_POLICIES = 4
BATCH = 500
POINTS = 60
SERVING = ExploreConfig()

BUILTIN: dict[str, str] = {
    "uniform": "Uniform random slates: the floor.",
    "popular": "Most popular items of the pool first.",
    "category": "Items from the categories of the shopper's history first.",
}
# rankers and exported tables are not policies over a candidate pool
_SKIP_FAMILIES = ("ranker",)


def model_policies(world: World, models: dict[str, Any]) -> dict[str, Any]:
    """The fitted recommenders that can act in this world: same catalog, scored from a history."""
    out: dict[str, Any] = {}
    for name, model in sorted(models.items()):
        if name in BUILTIN or name.endswith("_i2i"):
            continue
        if getattr(model, "family", "") in _SKIP_FAMILIES or not getattr(model, "uses_history", True):
            continue
        if int(getattr(model, "n_items", 0)) != world.n_items:
            continue
        out[name] = model
    return out


def options(world: World | None, models: dict[str, Any]) -> dict[str, Any]:
    """What the playground can run right now."""
    policies = [
        {"id": name, "label": name, "family": "baseline", "note": note} for name, note in BUILTIN.items()
    ]
    if world is not None:
        for name, model in model_policies(world, models).items():
            policies.append({"id": name, "label": name, "family": str(model.family), "note": None})
    return {
        "simulated": True,
        "ready": world is not None,
        "policies": policies if world is not None else [],
        "variants": [{"id": key, "label": v["label"], "what": v["what"]} for key, v in VARIANTS.items()],
        "limits": {
            "max_requests": MAX_REQUESTS,
            "max_policies": MAX_POLICIES,
            "max_slate": 12,
            "max_pool": 60,
        },
        "defaults": {
            "policies": ["popular", "category"],
            "variant": "base",
            "requests": 3000,
            "slate": 5,
            "pool": 20,
        },
    }


def _policy(world: World, name: str, k: int, models: dict[str, Any], seed: int) -> SlatePolicy:
    if name == "uniform":
        return uniform_policy(world.n_items, k, seed)
    if name == "popular":
        return SlatePolicy(popularity_scorer(world.public), SERVING, k, name)
    if name == "category":
        return SlatePolicy(category_scorer(world.public), SERVING, k, name)
    usable = model_policies(world, models)
    if name not in usable:
        raise KeyError(f"unknown or unavailable policy {name!r}")
    return SlatePolicy(ModelScorer(usable[name], world.public, name), SERVING, k, name)


def _reference_slates(env: Any, obs: dict[str, Any], k: int) -> np.ndarray:
    """Top-k candidates by true attraction (privileged). Ties break on the pool position."""
    cand = np.asarray(obs["candidates"], dtype=np.int64)
    order = np.argsort(-env.true_attraction(cand), axis=1, kind="stable")[:, :k]
    return np.take_along_axis(cand, order, axis=1)


def simulate(
    world: World,
    names: list[str],
    models: dict[str, Any] | None = None,
    variant: str = "base",
    requests: int = 3000,
    slate: int = 5,
    pool: int = 20,
    seed: int = 0,
    batch: int = BATCH,
) -> dict[str, Any]:
    """Per-request arrays for every policy and for the reference, on common shoppers."""
    names = list(dict.fromkeys(names))
    if not names:
        raise ValueError("choose at least one policy")
    if len(names) > MAX_POLICIES:
        raise ValueError(f"at most {MAX_POLICIES} policies per run")
    if variant not in VARIANTS:
        raise KeyError(f"unknown simulator variant {variant!r}")
    if not 1 <= slate <= pool:
        raise ValueError("the slate must hold between 1 item and the pool size")
    n = int(np.clip(requests, 1, MAX_REQUESTS))
    batch = int(min(batch, n))
    env = make_env(world, variant, n_users=batch, slate_size=slate, n_candidates=pool)
    policies = {name: _policy(world, name, slate, models or {}, seed) for name in names}
    # a policy's own random stream depends on its name only, so adding a policy to a run changes nothing else
    rngs = {name: np.random.default_rng([seed, zlib.crc32(name.encode())]) for name in names}
    keys = ("expected", "click", "cart", "purchase", "revenue")
    acc: dict[str, dict[str, list[np.ndarray]]] = {name: {key: [] for key in keys} for name in names}
    reference: list[np.ndarray] = []
    done, b = 0, 0
    while done < n:
        batch_seed = int(np.random.SeedSequence([seed, 7919, b]).generate_state(1)[0])
        obs = env.reset(seed=batch_seed)
        reference.append(env.expected_reward(_reference_slates(env, obs, slate)))
        for name, policy in policies.items():
            obs = env.reset(seed=batch_seed)  # the same shoppers, pools and random stream for everyone
            items = policy.act(obs, rngs[name]).items
            acc[name]["expected"].append(env.expected_reward(items))
            _, _, _, _, info = env.step(items)
            for key in ("click", "cart", "purchase", "revenue"):
                acc[name][key].append(np.asarray(info[key], dtype=np.float64).sum(axis=1))
        done += batch
        b += 1
    out = {name: {key: np.concatenate(parts)[:n] for key, parts in per.items()} for name, per in acc.items()}
    return {"n": n, "policies": out, "reference": np.concatenate(reference)[:n], "variant": variant}


def _checkpoints(n: int, points: int = POINTS) -> np.ndarray:
    return np.unique(np.linspace(1, n, num=min(points, n)).round().astype(np.int64))


def run(
    world: World,
    names: list[str],
    models: dict[str, Any] | None = None,
    variant: str = "base",
    requests: int = 3000,
    slate: int = 5,
    pool: int = 20,
    seed: int = 0,
) -> dict[str, Any]:
    """Simulate and return the result as a Lab document."""
    sim = simulate(world, names, models, variant, requests, slate, pool, seed)
    n, ref = sim["n"], sim["reference"]
    at = _checkpoints(n)
    xs = [float(x) for x in at]
    reward_series, regret_series, rows = [], [], []
    for name, per in sim["policies"].items():
        exp = per["expected"]
        gap = ref - exp
        reward_series.append(labdoc.series(name, xs, [float(v) for v in np.cumsum(exp)[at - 1]]))
        regret_series.append(labdoc.series(name, xs, [float(v) for v in np.cumsum(gap)[at - 1]]))
        mean = float(exp.mean())
        half = 1.96 * float(exp.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
        rows.append(
            {
                "policy": name,
                "expected": labdoc.ci(mean, mean - half, mean + half),
                "share": mean / float(ref.mean()) if ref.mean() > 0 else None,
                "regret": float(gap.mean()),
                "clicks": float(per["click"].mean()),
                "carts": round(1000.0 * float(per["cart"].mean()), 1),
                "purchases": round(1000.0 * float(per["purchase"].mean()), 1),
                "revenue": 1000.0 * float(per["revenue"].mean()),
            }
        )
    rows.sort(key=lambda r: -r["expected"]["value"])
    reward_series.append(
        labdoc.series("reference (true attraction)", xs, [float(v) for v in np.cumsum(ref)[at - 1]])
    )
    best = rows[0]
    label = VARIANTS[variant]["label"]
    summary = (
        f"SIMULATED. Over {n:,} simulated requests in the {label.lower()} variant, {best['policy']} earns "
        f"{best['expected']['value']:.3f} expected clicks per slate of {slate}, "
        f"{best['share']:.0%} of what a ranking by the shoppers' true attraction would earn."
    )
    sections = [
        labdoc.section(
            "curves",
            "Cumulative reward and regret",
            "Every policy sees the same shoppers and the same candidate pools. Reward is the expected number "
            "of clicks, computed exactly from the behaviour model for each slate shown. Regret is the gap to "
            "a ranking by true attraction, which reads the simulator's ground truth and is not available to "
            "any real policy.",
            [
                labdoc.line("Cumulative expected clicks", "Requests", "Clicks", reward_series),
                labdoc.line(
                    "Cumulative regret against the reference", "Requests", "Clicks lost", regret_series
                ),
            ],
        ),
        labdoc.section(
            "table",
            "Per request",
            "Expected clicks carry a 95% interval over shoppers. Realised clicks, carts, purchases and revenue "
            "are sampled from the behaviour model with the same random numbers for every policy.",
            [
                labdoc.table(
                    [
                        ("policy", "Policy", "text"),
                        ("expected", "Expected clicks per slate", "ci"),
                        ("share", "Share of the reference", "percent"),
                        ("regret", "Regret per request", "number"),
                        ("clicks", "Realised clicks per slate", "number"),
                        ("carts", "Carts per 1,000", "number"),
                        ("purchases", "Purchases per 1,000", "number"),
                        ("revenue", "Revenue per 1,000 (simulated)", "currency"),
                    ],
                    rows,
                ),
                labdoc.kv(
                    [
                        ("Variant", f"{label}: {VARIANTS[variant]['what']}"),
                        ("Requests", f"{n:,}"),
                        ("Slate and pool", f"{slate} of {pool} candidates"),
                        (
                            "Exploration",
                            f"temperature {SERVING.temperature:g}, uniform floor {SERVING.epsilon:g}",
                        ),
                        ("Seed", str(seed)),
                    ],
                    "Run settings",
                ),
            ],
        ),
    ]
    return labdoc._clean(
        {
            "kind": "simulator_run",
            "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "data": {
                "title": "Simulator run",
                "summary": summary,
                "badges": [dict(labdoc.SIMULATED_BADGE), {"label": f"variant: {label}", "tone": "neutral"}],
                "sections": sections,
            },
        }
    )
