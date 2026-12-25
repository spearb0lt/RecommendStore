"""Simulated logs with exact propensities, and the true value of a policy. SIMULATED DATA.

`collect_log` plays a stochastic logging policy against fresh shoppers and records what the
storefront records (PLAN.md section 11.2): the pool, the slate, the conditional propensity of every
position, and the outcomes per position. `policy_value` is the ground truth the estimators are
checked against. `to_events` writes a log in the production event schema with `is_simulated` set.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field, fields
from typing import Any

import numpy as np

from reco.explore.sampler import ExploreConfig
from reco.ope.propensity import audit_against_sampler
from reco.sim.env import SlateEnv
from reco.sim.policies import SlatePolicy


@dataclass
class SimLog:
    candidates: np.ndarray  # [n, M] item ids of the pool
    history: np.ndarray  # [n, H]
    hist_len: np.ndarray  # [n]
    scores: np.ndarray  # [n, M] the logging policy's tie-free scores
    order: np.ndarray  # [n, K] positions in the pool
    items: np.ndarray  # [n, K]
    propensity: np.ndarray  # [n, K] conditional, as logged at decision time
    examined: np.ndarray  # [n, K] bool (the simulator knows; production only sees the viewport)
    click: np.ndarray
    cart: np.ndarray
    purchase: np.ndarray
    revenue: np.ndarray  # [n, K]
    reward: np.ndarray  # [n, K] reward per position under `reward_name`
    explore: ExploreConfig
    policy_name: str
    variant: str
    reward_name: str
    seed: int
    target_scores: dict[str, np.ndarray] = field(default_factory=dict)  # other policies' scores per row
    audit_max_diff: float | None = None
    simulated: bool = True

    def __len__(self) -> int:
        return len(self.order)

    @property
    def k(self) -> int:
        return self.order.shape[1]

    def obs(self) -> dict[str, Any]:
        """The observation a policy would have had for every logged request."""
        return {"history": self.history, "hist_len": self.hist_len, "candidates": self.candidates}

    def head(self, n: int) -> SimLog:
        """The first n requests (logs are i.i.d., so a prefix is a smaller log)."""
        kw: dict[str, Any] = {}
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, np.ndarray):
                kw[f.name] = v[:n]
            elif f.name == "target_scores":
                kw[f.name] = {name: s[:n] for name, s in v.items()}
            else:
                kw[f.name] = v
        return SimLog(**kw)


def collect_log(
    env: SlateEnv,
    policy: SlatePolicy,
    n: int,
    seed: int = 0,
    targets: list[SlatePolicy] | None = None,
    audit: bool = True,
) -> SimLog:
    """Log n independent requests (one fresh shopper each) served by `policy`.

    `targets` are policies whose scores for the same requests are stored alongside, so their
    propensities of the logged slates can be computed later without the environment.
    """
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {}
    target_parts: dict[str, list[np.ndarray]] = {t.name: [] for t in targets or []}
    done = 0
    first = True
    while done < n:
        obs = env.reset(seed=seed if first else None)
        first = False
        decision = policy.act(obs, rng)
        for t in targets or []:
            target_parts[t.name].append(t.scores(obs))
        _, _, _, _, info = env.step(decision.items)
        row = {
            "candidates": obs["candidates"].astype(np.int32),
            "history": obs["history"].astype(np.int32),
            "hist_len": obs["hist_len"],
            "scores": decision.scores,
            "order": decision.order,
            "items": decision.items.astype(np.int32),
            "propensity": decision.propensity,
            "examined": info["examined"],
            "click": info["click"],
            "cart": info["cart"],
            "purchase": info["purchase"],
            "revenue": info["revenue"],
            "reward": info["position_reward"],
        }
        for key, value in row.items():
            parts.setdefault(key, []).append(value)
        done += len(decision.order)
    arrays = {key: np.concatenate(value)[:n] for key, value in parts.items()}
    worst = None
    if audit:
        worst = audit_against_sampler(
            arrays["scores"],
            arrays["order"],
            arrays["propensity"],
            policy.explore,
            seed=seed,
            eligible=policy.eligible(arrays["scores"]),
        )
    return SimLog(
        **arrays,
        explore=policy.explore,
        policy_name=policy.name or "policy",
        variant=env.variant,
        reward_name=env.reward.name,
        seed=seed,
        target_scores={name: np.concatenate(v)[:n] for name, v in target_parts.items()},
        audit_max_diff=worst,
    )


def policy_value(env: SlateEnv, policy: SlatePolicy, n: int, seed: int = 0) -> tuple[float, float]:
    """True expected reward per request of `policy`, with its Monte Carlo standard error.

    For every sampled (shopper, slate) the expected reward is computed exactly from the behaviour
    model, so the only sampling error is over shoppers and slates.
    """
    rng = np.random.default_rng(seed)
    values: list[np.ndarray] = []
    done = 0
    first = True
    while done < n:
        obs = env.reset(seed=seed if first else None)
        first = False
        decision = policy.act(obs, rng)
        values.append(env.expected_reward(decision.items))
        done += len(decision.order)
    v = np.concatenate(values)[:n]
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))


def session_value(env: SlateEnv, policy: SlatePolicy, n: int, seed: int = 0) -> dict[str, float]:
    """Mean return and length of whole sessions under `policy` (plain Monte Carlo rollouts)."""
    rng = np.random.default_rng(seed)
    returns: list[np.ndarray] = []
    lengths: list[np.ndarray] = []
    first_step: list[np.ndarray] = []
    done = 0
    first = True
    while done < n:
        obs = env.reset(seed=seed if first else None)
        first = False
        total = np.zeros(env.n_users)
        steps = np.zeros(env.n_users)
        opening = None
        while obs["active"].any():
            active = obs["active"]
            decision = policy.act(obs, rng)
            obs, reward, _, _, _ = env.step(decision.items)
            total += reward
            steps += active
            opening = reward.copy() if opening is None else opening
        returns.append(total)
        lengths.append(steps)
        first_step.append(opening)
        done += env.n_users
    r, s, f = (np.concatenate(x)[:n] for x in (returns, lengths, first_step))
    return {
        "return": float(r.mean()),
        "return_se": float(r.std(ddof=1) / np.sqrt(len(r))),
        "length": float(s.mean()),
        "first_step_reward": float(f.mean()),
        "n": len(r),
    }


def to_events(
    log: SimLog,
    item_price: np.ndarray,
    surface: str = "home_for_you",
    policy_version: str = "sim",
    dataset_version: str = "",
    limit: int | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Rows shaped like the `events_impression` and `events_outcome` tables, flagged as simulated.

    The field names follow `apps/api/recoapi/models.py`. Timestamps are left to the database default.
    Simulated shoppers get visitor ids that start with "sim" so they can never be mistaken for people.
    """
    n = len(log) if limit is None else min(limit, len(log))
    impressions: list[dict[str, Any]] = []
    outcomes: list[dict[str, Any]] = []
    for i in range(n):
        request_id = uuid.UUID(int=(log.seed << 64) + i).hex
        visitor = f"sim{log.seed:05d}{i:012d}"[:32]
        slate = [
            {
                "item": int(log.items[i, j]),
                "position": j,
                "score": float(log.scores[i, log.order[i, j]]),
                "propensity": float(log.propensity[i, j]),
                "sampled": True,
                "price": round(float(item_price[log.items[i, j]]), 2),
            }
            for j in range(log.k)
        ]
        impressions.append(
            {
                "request_id": request_id,
                "visitor_id": visitor,
                "persona_id": None,
                "surface": surface,
                "page_type": "home",
                "anchor_item_id": None,
                "cart_snapshot": [],
                "experiment_id": None,
                "variant": None,
                "interleave_teams": None,
                "policy_id": log.policy_name,
                "policy_version": policy_version,
                "requested_policy": log.policy_name,
                "reward_preset": log.reward_name,
                "exploration": log.explore.to_json(),
                "rng_seed": int(log.seed),
                "context_snapshot": {
                    "seed_items": [int(x) for x in log.history[i] if x >= 0],
                    "history_len": int(log.hist_len[i]),
                    "simulator_variant": log.variant,
                },
                "candidates": {
                    "ids": [int(x) for x in log.candidates[i]],
                    "scores": [float(x) for x in log.scores[i]],
                },
                "slate": slate,
                "position_randomized": False,
                "fallback_used": False,
                "is_bot": False,
                "is_internal": False,
                "is_simulated": True,
                "latency_ms": 0.0,
                "dataset_version": dataset_version,
            }
        )
        for j in range(log.k):
            item = int(log.items[i, j])
            base = {
                "visitor_id": visitor,
                "request_id": request_id,
                "position": j,
                "item_id": item,
                "dwell_ms": None,
                "quantity": None,
                "revenue_cents": None,
                "is_bot": False,
                "is_internal": False,
                "is_simulated": True,
            }
            if log.examined[i, j]:
                outcomes.append({**base, "event_type": "seen"})
            if log.click[i, j]:
                outcomes.append({**base, "event_type": "click"})
            if log.cart[i, j]:
                outcomes.append({**base, "event_type": "add_to_cart", "quantity": 1})
            if log.purchase[i, j]:
                cents = round(float(log.revenue[i, j]) * 100)
                outcomes.append({**base, "event_type": "purchase", "quantity": 1, "revenue_cents": cents})
    return impressions, outcomes
