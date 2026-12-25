"""The policy-selection bandit for the live site (B4 of PLAN.md section 8.2), as pure functions.

Each request, the bandit picks which recommender policy serves it. With a handful of arms it is the
one bandit that can learn from a trickle of real visitors. Nothing here touches a database, a clock
or a global random generator: state goes in as a plain dict, a new dict comes out, and the caller
decides where it is stored (the `bandit_state` table has one row per arm).

    state = new_state(["for_you", "rp3beta", "popular"])
    choice = choose(state, u=random.random())          # choice.arm, choice.propensity, choice.probabilities
    state = update(state, choice.arm, reward, propensity=choice.propensity, discount=0.999)

Algorithms
    "thompson"  Beta-Bernoulli Thompson sampling (Agrawal and Goyal, arXiv 1111.1797, Algorithm 1) with
                the discounted update of Raj and Kalyani (arXiv 1707.09727, Algorithm 1): every arm's
                success and failure counts are multiplied by `discount` at each update, then the played
                arm gets the reward. discount = 1 is ordinary Thompson sampling. A reward in [0, 1] is
                added as a fractional success (r) and failure (1 - r); Agrawal and Goyal's Algorithm 2
                draws a Bernoulli trial instead, which `update(..., trial_u=...)` reproduces.
    "exp3"      Auer, Cesa-Bianchi, Freund, Schapire (2002), Figure 1: p_i = (1 - gamma) w_i / sum w + gamma / K,
                and the played arm's weight is multiplied by exp(gamma * (r / p_i) / K).

The floor. Every arm keeps probability of at least `floor` (rule: never serve a deterministic policy).
For Thompson sampling the probability that an arm has the largest draw has no closed form, so it is
computed by Monte Carlo from a seed derived from the state, mixed with the floor, and *the arm is then
drawn from that vector*. The logged propensity is therefore exactly the probability the arm was drawn
with, not an estimate of it.
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

STATE_VERSION = 1
ALGORITHMS = ("thompson", "exp3")
DEFAULT_FLOOR = 0.05
DEFAULT_DRAWS = 4000
# reward of a served slate from its outcome events; a slate's reward is capped at 1
REWARD_WEIGHTS: dict[str, dict[str, float]] = {
    "engagement": {"click": 1.0},
    "conversion": {"click": 1.0 / 9.0, "add_to_cart": 3.0 / 9.0, "purchase": 5.0 / 9.0},
}


@dataclass(frozen=True)
class Choice:
    arm: str
    propensity: float
    probabilities: dict[str, float]


def new_state(
    arms: Sequence[str],
    algorithm: str = "thompson",
    prior_alpha: float = 1.0,
    prior_beta: float = 1.0,
    gamma: float = 0.1,
) -> dict[str, Any]:
    if algorithm not in ALGORITHMS:
        raise ValueError(f"algorithm must be one of {ALGORITHMS}")
    if len(set(arms)) != len(arms) or not arms:
        raise ValueError("arms must be a non-empty list of distinct policy ids")
    return {
        "version": STATE_VERSION,
        "algorithm": algorithm,
        "prior": [float(prior_alpha), float(prior_beta)],
        "gamma": float(gamma),
        "updates": 0,
        "arms": {a: {"s": 0.0, "f": 0.0, "log_w": 0.0, "pulls": 0} for a in arms},
    }


def sync_arms(state: Mapping[str, Any], arms: Sequence[str]) -> dict[str, Any]:
    """Make the state hold exactly `arms`: new arms start from the prior, removed arms are dropped."""
    out = copy.deepcopy(dict(state))
    out["arms"] = {a: out["arms"].get(a, {"s": 0.0, "f": 0.0, "log_w": 0.0, "pulls": 0}) for a in arms}
    return out


def _state_seed(state: Mapping[str, Any]) -> int:
    blob = json.dumps(state, sort_keys=True, default=float).encode()
    return int.from_bytes(hashlib.blake2b(blob, digest_size=8).digest(), "big")


def probabilities(
    state: Mapping[str, Any], floor: float = DEFAULT_FLOOR, n_draws: int = DEFAULT_DRAWS
) -> dict[str, float]:
    """The distribution the next arm is drawn from. A deterministic function of the state."""
    names = list(state["arms"])
    k = len(names)
    floor = min(max(float(floor), 0.0), 1.0 / k)
    if state["algorithm"] == "exp3":
        gamma = max(float(state.get("gamma", 0.1)), floor * k)
        log_w = np.array([state["arms"][a]["log_w"] for a in names], dtype=np.float64)
        w = np.exp(log_w - log_w.max())
        p = (1.0 - gamma) * w / w.sum() + gamma / k
    else:
        a0, b0 = state["prior"]
        alpha = np.array([state["arms"][a]["s"] + a0 for a in names], dtype=np.float64)
        beta = np.array([state["arms"][a]["f"] + b0 for a in names], dtype=np.float64)
        rng = np.random.default_rng(_state_seed(state))
        wins = np.bincount(rng.beta(alpha, beta, size=(n_draws, k)).argmax(axis=1), minlength=k)
        p = (1.0 - floor * k) * wins / n_draws + floor
    p = p / p.sum()
    return {a: float(x) for a, x in zip(names, p, strict=True)}


def choose(
    state: Mapping[str, Any],
    u: float | None = None,
    rng: np.random.Generator | None = None,
    floor: float = DEFAULT_FLOOR,
    n_draws: int = DEFAULT_DRAWS,
) -> Choice:
    """Draw an arm. Pass `u` (a uniform number in [0, 1)) or a generator; the function has no hidden state."""
    if u is None:
        if rng is None:
            raise ValueError("pass u or rng: the bandit keeps no random state of its own")
        u = float(rng.random())
    return draw(probabilities(state, floor, n_draws), u)


def draw(probs: Mapping[str, float], u: float) -> Choice:
    """Draw an arm from a probability vector with one uniform number. A serving process computes the
    vector once per state (`probabilities`) and calls this per request."""
    names = list(probs)
    cdf = np.cumsum([probs[a] for a in names])
    arm = names[min(int(np.searchsorted(cdf, u * cdf[-1], side="right")), len(names) - 1)]
    return Choice(arm, float(probs[arm]), dict(probs))


def update(
    state: Mapping[str, Any],
    arm: str,
    reward: float,
    propensity: float | None = None,
    discount: float = 1.0,
    trial_u: float | None = None,
) -> dict[str, Any]:
    """Return the state after one observed reward in [0, 1] for `arm`.

    `propensity` is the probability the arm was served with (required for Exp3, ignored by Thompson).
    `discount` in (0, 1] forgets old evidence; 0.999 halves the weight of an observation after about
    700 updates. `trial_u` turns a fractional reward into a Bernoulli trial (success if trial_u < reward).
    """
    if arm not in state["arms"]:
        raise KeyError(f"unknown arm {arm!r}")
    if not 0.0 <= reward <= 1.0:
        raise ValueError("reward must be in [0, 1]")
    if not 0.0 < discount <= 1.0:
        raise ValueError("discount must be in (0, 1]")
    out = copy.deepcopy(dict(state))
    arms = out["arms"]
    if out["algorithm"] == "exp3":
        if propensity is None or propensity <= 0:
            raise ValueError("Exp3 needs the propensity the arm was served with")
        gamma = float(out.get("gamma", 0.1))
        for a in arms.values():
            a["log_w"] *= discount
        arms[arm]["log_w"] += gamma * (reward / propensity) / len(arms)
    else:
        r = float(reward) if trial_u is None else float(trial_u < reward)
        for a in arms.values():
            a["s"] *= discount
            a["f"] *= discount
        arms[arm]["s"] += r
        arms[arm]["f"] += 1.0 - r
    arms[arm]["pulls"] += 1
    out["updates"] = int(out.get("updates", 0)) + 1
    return out


def update_many(
    state: Mapping[str, Any],
    arms: Sequence[str],
    rewards: Sequence[float],
    propensities: Sequence[float] | None = None,
    discount: float = 1.0,
) -> dict[str, Any]:
    """Apply a batch of observations in order (what a periodic job does with the outcomes it joined)."""
    out = dict(state)
    for i, (arm, reward) in enumerate(zip(arms, rewards, strict=True)):
        out = update(out, arm, float(reward), None if propensities is None else propensities[i], discount)
    return out


def decay(state: Mapping[str, Any], factor: float) -> dict[str, Any]:
    """Forget evidence by wall-clock time: multiply every count by `factor` (for example
    0.5 ** (hours_since_last_update / half_life_hours))."""
    out = copy.deepcopy(dict(state))
    for a in out["arms"].values():
        a["s"] *= factor
        a["f"] *= factor
        a["log_w"] *= factor
    return out


def reward_from_outcomes(event_types: Iterable[str], preset: str = "engagement") -> float:
    """Reward in [0, 1] of one served slate from the outcome events attributed to its request id."""
    weights = REWARD_WEIGHTS[preset]
    seen = set(event_types)
    return float(min(1.0, sum(w for name, w in weights.items() if name in seen)))


def posterior_summary(state: Mapping[str, Any]) -> dict[str, dict[str, float]]:
    """Posterior mean and a 95% credible interval per arm (Thompson), for display."""
    from scipy.stats import beta as beta_dist

    a0, b0 = state["prior"]
    out = {}
    for name, a in state["arms"].items():
        alpha, beta = a["s"] + a0, a["f"] + b0
        out[name] = {
            "mean": alpha / (alpha + beta),
            "low": float(beta_dist.ppf(0.025, alpha, beta)),
            "high": float(beta_dist.ppf(0.975, alpha, beta)),
            "pulls": float(a["pulls"]),
            "weight": float(alpha + beta - a0 - b0),
        }
    return out


# --------------------------------------------------------------------------------------
# storage mapping: one row of `bandit_state` per arm
# --------------------------------------------------------------------------------------


def to_rows(state: Mapping[str, Any], bandit_id: str) -> list[dict[str, Any]]:
    """Rows for the `bandit_state` table (policy_id, arm, params, pulls)."""
    shared = {k: state[k] for k in ("version", "algorithm", "prior", "gamma", "updates")}
    return [
        {
            "policy_id": bandit_id,
            "arm": name,
            "params": {**shared, "s": a["s"], "f": a["f"], "log_w": a["log_w"]},
            "pulls": int(a["pulls"]),
        }
        for name, a in state["arms"].items()
    ]


def from_rows(rows: Iterable[Mapping[str, Any]], arms: Sequence[str], **defaults: Any) -> dict[str, Any]:
    """Rebuild the state from stored rows. Arms without a row start from the prior; rows of arms that
    are no longer configured are ignored."""
    state = new_state(arms, **defaults)
    for row in rows:
        params = row["params"]
        for key in ("algorithm", "prior", "gamma"):
            if key in params:
                state[key] = params[key]
        state["updates"] = max(state["updates"], int(params.get("updates", 0)))
        if row["arm"] in state["arms"]:
            state["arms"][row["arm"]] = {
                "s": float(params.get("s", 0.0)),
                "f": float(params.get("f", 0.0)),
                "log_w": float(params.get("log_w", 0.0)),
                "pulls": int(row.get("pulls", 0)),
            }
    return state


def half_life_to_discount(half_life_updates: float) -> float:
    return math.exp(-math.log(2.0) / half_life_updates)
