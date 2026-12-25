"""Regret curves for B1 to B5 in the simulator, over seeds, with intervals. SIMULATED DATA.

Regret is pseudo-regret: at every decision the simulator knows the expected reward of the option
that was taken and of the best option, and the difference is accumulated. That removes the noise of
individual clicks, so the curves are smooth with a handful of seeds. Bands are the mean over seeds
plus and minus 1.96 standard errors.

All algorithms in one experiment see the same stream of shoppers for a given seed.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from reco.bandits import arms as arms_mod
from reco.bandits.bundle import DEFAULT_LEVELS, BundleDemand, DiscountBandit, FixedDiscount
from reco.bandits.linear import EmbeddingFeatures, LinGreedy, LinTS, LinUCB, history_embeddings
from reco.bandits.policy_selection import PolicySelector, UniformSelector
from reco.explore.sampler import ExploreConfig
from reco.sim import behavior as bh
from reco.sim.logs import policy_value
from reco.sim.policies import (
    FEATURE_NAMES,
    SlatePolicy,
    category_scorer,
    pool_features,
    popularity_scorer,
    uniform_policy,
)
from reco.sim.variants import behavior_for, make_env
from reco.sim.world import World


def _curves(runs: dict[str, list[np.ndarray]], step: int, points: int = 60) -> dict[str, Any]:
    """Cumulative curves per algorithm: mean and a 95% band over seeds, thinned to `points` x values."""
    n = len(next(iter(runs.values()))[0])
    keep = np.unique(np.linspace(0, n - 1, min(points, n)).round().astype(int))
    out: dict[str, Any] = {"t": [int((i + 1) * step) for i in keep], "curves": {}, "final": {}}
    for name, seeds in runs.items():
        cum = np.cumsum(np.stack(seeds), axis=1)
        mean = cum.mean(axis=0)
        se = cum.std(axis=0, ddof=1) / np.sqrt(len(seeds)) if len(seeds) > 1 else np.zeros(n)
        out["curves"][name] = {
            "mean": [float(x) for x in mean[keep]],
            "lo": [float(x) for x in (mean - 1.96 * se)[keep]],
            "hi": [float(x) for x in (mean + 1.96 * se)[keep]],
        }
        half = n // 2
        out["final"][name] = {
            "regret": float(mean[-1]),
            "regret_lo": float(mean[-1] - 1.96 * se[-1]),
            "regret_hi": float(mean[-1] + 1.96 * se[-1]),
            "per_request": float(mean[-1] / (n * step)),
            "per_request_last_half": float((mean[-1] - mean[half - 1]) / ((n - half) * step)),
        }
    out["n_seeds"] = len(next(iter(runs.values())))
    out["requests"] = int(n * step)
    return out


# --------------------------------------------------------------------------------------
# B1: a fixed set of arms
# --------------------------------------------------------------------------------------


def arm_regret(
    world: World, n_arms: int = 20, rounds: int = 300, batch: int = 100, n_seeds: int = 10, seed: int = 0
) -> dict[str, Any]:
    """One slot, the `n_arms` most popular items as arms, a click as the reward."""
    cfg = behavior_for(world, "base")
    items = np.argsort(-world.item_pop, kind="stable")[:n_arms]

    def attraction(users) -> np.ndarray:
        tiled = np.broadcast_to(items, (len(users), n_arms))
        return bh.sigmoid(bh.attraction_logits(world, users, tiled, cfg, slate=False))

    mu = attraction(world.sample_users(200_000, np.random.default_rng(seed + 777))).mean(axis=0)
    pop_scores = -np.arange(n_arms, dtype=np.float64)  # the arms are already in popularity order

    def policies() -> list[arms_mod.ArmPolicy]:
        return [
            arms_mod.UniformArms(n_arms),
            arms_mod.FixedDistribution(
                arms_mod.ranker_distribution(pop_scores, arms_mod.epsilon_greedy_config(0.1)),
                "eps-greedy over popularity (fixed)",
            ),
            arms_mod.FixedDistribution(
                arms_mod.ranker_distribution(pop_scores, arms_mod.softmax_config(3.0)),
                "softmax over popularity (fixed)",
            ),
            arms_mod.EpsilonGreedy(n_arms, 0.1),
            arms_mod.UCB1(n_arms),
            arms_mod.BernoulliTS(n_arms),
        ]

    runs: dict[str, list[np.ndarray]] = {}
    for s in range(n_seeds):
        rng = np.random.default_rng(seed + s)
        pols = policies()
        pol_rng = [np.random.default_rng([seed + s, i]) for i in range(len(pols))]
        regret = {p.name: np.zeros(rounds) for p in pols}
        for t in range(rounds):
            p_true = attraction(world.sample_users(batch, rng))
            u = rng.random(batch)
            for pol, prng in zip(pols, pol_rng, strict=True):
                chosen = pol.select(prng, batch)
                pol.update(chosen, (u < p_true[np.arange(batch), chosen]).astype(np.float64))
                regret[pol.name][t] = float((mu.max() - mu[chosen]).sum())
        for name, r in regret.items():
            runs.setdefault(name, []).append(r)
    out = _curves(runs, batch)
    out.update(
        {
            "simulated": True,
            "n_arms": n_arms,
            "best_arm_ctr": float(mu.max()),
            "mean_arm_ctr": float(mu.mean()),
            "worst_arm_ctr": float(mu.min()),
            "batch": batch,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# B2 and B3: linear bandits over a candidate pool
# --------------------------------------------------------------------------------------


def contextual_regret(
    world: World,
    rounds: int = 150,
    batch: int = 200,
    n_candidates: int = 20,
    n_seeds: int = 10,
    seed: int = 0,
    item_emb: np.ndarray | None = None,
    emb_label: str = "embeddings factorised from observed histories",
) -> dict[str, Any]:
    """One slot chosen from a pool; regret against the best item of each pool."""
    emb = EmbeddingFeatures(
        history_embeddings(world.hist_items, world.n_items, dim=16, seed=seed)
        if item_emb is None
        else item_emb
    )
    n_feat = len(FEATURE_NAMES)
    runs: dict[str, list[np.ndarray]] = {}
    reward_rate: dict[str, list[float]] = {}
    oracle_rate: list[float] = []
    for s in range(n_seeds):
        env = make_env(world, "base", n_users=batch, slate_size=1, n_candidates=n_candidates, seed=seed + s)
        algos: dict[str, Any] = {
            "random": None,
            "most popular": None,
            "linear greedy (B2 baseline)": LinGreedy(n_feat, 0.05),
            "LinUCB (B2)": LinUCB(n_feat, 0.5),
            "linear Thompson (B2)": LinTS(n_feat, 0.25),
            "neural-linear Thompson (B3)": LinTS(emb.dim, 0.25),
        }
        rngs = {name: np.random.default_rng([seed + s, i]) for i, name in enumerate(algos)}
        regret = {name: np.zeros(rounds) for name in algos}
        got = dict.fromkeys(algos, 0.0)
        best_total = 0.0
        rows = np.arange(batch)
        for t in range(rounds):
            obs = env.reset()
            p_true = env.true_single_item_reward()
            x_obs = pool_features(obs, world.public)
            x_emb = emb(obs)
            u = env.rng.random(batch)
            best = p_true.max(axis=1)
            best_total += float(best.sum())
            for name, algo in algos.items():
                x = x_emb if "neural" in name else x_obs
                if name == "random":
                    chosen = rngs[name].integers(0, n_candidates, batch)
                elif name == "most popular":
                    chosen = x_obs[:, :, 1].argmax(axis=1)
                else:
                    chosen = algo.select(x, rngs[name])
                    algo.update(x[rows, chosen], (u < p_true[rows, chosen]).astype(np.float64))
                regret[name][t] = float((best - p_true[rows, chosen]).sum())
                got[name] += float(p_true[rows, chosen].sum())
        for name in algos:
            runs.setdefault(name, []).append(regret[name])
            reward_rate.setdefault(name, []).append(got[name] / (rounds * batch))
        oracle_rate.append(best_total / (rounds * batch))
    out = _curves(runs, batch)
    for name, rates in reward_rate.items():
        out["final"][name]["click_rate"] = float(np.mean(rates))
    out.update(
        {
            "simulated": True,
            "oracle_click_rate": float(np.mean(oracle_rate)),
            "n_candidates": n_candidates,
            "batch": batch,
            "embedding": emb_label,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# B4: which policy serves the request
# --------------------------------------------------------------------------------------

SERVING_EXPLORE = ExploreConfig()  # the storefront's defaults


def default_arms(world: World, k: int = 5) -> dict[str, SlatePolicy]:
    """Arms that need no fitted model: uniform, popularity, popularity inside the shopper's categories."""
    return {
        "uniform": uniform_policy(world.n_items, k),
        "popular": SlatePolicy(popularity_scorer(world.public), SERVING_EXPLORE, k, "popular"),
        "category": SlatePolicy(category_scorer(world.public), SERVING_EXPLORE, k, "category"),
    }


def policy_selection_regret(
    world: World,
    arms: dict[str, SlatePolicy] | None = None,
    rounds: int = 150,
    batch: int = 200,
    k: int = 5,
    n_candidates: int = 20,
    n_seeds: int = 10,
    seed: int = 0,
    shift: dict[str, Any] | None = None,
    discount: float = 0.9995,
    value_n: int = 100_000,
) -> dict[str, Any]:
    """Thompson sampling, discounted Thompson sampling and Exp3 choosing among recommender policies.

    The reward of a request is its clicks divided by the slate length. Regret is measured against the
    best single policy of the current regime. `shift` (a dict of `BehaviorConfig` overrides) changes
    the shoppers' behaviour halfway through; the arm values are then computed for both regimes.
    """
    arms = arms or default_arms(world, k)
    names = list(arms)
    env_kw = {"n_users": batch, "slate_size": k, "n_candidates": n_candidates}
    regimes = [{}] if shift is None else [{}, shift]
    values = []
    for overrides in regimes:
        env = make_env(world, "base", behavior_overrides=overrides, **{**env_kw, "n_users": 5000})
        values.append(np.array([policy_value(env, arms[a], value_n, seed=seed + 500)[0] / k for a in names]))

    def selectors() -> list[PolicySelector]:
        return [
            UniformSelector(names),
            PolicySelector(names, "thompson", name="Thompson sampling"),
            PolicySelector(names, "thompson", discount=discount, name=f"discounted Thompson ({discount:g})"),
            PolicySelector(names, "exp3", gamma=0.1, name="Exp3"),
        ]

    runs: dict[str, list[np.ndarray]] = {}
    share_best: dict[str, list[float]] = {}
    for s in range(n_seeds):
        envs = [
            make_env(world, "base", behavior_overrides=o, seed=seed + s + 31 * i, **env_kw)
            for i, o in enumerate(regimes)
        ]
        rng = np.random.default_rng([seed + s, 99])
        sels = selectors()
        sel_rng = [np.random.default_rng([seed + s, i]) for i in range(len(sels))]
        regret = {sel.name: np.zeros(rounds) for sel in sels}
        best_picks = dict.fromkeys(regret, 0.0)
        rows = np.arange(batch)
        for t in range(rounds):
            regime = 0 if shift is None or t < rounds // 2 else 1
            env, v = envs[regime], values[regime]
            obs = env.reset()
            expected = np.stack(
                [env.expected_position_rewards(arms[a].act(obs, rng).items) for a in names]
            )  # [arms, B, K]
            draws = rng.random((batch, k))
            for sel, srng in zip(sels, sel_rng, strict=True):
                idx, prop = sel.assign(batch, srng)
                reward = (draws < expected[idx, rows]).mean(axis=1)
                sel.update(idx, reward, prop)
                regret[sel.name][t] = float((v.max() - v[idx]).sum())
                if t >= rounds - max(rounds // 10, 1):
                    best_picks[sel.name] += float((idx == int(v.argmax())).mean())
        for name, r in regret.items():
            runs.setdefault(name, []).append(r)
            share_best.setdefault(name, []).append(best_picks[name] / max(rounds // 10, 1))
    out = _curves(runs, batch)
    for name, shares in share_best.items():
        out["final"][name]["share_best_arm_last_tenth"] = float(np.mean(shares))
    out.update(
        {
            "simulated": True,
            "arms": names,
            "arm_values": [{a: float(x) for a, x in zip(names, v, strict=True)} for v in values],
            "shift": shift,
            "shift_at": None if shift is None else (rounds // 2) * batch,
            "reward": "clicks per slot",
            "k": k,
            "batch": batch,
        }
    )
    return out


# --------------------------------------------------------------------------------------
# B5: bundle discount
# --------------------------------------------------------------------------------------


def bundle_regret(
    world: World,
    demand: BundleDemand | None = None,
    levels: tuple[float, ...] = DEFAULT_LEVELS,
    rounds: int = 300,
    batch: int = 100,
    n_seeds: int = 10,
    seed: int = 0,
) -> dict[str, Any]:
    """Revenue per bundle impression of a Thompson-sampling discount bandit against every fixed level."""
    demand = demand or BundleDemand()
    lv = np.asarray(levels)
    big = world.sample_users(200_000, np.random.default_rng(seed + 555))
    share = demand.expected_revenue_share(lv, big.price_sens)  # expected revenue / list price per level
    top = np.argsort(-world.item_pop, kind="stable")[: max(200, min(2000, world.n_items // 4))]
    mean_price = float(world.item_price[top].mean() * 2.0)  # a bundle is two popular items

    runs: dict[str, list[np.ndarray]] = {}
    revenue: dict[str, list[float]] = {}
    for s in range(n_seeds):
        rng = np.random.default_rng(seed + s)
        pols: list[Any] = [DiscountBandit(levels)] + [FixedDiscount(i, levels) for i in range(len(levels))]
        prng = [np.random.default_rng([seed + s, i]) for i in range(len(pols))]
        regret = {p.name: np.zeros(rounds) for p in pols}
        earned = dict.fromkeys(regret, 0.0)
        for t in range(rounds):
            users = world.sample_users(batch, rng)
            price = world.item_price[rng.choice(top, (batch, 2))].sum(axis=1).astype(np.float64)
            u = rng.random(batch)
            for pol, r in zip(pols, prng, strict=True):
                chosen = pol.select(r, batch)
                accepted = u < demand.accept_prob(lv[chosen], users.price_sens)
                pol.update(chosen, accepted)
                earned[pol.name] += float((price * (1.0 - lv[chosen]) * accepted).sum())
                regret[pol.name][t] = float((share.max() - share[chosen]).sum() * mean_price)
        for name in regret:
            runs.setdefault(name, []).append(regret[name])
            revenue.setdefault(name, []).append(earned[name] / (rounds * batch))
    out = _curves(runs, batch)
    for name, rev in revenue.items():
        out["final"][name]["revenue_per_impression"] = float(np.mean(rev))
        se = float(np.std(rev, ddof=1) / np.sqrt(len(rev))) if len(rev) > 1 else 0.0
        out["final"][name]["revenue_lo"] = float(np.mean(rev) - 1.96 * se)
        out["final"][name]["revenue_hi"] = float(np.mean(rev) + 1.96 * se)
    out.update(
        {
            "simulated": True,
            "levels": [float(x) for x in lv],
            "expected_revenue_share": [float(x) for x in share],
            "best_level": float(lv[int(share.argmax())]),
            "mean_list_price": mean_price,
            "demand": {"base_logit": demand.base_logit, "discount_slope": demand.discount_slope},
            "batch": batch,
        }
    )
    return out
