"""SIMULATED DATA. The demonstrations of PLAN.md section 9.3, on traffic where the truth is known.

    aa            an A/A test holds its false-positive rate (and the naive per-impression test does not)
    power, cuped  what CUPED and the choice of metric buy; the variance CUPED removes is 1 - rho^2
    peeking       repeated looks inflate the naive false-positive rate; the mixture SPRT stays at alpha
    interleaving  power of an A/B test against team-draft interleaving at equal traffic
    srm           the sample-ratio alarm fires on a broken split and stays quiet on a fair one
    position_bias swap interventions recover a known examination curve; click rates by position do not
    position_model the same curve learned from untouched impressions: by item it is wrong under a
                  personalised ranker, by the ranker's own features it is right

`run_demo(seed)` returns plain numbers; `reco.experiments.labdoc` turns them into the Lab document.
Each demonstration draws from its own child of the seed, so the numbers of one do not depend on the
size of another. `scale` shrinks the replication counts (the tests use it); the published document
uses scale 1.
"""

from __future__ import annotations

import math
import time
from typing import Any

import numpy as np
from scipy import stats as sps

from reco.experiments import position_model as pm
from reco.experiments import simulate as sim
from reco.experiments import stats as st
from reco.experiments.assignment import assign_many
from reco.experiments.config import Experiment, Variant
from reco.experiments.position_bias import SwapCounts, examination_curve
from reco.explore.sampler import ExploreConfig

SEED = 20261225
ALPHA = 0.05


def rate(hits: Any, total: int, alpha: float = ALPHA) -> dict[str, float]:
    """A Monte-Carlo proportion with its Wilson interval, in the Lab's `ci` cell shape."""
    lo, hi = st.wilson_interval(hits, total, alpha)
    return {"value": float(hits) / total, "ci_low": float(lo), "ci_high": float(hi)}


def _reps(n: int, scale: float, floor: int = 40) -> int:
    return max(floor, round(n * scale))


def _chunks(reps: int, size: int = 250) -> list[int]:
    """Replications are simulated a few at a time to keep memory small."""
    return [size] * (reps // size) + ([reps % size] if reps % size else [])


# ------------------------------------------------------------------ fixed-horizon tests on visitors

AB_METHODS = {
    "welch": "Clicks per visitor, two-sample test",
    "cuped": "Clicks per visitor, CUPED",
    "delta": "Click-through rate, delta method",
    "naive": "Click-through rate, impressions treated as independent (wrong)",
}


def _ab_p_values(c: sim.UserTraffic, t: sim.UserTraffic) -> dict[str, np.ndarray]:
    """Two-sided p-values of each analysis for every replication."""
    adj_c, adj_t, _ = st.cuped_adjust(c.clicks, c.pre_clicks, t.clicks, t.pre_clicks)
    return {
        "welch": st.z_from_moments(*st.moments(c.clicks), *st.moments(t.clicks))[2],
        "cuped": st.z_from_moments(*st.moments(adj_c), *st.moments(adj_t))[2],
        "delta": st.z_from_moments(
            *st.ratio_moments(c.clicks, c.impressions), *st.ratio_moments(t.clicks, t.impressions)
        )[2],
        "naive": st.z_from_moments(
            *st.naive_ratio_moments(c.clicks, c.impressions),
            *st.naive_ratio_moments(t.clicks, t.impressions),
        )[2],
    }


def _ab_run(rng: np.random.Generator, reps: int, n: int, lift: float) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {m: [] for m in AB_METHODS}
    for c in _chunks(reps):
        p = _ab_p_values(sim.simulate_users(rng, c, n), sim.simulate_users(rng, c, n, lift=lift))
        for m in AB_METHODS:
            parts[m].append(p[m])
    return {m: np.concatenate(v) for m, v in parts.items()}


def demo_aa(rng: np.random.Generator, scale: float = 1.0, n: int = 2000) -> dict[str, Any]:
    """Both arms get the same experience. A valid test rejects in a share alpha of the experiments."""
    reps = _reps(4000, scale)
    p = _ab_run(rng, reps, n, lift=0.0)
    grid = [
        round(float(x), 2) for x in np.concatenate([np.arange(0.01, 0.2, 0.01), np.arange(0.2, 1.0001, 0.05)])
    ]
    return {
        "reps": reps,
        "n_per_arm": n,
        "alpha": ALPHA,
        "fpr": {m: rate(int((p[m] < ALPHA).sum()), reps) for m in AB_METHODS},
        "calibration": {
            "nominal": grid,
            "share": {m: [float((p[m] <= a).mean()) for a in grid] for m in AB_METHODS},
        },
        "model": dict(sim.UserModel().__dict__),
    }


def demo_power(rng: np.random.Generator, scale: float = 1.0, n: int = 2000) -> dict[str, Any]:
    """Power of the valid analyses against a planted relative lift in click probability."""
    reps = _reps(1000, scale)
    lifts = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]
    methods = ("welch", "cuped", "delta")
    power: dict[str, list[dict[str, float]]] = {m: [] for m in methods}
    for lift in lifts:
        p = _ab_run(rng, reps, n, lift)
        for m in methods:
            power[m].append(rate(int((p[m] < ALPHA).sum()), reps))
    return {"reps": reps, "n_per_arm": n, "lifts": lifts, "power": power}


def demo_cuped(rng: np.random.Generator, scale: float = 1.0, n: int = 1000) -> dict[str, Any]:
    """Variance of the CUPED estimate relative to the raw difference of means, against 1 - rho^2, as
    the pre-period gets longer (a longer pre-period is a better covariate)."""
    reps = _reps(2000, scale, floor=200)
    rows = []
    for pre_scale in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0):
        model = sim.UserModel(pre_scale=pre_scale)
        raw, adj, rho, se_ratio = [], [], [], []
        for c in _chunks(reps):
            a, b = sim.simulate_users(rng, c, n, model=model), sim.simulate_users(rng, c, n, model=model)
            adj_a, adj_b, _ = st.cuped_adjust(a.clicks, a.pre_clicks, b.clicks, b.pre_clicks)
            d_raw, se_raw, _ = st.z_from_moments(*st.moments(a.clicks), *st.moments(b.clicks))
            d_adj, se_adj, _ = st.z_from_moments(*st.moments(adj_a), *st.moments(adj_b))
            y = np.concatenate([a.clicks, b.clicks], axis=1).astype(np.float64)
            x = np.concatenate([a.pre_clicks, b.pre_clicks], axis=1).astype(np.float64)
            yc, xc = y - y.mean(axis=1, keepdims=True), x - x.mean(axis=1, keepdims=True)
            rho.append((yc * xc).sum(axis=1) / np.sqrt((yc * yc).sum(axis=1) * (xc * xc).sum(axis=1)))
            raw.append(d_raw)
            adj.append(d_adj)
            se_ratio.append(se_adj / se_raw)
        r = float(np.concatenate(rho).mean())
        rows.append({
            "pre_scale": pre_scale,
            "rho": r,
            "theory": 1.0 - r * r,
            "measured": float(np.concatenate(adj).var(ddof=1) / np.concatenate(raw).var(ddof=1)),
            "ci_width_ratio": float(np.concatenate(se_ratio).mean()),
        })  # fmt: skip
    return {"reps": reps, "n_per_arm": n, "rows": rows}


# ------------------------------------------------------------------ peeking


def demo_peeking(
    rng: np.random.Generator,
    scale: float = 1.0,
    looks: int = 100,
    per_look: int = 200,
    p0: float = 0.10,
    effect: float = 0.01,
    tune_at: float = 0.5,
) -> dict[str, Any]:
    """A conversion rate compared after every `per_look` visitors per arm.

    Naive: a two-proportion z-test at every look, stop at the first p < alpha. Sequential: the mixture
    SPRT's always-valid p-value. Under A/A both should reject at most a share alpha of the time; only
    one does. Under a true effect, the sequential test is compared with a fixed-horizon test that
    waits for the last look."""
    reps = _reps(4000, scale)
    n_max = looks * per_look
    # the mixing variance is tuned to the look at `tune_at` of the horizon, from the baseline rate
    # (known before the experiment), never from the experiment's own effect estimate
    tau2 = st.tau2_for(2 * p0 * (1 - p0) / (n_max * tune_at), ALPHA)

    def run(p_treatment: float) -> dict[str, Any]:
        n, cc, ct = sim.conversion_stream(rng, reps, looks, per_look, p0, p_treatment)
        pc, pt = cc / n, ct / n
        vc, vt = pc * (1 - pc) / n, pt * (1 - pt) / n
        diff, _, p = st.z_from_moments(pc, vc, pt, vt)
        one_over = np.minimum(1.0, np.exp(-st.msprt_log_lambda(diff, vc + vt, tau2)))
        lo, hi = st.always_valid_interval(diff, vc + vt, tau2, ALPHA)
        truth = p_treatment - p0
        stopped = np.minimum.accumulate(one_over, axis=1) <= ALPHA
        ever = stopped.any(axis=1)
        first = np.where(ever, stopped.argmax(axis=1), looks - 1)
        return {
            "n": n,
            "p": p,
            "one_over": one_over,
            "naive_by_look": (np.minimum.accumulate(p, axis=1) < ALPHA).sum(axis=0),
            "seq_by_look": stopped.sum(axis=0),
            "single_look": (p < ALPHA).sum(axis=0),
            "coverage": int(((lo <= truth) & (truth <= hi)).all(axis=1).sum()),
            "mean_stop": float(n[first].mean()),
            "median_stop_rejected": float(np.median(n[first[ever]])) if ever.any() else None,
            "width_sequential": float((hi - lo)[:, -1].mean()),
            "width_fixed": float(2 * sps.norm.ppf(1 - ALPHA / 2) * np.sqrt(vc + vt)[:, -1].mean()),
        }

    null, alt = run(p0), run(p0 + effect)
    schedule = []
    for n_looks in (1, 2, 5, 10, 20, 50, 100):
        if n_looks > looks:
            continue
        idx = np.unique(np.round(np.linspace(looks / n_looks, looks, n_looks)).astype(int) - 1)
        schedule.append({
            "looks": len(idx),
            "naive": rate(int((null["p"][:, idx].min(axis=1) < ALPHA).sum()), reps),
            "sequential": rate(int((null["one_over"][:, idx].min(axis=1) <= ALPHA).sum()), reps),
        })  # fmt: skip

    def series(counts: np.ndarray) -> list[dict[str, float]]:
        return [rate(int(c), reps) for c in counts]

    return {
        "reps": reps,
        "looks": looks,
        "per_look": per_look,
        "n_max": n_max,
        "p0": p0,
        "effect": effect,
        "alpha": ALPHA,
        "tau": math.sqrt(tau2),
        "n": [int(x) for x in null["n"]],
        "null": {
            "naive": series(null["naive_by_look"]),
            "sequential": series(null["seq_by_look"]),
            "fixed": rate(int(null["single_look"][-1]), reps),
            "coverage": rate(null["coverage"], reps),
            "schedule": schedule,
        },
        "alt": {
            "sequential": series(alt["seq_by_look"]),
            "single_look": series(alt["single_look"]),
            "fixed": rate(int(alt["single_look"][-1]), reps),
            "coverage": rate(alt["coverage"], reps),
            "mean_stop": alt["mean_stop"],
            "median_stop_rejected": alt["median_stop_rejected"],
            "ci_width_sequential": alt["width_sequential"],
            "ci_width_fixed": alt["width_fixed"],
        },
    }


# ------------------------------------------------------------------ A/B against interleaving


def _n_for_power(grid: list[int], power: list[float], target: float = 0.8) -> float | None:
    """Traffic at which a power curve crosses `target`, interpolated on log traffic."""
    for i in range(1, len(grid)):
        lo, hi = power[i - 1], power[i]
        if lo < target <= hi:
            f = (target - lo) / (hi - lo)
            return float(math.exp(math.log(grid[i - 1]) + f * (math.log(grid[i]) - math.log(grid[i - 1]))))
    return float(grid[0]) if power and power[0] >= target else None


def _interleaving_run(
    rng: np.random.Generator, reps: int, grid: list[int], world: sim.RankerWorld
) -> dict[str, Any]:
    at = np.asarray(grid) - 1
    counts = {k: np.zeros(len(grid), dtype=np.int64) for k in ("ab", "ab_right", "il", "il_right")}
    exp_a, exp_b = [], []
    for c in _chunks(reps, 50):  # 50 replications of the largest traffic level at a time
        shape = (c, grid[-1])
        traffic = sim.simulate_rankers(rng, c * grid[-1], world)
        exp_a.append(traffic.expected_a)
        exp_b.append(traffic.expected_b)
        # A/B: a fair coin per visitor; the visitor sees only the list of their arm
        t = rng.random(shape) < 0.5
        y = np.where(t, traffic.clicks_b.reshape(shape), traffic.clicks_a.reshape(shape)).astype(np.float64)
        n_t = np.cumsum(t, axis=1)[:, at]
        n_c = np.asarray(grid) - n_t
        m_t = np.cumsum(y * t, axis=1)[:, at] / n_t
        m_c = np.cumsum(y * ~t, axis=1)[:, at] / n_c
        v_t = (np.cumsum(y * y * t, axis=1)[:, at] - n_t * m_t**2) / (n_t - 1) / n_t
        v_c = (np.cumsum(y * y * ~t, axis=1)[:, at] - n_c * m_c**2) / (n_c - 1) / n_c
        diff, _, p = st.z_from_moments(m_c, v_c, m_t, v_t)
        counts["ab"] += (p < ALPHA).sum(axis=0)
        counts["ab_right"] += ((p < ALPHA) & (diff > 0)).sum(axis=0)
        # interleaving: every visitor sees the interleaved list; the sign test counts preferences
        pref = np.sign(traffic.h_b - traffic.h_a).reshape(shape)
        w_b, w_a = np.cumsum(pref > 0, axis=1)[:, at], np.cumsum(pref < 0, axis=1)[:, at]
        p_il = st.sign_test_p(w_a, w_b)
        counts["il"] += (p_il < ALPHA).sum(axis=0)
        counts["il_right"] += ((p_il < ALPHA) & (w_b > w_a)).sum(axis=0)
    a, b = float(np.mean(exp_a)), float(np.mean(exp_b))
    return {
        "expected_a": a,
        "expected_b": b,
        "true_lift": b / a - 1.0,
        "ab": [rate(int(x), reps) for x in counts["ab"]],
        "il": [rate(int(x), reps) for x in counts["il"]],
        "ab_right": [rate(int(x), reps) for x in counts["ab_right"]],
        "il_right": [rate(int(x), reps) for x in counts["il_right"]],
    }


def _sensitivity(rng: np.random.Generator, world: sim.RankerWorld, n: int) -> dict[str, Any]:
    """Visitors needed for 80% power, by the normal approximation, from one large sample."""
    r = sim.simulate_rankers(rng, n, world)
    z = sps.norm.ppf(1 - ALPHA / 2) + sps.norm.ppf(0.8)
    diff = r.expected_b - r.expected_a
    var = (r.clicks_a.var(ddof=1) + r.clicks_b.var(ddof=1)) / 2
    n_ab = 2 * 2 * z * z * var / diff**2  # two arms of z^2 * 2 var / diff^2 each
    pref = np.sign(r.h_b - r.h_a)
    w_a, w_b = float((pref < 0).mean()), float((pref > 0).mean())
    share = w_b / (w_a + w_b)
    n_il = z * z * 0.25 / (share - 0.5) ** 2 / (w_a + w_b)
    return {
        "true_lift": r.expected_b / r.expected_a - 1.0,
        "sd_clicks": math.sqrt(var),
        "untied_share": w_a + w_b,
        "b_share_of_untied": share,
        "n_ab": float(n_ab),
        "n_interleaving": float(n_il),
        "ratio": float(n_ab / n_il),
    }


def demo_interleaving(rng: np.random.Generator, scale: float = 1.0) -> dict[str, Any]:
    """The same visitors, used two ways. A/B: each visitor is assigned to ranker A or B by a fair coin
    and the arms are compared on clicks per visitor. Interleaving: every visitor sees the team-draft
    list and a sign test counts who preferred which ranker. Power at each traffic level is the share
    of replications in which the test rejects at alpha (two-sided)."""
    reps = _reps(400, scale)
    grid = [125, 250, 500, 1000, 2000, 4000, 8000]
    better = sim.RankerWorld(noise_a=0.30, noise_b=0.15)
    same = sim.RankerWorld(noise_a=0.30, noise_b=0.30)
    effect, null = _interleaving_run(rng, reps, grid, better), _interleaving_run(rng, reps, grid, same)
    worlds = []
    for label, shape in (("All visitors alike", None), ("Gamma, shape 1", 1.0), ("Gamma, shape 0.5", 0.5), ("Gamma, shape 0.25", 0.25)):  # fmt: skip
        world = sim.RankerWorld(noise_a=0.30, noise_b=0.15, engagement_shape=shape)
        worlds.append(
            {"world": label} | _sensitivity(rng, world, max(20_000, round(300_000 * min(scale, 1.0))))
        )
    n_ab = _n_for_power(grid, [r["value"] for r in effect["ab"]])
    n_il = _n_for_power(grid, [r["value"] for r in effect["il"]])
    return {
        "reps": reps,
        "grid": grid,
        "alpha": ALPHA,
        "world": dict(better.__dict__),
        "effect": effect,
        "null": null,
        "n80_ab": n_ab,
        "n80_interleaving": n_il,
        "traffic_ratio": n_ab / n_il if n_ab and n_il else None,
        "worlds": worlds,
    }


# ------------------------------------------------------------------ sample-ratio mismatch


def demo_srm(rng: np.random.Generator, scale: float = 1.0) -> dict[str, Any]:
    """How often the chi-square alarm fires, by traffic, for a fair 50/50 split and for splits that
    are quietly off. Then the real bucketing code on synthetic visitor ids: a fair split, two
    experiments that must be independent, and a planted bug that loses some treatment exposures."""
    reps = _reps(20_000, scale, floor=500)
    grid = [500, 1000, 2000, 5000, 10_000, 20_000, 50_000, 100_000]
    splits = [0.50, 0.51, 0.52]
    detect = {}
    for share in splits:
        row = []
        for n in grid:
            treated = rng.binomial(n, share, reps)
            p = st.srm_p_values(np.stack([n - treated, treated], axis=1), [0.5, 0.5])
            row.append(rate(int((p < st.SRM_THRESHOLD).sum()), reps))
        detect[f"{share:.2f}"] = row

    n_ids = max(20_000, round(200_000 * min(scale, 1.0)))
    ids = [f"v{i:08x}" for i in rng.integers(0, 2**31, n_ids)]
    two = (Variant("control", "a"), Variant("treatment", "b"))
    exp_1 = Experiment(id="demo_one", name="one", surfaces=("home_for_you",), variants=two, salt="s1")
    exp_2 = Experiment(id="demo_two", name="two", surfaces=("home_for_you",), variants=two, salt="s2")
    a1 = np.asarray(assign_many(exp_1, ids)) == "treatment"
    a2 = np.asarray(assign_many(exp_2, ids)) == "treatment"
    fair = st.srm_check([int((~a1).sum()), int(a1.sum())], [0.5, 0.5])
    table = np.array(
        [[int((~a1 & ~a2).sum()), int((~a1 & a2).sum())], [int((a1 & ~a2).sum()), int((a1 & a2).sum())]]
    )
    independence_p = float(sps.chi2_contingency(table, correction=False)[1])
    # the bug: one treatment exposure in twelve is never logged (a redirect that drops the event, say)
    lost = a1 & (rng.random(n_ids) < 1 / 12)
    broken = st.srm_check([int((~a1).sum()), int((a1 & ~lost).sum())], [0.5, 0.5])
    return {
        "reps": reps,
        "grid": grid,
        "threshold": st.SRM_THRESHOLD,
        "detect": detect,
        "bucketing": {
            "visitors": n_ids,
            "fair": fair.to_json(),
            "independence_table": table.tolist(),
            "independence_p": independence_p,
            "broken": broken.to_json(),
            "broken_share": float((a1 & ~lost).sum() / ((~a1).sum() + (a1 & ~lost).sum())),
        },
    }


# ------------------------------------------------------------------ position bias


def demo_position_bias(rng: np.random.Generator, scale: float = 1.0) -> dict[str, Any]:
    """A known examination curve, a ranker that puts better items first, and swap interventions on a
    tenth of the impressions. The estimator should return the curve; click rates by position should
    not (they also carry the relevance gradient)."""
    n = max(100_000, round(1_000_000 * min(scale, 1.0)))
    k, eta, rate_ = 8, 1.0, 0.10
    log = sim.simulate_swap_log(rng, n, k=k, eta=eta, rate=rate_, top_k=k)
    d = log.designated
    counts = SwapCounts.from_arrays(log.pair[d], log.swapped[d], log.clicks[d], k - 1)
    curve = examination_curve(counts, ALPHA)
    plain = log.clicks[~log.swapped].mean(axis=0)
    truth = log.examination / log.examination[0]
    est = np.asarray(curve.relative)
    return {
        "impressions": n,
        "designated": int(d.sum()),
        "rate": rate_,
        "k": k,
        "eta_true": eta,
        "eta_fit": curve.eta,
        "truth": [float(x) for x in truth],
        "estimate": curve.relative,
        "ci_low": curve.ci_low,
        "ci_high": curve.ci_high,
        "naive": [float(x) for x in plain / plain[0]],
        "relevance": [float(x) for x in log.relevance],
        "weights": [float(x) for x in curve.weights(np.arange(k))],
        "true_weights": [float(x) for x in 1.0 / truth],
        "max_abs_error": float(np.abs(est - truth).max()),
        "naive_max_abs_error": float(np.abs(plain / plain[0] - truth).max()),
        "covered": int(((np.asarray(curve.ci_low) <= truth) & (truth <= np.asarray(curve.ci_high))).sum()),
        "per_pair": curve.n_designated,
    }


# ------------------------------------------------------------------ position bias, learned

LOGGING = (
    ("greedy", "Top of the ranking, no exploration (never served)", None),
    ("store", "The store's exploration rule", ExploreConfig()),
    ("shuffled", "Uniformly shuffled", ExploreConfig(temperature=5.0, epsilon=1.0)),
)


def demo_position_model(rng: np.random.Generator, scale: float = 1.0) -> dict[str, Any]:
    """The examination curve learned from impressions no intervention touched, under three ways of
    filling a slate from a personalised ranker's scores. Four estimates of the same known curve:
    click rate by position, EM with one relevance per item, regression-based EM on the ranker's
    features, and (from the designated tenth of the traffic) the swap intervention. Under the store's
    rule the regression is fitted a second time with the taste column withheld: features that leave
    out something the ranker ranked by must fail the way the item identifier does."""
    n = max(20_000, round(200_000 * min(scale, 1.0)))
    k, eta, rate_ = 8, 1.0, 0.10
    rounds = 100 if scale >= 1.0 else 25
    out: dict[str, Any] = {"impressions": n, "k": k, "eta_true": eta, "rate": rate_, "rounds": rounds}
    logging: list[dict[str, Any]] = []
    for key, label, explore in LOGGING:
        log = sim.simulate_personal_log(rng, n, k=k, eta=eta, explore=explore, rate=rate_)
        truth = log.examination / log.examination[0]
        plain = ~log.designated
        clicks = log.clicks[plain]
        pos = np.broadcast_to(np.arange(k), clicks.shape)
        by_item = pm.em_identifiers(*pm.count_table(log.item[plain], pos, clicks, log.n_items, k))
        x = log.features[plain].reshape(-1, log.features.shape[2])
        by_features, relevance = pm.regression_em(
            x, pos.ravel(), clicks.ravel(), k, rounds=rounds, seed=int(rng.integers(0, 2**31 - 1))
        )
        d = log.designated
        swap = examination_curve(
            SwapCounts.from_arrays(log.pair[d], log.swapped[d], log.clicks[d], k - 1), ALPHA
        )
        curves = {
            "naive": pm.naive_curve(clicks),
            "by_item": by_item.relative,
            "by_features": by_features.relative,
            "swap": np.asarray(swap.relative),
        }
        # how well the learned relevance matches the truth where it matters for ranking: by tenth of its own value
        predicted, actual = relevance.predict(x), log.relevance[plain].ravel()
        tenth = np.argsort(np.argsort(predicted, kind="stable"), kind="stable") * 10 // len(predicted)
        gap = [float(abs(predicted[tenth == b].mean() - actual[tenth == b].mean())) for b in range(10)]
        entry: dict[str, Any] = {}
        if key == "store":
            partial, _ = pm.regression_em(
                x[:, :1], pos.ravel(), clicks.ravel(), k, rounds=rounds, seed=int(rng.integers(0, 2**31 - 1))
            )
            entry["quality_only"] = {
                "relative": [float(v) for v in partial.relative],
                "max_abs_error": float(np.abs(partial.relative - truth).max()),
                "rounds_used": partial.iterations,
            }
        logging.append(
            entry
            | {
                "key": key,
                "label": label,
                "explore": explore.to_json() if explore else None,
                "truth": [float(v) for v in truth],
                "curves": {name: [float(v) for v in c] for name, c in curves.items()},
                "max_abs_error": {name: float(np.abs(c - truth).max()) for name, c in curves.items()},
                "relevance_by_position": [float(v) for v in log.relevance[plain].mean(axis=0)],
                "plain_impressions": int(plain.sum()),
                "designated": int(d.sum()),
                "rounds_used": by_features.iterations,
                "converged": by_features.converged,
                "last_step": by_features.trace[-1],
                "log_likelihood": {
                    "by_item": by_item.log_likelihood,
                    "by_features": by_features.log_likelihood,
                },
                "relevance_gap": float(max(gap)),
            }
        )
    out["logging"] = logging
    return out


# ------------------------------------------------------------------ all of it

DEMOS = ("aa", "power", "cuped", "peeking", "interleaving", "srm", "position_bias", "position_model")


def run_demo(seed: int = SEED, scale: float = 1.0) -> dict[str, Any]:
    """Every demonstration, each on its own child of `seed`. About four minutes at scale 1, most of
    it the learned position model."""
    fns = {
        "aa": demo_aa, "power": demo_power, "cuped": demo_cuped, "peeking": demo_peeking,
        "interleaving": demo_interleaving, "srm": demo_srm, "position_bias": demo_position_bias,
        "position_model": demo_position_model,
    }  # fmt: skip
    children = np.random.SeedSequence(seed).spawn(len(DEMOS))
    out: dict[str, Any] = {"seed": seed, "scale": scale, "alpha": ALPHA, "seconds": {}}
    for name, child in zip(DEMOS, children, strict=True):
        t0 = time.perf_counter()
        out[name] = fns[name](np.random.default_rng(child), scale)
        out["seconds"][name] = round(time.perf_counter() - t0, 1)
    out["sample_size"] = {
        "baseline": 0.03,
        "target": 0.036,
        "per_arm": st.sample_size_two_proportions(0.03, 0.036),
        "rule_of_thumb": round(16 * 0.03 * 0.97 / 0.006**2),
    }
    return out
