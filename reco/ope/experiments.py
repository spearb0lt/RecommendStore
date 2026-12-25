"""Experiments that check the estimators against the simulator's ground truth. SIMULATED DATA.

`recovery_curves`   every estimator on logs of growing size, many independent logs per size, against
                    the true value of the target policy.
`failure_cases`     the same estimators in worlds and logs that break one assumption at a time.
`serving_weights`   how heavy the importance weights are under the storefront's exploration settings.

The test bench uses a logging policy that explores more than the storefront does. That is deliberate
and stated wherever results are shown: the point of the bench is to check each estimator where its
theory applies, and `serving_weights` then shows what the serving settings do to the weights.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np

from reco.explore.sampler import ExploreConfig
from reco.ope import propensity as pp
from reco.ope.estimators import Estimate, effective_sample_size
from reco.ope.simbench import single_estimates, slate_estimates
from reco.sim.logs import SimLog, collect_log, policy_value
from reco.sim.policies import SlatePolicy, category_scorer, popularity_scorer
from reco.sim.variants import make_env
from reco.sim.world import World

BENCH_LOGGING = ExploreConfig(temperature=8.0, epsilon=0.5)
BENCH_TARGET = ExploreConfig(temperature=4.0, epsilon=0.2)


@dataclass(frozen=True)
class Bench:
    k: int = 5
    n_candidates: int = 20
    logging: ExploreConfig = BENCH_LOGGING
    target: ExploreConfig = BENCH_TARGET
    batch: int = 5000
    truth_n: int = 1_000_000

    def policies(self, world: World) -> tuple[SlatePolicy, SlatePolicy]:
        """Logging: popularity. Target: popularity inside the shopper's categories."""
        return (
            SlatePolicy(popularity_scorer(world.public), self.logging, self.k, "popular"),
            SlatePolicy(category_scorer(world.public), self.target, self.k, "category"),
        )

    def env(self, world: World, variant: str = "base", **kw: Any):
        return make_env(
            world, variant, n_users=self.batch, slate_size=self.k, n_candidates=self.n_candidates, **kw
        )


def _estimates(log: SimLog, target: SlatePolicy, world: World, **kw: Any) -> dict[str, Estimate]:
    fn = single_estimates if log.k == 1 else slate_estimates
    return fn(log, target, world.public, **kw)


def _summary(values: list[Estimate], truth: float, truth_se: float) -> dict[str, float]:
    v = np.array([e.value for e in values])
    reps = len(v)
    sd = float(v.std(ddof=1)) if reps > 1 else 0.0
    bias = float(v.mean() - truth)
    denom = float(np.sqrt(sd * sd / max(reps, 1) + truth_se * truth_se))
    return {
        "mean": float(v.mean()),
        "lo": float(np.quantile(v, 0.025)),
        "hi": float(np.quantile(v, 0.975)),
        "sd": sd,
        "bias": bias,
        "rel_bias": bias / truth if truth else float("nan"),
        "bias_z": bias / denom if denom > 0 else 0.0,
        "rmse": float(np.sqrt(np.mean((v - truth) ** 2))),
        "coverage": float(np.mean([e.covers(truth) for e in values])),
        "ci_width": float(np.mean([e.ci_high - e.ci_low for e in values])),
        "ess": float(np.mean([e.ess for e in values])),
        "max_weight": float(np.mean([e.diagnostics.get("max_weight", 0.0) for e in values])),
        "mean_weight": float(np.mean([e.diagnostics.get("mean_weight", 1.0) for e in values])),
        "reps": reps,
    }


def recovery_curves(
    world: World,
    *,
    variant: str = "base",
    bench: Bench | None = None,
    sizes: tuple[int, ...] = (500, 1000, 2000, 5000, 10_000, 20_000, 50_000),
    n_reps: int = 30,
    seed: int = 0,
    **est_kw: Any,
) -> dict[str, Any]:
    """Each estimator's distribution over `n_reps` independent logs, for every log size.

    A log of the largest size is drawn per repetition and its prefixes give the smaller sizes, so the
    sizes share shoppers within a repetition and are independent across repetitions.
    """
    bench = bench or Bench()
    env = bench.env(world, variant)
    logging, target = bench.policies(world)
    truth, truth_se = policy_value(env, target, bench.truth_n, seed=seed + 10_000)
    logging_value, _ = policy_value(env, logging, min(bench.truth_n, 200_000), seed=seed + 10_001)
    runs: dict[str, dict[int, list[Estimate]]] = {}
    for rep in range(n_reps):
        log = collect_log(env, logging, max(sizes), seed=seed + rep, targets=[target])
        for n in sizes:
            for name, e in _estimates(log.head(n), target, world, **est_kw).items():
                runs.setdefault(name, {}).setdefault(n, []).append(e)
    return {
        "simulated": True,
        "variant": variant,
        "k": bench.k,
        "n_candidates": bench.n_candidates,
        "logging": {"policy": logging.name, **bench.logging.to_json()},
        "target": {"policy": target.name, **bench.target.to_json()},
        "truth": truth,
        "truth_se": truth_se,
        "logging_value": logging_value,
        "sizes": list(sizes),
        "n_reps": n_reps,
        "estimators": {
            name: [{"n": n, **_summary(by_n[n], truth, truth_se)} for n in sizes]
            for name, by_n in runs.items()
        },
    }


# --------------------------------------------------------------------------------------
# failure cases
# --------------------------------------------------------------------------------------

FAILURES: dict[str, dict[str, Any]] = {
    "base": {
        "label": "Assumptions hold",
        "what": "Position-based clicks with the examination curve the estimator assumes, exact propensities, full support.",
        "expected_biased": ["logged_mean", "dm"],
    },
    "cascade": {
        "label": "Cascade reading",
        "what": "The shopper reads top-down and may stop, so a position's clicks depend on the items above it.",
        "expected_biased": ["logged_mean", "dm", "slate_iips", "slate_pbm"],
    },
    "single_choice": {
        "label": "Single choice over the slate",
        "what": "At most one click per slate, so a position's clicks depend on every other item, below as well as above.",
        "expected_biased": [
            "logged_mean",
            "dm",
            "slate_iips",
            "slate_pbm",
            "slate_rips",
            "slate_rips_sn",
            "slate_cascade_dr",
        ],
    },
    "wrong_examination": {
        "label": "Wrong examination curve",
        "what": "Clicks are position-based with examination 1/k^1.8; the position-based estimator assumes every "
        "position is examined equally.",
        "expected_biased": ["logged_mean", "dm", "slate_pbm"],
    },
    "wrong_propensity": {
        "label": "Reconstructed propensities",
        "what": "Propensities were not logged; they are recomputed afterwards with half the true temperature.",
        "expected_biased": [
            "logged_mean",
            "dm",
            "slate_ips",
            "slate_ips_sn",
            "slate_iips",
            "slate_pbm",
            "slate_rips",
            "slate_rips_sn",
            "slate_cascade_dr",
        ],
    },
    "no_support": {
        "label": "Different pools",
        "what": "Each policy shows only the top 8 of its own ranking of the 20 candidates, as the engine's pool does.",
        "expected_biased": [
            "logged_mean",
            "dm",
            "slate_ips",
            "slate_ips_sn",
            "slate_iips",
            "slate_pbm",
            "slate_rips",
            "slate_rips_sn",
            "slate_cascade_dr",
        ],
    },
    "drift": {
        "label": "The world moved",
        "what": "Item appeal drifted between the logging period and the period the policy is valued in.",
        "expected_biased": [
            "logged_mean",
            "dm",
            "slate_ips",
            "slate_ips_sn",
            "slate_iips",
            "slate_pbm",
            "slate_rips",
            "slate_rips_sn",
            "slate_cascade_dr",
        ],
    },
}


def _with_wrong_propensities(log: SimLog, factor: float = 0.5) -> SimLog:
    wrong = ExploreConfig(temperature=log.explore.temperature * factor, epsilon=log.explore.epsilon)
    return replace(log, explore=wrong, propensity=pp.batch_slate_propensities(log.scores, log.order, wrong))


def failure_cases(
    world: World,
    *,
    bench: Bench | None = None,
    n: int = 20_000,
    n_reps: int = 20,
    seed: int = 0,
    cases: tuple[str, ...] = tuple(FAILURES),
    truth_n: int = 400_000,
) -> dict[str, Any]:
    """Bias of every slate estimator when one assumption is broken at a time."""
    bench = bench or Bench()
    out: dict[str, Any] = {"simulated": True, "n": n, "n_reps": n_reps, "cases": {}}
    for case in cases:
        b = bench
        variant, truth_kw, est_kw = "base", {}, {}
        if case in ("cascade", "single_choice"):
            variant = case
        elif case == "wrong_examination":
            # measured on the bench: assuming 1/k in this world biases the estimate by about -1%, which
            # 20 logs do not separate from noise; assuming no position bias at all gives about -3%
            variant, est_kw = "steep_examination", {"theta": np.ones(bench.k)}
        elif case == "drift":
            variant, truth_kw = "drift", {"time": 0.25}
        elif case == "no_support":
            pool = {"pool": 8, "pool_per_slot": 1.6}
            b = replace(
                bench,
                logging=ExploreConfig(**{**bench.logging.to_json(), **pool}),
                target=ExploreConfig(**{**bench.target.to_json(), **pool}),
            )
        env = b.env(world, variant)
        logging, target = b.policies(world)
        truth, truth_se = policy_value(b.env(world, variant, **truth_kw), target, truth_n, seed=seed + 20_000)
        runs: dict[str, list[Estimate]] = {}
        for rep in range(n_reps):
            log = collect_log(env, logging, n, seed=seed + 1000 + rep, targets=[target])
            if case == "wrong_propensity":
                log = _with_wrong_propensities(log)
            for name, e in slate_estimates(log, target, world.public, **est_kw).items():
                runs.setdefault(name, []).append(e)
        first = next(iter(runs.values()))[0].diagnostics
        out["cases"][case] = {
            **{key: FAILURES[case][key] for key in ("label", "what", "expected_biased")},
            "truth": truth,
            "truth_se": truth_se,
            "unsupported_mass": float(first.get("first_position_unsupported_mass", 0.0)),
            "estimators": {name: _summary(v, truth, truth_se) for name, v in runs.items()},
        }
    return out


def serving_weights(
    world: World, *, n: int = 20_000, seed: int = 0, settings: list[dict[str, Any]] | None = None
) -> list[dict[str, Any]]:
    """Effective sample size of the importance weights for several exploration settings.

    The same pair of rankers (popularity logging, category target) in the base world; only the
    exploration settings, slate length and pool change. The last rows are the storefront's defaults.
    """
    settings = settings or [
        {"label": "Test bench", "k": 5, "m": 20, "log": BENCH_LOGGING, "tgt": BENCH_TARGET},
        {
            "label": "Bench, less exploration",
            "k": 5,
            "m": 20,
            "log": ExploreConfig(temperature=4.0, epsilon=0.2),
            "tgt": ExploreConfig(temperature=2.0, epsilon=0.05),
        },
        {
            "label": "Serving defaults, short slate",
            "k": 5,
            "m": 20,
            "log": ExploreConfig(temperature=1.2, epsilon=0.02),
            "tgt": ExploreConfig(temperature=1.2, epsilon=0.02),
        },
        {
            "label": "Serving defaults, rail of 12 from a pool of 60",
            "k": 12,
            "m": 60,
            "log": ExploreConfig(temperature=1.2, epsilon=0.02),
            "tgt": ExploreConfig(temperature=1.2, epsilon=0.02),
        },
    ]
    rows = []
    for s in settings:
        env = make_env(world, "base", n_users=5000, slate_size=s["k"], n_candidates=s["m"])
        logging = SlatePolicy(popularity_scorer(world.public), s["log"], s["k"], "popular")
        target = SlatePolicy(category_scorer(world.public), s["tgt"], s["k"], "category")
        log = collect_log(env, logging, n, seed=seed, targets=[target])
        ratio = target.propensities(log.target_scores["category"], log.order) / log.propensity
        prefix = np.cumprod(ratio, axis=1)
        rows.append(
            {
                "label": s["label"],
                "k": s["k"],
                "pool": s["m"],
                "logging": s["log"].describe(),
                "target": s["tgt"].describe(),
                "n": n,
                "ess_first_position": effective_sample_size(prefix[:, 0]),
                "ess_whole_slate": effective_sample_size(prefix[:, -1]),
                "max_weight_whole_slate": float(prefix[:, -1].max()),
                "mean_weight_whole_slate": float(prefix[:, -1].mean()),
            }
        )
    return rows
