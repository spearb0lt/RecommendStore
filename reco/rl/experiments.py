"""The runs behind every number reported for Stage 7. SIMULATED DATA unless a function says otherwise.

Each `*_run` function measures one (variant, seed) cell and returns plain dictionaries; each
`*_study` function repeats it over seeds and simulator variants and summarises. Results are written
to `artifacts/rl/<name>.json` (never committed) and `reco.rl.report` turns them into Lab documents.

Intervals over seeds are Student-t intervals on the per-seed values. With three to five seeds they
are wide and say so; the Monte Carlo standard error inside one seed is reported separately.
"""

from __future__ import annotations

import dataclasses
import json
import time
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.explore.sampler import ExploreConfig
from reco.ope import estimators as est
from reco.ope.reward_model import crossfit_q
from reco.ope.simbench import slate_estimates
from reco.rl import policy_gradient as pg
from reco.sim.logs import collect_log, policy_value
from reco.sim.policies import SlatePolicy, category_scorer, popularity_scorer, uniform_policy
from reco.sim.variants import VARIANTS, make_env
from reco.sim.world import World

RESULTS_DIR = config.ARTIFACTS / "rl"
SERVING = ExploreConfig()
# the logging policy of the RL experiments: the category ranker with a wide exploration layer, so
# every candidate has a real chance of being shown and importance weights stay bounded
LOGGING = ExploreConfig(temperature=3.0, epsilon=0.2)


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def t_interval(values: list[float] | np.ndarray) -> dict[str, float]:
    """Mean and 95% Student-t interval of per-seed values. With one seed the interval is the point."""
    v = np.asarray(values, dtype=np.float64)
    mean = float(v.mean())
    if len(v) < 2:
        return {"value": mean, "ci_low": mean, "ci_high": mean, "n_seeds": len(v)}
    from scipy.stats import t

    half = float(t.ppf(0.975, len(v) - 1) * v.std(ddof=1) / np.sqrt(len(v)))
    return {"value": mean, "ci_low": mean - half, "ci_high": mean + half, "n_seeds": len(v)}


def ranking(values: dict[str, float]) -> list[str]:
    return [name for name, _ in sorted(values.items(), key=lambda kv: -kv[1])]


def save_result(name: str, result: dict[str, Any], out_dir: Path | None = None) -> Path:
    from reco.sim.labdoc import _clean

    out_dir = Path(out_dir or RESULTS_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{name}.json"
    with path.open("w", encoding="utf-8", newline="\n") as fh:
        json.dump(_clean(result), fh, indent=1, allow_nan=False)
    return path


def load_result(name: str, out_dir: Path | None = None) -> dict[str, Any] | None:
    path = Path(out_dir or RESULTS_DIR) / f"{name}.json"
    if not path.is_file():
        return None
    return json.loads(path.read_text(encoding="utf-8"))


def world_note(world: World) -> dict[str, Any]:
    return {
        "simulated": True,
        "source": world.meta.get("source", "unknown"),
        "n_items": int(world.n_items),
        "subset_of_items": world.meta.get("subset_of_items"),
        "dataset_version": world.meta.get("dataset_version", ""),
        "histories": len(world.hist_items),
    }


# --------------------------------------------------------------------------------------
# R1: off-policy policy gradient
# --------------------------------------------------------------------------------------

R1_METHODS = ("ips", "snips", "dr", "topk")


def _estimate_row(e: est.Estimate, truth: float) -> dict[str, Any]:
    return {
        "value": e.value,
        "ci_low": e.ci_low,
        "ci_high": e.ci_high,
        "ess": e.ess,
        "ess_share": e.ess / max(e.n, 1),
        "covers_truth": bool(e.covers(truth)),
        "error": e.value - truth,
    }


def r1_run(
    world: World,
    variant: str = "base",
    seed: int = 0,
    reward: str = "engagement",
    n_log: int = 40_000,
    n_truth: int = 100_000,
    m: int = 20,
    k: int = 5,
    steps: int = 300,
) -> dict[str, Any]:
    """One (variant, seed) cell of R1.

    Trains the four gradients on a one-slot log of the logging policy, then measures every learned
    policy three ways: the true value of the softmax policy in one slot, the true value when it
    serves K slots (sampling from pi without replacement, and through the store's exploration layer),
    and what the off-policy estimators say from a second, independent log.
    """
    items = world.public
    base = seed * 1000
    env1 = make_env(world, variant, reward=reward, n_users=5000, slate_size=1, n_candidates=m)
    envk = make_env(world, variant, reward=reward, n_users=5000, slate_size=k, n_candidates=m)
    logger1 = SlatePolicy(category_scorer(items), LOGGING, 1, "logging")
    loggerk = SlatePolicy(category_scorer(items), LOGGING, k, "logging")

    train_log = collect_log(env1, logger1, n_log, seed=base + 1)
    feats = pg.policy_features(train_log.obs(), items)
    action, r, p_log = train_log.order[:, 0], train_log.reward[:, 0], train_log.propensity[:, 0]
    binary = bool(np.isin(r, (0.0, 1.0)).all())
    kind = "logistic" if binary else "ridge"
    q = crossfit_q(feats, action, r, kind, seed=base)

    learned: dict[str, pg.PGResult] = {}
    for method in R1_METHODS:
        cfg = pg.PGConfig(method=method, k=k, steps=steps, seed=base)
        learned[method] = pg.train(feats, action, r, p_log, cfg, q=q if method == "dr" else None)

    test_log = collect_log(env1, logger1, n_log, seed=base + 2)
    feats_t = pg.policy_features(test_log.obs(), items)
    action_t, r_t, p_t = test_log.order[:, 0], test_log.reward[:, 0], test_log.propensity[:, 0]
    q_t = crossfit_q(feats_t, action_t, r_t, kind, seed=base + 5)
    rows_t = np.arange(len(test_log))
    slate_log = collect_log(envk, loggerk, n_log, seed=base + 3)

    out: dict[str, Any] = {"variant": variant, "seed": seed, "reward": reward, "policies": {}}
    baselines = {
        "logging": logger1,
        "uniform": uniform_policy(world.n_items, 1),
        "popular": SlatePolicy(popularity_scorer(items), SERVING, 1, "popular"),
        "category": SlatePolicy(category_scorer(items), SERVING, 1, "category"),
    }
    for name, policy in baselines.items():
        v1, se1 = policy_value(env1, policy, n_truth, seed=base + 11)
        served = SlatePolicy(policy.scorer, policy.explore, k, name)
        vk, sek = policy_value(envk, served, n_truth, seed=base + 12)
        out["policies"][name] = {
            "kind": "baseline",
            "one_slot": {"value": v1, "se": se1},
            "served_k": {"value": vk, "se": sek},
        }
    for method, res in learned.items():
        soft1 = pg.SoftmaxSlatePolicy(items, res.w, k=1, name=method)
        v1, se1 = pg.true_single_slot_value(env1, soft1, n_truth, seed=base + 11)
        vsoft, sesoft = policy_value(
            envk, pg.SoftmaxSlatePolicy(items, res.w, k=k, name=method), n_truth, base + 12
        )
        served = SlatePolicy(pg.LearnedScorer(items, res.w, method), SERVING, k, method)
        vk, sek = policy_value(envk, served, n_truth, seed=base + 12)

        probs = pg.softmax_probs(feats_t, res.w)
        p_target = probs[rows_t, action_t]
        q_target = (probs * q_t).sum(axis=1)
        ope = {
            "ips": _estimate_row(est.ips(r_t, p_target, p_t), v1),
            "snips": _estimate_row(est.snips(r_t, p_target, p_t), v1),
            "dr": _estimate_row(est.doubly_robust(r_t, p_target, p_t, q_t[rows_t, action_t], q_target), v1),
        }
        slate = slate_estimates(slate_log, served, items, seed=base)
        ope_k = {
            name: _estimate_row(slate[name], vk)
            for name in ("slate_ips", "slate_iips", "slate_pbm", "slate_rips", "slate_cascade_dr")
        }
        out["policies"][method] = {
            "kind": "learned",
            "one_slot": {"value": v1, "se": se1},
            "softmax_k": {"value": vsoft, "se": sesoft},
            "served_k": {"value": vk, "se": sek},
            "max_probability": float(probs.max(axis=1).mean()),
            "ope_one_slot": ope,
            "ope_served_k": ope_k,
            "training": res.to_json(),
        }
    return out


def summarise_cells(
    name: str,
    cells: list[dict[str, Any]],
    world: World,
    headline: tuple[str, ...],
    settings: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Per variant and policy, the mean and interval over seeds of each `headline` entry."""
    variants = list(dict.fromkeys(c["variant"] for c in cells))
    seeds = sorted({c["seed"] for c in cells})
    summary: dict[str, Any] = {}
    for variant in variants:
        mine = [c for c in cells if c["variant"] == variant]
        per_policy: dict[str, Any] = {}
        for policy in mine[0]["policies"]:
            per_policy[policy] = {
                key: t_interval([c["policies"][policy][key]["value"] for c in mine])
                for key in headline
                if key in mine[0]["policies"][policy]
            }
        summary[variant] = per_policy
    return {
        "name": name,
        "simulated": True,
        "world": world_note(world),
        "variants": variants,
        "seeds": seeds,
        "settings": {k: v for k, v in (settings or {}).items() if isinstance(v, (int, float, str, bool))},
        "summary": summary,
        "cells": cells,
    }


def _study(
    name: str,
    run,
    world: World,
    variants: tuple[str, ...],
    seeds: tuple[int, ...],
    headline: tuple[str, ...],
    **kw: Any,
) -> dict[str, Any]:
    """Repeat `run` over variants and seeds; summarise each `headline` path per policy.

    With `checkpoint` set, every finished cell is written to that folder and a later call with the
    same settings on the same world reads it back instead of running it again, so a study that was
    interrupted continues where it stopped.
    """
    checkpoint: Path | None = kw.pop("checkpoint", None)
    settings = cell_settings(run, world, kw)
    cells: list[dict[str, Any]] = []
    for variant in variants:
        for seed in seeds:
            t0 = time.time()
            cached = load_result(f"{name}__{variant}__s{seed}", checkpoint) if checkpoint else None
            if cached is not None and cached.get("settings") == _clean_settings(settings):
                cells.append(cached["cell"])
                log(f"{name}: variant {variant}, seed {seed} read from {checkpoint}")
                continue
            cell = run(world, variant=variant, seed=seed, **kw)
            if checkpoint:
                save_result(f"{name}__{variant}__s{seed}", {"settings": settings, "cell": cell}, checkpoint)
            cells.append(cell)
            log(f"{name}: variant {variant}, seed {seed} done in {time.time() - t0:.0f}s")
    return summarise_cells(name, cells, world, headline, settings)


NOT_A_SETTING = ("world", "variant", "seed", "device", "isolate", "keep_models")


def cell_settings(run, world: World, kw: dict[str, Any]) -> dict[str, Any]:
    """Everything that decides what a cell measures: every argument of `run` with its default filled
    in, and the world. Where the model is trained (device, worker process or not) is left out, so a
    cell is reused whichever way it was computed, and an argument passed at its default value is the
    same as one not passed."""
    import inspect

    settings: dict[str, Any] = {}
    for name, parameter in inspect.signature(run).parameters.items():
        if name in NOT_A_SETTING:
            continue
        value = kw.get(name, parameter.default)
        simple = isinstance(value, (int, float, str, bool)) or value is None
        settings[name] = value if simple else repr(value)
    settings["world_items"] = int(world.n_items)
    settings["world_source"] = str(world.meta.get("source", "unknown"))
    if getattr(run, "uses_trainer", False):  # a result of an older trainer is not read back
        from reco.rl import jobs

        settings["trainer_revision"] = jobs.TRAINER_REVISION
    return settings


def _clean_settings(settings: dict[str, Any]) -> dict[str, Any]:
    """Settings as they look after a round trip through JSON, for comparison with a saved cell."""
    return json.loads(json.dumps(settings))


def _checkpoint(out_dir: Path | None, resume: bool) -> Path | None:
    return Path(out_dir or RESULTS_DIR) / "cells" if resume else None


def rank_flips(
    study: dict[str, Any], key: str, policies: tuple[str, ...] | None = None, reference: str = "base"
) -> dict[str, Any]:
    """Does the order of the policies by `key` change between the reference variant and the others?

    A pair counts as flipped only when the two intervals over seeds do not overlap in either variant,
    so noise between near-equal policies is not reported as a finding. With a single seed there is no
    interval and no pair is called flipped.
    """
    summary = study["summary"]
    names = [p for p in summary[reference] if key in summary[reference][p]]
    if policies is not None:
        names = [p for p in names if p in policies]
    base_rank = ranking({p: summary[reference][p][key]["value"] for p in names})
    out: dict[str, Any] = {"key": key, "reference": reference, "reference_ranking": base_rank, "variants": {}}
    for variant, table in summary.items():
        rank = ranking({p: table[p][key]["value"] for p in names})
        flips = []
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                ra, rb = summary[reference][a][key], summary[reference][b][key]
                va, vb = table[a][key], table[b][key]
                if min(ra.get("n_seeds", 1), va.get("n_seeds", 1)) < 2:
                    continue
                clear_ref = ra["ci_low"] > rb["ci_high"] or rb["ci_low"] > ra["ci_high"]
                clear_var = va["ci_low"] > vb["ci_high"] or vb["ci_low"] > va["ci_high"]
                if clear_ref and clear_var and (ra["value"] > rb["value"]) != (va["value"] > vb["value"]):
                    flips.append([a, b])
        out["variants"][variant] = {
            "ranking": rank,
            "same_order": rank == base_rank,
            "same_winner": rank[0] == base_rank[0],
            "clear_flips": flips,
        }
    return out


def r1_study(
    world: World,
    variants: tuple[str, ...] = tuple(VARIANTS),
    seeds: tuple[int, ...] = (0, 1, 2),
    out_dir: Path | None = None,
    save: bool = True,
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    study = _study(
        "r1",
        r1_run,
        world,
        variants,
        seeds,
        ("one_slot", "softmax_k", "served_k"),
        checkpoint=_checkpoint(out_dir, resume),
        **kw,
    )
    learned = (*R1_METHODS, "logging", "category")
    study["flips"] = {key: rank_flips(study, key, learned, variants[0]) for key in ("one_slot", "served_k")}
    # how often the held-out estimators cover the truth, and their effective sample size
    ope: dict[str, dict[str, Any]] = {}
    for cell in study["cells"]:
        for method in R1_METHODS:
            pol = cell["policies"][method]
            for group in ("ope_one_slot", "ope_served_k"):
                for name, row in pol[group].items():
                    slot = ope.setdefault(f"{group}:{name}", {"covers": [], "ess_share": [], "abs_error": []})
                    slot["covers"].append(row["covers_truth"])
                    slot["ess_share"].append(row["ess_share"])
                    slot["abs_error"].append(abs(row["error"]))
    study["ope_summary"] = {
        name: {
            "coverage": float(np.mean(v["covers"])),
            "mean_ess_share": float(np.mean(v["ess_share"])),
            "min_ess_share": float(np.min(v["ess_share"])),
            "mean_abs_error": float(np.mean(v["abs_error"])),
            "n": len(v["covers"]),
        }
        for name, v in ope.items()
    }
    if save:
        save_result("r1", study, out_dir)
    return study


# --------------------------------------------------------------------------------------
# R3: offline RL on one-slot sessions with the quit mechanism
# --------------------------------------------------------------------------------------

# two logging policies over the same ranker: one that tries everything, one close to greedy
R3_LOGGING = {
    "broad": ExploreConfig(temperature=3.0, epsilon=0.2),
    "narrow": ExploreConfig(temperature=0.5, epsilon=0.02),
}
R3_EPSILON = 0.05  # every learned policy keeps this much uniform exploration
# With one slot and a click reward, the variants that change how a slate is examined (position bias,
# cascade, single choice, redundancy) and the one that changes price pressure on carts and purchases
# are the same world as the base: the R1 study measured identical baseline values in them. These are
# the variants in which a one-slot click policy meets a different world.
ONE_SLOT_VARIANTS = ("base", "noisy_taste", "drift")


def _combine_studies(
    name: str, parts: list[dict[str, Any]], world: World, headline: tuple[str, ...]
) -> dict[str, Any]:
    cells = [c for part in parts for c in part["cells"]]
    return summarise_cells(name, cells, world, headline, parts[0].get("settings"))


def r3_run(
    world: World,
    variant: str = "base",
    seed: int = 0,
    logging: str = "broad",
    reward: str = "engagement",
    n_episodes: int = 20_000,
    n_truth: int = 20_000,
    m: int = 20,
    horizon: int = 10,
    steps: int = 2000,
    batch: int = 128,
    gamma: float = 1.0,
    alphas: tuple[float, ...] = (0.1, 1.0, 4.0),
    threshold: float = 0.3,
) -> dict[str, Any]:
    """One (variant, seed) cell of R3.

    Policies are trained on one log of the logging policy. Their value is then stated four ways:
    the Monte Carlo return in the simulator (the truth), what their own Q-function claims, fitted Q
    evaluation on half of a second log, and the importance-sampling estimators on the other half.
    """
    from reco.rl import offline as off
    from reco.rl import seq_ope
    from reco.rl.qmodels import ClonedPolicy, QPolicy, UniformPolicy
    from reco.rl.sessions import LoggingPoolPolicy, rollout

    items = world.public
    base = seed * 1000
    env = make_env(world, variant, reward=reward, n_users=2000, slate_size=1, n_candidates=m, horizon=horizon)
    logger = LoggingPoolPolicy(SlatePolicy(category_scorer(items), R3_LOGGING[logging], 1, "logging"))
    train = rollout(env, logger, n_episodes, seed=base + 1, gamma=gamma, record=True).transitions
    held = rollout(env, logger, n_episodes, seed=base + 2, gamma=gamma, record=True).transitions
    assert train is not None and held is not None
    fit_half, est_half = held.split(0.5)
    cfg = off.OfflineConfig(steps=steps, batch=batch, gamma=gamma, seed=base)

    bc, bc_info = off.fit_bc(train, cfg)
    dqn, dqn_info = off.fit_q(train, cfg)
    nets: dict[str, Any] = {"dqn": dqn}
    info: dict[str, Any] = {"bc": bc_info, "dqn": dqn_info}
    for alpha in alphas:
        nets[f"cql_{alpha:g}"], info[f"cql_{alpha:g}"] = off.fit_q(train, cfg, alpha=alpha)
    nets["bcq"], info["bcq"] = off.fit_q(train, cfg, behaviour=bc, threshold=threshold)

    policies: dict[str, Any] = {
        "logging": logger,
        "uniform": UniformPolicy(),
        "bc": ClonedPolicy(bc, epsilon=R3_EPSILON, name="bc"),
        "bc_greedy": ClonedPolicy(bc, epsilon=R3_EPSILON, greedy=True, name="bc_greedy"),
    }
    for name, net in nets.items():
        policies[name] = QPolicy(
            net,
            R3_EPSILON,
            name,
            behaviour=bc if name == "bcq" else None,
            threshold=threshold if name == "bcq" else None,
        )

    out: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "logging": logging,
        "reward": reward,
        "log": {
            "episodes": int(train.n_episodes),
            "transitions": len(train),
            "mean_length": len(train) / train.n_episodes,
            "logged_return": float(train.episode_returns(gamma).mean()),
        },
        "policies": {},
    }
    eval_cfg = off.OfflineConfig(steps=steps, batch=batch, gamma=gamma, seed=base + 7)
    for name, policy in policies.items():
        truth = rollout(env, policy, n_truth, seed=base + 9, gamma=gamma).summary()
        row: dict[str, Any] = {
            "true": {"value": truth["return"], "se": truth["return_se"]},
            "length": {"value": truth["length"]},
            "training": info.get(name),
        }
        if name == "logging":
            pi_fit, pi_est = fit_half.pi_log.astype(np.float64), est_half.pi_log.astype(np.float64)
        else:
            pi_fit, pi_est = off.policy_probs(policy, fit_half), off.policy_probs(policy, est_half)
        # how much of the policy's probability sits on actions the log almost never took
        rare = est_half.pi_log < 0.5 / m
        row["mass_on_rare_actions"] = float((pi_est * rare).sum(axis=1).mean())
        q_eval, _ = off.fqe(fit_half, pi_fit, eval_cfg)
        q_hat = q_eval(est_half.feats)
        value = truth["return"]
        estimates = {
            "fqe": seq_ope.direct(q_hat, est_half, pi_est),
            "pdis": seq_ope.pdis(est_half, pi_est, gamma),
            "wpdis": seq_ope.wpdis(est_half, pi_est, gamma),
            "dr": seq_ope.sequential_dr(est_half, pi_est, q_hat, gamma),
        }
        row["estimates"] = {k: _estimate_row(e, value) for k, e in estimates.items()}
        row["ess_share"] = float(estimates["pdis"].diagnostics["ess_share"])
        if name in nets:  # what the policy's own Q-function says about itself: shown, never trusted
            own, own_se = off.start_value(nets[name], est_half, pi_est)
            row["own_value"] = {"value": own, "se": own_se, "error": own - value}
        out["policies"][name] = row
    return out


def r3_study(
    world: World,
    variants: tuple[str, ...] = ONE_SLOT_VARIANTS,
    seeds: tuple[int, ...] = (0, 1, 2),
    logging: str = "broad",
    out_dir: Path | None = None,
    save: bool = True,
    name: str | None = None,
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    name = name or f"r3_{logging}"
    study = _study(
        name,
        r3_run,
        world,
        variants,
        seeds,
        ("true",),
        logging=logging,
        checkpoint=_checkpoint(out_dir, resume),
        **kw,
    )
    finish_r3(study)
    if save:
        save_result(name, study, out_dir)
    return study


def finish_r3(study: dict[str, Any]) -> dict[str, Any]:
    """Add the cross-variant ranking check and the estimator summary to an R3 study (in place)."""
    reference = study["variants"][0]
    study["flips"] = {"true": rank_flips(study, "true", None, reference)}
    est_summary: dict[str, dict[str, list[float]]] = {}
    own: dict[str, list[float]] = {}
    for cell in study["cells"]:
        for policy, row in cell["policies"].items():
            for name, e in row["estimates"].items():
                slot = est_summary.setdefault(
                    f"{policy}:{name}", {"error": [], "covers": [], "ess_share": []}
                )
                slot["error"].append(e["error"])
                slot["covers"].append(e["covers_truth"])
                slot["ess_share"].append(e["ess_share"])
            if "own_value" in row:
                own.setdefault(policy, []).append(row["own_value"]["error"])
    study["estimator_summary"] = {
        key: {
            "mean_error": float(np.mean(v["error"])),
            "mean_abs_error": float(np.mean(np.abs(v["error"]))),
            "coverage": float(np.mean(v["covers"])),
            "mean_ess_share": float(np.mean(v["ess_share"])),
            "n": len(v["error"]),
        }
        for key, v in est_summary.items()
    }
    study["own_value_error"] = {k: {"mean_error": float(np.mean(v)), "n": len(v)} for k, v in own.items()}
    return study


# --------------------------------------------------------------------------------------
# R4: a return-conditioned Decision Transformer on the logs of R3
# --------------------------------------------------------------------------------------

# The returns a model is asked for, as multiples of the best return in the log it was trained on.
# The low end is dense because that is where the log is: in the base study the best session has 5
# clicks, nine sessions in ten have at most 1.
R4_TARGETS = (0.0, 0.2, 0.4, 0.6, 1.0, 1.5)
R4_TOP_SHARES = (0.1, 0.25)  # the paper's %BC baseline: behaviour cloning on the best sessions


def r4_target_name(multiple: float) -> str:
    return f"dt_{round(100 * multiple):d}"


def r4_run(
    world: World,
    variant: str = "base",
    seed: int = 0,
    logging: str = "broad",
    reward: str = "engagement",
    n_episodes: int = 20_000,
    n_truth: int = 20_000,
    m: int = 20,
    horizon: int = 10,
    steps: int = 2000,
    batch: int = 128,
    dt_steps: int = 2000,
    dt_batch: int = 128,
    d: int = 64,
    n_layers: int = 2,
    targets: tuple[float, ...] = R4_TARGETS,
    top_shares: tuple[float, ...] = R4_TOP_SHARES,
    device: str = "cpu",
) -> dict[str, Any]:
    """One (variant, seed) cell of R4. SIMULATED DATA.

    The environment, the logging policy and the seeds are those of `r3_run`, so the training log is
    the same log and the rows can be read next to R3's. Trained on it: behaviour cloning as in R3,
    behaviour cloning on the best sessions (%BC), the transformer without the return token, and the
    Decision Transformer. The last is then asked for several returns. Each policy is stated by its
    Monte Carlo return in the simulator (the truth) and by importance sampling on a second log.
    Fitted Q evaluation is left out: it assumes a policy that reads the current request only.
    """
    from reco.rl import dt as dtm
    from reco.rl import offline as off
    from reco.rl import seq_ope
    from reco.rl.qmodels import ClonedPolicy
    from reco.rl.sessions import LoggingPoolPolicy, rollout

    items = world.public
    base = seed * 1000
    gamma = 1.0  # the return-to-go of the paper is undiscounted
    env = make_env(world, variant, reward=reward, n_users=2000, slate_size=1, n_candidates=m, horizon=horizon)
    logger = LoggingPoolPolicy(SlatePolicy(category_scorer(items), R3_LOGGING[logging], 1, "logging"))
    train = rollout(env, logger, n_episodes, seed=base + 1, gamma=gamma, record=True).transitions
    held = rollout(env, logger, n_episodes, seed=base + 2, gamma=gamma, record=True).transitions
    assert train is not None and held is not None
    _, est_half = held.split(0.5)
    returns = train.episode_returns(gamma)
    best = float(returns.max())

    cfg = off.OfflineConfig(steps=steps, batch=batch, gamma=gamma, seed=base)
    info: dict[str, Any] = {}
    bc, info["bc"] = off.fit_bc(train, cfg)
    policies: dict[str, Any] = {
        "logging": logger,
        "bc": ClonedPolicy(bc, epsilon=R3_EPSILON, name="bc"),
    }
    log_note: dict[str, Any] = {}
    for share in top_shares:
        name = f"bc_top{round(100 * share):d}"
        part = dtm.top_sessions(train, share)
        net, info[name] = off.fit_bc(part, cfg)
        info[name] = {**info[name], "sessions": int(part.n_episodes), "transitions": len(part)}
        log_note[name] = {
            "sessions": int(part.n_episodes),
            "lowest_return": float(part.episode_returns(gamma).min()),
        }
        policies[name] = ClonedPolicy(net, epsilon=R3_EPSILON, name=name)
    dt_cfg = dtm.DTConfig(d=d, n_layers=n_layers, steps=dt_steps, batch=dt_batch, seed=base, device=device)
    plain, info["dt_bc"] = dtm.fit_dt(train, dataclasses.replace(dt_cfg, conditioned=False))
    policies["dt_bc"] = dtm.DTPolicy(plain, 0.0, epsilon=R3_EPSILON, name="dt_bc")
    model, fit_info = dtm.fit_dt(train, dt_cfg)
    asked: dict[str, float] = {}
    for multiple in targets:
        name = r4_target_name(multiple)
        asked[name] = multiple * best
        info[name] = fit_info
        policies[name] = dtm.DTPolicy(model, multiple * best, epsilon=R3_EPSILON, name=name)
    for multiple in (min(targets), 1.0):  # the most likely candidate instead of a draw, at both ends
        name = f"{r4_target_name(multiple)}_greedy"
        asked[name] = multiple * best
        info[name] = fit_info
        policies[name] = dtm.DTPolicy(model, multiple * best, epsilon=R3_EPSILON, greedy=True, name=name)

    out: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "logging": logging,
        "reward": reward,
        "log": {
            "episodes": int(train.n_episodes),
            "transitions": len(train),
            "mean_length": len(train) / train.n_episodes,
            "logged_return": float(returns.mean()),
            "best_return": best,
            "return_quantiles": {str(q): float(np.quantile(returns, q)) for q in (0.5, 0.75, 0.9, 0.99)},
            "share_of_sessions_at_best": float((returns == best).mean()),
            "top": log_note,
        },
        "policies": {},
    }
    lowest: dict[bool, np.ndarray] = {}  # the distribution of the policy asked for the least, by decoding
    for name, policy in policies.items():
        truth = rollout(env, policy, n_truth, seed=base + 9, gamma=gamma).summary()
        if name == "logging":
            pi_est = est_half.pi_log.astype(np.float64)
        elif hasattr(policy, "on_log"):
            pi_est = policy.on_log(est_half)
        else:
            pi_est = off.policy_probs(policy, est_half)
        rare = est_half.pi_log < 0.5 / m
        value = truth["return"]
        estimates = {
            "pdis": seq_ope.pdis(est_half, pi_est, gamma),
            "wpdis": seq_ope.wpdis(est_half, pi_est, gamma),
        }
        row: dict[str, Any] = {
            "true": {"value": value, "se": truth["return_se"]},
            "length": {"value": truth["length"]},
            "training": info.get(name),
            "mass_on_rare_actions": float((pi_est * rare).sum(axis=1).mean()),
            "estimates": {k: _estimate_row(e, value) for k, e in estimates.items()},
            "ess_share": float(estimates["pdis"].diagnostics["ess_share"]),
        }
        if name in asked:
            row["asked"] = {"value": asked[name]}
            row["asked_multiple"] = {"value": asked[name] / best if best else 0.0}
            # how far the asked return moves the policy: mean total variation distance, over the
            # requests of the second log, from the same model asked for the least
            reference = lowest.setdefault(bool(policy.greedy), pi_est)
            row["moved"] = {"value": float(0.5 * np.abs(pi_est - reference).sum(axis=1).mean())}
        out["policies"][name] = row
    return out


def r4_study(
    world: World,
    variants: tuple[str, ...] = ONE_SLOT_VARIANTS,
    seeds: tuple[int, ...] = (0, 1, 2),
    logging: str = "broad",
    out_dir: Path | None = None,
    save: bool = True,
    name: str | None = None,
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    """SIMULATED DATA. The Decision Transformer and its baselines over variants and seeds."""
    name = name or f"r4_{logging}"
    study = _study(
        name,
        r4_run,
        world,
        variants,
        seeds,
        ("true", "asked"),
        logging=logging,
        checkpoint=_checkpoint(out_dir, resume),
        **kw,
    )
    finish_r4(study)
    if save:
        save_result(name, study, out_dir)
    return study


def finish_r4(study: dict[str, Any]) -> dict[str, Any]:
    """Add to an R4 study (in place): the log's returns per variant, how the achieved return follows
    the asked one, and the importance-sampling summary per policy."""
    log_summary: dict[str, Any] = {}
    tracking: dict[str, list[dict[str, Any]]] = {}
    for variant in study["variants"]:
        cells = [c for c in study["cells"] if c["variant"] == variant]
        log_summary[variant] = {
            key: t_interval([c["log"][key] for c in cells])
            for key in ("logged_return", "best_return", "share_of_sessions_at_best", "mean_length")
        }
        rows = []
        for policy, row in study["summary"][variant].items():
            if "asked" not in row or policy.endswith("_greedy"):
                continue
            rows.append(
                {
                    "policy": policy,
                    "multiple": float(
                        np.mean([c["policies"][policy]["asked_multiple"]["value"] for c in cells])
                    ),
                    "asked": row["asked"],
                    "true": row["true"],
                    "moved": t_interval([c["policies"][policy]["moved"]["value"] for c in cells]),
                }
            )
        tracking[variant] = sorted(rows, key=lambda r: r["multiple"])
    est_summary: dict[str, dict[str, list[float]]] = {}
    for cell in study["cells"]:
        for policy, row in cell["policies"].items():
            for name, e in row["estimates"].items():
                slot = est_summary.setdefault(
                    f"{policy}:{name}", {"error": [], "covers": [], "ess_share": []}
                )
                slot["error"].append(e["error"])
                slot["covers"].append(e["covers_truth"])
                slot["ess_share"].append(e["ess_share"])
    study["log_summary"] = log_summary
    study["tracking"] = tracking
    study["estimator_summary"] = {
        key: {
            "mean_error": float(np.mean(v["error"])),
            "mean_abs_error": float(np.mean(np.abs(v["error"]))),
            "coverage": float(np.mean(v["covers"])),
            "mean_ess_share": float(np.mean(v["ess_share"])),
            "n": len(v["error"]),
        }
        for key, v in est_summary.items()
    }
    return study


def merge_studies(
    name: str, part_names: list[str], world: World, out_dir: Path | None = None
) -> dict[str, Any]:
    """Join studies that were run as separate processes (one per seed) into one."""
    parts = [load_result(p, out_dir) for p in part_names]
    missing = [p for p, r in zip(part_names, parts, strict=True) if r is None]
    if missing:
        raise FileNotFoundError(f"missing partial results: {missing}")
    headline = ("true",) if name.startswith("r3") else ("one_slot", "softmax_k", "served_k")
    study = _combine_studies(name, parts, world, headline)  # type: ignore[arg-type]
    if name.startswith("r3"):
        finish_r3(study)
    save_result(name, study, out_dir)
    return study


# --------------------------------------------------------------------------------------
# R2: the sequence model with a Q-head under each reward preset
# --------------------------------------------------------------------------------------

R2_LIST_STATES = 2000  # states the list metrics and the diversity constraint are measured on
R2_KEYS = (
    "purchase_hr10",
    "purchase_ndcg10",
    "click_hr10",
    "click_ndcg10",
    "coverage",
    "diversity",
    "popularity_rank",
    "head_share",
    "price",
    "sim_clicks",
    "sim_purchases",
    "sim_revenue",
    "sim_length",
    "sim_price",
    "sim_diversity",
    "sim_popularity_rank",
)


def r2_logs(world: World, variant: str, seed: int, n_sessions: int, k: int, m: int, horizon: int):
    """Simulated click sessions of the logging policy, split by session into train, validation, test."""
    from reco.rl.sessions import collect_interactions

    env = make_env(world, variant, n_users=4000, slate_size=k, n_candidates=m, horizon=horizon)
    logger = SlatePolicy(category_scorer(world.public), LOGGING, k, "logging")
    full = collect_interactions(env, logger, n_sessions, seed=seed * 1000 + 1)
    return full, full.split(seed=seed)


def r2_data(
    world: World, train, val, presets: dict[str, Any]
) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """The arrays a training job needs: interactions, validation rows, and one reward vector per preset."""
    from reco.rl import rewards as rw

    items = world.public
    price = items.price[train.item].astype(np.float64)
    ref_price = (
        float(np.median(price[train.purchase])) if train.purchase.any() else float(np.median(items.price))
    )
    novelty = rw.item_novelty(items.pop)[train.item]
    last_cat = np.where(train.state[:, -1] >= 0, items.cat_l1[np.maximum(train.state[:, -1], 0)], -1)
    switched = (last_cat >= 0) & (last_cat != items.cat_l1[train.item])
    data: dict[str, np.ndarray] = {
        "state": train.state,
        "item": train.item,
        "last": train.last,
        "val_state": val.state,
        "val_item": val.item.astype(np.int64),
        "div_state": val.state[:1000],
        "cat_l1": items.cat_l1,
        "switch": switched.astype(np.float32),
    }
    stats: dict[str, Any] = {
        "ref_price": ref_price,
        "switch_share": float(switched.mean()),
        "mean_reward": {},
    }
    for name, preset in presets.items():
        r = rw.interaction_reward(
            preset,
            train.cart,
            train.purchase,
            price,
            novelty,
            switched,
            ref_price,
            0.0 if preset.constrained else None,
        )
        data[f"r_{name}"] = r.astype(np.float32)
        stats["mean_reward"][name] = float(r.mean())
    return data, stats


def _r2_metrics(
    model: Any, name: str, world: World, test, env, n_eval: int, seed: int, k: int
) -> dict[str, Any]:
    from reco.rl import preset_eval as pe
    from reco.rl.sessions import session_outcomes
    from reco.sim.policies import ModelScorer

    items = world.public
    fn = pe.serving_score_fn(model)
    nxt = pe.next_item_metrics(fn, test)
    lists = pe.top_lists(fn, test.state[:R2_LIST_STATES])
    lm = pe.list_metrics(lists, items)
    sim = session_outcomes(env, SlatePolicy(ModelScorer(model, items, name), SERVING, k), n_eval, seed, items)
    row = {
        "purchase_hr10": {"value": nxt["purchase"]["hr@10"], "n": nxt["purchase"]["n"]},
        "purchase_ndcg10": {"value": nxt["purchase"]["ndcg@10"]},
        "click_hr10": {"value": nxt["click"]["hr@10"], "n": nxt["click"]["n"]},
        "click_ndcg10": {"value": nxt["click"]["ndcg@10"]},
        **{
            key: {"value": lm[key]}
            for key in ("coverage", "diversity", "popularity_rank", "head_share", "price")
        },
        "sim_clicks": {"value": sim["clicks"], "se": sim["clicks_se"]},
        "sim_purchases": {"value": sim["purchases"], "se": sim["purchases_se"]},
        "sim_revenue": {"value": sim["revenue"], "se": sim["revenue_se"]},
        "sim_length": {"value": sim["length"], "se": sim["length_se"]},
        "sim_price": {"value": sim["shown_price"]},
        "sim_diversity": {"value": sim["shown_diversity"]},
        "sim_popularity_rank": {"value": sim["shown_popularity_rank"]},
        "next_item": nxt,
        "lists": lm,
    }
    return row, lists


def _sim_only(policy: SlatePolicy, world: World, env, n_eval: int, seed: int) -> dict[str, Any]:
    from reco.rl.sessions import session_outcomes

    sim = session_outcomes(env, policy, n_eval, seed, world.public)
    return {
        "sim_clicks": {"value": sim["clicks"], "se": sim["clicks_se"]},
        "sim_purchases": {"value": sim["purchases"], "se": sim["purchases_se"]},
        "sim_revenue": {"value": sim["revenue"], "se": sim["revenue_se"]},
        "sim_length": {"value": sim["length"], "se": sim["length_se"]},
        "sim_price": {"value": sim["shown_price"]},
        "sim_diversity": {"value": sim["shown_diversity"]},
        "sim_popularity_rank": {"value": sim["shown_popularity_rank"]},
    }


def r2_run(
    world: World,
    variant: str = "base",
    seed: int = 0,
    n_sessions: int = 60_000,
    n_eval: int = 20_000,
    k: int = 5,
    m: int = 20,
    horizon: int = 12,
    epochs: int = 12,
    warmup_epochs: int = 2,
    mode: str = "sac",
    arch: str = "gru4rec",
    presets: tuple[str, ...] | None = None,
    extra_presets: dict[str, Any] | None = None,
    diversity_floor: float | None = None,
    with_baseline: bool = True,
    isolate: bool = True,
    device: str | None = None,
    keep_models: bool = False,
) -> dict[str, Any]:
    """One (variant, seed) cell of R2: every preset trained on the same simulated click log with the
    same budget, then measured on held-out sessions and in the simulator.

    Budget: every preset trains for `epochs` passes and the last epoch is kept; nothing is stopped
    early. The two Q-learning copies take turns (a coin flip per batch, as in Xin et al.), so the
    served copy of an SQN or SAC model gets about half the gradient steps of a plain supervised model
    per pass. The supervised reference therefore trains for `epochs // 2` passes: the same number of
    gradient steps on the network that is served. In SAC mode the first `warmup_epochs` passes train
    as SQN, because the Q-values that weight the supervised loss mean nothing before they are fitted
    (Xin et al. warm up the same way)."""
    from dataclasses import replace as dc_replace

    from reco.rl import jobs
    from reco.rl import preset_eval as pe
    from reco.rl import rewards as rw

    chosen = {name: rw.PRESETS[name] for name in (presets or rw.PRESET_NAMES)}
    chosen.update(extra_presets or {})
    if diversity_floor is not None and "constrained" in chosen:
        chosen["constrained"] = dc_replace(chosen["constrained"], diversity_floor=diversity_floor)
    full, (train, val, test) = r2_logs(world, variant, seed, n_sessions, k, m, horizon)
    data, stats = r2_data(world, train, val, chosen)
    params = {"mode": mode, "arch": arch, "epochs": epochs}
    if mode == "sac":
        params["warmup_steps"] = warmup_epochs * int(np.ceil(len(train) / 256))
    fits: list[dict[str, Any]] = []
    for name, preset in chosen.items():
        spec: dict[str, Any] = {
            "label": name,
            "params": params,
            "reward": f"r_{name}",
            "seed": seed,
            "validate": True,
        }
        if preset.constrained:
            spec.update(bonus="switch", dual={"floor": preset.diversity_floor, "step": 5.0})
        fits.append(spec)
    if with_baseline:
        first = next(iter(chosen))
        fits.append(
            {
                "label": "supervised",
                "params": {"mode": "supervised", "arch": arch, "epochs": max(1, epochs // 2)},
                "reward": f"r_{first}",
                "seed": seed,
                "validate": True,
            }
        )
    fitted = jobs.fit_models(world.n_items, data, fits, isolate=isolate, device=device)

    env = make_env(world, variant, n_users=4000, slate_size=k, n_candidates=m, horizon=horizon)
    eval_seed = seed * 1000 + 77
    out: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "mode": mode,
        "arch": arch,
        "log": {
            "sessions": int(full.n_sessions),
            "requests": int(full.n_requests),
            "clicks": len(full),
            "carts": int(full.cart.sum()),
            "purchases": int(full.purchase.sum()),
            "train_clicks": len(train),
            "test_clicks": len(test),
            "test_purchases": int(test.purchase.sum()),
            **stats,
        },
        "policies": {},
    }
    lists: dict[str, np.ndarray] = {}
    for name, fit in fitted.items():
        row, lists[name] = _r2_metrics(fit.model, name, world, test, env, n_eval, eval_seed, k)
        rep = fit.report
        row["training"] = {
            "epochs": rep["epochs_run"],
            "seconds": rep["seconds"],
            "parity_max_abs_diff": rep["parity_max_abs_diff"],
            "worker_restarts": rep.get("worker_restarts", 0),
            "val_ndcg10": [h.get("val") for h in rep["history"]],
            "final_lambda": rep.get("final_lambda"),
            "constraint": [h.get("constraint") for h in rep["history"]]
            if rep.get("final_lambda") is not None
            else None,
            "lambda": [h.get("lam") for h in rep["history"]] if rep.get("final_lambda") is not None else None,
        }
        if fit.q_model is not None:  # what ranking by the Q-head instead would look like
            q_lists = pe.top_lists(pe.serving_score_fn(fit.q_model), test.state[:R2_LIST_STATES])
            row["q_head"] = {
                "lists": pe.list_metrics(q_lists, world.public),
                "overlap_with_policy_head": pe.list_overlap(q_lists, lists[name]),
            }
        out["policies"][name] = row
    reference = "supervised" if "supervised" in lists else next(iter(lists))
    for name in lists:
        out["policies"][name]["overlap"] = {
            other: pe.list_overlap(lists[name], lists[other]) for other in lists
        }
        out["policies"][name]["overlap_with_reference"] = {
            "value": out["policies"][name]["overlap"][reference]
        }
    items = world.public
    out["policies"]["logging"] = _sim_only(
        SlatePolicy(category_scorer(items), LOGGING, k), world, env, n_eval, eval_seed
    )
    out["policies"]["category"] = _sim_only(
        SlatePolicy(category_scorer(items), SERVING, k), world, env, n_eval, eval_seed
    )
    out["policies"]["popular"] = _sim_only(
        SlatePolicy(popularity_scorer(items), SERVING, k), world, env, n_eval, eval_seed
    )
    if keep_models:
        out["_models"] = {name: fit.model for name, fit in fitted.items()}
    return out


r2_run.uses_trainer = True  # type: ignore[attr-defined]


def r2_study(
    world: World,
    variants: tuple[str, ...] = tuple(VARIANTS),
    seeds: tuple[int, ...] = (0, 1, 2),
    out_dir: Path | None = None,
    save: bool = True,
    name: str = "r2_presets",
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    study = _study(
        name,
        r2_run,
        world,
        variants,
        seeds,
        (*R2_KEYS, "overlap_with_reference"),
        checkpoint=_checkpoint(out_dir, resume),
        **kw,
    )
    finish_r2(study)
    if save:
        save_result(name, study, out_dir)
    return study


def finish_r2(study: dict[str, Any]) -> dict[str, Any]:
    from reco.rl.rewards import PRESET_NAMES

    reference = study["variants"][0]
    presets = tuple(p for p in study["summary"][reference] if p in PRESET_NAMES or p == "supervised")
    study["flips"] = {
        key: rank_flips(study, key, presets, reference)
        for key in ("sim_clicks", "sim_purchases", "sim_revenue", "price", "coverage")
    }
    return study


def r2_ratio_sweep(
    world: World,
    seeds: tuple[int, ...] = (0, 1, 2),
    ratios: tuple[float, ...] | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    """The conversion preset with the purchase : click reward ratio swept (Xin et al. sweep the same ratio)."""
    from reco.rl import rewards as rw

    ratios = ratios or rw.RATIO_SWEEP
    extra = {f"ratio_{r:g}": rw.conversion(r) for r in ratios}
    study = _study(
        "r2_ratio",
        r2_run,
        world,
        ("base",),
        seeds,
        R2_KEYS,
        presets=("engagement",),
        extra_presets=extra,
        with_baseline=False,
        checkpoint=_checkpoint(out_dir, resume),
        **kw,
    )
    study["ratios"] = list(ratios)
    if save:
        save_result("r2_ratio", study, out_dir)
    return study


def r2_modes(
    world: World,
    seeds: tuple[int, ...] = (0, 1, 2),
    presets: tuple[str, ...] = ("engagement", "conversion", "revenue", "discovery"),
    out_dir: Path | None = None,
    save: bool = True,
    resume: bool = False,
    **kw: Any,
) -> dict[str, Any]:
    """The same presets trained as SQN (the Q-loss only regularises) and as SAC (the Q-value weights
    the supervised loss), to see which of the two lets the reward change the lists at all."""
    parts = {}
    for mode in ("sqn", "sac"):
        parts[mode] = _study(
            f"r2_modes_{mode}",
            r2_run,
            world,
            ("base",),
            seeds,
            (*R2_KEYS, "overlap_with_reference"),
            mode=mode,
            presets=presets,
            checkpoint=_checkpoint(out_dir, resume),
            **kw,
        )
    study = {
        "name": "r2_modes",
        "simulated": True,
        "world": world_note(world),
        "seeds": list(seeds),
        "modes": {mode: part["summary"]["base"] for mode, part in parts.items()},
        "cells": {mode: part["cells"] for mode, part in parts.items()},
    }
    if save:
        save_result("r2_modes", study, out_dir)
    return study
