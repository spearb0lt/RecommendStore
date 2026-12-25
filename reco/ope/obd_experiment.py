"""Off-policy evaluation on the Open Bandit Dataset sample (real logged bandit feedback, not simulated).

The dataset has two logs per campaign, collected in the same week: one by a uniformly random policy
and one by Bernoulli Thompson sampling. That gives a check no simulator can: estimate the value of
one policy from the other policy's log, and compare with the click rate that policy actually got.

What is run, per campaign
1. The Thompson policy's value from the random log (replay, IPS, SNIPS, clipped IPS, direct method,
   doubly robust, Switch-DR, MIPS), against the click rate of the Thompson log.
2. The random policy's value from the Thompson log (IPS, SNIPS, clipped IPS, doubly robust with the
   logged propensities), against the click rate of the random log.
3. B1 policies on the random log: epsilon-greedy and softmax over a click-rate ranker fitted on the
   first half of the week and evaluated on the second half, and Bernoulli Thompson sampling learned
   online by replay (Li et al., WSDM 2011).
4. A B2-style linear policy on the context features, fitted on the first half and evaluated on the
   second half.

Two things the sample forces, both stated in the output:
- The Thompson policy changed during the week (the logged propensity of one item in one position
  ranges over two orders of magnitude). The target of step 1 is therefore the week's average policy,
  whose action distribution per position is estimated by the action frequencies of the Thompson log.
- Each log has 10,000 rows and about 40 to 70 clicks. Every interval is wide, and no ranking of
  policies should be read from these numbers. The full dataset is not downloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np

from reco.bandits.arms import (
    BernoulliTS,
    epsilon_greedy_config,
    ranker_distribution,
    replay_evaluate,
    softmax_config,
)
from reco.data.benchmarks import obd
from reco.ope import estimators as est
from reco.ope.reward_model import fit_ridge, fold_ids

CI = {"ci": "bootstrap", "n_boot": 500}


def position_action_frequencies(log: obd.ObdLog) -> np.ndarray:
    """Share of each action per position, [positions, actions]: the log's average policy."""
    counts = np.zeros((log.len_list, log.n_actions))
    np.add.at(counts, (log.position, log.action), 1.0)
    return counts / np.maximum(counts.sum(axis=1, keepdims=True), 1.0)


def shrunk_ctr(log: obd.ObdLog, rows: np.ndarray, prior: float = 200.0) -> np.ndarray:
    """Click rate per (position, action) from `rows`, shrunk towards their overall rate, [positions, actions]."""
    clicks = np.zeros((log.len_list, log.n_actions))
    shown = np.zeros_like(clicks)
    np.add.at(clicks, (log.position[rows], log.action[rows]), log.reward[rows])
    np.add.at(shown, (log.position[rows], log.action[rows]), 1.0)
    base = float(log.reward[rows].mean()) if len(rows) else 0.0
    return (clicks + prior * base) / (shown + prior)


def crossfit_ctr(log: obd.ObdLog, n_folds: int = 2, seed: int = 0) -> np.ndarray:
    """Context-free reward model q(position, action) for every row and action, [n, actions]; the
    model of a row is fitted on the other folds."""
    folds = fold_ids(len(log), n_folds, seed)
    q = np.empty((len(log), log.n_actions))
    for f in range(n_folds):
        test = folds == f
        q[test] = shrunk_ctr(log, np.flatnonzero(~test))[log.position[test]]
    return q


def _row(policy: str, source: str, e: est.Estimate, truth: float | None = None) -> dict[str, Any]:
    return {
        "policy": policy,
        "log": source,
        "estimator": e.name,
        "value": e.value,
        "ci_low": e.ci_low,
        "ci_high": e.ci_high,
        "ess": e.ess,
        "max_weight": e.diagnostics.get("max_weight"),
        "share_clipped": e.diagnostics.get("share_clipped"),
        "n": e.n,
        "truth": truth,
        "covers_truth": None if truth is None else bool(e.covers(truth)),
    }


def evaluate_distribution(
    log: obd.ObdLog, pi_target: np.ndarray, q: np.ndarray, seed: int = 0, clip: float = 20.0
) -> list[est.Estimate]:
    """All one-action estimators for a target with known action distribution [n, actions], on a log
    of the uniformly random policy."""
    rows = np.arange(len(log))
    pi_log = np.full_like(pi_target, 1.0 / log.n_actions)
    p_t, p_l = pi_target[rows, log.action], log.pscore
    q_target = (pi_target * q).sum(axis=1)
    kw = {**CI, "seed": seed}
    return [
        est.replay(log.reward, p_t, **kw),
        est.ips(log.reward, p_t, p_l, **kw),
        est.snips(log.reward, p_t, p_l, **kw),
        est.clipped_ips(log.reward, p_t, p_l, clip, **kw),
        est.direct_method(q_target, **kw),
        est.doubly_robust(log.reward, p_t, p_l, q[rows, log.action], q_target, **kw),
        est.switch_dr(log.reward, log.action, pi_target, pi_log, q, clip, **kw),
        est.mips(log.reward, log.action, pi_target, pi_log, log.item_features[:, 1].astype(np.int64), **kw),
    ]


def linear_features(log: obd.ObdLog) -> np.ndarray:
    """Features of every (row, action), [n, actions, 5]: bias, the row's affinity to the action, the
    action's numeric item feature, and two position indicators."""
    n, a = len(log), log.n_actions
    feats = np.zeros((n, a, 5))
    feats[:, :, 0] = 1.0
    feats[:, :, 1] = log.affinity
    feats[:, :, 2] = log.item_features[None, :, 0]
    feats[:, :, 3] = (log.position == 1)[:, None]
    feats[:, :, 4] = (log.position == 2)[:, None]
    return feats


def run_campaign(campaign: str, root: Path | None = None, seed: int = 0) -> dict[str, Any]:
    random_log = obd.load("random", campaign, root).sorted_by_time()
    bts_log = obd.load("bts", campaign, root).sorted_by_time()
    kw = {**CI, "seed": seed}
    truth_bts = est.logged_mean(bts_log.reward, **kw)
    truth_random = est.logged_mean(random_log.reward, **kw)
    # 1. the Thompson policy (its average over the week) from the random log
    pi_bts = position_action_frequencies(bts_log)
    q_random = crossfit_ctr(random_log, seed=seed)
    rows: list[dict[str, Any]] = [
        _row("Bernoulli TS (logged, week average)", "random", e, truth_bts.value)
        for e in evaluate_distribution(random_log, pi_bts[random_log.position], q_random, seed)
    ]

    # 2. the random policy from the Thompson log, with the logged propensities
    q_bts = crossfit_ctr(bts_log, seed=seed)
    p_uniform = np.full(len(bts_log), 1.0 / bts_log.n_actions)
    idx = np.arange(len(bts_log))
    reverse = (
        est.ips(bts_log.reward, p_uniform, bts_log.pscore, **kw),
        est.snips(bts_log.reward, p_uniform, bts_log.pscore, **kw),
        est.clipped_ips(bts_log.reward, p_uniform, bts_log.pscore, 20.0, **kw),
        est.doubly_robust(
            bts_log.reward, p_uniform, bts_log.pscore, q_bts[idx, bts_log.action], q_bts.mean(axis=1), **kw
        ),
    )
    rows.extend(_row("Uniform random (logged)", "bts", e, truth_random.value) for e in reverse)

    # 3 and 4. new policies, fitted on the first half of the random log, evaluated on the second half
    half = len(random_log) // 2
    train, test = np.arange(half), np.arange(half, len(random_log))
    held = random_log.take(test)
    q_held = crossfit_ctr(held, seed=seed)
    item_ctr = shrunk_ctr(random_log, train).mean(axis=0)
    for label, cfg in (
        ("epsilon-greedy(0.1) over a click-rate ranker (B1)", epsilon_greedy_config(0.1)),
        ("softmax(3) over a click-rate ranker (B1)", softmax_config(3.0)),
    ):
        pi = np.broadcast_to(ranker_distribution(item_ctr, cfg), (len(held), held.n_actions)).copy()
        rows.extend(
            _row(label, "random, second half", e) for e in evaluate_distribution(held, pi, q_held, seed)[:6]
        )

    feats = linear_features(random_log)
    coef = fit_ridge(feats[train, random_log.action[train]], random_log.reward[train], l2=10.0)
    scores = feats[test] @ coef
    eps = 0.1
    pi_lin = np.full(scores.shape, eps / held.n_actions)
    pi_lin[np.arange(len(held)), scores.argmax(axis=1)] += 1.0 - eps
    rows.extend(
        _row("epsilon-greedy(0.1) on a linear model of the context (B2)", "random, second half", e)
        for e in evaluate_distribution(held, pi_lin, q_held, seed)[:6]
    )

    replayed = replay_evaluate(
        BernoulliTS(random_log.n_actions), random_log.action, random_log.reward, np.random.default_rng(seed)
    )
    return {
        "campaign": campaign,
        "simulated": False,
        "n_actions": random_log.n_actions,
        "rows_random": len(random_log),
        "rows_bts": len(bts_log),
        "clicks_random": int(random_log.reward.sum()),
        "clicks_bts": int(bts_log.reward.sum()),
        "on_policy": {"random": truth_random.to_json(), "bts": truth_bts.to_json()},
        "bts_actions_never_logged": int((pi_bts == 0).sum()),
        "bts_pscore_range": [float(bts_log.pscore.min()), float(bts_log.pscore.max())],
        "estimates": rows,
        "bernoulli_ts_replay": replayed,
    }


def run(
    root: Path | None = None, campaigns: tuple[str, ...] = obd.CAMPAIGNS, seed: int = 0
) -> dict[str, Any]:
    """Run every campaign whose files are present. Returns {"status": "not run"} when none are."""
    root = Path(root or obd.OBD_DIR)
    present = [c for c in campaigns if (root / "random" / c / f"{c}.csv").is_file()]
    if not present:
        return {"status": "not run", "reason": f"no Open Bandit Dataset files under {root}", "campaigns": []}
    return {
        "status": "ran",
        "source": obd.REPO_URL + "/tree/master/obd",
        "campaigns": [run_campaign(c, root, seed) for c in present],
    }
