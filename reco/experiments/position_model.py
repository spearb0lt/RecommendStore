"""A learned position-bias model: the examination curve from ordinary clicks, without interventions.

`reco.experiments.position_bias` measures the curve by swapping tiles on a share of the traffic. This
module fits the same position-based model

    P(click on item d at position k) = theta_k * gamma_d

to the impressions that were NOT touched, by expectation-maximisation. Wang, Golbandi, Bendersky,
Metzler and Najork (WSDM 2018, section 4.3) give both algorithms implemented here. With hidden
variables E (the position was examined) and R (the item is relevant), the expectation step is their
equation 1,

    P(E=1 | no click) = theta_k (1 - gamma) / (1 - theta_k gamma)
    P(R=1 | no click) = (1 - theta_k) gamma / (1 - theta_k gamma)

both being 1 after a click, and the maximisation step (equation 2) sets theta_k to the mean of
P(E=1) over the impressions at position k.

    em_identifiers   the standard EM: gamma is one number per key (here per item), the mean of P(R=1)
                     over that key's impressions.
    regression_em    their Algorithm 1: gamma = sigmoid(F(x)) for a feature vector x. Each round
                     draws a binary label from P(R=1) for every impression and adds gradient-boosted
                     trees to F on those labels (depth 3, shrinkage 0.2, as in the paper; LightGBM).

Only the product theta * gamma is identified. Both fits fix theta_1 = 1 (a non-click at the first
position then means "examined and not relevant"), which leaves gamma the most room below 1; with a
free scale the EM drifts along the ridge and a gamma that should exceed 1 saturates instead. Curves
are therefore relative to position 1, like the intervention's.

When each is right. The model can separate position from relevance only if position and relevance
are independent given what gamma is allowed to depend on. With one gamma per item that fails for a
personalised ranker: it shows an item higher to the shoppers who like it more. With features it
holds when the features are what the logging policy ranked by, because position then depends on the
item only through them. The paper notes the weaker form of this (standard EM "requires that a
document for a query appears in multiple positions", and regression "as long as similar feature
vectors appear in different positions"); the statement about the logging policy's own inputs is
this project's reading and is checked on simulated logs in `reco.experiments.demo`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

EPS = 1e-9


@dataclass
class PositionFit:
    theta: np.ndarray  # [k] examination relative to position 1 (theta[0] is fixed at 1)
    iterations: int
    log_likelihood: float  # mean log-likelihood of a click / no click per impression row
    trace: list[float] = field(default_factory=list)  # largest change of the relative curve per round
    converged: bool = False

    @property
    def relative(self) -> np.ndarray:
        return self.theta

    def to_json(self) -> dict[str, Any]:
        return {
            "relative": [float(x) for x in self.relative],
            "iterations": self.iterations,
            "log_likelihood": self.log_likelihood,
            "converged": self.converged,
        }


def _posteriors(clicked: np.ndarray, theta: np.ndarray, gamma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Equation 1 of Wang et al.: P(E=1 | c) and P(R=1 | c) for rows with click indicator `clicked`."""
    miss = np.maximum(1.0 - theta * gamma, EPS)
    examined = np.where(clicked, 1.0, theta * (1.0 - gamma) / miss)
    relevant = np.where(clicked, 1.0, (1.0 - theta) * gamma / miss)
    return examined, relevant


def _mean_log_likelihood(clicks: np.ndarray, shown: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, EPS, 1.0 - EPS)
    return float((clicks * np.log(p) + (shown - clicks) * np.log1p(-p)).sum() / shown.sum())


def _start(n_positions: int) -> np.ndarray:
    theta = np.full(n_positions, 0.5)
    theta[0] = 1.0
    return theta


def naive_curve(clicks: np.ndarray) -> np.ndarray:
    """Click rate by position relative to position 1, from [n, k] clicks. Confounded with relevance:
    it is the curve a learned model has to improve on."""
    rate = np.asarray(clicks, dtype=np.float64).mean(axis=0)
    return rate / rate[0]


def count_table(
    keys: np.ndarray, positions: np.ndarray, clicks: np.ndarray, n_keys: int, n_positions: int
) -> tuple[np.ndarray, np.ndarray]:
    """Impressions and clicks per (key, position): all that the standard EM needs."""
    flat = (
        np.asarray(keys, dtype=np.int64).ravel() * n_positions + np.asarray(positions, dtype=np.int64).ravel()
    )
    size = n_keys * n_positions
    shown = np.bincount(flat, minlength=size).reshape(n_keys, n_positions).astype(np.float64)
    clicked = np.bincount(flat, weights=np.asarray(clicks, dtype=np.float64).ravel(), minlength=size)
    return shown, clicked.reshape(n_keys, n_positions)


def em_identifiers(
    shown: np.ndarray, clicked: np.ndarray, max_iter: int = 2000, tol: float = 1e-6
) -> PositionFit:
    """The standard EM on a [keys, positions] table of impressions and clicks.

    Within a cell every clicked impression has the same posterior and so has every unclicked one,
    which is why the table is enough. Stops when the relative curve moves by less than `tol`.
    """
    shown = np.asarray(shown, dtype=np.float64)
    clicked = np.asarray(clicked, dtype=np.float64)
    n_keys, n_pos = shown.shape
    missed = shown - clicked
    per_pos, per_key = shown.sum(axis=0), shown.sum(axis=1)
    if (per_pos <= 0).any():
        raise ValueError("every position needs at least one impression")
    theta = _start(n_pos)
    gamma = np.full(n_keys, 0.5)
    trace: list[float] = []
    converged = False
    for _ in range(max_iter):
        t, g = theta[None, :], gamma[:, None]
        miss = np.maximum(1.0 - t * g, EPS)
        examined = clicked + missed * t * (1.0 - g) / miss
        relevant = clicked + missed * (1.0 - t) * g / miss
        new_theta = examined.sum(axis=0) / per_pos
        new_theta[0] = 1.0
        gamma = np.where(per_key > 0, relevant.sum(axis=1) / np.maximum(per_key, 1.0), gamma)
        trace.append(float(np.abs(new_theta - theta).max()))
        theta = new_theta
        if trace[-1] < tol:
            converged = True
            break
    ll = _mean_log_likelihood(clicked, shown, theta[None, :] * gamma[:, None])
    return PositionFit(theta, len(trace), ll, trace, converged)


@dataclass
class RelevanceModel:
    """gamma(x) = sigmoid(F(x)), F being the sum of the trees added over the EM rounds."""

    boosters: list[Any]

    def raw(self, features: np.ndarray) -> np.ndarray:
        x = np.asarray(features, dtype=np.float32)
        out = np.zeros(len(x), dtype=np.float64)
        for b in self.boosters:
            out += b.predict(x, raw_score=True)
        return out

    def predict(self, features: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-self.raw(features)))


def regression_em(
    features: np.ndarray,
    positions: np.ndarray,
    clicks: np.ndarray,
    n_positions: int,
    rounds: int = 100,
    trees_per_round: int = 10,
    tol: float = 2e-4,
    patience: int = 3,
    seed: int = 0,
    threads: int = 2,
) -> tuple[PositionFit, RelevanceModel]:
    """Algorithm 1 of Wang et al. on impression rows: `features` [rows, f], `positions` [rows]
    (0-based) and `clicks` [rows].

    A round: posteriors from the current theta and gamma; a label drawn from P(R=1) for every row;
    `trees_per_round` trees added to F on those labels, starting from the current F ("a new
    iteration uses the GBDT trees from the previous iteration and refines them additively");
    theta from equation 2. The labels are redrawn every round, so the curve keeps a small jitter
    and never settles exactly: the loop stops when it has moved by less than `tol` for `patience`
    rounds in a row, or after `rounds`.

    It converges slowly, because the trees follow a target that moves with them. Measured on
    2.2 million simulated rows: 3 trees a round needed about 300 rounds to come within 0.002 of the
    true curve and 10 trees a round about 100; stopped after 20 rounds the tail of the curve was
    still 0.02 too low. Do not shorten `rounds` to save time without looking at `trace`.
    """
    import lightgbm as lgb

    x = np.ascontiguousarray(features, dtype=np.float32)
    pos = np.asarray(positions, dtype=np.int64)
    clicked = np.asarray(clicks, dtype=bool)
    if not (len(x) == len(pos) == len(clicked)):
        raise ValueError("features, positions and clicks must have one entry per impression row")
    per_pos = np.bincount(pos, minlength=n_positions).astype(np.float64)
    if (per_pos <= 0).any():
        raise ValueError("every position needs at least one impression")
    rng = np.random.default_rng(seed)
    params = {
        "objective": "binary",
        "max_depth": 3,
        "num_leaves": 8,
        "learning_rate": 0.2,
        "min_data_in_leaf": max(20, len(x) // 2000),
        "verbosity": -1,
        "num_threads": threads,
        "seed": seed,
        "deterministic": True,
        "force_row_wise": True,
    }
    data = lgb.Dataset(x, label=np.zeros(len(x), dtype=np.float32), free_raw_data=False)
    data.construct()
    raw = np.zeros(len(x), dtype=np.float64)  # F(x) = 0: gamma starts at one half
    theta = _start(n_positions)
    boosters: list[Any] = []
    trace: list[float] = []
    calm, converged = 0, False
    for _ in range(rounds):
        gamma = 1.0 / (1.0 + np.exp(-raw))
        examined, relevant = _posteriors(clicked, theta[pos], gamma)
        data.set_label((rng.random(len(x)) < relevant).astype(np.float32))
        data.set_init_score(raw)
        booster = lgb.train(params, data, num_boost_round=trees_per_round)
        boosters.append(booster)
        raw = raw + booster.predict(x, raw_score=True)
        new_theta = np.bincount(pos, weights=examined, minlength=n_positions) / per_pos
        new_theta[0] = 1.0
        trace.append(float(np.abs(new_theta - theta).max()))
        theta = new_theta
        calm = calm + 1 if trace[-1] < tol else 0
        if calm >= patience:
            converged = True
            break
    p = np.clip(theta[pos] / (1.0 + np.exp(-raw)), EPS, 1.0 - EPS)
    ll = float(np.where(clicked, np.log(p), np.log1p(-p)).mean())
    return PositionFit(theta, len(trace), ll, trace, converged), RelevanceModel(boosters)
