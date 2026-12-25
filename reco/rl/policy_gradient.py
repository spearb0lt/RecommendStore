"""R1: off-policy policy gradient for a softmax policy over the candidate pool. NumPy only.

The policy is pi_theta(a | x) = softmax_a(theta . phi(x, a)) over the M candidates of a request, with
phi the observable pool features (`reco.sim.policies.pool_features` plus the standardised log price).
It is inductive over the history: phi is computed from the recent items and catalog attributes.

Logged data: one action per request, a_i ~ beta(. | x_i), with the exact propensity beta_i that the
exploration layer logged, and a reward r_i. Write w_i = pi_theta(a_i | x_i) / beta_i.

    ips     g = (1/n) sum_i w_i r_i grad log pi_theta(a_i | x_i)
            The gradient of the IPS value estimate (1/n) sum w_i r_i. Unbiased for the gradient of the
            true value V(theta) = E_x sum_a pi_theta(a | x) r(x, a). This is eq. 4 of Chen et al. (WSDM
            2019, arXiv 1812.02353) for one-step episodes, where their first-order approximation is exact.
    snips   g = sum_i w_i (r_i - V_sn) grad log pi_theta(a_i | x_i) / sum_i w_i,  V_sn = sum w r / sum w
            The gradient of the self-normalised estimate (Swaminathan and Joachims, NeurIPS 2015).
    dr      g = (1/n) sum_i [ w_i (r_i - q(x_i, a_i)) grad log pi_theta(a_i | x_i)
                              + sum_a pi_theta(a | x_i) q(x_i, a) grad log pi_theta(a | x_i) ]
            The gradient of the doubly robust estimate (Dudik, Langford, Li, ICML 2011, eq. 1). Unbiased
            for any reward model q that does not depend on the rows it corrects.
    topk    g = (1/n) sum_i w_i lambda_K(x_i, a_i) r_i grad log pi_theta(a_i | x_i),
            lambda_K = K (1 - pi_theta(a | x))^(K - 1)
            Chen et al. 2019, eq. 7 and 8. The policy fills a slate by drawing K items independently
            from pi_theta and removing duplicates, so item a is shown with probability
            alpha_theta(a | x) = 1 - (1 - pi_theta(a | x))^K, and lambda_K = d alpha / d pi. Under the
            paper's assumption (the reward of an item does not depend on the rest of the slate) g is
            unbiased for the gradient of V_K(theta) = E_x sum_a alpha_theta(a | x) r(x, a).

Variance control as in Chen et al., section 4.4: weights are capped at `clip` (their production cap
is e^3). A capped weight is treated as a constant, so the capped estimators are biased.

In the simulator the paper's assumption does not hold exactly: attention falls with position, so an
item is worth less lower in the slate. The Top-K policy is therefore judged by its true simulator
value when it serves K items, not by V_K.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from reco.sim.policies import FEATURE_NAMES, Decision, Scorer, pool_features
from reco.sim.world import PublicItems

PG_FEATURES = (*FEATURE_NAMES, "log_price")
METHODS = ("ips", "snips", "dr", "topk")
CHEN_CAP = float(np.exp(3.0))  # the weight cap of Chen et al. 2019, section 4.4


def policy_features(obs: dict[str, Any], items: PublicItems) -> np.ndarray:
    """phi(x, a) for every candidate of every request, [B, M, len(PG_FEATURES)]."""
    base = pool_features(obs, items)
    log_price = np.log(np.maximum(items.price.astype(np.float64), 0.01))
    z = (log_price - log_price.mean()) / max(float(log_price.std()), 1e-9)
    cand = np.asarray(obs["candidates"], dtype=np.int64)
    return np.concatenate([base, z[cand][:, :, None]], axis=2)


def softmax_probs(feats: np.ndarray, w: np.ndarray) -> np.ndarray:
    """pi_theta(. | x) for every row, [n, M]."""
    z = np.asarray(feats, dtype=np.float64) @ np.asarray(w, dtype=np.float64)
    z = z - z.max(axis=1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=1, keepdims=True)


def grad_log_pi(feats: np.ndarray, probs: np.ndarray, action: np.ndarray) -> np.ndarray:
    """grad_theta log pi_theta(a_i | x_i) = phi(x_i, a_i) - sum_a pi_theta(a | x_i) phi(x_i, a), [n, F]."""
    rows = np.arange(len(action))
    return feats[rows, action] - np.einsum("nm,nmf->nf", probs, feats)


def inclusion_probability(pi: np.ndarray, k: int) -> np.ndarray:
    """alpha = 1 - (1 - pi)^K: the chance an item is among K independent draws (Chen et al., section 4.3)."""
    return 1.0 - np.power(1.0 - np.asarray(pi, dtype=np.float64), k)


def lambda_k(pi: np.ndarray, k: int) -> np.ndarray:
    """lambda_K = d alpha / d pi = K (1 - pi)^(K - 1) (Chen et al., eq. 8). lambda_1 = 1."""
    return k * np.power(1.0 - np.asarray(pi, dtype=np.float64), k - 1)


def _ess(w: np.ndarray) -> float:
    s2 = float((w * w).sum())
    return float(w.sum() ** 2 / s2) if s2 > 0 else 0.0


# --------------------------------------------------------------------------------------
# objectives and their gradients
# --------------------------------------------------------------------------------------


def objective(
    w: np.ndarray,
    feats: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    p_log: np.ndarray,
    method: str = "ips",
    k: int = 1,
    q: np.ndarray | None = None,
) -> float:
    """The value estimate whose gradient `gradient` returns (uncapped weights)."""
    probs = softmax_probs(feats, w)
    rows = np.arange(len(action))
    pi_a = probs[rows, action]
    if method == "ips":
        return float(np.mean(pi_a / p_log * reward))
    if method == "snips":
        omega = pi_a / p_log
        return float((omega * reward).sum() / omega.sum())
    if method == "dr":
        assert q is not None, "the doubly robust gradient needs a reward model"
        return float(np.mean(pi_a / p_log * (reward - q[rows, action]) + (probs * q).sum(axis=1)))
    if method == "topk":
        return float(np.mean(inclusion_probability(pi_a, k) / p_log * reward))
    raise ValueError(f"unknown method {method!r}; choose from {METHODS}")


def gradient(
    w: np.ndarray,
    feats: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    p_log: np.ndarray,
    method: str = "ips",
    k: int = 1,
    q: np.ndarray | None = None,
    clip: float | None = None,
) -> tuple[np.ndarray, dict[str, float]]:
    """The off-policy gradient estimate and diagnostics of the importance weights."""
    feats = np.asarray(feats, dtype=np.float64)
    action = np.asarray(action, dtype=np.int64)
    reward = np.asarray(reward, dtype=np.float64)
    n = len(action)
    rows = np.arange(n)
    probs = softmax_probs(feats, w)
    pi_a = probs[rows, action]
    raw = pi_a / np.asarray(p_log, dtype=np.float64)
    omega = raw if clip is None else np.minimum(raw, clip)
    glp = grad_log_pi(feats, probs, action)
    if method == "ips":
        g = (omega * reward) @ glp / n
    elif method == "snips":
        value = float((omega * reward).sum() / omega.sum())
        g = (omega * (reward - value)) @ glp / omega.sum()
    elif method == "dr":
        assert q is not None, "the doubly robust gradient needs a reward model"
        q = np.asarray(q, dtype=np.float64)
        mean_feat = np.einsum("nm,nmf->nf", probs, feats)
        model = np.einsum("nm,nmf->nf", probs * q, feats) - (probs * q).sum(axis=1)[:, None] * mean_feat
        g = ((omega * (reward - q[rows, action])) @ glp + model.sum(axis=0)) / n
    elif method == "topk":
        g = (omega * lambda_k(pi_a, k) * reward) @ glp / n
    else:
        raise ValueError(f"unknown method {method!r}; choose from {METHODS}")
    diag = {
        "ess": _ess(omega),
        "ess_share": _ess(omega) / max(n, 1),
        "max_weight": float(raw.max()),
        "mean_weight": float(raw.mean()),
        "share_clipped": 0.0 if clip is None else float((raw > clip).mean()),
    }
    return g, diag


def exact_value(w: np.ndarray, feats: np.ndarray, true_reward: np.ndarray, k: int = 1) -> float:
    """V_K(theta) = mean_x sum_a alpha_theta(a | x) r(x, a) on enumerated contexts; K = 1 is V(theta)."""
    probs = softmax_probs(feats, w)
    return float((inclusion_probability(probs, k) * true_reward).sum(axis=1).mean())


def exact_gradient(w: np.ndarray, feats: np.ndarray, true_reward: np.ndarray, k: int = 1) -> np.ndarray:
    """grad_theta V_K(theta) in closed form: mean_x sum_a lambda_K pi r (phi_a - mean phi)."""
    feats = np.asarray(feats, dtype=np.float64)
    probs = softmax_probs(feats, w)
    weight = lambda_k(probs, k) * probs * true_reward
    mean_feat = np.einsum("nm,nmf->nf", probs, feats)
    g = np.einsum("nm,nmf->nf", weight, feats) - weight.sum(axis=1)[:, None] * mean_feat
    return g.mean(axis=0)


# --------------------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PGConfig:
    method: str = "ips"
    k: int = 1  # slate size the Top-K correction assumes; ignored by the other methods
    steps: int = 400
    lr: float = 0.05
    l2: float = 1e-3  # weight decay on theta; also what keeps the policy from becoming deterministic
    clip: float | None = CHEN_CAP
    batch: int | None = None  # None = full batch
    seed: int = 0


@dataclass
class PGResult:
    w: np.ndarray
    cfg: PGConfig
    history: list[dict[str, float]] = field(default_factory=list)

    def to_json(self) -> dict[str, Any]:
        return {
            "method": self.cfg.method,
            "k": self.cfg.k,
            "weights": dict(zip(PG_FEATURES, (round(float(x), 4) for x in self.w), strict=False)),
            "final": self.history[-1] if self.history else {},
        }


def train(
    feats: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    p_log: np.ndarray,
    cfg: PGConfig | None = None,
    q: np.ndarray | None = None,
    w0: np.ndarray | None = None,
) -> PGResult:
    """Gradient ascent (Adam) on the chosen off-policy objective."""
    cfg = cfg or PGConfig()
    if cfg.method not in METHODS:
        raise ValueError(f"unknown method {cfg.method!r}; choose from {METHODS}")
    rng = np.random.default_rng(cfg.seed)
    n, _, f = feats.shape
    w = np.zeros(f) if w0 is None else np.asarray(w0, dtype=np.float64).copy()
    m1, m2 = np.zeros(f), np.zeros(f)
    history: list[dict[str, float]] = []
    every = max(cfg.steps // 20, 1)
    for step in range(1, cfg.steps + 1):
        idx = slice(None) if cfg.batch is None or cfg.batch >= n else rng.integers(0, n, cfg.batch)
        g, diag = gradient(
            w,
            feats[idx],
            action[idx],
            reward[idx],
            p_log[idx],
            cfg.method,
            cfg.k,
            None if q is None else q[idx],
            cfg.clip,
        )
        g = g - cfg.l2 * w
        m1 = 0.9 * m1 + 0.1 * g
        m2 = 0.999 * m2 + 0.001 * g * g
        w = w + cfg.lr * (m1 / (1 - 0.9**step)) / (np.sqrt(m2 / (1 - 0.999**step)) + 1e-8)
        if step % every == 0 or step == cfg.steps:
            history.append(
                {
                    "step": step,
                    "objective": objective(w, feats, action, reward, p_log, cfg.method, cfg.k, q),
                    "ess_share": diag["ess_share"],
                    "max_weight": diag["max_weight"],
                }
            )
    return PGResult(w=w, cfg=cfg, history=history)


# --------------------------------------------------------------------------------------
# the learned policy in the simulator
# --------------------------------------------------------------------------------------


class LearnedScorer(Scorer):
    """The learned theta as a scorer over the pool, so the policy can be served through the
    exploration layer like any other (`reco.sim.policies.SlatePolicy`). Trained on SIMULATED logs."""

    simulated = True

    def __init__(self, items: PublicItems, w: np.ndarray, name: str = "pg") -> None:
        self.items = items
        self.w = np.asarray(w, dtype=np.float64)
        self.name = name

    def score(self, obs: dict[str, Any]) -> np.ndarray:
        return policy_features(obs, self.items) @ self.w


def sample_plackett_luce(
    probs: np.ndarray, k: int, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Draw K items without replacement, each time in proportion to pi among those left.

    Returns (order [n, K] into the pool, conditional propensity of each choice [n, K]).
    """
    probs = np.asarray(probs, dtype=np.float64)
    n, m = probs.shape
    k = min(k, m)
    alive = np.ones((n, m), dtype=bool)
    order = np.empty((n, k), dtype=np.int64)
    prop = np.empty((n, k), dtype=np.float64)
    rows = np.arange(n)
    for j in range(k):
        p = np.where(alive, probs, 0.0)
        p = p / p.sum(axis=1, keepdims=True)
        cdf = np.cumsum(p, axis=1)
        u = (1.0 - rng.random(n)) * cdf[:, -1]
        choice = np.minimum((cdf < u[:, None]).sum(axis=1), m - 1)
        order[:, j] = choice
        prop[:, j] = p[rows, choice]
        alive[rows, choice] = False
    return order, prop


def plackett_luce_propensities(probs: np.ndarray, order: np.ndarray) -> np.ndarray:
    """Conditional probability of each logged choice under sampling without replacement from pi."""
    probs = np.asarray(probs, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    rows = np.arange(len(order))
    chosen = probs[rows[:, None], order]
    used = np.concatenate([np.zeros((len(order), 1)), np.cumsum(chosen, axis=1)[:, :-1]], axis=1)
    return chosen / np.maximum(1.0 - used, 1e-300)


@dataclass
class SoftmaxSlatePolicy:
    """The softmax policy acting on its own: K items drawn without replacement from pi_theta.

    This is the stochastic policy the gradient was derived for. It is never deterministic as long as
    theta is finite, and it reports the exact conditional propensity of every position.
    """

    items: PublicItems
    w: np.ndarray
    k: int = 1
    name: str = "pg"
    simulated: bool = True

    def probs(self, obs: dict[str, Any]) -> np.ndarray:
        return softmax_probs(policy_features(obs, self.items), self.w)

    def act(self, obs: dict[str, Any], rng: np.random.Generator) -> Decision:
        probs = self.probs(obs)
        order, prop = sample_plackett_luce(probs, self.k, rng)
        items = np.take_along_axis(np.asarray(obs["candidates"], dtype=np.int64), order, axis=1)
        return Decision(order, items, prop, np.log(np.maximum(probs, 1e-300)))


def true_single_slot_value(
    env: Any, policy: SoftmaxSlatePolicy, n: int, seed: int = 0
) -> tuple[float, float]:
    """True value of a one-slot softmax policy: mean_x sum_a pi(a | x) r(x, a), with r the exact
    expected reward from the behaviour model. Sampling error is over shoppers only."""
    values: list[np.ndarray] = []
    done = 0
    first = True
    while done < n:
        obs = env.reset(seed=seed if first else None)
        first = False
        values.append((policy.probs(obs) * env.true_single_item_reward()).sum(axis=1))
        done += len(values[-1])
    v = np.concatenate(values)[:n]
    return float(v.mean()), float(v.std(ddof=1) / np.sqrt(len(v)))
