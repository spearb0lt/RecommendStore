"""Constrained batch policy learning from logged sessions. NumPy only. SIMULATED DATA in every study.

The problem. A policy earns a reward r per request and produces m other per-request signals g_i:

    maximise  J(pi) = E[ sum_t r_t ]    subject to    G_i(pi) = E[ sum_t g_i,t ] >= tau_i,   i = 1..m

A floor on a share ("at least rho of the requests of a session show a long-tail item") is the case
g_t = 1[the request has the property] - rho with tau = 0, because E[sum_t (1[..] - rho)] >= 0 says
that the expected number of such requests is at least rho times the expected length of the session.

The method is Le, Voloshin and Yue, "Batch Policy Learning under Constraints" (ICML 2019, PMLR
97:3703-3712, arXiv 1903.08738), Algorithm 2, written here for rewards instead of costs (their
c = -r, their g = -g, their tau = -tau):

    L(pi, lambda) = J(pi) + lambda . (G(pi) - tau)        lambda >= 0, ||lambda||_1 <= B
    lambda_1 = (B/(m+1), ..., B/(m+1)) in R^(m+1)         the last coordinate is slack: its constraint is 0 >= 0
    for t = 1, 2, ...
        pi_t     = best response to lambda_t: a policy learned for the reward r + lambda_t . g
        J_t, G_t = the value of pi_t for r and for every g_i, estimated from the log
        pi_bar   = the uniform mixture of pi_1..pi_t; J_bar, G_bar and lambda_bar are the running means
        upper    = L(best response to lambda_bar, lambda_bar)                         (their L_min, negated)
        lower    = min over lambda of L(pi_bar, lambda)
                 = J_bar + B * min(0, min_i (G_bar_i - tau_i))                        (their L_max, negated)
        stop and return pi_bar when upper - lower <= omega
        lambda_{t+1}[i] = B * lambda_t[i] * exp(-eta * z_t[i]) / sum_j lambda_t[j] * exp(-eta * z_t[j]),
                          z_t = (G_t - tau, 0)

With exact oracles `upper` is at least the value of the best feasible policy (weak duality: for a
feasible pi and lambda >= 0, L(pi, lambda) >= J(pi)), and `lower` is the mixture's value minus B
times its worst violation. So a gap of omega says: the mixture is within omega of the constrained
optimum, and its worst violation is at most (J_bar - J* + omega) / B.

The mixture is executed by drawing one of pi_1..pi_t per session (their section 3) and keeping it
for the whole session, so its value for any signal is the mean of the values of the pi_t.
`SessionMixture` does that. Mixing per request instead would be a different policy.

Where this differs from the paper (docs/rl.md, "Constrained policy learning", has the measurements):

* The sign in the multiplier update. Line 17 of their Algorithm 2 (line 16 in the arXiv version)
  prints exp(-eta z) with z = G_hat - tau in the cost form, which lowers the multiplier of a violated
  constraint. Their lambda-player maximises L (section 3.1) and the proof of Theorem 4.1 uses the
  regret bound of a maximiser, which needs exp(+eta z) there. In the reward form above that is
  exp(-eta z) with z = G - tau: the multiplier of a violated constraint (z < 0) grows.
  `GameConfig(as_printed=True)` runs the printed sign, for the test that shows the difference.
* Best response: discrete CQL on double DQN (`reco.rl.offline.fit_q`, alpha 0.1, the learner that
  worked from this kind of log in Stage 7), not fitted Q iteration. The policy keeps a uniform
  exploration floor (epsilon-greedy), like every policy here.
* Evaluation: one fitted-Q-evaluation network with one output per signal (`fqe_vector`), not one
  network per signal.
* `upper` needs one more best response and evaluation, so the gap is checked every `check_every`
  rounds instead of every round. This does not change the iterates.
* eta is chosen by hand. The value of Theorem 4.1, omega / (4 G_max^2 B), needs thousands of rounds
  for the sizes here, and a round costs two network fits.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reco.rl import offline as off
from reco.rl.qmodels import QPolicy
from reco.rl.sessions import SIGNALS, RolloutResult, Transitions, rollout

RESULT_NAME = "constrained"
SECTION_ID = "constrained"
SIGNAL_LABELS = {
    "tail": "long-tail items",
    "new_category": "categories new to the session",
    "click": "clicks",
    "purchase": "purchases",
}
SIGNAL_SHORT = {"tail": "Long-tail", "new_category": "New category"}  # table headers


# --------------------------------------------------------------------------------------
# The game
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class GameConfig:
    bound: float = 0.5  # B, the l1 bound on the multipliers: the most a unit of a constraint may cost
    eta: float = 1.0  # step size of the exponentiated-gradient update
    omega: float = 0.005  # stop when the primal-dual gap is at most this
    rounds: int = 20
    check_every: int = 5
    as_printed: bool = False  # the update with the sign printed in the paper; see the module docstring


@dataclass
class GameResult:
    thresholds: np.ndarray
    bound: float
    policies: list[Any] = field(default_factory=list)
    lambdas: list[np.ndarray] = field(default_factory=list)  # lambda_t, [m + 1] each
    objective: list[float] = field(default_factory=list)  # J_t as estimated by the evaluation oracle
    constraints: list[np.ndarray] = field(default_factory=list)  # G_t, [m] each
    details: list[dict[str, Any]] = field(default_factory=list)  # whatever else the oracle returned
    checks: list[dict[str, Any]] = field(default_factory=list)
    response: Any = None  # the best response to lambda_bar at the last check
    converged: bool = False

    @property
    def rounds(self) -> int:
        return len(self.policies)

    @property
    def mixture_objective(self) -> float:
        return float(np.mean(self.objective))

    @property
    def mixture_constraints(self) -> np.ndarray:
        return np.mean(self.constraints, axis=0)

    @property
    def lambda_bar(self) -> np.ndarray:
        return np.mean(self.lambdas, axis=0)

    def best_feasible(self) -> int | None:
        """The single iterate with the highest estimated objective among those whose estimated
        constraints all hold (the de-randomised policy of the paper's section 5.2), or None."""
        ok = [t for t, g in enumerate(self.constraints) if np.all(g >= self.thresholds)]
        return max(ok, key=lambda t: self.objective[t]) if ok else None


Evaluation = tuple[float, np.ndarray] | tuple[float, np.ndarray, dict[str, Any]]


def _lower(objective: float, slack: np.ndarray, bound: float) -> float:
    """min over {lambda >= 0, ||lambda||_1 = B} of J + lambda . (slack, 0): all weight on the worst
    constraint when one is violated, all on the slack coordinate otherwise."""
    return float(objective + bound * min(0.0, float(np.min(slack))))


def solve_game(
    best_response: Callable[[np.ndarray], Any],
    evaluate: Callable[[Any], Evaluation],
    thresholds: np.ndarray | list[float],
    cfg: GameConfig | None = None,
    log: Callable[[str], None] | None = None,
) -> GameResult:
    """Algorithm 2 with the two oracles passed in.

    best_response(lambda [m]) -> a policy that is (approximately) best for r + lambda . g
    evaluate(policy)          -> (J, G [m]) or (J, G, details): its value for r and for every g_i
    """
    cfg = cfg or GameConfig()
    tau = np.atleast_1d(np.asarray(thresholds, dtype=np.float64))
    m = len(tau)
    if cfg.bound <= 0.0 or cfg.eta <= 0.0 or cfg.rounds < 1 or cfg.check_every < 1:
        raise ValueError("bound and eta must be positive, rounds and check_every at least 1")
    lam = np.full(m + 1, cfg.bound / (m + 1))
    out = GameResult(thresholds=tau, bound=cfg.bound)
    direction = 1.0 if cfg.as_printed else -1.0
    for t in range(1, cfg.rounds + 1):
        policy = best_response(lam[:m].copy())
        value = evaluate(policy)
        j, g = float(value[0]), np.atleast_1d(np.asarray(value[1], dtype=np.float64))
        if g.shape != tau.shape:
            raise ValueError(f"the evaluation returned {g.shape} constraint values for {m} constraints")
        out.policies.append(policy)
        out.lambdas.append(lam.copy())
        out.objective.append(j)
        out.constraints.append(g)
        out.details.append(dict(value[2]) if len(value) > 2 else {})
        if t % cfg.check_every == 0 or t == cfg.rounds:
            lam_bar = out.lambda_bar
            out.response = best_response(lam_bar[:m].copy())
            rv = evaluate(out.response)
            jr, gr = float(rv[0]), np.atleast_1d(np.asarray(rv[1], dtype=np.float64))
            upper = float(jr + lam_bar[:m] @ (gr - tau))
            lower = _lower(out.mixture_objective, out.mixture_constraints - tau, cfg.bound)
            check = {
                "round": t,
                "upper": upper,
                "lower": lower,
                "gap": upper - lower,
                "lambda_bar": lam_bar[:m].tolist(),
                "response_objective": jr,
                "response_constraints": gr.tolist(),
                "response_details": dict(rv[2]) if len(rv) > 2 else {},
            }
            out.checks.append(check)
            if log:
                log(
                    f"round {t}: gap {check['gap']:+.4f} (upper {upper:.4f}, lower {lower:.4f}), "
                    f"mixture J {out.mixture_objective:.4f}, slack "
                    f"{np.round(out.mixture_constraints - tau, 4).tolist()}, mean lambda "
                    f"{np.round(lam_bar[:m], 4).tolist()}"
                )
            if check["gap"] <= cfg.omega:
                out.converged = True
                break
        z = np.append(g - tau, 0.0)
        e = direction * cfg.eta * z
        w = lam * np.exp(e - e.max())
        lam = cfg.bound * w / w.sum()
    return out


def gap_bound(cfg: GameConfig, m: int, z_max: float, rounds: int) -> float:
    """Theorem 4.1 of the paper: after T rounds the gap is at most 2 B log(m+1) / (eta T) + 2 eta B G^2,
    with G a bound on the size of the constraint values the update sees (here |G_t - tau|)."""
    return float(2.0 * cfg.bound * np.log(m + 1) / (cfg.eta * rounds) + 2.0 * cfg.eta * cfg.bound * z_max**2)


# --------------------------------------------------------------------------------------
# Constraints on session signals, and the two oracles
# --------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Constraint:
    """A floor on one of `reco.rl.sessions.SIGNALS`.

    share=True   at least `floor` of the requests of a session have the signal (signal per request, in
                 expectation over sessions: E[sum signal] >= floor * E[session length])
    share=False  the expected total of the signal per session is at least `floor`
    """

    signal: str
    floor: float
    share: bool = True

    def __post_init__(self) -> None:
        if self.signal not in SIGNALS:
            raise ValueError(f"unknown signal {self.signal!r}; one of {SIGNALS}")
        if self.share and not 0.0 <= self.floor <= 1.0:
            raise ValueError("the floor of a share is between 0 and 1")

    @property
    def threshold(self) -> float:
        return 0.0 if self.share else float(self.floor)

    def values(self, signals: dict[str, np.ndarray]) -> np.ndarray:
        """g per row. `signals` holds either per-request values or per-session totals: the definition
        is linear, so the same line serves both."""
        g = np.asarray(signals[self.signal], dtype=np.float64)
        if not self.share:
            return g
        return g - self.floor * np.asarray(signals["shown"], dtype=np.float64)

    @property
    def label(self) -> str:
        return SIGNAL_LABELS.get(self.signal, self.signal)

    @property
    def short(self) -> str:
        return SIGNAL_SHORT.get(self.signal, self.label.capitalize())

    def to_json(self) -> dict[str, Any]:
        return {"signal": self.signal, "floor": self.floor, "share": self.share, "label": self.label}


DEFAULT_CONSTRAINTS = (Constraint("tail", 0.40), Constraint("new_category", 0.65))
ARMS = ("fqe", "corrected", "simulator")


def _need_signals(data: Transitions, names: list[str]) -> None:
    missing = [k for k in names if k not in data.signals]
    if missing:
        raise ValueError(f"the log has no signal {missing}; record it with reco.rl.sessions.rollout")


class OfflineOracle:
    """Both oracles from one log, as in Algorithm 2: a best response by offline Q-learning and an
    evaluation by fitted Q evaluation. Nothing here touches the simulator."""

    def __init__(
        self,
        data: Transitions,
        constraints: tuple[Constraint, ...],
        cfg: off.OfflineConfig | None = None,
        objective: str = "click",
        alpha: float = 0.1,
        epsilon: float = 0.05,
        eval_cfg: off.OfflineConfig | None = None,
    ) -> None:
        _need_signals(data, [objective, "shown", *(c.signal for c in constraints)])
        self.data = data
        self.constraints = tuple(constraints)
        self.cfg = cfg or off.OfflineConfig()
        self.eval_cfg = eval_cfg or self.cfg
        self.alpha = alpha
        self.epsilon = epsilon
        self.r = np.asarray(data.signals[objective], dtype=np.float64)
        self.g = np.column_stack([c.values(data.signals) for c in self.constraints])
        self.shown = np.asarray(data.signals["shown"], dtype=np.float64)
        self.thresholds = np.array([c.threshold for c in self.constraints])
        self.fits = 0

    def best_response(self, lam: np.ndarray) -> QPolicy:
        lam = np.asarray(lam, dtype=np.float64)
        net, _ = off.fit_q(self.data.with_reward(self.r + self.g @ lam), self.cfg, alpha=self.alpha)
        self.fits += 1
        return QPolicy(net, self.epsilon, "response")

    def evaluate(self, policy: Any) -> tuple[float, np.ndarray, dict[str, Any]]:
        return self.evaluate_probs(off.policy_probs(policy, self.data))

    def evaluate_probs(self, pi: np.ndarray) -> tuple[float, np.ndarray, dict[str, Any]]:
        """The same for a policy given by its action probabilities at every logged request, [n, M]."""
        rewards = np.column_stack([self.r, self.g, self.shown])
        net, scale, _ = off.fqe_vector(self.data, rewards, pi, self.eval_cfg)
        v, se = off.start_values(net, scale, self.data, pi)
        self.fits += 1
        m = len(self.constraints)
        return float(v[0]), v[1 : 1 + m], {"length": float(v[-1]), "objective_se": float(se[0])}


def summarise(result: RolloutResult, constraints: tuple[Constraint, ...], objective: str = "click"):
    """Monte Carlo values of one policy from its sessions: the objective, every constraint's slack
    E[sum g] - tau with its standard error, and the mean total of every signal per session."""
    n = len(result.returns)
    obj = result.totals[objective]
    rows = []
    for c in constraints:
        g = c.values(result.totals)
        rows.append(
            {
                "signal": c.signal,
                "value": float(g.mean()),
                "slack": float(g.mean() - c.threshold),
                "se": float(g.std(ddof=1) / np.sqrt(n)),
            }
        )
    return {
        "objective": {"value": float(obj.mean()), "se": float(obj.std(ddof=1) / np.sqrt(n))},
        "constraints": rows,
        "totals": {k: float(v.mean()) for k, v in result.totals.items()},
        "n": n,
    }


def true_values(
    env: Any,
    policy: Any,
    constraints: tuple[Constraint, ...],
    n: int,
    seed: int,
    objective: str = "click",
    features: str = "session",
) -> dict[str, Any]:
    """What `policy` is worth in the simulator, by playing `n` sessions. SIMULATED."""
    return summarise(rollout(env, policy, n, seed=seed, features=features), constraints, objective)


class SimulatorEvaluation:
    """An evaluation oracle that plays the policy in the simulator instead of estimating from the log.
    It is what the game does when its evaluation step is right; a store does not have it. SIMULATED."""

    def __init__(
        self,
        env: Any,
        constraints: tuple[Constraint, ...],
        n: int = 2000,
        seed: int = 0,
        objective: str = "click",
        features: str = "session",
    ) -> None:
        self.env, self.constraints, self.n, self.seed, self.objective = env, constraints, n, seed, objective
        self.features = features
        self.calls = 0

    def __call__(self, policy: Any) -> tuple[float, np.ndarray, dict[str, Any]]:
        v = true_values(
            self.env, policy, self.constraints, self.n, self.seed + self.calls, self.objective, self.features
        )
        self.calls += 1
        g = np.array([row["value"] for row in v["constraints"]])
        return v["objective"]["value"], g, {"length": v["totals"]["shown"]}


def combine(values: list[dict[str, Any]]) -> dict[str, Any]:
    """The value of the uniform per-session mixture of policies whose values are `values` (outputs of
    `summarise` from independent sessions): means, with the standard error of a mean of independent means."""
    k = len(values)
    rows = []
    for i, first in enumerate(values[0]["constraints"]):
        v = np.array([x["constraints"][i]["value"] for x in values])
        se = np.array([x["constraints"][i]["se"] for x in values])
        slack = np.array([x["constraints"][i]["slack"] for x in values])
        rows.append(
            {
                "signal": first["signal"],
                "value": float(v.mean()),
                "slack": float(slack.mean()),
                "se": float(np.sqrt((se**2).sum()) / k),
            }
        )
    obj = np.array([x["objective"]["value"] for x in values])
    obj_se = np.array([x["objective"]["se"] for x in values])
    return {
        "objective": {"value": float(obj.mean()), "se": float(np.sqrt((obj_se**2).sum()) / k)},
        "constraints": rows,
        "totals": {s: float(np.mean([x["totals"][s] for x in values])) for s in values[0]["totals"]},
        "n": int(sum(x["n"] for x in values)),
    }


def shares(value: dict[str, Any], constraints: tuple[Constraint, ...]) -> list[float]:
    """For every constraint, the quantity its floor is about: the share of requests with the signal
    (total of the signal over total requests) or, for a total constraint, the total per session."""
    t = value["totals"]
    return [float(t[c.signal] / t["shown"]) if c.share else float(t[c.signal]) for c in constraints]


def estimated_shares(g: np.ndarray, length: float, constraints: tuple[Constraint, ...]) -> list[float]:
    """The same quantity from an oracle's estimates: G_i = E[sum (signal - floor)] and the length."""
    return [
        float((gi + c.floor * length) / length) if c.share else float(gi)
        for gi, c in zip(np.atleast_1d(g), constraints, strict=True)
    ]


class SessionMixture:
    """The mixture the game returns, as a pool policy: every session is given one of the policies,
    drawn uniformly when the session starts, and keeps it. It needs the live observation (the step
    counter) and cannot be evaluated row by row on a log."""

    def __init__(self, policies: list[Any], seed: int = 0, name: str = "mixture") -> None:
        if not policies:
            raise ValueError("a mixture needs at least one policy")
        self.policies = list(policies)
        self.name = name
        self.rng = np.random.default_rng(seed)
        self.assigned: np.ndarray | None = None

    def probs(self, feats: np.ndarray, obs: dict[str, Any] | None = None) -> np.ndarray:
        if obs is None:
            raise ValueError("a per-session mixture is defined on live sessions only")
        if int(obs["t"]) == 0 or self.assigned is None or len(self.assigned) != len(feats):
            self.assigned = self.rng.integers(0, len(self.policies), len(feats))
        out = np.empty(feats.shape[:2], dtype=np.float64)
        for k, policy in enumerate(self.policies):
            rows = np.flatnonzero(self.assigned == k)
            if len(rows):
                out[rows] = policy.probs(feats[rows], None)
        return out


# --------------------------------------------------------------------------------------
# The study. SIMULATED DATA.
# --------------------------------------------------------------------------------------


def _estimate(j: float, g: np.ndarray, details: dict[str, Any], constraints: tuple[Constraint, ...]):
    length = float(details.get("length", float("nan")))
    return {
        "objective": float(j),
        "slack": [float(x - c.threshold) for x, c in zip(np.atleast_1d(g), constraints, strict=True)],
        "shares": estimated_shares(g, length, constraints),
        "floors": [c.floor for c in constraints],
        "length": length,
    }


def _truth_row(value: dict[str, Any], constraints: tuple[Constraint, ...]) -> dict[str, Any]:
    return {
        "objective": value["objective"],
        "slack": [{"value": r["slack"], "se": r["se"]} for r in value["constraints"]],
        "shares": shares(value, constraints),
        "length": value["totals"]["shown"],
        "n": value["n"],
    }


def run(
    world: Any,
    variant: str = "base",
    seed: int = 0,
    constraints: tuple[Constraint, ...] = DEFAULT_CONSTRAINTS,
    game: GameConfig | None = None,
    arms: tuple[str, ...] = ARMS,
    logging: str = "broad",
    features: str = "context",
    n_episodes: int = 20_000,
    n_truth: int = 4_000,
    n_baseline: int = 20_000,
    n_game: int = 2_000,
    m: int = 20,
    horizon: int = 10,
    steps: int = 2000,
    batch: int = 128,
    alpha: float = 0.1,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """One seed: log sessions with the logging policy, play the game from that log, and state what
    every policy involved is worth in the simulator. SIMULATED.

    arms  "fqe"        evaluation by fitted Q evaluation on the same log (Algorithm 2 as written)
          "simulator"  the same game with its evaluation step replaced by sessions in the simulator,
                       to separate what the evaluation costs from what the best response costs
          "corrected"  the "fqe" game played a second time with every floor raised by the amount the
                       log overstated that share for the first mixture (its estimated share minus
                       its share in the simulator). That one measurement is what serving the first
                       mixture to shoppers would give a store. Needs the "fqe" arm before it.
    """
    from reco.rl.experiments import R3_EPSILON, R3_LOGGING
    from reco.rl.sessions import LoggingPoolPolicy
    from reco.sim.policies import SlatePolicy, category_scorer
    from reco.sim.variants import make_env

    game = game or GameConfig()
    constraints = tuple(constraints)
    items = world.public
    base = seed * 1000
    env = make_env(
        world, variant, reward="engagement", n_users=2000, slate_size=1, n_candidates=m, horizon=horizon
    )
    logger = LoggingPoolPolicy(SlatePolicy(category_scorer(items), R3_LOGGING[logging], 1, "logging"))
    logged = rollout(env, logger, n_episodes, seed=base + 1, record=True, features=features)
    data = logged.transitions
    assert data is not None
    cfg = off.OfflineConfig(steps=steps, batch=batch, seed=base)
    oracle = OfflineOracle(data, constraints, cfg, alpha=alpha, epsilon=R3_EPSILON)
    fits = 0

    def truth(policy: Any, k: int, n: int = n_truth) -> dict[str, Any]:
        """Always against the floors that were asked for, whatever floors an arm plays with. A round
        policy gets `n_truth` sessions (a mixture is the mean of many of them); a policy reported
        on its own gets `n_baseline`."""
        return true_values(env, policy, constraints, n, seed=base + 100 + k, features=features)

    out: dict[str, Any] = {
        "variant": variant,
        "seed": seed,
        "logging": logging,
        "features": features,
        "log": {"episodes": int(data.n_episodes), "transitions": len(data)},
        "policies": {},
        "arms": {},
    }
    out["policies"]["logging"] = {
        "true": _truth_row(truth(logger, 0, n_baseline), constraints),
        "logged": _truth_row(summarise(logged, constraints), constraints),
    }
    free = oracle.best_response(np.zeros(len(constraints)))
    j, g, details = oracle.evaluate(free)
    out["policies"]["unconstrained"] = {
        "true": _truth_row(truth(free, 1, n_baseline), constraints),
        "estimate": _estimate(j, g, details, constraints),
    }
    if log:
        row = out["policies"]["unconstrained"]
        log(
            f"seed {seed}: unconstrained best response, true objective {row['true']['objective']['value']:.4f}, "
            f"true shares {np.round(row['true']['shares'], 3).tolist()}, estimated "
            f"{np.round(row['estimate']['shares'], 3).tolist()}"
        )

    for arm in arms:
        played = constraints  # the floors this arm's game is played with
        arm_oracle = oracle
        if arm == "fqe":
            evaluate: Callable[[Any], Evaluation] = oracle.evaluate
        elif arm == "simulator":
            evaluate = SimulatorEvaluation(env, constraints, n=n_game, seed=base + 50_000, features=features)
        elif arm == "corrected":
            if "fqe" not in out["arms"]:
                raise ValueError("the 'corrected' arm needs the 'fqe' arm before it")
            first = out["arms"]["fqe"]["mixture"]
            error = np.array(first["estimate"]["shares"]) - np.array(first["true"]["shares"])
            played = tuple(
                Constraint(
                    c.signal,
                    float(min(c.floor + max(e, 0.0), 0.99)) if c.share else c.floor + max(e, 0.0),
                    c.share,
                )
                for c, e in zip(constraints, error, strict=True)
            )
            arm_oracle = OfflineOracle(data, played, cfg, alpha=alpha, epsilon=R3_EPSILON)
            evaluate = arm_oracle.evaluate
        else:
            raise ValueError(f"unknown arm {arm!r}; one of {ARMS}")
        result = solve_game(arm_oracle.best_response, evaluate, arm_oracle.thresholds, game, log)
        per_round = [truth(p, 1000 + t) for t, p in enumerate(result.policies)]
        running = [combine(per_round[: t + 1]) for t in range(len(per_round))]
        rounds = [
            {
                "round": t + 1,
                "lambda": result.lambdas[t][:-1].tolist(),
                "estimate": _estimate(result.objective[t], result.constraints[t], result.details[t], played),
                "true": _truth_row(per_round[t], constraints),
                "mixture_true": {
                    "objective": running[t]["objective"]["value"],
                    "shares": shares(running[t], constraints),
                },
            }
            for t in range(result.rounds)
        ]
        lengths = np.array([d.get("length", np.nan) for d in result.details])
        mix_g = result.mixture_constraints
        mixture = {
            "estimate": {
                "objective": result.mixture_objective,
                "slack": (mix_g - result.thresholds).tolist(),
                "shares": estimated_shares(mix_g, float(lengths.mean()), played),
                "floors": [c.floor for c in played],
                "length": float(lengths.mean()),
            },
            "true": _truth_row(running[-1], constraints),
        }
        last = result.checks[-1]
        response = {
            "lambda": last["lambda_bar"],
            "estimate": _estimate(
                last["response_objective"],
                np.array(last["response_constraints"]),
                last["response_details"],
                played,
            ),
            "true": _truth_row(truth(result.response, 2, n_baseline), constraints),
        }
        pick = result.best_feasible()
        single = None
        if pick is not None:
            single = {"round": pick + 1, **{k: rounds[pick][k] for k in ("lambda", "estimate")}}
            single["true"] = _truth_row(truth(result.policies[pick], 3, n_baseline), constraints)
        out["arms"][arm] = {
            "floors": [c.floor for c in played],
            "rounds": rounds,
            "checks": [{k: v for k, v in c.items() if k != "response_details"} for c in result.checks],
            "converged": result.converged,
            "mixture": mixture,
            "response": response,
            "single": single,
            "lambda_bar": result.lambda_bar[:-1].tolist(),
        }
        if arm_oracle is not oracle:
            fits += arm_oracle.fits
        if log:
            t = mixture["true"]
            log(
                f"seed {seed} [{arm}]: floors {np.round([c.floor for c in played], 3).tolist()}, mixture of "
                f"{result.rounds}, true objective {t['objective']['value']:.4f}, true shares "
                f"{np.round(t['shares'], 3).tolist()}, estimated {np.round(mixture['estimate']['shares'], 3).tolist()}"
            )
    out["fits"] = fits + oracle.fits
    return out


POLICY_ROWS = (
    ("logging", "Logging policy"),
    ("unconstrained", "No constraints"),
    ("fqe:response", "One policy at the mean multipliers"),
    ("fqe:single", "Best single round policy"),
    ("fqe:mixture", "Mixture returned by the game"),
    ("corrected:mixture", "Mixture, floors corrected once"),
    ("simulator:mixture", "Mixture, simulator as evaluator"),
)
# A floor counts as met when the measured slack is not below zero by more than this many of its own
# standard errors: a mixture that sits on a floor is measured on either side of it by chance.
FLOOR_Z = 2.0


def _cell_row(cell: dict[str, Any], key: str) -> dict[str, Any] | None:
    if ":" not in key:
        return cell["policies"].get(key)
    arm, which = key.split(":")
    return (cell["arms"].get(arm) or {}).get(which)


def summarise_study(cells: list[dict[str, Any]], constraints: tuple[Constraint, ...]) -> dict[str, Any]:
    """Across seeds: the mean and Student-t interval of every policy's true objective and true shares,
    how many seeds meet every floor in truth, and how far the log's estimate of each share was off.

    feasible         seeds in which no floor is missed by more than FLOOR_Z standard errors of the
                     simulator's measurement of that slack
    feasible_strict  seeds in which every measured share is at or above its floor
    shortfall        the largest amount by which a measured share is under its floor (0 when none is),
                     mean and worst over seeds
    """
    from reco.rl.experiments import t_interval

    floors = np.array([c.floor for c in constraints])
    summary: dict[str, Any] = {}
    for key, _ in POLICY_ROWS:
        rows = [r for r in (_cell_row(c, key) for c in cells) if r]
        if not rows:
            continue
        true_shares = np.array([r["true"]["shares"] for r in rows])
        entry: dict[str, Any] = {
            "n_seeds": len(rows),
            "objective": t_interval([r["true"]["objective"]["value"] for r in rows]),
            "shares": [t_interval(true_shares[:, i]) for i in range(len(constraints))],
            "length": t_interval([r["true"]["length"] for r in rows]),
        }
        slack = np.array([[x["value"] for x in r["true"]["slack"]] for r in rows])
        se = np.array([[x["se"] for x in r["true"]["slack"]] for r in rows])
        met = slack >= -FLOOR_Z * se
        short = np.clip(floors - true_shares, 0.0, None).max(axis=1) if constraints else np.zeros(len(rows))
        entry |= {
            "feasible": int(met.all(axis=1).sum()),
            "feasible_each": met.sum(axis=0).astype(int).tolist(),
            "feasible_strict": int((slack >= 0).all(axis=1).sum()),
            "shortfall": {"mean": float(short.mean()), "max": float(short.max())},
        }
        est = [r["estimate"] for r in rows if r.get("estimate")]
        if len(est) == len(rows):
            est_shares = np.array([e["shares"] for e in est])
            entry["estimated_shares"] = [t_interval(est_shares[:, i]) for i in range(len(constraints))]
            entry["estimated_objective"] = t_interval([e["objective"] for e in est])
            entry["share_error"] = (est_shares - true_shares).mean(axis=0).tolist()
            entry["objective_error"] = float(
                np.mean(
                    [e["objective"] - r["true"]["objective"]["value"] for e, r in zip(est, rows, strict=True)]
                )
            )
            played = np.array([e["floors"] for e in est])  # the floors the estimate was held to
            entry["called_feasible"] = int((est_shares >= played).all(axis=1).sum())
            entry["played_floors"] = played.mean(axis=0).tolist()
        summary[key] = entry
    return summary


def study(
    world: Any,
    seeds: tuple[int, ...] = (0, 1, 2),
    constraints: tuple[Constraint, ...] = DEFAULT_CONSTRAINTS,
    game: GameConfig | None = None,
    out_dir: Path | None = None,
    save: bool = True,
    resume: bool = False,
    log: Callable[[str], None] | None = None,
    **kw: Any,
) -> dict[str, Any]:
    """`run` for every seed, with the summary. Saved to artifacts/rl/constrained.json. SIMULATED."""
    import time

    from reco.rl import experiments as ex

    game = game or GameConfig()
    constraints = tuple(constraints)
    settings = {
        "constraints": [c.to_json() for c in constraints],
        "game": {k: getattr(game, k) for k in GameConfig.__dataclass_fields__},
        **{k: v for k, v in kw.items() if isinstance(v, int | float | str | bool | list | tuple)},
    }
    cells: list[dict[str, Any]] = []
    seconds = 0.0
    previous = ex.load_result(RESULT_NAME, out_dir) if resume else None
    if previous and json.dumps(previous.get("settings"), sort_keys=True, default=list) == json.dumps(
        settings, sort_keys=True, default=list
    ):
        cells = [c for c in previous["cells"] if c["seed"] in seeds]
        seconds = float(previous.get("seconds", 0.0))

    def result() -> dict[str, Any]:
        return {
            "name": RESULT_NAME,
            "simulated": True,
            "world": ex.world_note(world),
            "n_items": int(world.n_items),
            "settings": settings,
            "seeds": [c["seed"] for c in cells],
            "cells": cells,
            "summary": summarise_study(cells, constraints) if cells else {},
            "seconds": round(seconds, 1),
        }

    for seed in seeds:
        if any(c["seed"] == seed for c in cells):
            continue
        t0 = time.time()
        cells.append(run(world, seed=seed, constraints=constraints, game=game, log=log, **kw))
        seconds += time.time() - t0
        if save:
            ex.save_result(RESULT_NAME, result(), out_dir)
    return result()


def load(out_dir: Path | None = None) -> dict[str, Any] | None:
    """The saved study. Its summary is derived from the saved seeds, so it is recomputed here: a result
    written by an earlier version of the summary reads the same as a new one."""
    from reco.rl import experiments as ex

    study = ex.load_result(RESULT_NAME, out_dir)
    if study and study.get("cells"):
        study["summary"] = summarise_study(study["cells"], _constraints_of(study))
    return study


# --------------------------------------------------------------------------------------
# How well the log evaluates a constrained signal. SIMULATED DATA.
# --------------------------------------------------------------------------------------

CHECK_NAME = "constrained_check"
CHECK_MULTIPLIERS = ((0.0, 0.0), (0.05, 0.05), (0.1, 0.1), (0.167, 0.167))


def evaluation_check(
    world: Any,
    variant: str = "base",
    seed: int = 0,
    constraints: tuple[Constraint, ...] = DEFAULT_CONSTRAINTS,
    multipliers: tuple[tuple[float, ...], ...] = CHECK_MULTIPLIERS,
    feature_sets: tuple[str, ...] = ("session", "context"),
    by_step: int = 2,
    logging: str = "broad",
    n_episodes: int = 20_000,
    n_truth: int = 20_000,
    m: int = 20,
    horizon: int = 10,
    steps: int = 2000,
    batch: int = 128,
    alpha: float = 0.1,
    out_dir: Path | None = None,
    save: bool = True,
    log: Callable[[str], None] | None = None,
) -> dict[str, Any]:
    """The evaluation oracle against the simulator, outside the game. SIMULATED.

    For each feature set: a log, then for each multiplier vector the best response learned from that
    log, its shares as fitted Q evaluation states them from the same log, and its shares in the
    simulator. The logging policy itself is evaluated too (the on-policy case, where the answer is
    in the log). For the multiplier vector number `by_step` the shares are also broken down by step
    of the session, next to what the same policy would choose in the states the log visited at that
    step: the difference is the change in the states a policy causes by its own earlier choices, which
    is the part an evaluation from logs has to model.
    """
    from reco.rl import experiments as ex
    from reco.rl.experiments import R3_EPSILON, R3_LOGGING
    from reco.rl.sessions import FEATURE_SETS, LoggingPoolPolicy
    from reco.sim.policies import SlatePolicy, category_scorer
    from reco.sim.variants import make_env

    constraints = tuple(constraints)
    base = seed * 1000
    env = make_env(
        world, variant, reward="engagement", n_users=2000, slate_size=1, n_candidates=m, horizon=horizon
    )
    logger = LoggingPoolPolicy(SlatePolicy(category_scorer(world.public), R3_LOGGING[logging], 1, "logging"))
    cfg = off.OfflineConfig(steps=steps, batch=batch, seed=base)
    out: dict[str, Any] = {
        "name": CHECK_NAME,
        "simulated": True,
        "world": ex.world_note(world),
        "seed": seed,
        "constraints": [c.to_json() for c in constraints],
        "settings": {"n_episodes": n_episodes, "n_truth": n_truth, "steps": steps, "alpha": alpha, "m": m},
        "feature_sets": {},
    }
    for fs in feature_sets:
        logged = rollout(env, logger, n_episodes, seed=base + 1, record=True, features=fs)
        data = logged.transitions
        assert data is not None
        oracle = OfflineOracle(data, constraints, cfg, alpha=alpha, epsilon=R3_EPSILON)
        j, g, details = oracle.evaluate_probs(data.pi_log.astype(np.float64))
        rows = [
            {
                "policy": "logging",
                "multipliers": None,
                "true": _truth_row(summarise(logged, constraints), constraints),
                "estimate": _estimate(j, g, details, constraints),
            }
        ]
        steps_table = None
        for i, lam in enumerate(multipliers):
            policy = oracle.best_response(np.asarray(lam, dtype=np.float64))
            j, g, details = oracle.evaluate(policy)
            keep = i == by_step and fs == "context"
            played = rollout(env, policy, n_truth, seed=base + 500 + i, record=keep, features=fs)
            row = {
                "policy": "best response",
                "multipliers": list(lam),
                "true": _truth_row(summarise(played, constraints), constraints),
                "estimate": _estimate(j, g, details, constraints),
            }
            rows.append(row)
            if log:
                log(
                    f"[{fs}] multipliers {list(lam)}: true shares {np.round(row['true']['shares'], 3).tolist()}, "
                    f"estimated {np.round(row['estimate']['shares'], 3).tolist()}"
                )
            if keep:
                live = played.transitions
                assert live is not None
                names = list(FEATURE_SETS[fs][1])
                pi = off.policy_probs(policy, data)
                flag = {"tail": "is_tail", "new_category": "is_new_category"}
                steps_table = []
                for t in range(horizon):
                    here, there = live.t == t, data.t == t
                    if here.sum() < 200 or there.sum() < 200:
                        break
                    entry: dict[str, Any] = {
                        "step": t + 1,
                        "sessions": int(here.sum()),
                        "logged": int(there.sum()),
                    }
                    for c in constraints:
                        if c.signal in flag:
                            col = data.feats[there][:, :, names.index(flag[c.signal])]
                            entry[c.signal] = {
                                "true": float(live.signals[c.signal][here].mean()),
                                "on_logged_states": float((pi[there] * col).sum(axis=1).mean()),
                                "logging": float(data.signals[c.signal][there].mean()),
                            }
                    steps_table.append(entry)
        out["feature_sets"][fs] = {"rows": rows, "by_step": steps_table, "features": data.feats.shape[2]}
    if save:
        ex.save_result(CHECK_NAME, out, out_dir)
    return out


def load_check(out_dir: Path | None = None) -> dict[str, Any] | None:
    from reco.rl import experiments as ex

    return ex.load_result(CHECK_NAME, out_dir)


# --------------------------------------------------------------------------------------
# The Lab section
# --------------------------------------------------------------------------------------


def _constraints_of(study: dict[str, Any]) -> tuple[Constraint, ...]:
    return tuple(Constraint(c["signal"], c["floor"], c["share"]) for c in study["settings"]["constraints"])


def _floor_text(c: Constraint) -> str:
    if c.share:
        return f"at least {c.floor:.0%} of a session's requests show {c.label}"
    return f"at least {c.floor:g} {c.label} per session"


FEATURE_SET_LABELS = {"session": "Each candidate's own features", "context": "Plus the state of the pool"}


def _right(block: dict[str, Any], keys: set[str]) -> dict[str, Any]:
    """Right-align text columns that hold numbers written out with a sign."""
    for col in block["columns"]:
        if col["key"] in keys:
            col["align"] = "right"
    return block


def _check_blocks(check: dict[str, Any]) -> list[dict[str, Any]]:
    """The evaluation check as Lab blocks: the error of the log's estimate by feature set, and the
    by-step picture of why it is hard."""
    from reco.sim import labdoc as ld

    cons = tuple(Constraint(c["signal"], c["floor"], c["share"]) for c in check["constraints"])
    columns = [("features", "What the networks see", "text"), ("policy", "Policy", "text")]
    for i, c in enumerate(cons):
        columns += [
            (f"true_{i}", f"{c.short}, true", "percent"),
            (f"err_{i}", "Log's error, points", "text"),
        ]
    columns.append(("objective", "Clicks per session", "number"))
    rows = []
    for fs, block in check["feature_sets"].items():
        for r in block["rows"]:
            row: dict[str, Any] = {
                "features": FEATURE_SET_LABELS.get(fs, fs),
                "policy": "Logging policy"
                if r["multipliers"] is None
                else "Paid " + " and ".join(f"{x:g}" for x in r["multipliers"]),
                "objective": r["true"]["objective"]["value"],
            }
            for i in range(len(cons)):
                row[f"true_{i}"] = r["true"]["shares"][i]
                row[f"err_{i}"] = f"{100.0 * (r['estimate']['shares'][i] - r['true']['shares'][i]):+.1f}"
            rows.append(row)
    blocks = [
        _right(
            ld.table(
                columns,
                rows,
                "How far the log's evaluation is from the simulator",
                f"One log of {check['settings']['n_episodes']:,} sessions (seed {check['seed']}). Each policy is the "
                "best response learned from that log for clicks plus the stated payment, in clicks, per request with "
                "each property (long-tail first); its shares are then estimated from the same log by fitted Q "
                f"evaluation and measured in {check['settings']['n_truth']:,} simulated sessions. Error = estimated "
                "share minus true share.",
            ),
            {f"err_{i}" for i in range(len(cons))},
        )
    ]
    steps = next((b["by_step"] for b in check["feature_sets"].values() if b.get("by_step")), None)
    if steps:
        xs = [float(r["step"]) for r in steps]
        for c in cons:
            if c.signal not in steps[0]:
                continue
            blocks.append(
                ld.line(
                    f"{c.label.capitalize()}: share of requests by step of the session",
                    "Request number in the session",
                    "Share of requests",
                    [
                        ld.series("The policy, in the simulator", xs, [r[c.signal]["true"] for r in steps]),
                        ld.series(
                            "The same policy on the states the log visited",
                            xs,
                            [r[c.signal]["on_logged_states"] for r in steps],
                        ),
                        ld.series("The logging policy", xs, [r[c.signal]["logging"] for r in steps]),
                    ],
                )
            )
        blocks.append(
            ld.note(
                "Why the log errs on the high side: a policy that is paid for a signal uses up the opportunities "
                "for it. After it has shown new categories there are fewer left, and the gap to what it would do in "
                "the states the logging policy reached widens with every request. An evaluation from logs has to "
                "model that change of states from transitions the logging policy rarely made.",
                "info",
            )
        )
    return blocks


def lab_section(study: dict[str, Any], check: dict[str, Any] | None = None) -> dict[str, Any]:
    """The section of the Lab's reinforcement-learning page. SIMULATED DATA."""
    from reco.sim import labdoc as ld

    cons = _constraints_of(study)
    summary, game = study["summary"], study["settings"]["game"]
    n = len(study["seeds"])
    seeds = f"{n} seed{'s' if n != 1 else ''}"
    w = study["world"]
    scope = f"{w['n_items']:,} items" + (
        f" (the most popular of {w['subset_of_items']:,})" if w.get("subset_of_items") else ""
    )

    def ci(cell: dict[str, Any] | None) -> dict[str, float] | float | None:
        if not cell:
            return None
        # one seed has no interval over seeds: the number alone
        return ld.ci(cell["value"], cell["ci_low"], cell["ci_high"]) if n > 1 else cell["value"]

    columns = [("policy", "Policy", "text"), ("objective", "Clicks", "ci" if n > 1 else "number")]
    for i, c in enumerate(cons):
        unit = "percent" if c.share else "number"
        columns.append((f"true_{i}", f"{c.short}, true", unit))
        columns.append((f"est_{i}", f"{c.short}, log", unit))
    columns.append(("shortfall", "Shortfall, points", "text"))
    columns.append(("feasible", "Floors met", "text"))
    rows = []
    for key, label in POLICY_ROWS:
        entry = summary.get(key)
        if not entry:
            continue
        row: dict[str, Any] = {
            "policy": label,
            "objective": ci(entry["objective"]),
            "feasible": f"{entry['feasible']} of {entry['n_seeds']}",
            "shortfall": f"{100.0 * entry['shortfall']['max']:.1f}",
        }
        for i in range(len(cons)):
            row[f"true_{i}"] = entry["shares"][i]["value"]
            est = entry.get("estimated_shares")
            row[f"est_{i}"] = est[i]["value"] if est else None
        rows.append(row)
    for col in [c[0] for c in columns]:  # a column nobody fills is dropped
        if all(r.get(col) is None for r in rows):
            columns = [c for c in columns if c[0] != col]

    floors_text = ", ".join(
        f"{c.short.lower()} {c.floor:.0%}" if c.share else f"{c.short.lower()} {c.floor:g}" for c in cons
    )
    blocks: list[dict[str, Any]] = []
    mix, free = summary.get("fqe:mixture"), summary.get("unconstrained")
    if mix and free:
        kept = mix["objective"]["value"] / free["objective"]["value"]
        cards: list[tuple[str, Any, str] | tuple[str, Any, str, str]] = [
            (
                "Floors met in the simulator",
                f"{mix['feasible']} of {seeds}",
                "the mixture the game returns from the log alone, every floor at once",
                "good" if mix["feasible"] == mix["n_seeds"] else "warning",
            ),
            (
                "Clicks kept",
                f"{kept:.0%}",
                f"{mix['objective']['value']:.3f} per session against {free['objective']['value']:.3f} without constraints",
            ),
        ]
        fixed = summary.get("corrected:mixture")
        if fixed:
            cards.insert(
                1,
                (
                    "After one correction of the floors",
                    f"{fixed['feasible']} of {seeds}",
                    f"floors raised by the log's measured error; clicks {fixed['objective']['value']:.3f} per session",
                    "good" if fixed["feasible"] == fixed["n_seeds"] else "warning",
                ),
            )
        for i, c in enumerate(cons):
            err = mix.get("share_error", [None] * len(cons))[i]
            if err is not None and c.share:
                cards.append(
                    (
                        f"Log's error on {c.label}",
                        f"{err * 100:+.1f} points",
                        f"estimated share minus true share of the mixture, mean of {seeds}",
                    )
                )
        blocks.append(ld.cards(cards))
    blocks.append(
        _right(
            ld.table(
                columns,
                rows,
                "What each policy is worth in the simulator",
                (f"Mean over {seeds}; intervals are Student-t over seeds. " if n > 1 else "One seed. ")
                + f"Floors: {floors_text}. Clicks are per session; they and the columns marked true come from "
                "sessions played in the simulator. The columns marked log are fitted Q evaluation on the log the "
                "policies were learned from. A share is the number of requests with the property over all requests. "
                "Shortfall is the most any true share is under its floor, in percentage points, in the worst seed. "
                f"Floors met counts the seeds in which no floor is missed by more than {FLOOR_Z:g} standard errors "
                "of the simulator's measurement.",
            ),
            {"shortfall"},
        )
    )

    first = next((c for c in study["cells"] if "fqe" in c["arms"]), None)
    if first is not None:
        rounds = first["arms"]["fqe"]["rounds"]
        xs = [float(r["round"]) for r in rounds]
        blocks.append(
            ld.line(
                f"Distance of the running mixture from each floor (seed {first['seed']}, true values)",
                "Round",
                "True share minus floor",
                [
                    ld.series(
                        c.label.capitalize(), xs, [r["mixture_true"]["shares"][i] - c.floor for r in rounds]
                    )
                    for i, c in enumerate(cons)
                ],
                reference=(0.0, "floor"),
            )
        )
        blocks.append(
            ld.line(
                f"Multipliers by round (seed {first['seed']})",
                "Round",
                "Clicks a unit of the constraint is paid",
                [
                    ld.series(c.label.capitalize(), xs, [r["lambda"][i] for r in rounds])
                    for i, c in enumerate(cons)
                ],
            )
        )
        gaps = first["arms"]["fqe"]["checks"]
        blocks.append(
            ld.table(
                [
                    ("round", "After round", "integer"),
                    ("upper", "Dual value (upper)", "number"),
                    ("lower", "Mixture, worst case (lower)", "number"),
                    ("gap", "Gap", "number"),
                ],
                [{k: c[k] for k in ("round", "upper", "lower", "gap")} for c in gaps],
                f"The game's own certificate (seed {first['seed']}, estimated values)",
                "With exact oracles the gap is never negative and bounds how far the mixture is from the constrained "
                "optimum. Here both oracles are learned from the log, so the gap is itself an estimate.",
            )
        )
    if mix:
        if mix["feasible"] == mix["n_seeds"]:
            tone, verdict = "good", f"The mixture met every floor in the simulator in all {seeds}."
        else:
            missed = [
                f"{c.label} in {mix['n_seeds'] - k} of {mix['n_seeds']}"
                for c, k in zip(cons, mix["feasible_each"], strict=True)
                if k < mix["n_seeds"]
            ]
            tone, verdict = (
                "warning",
                f"The mixture met every floor in the simulator in {mix['feasible']} of {seeds} (missed: {'; '.join(missed)}), "
                f"while the log called it feasible in {mix.get('called_feasible', 0)}.",
            )
        others = []
        for key, how in (
            ("corrected:mixture", "With each floor raised once by the error measured on the first mixture"),
            ("simulator:mixture", "With the simulator as the evaluator inside the game"),
        ):
            e = summary.get(key)
            if e:
                others.append(
                    f" {how}: {e['feasible']} of {e['n_seeds']}, largest shortfall "
                    f"{100.0 * e['shortfall']['max']:.1f} points, {e['objective']['value']:.3f} clicks per session."
                )
        blocks.append(
            ld.note(
                verdict
                + " A floor is certified from the log only as well as the log can evaluate the signal."
                + "".join(others),
                tone,
            )
        )
    blocks.append(
        ld.note(
            "The returned policy is a mixture: each session is served by one of the round policies, drawn when the "
            "session starts. No single deterministic policy generally sits exactly on a floor; the mixture can. "
            "The store's engine does not serve such a mixture today.",
            "neutral",
        )
    )
    if check and check.get("feature_sets"):
        blocks += _check_blocks(check)
    text = (
        f"SIMULATED sessions of one request at a time, {scope}, {seeds}. The objective is clicks per session. "
        f"The floors: {'; '.join(_floor_text(c) for c in cons)}. Long-tail means outside the most popular 20% of the "
        "catalog. The policy is learned from a log of the logging policy alone, by the batch method of Le, Voloshin "
        "and Yue (ICML 2019): a game between a learner that answers each price vector with the best policy for "
        "clicks plus priced signals, and prices that rise on the floors the answers break. "
        f"Settings: price bound {game['bound']:g}, step {game['eta']:g}, {game['rounds']} rounds."
    )
    return ld.section(SECTION_ID, "Constrained policy learning: clicks subject to floors", text, blocks)


def update_lab_document(study: dict[str, Any], lab_dir: Path | None = None) -> Path | None:
    """Put the section into an existing artifacts/lab/rl.json, replacing an earlier one. The page
    builder (`reco.rl.report.build_rl`) adds it too when the result file exists."""
    from reco import config
    from reco.sim.labdoc import _clean

    path = Path(lab_dir or config.ARTIFACTS / "lab") / "rl.json"
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    sections = [sec for sec in doc["data"]["sections"] if sec["id"] != SECTION_ID]
    at = next((i for i, sec in enumerate(sections) if sec["id"] in ("r4", "rules")), len(sections))
    sections.insert(at, _clean(lab_section(study, load_check())))
    doc["data"]["sections"] = sections
    path.write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8")
    return path
