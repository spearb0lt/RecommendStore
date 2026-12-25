"""B1: context-free bandits over a fixed set of arms, and stochastic logging policies over a ranker.

Learning policies (all work on batches: `select(rng, n)` returns n arms, `update(arms, rewards)`)
    BernoulliTS     Agrawal and Goyal, arXiv 1111.1797, Algorithm 1: draw theta_i ~ Beta(S_i + 1, F_i + 1),
                    play the largest.
    UCB1            Auer, Cesa-Bianchi, Fischer (Machine Learning 47, 2002), Figure 1: play each arm once,
                    then the arm maximising mean_j + sqrt(2 ln n / n_j).
    EpsilonGreedy   the empirical best arm with probability 1 - epsilon, a uniform arm otherwise.

Logging policies over a ranker. "Epsilon-greedy over a ranker" and "softmax over a ranker" are both
special cases of the exploration layer in `reco/explore/sampler.py`: a very low temperature with a
uniform floor of epsilon is epsilon-greedy, and a moderate temperature with the minimum floor is a
softmax over ranks. `epsilon_greedy_policy` and `softmax_policy` build them as `SlatePolicy` objects,
so their propensities are the exploration layer's and off-policy evaluation applies unchanged.
"""

from __future__ import annotations

import numpy as np

from reco.explore.sampler import MIN_EPSILON, MIN_TEMPERATURE, ExploreConfig


class ArmPolicy:
    name = "arm-policy"

    def __init__(self, n_arms: int) -> None:
        self.n_arms = int(n_arms)
        self.pulls = np.zeros(self.n_arms)
        self.wins = np.zeros(self.n_arms)

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        raise NotImplementedError

    def update(self, arms: np.ndarray, rewards: np.ndarray) -> None:
        np.add.at(self.pulls, arms, 1.0)
        np.add.at(self.wins, arms, np.asarray(rewards, dtype=np.float64))

    def action_probs(self, rng: np.random.Generator, n_draws: int = 20_000) -> np.ndarray:
        """Probability of each arm at the current state, by simulation of `select`."""
        return np.bincount(self.select(rng, n_draws), minlength=self.n_arms) / n_draws


class UniformArms(ArmPolicy):
    name = "uniform"

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return rng.integers(0, self.n_arms, n)


class BernoulliTS(ArmPolicy):
    name = "bernoulli_ts"

    def __init__(self, n_arms: int, alpha: float | np.ndarray = 1.0, beta: float | np.ndarray = 1.0) -> None:
        super().__init__(n_arms)
        self.alpha0 = np.broadcast_to(np.asarray(alpha, dtype=np.float64), (n_arms,)).copy()
        self.beta0 = np.broadcast_to(np.asarray(beta, dtype=np.float64), (n_arms,)).copy()

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        alpha = self.alpha0 + self.wins
        beta = self.beta0 + self.pulls - self.wins
        return rng.beta(alpha, beta, size=(n, self.n_arms)).argmax(axis=1)


class UCB1(ArmPolicy):
    name = "ucb1"

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        """A batch is played without feedback in between: untried arms first, then the index's arm."""
        untried = np.flatnonzero(self.pulls == 0)
        if len(untried):
            fill = rng.integers(0, self.n_arms, max(n - len(untried), 0))
            return np.concatenate([untried, fill])[:n]
        total = self.pulls.sum()
        index = self.wins / self.pulls + np.sqrt(2.0 * np.log(total) / self.pulls)
        return np.full(n, int(index.argmax()))


class EpsilonGreedy(ArmPolicy):
    name = "epsilon_greedy"

    def __init__(self, n_arms: int, epsilon: float = 0.1) -> None:
        super().__init__(n_arms)
        self.epsilon = float(epsilon)

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        mean = np.where(self.pulls > 0, self.wins / np.maximum(self.pulls, 1.0), np.inf)
        best = int(mean.argmax())
        explore = rng.random(n) < self.epsilon
        return np.where(explore, rng.integers(0, self.n_arms, n), best)


class FixedDistribution(ArmPolicy):
    """A policy that never learns: arms are drawn from a fixed distribution (for example a softmax
    over a popularity ranking). Its regret grows linearly; it is the reference a bandit must beat."""

    def __init__(self, probs: np.ndarray, name: str = "fixed") -> None:
        super().__init__(len(probs))
        self.probs = np.asarray(probs, dtype=np.float64) / np.sum(probs)
        self.name = name

    def select(self, rng: np.random.Generator, n: int = 1) -> np.ndarray:
        return rng.choice(self.n_arms, size=n, p=self.probs)


def ranker_distribution(scores: np.ndarray, cfg: ExploreConfig) -> np.ndarray:
    """The exploration layer's distribution over a fixed set of arms ranked by `scores`."""
    from reco.ope.propensity import first_position_distribution

    return first_position_distribution(np.asarray(scores, dtype=np.float64)[None, :], cfg)[0]


def epsilon_greedy_config(epsilon: float = 0.1) -> ExploreConfig:
    """Epsilon-greedy over a ranker: the best-ranked item unless the uniform floor fires."""
    return ExploreConfig(temperature=MIN_TEMPERATURE, epsilon=max(epsilon, MIN_EPSILON))


def softmax_config(temperature: float = 1.0) -> ExploreConfig:
    """Softmax over ranks with the smallest floor the exploration layer allows."""
    return ExploreConfig(temperature=max(temperature, MIN_TEMPERATURE), epsilon=MIN_EPSILON)


def epsilon_greedy_policy(scorer, epsilon: float = 0.1, k: int = 1):
    from reco.sim.policies import SlatePolicy

    return SlatePolicy(scorer, epsilon_greedy_config(epsilon), k, f"eps-greedy({scorer.name})")


def softmax_policy(scorer, temperature: float = 1.0, k: int = 1):
    from reco.sim.policies import SlatePolicy

    return SlatePolicy(scorer, softmax_config(temperature), k, f"softmax({scorer.name})")


def replay_evaluate(
    policy: ArmPolicy, actions: np.ndarray, rewards: np.ndarray, rng: np.random.Generator
) -> dict[str, float]:
    """Evaluate a learning policy on logs of a uniformly random policy by replay.

    Li, Chu, Langford, Wang (WSDM 2011, arXiv 1003.5956), Algorithm 2: walk the log in time order; ask
    the policy for an arm; if it is the logged arm, show the policy the reward and count it, otherwise
    skip the event. With K arms about one event in K is used.
    """
    total = 0.0
    matched = 0
    for a, r in zip(np.asarray(actions, dtype=np.int64), np.asarray(rewards, dtype=np.float64), strict=True):
        if int(policy.select(rng, 1)[0]) == a:
            policy.update(np.array([a]), np.array([r]))
            total += r
            matched += 1
    value = total / matched if matched else float("nan")
    se = float(np.sqrt(max(value * (1 - value), 0.0) / matched)) if matched else float("nan")
    return {
        "value": float(value),
        "se": se,
        "matched": matched,
        "clicks": float(total),
        "events": len(actions),
    }
