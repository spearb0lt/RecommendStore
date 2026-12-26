"""The function approximator of R3 and the policies built on it. NumPy only.

`MLP` is a small fully connected network with ReLU units that maps the feature vector of one
candidate to one number (a Q-value, or a behaviour-cloning logit). It is applied to every candidate
of a request, so the output for a request is one number per candidate. Training (`reco.rl.offline`)
and serving use this same class: there is nothing to export and no second implementation.

Policies are distributions over the candidate pool and are never deterministic: the greedy choice
keeps probability 1 - epsilon and the rest is spread evenly, so every action has a known, positive
propensity.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

MIN_EPSILON = 0.005


class MLP:
    """x [..., F] -> y [...]. Inputs are standardised with the stored mean and scale.

    With `n_out` above 1 the network has that many outputs per candidate and y is [..., n_out]
    (used to evaluate several reward signals of one policy at once)."""

    def __init__(self, n_in: int, hidden: tuple[int, ...] = (64, 64), seed: int = 0, n_out: int = 1) -> None:
        rng = np.random.default_rng(seed)
        sizes = (n_in, *hidden, n_out)
        self.w = [rng.normal(0.0, np.sqrt(2.0 / a), size=(a, b)) for a, b in itertools.pairwise(sizes)]
        self.w[-1] *= 0.1 if hidden else 0.0  # start near zero: Q-values begin small and equal
        self.b = [np.zeros(b) for b in sizes[1:]]
        self.mean = np.zeros(n_in)
        self.scale = np.ones(n_in)

    @property
    def n_in(self) -> int:
        return self.w[0].shape[0]

    def fit_scaler(self, feats: np.ndarray) -> MLP:
        flat = np.asarray(feats, dtype=np.float64).reshape(-1, self.n_in)
        self.mean = flat.mean(axis=0)
        std = flat.std(axis=0)
        self.scale = np.where(std > 1e-6, std, 1.0)
        self.mean = np.where(std > 1e-6, self.mean, 0.0)  # a constant column stays as it is
        return self

    def forward(self, x: np.ndarray, cache: bool = False) -> Any:
        shape = x.shape[:-1]
        h = (np.asarray(x, dtype=np.float64).reshape(-1, self.n_in) - self.mean) / self.scale
        acts = [h]
        for i, (w, b) in enumerate(zip(self.w, self.b, strict=True)):
            h = h @ w + b
            if i < len(self.w) - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        out = h[:, 0].reshape(shape) if h.shape[1] == 1 else h.reshape(*shape, h.shape[1])
        return (out, acts) if cache else out

    __call__ = forward

    def backward(self, acts: list[np.ndarray], dout: np.ndarray) -> list[np.ndarray]:
        """Gradients of a scalar loss given d loss / d output, in the order w0, b0, w1, b1, ..."""
        delta = np.asarray(dout, dtype=np.float64).reshape(-1, self.w[-1].shape[1])
        grads: list[np.ndarray] = []
        for i in range(len(self.w) - 1, -1, -1):
            grads[:0] = [acts[i].T @ delta, delta.sum(axis=0)]
            if i > 0:
                delta = (delta @ self.w[i].T) * (acts[i] > 0)
        return grads

    def params(self) -> list[np.ndarray]:
        out: list[np.ndarray] = []
        for w, b in zip(self.w, self.b, strict=True):
            out += [w, b]
        return out

    def copy(self) -> MLP:
        other = MLP.__new__(MLP)
        other.w = [w.copy() for w in self.w]
        other.b = [b.copy() for b in self.b]
        other.mean, other.scale = self.mean.copy(), self.scale.copy()
        return other

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        arrays = {f"w{i}": w for i, w in enumerate(self.w)} | {f"b{i}": b for i, b in enumerate(self.b)}
        np.savez(path, mean=self.mean, scale=self.scale, n_layers=np.array(len(self.w)), **arrays)
        return path

    @classmethod
    def load(cls, path: Path) -> MLP:
        with np.load(Path(path), allow_pickle=False) as z:
            net = cls.__new__(cls)
            n = int(z["n_layers"])
            net.w = [z[f"w{i}"] for i in range(n)]
            net.b = [z[f"b{i}"] for i in range(n)]
            net.mean, net.scale = z["mean"], z["scale"]
        return net


class Adam:
    def __init__(self, params: list[np.ndarray], lr: float = 1e-3) -> None:
        self.params = params
        self.lr = lr
        self.m = [np.zeros_like(p) for p in params]
        self.v = [np.zeros_like(p) for p in params]
        self.t = 0

    def step(self, grads: list[np.ndarray], clip: float | None = 10.0) -> None:
        if clip is not None:
            norm = float(np.sqrt(sum(float((g * g).sum()) for g in grads)))
            if norm > clip:
                grads = [g * (clip / norm) for g in grads]
        self.t += 1
        for p, g, m, v in zip(self.params, grads, self.m, self.v, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p -= self.lr * (m / (1 - 0.9**self.t)) / (np.sqrt(v / (1 - 0.999**self.t)) + 1e-8)


def softmax(z: np.ndarray) -> np.ndarray:
    z = z - z.max(axis=-1, keepdims=True)
    p = np.exp(z)
    return p / p.sum(axis=-1, keepdims=True)


def bcq_allowed(behaviour_probs: np.ndarray, threshold: float) -> np.ndarray:
    """The actions discrete BCQ may take: G(a|s) / max_a' G(a'|s) > threshold (Fujimoto et al. 2019,
    arXiv 1910.01708, eq. 17). The most likely action is always allowed, including at threshold 1."""
    p = np.asarray(behaviour_probs, dtype=np.float64)
    top = p.max(axis=-1, keepdims=True)
    return (p / np.maximum(top, 1e-300) > threshold) | (p >= top)


def greedy_action(q: np.ndarray, allowed: np.ndarray | None = None) -> np.ndarray:
    return np.argmax(q if allowed is None else np.where(allowed, q, -np.inf), axis=-1)


def epsilon_greedy(greedy: np.ndarray, n_actions: int, epsilon: float) -> np.ndarray:
    probs = np.full((len(greedy), n_actions), epsilon / n_actions)
    probs[np.arange(len(greedy)), greedy] += 1.0 - epsilon
    return probs


@dataclass
class QPolicy:
    """Epsilon-greedy on a Q-function; with a behaviour model and a threshold it is the BCQ policy."""

    q: MLP
    epsilon: float = 0.05
    name: str = "q"
    behaviour: MLP | None = None
    threshold: float | None = None
    simulated: bool = True

    def __post_init__(self) -> None:
        if self.epsilon < MIN_EPSILON:
            raise ValueError(
                f"epsilon must be at least {MIN_EPSILON}; a deterministic policy is never served"
            )

    def allowed(self, feats: np.ndarray) -> np.ndarray | None:
        if self.behaviour is None or self.threshold is None:
            return None
        return bcq_allowed(softmax(self.behaviour(feats)), self.threshold)

    def probs(self, feats: np.ndarray, obs: dict[str, Any] | None = None) -> np.ndarray:
        q = self.q(feats)
        return epsilon_greedy(greedy_action(q, self.allowed(feats)), q.shape[1], self.epsilon)


@dataclass
class ClonedPolicy:
    """Behaviour cloning: the softmax of the cloned logits, mixed with a uniform floor.

    `greedy=True` takes the most likely logged action instead of sampling (still epsilon-greedy).
    """

    logits: MLP
    epsilon: float = 0.05
    greedy: bool = False
    name: str = "bc"
    simulated: bool = True

    def probs(self, feats: np.ndarray, obs: dict[str, Any] | None = None) -> np.ndarray:
        z = self.logits(feats)
        if self.greedy:
            return epsilon_greedy(np.argmax(z, axis=-1), z.shape[1], max(self.epsilon, MIN_EPSILON))
        return (1.0 - self.epsilon) * softmax(z) + self.epsilon / z.shape[1]


@dataclass
class UniformPolicy:
    name: str = "uniform"

    def probs(self, feats: np.ndarray, obs: dict[str, Any] | None = None) -> np.ndarray:
        return np.full(feats.shape[:2], 1.0 / feats.shape[1])
