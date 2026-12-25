"""B2 and B3: linear contextual bandits over a candidate pool.

One parameter vector is shared by all items; an item enters through its feature vector x(request, item).
That is the only workable form with a 48,000-item catalog and a pool that changes every request.

    LinUCB    Chu, Li, Reyzin, Schapire (AISTATS 2011), Algorithm 1 (the shared-parameter form of Li et
              al., WWW 2010, arXiv 1003.0146): A = I, b = 0; theta = A^-1 b; play
              argmax theta.x + alpha sqrt(x' A^-1 x); then A += x x', b += r x.
    LinTS     Agrawal and Goyal (arXiv 1209.3352), Algorithm 1: draw mu ~ N(mu_hat, v^2 B^-1) with
              B = I + sum x x' and mu_hat = B^-1 sum x r; play argmax x.mu.
    LinGreedy ridge regression with epsilon-greedy exploration, the baseline.

B3, neural-linear (Riquelme, Tucker, Snoek, ICLR 2018, arXiv 1802.09127, section 3): Thompson sampling
with a Bayesian linear regression on the output of a frozen representation. Here the representation
is `EmbeddingFeatures`: frozen item embeddings, a user vector pooled from the history, and their
element-wise product. The plan names the two-tower's embeddings; any [n_items, d] matrix works, and
until the two-tower is trained the experiments use embeddings factorised from observed histories.
Unlike the paper there is one shared head rather than one per action, and the noise scale is fixed
rather than given an inverse-gamma prior.

Feedback is batched: `select` scores a batch of requests with the current parameters and `update`
adds the whole batch, as a service that refreshes its model every few minutes would.
"""

from __future__ import annotations

from typing import Any

import numpy as np


class LinearBandit:
    name = "linear"

    def __init__(self, dim: int, l2: float = 1.0) -> None:
        self.dim = int(dim)
        self.A = l2 * np.eye(self.dim)
        self.b = np.zeros(self.dim)
        self._inv: np.ndarray | None = None
        self.n = 0

    @property
    def A_inv(self) -> np.ndarray:
        if self._inv is None:
            self._inv = np.linalg.inv(self.A)
        return self._inv

    @property
    def theta(self) -> np.ndarray:
        return self.A_inv @ self.b

    def update(self, x: np.ndarray, r: np.ndarray) -> None:
        x = np.asarray(x, dtype=np.float64)
        self.A += x.T @ x
        self.b += x.T @ np.asarray(r, dtype=np.float64)
        self._inv = None
        self.n += len(x)

    def select(self, features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        """`features` is [B, M, F]; returns the chosen pool position per request, [B]."""
        raise NotImplementedError


class LinUCB(LinearBandit):
    name = "linucb"

    def __init__(self, dim: int, alpha: float = 1.0, l2: float = 1.0) -> None:
        super().__init__(dim, l2)
        self.alpha = float(alpha)

    def select(self, features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        mean = features @ self.theta
        width = np.sqrt(np.einsum("bmf,fg,bmg->bm", features, self.A_inv, features, optimize=True))
        return (mean + self.alpha * width).argmax(axis=1)


class LinTS(LinearBandit):
    name = "lints"

    def __init__(self, dim: int, v: float = 0.25, l2: float = 1.0) -> None:
        super().__init__(dim, l2)
        self.v = float(v)

    def select(self, features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        chol = np.linalg.cholesky(self.A_inv + 1e-12 * np.eye(self.dim))
        draws = self.theta[None, :] + self.v * rng.normal(size=(len(features), self.dim)) @ chol.T
        return np.einsum("bmf,bf->bm", features, draws, optimize=True).argmax(axis=1)


class LinGreedy(LinearBandit):
    name = "lin_greedy"

    def __init__(self, dim: int, epsilon: float = 0.05, l2: float = 1.0) -> None:
        super().__init__(dim, l2)
        self.epsilon = float(epsilon)

    def select(self, features: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        best = (features @ self.theta).argmax(axis=1)
        explore = rng.random(len(features)) < self.epsilon
        return np.where(explore, rng.integers(0, features.shape[1], len(features)), best)


# --------------------------------------------------------------------------------------
# B3: frozen embedding features
# --------------------------------------------------------------------------------------


def history_embeddings(histories: np.ndarray, n_items: int, dim: int = 16, seed: int = 0) -> np.ndarray:
    """Item embeddings factorised from observed histories ([U, H] item ids, -1 padded).

    A stand-in for a trained encoder: a truncated SVD of the user x item matrix. It uses only data a
    policy may see. Items that occur in no history get a zero vector.
    """
    import scipy.sparse as sp
    from scipy.sparse.linalg import svds

    histories = np.asarray(histories)
    rows, cols = np.nonzero(histories >= 0)
    mat = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float32), (rows, histories[rows, cols])),
        shape=(len(histories), n_items),
    )
    mat.data[:] = 1.0
    dim = int(min(dim, min(mat.shape) - 1))
    _, s, vt = svds(mat, k=dim, random_state=seed)
    emb = vt.T * np.sqrt(s)[None, :]
    norm = np.linalg.norm(emb, axis=1, keepdims=True)
    return (emb / np.maximum(norm, 1e-9) * (norm > 1e-9)).astype(np.float32)


class EmbeddingFeatures:
    """Features of (request, candidate) from frozen item embeddings: [1, user * item (d), cosine]."""

    def __init__(self, item_emb: np.ndarray) -> None:
        self.item_emb = np.asarray(item_emb, dtype=np.float64)
        self.dim = self.item_emb.shape[1] + 2

    def __call__(self, obs: dict[str, Any]) -> np.ndarray:
        cand = np.asarray(obs["candidates"], dtype=np.int64)
        history = np.asarray(obs["history"], dtype=np.int64)
        valid = history >= 0
        user = (self.item_emb[np.where(valid, history, 0)] * valid[..., None]).sum(axis=1)
        user /= np.maximum(np.linalg.norm(user, axis=1, keepdims=True), 1e-9)
        prod = user[:, None, :] * self.item_emb[cand]
        return np.concatenate([np.ones((*cand.shape, 1)), prod, prod.sum(axis=2, keepdims=True)], axis=2)
