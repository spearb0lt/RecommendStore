"""Small reward models for the direct method and the doubly robust estimators (NumPy only).

The models are deliberately simple (ridge and logistic regression on a handful of features): the
doubly robust estimators stay unbiased with a wrong reward model, and a model that can be wrong in a
controlled way is what the validation needs. All fits are cross-fitted: the model that scores a row
was trained on the other folds, so the reward model is independent of the rows it corrects, which is
the condition under which Dudik et al. (ICML 2011) and Kiyohara et al. (WSDM 2022) prove
unbiasedness.
"""

from __future__ import annotations

import numpy as np


def fit_ridge(
    x: np.ndarray, y: np.ndarray, l2: float = 1.0, sample_weight: np.ndarray | None = None
) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xw = x if sample_weight is None else x * np.asarray(sample_weight, dtype=np.float64)[:, None]
    gram = xw.T @ x + l2 * np.eye(x.shape[1])
    return np.linalg.solve(gram, xw.T @ y)


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -35.0, 35.0)))


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    l2: float = 1.0,
    sample_weight: np.ndarray | None = None,
    n_iter: int = 30,
    tol: float = 1e-8,
) -> np.ndarray:
    """L2-penalised logistic regression by Newton's method. `y` may be any value in [0, 1]."""
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    sw = np.ones(len(y)) if sample_weight is None else np.asarray(sample_weight, dtype=np.float64)
    beta = np.zeros(x.shape[1])
    eye = l2 * np.eye(x.shape[1])
    for _ in range(n_iter):
        p = _sigmoid(x @ beta)
        grad = x.T @ (sw * (y - p)) - l2 * beta
        hess = (x * (sw * p * (1.0 - p))[:, None]).T @ x + eye
        step = np.linalg.solve(hess, grad)
        beta += step
        if float(np.abs(step).max()) < tol:
            break
    return beta


def fold_ids(n: int, n_folds: int, seed: int = 0) -> np.ndarray:
    ids = np.arange(n) % max(n_folds, 1)
    np.random.default_rng(seed).shuffle(ids)
    return ids


def crossfit_q(
    features: np.ndarray,
    action: np.ndarray,
    reward: np.ndarray,
    kind: str = "logistic",
    n_folds: int = 2,
    l2: float = 1.0,
    seed: int = 0,
) -> np.ndarray:
    """Reward model q(x, a) for every action of every row, [n, actions].

    `features` is [n, actions, F]: one feature vector per (row, action). The model is fitted on the
    logged (row, logged action, reward) triples of the other folds.
    """
    features = np.asarray(features, dtype=np.float64)
    n = len(features)
    rows = np.arange(n)
    action = np.asarray(action, dtype=np.int64)
    folds = fold_ids(n, n_folds, seed)
    q = np.empty(features.shape[:2], dtype=np.float64)
    for f in range(max(n_folds, 1)):
        test = folds == f
        train = ~test if n_folds > 1 else test
        x, y = features[rows[train], action[train]], np.asarray(reward, dtype=np.float64)[train]
        if kind == "logistic":
            q[test] = _sigmoid(features[test] @ fit_logistic(x, y, l2))
        else:
            q[test] = features[test] @ fit_ridge(x, y, l2)
    return q


def crossfit_cascade_q(
    features: np.ndarray,
    order: np.ndarray,
    reward: np.ndarray,
    target_conditional: np.ndarray,
    prefix_weight: np.ndarray | None = None,
    n_folds: int = 2,
    l2: float = 1.0,
    weight_clip: float = 20.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Q functions for Cascade-DR (Kiyohara et al., WSDM 2022, section 3.1), fitted backwards.

    Q_k(x, a) predicts the reward collected from position k to the end when item a is shown at
    position k and the target policy fills the positions after it:

        Q_k  <-  argmin  E_n[ w_1:k ( Q_k(x, a_k) - (r_k + E_{a' ~ pi_e(.|x, a_1:k)} Q_k+1(x, a')) )^2 ],   Q_K+1 = 0.

    The model is one ridge regression per position on the features of the item at that position; it
    does not look at the items before it. That makes it a deliberately imperfect Q, which Cascade-DR
    tolerates. The loss weights are the importance weights of the paper, clipped at `weight_clip`
    for numerical stability (the clipping changes the fit, not the unbiasedness of the estimator).

    features            [n, pool, F]
    order               [n, K] logged positions in the pool
    reward              [n, K]
    target_conditional  [n, K, pool]: the target policy's distribution at position k given the logged
                        items before k (zero for items already used)
    prefix_weight       [n, K] products of the first k conditional ratios, or None for an unweighted fit

    Returns (q_logged [n, K], q_expected [n, K]).
    """
    features = np.asarray(features, dtype=np.float64)
    order = np.asarray(order, dtype=np.int64)
    reward = np.asarray(reward, dtype=np.float64)
    n, k = order.shape
    rows = np.arange(n)
    folds = fold_ids(n, n_folds, seed)
    q_logged = np.empty((n, k), dtype=np.float64)
    q_expected = np.empty((n, k), dtype=np.float64)
    for f in range(max(n_folds, 1)):
        test = folds == f
        train = ~test if n_folds > 1 else test
        tr = rows[train]
        nxt = np.zeros(len(tr))
        for j in range(k - 1, -1, -1):
            sw = None if prefix_weight is None else np.minimum(prefix_weight[tr, j], weight_clip)
            coef = fit_ridge(features[tr, order[tr, j]], reward[tr, j] + nxt, l2, sw)
            nxt = (target_conditional[tr, j] * (features[tr] @ coef)).sum(axis=1)
            q_all = features[test] @ coef
            q_logged[test, j] = q_all[np.arange(q_all.shape[0]), order[test, j]]
            q_expected[test, j] = (target_conditional[test, j] * q_all).sum(axis=1)
    return q_logged, q_expected
