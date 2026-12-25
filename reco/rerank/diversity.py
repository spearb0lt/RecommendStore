"""Re-rankers that trade relevance against something else in the list: similarity between items
(MMR, DPP), fidelity to the shopper's own category mix (calibration), exposure of the catalog's
head, and simple business rules.

Every function has the signature of `reco.rerank.rules.RerankFn`: it receives the candidate pool
best first and returns it reordered with non-increasing scores. Only the first `window` positions
are optimised (the part of the pool a slate is realistically drawn from); the rest keeps its order.

Similarity comes from `ctx["vectors"]`, a matrix of unit item vectors (the text embeddings when
they are loaded). Without it, similarity is read off the catalog: same leaf category, same
level-1 category, same brand.
"""

from __future__ import annotations

import numpy as np

from reco.explore.sampler import scale_scores
from reco.serving.catalog import Catalog


def _window(ids: np.ndarray, ctx: dict, factor: int = 3) -> int:
    return int(min(len(ids), max(int(ctx.get("k", 12)) * factor, int(ctx.get("window", 0)))))


def _monotone(values: np.ndarray) -> np.ndarray:
    return np.minimum.accumulate(values)


def _finish(
    ids: np.ndarray, base: np.ndarray, order: list[int], value: list[float]
) -> tuple[np.ndarray, np.ndarray]:
    """Chosen positions first (with their objective values), then the untouched tail.

    The tail's scores are shifted below the chosen block so the whole vector stays non-increasing.
    """
    chosen = np.asarray(order, dtype=np.int64)
    rest = np.setdiff1d(np.arange(len(ids)), chosen, assume_unique=True)
    head_scores = _monotone(np.asarray(value, dtype=np.float64))
    if len(rest) == 0:
        return ids[chosen], head_scores
    tail = base[rest]
    floor = float(head_scores[-1]) if len(head_scores) else 0.0
    tail = tail - (float(tail.max()) - floor) - 1e-6 if len(tail) else tail
    return np.concatenate([ids[chosen], ids[rest]]), np.concatenate([head_scores, _monotone(tail)])


# Re-rankers that compare items with each other. The engine loads the item vectors only for a policy
# that runs one of these: they are 70 MB that a deployment on a small host need not hold.
USES_VECTORS = frozenset({"mmr", "dpp"})


def similarity(ids: np.ndarray, catalog: Catalog, ctx: dict) -> np.ndarray:
    """Pairwise similarity in [0, 1] between the given items, with ones on the diagonal."""
    vectors = ctx.get("vectors")
    if vectors is not None:
        v = np.asarray(vectors[ids], dtype=np.float64)
        known = np.linalg.norm(v, axis=1) > 1e-6
        if known.all():
            return np.clip((1.0 + v @ v.T) / 2.0, 0.0, 1.0)
    cats, l1 = catalog.cat[ids], catalog.cat_l1[ids]
    brands = np.array([catalog.brand[int(i)].lower() for i in ids], dtype=object)
    sim = 0.45 * (l1[:, None] == l1[None, :]) + 0.35 * (cats[:, None] == cats[None, :])
    sim = sim + 0.2 * ((brands[:, None] == brands[None, :]) & (brands[:, None] != ""))
    np.fill_diagonal(sim, 1.0)
    return sim.astype(np.float64)


def mmr(ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    """Maximal marginal relevance (Carbonell & Goldstein, SIGIR 1998):

    next = argmax  lam * relevance(i) - (1 - lam) * max over chosen j of similarity(i, j)
    """
    n = _window(ids, ctx)
    if n <= 2:
        return ids, scores
    lam = float(ctx.get("mmr_lambda", 0.7))
    base = scale_scores(scores)
    rel = base[:n]
    sim = similarity(ids[:n], catalog, ctx)
    np.fill_diagonal(sim, 0.0)
    alive = np.ones(n, dtype=bool)
    closest = np.zeros(n)
    order: list[int] = []
    value: list[float] = []
    for _ in range(n):
        gain = np.where(alive, lam * rel - (1.0 - lam) * closest, -np.inf)
        pick = int(np.argmax(gain))
        order.append(pick)
        value.append(float(gain[pick]))
        alive[pick] = False
        closest = np.maximum(closest, sim[pick])
    return _finish(ids, base, order, value)


def dpp(ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict) -> tuple[np.ndarray, np.ndarray]:
    """Greedy MAP inference for a determinantal point process (Chen et al., NeurIPS 2018).

    Kernel L = diag(q) S diag(q) with quality q = exp(theta * relevance) and similarity S. Each step
    adds the item with the largest increase in log det(L_chosen); the incremental Cholesky update of
    the paper makes one step O(window * chosen).
    """
    n = _window(ids, ctx)
    if n <= 2:
        return ids, scores
    theta = float(ctx.get("dpp_theta", 2.0))
    base = scale_scores(scores)
    quality = np.exp(theta * base[:n])
    sim = similarity(ids[:n], catalog, ctx)
    kernel = quality[:, None] * sim * quality[None, :] + 1e-9 * np.eye(n)
    cis = np.zeros((n, n))
    d2 = np.diag(kernel).copy()
    alive = np.ones(n, dtype=bool)
    order: list[int] = []
    value: list[float] = []
    for step in range(n):
        gain = np.where(alive & (d2 > 1e-12), d2, -np.inf)
        pick = int(np.argmax(gain))
        if not np.isfinite(gain[pick]):
            break  # the remaining items add no volume; they keep their relevance order
        order.append(pick)
        value.append(float(np.log(d2[pick])))
        alive[pick] = False
        root = np.sqrt(d2[pick])
        e = (kernel[pick] - cis[:step].T @ cis[:step, pick]) / root
        cis[step] = e
        d2 = d2 - e**2
    leftover = [i for i in range(n) if alive[i]]
    order += leftover
    low = (value[-1] if value else 0.0) - 1.0
    value += [low - 1e-6 * (j + 1) for j in range(len(leftover))]
    return _finish(ids, base, order, value)


def calibrate(
    ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Calibrated recommendations (Steck, RecSys 2018): greedily maximise

        (1 - lam) * sum of relevance  -  lam * KL(p || q~)

    where p is the level-1 category mix of the shopper's history, q the mix of the list so far and
    q~ = (1 - a) q + a p keeps the divergence finite. With no history there is nothing to match.
    """
    history = [int(h) for h in (ctx.get("history") or []) if 0 <= int(h) < catalog.n_items]
    n = _window(ids, ctx)
    if n <= 2 or not history:
        return ids, scores
    lam = float(ctx.get("calibration_lambda", 0.5))
    smooth = 0.01
    base = scale_scores(scores)
    rel = base[:n]
    groups, inverse = np.unique(
        np.concatenate([catalog.cat_l1[history], catalog.cat_l1[ids[:n]]]), return_inverse=True
    )
    hist_g, cand_g = inverse[: len(history)], inverse[len(history) :]
    p = np.bincount(hist_g, minlength=len(groups)).astype(np.float64)
    p /= p.sum()
    support = p > 0

    def divergence(counts: np.ndarray, size: int) -> float:
        q = counts / max(size, 1)
        mixed = (1.0 - smooth) * q + smooth * p
        return float(np.sum(p[support] * np.log(p[support] / mixed[support])))

    counts = np.zeros(len(groups))
    alive = np.ones(n, dtype=bool)
    order: list[int] = []
    value: list[float] = []
    total_rel = 0.0
    for size in range(1, n + 1):
        best, best_val = -1, -np.inf
        tried: dict[int, float] = {}
        for i in np.flatnonzero(alive):
            g = int(cand_g[i])
            if g not in tried:
                counts[g] += 1
                tried[g] = divergence(counts, size)
                counts[g] -= 1
            # relevance is averaged so both terms stay on the same scale as the list grows
            val = (1.0 - lam) * (total_rel + rel[i]) / size - lam * tried[g]
            if val > best_val:
                best, best_val = int(i), val
        order.append(best)
        value.append(best_val)
        alive[best] = False
        counts[cand_g[best]] += 1
        total_rel += rel[best]
    # the objective is not monotone in list length; report relevance-like, non-increasing scores
    return _finish(ids, base, order, list(1.0 - np.arange(len(order)) / max(len(order), 1)))


def exposure_cap(
    ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Cap the share of exposure that the head of the catalog receives in the first k positions.

    Exposure of position r is 1 / log2(r + 2), the DCG discount, as in Singh & Joachims (KDD 2018).
    The "head" is the `head_quantile` most-interacted share of the catalog. Items are placed in
    relevance order; a head item that would push head exposure above the cap waits until the first
    k positions are filled.
    """
    k = int(min(len(ids), ctx.get("k", 12)))
    if k <= 1:
        return ids, scores
    cap = float(ctx.get("head_exposure_cap", 0.6))
    threshold = float(np.quantile(catalog.popularity, float(ctx.get("head_quantile", 0.9))))
    is_head = catalog.popularity[ids] >= threshold
    weight = 1.0 / np.log2(np.arange(k) + 2.0)
    budget = cap * float(weight.sum())
    used, front, held = 0.0, [], []
    for i in range(len(ids)):
        if len(front) >= k:
            break
        w = float(weight[len(front)])
        if is_head[i] and used + w > budget + 1e-12:
            held.append(i)
            continue
        if is_head[i]:
            used += w
        front.append(i)
    placed = set(front) | set(held)
    rest = sorted(held + [i for i in range(len(ids)) if i not in placed])
    if len(front) < k:  # not enough tail candidates: the cap cannot be met, fill with what is left
        front, rest = front + rest[: k - len(front)], rest[k - len(front) :]
    order = np.asarray(front + rest, dtype=np.int64)
    return ids[order], np.asarray(scores, dtype=np.float64)  # positions keep their scores


def business_rules(
    ids: np.ndarray, scores: np.ndarray, catalog: Catalog, ctx: dict
) -> tuple[np.ndarray, np.ndarray]:
    """Rules a merchandiser would set: an optional price ceiling, and at most `max_per_brand` items
    of one brand.

    These are constraints, not preferences, so they are applied to the candidate pool itself: an item
    that breaks a rule is removed, and the exploration layer, which samples from the pool, can then
    never bring it back. Only when fewer than k items satisfy the rules are the best rule-breakers
    appended, so that the slate can still be filled. The result is therefore a subset of the input,
    in the input order, and positions keep their scores.
    """
    k = int(min(len(ids), ctx.get("k", 12)))
    limit = int(ctx.get("max_per_brand", 2))
    ceiling = ctx.get("price_ceiling")
    seen: dict[str, int] = {}
    kept, dropped = [], []
    for i, item in enumerate(ids):
        brand = catalog.brand[int(item)].lower()
        price = float(catalog.price[int(item)])
        too_dear = ceiling is not None and np.isfinite(price) and price > float(ceiling)
        crowded = bool(brand) and seen.get(brand, 0) >= limit
        if too_dear or crowded:
            dropped.append(i)
            continue
        kept.append(i)
        if brand:
            seen[brand] = seen.get(brand, 0) + 1
    if len(kept) < k:
        kept = kept + dropped[: k - len(kept)]
    order = np.asarray(kept, dtype=np.int64)
    return ids[order], np.asarray(scores, dtype=np.float64)[: len(order)]
