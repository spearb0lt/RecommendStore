"""Offline evaluation of the LLM re-ranker against the same candidates without it.

    uv run --no-sync python -m reco.llm.eval_rerank --users 200

Protocol (validation period only; the test period is not read):

1. A base model is fitted on the TRAIN period. For a random pool of users with a TRAIN history and at
   least one VAL interaction, it produces its top-N candidates (seen items excluded).
2. A re-ranker can only reorder what it is given, so users whose top-N contains no VAL item cannot
   tell two orderings apart. Up to `--users` users (at most 200) are drawn from the users whose top-N
   does contain one. The share of such users in the pool is reported, so the result can be read as
   "conditional on the candidates holding a relevant item", which is what it is.
3. Each user's candidates are scored in three orders: the base model's, the LLM's when it is shown the
   candidates in base order, and the LLM's when it is shown them shuffled. The gap between the last
   two is the prompt-order effect reported by Hou et al. (ECIR 2024).

Cost is bounded: two model calls per user, a hard request cap, and a pause between calls to stay
under free-tier rate limits. The run stops early, and reports on the users it finished, when the
providers stop answering.

The public dataset is older than the models' training data, so a model may have seen these products
and reviews. Treat a lift here as an upper bound, not as evidence of online value.
"""

from __future__ import annotations

import argparse
import json
import time
from datetime import UTC, datetime
from typing import Any

import numpy as np

MAX_USERS = 200


def _metrics(hits: np.ndarray, n_rel: np.ndarray, k: int) -> dict[str, tuple[float, float, float]]:
    from reco.eval.metrics import bootstrap_ci, hitrate_at_k, mrr_at_k, ndcg_at_k, recall_at_k

    return {
        f"ndcg@{k}": bootstrap_ci(ndcg_at_k(hits, n_rel, k)),
        f"recall@{k}": bootstrap_ci(recall_at_k(hits, n_rel, k)),
        f"hitrate@{k}": bootstrap_ci(hitrate_at_k(hits, k)),
        f"mrr@{k}": bootstrap_ci(mrr_at_k(hits, k)),
    }


def run(
    users: int = 100,
    top_n: int = 20,
    k: int = 10,
    base: str = "rp3beta",
    pool: int = 6000,
    seed: int = 0,
    pause_s: float = 2.0,
    max_calls: int | None = None,
    provider: str | None = None,
) -> dict[str, Any]:
    from reco.data.store import TRAIN, VAL, Dataset
    from reco.eval.zoo import ZOO
    from reco.llm.budget import DailyBudget
    from reco.llm.cache import ResponseCache
    from reco.llm.registry import ProviderRegistry
    from reco.llm.rerank import LlmReranker
    from reco.llm.router import LlmRouter
    from reco.llm.settings import load_config
    from reco.models.base import HistoryBatch
    from reco.serving.catalog import Catalog

    users = min(int(users), MAX_USERS)
    max_calls = min(int(max_calls or 2 * users), 2 * MAX_USERS)
    rng = np.random.default_rng(seed)
    ds = Dataset.load()
    catalog = Catalog.load()
    assert catalog.n_items == ds.n_items, "catalog and dataset are from different versions"
    t0 = time.time()
    model = ZOO[base].build().fit(ds, upto=TRAIN)
    print(f"fitted {base} on TRAIN in {time.time() - t0:.1f} s", flush=True)

    hist = ds.histories(TRAIN)
    targets = ds.targets(VAL).tocsr()
    eligible = np.flatnonzero((hist.lengths() >= 3) & (np.diff(targets.indptr) > 0))
    pool_users = rng.choice(eligible, size=min(pool, len(eligible)), replace=False)

    # step 1: base candidates for the pool, in batches (a dense score row per user)
    cands: dict[int, list[int]] = {}
    for start in range(0, len(pool_users), 128):
        batch_users = pool_users[start : start + 128]
        scores = model.score(HistoryBatch.from_histories(hist, batch_users)).astype(np.float64)
        for row, u in enumerate(batch_users):
            s = scores[row]
            s[hist.of(u)] = -np.inf
            top = np.argpartition(-s, top_n)[:top_n]
            top = top[np.lexsort((top, -s[top]))]
            cands[int(u)] = [int(i) for i in top if np.isfinite(s[i])]
    relevant = {u: set(targets.indices[targets.indptr[u] : targets.indptr[u + 1]].tolist()) for u in cands}
    recallable = [u for u in cands if len(cands[u]) == top_n and relevant[u] & set(cands[u])]
    share = len(recallable) / max(len(cands), 1)
    chosen = [int(u) for u in rng.permutation(recallable)[:users]]
    print(
        f"pool {len(cands)} users; {len(recallable)} ({share:.1%}) have a VAL item in the base top {top_n}; "
        f"evaluating {len(chosen)}",
        flush=True,
    )

    # step 2: the re-ranker, with its own request cap (it does not touch the API's daily budget)
    config = load_config()
    registry = ProviderRegistry(config)
    if provider:
        wanted = [p.strip() for p in provider.split(",") if p.strip() in registry.providers]
        registry.order = wanted or registry.order
    router = LlmRouter(registry, DailyBudget(max_calls, 10**9), config)
    reranker = LlmReranker(
        router,
        ResponseCache(),
        top_n=top_n,
        max_tokens=int(config.full.get("rerank_max_tokens", 400)),
        timeout_s=40.0,
        history=int(config.full.get("rerank_history", 10)),
    )
    rows: list[dict[str, Any]] = []
    failures = 0
    providers: dict[str, int] = {}
    for n, u in enumerate(chosen, start=1):
        history = hist.of(u).tolist()
        base_order = cands[u]
        outcomes = {}
        for label, shuffle in (("llm_base_order", False), ("llm_shuffled", True)):
            outcome = reranker.rerank(base_order, history, catalog, mode="full", shuffle=shuffle)
            outcomes[label] = outcome
            if outcome.provider:
                providers[outcome.provider] = providers.get(outcome.provider, 0) + 1
            time.sleep(pause_s)
        if not all(o.applied for o in outcomes.values()):
            failures += 1
            reasons = sorted({o.reason or "" for o in outcomes.values() if not o.applied})
            print(f"  user {n}: skipped ({', '.join(reasons)})", flush=True)
            if failures >= 8 and failures > len(rows):
                print("stopping: the providers are not answering", flush=True)
                break
            if router.budget.exhausted():
                break
            continue
        rows.append(
            {
                "user": u,
                "relevant": relevant[u],
                "base": base_order,
                "llm_base_order": outcomes["llm_base_order"].order,
                "llm_shuffled": outcomes["llm_shuffled"].order,
            }
        )
        if n % 10 == 0:
            print(f"  {n}/{len(chosen)} users, {router.calls} calls", flush=True)
        if router.budget.exhausted():
            print("stopping: request cap reached", flush=True)
            break

    # step 3: metrics on the users that completed all three orderings
    result: dict[str, Any] = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "split": "val (base model fitted on train)",
        "base_model": base,
        "top_n": top_n,
        "k": k,
        "pool_users": len(cands),
        "recallable_share": round(share, 4),
        "users_requested": len(chosen),
        "users_evaluated": len(rows),
        "users_skipped": failures,
        "llm_calls": router.calls,
        "providers": providers,
        "note": (
            "Users are sampled from those whose base top-N contains a validation item, so absolute values "
            "are conditional on that. The dataset may be in the models' training data: read lifts as an "
            "upper bound."
        ),
        "conditions": {},
    }
    if rows:
        n_rel = np.array([len(r["relevant"]) for r in rows])
        pop = catalog.popularity
        for label in ("base", "llm_base_order", "llm_shuffled"):
            hits = np.array([[i in r["relevant"] for i in r[label]] for r in rows], dtype=bool)
            metrics = _metrics(hits, n_rel, k)
            result["conditions"][label] = {
                **{
                    m: {"value": round(v, 4), "ci_low": round(lo, 4), "ci_high": round(hi, 4)}
                    for m, (v, lo, hi) in metrics.items()
                },
                "mean_popularity_top_k": round(float(np.mean([pop[r[label][:k]].mean() for r in rows])), 4),
            }
        same = [len(set(r["llm_base_order"][:k]) & set(r["llm_shuffled"][:k])) / k for r in rows]
        kept = [len(set(r["llm_base_order"][:k]) & set(r["base"][:k])) / k for r in rows]
        kept_shuffled = [len(set(r["llm_shuffled"][:k]) & set(r["base"][:k])) / k for r in rows]
        result["order_effect"] = {
            f"top{k}_overlap_llm_base_order_vs_llm_shuffled": round(float(np.mean(same)), 4),
            f"top{k}_overlap_llm_base_order_vs_base": round(float(np.mean(kept)), 4),
            f"top{k}_overlap_llm_shuffled_vs_base": round(float(np.mean(kept_shuffled)), 4),
        }
    registry.close()
    return result


def render(result: dict[str, Any]) -> str:
    k = result["k"]
    lines = [
        f"LLM re-ranker vs the same candidates ({result['base_model']} top {result['top_n']}, {result['split']})",
        f"users evaluated: {result['users_evaluated']} of {result['users_requested']} "
        f"(skipped {result['users_skipped']}); model calls: {result['llm_calls']}; providers: {result['providers']}",
        f"share of pool users with a relevant item in the candidates: {result['recallable_share']:.1%}",
        "",
        f"{'condition':<18}{'ndcg@' + str(k):>22}{'recall@' + str(k):>22}{'hitrate@' + str(k):>22}{'mrr@' + str(k):>22}{'mean pop':>10}",
    ]
    for label, c in result["conditions"].items():
        cells = "".join(
            f"{c[m]['value']:.4f} [{c[m]['ci_low']:.3f}, {c[m]['ci_high']:.3f}]".rjust(22)
            for m in (f"ndcg@{k}", f"recall@{k}", f"hitrate@{k}", f"mrr@{k}")
        )
        lines.append(f"{label:<18}{cells}{c['mean_popularity_top_k']:>10.3f}")
    for name, value in (result.get("order_effect") or {}).items():
        lines.append(f"{name}: {value:.3f}")
    return "\n".join(lines)


def main() -> int:
    from reco import config

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--users", type=int, default=100, help=f"users to evaluate (at most {MAX_USERS})")
    ap.add_argument("--top-n", type=int, default=20)
    ap.add_argument("--k", type=int, default=10)
    ap.add_argument("--base", default="rp3beta")
    ap.add_argument(
        "--pool", type=int, default=6000, help="users scored by the base model to find the sample"
    )
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pause", type=float, default=2.0, help="seconds between model calls")
    ap.add_argument("--max-calls", type=int, default=None)
    ap.add_argument("--provider", default=None, help="provider ids to use, in order, comma-separated")
    args = ap.parse_args()
    result = run(
        args.users,
        args.top_n,
        args.k,
        args.base,
        args.pool,
        args.seed,
        args.pause,
        args.max_calls,
        args.provider,
    )
    out = config.ARTIFACTS / "eval" / "llm_rerank.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(render(result))
    print(f"written to artifacts/eval/{out.name}")
    return 0 if result["users_evaluated"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
