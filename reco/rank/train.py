"""Training and evaluating the ranker without leaking the label period into its features.

    period            TRAIN                     VAL                         TEST
    retrievers        fitted here
    item table        cut at the end of TRAIN
    ranker labels                               what each user did here
    report                                      held-out users only         scored once

  1. Retrievers fitted on TRAIN only (`artifacts/models_train`) propose candidates for users who
     were active in VAL. A candidate is positive when the user interacted with it in VAL.
  2. The users are split once into a fitting part and a held-out part. Boosting stops on the
     held-out part, and the same part gives the ranker's validation row.
  3. The final booster is refitted on both parts for the chosen number of rounds.
  4. For TEST, and for serving, the ranker runs on top of the retrievers fitted on TRAIN+VAL with the
     item table cut at the end of VAL. That is the first time the ranker meets the test period.

The validation row is scored on held-out users of the same period the labels come from. It is
user-disjoint but not time-disjoint, so it flatters the ranker next to the other models' validation
rows; the test row is the comparable one. Both rows say so in their notes.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from reco import config
from reco.data.store import TEST, VAL, Dataset
from reco.eval import tracking
from reco.eval.evaluator import EvalConfig, evaluate
from reco.eval.runner import EVAL_DIR, MODEL_DIR, MODEL_TRAIN_DIR, _log, _plain, save_result
from reco.models import load_model
from reco.models.base import HistoryBatch, Recommender
from reco.rank import features as F
from reco.rank.ltr import LTRRanker

# Retrievers the ranker draws from when their artifacts exist, with the list length taken from each.
DEFAULT_SOURCES: tuple[tuple[str, int], ...] = (
    ("rp3beta", 150),
    ("ease", 150),
    ("itemknn", 100),
    ("copurchase", 100),
    ("als", 100),
    ("sasrec", 150),
    ("gru4rec", 100),
    ("twotower", 150),
    ("multvae", 100),
    ("bpr", 100),
    ("lightgcn", 100),
    ("text_emb", 100),
    ("trending", 50),
    ("popular", 50),
)

BOOST_DEFAULTS: dict[str, Any] = {
    "learning_rate": 0.05,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "feature_fraction": 0.8,
    "lambda_l2": 1.0,
    "lambdarank_truncation_level": 30,
}


def _space(rng: np.random.Generator) -> dict[str, Any]:
    return {
        "learning_rate": float(np.exp(rng.uniform(np.log(0.02), np.log(0.15)))),
        "num_leaves": int(rng.choice([15, 31, 63, 127])),
        "min_data_in_leaf": int(rng.choice([20, 50, 100, 200])),
        "feature_fraction": float(rng.uniform(0.5, 1.0)),
        "lambda_l2": float(np.exp(rng.uniform(np.log(0.01), np.log(30.0)))),
        "lambdarank_truncation_level": int(rng.choice([15, 30, 50])),
    }


@dataclass
class RankingSet:
    """Feature rows grouped by user, for LightGBM's ranking objective."""

    X: np.ndarray
    y: np.ndarray
    group: np.ndarray  # rows per user, in order
    users: np.ndarray  # the user of each group
    n_users: int  # users looked at, including those with no positive among their candidates
    n_targets: int  # label-period interactions of those users
    n_targets_retrieved: int  # of which some retriever proposed the item
    n_candidates: int  # candidates before negatives were sampled down

    @property
    def candidate_recall(self) -> float:
        return self.n_targets_retrieved / max(self.n_targets, 1)

    @property
    def users_with_positive(self) -> float:
        return len(self.group) / max(self.n_users, 1)


def collect(
    ranker: LTRRanker,
    ds: Dataset,
    label_split: int,
    users: np.ndarray,
    max_neg: int = 80,
    seed: int = 0,
    batch_size: int = 512,
    max_history: int = 200,
    label: str = "",
) -> RankingSet:
    """Candidates and labels for `users`: all positives and up to `max_neg` random negatives each.

    A user none of whose label-period items was retrieved has nothing to teach a ranking loss and
    is left out of the rows (and counted, because that share is the ceiling the retrievers set).
    """
    hist = ds.histories(label_split - 1)
    targets = ds.targets(label_split)
    now_ms = ds.cut_ts(label_split - 1)
    rng = np.random.default_rng(seed)
    Xs: list[np.ndarray] = []
    ys: list[np.ndarray] = []
    group: list[int] = []
    kept_users: list[int] = []
    n_targets = n_hit = n_cands = 0
    t0 = time.time()
    for start in range(0, len(users), batch_size):
        chunk = users[start : start + batch_size]
        batch = HistoryBatch.from_histories(hist, chunk, max_len=max_history, now_ms=now_ms)
        for row, (cands, lists) in enumerate(ranker.candidates(batch)):
            u = int(chunk[row])
            wanted = targets.indices[targets.indptr[u] : targets.indptr[u + 1]]
            n_targets += len(wanted)
            if len(cands) == 0:
                continue
            cands = cands[~np.isin(cands, hist.of(u))]  # the batch holds a truncated history
            n_cands += len(cands)
            pos = np.isin(cands, wanted)
            n_pos = int(pos.sum())
            n_hit += n_pos
            if n_pos == 0 or n_pos == len(cands):
                continue
            neg = np.flatnonzero(~pos)
            if len(neg) > max_neg:
                neg = rng.choice(neg, max_neg, replace=False)
            keep = np.sort(np.concatenate([np.flatnonzero(pos), neg]))
            Xs.append(ranker.features(batch.items[row], cands[keep], lists))
            ys.append(pos[keep].astype(np.int8))
            group.append(len(keep))
            kept_users.append(u)
        done = min(start + batch_size, len(users))
        if (start // batch_size) % 20 == 0 or done == len(users):
            _log(
                f"ltr {label}: {done:,}/{len(users):,} users, {len(group):,} with a retrieved positive "
                f"({time.time() - t0:.0f}s)"
            )
    n_feat = len(ranker.feature_names)
    return RankingSet(
        X=np.concatenate(Xs) if Xs else np.empty((0, n_feat), dtype=np.float32),
        y=np.concatenate(ys) if ys else np.empty(0, dtype=np.int8),
        group=np.asarray(group, dtype=np.int64),
        users=np.asarray(kept_users, dtype=np.int64),
        n_users=len(users),
        n_targets=int(n_targets),
        n_targets_retrieved=int(n_hit),
        n_candidates=int(n_cands),
    )


def _lgb_dataset(data: RankingSet, names: list[str], reference: Any = None) -> Any:
    import lightgbm as lgb

    return lgb.Dataset(
        data.X,
        label=data.y,
        group=data.group,
        feature_name=names,
        categorical_feature=[n for n in F.CATEGORICAL if n in names],
        reference=reference,
        free_raw_data=False,
    )


def _params(boost: dict[str, Any], seed: int, threads: int) -> dict[str, Any]:
    return {
        **boost,
        "objective": "lambdarank",
        "metric": "ndcg",
        "eval_at": [10],
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "verbose": -1,
        "seed": seed,
        "num_threads": threads,
        "force_row_wise": True,
    }


def boost(
    fit: RankingSet,
    stop_on: RankingSet | None,
    names: list[str],
    boost_params: dict[str, Any],
    rounds: int = 800,
    patience: int = 40,
    seed: int = 0,
    threads: int = 8,
) -> tuple[Any, int, float | None]:
    """One booster. With `stop_on`, boosting stops when its NDCG@10 stops improving."""
    import lightgbm as lgb

    dtrain = _lgb_dataset(fit, names)
    params = _params(boost_params, seed, threads)
    if stop_on is None or len(stop_on.group) == 0:
        return lgb.train(params, dtrain, num_boost_round=rounds), rounds, None
    booster = lgb.train(
        params,
        dtrain,
        num_boost_round=rounds,
        valid_sets=[_lgb_dataset(stop_on, names, reference=dtrain)],
        valid_names=["held_out"],
        callbacks=[lgb.early_stopping(patience, verbose=False)],
    )
    best = int(booster.best_iteration or rounds)
    return booster, best, float(booster.best_score["held_out"]["ndcg@10"])


def _merge(a: RankingSet, b: RankingSet) -> RankingSet:
    return RankingSet(
        X=np.concatenate([a.X, b.X]),
        y=np.concatenate([a.y, b.y]),
        group=np.concatenate([a.group, b.group]),
        users=np.concatenate([a.users, b.users]),
        n_users=a.n_users + b.n_users,
        n_targets=a.n_targets + b.n_targets,
        n_targets_retrieved=a.n_targets_retrieved + b.n_targets_retrieved,
        n_candidates=a.n_candidates + b.n_candidates,
    )


def label_users(ds: Dataset, label_split: int, max_users: int | None, seed: int = 0) -> np.ndarray:
    """Users with a history before the label period and at least one interaction inside it."""
    hist_len = ds.histories(label_split - 1).lengths()
    n_targets = np.asarray(ds.targets(label_split).sum(axis=1)).ravel()
    users = np.flatnonzero((hist_len > 0) & (n_targets > 0))
    if max_users is not None and len(users) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(users, max_users, replace=False))
    return users


def fit_ranker(
    ranker: LTRRanker,
    ds: Dataset,
    label_split: int = VAL,
    max_users: int | None = 120_000,
    holdout: float = 0.15,
    trials: int = 6,
    max_neg: int = 80,
    rounds: int = 800,
    brands: Sequence[str] | None = None,
    seed: int = 0,
    threads: int = 8,
) -> dict[str, Any]:
    """Steps 1 and 2 of the module docstring. Leaves the ranker holding the booster fitted on the
    fitting part only; `refit_all` then produces the final one. Returns the report both need."""
    ranker.table = F.ItemTable.build(ds, label_split - 1, brands=brands)
    ranker.n_items = ds.n_items
    if ranker.params.get("text_model") and ranker.vectors() is None:
        # no text vectors to learn from: the saved ranker must not claim it needs them to serve
        ranker.params["text_model"] = None
    users = label_users(ds, label_split, max_users, seed)
    rng = np.random.default_rng(seed + 1)
    held = np.zeros(len(users), dtype=bool)
    held[rng.choice(len(users), round(len(users) * holdout), replace=False)] = True
    fit_users, held_users = users[~held], users[held]

    fit_set = collect(ranker, ds, label_split, fit_users, max_neg=max_neg, seed=seed, label="fit")
    held_set = collect(ranker, ds, label_split, held_users, max_neg=max_neg, seed=seed + 7, label="held-out")
    if len(fit_set.group) == 0:
        raise RuntimeError("no user has a retrieved positive: the ranker has nothing to learn from")
    names = ranker.feature_names

    search = np.random.default_rng(seed + 2)
    tried: list[dict[str, Any]] = []
    best: tuple[float, Any, int, dict[str, Any]] | None = None
    for t in range(max(1, trials)):
        params = dict(BOOST_DEFAULTS) if t == 0 else _space(search)
        t0 = time.time()
        booster, n_rounds, value = boost(fit_set, held_set, names, params, rounds, seed=seed, threads=threads)
        value = float(value if value is not None else 0.0)
        tried.append(
            {
                "trial": t,
                "params": _plain(params),
                "ndcg@10": value,
                "rounds": n_rounds,
                "seconds": round(time.time() - t0, 1),
            }
        )
        _log(f"ltr trial {t}: held-out ndcg@10={value:.4f} at {n_rounds} rounds ({tried[-1]['seconds']}s)")
        if best is None or value > best[0]:
            best = (value, booster, n_rounds, params)
    assert best is not None
    ranker.booster = best[1]
    ranker.params["boost"] = _plain(best[3])
    ranker.params["rounds"] = int(best[2])
    gain = ranker.booster.feature_importance(importance_type="gain", iteration=best[2])
    total = float(gain.sum()) or 1.0
    return {
        "label_split": label_split,
        "sources": ranker.source_names,
        "fit_users": fit_users,
        "held_users": held_users,
        "fit_set": fit_set,
        "held_set": held_set,
        "trials": tried,
        "best": {"ndcg@10": best[0], "rounds": int(best[2]), "params": _plain(best[3])},
        "importance": sorted(
            (
                {"feature": n, "label": F.label(n), "gain_share": float(g) / total}
                for n, g in zip(names, gain, strict=True)
            ),
            key=lambda r: -r["gain_share"],
        ),
        "candidates": {
            "users": fit_set.n_users + held_set.n_users,
            "users_with_retrieved_positive": (len(fit_set.group) + len(held_set.group))
            / max(fit_set.n_users + held_set.n_users, 1),
            "target_recall": (fit_set.n_targets_retrieved + held_set.n_targets_retrieved)
            / max(fit_set.n_targets + held_set.n_targets, 1),
            "mean_candidates": (fit_set.n_candidates + held_set.n_candidates)
            / max(fit_set.n_users + held_set.n_users, 1),
            "rows": len(fit_set.y) + len(held_set.y),
        },
    }


def refit_all(ranker: LTRRanker, report: dict[str, Any], seed: int = 0, threads: int = 8) -> None:
    """Step 3: the final booster, on the fitting and held-out parts together, for the chosen rounds."""
    both = _merge(report["fit_set"], report["held_set"])
    ranker.booster, _, _ = boost(
        both, None, ranker.feature_names, ranker.params["boost"], rounds=int(ranker.params["rounds"]),
        seed=seed, threads=threads,
    )  # fmt: skip


# --------------------------------------------------------------------------------------
# the whole protocol, as the `reco rank train` command runs it
# --------------------------------------------------------------------------------------


class _Store:
    """Loads models from the first directory that has them, once."""

    def __init__(self, *roots: Path) -> None:
        self.roots = roots
        self._models: dict[str, Recommender | None] = {}

    def has(self, name: str) -> bool:
        return any((root / name / "model.json").is_file() for root in self.roots)

    def get(self, name: str) -> Recommender | None:
        if name not in self._models:
            self._models[name] = next(
                (load_model(root / name) for root in self.roots if (root / name / "model.json").is_file()),
                None,
            )
        return self._models[name]


def prepare_sources(ds: Dataset, names: Sequence[str]) -> list[str]:
    """Make sure a TRAIN-only copy exists for each classical retriever. Returns what was fitted.

    Neural retrievers are saved by the training runner; this only covers models that fit in seconds.
    """
    from reco.data.store import TRAIN
    from reco.eval.zoo import ZOO

    fitted = []
    for name in names:
        if name not in ZOO or (MODEL_TRAIN_DIR / name / "model.json").is_file():
            continue
        if not (MODEL_DIR / name / "model.json").is_file():
            continue  # never evaluated, so not part of the store
        t0 = time.time()
        model = ZOO[name].build().fit(ds, upto=TRAIN)
        model.meta.update(trained_upto="train", dataset_version=ds.version)
        model.save(MODEL_TRAIN_DIR / name)
        fitted.append(name)
        _log(f"ltr: fitted {name} on the training period ({time.time() - t0:.0f}s)")
    return fitted


def train_and_evaluate(
    ds: Dataset,
    sources: Sequence[tuple[str, int]] | None = None,
    max_users: int | None = 120_000,
    trials: int = 6,
    eval_users: int | None = 50_000,
    seed: int = 0,
    threads: int = 8,
    save_model: bool = True,
    name: str = "ltr",
    text_model: str | None = "text_emb",
) -> dict[str, Any]:
    """`text_model=None` trains a ranker without the text-similarity feature, for a deployment
    that cannot afford to hold the text vectors in memory."""
    wanted = list(sources or DEFAULT_SOURCES)
    prepare_sources(ds, [n for n, _ in wanted])
    early = _Store(MODEL_TRAIN_DIR)
    late = _Store(MODEL_DIR)

    def content_only(model: str) -> bool:
        """Content models use no interactions, so their one copy serves both periods."""
        served = late.get(model) if late.has(model) else None
        return served is not None and served.meta.get("trained_upto") == "none"

    def early_get(model: str) -> Recommender | None:
        return late.get(model) if content_only(model) else early.get(model)

    usable = [(n, k) for n, k in wanted if late.has(n) and (content_only(n) or early.has(n))]
    skipped = [n for n, _ in wanted if n not in {u for u, _ in usable}]
    if not usable:
        raise RuntimeError("no retriever has both a training-period and a served artifact")
    _log(
        f"{name}: sources {[n for n, _ in usable]}"
        + (f"; not available: {skipped}" if skipped else "")
        + ("" if text_model else "; no text vectors")
    )

    brands = ds.items_frame["brand"].to_list()
    ranker = LTRRanker(sources=[{"model": n, "n": k} for n, k in usable], text_model=text_model or None)
    ranker.name = name
    ranker.bind(early_get)
    t0 = time.time()
    report = fit_ranker(
        ranker, ds, VAL, max_users=max_users, trials=trials, brands=brands, seed=seed, threads=threads
    )
    fit_s = time.time() - t0

    note_val = (
        f"scored on {len(report['held_users']):,} held-out validation users; the ranker's labels come "
        "from the same period, so compare models on the test row"
    )
    cand = report["candidates"]
    note = (
        f"LambdaMART over {len(usable)} retrievers; {len(report['trials'])} tuning trial(s); candidates "
        f"hold {cand['target_recall']:.1%} of the label-period interactions"
    )
    val = evaluate(ranker, ds, EvalConfig(split=VAL, users=report["held_users"], max_users=eval_users))
    save_result(val, round(fit_s, 1), ranker.params, notes=f"{note}; {note_val}")
    _log(
        f"{name} val : ndcg@10={val.metrics['ndcg@10']['value']:.4f} recall@10={val.metrics['recall@10']['value']:.4f} "
        f"(held-out users)"
    )

    refit_all(ranker, report, seed=seed, threads=threads)
    ranker.table = F.ItemTable.build(ds, VAL, brands=brands)
    ranker.bind(late.get)
    test = evaluate(ranker, ds, EvalConfig(split=TEST, max_users=eval_users))
    save_result(test, round(fit_s, 1), ranker.params, notes=note)
    _log(
        f"{name} test: ndcg@10={test.metrics['ndcg@10']['value']:.4f} recall@10={test.metrics['recall@10']['value']:.4f} "
        f"cov@10={test.metrics['coverage@10']['value']:.3f}"
    )
    ranker.meta.update(
        trained_upto="val",
        dataset_version=ds.version,
        description="Boosted trees with a ranking objective over the merged candidates of the retrievers.",
        paper="Burges, 2010 (LambdaMART); Ke et al., NeurIPS 2017 (LightGBM)",
        test_ndcg10=test.metrics["ndcg@10"]["value"],
        feature_names=ranker.feature_names,
    )
    if save_model:
        ranker.save(MODEL_DIR / name)

    summary = {
        "model": name,
        "sources": [{"model": n, "n": k} for n, k in usable],
        "skipped_sources": skipped,
        "boost": report["best"],
        "trials": report["trials"],
        "candidates": cand,
        "importance": report["importance"],
        "val": {k: v["value"] for k, v in val.metrics.items()},
        "test": {k: v["value"] for k, v in test.metrics.items()},
        "val_users": int(val.n_users),
        "test_users": int(test.n_users),
        "fit_seconds": round(fit_s, 1),
        "dataset_version": ds.version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (EVAL_DIR / "tuning").mkdir(parents=True, exist_ok=True)
    (EVAL_DIR / "tuning" / f"{name}.json").write_text(json.dumps(summary, indent=2, default=float))
    cfg_path = config.CONFIGS / "models" / f"{name}.yaml"
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    cfg_path.write_text(
        yaml.safe_dump(
            {
                "model": name,
                "params": {
                    "sources": summary["sources"],
                    "boost": report["best"]["params"],
                    "rounds": report["best"]["rounds"],
                },
                "selected_by": "ndcg@10 on held-out validation users",
                "validation_score": float(report["best"]["ndcg@10"]),
                "trials": len(report["trials"]),
                "dataset_version": ds.version,
            },
            sort_keys=False,
        )
    )
    tracking.log_run(
        name,
        params={
            **report["best"]["params"],
            "rounds": report["best"]["rounds"],
            "sources": ",".join(n for n, _ in usable),
        },
        metrics={f"val_{k}": v for k, v in summary["val"].items()}
        | {f"test_{k}": v for k, v in summary["test"].items()}
        | {"candidate_target_recall": cand["target_recall"]},
        tags={"family": ranker.family, "dataset_version": ds.version, "stage": "final"},
    )
    return summary
