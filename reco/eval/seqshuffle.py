"""Do the trained models use the order of a history? The shuffle test with the models themselves.

`reco.data.seqtest` answers the question for the data with a transition model, before anything is
trained. Klenitskiy, Volodkevich, Pembek and Vasilev ("Does It Look Sequential?", RecSys 2024,
arXiv:2408.12008) ask it of SASRec and GRU4Rec: fit once, then shuffle the input at test time and
see how far HitRate@10 and NDCG@10 fall and how much of the top ten stays (Jaccard@10). Their
Table 2 reads a relative change above -10% together with a Jaccard score above 1/3 as weak
sequential structure (checked against the paper's text on 2027-01-01). This module does that with
the models this project trained.

What is measured, and on what:

- The models are the ones fitted on the TRAINING period only (`artifacts/models_train`), scored on
  the VALIDATION period with the usual evaluator settings. The test period is not read, and the
  served models, which also saw the validation period, are not used.
- A user's history is given to the model twice: as it happened, and with its most recent `window`
  items in random order. The window is the longest input a sequence model here looks at (50), so
  the model sees the same items both times and only their order differs. Older items stay put.
- A history of one item cannot be shuffled; such users are left out and counted.
- The shuffled arm is the mean over `n_shuffles` shuffles. Users are resampled together for both
  arms (a paired bootstrap), so the interval is of the relative change, not of two separate means.
- Jaccard@10 compares the ten items recommended from the true order with the ten recommended from
  a shuffled one: shared items over all items in either list, per user, then averaged.
- A model's reading is `weak` when all three measures are on the weak side of the paper's lines,
  `sequential` when all three are on the other side, and `mixed` otherwise.
- Two targets are scored from the same ranked lists. The project's own: any item the user took
  in the validation period (`hitrate`, `ndcg`). And the paper's: the next item only, which is the
  first item the user took in the validation period (`next_hitrate`, `next_ndcg`; items sharing
  that first timestamp all count, since their order is unknown). The paper holds out each test
  user's last interaction and shuffles everything before it, so the second target is the one to
  compare with its numbers; over a whole period, what follows a history immediately weighs less.
  A next item the user already had cannot be hit, in either arm: seen items are not recommended.
- Other differences from the paper: its models read up to 128 items and these read 50; the
  models here were trained for this project's leaderboard, not for this test.

A model that weights a history by position only, such as a neighbour model with a recency decay,
is changed by a shuffle as well. Those rows say how much the tuned classical models lean on "what
came last"; they are not sequence models.
"""

from __future__ import annotations

import dataclasses
import json
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import scipy.sparse as sp

from reco import config
from reco.data.store import VAL, Dataset
from reco.eval import metrics as M
from reco.eval.evaluator import EvalConfig, evaluation_users, rank_users
from reco.models.base import HistoryBatch

MODELS = ("sasrec", "hstu", "gru4rec", "twotower", "ease", "rp3beta", "itemknn")
TRAIN_DIR = config.ARTIFACTS / "models_train"
OUT = config.ARTIFACTS / "eval" / "seqshuffle.json"
PROGRESS = OUT.with_suffix(".partial.json")  # finished models of a run that has not ended
WINDOW = 50
K = 10
WEAK_ABOVE = -0.10  # the paper's line: a relative change above this is weak sequential structure
WEAK_JACCARD = 1 / 3  # and a Jaccard@10 above this
REFERENCE = "Klenitskiy et al., RecSys 2024 (arXiv:2408.12008)"


def shuffle_recent(batch: HistoryBatch, window: int, rng: np.random.Generator) -> HistoryBatch:
    """The same batch with the last `window` items of every history in random order. Timestamps
    and weights stay where they are: the items trade places, the positions keep their properties."""
    items = []
    for row in batch.items:
        row = np.asarray(row)
        n = min(len(row), window)
        if n < 2:
            items.append(row)
            continue
        out = row.copy()
        out[len(row) - n :] = row[len(row) - n :][rng.permutation(n)]
        items.append(out)
    return dataclasses.replace(batch, items=items)


def next_targets(ds: Dataset, split: int = VAL) -> sp.csr_matrix:
    """User x item matrix of the item each user took first in `split`: the "next item" after the
    history. Items that share that first timestamp all count, since their order is not known."""
    m = ds.split == split
    user, item, ts = ds.user[m], ds.item[m], ds.ts[m]
    first = np.full(ds.n_users, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(first, user, ts)
    keep = ts == first[user]
    mat = sp.csr_matrix(
        (np.ones(int(keep.sum()), dtype=np.float32), (user[keep], item[keep])),
        shape=(ds.n_users, ds.n_items),
    )
    mat.sum_duplicates()
    mat.data[:] = 1
    return mat


def _per_user(top: np.ndarray, measures: dict[str, sp.csr_matrix], k: int) -> dict[str, np.ndarray]:
    """Hit rate and NDCG per user for each target matrix (its rows are the scored users)."""
    rows = np.repeat(np.arange(len(top)), k)
    out: dict[str, np.ndarray] = {}
    for prefix, wanted in measures.items():
        hits = np.asarray(wanted[rows, top[:, :k].ravel()]).reshape(len(top), k) > 0
        n_rel = np.asarray(wanted.sum(axis=1)).ravel().astype(np.int64)
        out[f"{prefix}hitrate"] = M.hitrate_at_k(hits, k)
        out[f"{prefix}ndcg"] = M.ndcg_at_k(hits, n_rel, k)
    return out


def _relative(true: np.ndarray, shuffled: np.ndarray, n_boot: int, seed: int) -> dict[str, float | None]:
    """mean(shuffled) / mean(true) - 1 with a paired percentile interval over users."""
    base = float(true.mean()) if len(true) else 0.0
    if base <= 0:
        return {"value": None, "ci_low": None, "ci_high": None}
    out: dict[str, float | None] = {
        "value": float(shuffled.mean()) / base - 1.0,
        "ci_low": None,
        "ci_high": None,
    }
    if n_boot and len(true) > 1:
        rng = np.random.default_rng(seed)
        idx = rng.integers(0, len(true), size=(n_boot, len(true)))
        t, s = true[idx].mean(axis=1), shuffled[idx].mean(axis=1)
        ratio = s[t > 0] / t[t > 0] - 1.0
        if len(ratio):
            out["ci_low"], out["ci_high"] = (float(x) for x in np.quantile(ratio, [0.025, 0.975]))
    return out


def _mean(values: np.ndarray, n_boot: int, seed: int) -> dict[str, float | None]:
    mean, lo, hi = M.bootstrap_ci(values, n_boot, seed=seed)
    return {"value": mean, "ci_low": lo, "ci_high": hi}


def verdict(hitrate_change: float | None, ndcg_change: float | None, jaccard: float) -> str | None:
    """The paper's reading of one model: weak when every measure is on the weak side of its line."""
    if hitrate_change is None or ndcg_change is None:
        return None
    weak = [hitrate_change > WEAK_ABOVE, ndcg_change > WEAK_ABOVE, jaccard > WEAK_JACCARD]
    return "weak" if all(weak) else "mixed" if any(weak) else "sequential"


def test_model(
    model: Any,
    ds: Dataset,
    users: np.ndarray,
    window: int = WINDOW,
    n_shuffles: int = 5,
    n_boot: int = 300,
    seed: int = 0,
    k: int = K,
) -> dict[str, Any]:
    """True order against shuffled order for one fitted model, on the validation period."""
    t0 = time.time()
    cfg = EvalConfig(split=VAL, ks=(k,), n_boot=n_boot, seed=seed)
    hist = ds.histories(VAL - 1)
    measures = {"": ds.targets(VAL)[users], "next_": next_targets(ds, VAL)[users]}
    top_true = rank_users(model, ds, hist, users, k, cfg)
    true = _per_user(top_true, measures, k)
    shuffled = {name: np.zeros(len(users)) for name in true}
    jaccard = np.zeros(len(users))
    for n in range(n_shuffles):
        rng = np.random.default_rng([seed, n])
        arm = dataclasses.replace(
            cfg, history_transform=lambda batch, rng=rng: shuffle_recent(batch, window, rng)
        )
        top = rank_users(model, ds, hist, users, k, arm)
        for name, values in _per_user(top, measures, k).items():
            shuffled[name] += values / n_shuffles
        same = (top_true[:, :, None] == top[:, None, :]).any(axis=2).sum(axis=1)
        jaccard += same / (2.0 * top.shape[1] - same) / n_shuffles
    change = {name: _relative(true[name], shuffled[name], n_boot, seed) for name in true}
    similarity = _mean(jaccard, n_boot, seed)
    return {
        "model": model.name,
        "family": model.family,
        "true": {name: _mean(v, n_boot, seed) for name, v in true.items()},
        "shuffled": {name: _mean(v, n_boot, seed) for name, v in shuffled.items()},
        "relative_change": change,
        "jaccard": similarity,
        "verdict": verdict(change["hitrate"]["value"], change["ndcg"]["value"], similarity["value"]),
        "verdict_next": verdict(
            change["next_hitrate"]["value"], change["next_ndcg"]["value"], similarity["value"]
        ),
        "seconds": round(time.time() - t0, 1),
    }


def run(
    ds: Dataset,
    models: tuple[str, ...] = MODELS,
    max_users: int | None = 10_000,
    window: int = WINDOW,
    n_shuffles: int = 5,
    n_boot: int = 300,
    seed: int = 0,
    model_dir: Path | None = None,
    log: Any = print,
    progress: Path | None = None,
) -> dict[str, Any]:
    """Every model in `models` that has a fit on the training period alone, true order against
    shuffled. With `progress` set, each finished model is written to that file and a later run
    with the same data, users and settings reads it back, so a run that stops continues with the
    model it was in. A model that was fitted again since is measured again."""
    from reco.models import load_model

    root = Path(model_dir or TRAIN_DIR)
    hist_len = ds.histories(VAL - 1).lengths()
    n_targets = np.asarray(ds.targets(VAL).sum(axis=1)).ravel().astype(np.int64)
    everyone = evaluation_users(n_targets, hist_len, EvalConfig(split=VAL))
    can = everyone[hist_len[everyone] >= 2]
    users = can
    if max_users is not None and len(can) > max_users:
        users = np.sort(np.random.default_rng(seed).choice(can, max_users, replace=False))
    log(
        f"shuffle test: {len(users):,} of {len(can):,} validation users with two or more items of history "
        f"({len(everyone) - len(can):,} with one item are left out); the last {window} items are shuffled"
    )
    # A next item the user already had cannot be recommended; how often that is the case bounds
    # the next-item hit rate from above and is reported with it.
    first = next_targets(ds, VAL)[users]
    owned = np.asarray(first.multiply(ds.matrix(VAL - 1)[users]).sum(axis=1)).ravel()
    all_owned = float((owned >= np.asarray(first.sum(axis=1)).ravel()).mean()) if len(users) else 0.0
    settings = {
        "dataset_version": ds.version,
        "k": K,
        "window": window,
        "n_shuffles": n_shuffles,
        "n_bootstrap": n_boot,
        "seed": seed,
        "n_users": len(users),
    }
    saved = read(progress) if progress is not None else None
    done: dict[str, dict[str, Any]] = (
        {r["model"]: r for r in saved.get("rows", [])}
        if saved is not None and saved.get("settings") == settings
        else {}
    )
    rows, skipped = [], {}
    for name in models:
        path = root / name
        if not (path / "model.json").is_file():
            skipped[name] = "no model fitted on the training period alone is saved"
            continue
        fitted_at = (path / "model.json").stat().st_mtime_ns
        if name in done and done[name].get("model_file_ns") == fitted_at:
            rows.append(done[name])
            log(f"shuffle test {name}: read from {progress}")
            continue
        model = load_model(path)
        meta = model.meta or {}
        if meta.get("trained_upto") != "train":
            skipped[name] = (
                f"the saved model is marked as fitted up to {meta.get('trained_upto')!r}, not the training period alone"
            )
            continue
        if meta.get("dataset_version") not in (None, ds.version):
            skipped[name] = (
                f"the saved model was fitted on dataset {meta['dataset_version']}, not {ds.version}"
            )
            continue
        row = test_model(model, ds, users, window=window, n_shuffles=n_shuffles, n_boot=n_boot, seed=seed)
        row["model"] = name
        row["model_file_ns"] = fitted_at
        rows.append(row)
        if progress is not None:
            write({"settings": settings, "rows": rows}, progress)
        change = row["relative_change"]["hitrate"]["value"]
        nxt = row["relative_change"]["next_hitrate"]["value"]
        log(
            f"shuffle test {name}: HitRate@{K} {row['true']['hitrate']['value']:.4f} -> "
            f"{row['shuffled']['hitrate']['value']:.4f} "
            f"({'n/a' if change is None else f'{change:+.1%}'}), next item "
            f"{row['true']['next_hitrate']['value']:.4f} -> {row['shuffled']['next_hitrate']['value']:.4f} "
            f"({'n/a' if nxt is None else f'{nxt:+.1%}'}), Jaccard@{K} {row['jaccard']['value']:.2f} "
            f"({row['seconds']:.0f}s)"
        )
    return {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        **settings,
        "split": "val",
        "fitted_on": "train",
        "users_with_two_or_more": len(can),
        "users_left_out_one_item": len(everyone) - len(can),
        "next_item_already_in_history": all_owned,
        "weak_above": WEAK_ABOVE,
        "weak_jaccard_above": WEAK_JACCARD,
        "reference": REFERENCE,
        "rows": rows,
        "skipped": skipped,
    }


def write(result: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or OUT)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return path


def read(path: Path | None = None) -> dict[str, Any] | None:
    path = Path(path or OUT)
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
