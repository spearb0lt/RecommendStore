"""The shuffle test changes the order a model is shown and nothing else, and reads only models
fitted on the training period."""

from __future__ import annotations

import numpy as np

from reco.data.store import TRAIN, VAL
from reco.eval import seqshuffle
from reco.eval.evaluator import EvalConfig, rank_users
from reco.models.base import HistoryBatch, Recommender


class Bag(Recommender):
    """Scores from which items are in the history, whatever their order."""

    name = "bag"
    family = "test"

    def fit(self, ds, upto=0):
        self.n_items = ds.n_items
        self.table = np.random.default_rng(0).random((ds.n_items, ds.n_items)).astype(np.float32)
        return self

    def score(self, batch):
        return np.stack([self.table[np.asarray(h, dtype=np.int64)].sum(axis=0) for h in batch.items])

    def _save(self, path): ...

    def _load(self, path): ...


class Last(Bag):
    """Scores from the most recent item only."""

    name = "last"

    def score(self, batch):
        return np.stack([self.table[int(h[-1])] for h in batch.items])


def _users(ds):
    lengths = ds.histories(VAL - 1).lengths()
    targets = np.asarray(ds.targets(VAL).sum(axis=1)).ravel()
    return np.flatnonzero((lengths >= 2) & (targets > 0)).astype(np.int64)


def test_a_shuffle_moves_only_the_recent_items_and_keeps_every_one_of_them():
    rng = np.random.default_rng(0)
    long = np.arange(100, 180, dtype=np.int32)
    ts = [np.arange(80, dtype=np.int64), np.array([5], dtype=np.int64), np.arange(3, dtype=np.int64)]
    batch = HistoryBatch(
        items=[long, np.array([7], dtype=np.int32), np.array([1, 2, 3], dtype=np.int32)], ts=ts
    )
    out = seqshuffle.shuffle_recent(batch, window=50, rng=rng)

    np.testing.assert_array_equal(out.items[0][:30], long[:30])  # older than the window: untouched
    assert sorted(out.items[0][30:]) == sorted(long[30:]) and not np.array_equal(out.items[0][30:], long[30:])
    np.testing.assert_array_equal(out.items[1], [7])  # one item cannot be shuffled
    assert sorted(out.items[2]) == [1, 2, 3]
    assert out.ts is ts and out.now_ms == batch.now_ms  # the positions keep their timestamps
    np.testing.assert_array_equal(batch.items[0], long)  # the batch given in is not changed

    again = seqshuffle.shuffle_recent(batch, window=50, rng=np.random.default_rng(0))
    assert all(np.array_equal(a, b) for a, b in zip(out.items, again.items, strict=True))


def test_a_model_that_ignores_order_is_untouched_by_the_shuffle(tiny_ds):
    users = _users(tiny_ds)
    row = seqshuffle.test_model(Bag().fit(tiny_ds, TRAIN), tiny_ds, users, n_shuffles=3, n_boot=50)
    assert row["jaccard"]["value"] == 1.0
    for name in ("hitrate", "ndcg", "next_hitrate", "next_ndcg"):
        assert row["shuffled"][name]["value"] == row["true"][name]["value"]
        if row["relative_change"][name]["value"] is not None:
            assert row["relative_change"][name]["value"] == 0.0
    assert row["verdict"] in (None, "weak") and row["verdict_next"] in (None, "weak")


def test_a_model_that_reads_the_last_item_is_changed_by_the_shuffle(tiny_ds):
    users = _users(tiny_ds)
    row = seqshuffle.test_model(Last().fit(tiny_ds, TRAIN), tiny_ds, users, n_shuffles=3, n_boot=50)
    assert 0.0 < row["jaccard"]["value"] < 0.9
    again = seqshuffle.test_model(Last().fit(tiny_ds, TRAIN), tiny_ds, users, n_shuffles=3, n_boot=50)
    assert {k: v for k, v in row.items() if k != "seconds"} == {
        k: v for k, v in again.items() if k != "seconds"
    }


def test_the_evaluator_still_excludes_the_whole_history_when_it_is_shuffled(tiny_ds):
    users = _users(tiny_ds)[:40]
    hist = tiny_ds.histories(VAL - 1)
    seen: list[HistoryBatch] = []

    def shuffle(batch):
        seen.append(batch)
        return seqshuffle.shuffle_recent(batch, 50, np.random.default_rng(1))

    model = Last().fit(tiny_ds, TRAIN)
    plain = rank_users(model, tiny_ds, hist, users, 10, EvalConfig(split=VAL))
    top = rank_users(model, tiny_ds, hist, users, 10, EvalConfig(split=VAL, history_transform=shuffle))
    assert seen and sum(len(b) for b in seen) == len(users)
    assert not np.array_equal(plain, top)
    for row, u in enumerate(users):
        assert not set(top[row].tolist()) & set(hist.items[hist.indptr[u] : hist.indptr[u + 1]].tolist())


def test_the_next_item_is_the_first_one_of_the_validation_period(tiny_ds):
    nxt = seqshuffle.next_targets(tiny_ds, VAL)
    everything = tiny_ds.targets(VAL)
    assert nxt.shape == everything.shape and set(np.unique(nxt.data)) == {1.0}
    assert (nxt.multiply(everything) != nxt).nnz == 0  # every next item is a validation item
    in_val = tiny_ds.split == VAL
    users = np.unique(tiny_ds.user[in_val])
    assert (np.asarray(nxt.sum(axis=1)).ravel() > 0).sum() == len(users)  # one for each such user
    for u in users[:50]:
        mine = in_val & (tiny_ds.user == u)
        first = tiny_ds.ts[mine].min()
        expected = set(tiny_ds.item[mine & (tiny_ds.ts == first)].tolist())
        assert set(nxt[u].indices.tolist()) == expected


def test_both_targets_are_scored_from_the_same_lists(tiny_ds, monkeypatch):
    users = _users(tiny_ds)[:4]
    nxt = seqshuffle.next_targets(tiny_ds, VAL)[users]
    later = tiny_ds.targets(VAL)[users] - nxt
    later.eliminate_zeros()
    pad = [i for i in range(tiny_ds.n_items) if not (nxt + later)[:, i].nnz][:9]
    assert len(pad) == 9 and later[0].nnz and later[1].nnz
    # user 0 and 1: the next item on top in the true order; a later item instead when shuffled
    top_true = np.array([[int(nxt[r].indices[0]), *pad] for r in range(4)])
    top_shuffled = top_true.copy()
    top_shuffled[0, 0], top_shuffled[1, 0] = int(later[0].indices[0]), int(later[1].indices[0])
    lists = iter([top_true, top_shuffled])
    monkeypatch.setattr(seqshuffle, "rank_users", lambda *a, **k: next(lists))
    row = seqshuffle.test_model(Bag().fit(tiny_ds, TRAIN), tiny_ds, users, n_shuffles=1, n_boot=0)
    assert row["true"]["next_hitrate"]["value"] == 1.0 and row["shuffled"]["next_hitrate"]["value"] == 0.5
    assert row["relative_change"]["next_hitrate"]["value"] == -0.5
    assert row["true"]["hitrate"]["value"] == row["shuffled"]["hitrate"]["value"] == 1.0  # still a period hit
    assert row["relative_change"]["hitrate"]["value"] == 0.0
    assert row["verdict"] == "weak" and row["verdict_next"] == "mixed"  # 18 of 20 items shared: Jaccard 0.9


def test_jaccard_is_shared_items_over_all_items_in_either_list(tiny_ds, monkeypatch):
    users = _users(tiny_ds)[:3]
    lists = iter(
        [
            np.tile(np.arange(10), (3, 1)),  # true order: items 0..9
            np.tile(np.arange(5, 15), (3, 1)),  # shuffled: five of them stay
        ]
    )
    monkeypatch.setattr(seqshuffle, "rank_users", lambda *a, **k: next(lists))
    row = seqshuffle.test_model(Bag().fit(tiny_ds, TRAIN), tiny_ds, users, n_shuffles=1, n_boot=0)
    assert row["jaccard"]["value"] == 5 / 15


def test_a_model_is_weak_only_when_every_measure_says_so():
    assert seqshuffle.verdict(-0.05, -0.08, 0.5) == "weak"
    assert seqshuffle.verdict(-0.40, -0.45, 0.2) == "sequential"
    assert seqshuffle.verdict(-0.05, -0.08, 0.2) == "mixed"  # accuracy holds, the lists do not
    assert seqshuffle.verdict(-0.05, -0.12, 0.5) == "mixed"
    assert seqshuffle.verdict(-0.10, -0.10, 1 / 3) == "sequential"  # on the line is not above it
    assert seqshuffle.verdict(None, None, 1.0) is None


def test_the_relative_change_is_paired_over_users():
    true = np.array([1.0, 0.0, 1.0, 1.0, 0.0, 1.0])
    out = seqshuffle._relative(true, true * 0.5, n_boot=200, seed=0)
    assert out == {"value": -0.5, "ci_low": -0.5, "ci_high": -0.5}  # every resample halves: no width
    assert seqshuffle._relative(np.zeros(4), np.zeros(4), 50, 0) == {
        "value": None,
        "ci_low": None,
        "ci_high": None,
    }


def test_only_models_fitted_on_the_training_period_alone_are_read(tiny_ds, tmp_path):
    from reco.eval.zoo import ZOO

    def save(name, upto, marker, version=None):
        entry = ZOO["itemknn"]
        model = entry.cls(**entry.defaults).fit(tiny_ds, upto=upto)
        model.meta.update(trained_upto=marker, dataset_version=version or tiny_ds.version)
        model.save(tmp_path / name)

    save("fresh", TRAIN, "train")
    save("served", VAL, "val")
    save("other_data", TRAIN, "train", version="another-version")
    logs: list[str] = []
    result = seqshuffle.run(
        tiny_ds,
        models=("fresh", "served", "other_data", "absent"),
        max_users=30,
        n_shuffles=2,
        n_boot=20,
        model_dir=tmp_path,
        log=logs.append,
    )
    assert [r["model"] for r in result["rows"]] == ["fresh"]
    assert set(result["skipped"]) == {"served", "other_data", "absent"}
    assert "'val'" in result["skipped"]["served"] and "another-version" in result["skipped"]["other_data"]
    assert result["split"] == "val" and result["fitted_on"] == "train" and result["n_users"] == 30
    lengths = tiny_ds.histories(VAL - 1).lengths()
    targets = np.asarray(tiny_ds.targets(VAL).sum(axis=1)).ravel()
    assert result["users_with_two_or_more"] == int(((lengths >= 2) & (targets > 0)).sum())
    assert result["users_left_out_one_item"] == int(((lengths == 1) & (targets > 0)).sum())
    assert 0.0 <= result["next_item_already_in_history"] <= 1.0
    assert {"next_hitrate", "next_ndcg"} <= set(result["rows"][0]["relative_change"])
    path = seqshuffle.write(result, tmp_path / "out" / "seqshuffle.json")
    assert seqshuffle.read(path) == result and seqshuffle.read(tmp_path / "none.json") is None
    assert any("fresh" in line for line in logs)


def test_a_stopped_run_continues_with_the_model_it_was_in(tiny_ds, tmp_path, monkeypatch):
    from reco.eval.zoo import ZOO

    for name in ("one", "two"):
        entry = ZOO["itemknn"]
        model = entry.cls(**entry.defaults).fit(tiny_ds, upto=TRAIN)
        model.meta.update(trained_upto="train", dataset_version=tiny_ds.version)
        model.save(tmp_path / "models" / name)
    progress = tmp_path / "seqshuffle.partial.json"
    kw = {
        "max_users": 20,
        "n_shuffles": 1,
        "n_boot": 10,
        "model_dir": tmp_path / "models",
        "progress": progress,
    }
    measured: list[str] = []
    real = seqshuffle.test_model

    def counting(model, *a, **k):
        measured.append(model.name)
        return real(model, *a, **k)

    monkeypatch.setattr(seqshuffle, "test_model", counting)
    first = seqshuffle.run(tiny_ds, models=("one",), log=lambda _: None, **kw)
    assert len(measured) == 1 and [r["model"] for r in seqshuffle.read(progress)["rows"]] == ["one"]

    logs: list[str] = []
    both = seqshuffle.run(tiny_ds, models=("one", "two"), log=logs.append, **kw)
    assert len(measured) == 2  # only the second model was scored
    assert both["rows"][0] == first["rows"][0] and [r["model"] for r in both["rows"]] == ["one", "two"]
    assert any("one: read from" in line for line in logs)

    seqshuffle.run(tiny_ds, models=("one", "two"), log=lambda _: None, **{**kw, "n_shuffles": 2})
    assert len(measured) == 4  # other settings: nothing is reused

    import os

    stamp = (tmp_path / "models" / "one" / "model.json").stat().st_mtime_ns + 5_000_000_000
    os.utime(tmp_path / "models" / "one" / "model.json", ns=(stamp, stamp))
    seqshuffle.run(tiny_ds, models=("one", "two"), log=lambda _: None, **{**kw, "n_shuffles": 2})
    assert len(measured) == 5  # a model saved again since is measured again, the other is read back
