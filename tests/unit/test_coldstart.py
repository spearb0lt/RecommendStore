"""Cold-start evaluation: new users gain from every event they add; new items need content."""

from __future__ import annotations

import dataclasses
import json

import numpy as np
import pytest

from reco.data.store import TEST, VAL
from reco.eval import coldstart
from reco.eval.zoo import ZOO


def _fit(ds, name):
    entry = ZOO[name]
    model = entry.cls(**entry.defaults)
    model.name = name
    return model.fit(ds, upto=VAL)


def test_period_events_are_each_users_events_in_time_order(tiny_ds):
    inside = coldstart.period_events(tiny_ds, TEST)
    assert inside.lengths().sum() == int((tiny_ds.split == TEST).sum())
    for u in np.flatnonzero(inside.lengths() > 2)[:20]:
        assert (np.diff(inside.ts_of(int(u))) >= 0).all()
        m = (tiny_ds.user == u) & (tiny_ds.split == TEST)
        assert sorted(inside.of(int(u)).tolist()) == sorted(tiny_ds.item[m].tolist())


def test_new_user_sets_hold_out_the_same_targets_for_every_history_length(tiny_ds):
    users, first, targets = coldstart.new_user_sets(tiny_ds, TEST, n_first=3, max_users=None)
    assert len(users) > 10 and len(users) == len(first) == len(targets)
    before = tiny_ds.histories(VAL).lengths()
    inside = coldstart.period_events(tiny_ds, TEST)
    for u, head, tail in zip(users, first, targets, strict=True):
        assert before[u] == 0 and len(head) == 3 and len(tail) > 0
        events = inside.of(int(u))
        assert head.tolist() == events[:3].tolist()
        assert set(tail.tolist()) == set(events[3:].tolist()) - set(head.tolist())
    few, _, _ = coldstart.new_user_sets(tiny_ds, TEST, n_first=3, max_users=5, seed=1)
    assert len(few) == 5 and set(few) <= set(users)


def test_history_helps_a_personalised_model_and_not_a_popularity_list(tiny_ds):
    _, first, targets = coldstart.new_user_sets(tiny_ds, TEST, n_first=3, max_users=None)
    knn = coldstart.new_user_curve(_fit(tiny_ds, "itemknn"), tiny_ds, first, targets, shots=(0, 1, 3))
    pop = coldstart.new_user_curve(_fit(tiny_ds, "popular"), tiny_ds, first, targets, shots=(0, 1, 3))
    assert knn[0]["ndcg"] is None  # needs a history
    assert knn[2]["ndcg"] > knn[1]["ndcg"] > pop[0]["ndcg"]  # each event helps, and beats popularity
    assert pop[0]["ndcg"] == pop[1]["ndcg"] == pop[2]["ndcg"]  # the same list whatever is known
    assert all(r["n_users"] == len(first) for r in knn + pop)
    assert 0 < knn[2]["recall"] <= 1 and 0 < knn[2]["hitrate"] <= 1


def test_new_items_need_content_and_everything_else_sits_at_random(tiny_ds):
    # make every fifth item new: remove what happened to it before the test period
    new = np.arange(0, tiny_ds.n_items, 5)
    keep = ~(np.isin(tiny_ds.item, new) & (tiny_ds.split < TEST))
    ds = dataclasses.replace(
        tiny_ds,
        **{f: getattr(tiny_ds, f)[keep] for f in ("user", "item", "ts", "rating", "split", "basket")},
    )
    assert (ds.item_counts(VAL)[new] == 0).all()

    content = coldstart.new_item_recall(_fit(ds, "category_affinity"), ds, max_users=None)
    blind = coldstart.new_item_recall(_fit(ds, "itemknn"), ds, max_users=None)
    assert content["n_new_items"] == len(new) == blind["n_new_items"]
    assert content["n_users"] == blind["n_users"] > 20
    random_level = content["random_recall@10"]
    assert random_level == 10 / len(new)
    assert content["recall@10"] > 2 * random_level  # category match finds the user's block
    assert abs(blind["recall@10"] - random_level) < 0.6 * random_level  # no information: about random
    assert content["recall@50"] >= content["recall@10"]


def test_a_model_that_searches_is_searched_among_the_new_items(tiny_ds):
    from reco.models.base import Recommender

    new = np.arange(0, tiny_ds.n_items, 5)
    keep = ~(np.isin(tiny_ds.item, new) & (tiny_ds.split < TEST))
    ds = dataclasses.replace(
        tiny_ds,
        **{f: getattr(tiny_ds, f)[keep] for f in ("user", "item", "ts", "rating", "split", "basket")},
    )
    content = _fit(ds, "category_affinity")
    old_items = np.setdiff1d(np.arange(ds.n_items), new)

    class Searcher(Recommender):
        """Its list over the whole catalog holds old items only; asked for a part, it knows more."""

        calls = 0

        def fit(self, ds, upto=0):
            return self

        def score(self, batch):
            out = np.full((len(batch), ds.n_items), -np.inf, dtype=np.float32)
            out[:, old_items[:60]] = 1.0
            return out

        def score_among(self, batch, items):
            Searcher.calls += 1
            assert (np.asarray(items) == new).all()
            return content.score(batch)[:, items]

        def _save(self, path): ...

        def _load(self, path): ...

    class Lister(Searcher):
        score_among = Recommender.score_among

    model = Searcher()
    model.n_items = ds.n_items
    found = coldstart.new_item_recall(model, ds, max_users=None)
    reference = coldstart.new_item_recall(content, ds, max_users=None)
    assert Searcher.calls > 0 and found["searched_among_new_items"] is True
    assert found["recall@10"] == reference["recall@10"] > 2 * found["random_recall@10"]
    key = next(k for k in found if k.startswith("share_of_top@"))
    assert found[key] == 0.0 and reference[key] > 0.0, "it never lists a new item; the content model does"
    assert found["share_of_catalog"] == len(new) / ds.n_items
    assert reference["searched_among_new_items"] is False

    class Sparse(Lister):
        """Scores ten old items and leaves everything else at zero, as a neighbour model does."""

        def score(self, batch):
            out = np.zeros((len(batch), ds.n_items), dtype=np.float32)
            out[:, old_items[:10]] = 1.0
            return out

    sparse = Sparse()
    sparse.n_items = ds.n_items
    filled = coldstart.new_item_recall(sparse, ds, max_users=None)
    assert filled[key] == 0.0, "the unscored items that fill a list of 50 are not listed"

    plain = Lister()
    plain.n_items = ds.n_items
    blind = coldstart.new_item_recall(plain, ds, max_users=None)
    assert blind["searched_among_new_items"] is False and blind[key] == 0.0
    assert blind["recall@10"] < 2 * blind["random_recall@10"]  # every new item unscored: random order


def test_random_tie_break_does_not_favour_low_item_indices():
    scores = np.zeros((200, 30), dtype=np.float32)
    scores[:, 7] = 1.0
    tie = np.random.default_rng(0).permutation(30)
    top = coldstart._top_k_random_ties(scores, 5, tie)
    assert (top[:, 0] == 7).all()
    assert top[0, 1:].tolist() == [int(i) for i in np.argsort(tie) if i != 7][:4]


def test_lab_document_has_the_expected_shape(tiny_ds, tmp_path, monkeypatch):
    from reco.eval import runner

    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    for name in ("popular", "itemknn"):
        _fit(tiny_ds, name).save(tmp_path / "models" / name)
    result = coldstart.run(tiny_ds, shots=(0, 1, 2), max_users=200)
    assert (
        set(result["models"]) == {"popular", "itemknn"} and (tmp_path / "eval" / "coldstart.json").is_file()
    )
    doc = coldstart.lab_doc(result)
    assert doc["kind"] == "cold_start" and [s["id"] for s in doc["data"]["sections"]] == [
        "new_users",
        "new_items",
    ]
    line = doc["data"]["sections"][0]["blocks"][0]
    assert line["type"] == "line" and {s["name"] for s in line["series"]} == {"popular", "itemknn"}
    assert [p[0] for p in next(s for s in line["series"] if s["name"] == "itemknn")["points"]] == [1, 2]
    assert coldstart.write(result).is_file()


def _models_in(tmp_path, monkeypatch):
    from reco.eval import runner

    monkeypatch.setattr(runner, "EVAL_DIR", tmp_path / "eval")
    monkeypatch.setattr(runner, "LAB_DIR", tmp_path / "lab")
    monkeypatch.setattr(runner, "MODEL_DIR", tmp_path / "models")
    return tmp_path / "models"


def _relabel(path, **changes):
    info = json.loads((path / "model.json").read_text(encoding="utf-8"))
    meta = changes.pop("meta", {})
    info.update(changes)
    info["meta"] = {**(info.get("meta") or {}), **meta}
    (path / "model.json").write_text(json.dumps(info), encoding="utf-8")


def test_simulated_models_and_precomputed_tables_are_left_out_and_named(tiny_ds, tmp_path, monkeypatch):
    models = _models_in(tmp_path, monkeypatch)
    for name in ("popular", "itemknn"):
        _fit(tiny_ds, name).save(models / name)
    # A model trained on simulated logs, and a neighbour table exported from a model that is saved.
    _fit(tiny_ds, "popular").save(models / "sim_ranker")
    _relabel(models / "sim_ranker", name="sim_ranker", meta={"trained_on": "simulated"})
    _fit(tiny_ds, "itemknn").save(models / "itemknn_i2i")
    _relabel(models / "itemknn_i2i", **{"class": "PrecomputedItemToItem"}, meta={"source": "itemknn"})
    # A table whose source is not saved is the only copy of that model, so it is scored.
    assert coldstart.left_out({"class": "PrecomputedItemToItem", "meta": {"source": "gone"}}, {"a"}) is None

    result = coldstart.run(tiny_ds, shots=(0, 1, 2), max_users=200)

    assert set(result["models"]) == {"popular", "itemknn"} and result["complete"] is True
    assert set(result["skipped"]) == {"sim_ranker", "itemknn_i2i"}
    assert "simulated" in result["skipped"]["sim_ranker"] and "itemknn" in result["skipped"]["itemknn_i2i"]
    caption = coldstart.lab_doc(result)["data"]["sections"][0]["blocks"][1]["caption"]
    assert "sim_ranker" in caption and "itemknn_i2i" in caption
    # Named explicitly, a model is scored whatever its label says.
    named = coldstart.run(tiny_ds, names=["sim_ranker"], shots=(0, 1), max_users=200)
    assert set(named["models"]) == {"sim_ranker"} and named["skipped"] == {}


def test_a_run_that_stops_keeps_its_finished_models_and_resume_scores_only_the_rest(
    tiny_ds, tmp_path, monkeypatch
):
    models = _models_in(tmp_path, monkeypatch)
    for name in ("popular", "itemknn"):
        _fit(tiny_ds, name).save(models / name)
    real = coldstart.new_item_recall
    scored: list[str] = []

    def failing(model, *a, **k):
        if model.name == "popular":
            raise MemoryError("bad allocation")
        scored.append(model.name)
        return real(model, *a, **k)

    monkeypatch.setattr(coldstart, "new_item_recall", failing)
    with pytest.raises(MemoryError):
        coldstart.run(tiny_ds, shots=(0, 1, 2), max_users=200)
    saved = json.loads((tmp_path / "eval" / "coldstart.json").read_text(encoding="utf-8"))
    assert set(saved["models"]) == {"itemknn"} and saved["complete"] is False

    def counting(model, *a, **k):
        scored.append(model.name)
        return real(model, *a, **k)

    monkeypatch.setattr(coldstart, "new_item_recall", counting)
    scored.clear()
    result = coldstart.run(tiny_ds, shots=(0, 1, 2), max_users=200, resume=True)
    assert scored == ["popular"] and result["complete"] is True
    assert result["models"]["itemknn"] == saved["models"]["itemknn"]
    assert list(result["models"]) == ["itemknn", "popular"]

    # A model added by name joins the file: the other rows and the left-out list stay.
    _fit(tiny_ds, "popular").save(models / "sim_ranker")
    _relabel(models / "sim_ranker", name="sim_ranker", meta={"trained_on": "simulated"})
    _fit(tiny_ds, "itemknn").save(models / "later")
    _relabel(models / "later", name="later")
    whole = coldstart.run(tiny_ds, shots=(0, 1, 2), max_users=200, resume=True)
    assert set(whole["models"]) == {"itemknn", "later", "popular"} and set(whole["skipped"]) == {"sim_ranker"}
    (models / "added").mkdir()
    for f in (models / "itemknn").iterdir():
        (models / "added" / f.name).write_bytes(f.read_bytes())
    _relabel(models / "added", name="added")
    scored.clear()
    added = coldstart.run(tiny_ds, names=["added"], shots=(0, 1, 2), max_users=200, resume=True)
    assert scored == ["added"] and added["complete"] is True
    assert list(added["models"]) == ["added", "itemknn", "later", "popular"]
    assert added["models"]["popular"] == whole["models"]["popular"] and added["skipped"] == whole["skipped"]
    # naming a model that was left out scores it and takes it off the left-out list
    scored.clear()
    named = coldstart.run(tiny_ds, names=["sim_ranker"], shots=(0, 1, 2), max_users=200, resume=True)
    assert scored == ["sim_ranker"] and named["skipped"] == {}
    assert set(named["models"]) == {"added", "itemknn", "later", "popular", "sim_ranker"}
    # without resume, the named models replace the file
    alone = coldstart.run(tiny_ds, names=["added"], shots=(0, 1, 2), max_users=200)
    assert set(alone["models"]) == {"added"}

    # A file from a run with other settings is not reused.
    scored.clear()
    coldstart.run(tiny_ds, shots=(0, 1), max_users=200, resume=True)
    assert scored == ["added", "itemknn", "later", "popular"]
