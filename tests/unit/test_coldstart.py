"""Cold-start evaluation: new users gain from every event they add; new items need content."""

from __future__ import annotations

import dataclasses

import numpy as np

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
