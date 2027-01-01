"""The similar-items rail is measured on the engine's own lists, from pairs that are what they say."""

from __future__ import annotations

import json

import numpy as np
import pytest

from reco.data.store import TEST
from reco.eval import similar


def test_pairs_are_one_per_shopper_same_type_and_end_in_the_test_period(tiny_ds):
    pairs = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0)
    assert len(pairs.anchor) == pairs.n_candidates > 0
    assert (pairs.anchor != pairs.target).all()
    assert (tiny_ds.item_cat[pairs.anchor] == tiny_ds.item_cat[pairs.target]).all()
    assert (pairs.ts >= tiny_ds.t_test).all()

    # every pair is two consecutive interactions of one shopper, the second of them in the test period
    order = np.lexsort((tiny_ds.item, tiny_ds.ts, tiny_ds.user))
    user, item, ts, part = (x[order] for x in (tiny_ds.user, tiny_ds.item, tiny_ds.ts, tiny_ds.split))
    consecutive = {
        (int(item[i]), int(item[i + 1]), int(ts[i + 1])): int(user[i])
        for i in range(len(user) - 1)
        if user[i] == user[i + 1] and part[i + 1] == TEST
    }
    owners = [
        consecutive[(int(a), int(b), int(t))]
        for a, b, t in zip(pairs.anchor, pairs.target, pairs.ts, strict=True)
    ]
    assert len(set(owners)) == len(owners)  # one pair a shopper

    again = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0)
    np.testing.assert_array_equal(pairs.anchor, again.anchor)
    np.testing.assert_array_equal(pairs.target, again.target)
    capped = similar.substitute_pairs(tiny_ds, max_pairs=5, seed=0)
    assert len(capped.anchor) == 5 and capped.n_candidates == pairs.n_candidates


def test_a_policy_is_scored_on_the_list_the_engine_built(tiny_engine, tiny_ds):
    from reco.serving.engine import RecContext

    pairs = similar.substitute_pairs(tiny_ds, max_pairs=40, seed=1)
    row = similar.evaluate_policy(tiny_engine, pairs, "similar", n_boot=50)
    assert row["policy"] == "similar" and row["n_pairs"] == len(pairs.anchor)
    hits, first3, rr, short = [], [], [], []
    for n, (a, b, now) in enumerate(zip(pairs.anchor, pairs.target, pairs.ts, strict=True)):
        slate = tiny_engine.recommend(
            RecContext(
                surface="pdp_similar",
                policy_id="similar",
                anchor_item=int(a),
                k=similar.K,
                now_ms=int(now),
                seed=n,
            )
        )
        top = slate.pool_ids[: similar.K]
        assert int(a) not in top  # the product itself is never its own neighbour
        rank = top.index(int(b)) + 1 if int(b) in top else 0
        hits.append(rank > 0)
        first3.append(0 < rank <= 3)
        rr.append(1 / rank if rank else 0.0)
        short.append(slate.fallback_used or len(slate.items) < similar.K)
    assert row[f"hit@{similar.K}"]["value"] == pytest.approx(np.mean(hits))
    assert row["hit@3"]["value"] == pytest.approx(np.mean(first3))
    assert row["mrr"]["value"] == pytest.approx(np.mean(rr))
    assert row["short"]["value"] == pytest.approx(np.mean(short))
    assert row[f"hit@{similar.K}"]["lo"] <= row[f"hit@{similar.K}"]["value"] <= row[f"hit@{similar.K}"]["hi"]
    assert (
        row["hit@3"]["value"] <= row[f"hit@{similar.K}"]["value"]
        and row["mrr"]["value"] <= row[f"hit@{similar.K}"]["value"]
    )
    with pytest.raises(KeyError):
        similar.evaluate_policy(tiny_engine, pairs, "no_such_policy")


def test_a_policy_with_a_missing_model_is_left_out_not_scored_in_part(tiny_engine, tiny_ds, tmp_path):
    lines: list[str] = []
    result = similar.run(
        tiny_ds, tiny_engine, policies=("similar", "similar_blend", "nothing"), max_pairs=30, n_pages=20, n_boot=0,
        log=lines.append,
    )  # fmt: skip
    assert [row["policy"] for row in result["rows"]] == ["similar"]
    # the tiny store has no content models: the blend would be served without two of its four
    # sources, and that is not the policy the row would name
    assert result["skipped"] == {
        "similar_blend": "no artifact for text_emb, image_emb",
        "nothing": "not defined",
    }
    row = result["rows"][0]
    assert row["retrievers"] == ["itemknn", "rp3beta"]
    assert row["catalog"]["pages"] == 20 and 0.0 <= row["catalog"]["short"] <= 1.0
    assert result["n_pairs"] == 30 and result["surface"] == "pdp_similar" and result["k"] == 12
    assert any("similar items similar:" in line for line in lines)
    path = similar.write(result, tmp_path / "similar.json")
    assert json.loads(path.read_text(encoding="utf-8"))["rows"][0]["policy"] == "similar"


def test_the_cheaper_rail_is_asked_as_the_wishlist_asks_it_for_a_pair_that_is_cheaper(tiny_engine, tiny_ds):
    from reco.serving.engine import CHEAPER_MAX_RATIO, RecContext

    pairs = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0, surface="wishlist_cheaper")
    price, kind = tiny_ds.item_price, tiny_ds.item_cat
    assert len(pairs.anchor) > 0 and (pairs.ts >= tiny_ds.t_test).all()
    assert (kind[pairs.anchor] == kind[pairs.target]).all()
    assert (price[pairs.target] <= price[pairs.anchor] * CHEAPER_MAX_RATIO).all() and (
        price[pairs.target] > 0
    ).all()
    # a stricter promise than the similar rail's: its pairs are among that rail's candidates, and fewer
    wider = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0)
    assert pairs.n_candidates < wider.n_candidates

    few = similar.substitute_pairs(tiny_ds, max_pairs=25, seed=2, surface="wishlist_cheaper")
    row = similar.evaluate_policy(tiny_engine, few, "similar", n_boot=0, surface="wishlist_cheaper")
    hits = []
    for n, (a, b, now) in enumerate(zip(few.anchor, few.target, few.ts, strict=True)):
        slate = tiny_engine.recommend(
            RecContext(surface="wishlist_cheaper", policy_id="similar", wishlist=[int(a)], k=12, now_ms=int(now), seed=n)
        )  # fmt: skip
        # the engine's own scope agrees with the pair: what it offers is cheaper and of the type
        assert all(kind[i] == kind[a] and price[i] <= price[a] * CHEAPER_MAX_RATIO for i in slate.pool_ids)
        hits.append(int(b) in slate.pool_ids[:12])
    assert row["hit@12"]["value"] == pytest.approx(np.mean(hits)) and row["n_pairs"] == 25


def test_the_home_rail_is_asked_with_the_last_viewed_product_for_whatever_came_next(tiny_engine, tiny_ds):
    from reco.serving.engine import RecContext

    pairs = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0, surface="home_because_viewed")
    same_type = similar.substitute_pairs(tiny_ds, max_pairs=None, seed=0)
    assert pairs.n_candidates >= same_type.n_candidates and (pairs.anchor != pairs.target).all()
    assert (tiny_ds.item_cat[pairs.anchor] != tiny_ds.item_cat[pairs.target]).any()  # any product counts

    few = similar.substitute_pairs(tiny_ds, max_pairs=25, seed=2, surface="home_because_viewed")
    row = similar.evaluate_policy(tiny_engine, few, "rp3beta", n_boot=0, surface="home_because_viewed")
    hits = []
    for n, (a, b, now) in enumerate(zip(few.anchor, few.target, few.ts, strict=True)):
        slate = tiny_engine.recommend(
            RecContext(
                surface="home_because_viewed", policy_id="rp3beta", viewed=[int(a)], history=[int(a)], k=12,
                now_ms=int(now), seed=n,
            )
        )  # fmt: skip
        assert int(a) not in slate.pool_ids
        hits.append(int(b) in slate.pool_ids[:12])
    assert row["hit@12"]["value"] == pytest.approx(np.mean(hits))


def test_each_rail_has_its_own_task_policies_and_file(tiny_engine, tiny_ds, tmp_path):
    assert set(similar.TASKS) == {"pdp_similar", "wishlist_cheaper", "home_because_viewed"}
    assert similar.out_path().name == "similar.json"
    assert similar.out_path("wishlist_cheaper").name == "similar_wishlist_cheaper.json"
    lines: list[str] = []
    result = similar.run(
        tiny_ds, tiny_engine, max_pairs=20, n_boot=0, log=lines.append, surface="home_because_viewed"
    )
    assert result["surface"] == "home_because_viewed" and "last one viewed" in result["task"]
    # the policies the tiny store can serve as defined, in the task's order; no catalog-page count
    assert [row["policy"] for row in result["rows"]] == ["similar", "itemknn", "rp3beta", "random"]
    assert all("catalog" not in row for row in result["rows"])
    assert set(result["skipped"]) == {"similar_blend", "text_similar", "image_similar"}
    assert any(line.startswith("because you viewed rp3beta:") for line in lines)
    monkey = similar.OUT
    try:
        similar.OUT = tmp_path / "similar.json"
        assert similar.write(result).name == "similar_home_because_viewed.json"
    finally:
        similar.OUT = monkey


def test_the_lab_page_is_built_from_the_stored_results_and_fill_counts(
    tiny_engine, tiny_ds, tmp_path, monkeypatch
):
    from reco.ops import fill, gate

    monkeypatch.setattr(similar, "OUT", tmp_path / "eval" / "similar.json")
    monkeypatch.setattr(gate, "MEASURED_DIR", tmp_path / "gate")
    assert similar.write_lab(tmp_path / "lab") is None  # nothing measured, nothing written

    page_rail = similar.run(tiny_ds, tiny_engine, max_pairs=30, n_pages=20, n_boot=20, log=lambda _: None)
    home_rail = similar.run(
        tiny_ds, tiny_engine, max_pairs=30, n_boot=20, log=lambda _: None, surface="home_because_viewed"
    )
    for result in (home_rail, page_rail):
        similar.write(result)
    for policy in ("similar", "rp3beta"):
        fill.store(fill.measure(tiny_engine, "pdp_similar", policy, requests=40), tmp_path / "gate")

    path = similar.write_lab(tmp_path / "lab")
    assert path is not None and path.name == "rails.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    assert doc["kind"] == "rails" and doc["data"]["title"] == "Similar rails"
    # the product page first, whatever order the files were written in; then the counts and the limits
    assert [s["id"] for s in doc["data"]["sections"]] == [
        "pdp_similar",
        "home_because_viewed",
        "fill",
        "limits",
    ]
    first = doc["data"]["sections"][0]
    assert first["title"] == "Similar items" and "one a shopper" in first["text"]
    bar, table = first["blocks"]
    assert bar["type"] == "bar" and bar["categories"] == ["Similar items (interactions only)", "Random"]
    assert len(bar["series"][0]["values"]) == len(bar["series"][0]["errors"]) == 2
    row = table["rows"][0]
    assert row["policy"] == "Similar items (interactions only)" and row["sources"] == "itemknn, rp3beta"
    assert row["hit"]["ci_low"] <= row["hit"]["value"] <= row["hit"]["ci_high"] and "pages" in row
    assert "similar_blend (no artifact for text_emb, image_emb)" in table["caption"]
    assert "Similar items (interactions only): itemknn, rp3beta" in table["caption"]
    assert "sources" not in [c["key"] for c in table["columns"]]  # seven columns did not fit the page
    assert [c["key"] for c in table["columns"]].count("pages") == 1
    home = doc["data"]["sections"][1]
    assert all("pages" not in r for r in home["blocks"][1]["rows"])  # not a rail seeded by the page
    fills = doc["data"]["sections"][2]
    assert {r["policy"] for r in fills["blocks"][0]["rows"]} == {"similar", "rp3beta"}
    assert "at most 5 points more" in fills["text"]
    assert doc["generated_at"] == max(page_rail["generated_at"], home_rail["generated_at"])

    # without fill counts the page has no such section
    only = similar.lab_doc([page_rail])
    assert [s["id"] for s in only["data"]["sections"]] == ["pdp_similar", "limits"]
