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
        short.append(slate.fallback_used)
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
