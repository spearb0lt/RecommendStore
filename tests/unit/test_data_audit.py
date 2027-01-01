"""The audit measures a known synthetic dataset correctly, renders only aggregates, and the
sequential-structure test tells ordered data from unordered data."""

from __future__ import annotations

import json

import numpy as np
import polars as pl
import pytest
from _data_fixtures import write_processed

from reco import config
from reco.data import audit as audit_mod
from reco.data import seqtest
from reco.data.datacard import lab_document, markdown

BLOCK_TYPES = {"cards", "table", "line", "bar", "scatter", "items", "note", "kv", "code"}
TONES = {"neutral", "info", "warning", "success", "danger"}


@pytest.fixture()
def processed(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "INTERIM", tmp_path / "interim")
    frames = write_processed(tmp_path / "processed")
    return tmp_path / "processed", frames


@pytest.fixture()
def result(processed, monkeypatch):
    root, _ = processed
    monkeypatch.setattr(audit_mod, "check_urls", lambda urls, **_: [200] * (len(urls) - 1) + [404])
    return audit_mod.audit(
        root,
        image_sample=5,
        sequential=False,
        overlap_path=root / "missing.json",
        shuffle_path=root / "missing.json",
    )


def test_wilson_interval():
    lo, hi = audit_mod.wilson(200, 200)
    assert hi == 1.0 and 0.98 < lo < 0.985
    lo, hi = audit_mod.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)
    assert audit_mod.wilson(0, 0) == (0.0, 1.0)


def test_gini():
    assert audit_mod.gini(np.array([5, 5, 5, 5])) == pytest.approx(0.0)
    assert audit_mod.gini(np.array([0, 0, 0, 10])) == pytest.approx(0.75)
    assert audit_mod.gini(np.array([])) == 0.0


def test_audit_counts_match_the_frames(result, processed):
    _, frames = processed
    items, users, inter = frames["items"], frames["users"], frames["interactions"]
    assert result["overview"] == {
        "items": 12,
        "users": 6,
        "interactions": inter.height,
        "categories": 6,
        "departments": 2,
        "density": inter.height / (12 * 6),
    }
    # nulls and empties
    nulls = {(n["table"], n["column"]): n for n in result["nulls"]}
    assert nulls[("categories", "parent_id")]["nulls"] == 2
    assert nulls[("items", "brand")]["empty"] == 1
    assert nulls[("items", "features")]["empty"] == 1
    assert nulls[("items", "description")]["empty"] == 3
    assert nulls[("items", "first_train_ts")]["nulls"] == items.filter(pl.col("n_train") == 0).height
    assert nulls[("interactions", "ts")]["nulls"] == 0 and nulls[("interactions", "ts")]["empty"] is None
    # duplicates: keys are unique in the fixture
    assert result["duplicates"]["items_duplicate_parent_asin"] == 0
    assert result["duplicates"]["interactions_duplicate_user_item"] == 0
    # prices
    assert result["prices"]["overall"]["min"] == 5.0 and result["prices"]["overall"]["max"] == 5.0 + 3.5 * 11
    assert [r["dept"] for r in result["prices"]["per_department"]] == ["electronics", "home"]
    # categories
    assert result["categories"]["per_level"] == [
        {"level": 0, "categories": 2},
        {"level": 1, "categories": 2},
        {"level": 2, "categories": 2},
    ]
    assert result["categories"]["items_by_path_depth"] == [
        {"depth": 2, "items": 1},
        {"depth": 3, "items": 11},
    ]
    # distributions
    assert result["distributions"]["per_user"]["min"] == int(users["n_interactions"].min())
    assert sum(r["users"] for r in result["distributions"]["per_user_histogram"]) == 6
    assert sum(r["items"] for r in result["distributions"]["per_item_histogram"]) == 12
    assert sum(r["interactions"] for r in result["distributions"]["ratings"]) == inter.height
    # departments and split
    assert sum(d["interactions"] for d in result["departments"]) == inter.height
    per_split = {r["split"]: r["interactions"] for r in result["split"]["per_split"]}
    assert per_split == frames["split"]["interactions"]
    assert (
        result["split"]["cold"]["items_no_training_interactions"]
        == items.filter(pl.col("n_train") == 0).height
    )
    # users across departments and baskets
    assert (
        result["cross_department"]["users_in_2plus_departments"]
        == users.filter(pl.col("n_depts") >= 2).height
    )
    assert result["baskets"]["total"] == inter["basket_id"].n_unique()
    multi = inter.group_by("basket_id").len().filter(pl.col("len") >= 2).height
    assert multi >= 1 and result["baskets"]["with_2plus_items"] == multi
    assert result["validation"]["ok"] and result["validation"]["failed"] == []
    assert "overlap_2018" not in result and "sequential" not in result
    assert "sequential_models" not in result


def test_timestamp_anomalies_are_counted(processed, monkeypatch):
    root, frames = processed
    inter = frames["interactions"]
    first = inter.row(0, named=True)
    extra = pl.DataFrame(
        {
            "user_idx": [first["user_idx"], 0],
            "item_idx": [11 - first["item_idx"], 9],
            "rating": [5.0, 5.0],
            "ts": [first["ts"], 500_000_000_000],  # an identical timestamp, and one from 1985
            "split": [0, 0],
            "basket_id": [first["basket_id"], 9999],
        },
        schema=inter.schema,
    )
    pl.concat([inter, extra]).write_parquet(root / "interactions.parquet")
    con = audit_mod.connect(root)
    ts = audit_mod.timestamp_audit(con)
    con.close()
    assert ts["before_release_start"] == 1 and ts["before_2000"] == 1
    assert ts["same_user_same_timestamp_rows"] >= 2
    assert ts["per_year"][0] == {"year": 1985, "interactions": 1}


def test_price_outliers_are_flagged(processed):
    root, frames = processed
    items = frames["items"].with_columns(
        pl.when(pl.col("item_idx") == 0).then(19_999.0).otherwise(pl.col("price")).alias("price")
    )
    items.write_parquet(root / "items.parquet")
    con = audit_mod.connect(root)
    prices = audit_mod.price_audit(con)
    con.close()
    assert prices["counts"]["over_5000"] == 1
    assert prices["outliers"]["high_extreme"] == 1


def test_image_check_summary(result):
    live = result["images"]["live_check"]
    assert live["sampled_items"] == 5
    assert live["large"]["ok"] == 4 and live["large"]["status_counts"] == {"200": 4, "404": 1}
    assert live["large"]["success_rate"] == pytest.approx(0.8)
    assert live["large"]["ci_low"] < 0.8 < live["large"]["ci_high"]
    assert result["images"]["with_hires"] == 12 and result["images"]["hosts"][0]["host"] == "img.example"


def test_check_urls_falls_back_to_get(monkeypatch):
    import httpx

    seen = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.url.path == "/head-refused":
            return httpx.Response(405 if request.method == "HEAD" else 206)
        if request.url.path == "/gone":
            return httpx.Response(404)
        if request.url.path == "/down":
            raise httpx.ConnectError("no route")
        return httpx.Response(200)

    real = httpx.Client
    monkeypatch.setattr(httpx, "Client", lambda **kw: real(transport=httpx.MockTransport(handler), **kw))
    codes = audit_mod.check_urls(
        ["https://x.test/ok", "https://x.test/head-refused", "https://x.test/gone", "https://x.test/down"],
        workers=2,
    )
    assert codes == [200, 206, 404, None]
    assert ("GET", "/head-refused") in seen


def _row_level_strings(frames) -> list[str]:
    return (
        frames["items"]["parent_asin"].to_list()
        + frames["items"]["title"].to_list()
        + frames["users"]["user_id"].to_list()
        + frames["items"]["image_hires"].to_list()
    )


def test_renderers_emit_aggregates_only(result, processed, tmp_path):
    _, frames = processed
    result = {
        **result,
        "sequential": _sequential_result(),
        "sequential_models": _shuffle_result(),
        "overlap_2018": _overlap_result(),
    }
    card = markdown(result)
    doc = lab_document(result)
    text = json.dumps(doc)
    for needle in _row_level_strings(frames):
        assert needle not in card and needle not in text
    assert card.startswith("# Data card")
    for heading in ("Headline counts", "Missing values", "Duplicates", "Prices", "Timestamps", "Category tree",
                    "Images", "Departments", "Global temporal split", "Cold start", "Baskets",
                    "Sequential structure", "Overlap with Amazon Reviews 2018"):  # fmt: skip
        assert heading in card
    assert "| Items | 12 |" in card
    assert "### The same test with the trained models" in card
    assert "**The next item (the paper's target)**" in card
    assert "**Every item of the validation period (this project's target)**" in card
    # the period table, then the next-item table with its Jaccard column and its own reading
    assert (
        "| `sasrec` | 4.00% | 2.00% | -50.0% [-60.0%, -40.0%] | -55.0% [-65.0%, -45.0%] | uses the order |"
        in card
    )
    assert (
        "| `sasrec` | 2.00% | 0.50% | -70.0% [-80.0%, -60.0%] | -70.0% [-80.0%, -60.0%] | 0.31 | uses the order |"
        in card
    )
    assert (
        "| `ease` | 1.50% | 0.73% | -20.0% [-30.0%, -10.0%] | -20.0% [-30.0%, -10.0%] | 0.80 | mixed: the measures disagree |"
        in card
    )
    assert (
        "| `ease` | 3.00% | 2.91% | -3.0% [-6.0%, +1.0%] |" in card
        and "| `dead` | 0.00% | 0.00% | n/a | n/a |" in card
    )
    assert (
        "the paper's target, a shuffle costs 2 of 2 models more than 10% of HitRate@10 (`sasrec`, `ease`)"
        in card
    )
    assert "a shuffle costs 1 of 2 models more than 10% of HitRate@10 (`sasrec`); `ease` loses less" in card
    assert (
        "the model-based version of the paper's test follows" in card and "already in the history" not in card
    )

    assert doc["kind"] == "data_card" and doc["generated_at"] == result["generated_at"]
    data = doc["data"]
    assert data["title"] and data["summary"]
    assert all(b["tone"] in TONES for b in data["badges"])
    ids = [s["id"] for s in data["sections"]]
    assert len(ids) == len(set(ids)) and {
        "overview",
        "quality",
        "split",
        "sequential",
        "sequential_models",
        "overlap_2018",
    } <= set(ids)
    models = next(s for s in data["sections"] if s["id"] == "sequential_models")
    bar, next_table, period_table = models["blocks"][:3]
    assert "`" not in models["text"] and "costs 1 of 2 models" in models["text"]
    assert bar["categories"] == ["sasrec", "ease"]  # a model with no hit has no change to draw
    assert [s["name"] for s in bar["series"]] == ["Next item", "Every item of the period"]
    assert [r["model"] for r in next_table["rows"]] == ["sasrec", "ease", "dead"]
    assert "jaccard" in {c["key"] for c in next_table["columns"]}
    assert "jaccard" not in {c["key"] for c in period_table["columns"]}
    assert [r["reading"] for r in next_table["rows"]][1] == "mixed: the measures disagree"
    for section in data["sections"]:
        assert section["title"] and isinstance(section["text"], str)
        for block in section["blocks"]:
            assert block["type"] in BLOCK_TYPES
            if block["type"] == "table":
                keys = {c["key"] for c in block["columns"]}
                assert all(keys <= set(row) | keys for row in block["rows"])
                assert all(
                    c["format"] in {"number", "percent", "currency", "integer", "text", "ci"}
                    for c in block["columns"]
                )
            if block["type"] == "bar":
                assert all(len(s["values"]) == len(block["categories"]) for s in block["series"])
            if block["type"] == "note":
                assert block["tone"] in TONES

    card_path, lab_path = audit_mod.write(
        result, tmp_path / "docs" / "data-card.md", tmp_path / "lab" / "data_card.json"
    )
    assert card_path.read_text(encoding="utf-8") == card
    assert json.loads(lab_path.read_text(encoding="utf-8"))["kind"] == "data_card"


def test_renderers_cope_without_optional_sections(result):
    result = {k: v for k, v in result.items() if k != "validation"}
    result["images"] = {**result["images"], "live_check": None}
    card = markdown(result)
    assert "Not run in this audit." in card and "Status: unverified" in card
    assert {s["id"] for s in lab_document(result)["data"]["sections"]}.isdisjoint(
        {"sequential", "sequential_models", "overlap_2018"}
    )
    assert "The same test with the trained models" not in card


def test_the_model_shuffle_test_is_read_only_for_this_dataset(processed, monkeypatch):
    root, _ = processed
    monkeypatch.setattr(audit_mod, "check_urls", lambda urls, **_: [200] * len(urls))
    version = audit_mod.provenance(root)["dataset_version"]
    assert version
    path = root / "seqshuffle.json"

    def run():
        return audit_mod.audit(
            root,
            image_sample=2,
            sequential=True,
            validate=False,
            overlap_path=root / "missing.json",
            shuffle_path=path,
        )

    path.write_text(json.dumps({**_shuffle_result(), "dataset_version": "another"}), encoding="utf-8")
    assert "sequential_models" not in run()
    path.write_text(
        json.dumps({**_shuffle_result(), "dataset_version": version, "rows": []}), encoding="utf-8"
    )
    assert "sequential_models" not in run()
    path.write_text(json.dumps({**_shuffle_result(), "dataset_version": version}), encoding="utf-8")
    out = run()
    assert [r["model"] for r in out["sequential_models"]["rows"]] == ["sasrec", "ease", "dead"]
    card = markdown(out)
    assert "still to be run when the sequence" not in card
    assert "the model-based version of the paper's test follows" in card


def test_audit_includes_overlap_file(processed, monkeypatch):
    root, _ = processed
    path = root / "overlap2018.json"
    path.write_text(json.dumps(_overlap_result()), encoding="utf-8")
    monkeypatch.setattr(audit_mod, "check_urls", lambda urls, **_: [200] * len(urls))
    out = audit_mod.audit(root, image_sample=2, sequential=True, validate=False, overlap_path=path)
    assert out["overlap_2018"]["found_in_2018"] == 4
    assert out["sequential"]["tasks"] > 0 and "validation" not in out


# --------------------------------------------------------------------------------------
# sequential-structure test
# --------------------------------------------------------------------------------------


def _chain_dataset(n_users=400, n_items=600, length=12, ordered=True, seed=0):
    """Users walk a fixed cycle of items. `ordered=False` keeps each user's items and scrambles their order."""
    rng = np.random.default_rng(seed)
    users, items, ts = [], [], []
    for u in range(n_users):
        start = int(rng.integers(0, n_items))
        seq = [(start + k) % n_items for k in range(length)]
        times = np.sort(rng.integers(0, 10_000, length)) * 3_600_000 + 1_500_000_000_000
        if not ordered:
            rng.shuffle(seq)
        users += [u] * length
        items += seq
        ts += times.tolist()
    user, item, t = np.array(users, np.int32), np.array(items, np.int32), np.array(ts, np.int64)
    cut = np.quantile(t, 0.7)
    split = np.where(t < cut, 0, 1).astype(np.int8)
    return user, item, t, split, n_items


def test_sequential_data_is_detected():
    user, item, ts, split, n_items = _chain_dataset(ordered=True)
    r = seqtest.sequential_structure_test(user, item, ts, split, n_items, n_shuffles=3, n_boot=200, seed=1)
    assert r["verdict"] == "sequential"
    assert r["hit_rate"]["true"]["value"] > 0.9
    assert r["hit_rate"]["shuffled_input"]["value"] < r["hit_rate"]["true"]["value"] * 0.6
    assert r["relative_change_vs_true"]["shuffled_input"]["ci_high"] < -0.10
    ci = r["hit_rate"]["true"]
    assert ci["ci_low"] <= ci["value"] <= ci["ci_high"]
    assert r["rules"]["bigrams_true"] > r["rules"]["bigrams_shuffled_mean"]
    assert r["rules"]["trigrams_true"] > r["rules"]["trigrams_shuffled_mean"]
    assert r["tasks"] == int((split == 1).sum()) - len(set(user[split == 1]) - set(user[split == 0]))


def test_unordered_data_is_not_called_sequential():
    user, item, ts, split, n_items = _chain_dataset(ordered=False)
    r = seqtest.sequential_structure_test(user, item, ts, split, n_items, n_shuffles=3, n_boot=200, seed=1)
    assert r["verdict"] != "sequential"
    assert abs(r["relative_change_vs_true"]["shuffled_input"]["value"]) < 0.25
    assert r["rules"]["bigrams_true"] <= 2 * r["rules"]["bigrams_shuffled_mean"] + 5


def test_sequential_test_is_deterministic_and_ignores_the_test_period():
    user, item, ts, split, n_items = _chain_dataset(n_users=150)
    a = seqtest.sequential_structure_test(user, item, ts, split, n_items, n_shuffles=2, n_boot=50, seed=3)
    b = seqtest.sequential_structure_test(user, item, ts, split, n_items, n_shuffles=2, n_boot=50, seed=3)
    assert a == b
    # relabelling the latest validation events as test (code 2) removes them from the tasks entirely
    late = ts >= np.quantile(ts, 0.9)
    with_test = np.where(late, 2, split).astype(np.int8)
    c = seqtest.sequential_structure_test(user, item, ts, with_test, n_items, n_shuffles=2, n_boot=50, seed=3)
    assert c["tasks"] < a["tasks"] and c["train_transitions"] == a["train_transitions"]


def test_sequential_test_needs_validation_tasks():
    user, item, ts, split, n_items = _chain_dataset(n_users=20)
    with pytest.raises(ValueError, match="nothing to test"):
        seqtest.sequential_structure_test(user, item, ts, np.zeros_like(split), n_items)


def _sequential_result():
    user, item, ts, split, n_items = _chain_dataset(n_users=120)
    return seqtest.sequential_structure_test(user, item, ts, split, n_items, n_shuffles=2, n_boot=50, seed=0)


def _shuffle_result():
    def ci(value, low, high):
        return {"value": value, "ci_low": low, "ci_high": high}

    def row(model, true, shuffled, change, ndcg, next_change, jaccard, verdict, verdict_next):
        flat = {"hitrate": ci(true, true, true), "ndcg": ci(true / 2, true / 2, true / 2)}
        moved = {"hitrate": ci(shuffled, shuffled, shuffled), "ndcg": ci(shuffled / 2, 0.0, 1.0)}
        return {
            "model": model,
            "family": "test",
            "true": {**flat, **{f"next_{k}": ci(v["value"] / 2, 0.0, 1.0) for k, v in flat.items()}},
            "shuffled": {**moved, **{f"next_{k}": ci(v["value"] / 4, 0.0, 1.0) for k, v in moved.items()}},
            "relative_change": {
                "hitrate": change,
                "ndcg": ndcg,
                "next_hitrate": next_change,
                "next_ndcg": next_change,
            },
            "jaccard": ci(jaccard, jaccard, jaccard),
            "verdict": verdict,
            "verdict_next": verdict_next,
            "seconds": 1.0,
        }

    none = ci(None, None, None)
    return {
        "generated_at": "2027-01-01T00:00:00+00:00",
        "dataset_version": "synthetic",
        "split": "val",
        "fitted_on": "train",
        "k": 10,
        "window": 50,
        "n_shuffles": 5,
        "n_bootstrap": 300,
        "seed": 0,
        "n_users": 1000,
        "users_with_two_or_more": 1000,
        "users_left_out_one_item": 40,
        "next_item_already_in_history": 0.0,
        "weak_above": -0.10,
        "weak_jaccard_above": 1 / 3,
        "reference": "Klenitskiy et al., RecSys 2024 (arXiv:2408.12008)",
        "rows": [
            row("sasrec", 0.04, 0.02, ci(-0.5, -0.6, -0.4), ci(-0.55, -0.65, -0.45),
                ci(-0.7, -0.8, -0.6), 0.31, "sequential", "sequential"),
            row("ease", 0.03, 0.0291, ci(-0.03, -0.06, 0.01), ci(-0.04, -0.07, 0.0),
                ci(-0.2, -0.3, -0.1), 0.8, "weak", "mixed"),
            row("dead", 0.0, 0.0, none, none, none, 1.0, None, None),
        ],
        "skipped": {},
    }  # fmt: skip


def _overlap_result():
    kind = {
        "items_with_list": 3,
        "share_of_found": 0.75,
        "share_of_catalog": 0.25,
        "targets_listed": 20,
        "targets_in_catalog": 5,
        "target_share_in_catalog": 0.25,
        "items_with_in_catalog_target": 2,
        "share_of_catalog_with_in_catalog_target": 2 / 12,
    }
    return {
        "catalog_items": 12,
        "found_in_2018": 4,
        "found_share": 4 / 12,
        "also_buy": kind,
        "also_view": kind,
        "per_department": [
            {"dept": "home", "items": 6, "found": 4, "with_also_buy": 3, "with_also_buy_in_catalog": 2, "with_also_view_in_catalog": 2}
        ],
        "items_first_reviewed_before_2018_10": 12,
        "found_among_those": 4,
        "sources": [{"category": "Video_Games", "source_bytes": 10, "lines_scanned": 5, "matched": 4, "complete": True, "url": "u"}],
        "complete": True,
        "measured_at": "2026-12-25T00:00:00+00:00",
    }  # fmt: skip
