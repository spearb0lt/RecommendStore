"""Schemas and cross-file checks of the processed dataset: a clean dataset passes, and each kind of
corruption is caught by the check that is meant to catch it."""

from __future__ import annotations

import json

import polars as pl
import pytest
from _data_fixtures import DAY, make_frames, write_processed
from typer.testing import CliRunner

from reco.data import schemas
from reco.data.schemas import reviews_schema, run_schema, validate_frames, validate_processed

DEPTS = ["electronics", "home"]


def _validate(frames):
    return validate_frames(
        frames["items"],
        frames["categories"],
        frames["users"],
        frames["interactions"],
        split=frames["split"],
        stats=frames["stats"],
    )


def _failed(report) -> list[str]:
    return [f"{r.table}|{r.check}" for r in report.failed]


def test_clean_dataset_passes_every_check():
    report = _validate(make_frames())
    assert report.ok, _failed(report)
    assert len(report.results) > 100
    assert report.rows == {"items": 12, "categories": 6, "users": 6, "interactions": 39}
    assert {r.table for r in report.results} == {"items", "categories", "users", "interactions", "cross"}


def _set(frame: pl.DataFrame, row: int, column: str, value) -> pl.DataFrame:
    idx = pl.int_range(pl.len())
    return frame.with_columns(
        pl.when(idx == row)
        .then(pl.lit(value, dtype=frame.schema[column]))
        .otherwise(pl.col(column))
        .alias(column)
    )


CORRUPTIONS = [
    # (table, mutate, text expected in a failed check)
    ("items", lambda f: _set(f, 0, "price", -1.0), "items|price: greater_than(0)"),
    ("items", lambda f: _set(f, 0, "price", 50_000.0), "items|price: less_than_or_equal_to"),
    ("items", lambda f: _set(f, 1, "parent_asin", f["parent_asin"][0]), "items|parent_asin: unique"),
    ("items", lambda f: _set(f, 1, "parent_asin", "not-an-asin"), "items|parent_asin: str_matches"),
    ("items", lambda f: _set(f, 2, "title", None), "items|title: not null"),
    ("items", lambda f: _set(f, 2, "dept", "garden"), "items|dept: isin"),
    ("items", lambda f: _set(f, 2, "image_hires", "ftp://x/y.jpg"), "items|image_hires: str_startswith"),
    ("items", lambda f: _set(f, 2, "rating_avg", 7.5), "items|rating_avg: in_range"),
    ("items", lambda f: _set(f, 2, "segment", "middle"), "items|segment: isin"),
    ("items", lambda f: f.with_columns(pl.col("item_idx") + 1), "items|item_idx_contiguous"),
    ("items", lambda f: f.with_columns(pl.col("price").cast(pl.Float32)), "items|price: dtype"),
    ("items", lambda f: _set(f, 0, "n_train", 99), "items|n_train_le_n_all"),
    ("items", lambda f: _set(f, 0, "n_all", 99), "cross|items.n_all equals"),
    ("items", lambda f: _set(f, 0, "category_id", 77), "cross|items.category_id exists"),
    ("items", lambda f: _set(f, 0, "category_l1_id", 4), "cross|items.category_l1_id is a level-1"),
    ("items", lambda f: _set(f, 0, "dept", "home"), "cross|items.dept equals the department"),
    ("categories", lambda f: _set(f, 5, "parent_id", 0), "cross|categories.parent_id is a category one level up"),
    ("categories", lambda f: _set(f, 0, "parent_id", 1), "categories|root_iff_no_parent"),
    ("categories", lambda f: _set(f, 3, "level", 5), "categories|level: isin"),
    ("users", lambda f: _set(f, 0, "n_interactions", 3), "users|n_interactions: greater_than_or_equal_to(5)"),
    ("users", lambda f: _set(f, 0, "n_interactions", 9), "cross|users.n_interactions equals"),
    ("users", lambda f: _set(f, 1, "user_id", f["user_id"][0]), "users|user_id: unique"),
    ("users", lambda f: _set(f, 0, "last_ts", f["first_ts"][0] - 1), "users|first_ts_le_last_ts"),
    ("users", lambda f: _set(f, 0, "n_depts", 1 if f["n_depts"][0] != 1 else 2), "cross|users.n_depts equals"),
    ("interactions", lambda f: _set(f, 0, "item_idx", 500), "cross|interactions.item_idx exists in items"),
    ("interactions", lambda f: _set(f, 0, "user_idx", 500), "cross|interactions.user_idx exists in users"),
    ("interactions", lambda f: _set(f, 0, "rating", 0.0), "interactions|rating: isin"),
    ("interactions", lambda f: _set(f, 0, "split", 2), "cross|interactions.split follows the global cut-offs"),
    ("interactions", lambda f: _set(f, 0, "ts", 5), "interactions|ts: in_range"),
    ("interactions", lambda f: pl.concat([f, f.head(1)]), "interactions|unique ['user_idx', 'item_idx']"),
    ("interactions", lambda f: f.with_columns(pl.lit(0, dtype=pl.Int32).alias("basket_id")), "cross|a basket holds one user"),
    ("interactions", lambda f: f.with_columns(pl.int_range(pl.len(), dtype=pl.Int32).alias("basket_id")), "cross|a user's UTC day maps to one basket"),
    ("interactions", lambda f: f.drop("basket_id"), "interactions|"),
]  # fmt: skip


@pytest.mark.parametrize(("table", "mutate", "expected"), CORRUPTIONS, ids=[c[2] for c in CORRUPTIONS])
def test_each_corruption_is_caught(table, mutate, expected):
    frames = make_frames()
    frames[table] = mutate(frames[table])
    report = _validate(frames)
    assert not report.ok
    assert any(expected in f for f in _failed(report)), _failed(report)
    hit = next(r for r in report.failed if expected in f"{r.table}|{r.check}")
    assert hit.failures >= 1


def test_failure_report_carries_counts_not_values():
    frames = make_frames()
    secret = "Synthetic product number 3"
    frames["items"] = _set(frames["items"], 3, "price", -4.0)
    text = json.dumps(_validate(frames).to_dict())
    assert secret not in text and "B000000003" not in text and "AUSER" not in text


def test_split_cutoffs_must_be_day_boundaries():
    frames = make_frames()
    frames["split"] = {**frames["split"], "t_val_ms": frames["split"]["t_val_ms"] + 5}
    assert any("UTC day boundaries" in f for f in _failed(_validate(frames)))


def test_validate_processed_reads_files_and_checks_the_manifest(tmp_path):
    write_processed(tmp_path)
    report = validate_processed(tmp_path)
    assert report.ok, _failed(report)
    assert any(r.table == "manifest" for r in report.results)

    # rewriting a file without updating the manifest is detected
    items = pl.read_parquet(tmp_path / "items.parquet")
    items.with_columns(pl.col("price") + 1).write_parquet(tmp_path / "items.parquet")
    assert "manifest|file sizes and sha256 match manifest.json" in _failed(validate_processed(tmp_path))


def test_validate_processed_reports_missing_files(tmp_path):
    write_processed(tmp_path)
    (tmp_path / "users.parquet").unlink()
    report = validate_processed(tmp_path)
    assert not report.ok and _failed(report) == ["users|users.parquet exists"]


def test_cli_exit_code(tmp_path):
    from reco.data.cli import app

    write_processed(tmp_path)
    runner = CliRunner()
    ok = runner.invoke(app, ["validate", "--root", str(tmp_path)])
    assert ok.exit_code == 0 and "OK" in ok.output

    inter = pl.read_parquet(tmp_path / "interactions.parquet")
    inter.with_columns(pl.lit(9.0, dtype=pl.Float32).alias("rating")).write_parquet(
        tmp_path / "interactions.parquet"
    )
    bad = runner.invoke(app, ["validate", "--root", str(tmp_path)])
    assert bad.exit_code == 1 and "FAIL" in bad.output and "FAILED" in bad.output

    as_json = runner.invoke(app, ["validate", "--root", str(tmp_path), "--json"])
    assert as_json.exit_code == 1 and json.loads(as_json.output)["ok"] is False


def _reviews(n: int = 4) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "review_id": [i // 2 * 1000 + i % 2 for i in range(n)],
            "item_idx": [i // 2 for i in range(n)],
            "parent_asin": [f"B0{i // 2:08d}" for i in range(n)],
            "rank": [i % 2 for i in range(n)],
            "user_id": [f"U{i}" for i in range(n)],
            "rating": [5.0] * n,
            "title": ["Great"] * n,
            "text": ["It works as described."] * n,
            "ts": [1_600_000_000_000 + i * DAY for i in range(n)],
            "verified": [True] * n,
            "helpful_votes": [n - i for i in range(n)],
        },
        schema_overrides={
            "item_idx": pl.Int32,
            "rank": pl.Int16,
            "rating": pl.Float32,
            "helpful_votes": pl.Int32,
        },
    )


def test_reviews_schema():
    report = schemas.ValidationReport(root="mem")
    run_schema(report, "reviews", reviews_schema(), _reviews())
    assert report.ok, _failed(report)

    for mutate, expected in (
        (lambda f: _set(f, 0, "rating", 6.0), "rating"),
        (lambda f: _set(f, 0, "text", ""), "text"),
        (lambda f: _set(f, 1, "review_id", 0), "review_id"),
        (lambda f: _set(f, 0, "review_id", 5), "review_id_is_item_idx_times_1000_plus_rank"),
        (lambda f: _set(f, 0, "helpful_votes", -1), "helpful_votes"),
    ):
        report = schemas.ValidationReport(root="mem")
        run_schema(report, "reviews", reviews_schema(), mutate(_reviews()))
        assert any(expected in f for f in _failed(report)), (expected, _failed(report))
