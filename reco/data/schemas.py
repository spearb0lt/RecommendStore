"""Validated schemas for the processed dataset (`data/processed/*.parquet`).

Two layers:

1. One Pandera schema per file: column types, nullability, value ranges, uniqueness and
   within-file consistency rules.
2. Cross-file checks that Pandera cannot express on a single frame: foreign keys between the four
   tables, denormalised counters that must agree with the interaction log, the split codes against
   the frozen cut-offs in `split.json`, the basket rule, and the file hashes in `manifest.json`.

`validate_processed()` runs both layers and returns a report; `reco data validate` prints it and
exits non-zero when anything fails. Failure messages carry counts only, never row values, so a
report can be pasted into a public issue.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import pandera.polars as pa
import polars as pl
from pandera.polars import PolarsData

from reco import config
from reco.data.sources import DEPARTMENTS

DAY_MS = 86_400_000
TABLES = ("items", "categories", "users", "interactions")
DEPT_SLUGS = [d.slug for d in DEPARTMENTS]
# The first Amazon review in the 2023 release is from May 1996; nothing may be older or in the future
# relative to the release (September 2023, with a margin).
TS_MIN_MS = 831_000_000_000  # 1996-05-02
TS_MAX_MS = 1_704_067_200_000  # 2024-01-01
MAX_PRICE = 20_000.0


def _frame_check(expr: pl.Expr, name: str) -> pa.Check:
    """A frame-level rule: `expr` must be true on every row."""

    def fn(data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(expr.fill_null(False).alias(name))

    return pa.Check(fn, name=name, error=name)


def _contiguous(col: str) -> pa.Check:
    """`col` is exactly 0..n-1 (given uniqueness, min 0 and max n-1 are enough)."""
    expr = (pl.col(col).min() == 0) & (pl.col(col).max() == pl.len() - 1)

    def fn(data: PolarsData) -> pl.LazyFrame:
        return data.lazyframe.select(expr.fill_null(False).alias(f"{col}_contiguous"))

    return pa.Check(fn, name=f"{col}_contiguous", error=f"{col}_contiguous")


def items_schema(depts: list[str] | None = None) -> pa.DataFrameSchema:
    depts = depts or DEPT_SLUGS
    count = pa.Check.ge(0)
    return pa.DataFrameSchema(
        {
            "item_idx": pa.Column(pl.Int32, count, unique=True),
            "parent_asin": pa.Column(pl.String, pa.Check.str_matches(r"^[A-Z0-9]{10}$"), unique=True),
            "dept": pa.Column(pl.String, pa.Check.isin(depts)),
            "title": pa.Column(pl.String, pa.Check.str_length(5, 300)),
            "brand": pa.Column(pl.String, pa.Check.str_length(0, 80)),
            "price": pa.Column(pl.Float64, [pa.Check.gt(0), pa.Check.le(MAX_PRICE)]),
            "category_id": pa.Column(pl.Int32, count),
            "category_l1_id": pa.Column(pl.Int32, count),
            "category_path": pa.Column(pl.List(pl.String)),
            "image_large": pa.Column(pl.String, pa.Check.str_startswith("http")),
            "image_hires": pa.Column(pl.String, pa.Check.str_startswith("http")),
            "images_json": pa.Column(pl.String, pa.Check.str_startswith("[")),
            "features": pa.Column(pl.List(pl.String)),
            "description": pa.Column(pl.String, pa.Check.str_length(0, 4000)),
            "details_json": pa.Column(pl.String, pa.Check.str_startswith("{")),
            "rating_avg": pa.Column(pl.Float64, pa.Check.between(1.0, 5.0), nullable=True),
            "rating_count": pa.Column(pl.Int64, count),
            "n_ratings_5core": pa.Column(pl.Int64, pa.Check.ge(1)),
            "segment": pa.Column(pl.String, pa.Check.isin(["head", "tail"])),
            "r1": pa.Column(pl.Int32, count),
            "r2": pa.Column(pl.Int32, count),
            "r3": pa.Column(pl.Int32, count),
            "r4": pa.Column(pl.Int32, count),
            "r5": pa.Column(pl.Int32, count),
            "n_train": pa.Column(pl.Int32, count),
            "first_train_ts": pa.Column(pl.Int64, pa.Check.between(TS_MIN_MS, TS_MAX_MS), nullable=True),
            "n_all": pa.Column(pl.Int32, count),
            "first_ts": pa.Column(pl.Int64, pa.Check.between(TS_MIN_MS, TS_MAX_MS), nullable=True),
        },
        checks=[
            _contiguous("item_idx"),
            _frame_check(pl.col("category_path").list.len().is_between(2, 3), "category_path_depth_2_or_3"),
            _frame_check(pl.col("n_train") <= pl.col("n_all"), "n_train_le_n_all"),
            _frame_check(
                (pl.col("n_train") == 0) == pl.col("first_train_ts").is_null(), "first_train_ts_iff_n_train"
            ),
            _frame_check((pl.col("n_all") == 0) == pl.col("first_ts").is_null(), "first_ts_iff_n_all"),
            _frame_check(
                pl.col("first_train_ts").is_null() | (pl.col("first_train_ts") == pl.col("first_ts")),
                "first_train_ts_equals_first_ts",
            ),
        ],
        strict=True,
        name="items",
    )


def categories_schema(depts: list[str] | None = None) -> pa.DataFrameSchema:
    depts = depts or DEPT_SLUGS
    return pa.DataFrameSchema(
        {
            "category_id": pa.Column(pl.Int32, pa.Check.ge(0), unique=True),
            "parent_id": pa.Column(pl.Int32, pa.Check.ge(0), nullable=True),
            "level": pa.Column(pl.Int8, pa.Check.isin([0, 1, 2])),
            "name": pa.Column(pl.String, pa.Check.str_length(1, 300)),
            "dept": pa.Column(pl.String, pa.Check.isin(depts)),
            "path": pa.Column(pl.String, pa.Check.str_length(1, 1000), unique=True),
        },
        checks=[
            _contiguous("category_id"),
            _frame_check((pl.col("level") == 0) == pl.col("parent_id").is_null(), "root_iff_no_parent"),
            _frame_check(pl.col("path").str.ends_with(pl.col("name")), "path_ends_with_name"),
        ],
        strict=True,
        name="categories",
    )


def users_schema(min_interactions: int = 5, n_depts: int | None = None) -> pa.DataFrameSchema:
    n_depts = n_depts or len(DEPT_SLUGS)
    ts = pa.Check.between(TS_MIN_MS, TS_MAX_MS)
    return pa.DataFrameSchema(
        {
            "user_idx": pa.Column(pl.Int32, pa.Check.ge(0), unique=True),
            "user_id": pa.Column(pl.String, pa.Check.str_length(1, 64), unique=True),
            "n_interactions": pa.Column(pl.Int32, pa.Check.ge(min_interactions)),
            "n_depts": pa.Column(pl.Int32, pa.Check.between(1, n_depts)),
            "first_ts": pa.Column(pl.Int64, ts),
            "last_ts": pa.Column(pl.Int64, ts),
        },
        checks=[
            _contiguous("user_idx"),
            _frame_check(pl.col("first_ts") <= pl.col("last_ts"), "first_ts_le_last_ts"),
            _frame_check(pl.col("n_depts") <= pl.col("n_interactions"), "n_depts_le_n_interactions"),
        ],
        strict=True,
        name="users",
    )


def interactions_schema() -> pa.DataFrameSchema:
    return pa.DataFrameSchema(
        {
            "user_idx": pa.Column(pl.Int32, pa.Check.ge(0)),
            "item_idx": pa.Column(pl.Int32, pa.Check.ge(0)),
            "rating": pa.Column(pl.Float32, pa.Check.isin([1.0, 2.0, 3.0, 4.0, 5.0])),
            "ts": pa.Column(pl.Int64, pa.Check.between(TS_MIN_MS, TS_MAX_MS)),
            "split": pa.Column(pl.Int8, pa.Check.isin([0, 1, 2])),
            "basket_id": pa.Column(pl.Int32, pa.Check.ge(0)),
        },
        unique=["user_idx", "item_idx"],
        strict=True,
        name="interactions",
    )


def reviews_schema() -> pa.DataFrameSchema:
    """`data/processed/reviews.parquet`, written by `reco data reviews` (see `reco/data/reviews.py`)."""
    return pa.DataFrameSchema(
        {
            "review_id": pa.Column(pl.Int64, pa.Check.ge(0), unique=True),
            "item_idx": pa.Column(pl.Int32, pa.Check.ge(0)),
            "parent_asin": pa.Column(pl.String, pa.Check.str_matches(r"^[A-Z0-9]{10}$")),
            "rank": pa.Column(pl.Int16, pa.Check.between(0, 999)),
            "user_id": pa.Column(pl.String, pa.Check.str_length(1, 64)),
            "rating": pa.Column(pl.Float32, pa.Check.between(1.0, 5.0)),
            "title": pa.Column(pl.String, pa.Check.str_length(0, 203)),
            "text": pa.Column(pl.String, pa.Check.str_length(1, 10_000)),
            "ts": pa.Column(pl.Int64, pa.Check.between(TS_MIN_MS, TS_MAX_MS)),
            "verified": pa.Column(pl.Boolean),
            "helpful_votes": pa.Column(pl.Int32, pa.Check.ge(0)),
        },
        checks=[
            _frame_check(
                pl.col("review_id") == pl.col("item_idx").cast(pl.Int64) * 1000 + pl.col("rank"),
                "review_id_is_item_idx_times_1000_plus_rank",
            ),
        ],
        unique=["item_idx", "user_id", "ts"],
        strict=True,
        name="reviews",
    )


# --------------------------------------------------------------------------------------
# report
# --------------------------------------------------------------------------------------


@dataclass
class CheckResult:
    table: str  # one of TABLES, "cross" or "manifest"
    check: str
    ok: bool
    failures: int = 0  # number of offending rows (0 when ok)
    detail: str = ""


@dataclass
class ValidationReport:
    root: str
    rows: dict[str, int] = field(default_factory=dict)
    results: list[CheckResult] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return all(r.ok for r in self.results)

    @property
    def failed(self) -> list[CheckResult]:
        return [r for r in self.results if not r.ok]

    def add(self, table: str, check: str, failures: int, detail: str = "") -> None:
        self.results.append(CheckResult(table, check, failures == 0, int(failures), detail))

    def to_dict(self) -> dict[str, Any]:
        return {
            "root": self.root,
            "ok": self.ok,
            "rows": self.rows,
            "checks": len(self.results),
            "failed": len(self.failed),
            "results": [asdict(r) for r in self.results],
        }


def _check_names(schema: pa.DataFrameSchema) -> list[tuple[str, str]]:
    """Every rule a schema declares, as (column or '', rule name), for the pass list in the report."""
    out: list[tuple[str, str]] = []
    for name, col in schema.columns.items():
        out.append((name, f"dtype {col.dtype}"))
        if not col.nullable:
            out.append((name, "not null"))
        if col.unique:
            out.append((name, "unique"))
        out.extend((name, str(c)) for c in col.checks)
    if schema.unique:
        out.append(("", f"unique {list(schema.unique)}"))
    out.extend(("", c.name or str(c)) for c in schema.checks)
    return out


def run_schema(report: ValidationReport, table: str, schema: pa.DataFrameSchema, df: pl.DataFrame) -> None:
    """Validate one frame and add one result per declared rule (plus any failure Pandera adds itself)."""
    failures: dict[tuple[str, str], int] = {}  # (column, check) -> offending rows; column "" = whole frame
    try:
        schema.validate(df, lazy=True)
    except pa.errors.SchemaErrors as exc:
        grouped = exc.failure_cases.group_by("schema_context", "column", "check").agg(pl.len().alias("n"))
        for context, column, check, n in grouped.iter_rows():
            key = ("" if context == "DataFrameSchema" else (column or ""), str(check))
            failures[key] = failures.get(key, 0) + int(n)

    def matches(rule: str, check: str) -> bool:
        return (
            check == rule
            or (rule.startswith("dtype") and check.startswith("dtype"))
            or (rule == "not null" and check == "not_nullable")
            or (rule == "unique" and check == "field_uniqueness")
            or (rule.startswith("unique [") and check == "multiple_fields_uniqueness")
        )

    explained: set[tuple[str, str]] = set()
    for column, rule in _check_names(schema):
        n = 0
        for (fcol, fcheck), count in failures.items():
            if fcol == column and matches(rule, fcheck):
                n += count
                explained.add((fcol, fcheck))
        report.add(table, f"{column}: {rule}" if column else rule, n)
    for (fcol, fcheck), count in failures.items():  # e.g. a missing or an unexpected column
        if (fcol, fcheck) not in explained:
            report.add(table, f"{fcol}: {fcheck}" if fcol else fcheck, count)


# --------------------------------------------------------------------------------------
# cross-file checks
# --------------------------------------------------------------------------------------


def _count(lf: pl.LazyFrame) -> int:
    return int(lf.select(pl.len()).collect().item())


def cross_checks(
    report: ValidationReport,
    items: pl.DataFrame,
    cats: pl.DataFrame,
    users: pl.DataFrame,
    inter: pl.DataFrame,
    split: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
) -> None:
    """Referential and consistency rules that span files."""
    it, ca, us, x = items.lazy(), cats.lazy(), users.lazy(), inter.lazy()

    # foreign keys
    report.add(
        "cross",
        "interactions.item_idx exists in items",
        _count(x.join(it.select("item_idx"), on="item_idx", how="anti")),
    )
    report.add(
        "cross",
        "interactions.user_idx exists in users",
        _count(x.join(us.select("user_idx"), on="user_idx", how="anti")),
    )
    cat_keys = ca.select(
        pl.col("category_id"), pl.col("level").alias("c_level"), pl.col("dept").alias("c_dept")
    )
    leaf = it.select("item_idx", "dept", "category_id").join(cat_keys, on="category_id", how="left")
    report.add(
        "cross", "items.category_id exists in categories", _count(leaf.filter(pl.col("c_level").is_null()))
    )
    report.add(
        "cross",
        "items.dept equals the department of its category",
        _count(leaf.filter(pl.col("dept") != pl.col("c_dept"))),
    )
    l1 = it.select("item_idx", "dept", pl.col("category_l1_id").alias("category_id")).join(
        cat_keys, on="category_id", how="left"
    )
    report.add(
        "cross",
        "items.category_l1_id is a level-1 category of the same department",
        _count(
            l1.filter(
                pl.col("c_level").is_null() | (pl.col("c_level") != 1) | (pl.col("dept") != pl.col("c_dept"))
            )
        ),
    )
    parents = ca.select(
        pl.col("category_id").alias("parent_id"),
        pl.col("level").alias("p_level"),
        pl.col("dept").alias("p_dept"),
    )
    child = ca.filter(pl.col("parent_id").is_not_null()).join(parents, on="parent_id", how="left")
    report.add(
        "cross",
        "categories.parent_id is a category one level up in the same department",
        _count(
            child.filter(
                pl.col("p_level").is_null()
                | (pl.col("p_level") != pl.col("level") - 1)
                | (pl.col("p_dept") != pl.col("dept"))
            )
        ),
    )

    # denormalised counters against the log
    per_user = x.group_by("user_idx").agg(
        pl.len().alias("n"), pl.col("ts").min().alias("lo"), pl.col("ts").max().alias("hi")
    )
    u = us.join(per_user, on="user_idx", how="left")
    report.add(
        "cross",
        "users.n_interactions equals the user's rows in interactions",
        _count(u.filter(pl.col("n").is_null() | (pl.col("n") != pl.col("n_interactions")))),
    )
    report.add(
        "cross",
        "users.first_ts and last_ts equal the user's min and max ts",
        _count(u.filter((pl.col("lo") != pl.col("first_ts")) | (pl.col("hi") != pl.col("last_ts")))),
    )
    user_depts = (
        x.join(it.select("item_idx", "dept"), on="item_idx", how="inner")
        .group_by("user_idx")
        .agg(pl.col("dept").n_unique().alias("d"))
    )
    report.add(
        "cross",
        "users.n_depts equals the number of departments the user touched",
        _count(us.join(user_depts, on="user_idx", how="left").filter(pl.col("d") != pl.col("n_depts"))),
    )
    per_item = x.group_by("item_idx").agg(
        pl.len().alias("a"),
        (pl.col("split") == 0).sum().alias("t"),
        pl.col("ts").min().alias("f"),
    )
    i = it.select("item_idx", "n_all", "n_train", "first_ts").join(per_item, on="item_idx", how="left")
    report.add(
        "cross",
        "items.n_all equals the item's rows in interactions",
        _count(i.filter(pl.col("a").fill_null(0) != pl.col("n_all"))),
    )
    report.add(
        "cross",
        "items.n_train equals the item's training-period rows",
        _count(i.filter(pl.col("t").fill_null(0) != pl.col("n_train"))),
    )
    report.add(
        "cross",
        "items.first_ts equals the item's first interaction",
        _count(i.filter(pl.col("f").is_not_null() & (pl.col("f") != pl.col("first_ts")))),
    )

    # baskets: one basket is one user's interactions on one UTC day, and nothing else
    keyed = x.select("basket_id", "user_idx", (pl.col("ts") // DAY_MS).alias("day"))
    per_basket = keyed.group_by("basket_id").agg(
        pl.col("user_idx").n_unique().alias("nu"), pl.col("day").n_unique().alias("nd")
    )
    report.add(
        "cross",
        "a basket holds one user and one UTC day",
        _count(per_basket.filter((pl.col("nu") != 1) | (pl.col("nd") != 1))),
    )
    per_day = keyed.group_by("user_idx", "day").agg(pl.col("basket_id").n_unique().alias("nb"))
    report.add("cross", "a user's UTC day maps to one basket", _count(per_day.filter(pl.col("nb") != 1)))

    # split codes against the frozen cut-offs
    if split is not None:
        t_val, t_test = int(split["t_val_ms"]), int(split["t_test_ms"])
        expected = (
            pl.when(pl.col("ts") < t_val)
            .then(0)
            .when(pl.col("ts") < t_test)
            .then(1)
            .otherwise(2)
            .cast(pl.Int8)
        )
        report.add(
            "cross",
            "interactions.split follows the global cut-offs in split.json",
            _count(x.filter(pl.col("split") != expected)),
            f"t_val={split.get('t_val')} t_test={split.get('t_test')}",
        )
        report.add("cross", "split.json cut-offs are UTC day boundaries, val before test", int(
            not (t_val % DAY_MS == 0 and t_test % DAY_MS == 0 and t_val < t_test)
        ))  # fmt: skip
        got = dict(x.group_by("split").agg(pl.len().alias("n")).collect().iter_rows())
        want = split.get("interactions", {})
        mism = sum(
            int(got.get(code, 0) != want.get(name, 0)) for code, name in enumerate(("train", "val", "test"))
        )
        report.add("cross", "split.json interaction counts match the file", mism)
    if stats is not None:
        mism = (
            int(stats.get("items") != items.height)
            + int(stats.get("users") != users.height)
            + int(stats.get("interactions") != inter.height)
            + int(stats.get("categories") != cats.height)
        )
        report.add("cross", "stats.json row counts match the files", mism)


def manifest_checks(report: ValidationReport, root: Path) -> None:
    path = root / "manifest.json"
    if not path.is_file():
        report.add("manifest", "manifest.json exists", 1)
        return
    manifest = json.loads(path.read_text(encoding="utf-8"))
    bad = 0
    for name in (f"{t}.parquet" for t in TABLES):
        entry = manifest.get("files", {}).get(name)
        file = root / name
        if entry is None or not file.is_file():
            bad += 1
            continue
        digest = hashlib.sha256()
        with file.open("rb") as fh:
            for block in iter(lambda: fh.read(1 << 20), b""):
                digest.update(block)
        bad += int(digest.hexdigest() != entry.get("sha256") or file.stat().st_size != entry.get("bytes"))
    report.add("manifest", "file sizes and sha256 match manifest.json", bad)


def validate_frames(
    items: pl.DataFrame,
    cats: pl.DataFrame,
    users: pl.DataFrame,
    inter: pl.DataFrame,
    split: dict[str, Any] | None = None,
    stats: dict[str, Any] | None = None,
    depts: list[str] | None = None,
    min_user_interactions: int = 5,
    root: str = "<memory>",
) -> ValidationReport:
    report = ValidationReport(root=root)
    report.rows = {
        "items": items.height,
        "categories": cats.height,
        "users": users.height,
        "interactions": inter.height,
    }
    run_schema(report, "items", items_schema(depts), items)
    run_schema(report, "categories", categories_schema(depts), cats)
    run_schema(report, "users", users_schema(min_user_interactions, len(depts) if depts else None), users)
    run_schema(report, "interactions", interactions_schema(), inter)
    frames = {"items": items, "categories": cats, "users": users, "interactions": inter}
    wanted = {
        "items": items_schema(depts),
        "categories": categories_schema(depts),
        "users": users_schema(),
        "interactions": interactions_schema(),
    }
    missing = sum(len(set(wanted[t].columns) - set(frames[t].columns)) for t in TABLES)
    if missing:
        report.add("cross", "cross-file checks need every column to be present", missing)
        return report
    try:
        cross_checks(report, items, cats, users, inter, split=split, stats=stats)
    except pl.exceptions.PolarsError as exc:  # e.g. a join on columns whose types no longer agree
        report.add("cross", f"cross-file checks could not run ({type(exc).__name__})", 1)
    return report


def validate_processed(root: Path | None = None) -> ValidationReport:
    """Validate the four processed Parquet files under `root` (default `data/processed`)."""
    root = Path(root or config.PROCESSED)
    missing = [t for t in TABLES if not (root / f"{t}.parquet").is_file()]
    if missing:
        report = ValidationReport(root=str(root))
        for t in missing:
            report.add(t, f"{t}.parquet exists", 1)
        return report

    def read_json(name: str) -> dict[str, Any] | None:
        p = root / name
        return json.loads(p.read_text(encoding="utf-8")) if p.is_file() else None

    stats = read_json("stats.json")
    min_user = int((stats or {}).get("params", {}).get("min_user_interactions", 5))
    report = validate_frames(
        pl.read_parquet(root / "items.parquet"),
        pl.read_parquet(root / "categories.parquet"),
        pl.read_parquet(root / "users.parquet"),
        pl.read_parquet(root / "interactions.parquet"),
        split=read_json("split.json"),
        stats=stats,
        min_user_interactions=min_user,
        root=str(root),
    )
    manifest_checks(report, root)
    return report
