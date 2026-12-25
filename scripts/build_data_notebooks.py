"""Regenerate the three data notebooks in `notebooks/` from the library source.

The Colab notebooks must be self-contained: they install their own pinned dependencies and never
import from this repository. To keep their logic identical to the library, this script copies the
relevant source out of `reco/data/` into notebook cells, verbatim, and replaces the project's
`config` module with a small stand-in that points at the notebook's own working directory.

    uv run --no-sync python scripts/build_data_notebooks.py

Run it again whenever `reco/data/{sources,download,amazon,reviews}.py` or
`reco/data/benchmarks/{__init__,rees46}.py` change.
"""

from __future__ import annotations

import ast
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
PINS = "duckdb==2.0.1 polars==2.2.0 pyarrow==26.0.1 orjson==3.13.0 httpx==0.29.0"
PINS_03 = "duckdb==2.0.1 httpx==0.29.0"


def body(rel: str, only: set[str] | None = None, skip: set[str] | None = None, imports: bool = True) -> str:
    """Top-level statements of a module, without its docstring and without imports from `reco`.

    `only` / `skip` select by the name a statement defines (function, class or assigned variable).
    With `imports=False` the module's import statements are left out as well.
    """
    text = (ROOT / rel).read_text(encoding="utf-8")
    lines = text.splitlines()
    out: list[str] = []
    for node in ast.parse(text).body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            continue  # module docstring
        if isinstance(node, ast.ImportFrom) and (
            node.module == "__future__" or (node.module or "").startswith("reco")
        ):
            continue
        names: set[str] = set()
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names = {node.name}
        elif isinstance(node, ast.Assign):
            names = {t.id for t in node.targets if isinstance(t, ast.Name)}
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            names = {node.target.id}
        is_import = isinstance(node, ast.Import | ast.ImportFrom)
        if is_import and not imports:
            continue
        if only is not None and not is_import and not (names & only):
            continue
        if skip and names & skip:
            continue
        start = min([node.lineno, *(d.lineno for d in getattr(node, "decorator_list", []))])
        chunk = "\n".join(lines[start - 1 : node.end_lineno])
        gap = "\n\n" if isinstance(node, ast.FunctionDef | ast.ClassDef) else ""
        out.append(gap + chunk + gap)
    code = "\n".join(out)
    while "\n\n\n\n" in code:
        code = code.replace("\n\n\n\n", "\n\n\n")
    return code.strip() + "\n"


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip())


def notebook(cells: list) -> nbformat.NotebookNode:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": []}
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:02d}"  # stable ids keep regenerated notebooks diff-friendly
    return nb


COLAB_DETECT = """
import os
from pathlib import Path

try:
    import google.colab  # noqa: F401

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# RECO_NB_SMOKE=1 runs a bounded self-test (one small department or a file prefix) in a few minutes.
SMOKE = os.environ.get("RECO_NB_SMOKE") == "1"
WORK = Path(os.environ.get("RECO_NB_WORK", "/content/recostore"))
WORK.mkdir(parents=True, exist_ok=True)
"""

DRIVE_MOUNT = """
DRIVE_DIR = None
if IN_COLAB and SAVE_TO_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    DRIVE_DIR = Path("/content/drive/MyDrive/RecommendStore")
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)
print("in Colab:", IN_COLAB, "| smoke test:", SMOKE, "| work dir:", WORK, "| Drive dir:", DRIVE_DIR)
"""


# --------------------------------------------------------------------------------------
# 01: stream and filter the eight-department slice
# --------------------------------------------------------------------------------------


def nb_01() -> nbformat.NotebookNode:
    cells = [
        md(
            """
# 01. Build the store dataset: stream and filter Amazon Reviews 2023

Reproduces the processed dataset of RecommendStore from the official files of
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/) (McAuley Lab, UC San Diego) without
keeping any raw metadata file: each metadata file is decompressed while it downloads and only the
candidate items are parsed.

**Runtime settings:** runtime type Python 3, hardware accelerator **None (CPU)**, high-RAM **not
needed**. No GPU is used, so this notebook costs no GPU compute units.

**What it reads:** eight departments. 5-core rating files (1.06 GB, downloaded to the Colab disk)
and metadata files (8.18 GB, streamed, never stored). Sizes are HTTP Content-Length totals measured
on 2026-12-25.

**Expected runtime:** about 20 to 40 minutes, bound by the dataset server's download speed (21
minutes measured on a home connection with three parallel streams; not yet timed in Colab).

**What it writes** (to `MyDrive/RecommendStore/processed/` when Drive is mounted, otherwise a zip
download): `items.parquet`, `categories.parquet`, `users.parquet`, `interactions.parquet`,
`stats.json`, `split.json`, `manifest.json`.

**Rules** (PLAN.md section 6.2):

1. An item needs a title, a positive price, a hi-res photo and a category path of depth 2 or more.
2. About 6,000 items per department, 48,000 in total.
3. About 70% of them are the most-interacted items that pass rule 1; 30% are sampled from the rest,
   so the catalog has a real long tail. This is a selection bias and is stated in the data card.
4. Interactions are kept for catalog items only; users need at least 5 of them.
5. A three-level category tree: department, then two levels from the dataset's category path.
6. Items are keyed by `parent_asin`, the key the metadata uses.
7. Global temporal split: one cut for all users at the 80% and 90% quantiles of interaction time,
   floored to a UTC day.

A review is treated as a purchase at the review timestamp, and one user's reviews on one UTC day
form a basket. Both are approximations.

The dataset page states no licence. Keep the outputs private: do not publish the Parquet files.
"""
        ),
        code(f"%pip install -q {PINS}"),
        code(
            COLAB_DETECT
            + """
QUOTA = 300 if SMOKE else 6000  # items per department
OVERSAMPLE = 5.0                # candidates looked up per kept item (most fail for a missing price)
TAIL_FRAC = 0.3                 # share of the catalog sampled from outside the most-interacted items
SEED = 7
MIN_USER_INTERACTIONS = 5
META_WORKERS = 3                # metadata files streamed in parallel
SAVE_TO_DRIVE = True
"""
            + DRIVE_MOUNT
            + '''

class config:
    """Stand-in for the project's config module: every path lives under the notebook's work dir."""

    RAW = WORK / "raw"
    INTERIM = WORK / "interim"
    PROCESSED = WORK / "processed"
'''
        ),
        md("## Sources\n\nURL patterns of the official files, and the eight departments."),
        code(
            body("reco/data/sources.py")
            + """
if SMOKE:  # the self-test builds one small department only
    DEPARTMENTS = tuple(d for d in DEPARTMENTS if d.slug == "games")
print([d.slug for d in DEPARTMENTS])
"""
        ),
        md(
            "## Resumable streaming\n\n`iter_gzip_lines` decompresses a remote `.gz` file as it downloads and "
            "reconnects with an HTTP Range request if the connection drops."
        ),
        code(body("reco/data/download.py")),
        md("## The pipeline\n\nFour steps: ratings, candidates, metadata stream, build."),
        code(body("reco/data/amazon.py")),
        md(
            "## Run\n\nEach step is idempotent: re-running the cell after an interruption continues where it stopped."
        ),
        code(
            """
fetch_ratings()
select_candidates(quota=QUOTA, oversample=OVERSAMPLE, tail_frac=TAIL_FRAC, seed=SEED)
stream_all_meta(workers=META_WORKERS)
stats = build(quota=QUOTA, tail_frac=TAIL_FRAC, seed=SEED, min_user_interactions=MIN_USER_INTERACTIONS)
"""
        ),
        md(
            "## Check\n\nStructural checks on the output, then the headline counts. With the default settings "
            "the build of 2026-12-25 gave 48,000 items, 986,359 users and 9,369,167 interactions (cut-offs "
            "2021-03-23 and 2022-03-01). The same counts are expected as long as the source files and the pinned "
            "DuckDB version are unchanged; the Parquet bytes, and so `dataset_version`, can differ."
        ),
        code(
            """
import json

import polars as pl

out = config.PROCESSED
items = pl.read_parquet(out / "items.parquet")
cats = pl.read_parquet(out / "categories.parquet")
users = pl.read_parquet(out / "users.parquet")
inter = pl.read_parquet(out / "interactions.parquet")
split = json.loads((out / "split.json").read_text())

assert items["item_idx"].n_unique() == items.height and items["parent_asin"].n_unique() == items.height
assert items.height <= QUOTA * len(DEPARTMENTS)
assert items.filter(pl.col("price") <= 0).height == 0 and items["image_hires"].null_count() == 0
assert set(items["category_id"].unique()) <= set(cats["category_id"])
assert users["user_idx"].n_unique() == users.height and int(users["n_interactions"].min()) >= MIN_USER_INTERACTIONS
assert inter.select(pl.struct("user_idx", "item_idx").n_unique()).item() == inter.height
assert inter.join(items.select("item_idx"), on="item_idx", how="anti").height == 0
assert inter.join(users.select("user_idx"), on="user_idx", how="anti").height == 0
expected = (
    pl.when(pl.col("ts") < split["t_val_ms"]).then(0).when(pl.col("ts") < split["t_test_ms"]).then(1).otherwise(2)
)
assert inter.filter(pl.col("split") != expected).height == 0

print(json.dumps({k: stats[k] for k in ("items", "categories", "users", "interactions", "time_range")}, indent=2))
print("split:", split["t_val"], split["t_test"], split["interactions"])
print("users in 2+ departments:", stats["users_in_2plus_departments"])
if not SMOKE and (QUOTA, OVERSAMPLE, TAIL_FRAC, SEED, MIN_USER_INTERACTIONS) == (6000, 5.0, 0.3, 7, 5):
    reference = {"items": 48000, "users": 986359, "interactions": 9369167}
    got = {k: stats[k] for k in reference}
    print("matches the reference build:", got == reference, got)
"""
        ),
        md("## Save\n\nTo Google Drive when it is mounted; otherwise as a zip download."),
        code(
            """
import shutil

if DRIVE_DIR is not None:
    dest = DRIVE_DIR / "processed"
    dest.mkdir(parents=True, exist_ok=True)
    for f in sorted(config.PROCESSED.iterdir()):
        shutil.copy2(f, dest / f.name)
        print("saved", dest / f.name, f"{f.stat().st_size / 1e6:.1f} MB")
else:
    archive = shutil.make_archive(str(WORK / "recommendstore_processed"), "zip", config.PROCESSED)
    print("wrote", archive, f"{Path(archive).stat().st_size / 1e6:.1f} MB")
    if IN_COLAB:
        from google.colab import files

        files.download(archive)
"""
        ),
        md(
            "## Next\n\nCopy the files into `data/processed/` of the repository, then run `uv run reco data validate` "
            "and `uv run reco data audit`. Review text for these items is extracted by `02_review_text.ipynb`."
        ),
    ]
    return notebook(cells)


# --------------------------------------------------------------------------------------
# 02: review text
# --------------------------------------------------------------------------------------

MERGE_REVIEWS = '''
import hashlib


def merge_parts(root, parts_dir):
    """Combine the per-department parts into reviews.parquet and item_asins.parquet, with checks."""
    parts = [parts_dir / f"{d.slug}.parquet" for d in DEPARTMENTS if (parts_dir / f"{d.slug}.parquet").is_file()]
    if not parts:
        raise FileNotFoundError(f"no review parts under {parts_dir}")
    frame = pl.concat([pl.read_parquet(p) for p in parts]).sort("review_id")
    known = pl.scan_parquet(root / "items.parquet").select("item_idx", "parent_asin").collect()
    assert frame["review_id"].n_unique() == frame.height, "review_id is not unique"
    assert frame.filter(pl.col("review_id") != pl.col("item_idx").cast(pl.Int64) * ID_STRIDE + pl.col("rank")).height == 0
    assert frame.join(known, on=["item_idx", "parent_asin"], how="anti").height == 0, "review of an unknown item"
    assert frame.filter(~pl.col("rating").is_between(1, 5)).height == 0
    assert frame.filter(pl.col("text").str.len_chars() == 0).height == 0
    assert frame.select(pl.struct("item_idx", "user_id", "ts").n_unique()).item() == frame.height
    out = root / "reviews.parquet"
    frame.write_parquet(out, compression="zstd")
    asin_parts = [parts_dir / f"{d.slug}.asins.parquet" for d in DEPARTMENTS]
    asin_parts = [a for a in asin_parts if a.is_file()]
    if asin_parts:
        pl.concat([pl.read_parquet(a) for a in asin_parts]).unique().sort("item_idx", "asin").write_parquet(
            root / "item_asins.parquet", compression="zstd"
        )
    sources = [
        json.loads((parts_dir / f"{d.slug}.stats.json").read_text(encoding="utf-8"))
        for d in DEPARTMENTS
        if (parts_dir / f"{d.slug}.stats.json").is_file()
    ]
    manifest = {
        "file": "reviews.parquet",
        "bytes": out.stat().st_size,
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
        "rows": frame.height,
        "items_with_reviews": frame["item_idx"].n_unique(),
        "departments": [s["dept"] for s in sources],
        "complete": len(sources) == len(DEPARTMENTS) and all(s.get("complete") for s in sources),
        "sources": sources,
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    (root / "reviews.manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest
'''


def nb_02() -> nbformat.NotebookNode:
    cells = [
        md(
            """
# 02. Review text for the catalog items

Extracts review text for the items kept by notebook 01 from the per-department review files of
[Amazon Reviews 2023](https://amazon-reviews-2023.github.io/). The files total 27.3 GB
compressed for the eight departments (0.8 to 8.3 GB each; HTTP Content-Length on 2026-12-25), so they are decompressed while they
download and never stored; only reviews of the kept items are parsed.

**Runtime settings:** runtime type Python 3, hardware accelerator **None (CPU)**, high-RAM **not
needed**. No GPU is used, so this notebook costs no GPU compute units.

**Expected runtime:** about 1.5 to 5.5 hours, bound by the dataset server's download speed (1.4 to
5.3 MB/s per stream were measured on 2026-12-25; not yet timed in Colab). Departments are read one
after another and the run resumes at the first unfinished department.

**What it reads:** `items.parquet` from notebook 01 (from `MyDrive/RecommendStore/processed/`, or
uploaded when Drive is not mounted), and the eight review files over HTTP.

**What it writes** (to `MyDrive/RecommendStore/processed/`, or a zip download):

- `reviews.parquet`: at most 20 reviews per item, ranked by helpful votes and then recency. Columns:
  `review_id` (item_idx * 1000 + rank), `item_idx`, `parent_asin`, `rank`, `user_id`, `rating`,
  `title`, `text`, `ts` (ms, UTC), `verified`, `helpful_votes`.
- `item_asins.parquet`: the child ASINs seen under each kept `parent_asin`. Used to match the
  catalog against Amazon Reviews 2018, which often keys products by a child ASIN.
- `reviews.manifest.json`: sources, byte counts, filter counters.

**Selection:** a review needs a rating from 1 to 5, a timestamp, a reviewer ID and at least 20
characters of text; text is cut at 2,000 characters; exact repeats are dropped.

The run is resumable per department: finished departments are stored as parts (on Drive when it is
mounted) and skipped on the next run.

Reviews are display content. Anything that uses them as model features must filter on `ts` with the
same global cut-off as the interaction log. Keep the outputs private: the dataset page states no
licence.
"""
        ),
        code(f"%pip install -q {PINS}"),
        code(
            COLAB_DETECT
            + """
PER_ITEM = 20       # reviews kept per item
MIN_CHARS = 20      # shortest review text kept
MAX_CHARS = 2000    # review text is cut at this length
MAX_BYTES = 20_000_000 if SMOKE else None  # None reads every file to the end
ONLY_DEPTS = ["games"] if SMOKE else []    # empty list = all eight departments
SAVE_TO_DRIVE = True
"""
            + DRIVE_MOUNT
            + '''

class config:
    """Stand-in for the project's config module: every path lives under the notebook's work dir."""

    INTERIM = WORK / "interim"
    PROCESSED = WORK / "processed"


config.PROCESSED.mkdir(parents=True, exist_ok=True)
'''
        ),
        md(
            "## Input: the kept items\n\n`items.parquet` comes from notebook 01. It is taken from Drive when "
            "mounted; otherwise upload it when prompted."
        ),
        code(
            """
import shutil

items_path = config.PROCESSED / "items.parquet"
candidates = [Path(os.environ["RECO_NB_ITEMS"])] if os.environ.get("RECO_NB_ITEMS") else []
if DRIVE_DIR is not None:
    candidates.append(DRIVE_DIR / "processed" / "items.parquet")
for src in candidates:
    if src.is_file() and not items_path.is_file():
        shutil.copy2(src, items_path)
if not items_path.is_file() and IN_COLAB:
    from google.colab import files

    uploaded = files.upload()  # choose items.parquet
    (config.PROCESSED / "items.parquet").write_bytes(uploaded["items.parquet"])
assert items_path.is_file(), "items.parquet is missing: run notebook 01 first or upload the file"
print("items:", items_path, f"{items_path.stat().st_size / 1e6:.1f} MB")
"""
        ),
        md("## Sources and resumable streaming"),
        code(body("reco/data/sources.py")),
        code(body("reco/data/download.py")),
        md("## Extraction"),
        code(
            body("reco/data/reviews.py", skip={"merge_parts", "run"})
            + """
if DRIVE_DIR is not None:  # keep finished departments on Drive so that a new session can resume
    PARTS_DIR = DRIVE_DIR / "reviews_parts"
"""
        ),
        code(MERGE_REVIEWS),
        md(
            "## Run\n\nSmallest file first. A department that already has a part is skipped; set `FORCE = True` "
            "to read it again."
        ),
        code(
            """
FORCE = False
chosen = [DEPT_BY_SLUG[s] for s in ONLY_DEPTS] if ONLY_DEPTS else list(DEPARTMENTS)
chosen.sort(key=lambda d: remote_size(reviews_url(d.amazon_category)) or 0)
for dept in chosen:
    s = extract_department(
        dept,
        root=config.PROCESSED,
        per_item=PER_ITEM,
        min_chars=MIN_CHARS,
        max_chars=MAX_CHARS,
        max_bytes=MAX_BYTES,
        force=FORCE,
        parts_dir=PARTS_DIR,
    )
    print(
        f"{dept.slug:<12} kept {s.get('kept', 0):>8,} reviews for {s.get('items_with_reviews', 0):>6,} items "
        f"from {s['bytes_read'] / 1e6:>8,.0f} MB in {s['seconds']:>7,.0f} s" + ("" if s["complete"] else "  (partial)")
    )
manifest = merge_parts(config.PROCESSED, PARTS_DIR)
print({k: manifest[k] for k in ("rows", "items_with_reviews", "bytes", "departments", "complete")})
"""
        ),
        md("## Check"),
        code(
            """
reviews = pl.read_parquet(config.PROCESSED / "reviews.parquet")
per_item = reviews.group_by("item_idx").len()
assert int(per_item["len"].max()) <= PER_ITEM
assert int(reviews["text"].str.len_chars().max()) <= MAX_CHARS + 3 and int(reviews["text"].str.len_chars().min()) >= MIN_CHARS
n_items = pl.scan_parquet(config.PROCESSED / "items.parquet").select(pl.len()).collect().item()
print(f"{reviews.height:,} reviews; {per_item.height:,} of {n_items:,} items have at least one")
print("reviews per item (median):", per_item["len"].median(), "| mean text length:", round(reviews["text"].str.len_chars().mean()))
print("verified share:", round(reviews["verified"].mean(), 3), "| with helpful votes:", round((reviews["helpful_votes"] > 0).mean(), 3))
"""
        ),
        md("## Save"),
        code(
            """
outputs = ["reviews.parquet", "reviews.manifest.json", "item_asins.parquet"]
if DRIVE_DIR is not None:
    dest = DRIVE_DIR / "processed"
    dest.mkdir(parents=True, exist_ok=True)
    for name in outputs:
        if (config.PROCESSED / name).is_file():
            shutil.copy2(config.PROCESSED / name, dest / name)
            print("saved", dest / name)
else:
    stage = WORK / "reviews_out"
    stage.mkdir(exist_ok=True)
    for name in outputs:
        if (config.PROCESSED / name).is_file():
            shutil.copy2(config.PROCESSED / name, stage / name)
    archive = shutil.make_archive(str(WORK / "recommendstore_reviews"), "zip", stage)
    print("wrote", archive, f"{Path(archive).stat().st_size / 1e6:.1f} MB")
    if IN_COLAB:
        from google.colab import files

        files.download(archive)
"""
        ),
        md(
            "## Next\n\nCopy `reviews.parquet`, `reviews.manifest.json` and `item_asins.parquet` into `data/processed/` "
            "of the repository. `uv run reco serve load-reviews` loads the reviews into the database, and "
            "`uv run reco data overlap-2018` then also matches the 2018 release through child ASINs."
        ),
    ]
    return notebook(cells)


# --------------------------------------------------------------------------------------
# 03: one month of REES46
# --------------------------------------------------------------------------------------


def nb_03() -> nbformat.NotebookNode:
    bench_code = body(
        "reco/data/benchmarks/__init__.py",
        only={
            "EVENTS",
            "DAY_MS",
            "STAGING_COLUMNS",
            "connect",
            "sha256_file",
            "_iso",
            "finalize",
            "summarise",
            "write_manifest",
        },
        imports=False,
    )
    rees_code = body("reco/data/benchmarks/rees46.py").replace("bench.", "")
    cells = [
        md(
            """
# 03. One month of the REES46 multi-category store, filtered

Downloads one monthly file of "eCommerce behavior data from multi category store" (REES46, published
by Michael Kechinov), converts it to the benchmark event schema of RecommendStore, and keeps a
reproducible sample of users.

**No credentials are needed.** The monthly files are served without login at
`https://data.rees46.com/datasets/marketplace/<YYYY>-<Mon>.csv.gz` (checked 2026-12-25; October 2019
is 1,741,928,540 bytes). If that server is unavailable, download the month from the
[Kaggle page](https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store)
(needs a Kaggle account), upload the CSV to `MyDrive/RecommendStore/raw/` and set `LOCAL_CSV` below.

**Runtime settings:** runtime type Python 3, hardware accelerator **None (CPU)**, high-RAM **not
needed** (DuckDB works out of core with a 2 GB memory limit). No GPU is used, so this notebook costs
no GPU compute units.

**Expected runtime:** about 15 to 30 minutes for October 2019 (an estimate: 1.74 GB to download, about
5 GB of CSV to scan; not yet timed in Colab).

**What it writes** (to `MyDrive/RecommendStore/benchmarks/rees46/`, or a zip download):
`events.parquet` and `manifest.json`.

**Event schema** (one row per event, sorted by `ts, user_id, item_id`): `ts` (ms, UTC), `user_id`,
`session_id` (dense index of `user_session`), `item_id` (= `product_id`), `event` (`view`, `cart`,
`remove_from_cart`, `purchase`), `category_id`, `price`, `brand`, `category_code`,
`transaction_id` (null for this source), `split` (0 train, 1 validation, 2 test: global temporal
split at the 80% and 90% quantiles of event time, floored to a UTC day).

**Filter:** users are sampled, never events. A user is kept when
`(user_id * 2654435761 mod 2^32) mod 100 < USER_SAMPLE_PCT`, with all of their events, so sessions
and funnels stay intact. Rows without a user, product, time or session, rows with an unknown event
type and exact duplicate rows are dropped and counted in the manifest.

**Terms:** the dataset card says "You can use this dataset for free. Just mention the source of it:
link to this page and link to REES46 Marketing Platform." No standard licence is named. Keep the
attribution with anything derived from this file.
"""
        ),
        code(f"%pip install -q {PINS_03}"),
        code(
            COLAB_DETECT
            + """
MONTH = "2019-Oct"       # one of 2019-Oct ... 2020-Apr; October 2019 is the smallest file
USER_SAMPLE_PCT = 20     # percentage of users kept; 100 keeps the whole month (about 0.5 GB of Parquet, estimated)
SMOKE_BYTES = 6_000_000  # the self-test converts only this many compressed bytes of the file
LOCAL_CSV = None         # path of an already-downloaded REES46 CSV or CSV.GZ; skips the download
SAVE_TO_DRIVE = True
"""
            + DRIVE_MOUNT
            + '''

class config:
    """Stand-in for the project's config module: every path lives under the notebook's work dir."""

    INTERIM = WORK / "interim"


BENCH_DIR = WORK / "benchmarks"
'''
        ),
        md("## Resumable download"),
        code(body("reco/data/download.py")),
        md("## Conversion to the event schema"),
        code(
            "import hashlib\nimport json\nfrom datetime import UTC, datetime\nfrom typing import Any\n\nimport duckdb\n\n"
            + bench_code
        ),
        code(rees_code),
        md(
            "## Get the file\n\nThe full month is downloaded to the Colab disk (resumable) and deleted after the "
            "conversion. In the self-test only a prefix is streamed."
        ),
        code(
            """
raw_dir = WORK / "raw"
raw_dir.mkdir(parents=True, exist_ok=True)
url = month_url(MONTH)
if LOCAL_CSV:
    csv_path = Path(LOCAL_CSV)
    source = {"file": csv_path.name}
elif SMOKE:
    csv_path = raw_dir / f"{MONTH}.head.csv"
    read = 0

    def _count(n):
        global read
        read += n

    with csv_path.open("wb") as fh:
        for line in iter_gzip_lines(url, on_progress=_count):
            fh.write(line + b"\\n")
            if read >= SMOKE_BYTES:
                break
    source = {"url": url, "prefix_bytes": read}
else:
    csv_path = fetch_file(url, raw_dir / f"{MONTH}.csv.gz")
    source = {"url": url, "bytes": csv_path.stat().st_size, "sha256": sha256_file(csv_path)}
print(csv_path, f"{csv_path.stat().st_size / 1e6:,.1f} MB", source)
"""
        ),
        md("## Convert"),
        code(
            """
out_dir = BENCH_DIR / NAME
manifest = build(csv_path, out_dir=out_dir, user_sample_pct=USER_SAMPLE_PCT, source={**source, "month": MONTH})
print(json.dumps(manifest["steps"], indent=2))
print(json.dumps(manifest["split"], indent=2))
"""
        ),
        md("## Check"),
        code(
            '''
con = duckdb.connect()
src = f"read_parquet('{(out_dir / 'events.parquet').as_posix()}')"
n, bad_event, bad_user, unsorted = con.execute(
    f"""
    SELECT count(*),
           count(*) FILTER (WHERE event NOT IN ('view', 'cart', 'remove_from_cart', 'purchase')),
           count(*) FILTER (WHERE NOT ({user_sample_sql("user_id", USER_SAMPLE_PCT)})),
           count(*) FILTER (WHERE ts < prev)
    FROM (SELECT *, lag(ts) OVER () AS prev FROM {src})
    """
).fetchone()
sessions_two_users = con.execute(
    f"SELECT count(*) FROM (SELECT session_id FROM {src} GROUP BY 1 HAVING count(DISTINCT user_id) > 1)"
).fetchone()[0]
con.close()
assert n == manifest["steps"]["rows"] and bad_event == 0 and bad_user == 0
s = manifest["stats"]
print(f"{s['events']:,} events, {s['users']:,} users, {s['items']:,} items, {s['sessions']:,} sessions, {s['first']} to {s['last']}")
print("by event:", s["by_event"])
print("sessions with a cart:", s["sessions_with_cart"], "| with a purchase:", s["sessions_with_purchase"])
print("rows out of time order:", unsorted, "| sessions shared by two users:", sessions_two_users)
print("events.parquet:", f"{(out_dir / 'events.parquet').stat().st_size / 1e6:,.1f} MB")
'''
        ),
        md("## Save and clean up"),
        code(
            """
import shutil

if DRIVE_DIR is not None:
    dest = DRIVE_DIR / "benchmarks" / NAME
    dest.mkdir(parents=True, exist_ok=True)
    for name in ("events.parquet", "manifest.json"):
        shutil.copy2(out_dir / name, dest / name)
        print("saved", dest / name)
else:
    archive = shutil.make_archive(str(WORK / "rees46_events"), "zip", out_dir)
    print("wrote", archive, f"{Path(archive).stat().st_size / 1e6:.1f} MB")
    if IN_COLAB:
        from google.colab import files

        files.download(archive)
if not LOCAL_CSV:
    csv_path.unlink(missing_ok=True)  # the raw month is not kept
"""
        ),
        md(
            "## Next\n\nCopy `events.parquet` and `manifest.json` into `data/benchmarks/rees46/` of the repository. "
            "`reco.data.benchmarks.load_events('rees46')` then returns the events as a lazy frame."
        ),
    ]
    return notebook(cells)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, build in (
        ("01_data_stream_filter.ipynb", nb_01),
        ("02_review_text.ipynb", nb_02),
        ("03_rees46_month.ipynb", nb_03),
    ):
        nb = build()
        nbformat.validate(nb)
        for cell in nb.cells:
            if cell.cell_type == "code":
                source = "\n".join(
                    line for line in cell.source.splitlines() if not line.lstrip().startswith(("%", "!"))
                )
                ast.parse(source)  # every code cell must at least be valid Python
        nbformat.write(nb, OUT / name)
        print(f"wrote {OUT / name} ({len(nb.cells)} cells)")


if __name__ == "__main__":
    main()
