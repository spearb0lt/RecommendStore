"""Review-text extraction (selection rules, bounded streaming, merge) and the database loader."""

from __future__ import annotations

import json

import orjson
import polars as pl
import pytest
from _data_fixtures import write_processed

from reco.data import reviews
from reco.data.schemas import ValidationReport, reviews_schema, run_schema
from reco.data.sources import DEPT_BY_SLUG

TS = 1_600_000_000_000
DAY = 86_400_000


def _line(
    parent="B000000000", user="U1", ts=TS, rating=5.0, votes=0, text="A perfectly fine product.", **extra
) -> bytes:
    obj = {
        "rating": rating,
        "title": "Title",
        "text": text,
        "images": [],
        "asin": extra.pop("asin", parent),
        "parent_asin": parent,
        "user_id": user,
        "timestamp": ts,
        "helpful_vote": votes,
        "verified_purchase": True,
    }
    obj.update(extra)
    return orjson.dumps(obj)


WANTED = {"B000000000": 0, "B000000001": 1}


def test_clean_text():
    assert reviews.clean_text("  two\n\nlines<br />here  ", 100) == "two lines here"
    assert reviews.clean_text(None, 10) == "" and reviews.clean_text(42, 10) == ""
    cut = reviews.clean_text("word " * 100, 52)
    assert cut.endswith("...") and len(cut) <= 55 and "  " not in cut and not cut[:-3].endswith(" ")
    assert reviews.clean_text("x" * 80, 50) == "x" * 50 + "..."  # no space to cut at


def test_html_character_references_are_decoded():
    # the source writes a quotation mark as &#34; and an ampersand as &amp;
    assert reviews.clean_text("This &#34;Hotel&#34; pillow &amp; case", 100) == 'This "Hotel" pillow & case'
    assert reviews.clean_text("caf&eacute; 5 &lt; 6", 100) == "caf\u00e9 5 < 6"
    assert reviews.clean_text("twice &amp;#34;escaped&amp;#34;", 100) == 'twice "escaped"'
    assert reviews.clean_text("a&#60;br&#62;b<br/>c", 100) == "a b c"  # an escaped line break is one too
    once = reviews.normalise_text("R&amp;D &#34;team&#34;")
    assert reviews.normalise_text(once) == once == 'R&D "team"'
    # the limit counts decoded characters
    assert reviews.clean_text("&#34;" * 30, 50) == '"' * 30


def test_top_reviews_are_most_helpful_then_most_recent():
    lines = [
        _line(user="old_helpful", ts=TS, votes=9),
        _line(user="recent", ts=TS + 5 * DAY, votes=0),
        _line(user="older", ts=TS + 1 * DAY, votes=0),
        _line(user="mid_helpful", ts=TS + 2 * DAY, votes=3),
        _line(user="newest", ts=TS + 9 * DAY, votes=0),
        _line(parent="B000000001", user="other_item", votes=1),
    ]
    rows, stats, _ = reviews.select_reviews(lines, WANTED, per_item=3)
    first = [r for r in rows if r["item_idx"] == 0]
    assert [r["user_id"] for r in first] == ["old_helpful", "mid_helpful", "newest"]
    assert [r["rank"] for r in first] == [0, 1, 2]
    assert [r["review_id"] for r in rows] == [0, 1, 2, 1000]
    assert stats["matched"] == 6 and stats["kept"] == 4 and stats["over_the_cap"] == 2
    assert stats["items_with_reviews"] == 2


def test_selection_does_not_depend_on_stream_order():
    lines = [_line(user=f"U{i}", ts=TS + i * DAY, votes=(i * 7) % 5) for i in range(40)]
    a, _, _ = reviews.select_reviews(lines, WANTED, per_item=10)
    b, _, _ = reviews.select_reviews(lines[::-1], WANTED, per_item=10)
    assert [r["user_id"] for r in a] == [r["user_id"] for r in b]
    votes = [r["helpful_votes"] for r in a]
    assert votes == sorted(votes, reverse=True) and len(a) == 10


def test_invalid_short_repeated_and_foreign_reviews_are_dropped():
    trap = _line(parent="B00UNWANTED", text='He wrote "parent_asin": "B000000000" in the text, twenty chars')
    lines = [
        _line(user="ok"),
        _line(user="ok"),  # same reviewer, item and timestamp
        _line(user="short", text="Too short"),
        _line(user="bad_rating", rating=9),
        _line(user="no_rating", rating=None),
        _line(user="no_ts", ts=None),
        _line(user=""),
        _line(parent="B00UNWANTED", user="foreign"),
        trap,
        b"{not json",
        b'{"parent_asin": "B000000000", broken',
    ]
    rows, stats, _ = reviews.select_reviews(lines, WANTED)
    assert [r["user_id"] for r in rows] == ["ok"]
    assert stats["lines"] == len(lines)
    assert stats["dropped_repeat"] == 1 and stats["dropped_short"] == 1 and stats["dropped_invalid"] == 4
    assert stats["bad_json"] == 1 and stats["matched"] == 7


def test_text_limits_votes_and_child_asins():
    lines = [
        _line(user="long", text="word " * 1000, votes=None, asin="B0CHILD0001"),
        _line(user="neg", votes=-3, asin="B0CHILD0002", title="T" * 500),
        _line(parent="B000000001", user="x", asin="B000000001"),
    ]
    rows, _, children = reviews.select_reviews(lines, WANTED, max_chars=300)
    by_user = {r["user_id"]: r for r in rows}
    assert len(by_user["long"]["text"]) <= 303 and by_user["long"]["text"].endswith("...")
    assert by_user["long"]["helpful_votes"] == 0 and by_user["neg"]["helpful_votes"] == 0
    assert len(by_user["neg"]["title"]) <= 203
    assert children == {0: {"B0CHILD0001", "B0CHILD0002"}, 1: {"B000000001"}}
    with pytest.raises(ValueError, match="per_item"):
        reviews.select_reviews([], WANTED, per_item=1000)


def test_frame_matches_the_schema():
    lines = [_line(user=f"U{i}", ts=TS + i, votes=i) for i in range(5)]
    rows, _, _ = reviews.select_reviews(lines, WANTED)
    frame = reviews.to_frame(rows)
    assert dict(frame.schema) == reviews.SCHEMA
    report = ValidationReport(root="mem")
    run_schema(report, "reviews", reviews_schema(), frame)
    assert report.ok, [r.check for r in report.failed]
    assert reviews.to_frame([]).height == 0 and dict(reviews.to_frame([]).schema) == reviews.SCHEMA


@pytest.fixture()
def processed(tmp_path):
    frames = write_processed(tmp_path / "processed")
    return tmp_path, frames


def _fake_stream(lines, chunk=400):
    """Stand-in for iter_gzip_lines: reports `chunk` compressed bytes per line."""

    def stream(url, on_progress=None):
        for line in lines:
            if on_progress:
                on_progress(chunk)
            yield line

    return stream


def test_extract_and_merge_without_network(processed, monkeypatch):
    tmp, frames = processed
    root, parts = tmp / "processed", tmp / "parts"
    items = frames["items"]
    elec = items.filter(pl.col("dept") == "electronics")["parent_asin"].to_list()
    home = items.filter(pl.col("dept") == "home")["parent_asin"].to_list()
    lines = [
        _line(parent=elec[0], user=f"U{i}", ts=TS + i, votes=i, asin=f"B0CHILD{i:04d}") for i in range(30)
    ]
    lines += [_line(parent=home[0], user="wrong_department")]  # not an electronics item: ignored here
    monkeypatch.setattr(reviews, "iter_gzip_lines", _fake_stream(lines))
    monkeypatch.setattr(reviews, "remote_size", lambda url: 400 * len(lines))

    stats = reviews.extract_department(DEPT_BY_SLUG["electronics"], root=root, per_item=20, parts_dir=parts)
    assert stats["complete"] and stats["kept"] == 20 and stats["matched"] == 30 and stats["items_wanted"] == 6
    assert stats["source_url"].endswith("/review_categories/Electronics.jsonl.gz")
    part = pl.read_parquet(parts / "electronics.parquet")
    assert part.height == 20 and part["helpful_votes"].to_list() == list(range(29, 9, -1))

    # a second call reuses the part instead of streaming again
    monkeypatch.setattr(reviews, "iter_gzip_lines", lambda *a, **k: pytest.fail("streamed again"))
    assert reviews.extract_department(DEPT_BY_SLUG["electronics"], root=root, parts_dir=parts) == stats

    manifest = reviews.merge_parts(root=root, parts_dir=parts)
    assert (
        manifest["rows"] == 20
        and manifest["items_with_reviews"] == 1
        and manifest["departments"] == ["electronics"]
    )
    assert manifest["complete"] is False  # seven departments were never read
    merged = pl.read_parquet(root / "reviews.parquet")
    assert merged["review_id"].to_list() == sorted(merged["review_id"].to_list())
    asins = pl.read_parquet(root / "item_asins.parquet")
    assert asins.height == 30 and asins["item_idx"].n_unique() == 1
    assert json.loads((root / "reviews.manifest.json").read_text())["sha256"] == manifest["sha256"]


def test_max_bytes_stops_the_stream_early(processed, monkeypatch):
    tmp, frames = processed
    asin = frames["items"].filter(pl.col("dept") == "home")["parent_asin"][0]
    lines = [_line(parent=asin, user=f"U{i}", ts=TS + i) for i in range(100)]
    consumed = []

    def stream(url, on_progress=None):
        for line in lines:
            on_progress(1000)
            consumed.append(1)
            yield line

    monkeypatch.setattr(reviews, "iter_gzip_lines", stream)
    monkeypatch.setattr(reviews, "remote_size", lambda url: 100_000)
    stats = reviews.extract_department(
        DEPT_BY_SLUG["home"], root=tmp / "processed", max_bytes=10_000, parts_dir=tmp / "parts"
    )
    assert len(consumed) == 10 and stats["bytes_read"] == 10_000 and stats["complete"] is False
    assert stats["kept"] == 10

    def again(**kw):
        return reviews.extract_department(
            DEPT_BY_SLUG["home"], root=tmp / "processed", parts_dir=tmp / "parts", **kw
        )

    # the same limit, or a smaller one, is answered by the saved part
    assert again(max_bytes=10_000) == stats and again(max_bytes=4_000) == stats and len(consumed) == 10
    # a larger limit reads again, and so does a run without one: a prefix is not the whole file
    further = again(max_bytes=30_000)
    assert further["bytes_read"] == 30_000 and further["kept"] == 20 and len(consumed) == 40
    whole = again()
    assert whole["complete"] is True and whole["kept"] == 20 and len(consumed) == 140
    assert again() == whole and again(max_bytes=5_000) == whole and len(consumed) == 140
    # another selection is another question
    assert again(per_item=5)["kept"] == 5 and len(consumed) == 240


def test_reclean_brings_saved_parts_to_the_current_text_rules(processed, monkeypatch):
    tmp, frames = processed
    root, parts = tmp / "processed", tmp / "parts"
    elec = frames["items"].filter(pl.col("dept") == "electronics")["parent_asin"].to_list()
    lines = [_line(parent=elec[0], user=f"U{i}", ts=TS + i, votes=i) for i in range(4)]
    monkeypatch.setattr(reviews, "iter_gzip_lines", _fake_stream(lines))
    monkeypatch.setattr(reviews, "remote_size", lambda url: 400 * len(lines))
    reviews.extract_department(DEPT_BY_SLUG["electronics"], root=root, parts_dir=parts)

    # a part as an older extraction left it: character references still in the text and a title
    path = parts / "electronics.parquet"
    part = pl.read_parquet(path)
    old_text = [
        "Says &#34;quiet&#34; on the box &amp; it is.",
        "&#34;Good&#34; enough item",
        *part["text"][2:],
    ]
    old_title = ["R&amp;D approved", *part["title"][1:]]
    part.with_columns(pl.Series("text", old_text), pl.Series("title", old_title)).write_parquet(path)

    manifest = reviews.reclean_parts(root=root, parts_dir=parts)
    counts = manifest["recleaned"]
    assert counts == {"parts": 1, "rows": 4, "text_changed": 2, "title_changed": 1, "below_min_chars": 1}
    merged = pl.read_parquet(root / "reviews.parquet").sort("rank")
    assert merged.height == 4  # nothing dropped, the short one included
    assert (
        merged["text"][0] == 'Says "quiet" on the box & it is.' and merged["text"][1] == '"Good" enough item'
    )
    assert merged["title"][0] == "R&D approved"
    saved = json.loads((root / "reviews.manifest.json").read_text(encoding="utf-8"))
    assert saved["recleaned"][0]["text_changed"] == 2 and saved["rows"] == 4

    # a second pass finds nothing to change, and the manifest keeps both passes
    again = reviews.reclean_parts(root=root, parts_dir=parts)
    assert again["recleaned"]["text_changed"] == 0 and again["recleaned"]["title_changed"] == 0
    assert len(json.loads((root / "reviews.manifest.json").read_text(encoding="utf-8"))["recleaned"]) == 2


def test_merge_refuses_invalid_parts(processed):
    tmp, _ = processed
    parts = tmp / "parts"
    parts.mkdir()
    rows, _, _ = reviews.select_reviews([_line(parent="B0NOTINCAT0")], {"B0NOTINCAT0": 0})
    reviews.to_frame(rows).write_parquet(parts / "electronics.parquet")
    with pytest.raises(ValueError, match="exist in items"):
        reviews.merge_parts(root=tmp / "processed", parts_dir=parts)
    with pytest.raises(FileNotFoundError, match="reco data reviews"):
        reviews.merge_parts(root=tmp / "processed", parts_dir=tmp / "empty")


# --------------------------------------------------------------------------------------
# database loader
# --------------------------------------------------------------------------------------


@pytest.fixture()
def db(tiny_frames):
    from recoapi.db import Base, make_engine, make_session_factory
    from recoapi.loader import load_catalog

    engine = make_engine("sqlite://")
    Base.metadata.create_all(engine)
    factory = make_session_factory(engine)
    load_catalog(factory, frames=tiny_frames)
    yield factory
    engine.dispose()


def _review_frame(per_item: dict[int, int], tiny_frames) -> pl.DataFrame:
    asin = dict(
        zip(tiny_frames[0]["item_idx"].to_list(), tiny_frames[0]["parent_asin"].to_list(), strict=True)
    )
    wanted = {asin.get(i, f"B9{i:08d}"): i for i in per_item}
    lines = [
        _line(
            parent=a,
            user=f"U{i}_{k}",
            ts=TS + k * DAY,
            votes=k,
            text=f"Review number {k} of item {i}, long enough.",
        )
        for a, i in wanted.items()
        for k in range(per_item[i])
    ]
    rows, _, _ = reviews.select_reviews(lines, wanted)
    return reviews.to_frame(rows)


def test_load_reviews_upserts_and_prunes(db, tiny_frames, tmp_path):
    from recoapi.loader import load_reviews
    from recoapi.models import Review
    from sqlalchemy import func, select

    frame = _review_frame({3: 4, 7: 2}, tiny_frames)
    assert load_reviews(db, frame=frame) == {"reviews": 6, "items": 2, "skipped_unknown_item": 0, "pruned": 0}
    assert load_reviews(db, frame=frame)["reviews"] == 6  # loading twice changes nothing
    with db() as s:
        assert s.scalar(select(func.count()).select_from(Review)) == 6
        top = s.scalars(select(Review).where(Review.item_id == 3).order_by(Review.id)).all()
        assert [r.id for r in top] == [3000, 3001, 3002, 3003]
        assert [r.helpful_votes for r in top] == [3, 2, 1, 0]
        assert top[0].dataset_user_id == "U3_3" and top[0].verified is True and top[0].rating == 5.0
        assert top[0].created_at.year == 2020 and top[0].text.startswith("Review number 3 of item 3")

    # a newer extraction with fewer reviews for item 3, a changed text, and nothing about item 7
    newer = _review_frame({3: 2}, tiny_frames).with_columns(
        pl.lit("Edited review text, still long.").alias("text")
    )
    assert load_reviews(db, frame=newer) == {"reviews": 2, "items": 1, "skipped_unknown_item": 0, "pruned": 2}
    with db() as s:
        assert s.scalars(select(Review.id).order_by(Review.id)).all() == [3000, 3001, 7000, 7001]
        assert s.get(Review, 3000).text == "Edited review text, still long."

    # reviews of an item that is not in the catalog are skipped, not an error
    unknown = _review_frame({3: 1, 9999: 2}, tiny_frames)
    assert load_reviews(db, frame=unknown, prune=False)["skipped_unknown_item"] == 2

    # from a file, as the command does it
    _review_frame({5: 3}, tiny_frames).write_parquet(tmp_path / "reviews.parquet")
    assert load_reviews(db, root=tmp_path, batch=2)["reviews"] == 3
    with pytest.raises(FileNotFoundError, match="reco data reviews"):
        load_reviews(db, root=tmp_path / "nowhere")
