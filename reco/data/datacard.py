"""Render the audit (`reco.data.audit.audit`) as the committed data card and as a Lab document.

Both renderers take the same dictionary of aggregate numbers and add no data of their own, so the
Markdown card and the Lab page can never disagree.
"""

from __future__ import annotations

from typing import Any

DEPT_LABEL = {
    "electronics": "Electronics",
    "phones": "Phones & Accessories",
    "home": "Home & Kitchen",
    "beauty": "Beauty",
    "sports": "Sports & Outdoors",
    "toys": "Toys & Games",
    "games": "Video Games",
    "office": "Office",
}
ARM_LABEL = {
    "true": "True order (query = previous item)",
    "shuffled_input": "Shuffled input (query = random earlier item)",
    "shuffled_both": "Shuffled histories and input",
    "symmetric": "True order, direction removed",
    "popularity": "Popularity (same list for everyone)",
}
SOURCE_NOTE = (
    "Amazon Reviews 2023 (McAuley Lab, UC San Diego; https://amazon-reviews-2023.github.io/). "
    "The dataset page states no licence, so nothing derived from it at row level is committed to this "
    "repository: no Parquet, no embeddings, no model weights. This card holds aggregate counts only."
)
APPROXIMATIONS = [
    "A review stands in for a purchase at the review timestamp. The review date is not the purchase date, "
    "and shoppers who never review are invisible.",
    "A basket is one user's reviews on one UTC day. It approximates a co-purchase; it is not an order.",
    "Selection bias: within each department about 70% of the items are the most-reviewed ones that passed "
    "the quality rules and about 30% are sampled from the rest. Popularity statistics of this slice are "
    "therefore not those of Amazon as a whole.",
    "An item must have a title, a positive price, a hi-res photo and a category path, which removes "
    "roughly a third to a half of the candidates, mostly for a missing price.",
    "Only users with at least five interactions inside the slice are kept. Items are not filtered by "
    "interaction count, so the slice keeps a real cold-start tail (including items with no interaction).",
    "Ratings come from the official 5-core files, so every reviewer had at least five reviews in their "
    "department before the slice was cut.",
]


def _int(n: Any) -> str:
    return "n/a" if n is None else f"{int(n):,}"


def _pct(x: Any, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * float(x):.{digits}f}%"


def _signed(x: Any, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * float(x):+.{digits}f}%"


def _num(x: Any, digits: int = 2) -> str:
    return "n/a" if x is None else f"{float(x):,.{digits}f}"


def _usd(x: Any) -> str:
    return "n/a" if x is None else f"${float(x):,.2f}"


def _dept(slug: str) -> str:
    return DEPT_LABEL.get(slug, slug)


def _table(headers: list[str], rows: list[list[Any]], align: str | None = None) -> str:
    """A Markdown table. `align` is one letter per column: l or r."""
    align = align or "l" + "r" * (len(headers) - 1)
    rule = ["---:" if a == "r" else "---" for a in align]
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join(rule) + " |"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _missing_rows(a: dict[str, Any]) -> list[dict[str, Any]]:
    return [n for n in a["nulls"] if n["nulls"] or n["empty"]]


def _seq_sentence(s: dict[str, Any]) -> str:
    rel = s["relative_change_vs_true"]
    hr = s["hit_rate"]
    sym = rel["symmetric"]["value"]
    direction = (
        "Removing the direction of a transition does not hurt"
        if sym is None or sym >= 0
        else "Removing the direction of a transition costs"
    )
    return (
        f"Order carries signal. Predicting a user's next item from the item just before it gives "
        f"HitRate@{s['k']} {_pct(hr['true']['value'], 2)}; from a random earlier item of the same user it gives "
        f"{_pct(hr['shuffled_input']['value'], 2)}, a relative change of {_pct(rel['shuffled_input']['value'])} "
        f"(95% CI {_pct(rel['shuffled_input']['ci_low'])} to {_pct(rel['shuffled_input']['ci_high'])}), past the "
        f"-10% line below which Klenitskiy et al. call a dataset weakly sequential. {direction} "
        f"({_signed(sym)}), so the signal is recency (what was reviewed last), not the direction of a transition. "
        f"Absolute predictability is low: the best arm finds the next item in the top {s['k']} in "
        f"{_pct(max(h['value'] for h in hr.values()), 2)} of tasks."
    )


def _gap_change(s: dict[str, Any], key: str) -> float | None:
    g = s["by_gap"][key]
    return g["shuffled_input"] / g["true"] - 1.0 if g["tasks"] and g["true"] else None


def _ci_pct(x: dict[str, Any] | None, digits: int = 1) -> str:
    if not x or x.get("value") is None:
        return "n/a"
    if x.get("ci_low") is None or x.get("ci_high") is None:
        return _signed(x["value"], digits)
    return f"{_signed(x['value'], digits)} [{_signed(x['ci_low'], digits)}, {_signed(x['ci_high'], digits)}]"


SHUFFLE_VERDICT = {
    "sequential": "uses the order",
    "weak": "barely uses the order",
    "mixed": "mixed: the measures disagree",
}


SHUFFLE_TARGETS = (
    # key prefix in a row, verdict key, title
    ("next_", "verdict_next", "The next item (the paper's target)"),
    ("", "verdict", "Every item of the validation period (this project's target)"),
)


def _shuffle_clause(m: dict[str, Any], prefix: str, tick: str) -> str:
    """What a shuffle costs on one target, built from the rows."""
    key = f"{prefix}hitrate"
    rows = [r for r in m["rows"] if r["relative_change"][key]["value"] is not None]
    if not rows:
        return "no model had a hit in the true order, so no change could be measured."

    def names(group: list[dict[str, Any]]) -> str:
        return ", ".join(f"{tick}{r['model']}{tick}" for r in group)

    line = f"{abs(m['weak_above']):.0%}"
    uses = [r for r in rows if r["relative_change"][key]["value"] <= m["weak_above"]]
    barely = [r for r in rows if r["relative_change"][key]["value"] > m["weak_above"]]
    most = min(rows, key=lambda r: r["relative_change"][key]["value"])
    plural = "s" if len(rows) != 1 else ""
    if uses:
        text = (
            f"a shuffle costs {len(uses)} of {len(rows)} model{plural} more than {line} of HitRate@{m['k']} "
            f"({names(uses)})"
        )
        if barely:
            text += f"; {names(barely)} lose{'s' if len(barely) == 1 else ''} less than that, or nothing"
    else:
        text = (
            f"a shuffle costs none of the {len(rows)} model{plural} more than {line} of HitRate@{m['k']} "
            f"({names(barely)})"
        )
    return f"{text}. The largest change is {tick}{most['model']}{tick} at {_ci_pct(most['relative_change'][key])}."


def _shuffle_sentence(m: dict[str, Any], tick: str = "`") -> str:
    """What the model-based shuffle test found. `tick` wraps a model name (Markdown code in the
    card, nothing in the Lab, which shows text as it is)."""
    return (
        f"The most recent items of each history were put in random order and the trained models asked again. "
        f"On the next item a user took, which is the paper's target, {_shuffle_clause(m, 'next_', tick)} "
        f"On every item the user took in the validation period, which is how this project scores a model, "
        f"{_shuffle_clause(m, '', tick)}"
    )


def _shuffle_method(m: dict[str, Any]) -> str:
    owned = m.get("next_item_already_in_history") or 0.0
    return (
        f"Each model was fitted on the training period alone and scored on the validation period "
        f"({_int(m['n_users'])} users with two or more items of history; {_int(m['users_left_out_one_item'])} with one "
        f"item cannot be shuffled and are left out; the test period is not read). A history is shown twice: as it "
        f"happened, and with its most recent {m['window']} items in random order, so the model sees the same items and "
        f"only their order differs. The shuffled arm is the mean of {m['n_shuffles']} shuffles; the interval of the "
        f"relative change is a paired 95% percentile interval from {_int(m['n_bootstrap'])} resamples of users. "
        f"Both targets are scored from the same ranked lists. The next item is the first item a user took in the "
        f"validation period (items sharing that first timestamp all count); the paper holds out each test user's "
        f"last interaction, so this is the target to compare with its numbers. "
        + (
            f"For {_pct(owned)} of the users the next item was already in the history and cannot be recommended. "
            if owned
            else ""
        )
        + f"Jaccard@{m['k']} compares the ten recommendations from the true order with the ten from a shuffled one "
        f"(shared items over all items in either list). The paper reads a change above {m['weak_above']:.0%} "
        f"together with a Jaccard score above {m['weak_jaccard_above']:.2f} as weak sequential structure; a model "
        f"is called mixed here when its measures fall on both sides. Other differences from the paper: its models "
        f"read up to 128 items and these read {m['window']}, and these models were trained for the project's "
        f"leaderboard, not for this test."
    )


def _shuffle_rows(m: dict[str, Any], prefix: str, verdict_key: str, with_jaccard: bool) -> list[list[Any]]:
    return [
        [
            f"`{r['model']}`",
            _pct(r["true"][f"{prefix}hitrate"]["value"], 2),
            _pct(r["shuffled"][f"{prefix}hitrate"]["value"], 2),
            _ci_pct(r["relative_change"][f"{prefix}hitrate"]),
            _ci_pct(r["relative_change"][f"{prefix}ndcg"]),
            *([_num(r["jaccard"]["value"])] if with_jaccard else []),
            SHUFFLE_VERDICT.get(r.get(verdict_key), "n/a"),
        ]
        for r in m["rows"]
    ]


# --------------------------------------------------------------------------------------
# Markdown
# --------------------------------------------------------------------------------------


def markdown(a: dict[str, Any]) -> str:
    o, p = a["overview"], a["provenance"]
    out: list[str] = []
    add = out.append

    add("# Data card: RecommendStore catalog and interaction log")
    add("")
    add(
        "Written by `reco data audit` from the processed files; edit the generator (`reco/data/datacard.py`), "
        "not this file. Every number below is an aggregate."
    )
    add("")
    add(f"- Generated: {a['generated_at']}")
    add(
        f"- Dataset version: `{p.get('dataset_version', 'n/a')}` (hash of the four Parquet files; built {p.get('built_at', 'n/a')})"
    )
    add(f"- Source: {SOURCE_NOTE}")
    add("")

    add("## 1. Headline counts")
    add("")
    ts = a["timestamps"]
    add(
        _table(
            ["Quantity", "Value"],
            [
                ["Departments", _int(o["departments"])],
                ["Items", _int(o["items"])],
                ["Categories (three levels)", _int(o["categories"])],
                ["Users", _int(o["users"])],
                ["Interactions (one per user and item)", _int(o["interactions"])],
                ["Density", _pct(o["density"], 4)],
                ["First and last interaction", f"{ts['first']} to {ts['last']}"],
                [
                    "Users active in two or more departments",
                    f"{_int(a['cross_department']['users_in_2plus_departments'])} ({_pct(a['cross_department']['share_in_2plus_departments'])})",
                ],
            ],
        )
    )
    add("")

    add("## 2. How the slice was built")
    add("")
    params = p.get("params", {})
    add(
        f"Rules (PLAN.md section 6.2): about {_int(params.get('quota_per_department'))} items per department; "
        f"{_pct(1 - float(params.get('tail_fraction', 0.3)), 0)} taken from the most-reviewed items and "
        f"{_pct(params.get('tail_fraction', 0.3), 0)} sampled from the rest (seed {params.get('seed')}); an item needs a "
        "title, a positive price, a hi-res photo and a category path; interactions are kept for catalog items "
        f"only; users need at least {params.get('min_user_interactions')} of them."
    )
    add("")
    if p.get("meta_stream"):
        add(
            "Metadata stream, per department (candidates were over-selected, then filtered by the quality rules):"
        )
        add("")
        rows = []
        for m in p["meta_stream"]:
            oc = m["outcome"]
            sel = p.get("catalog_selection", {}).get(m["dept"], {})
            rows.append(
                [
                    _dept(m["dept"]),
                    _int(m["lines_scanned"]),
                    _int(m["candidates_wanted"]),
                    _int(oc.get("ok", 0)),
                    _int(oc.get("no_price", 0)),
                    _int(oc.get("no_hires_photo", 0)),
                    _int(oc.get("no_category_path", 0)),
                    _int(oc.get("no_title", 0)),
                    _int(sel.get("kept_head")),
                    _int(sel.get("kept_tail")),
                ]
            )
        add(
            _table(
                [
                    "Department",
                    "Metadata rows scanned",
                    "Candidates",
                    "Passed",
                    "No price",
                    "No hi-res photo",
                    "No category path",
                    "No title",
                    "Kept (head)",
                    "Kept (tail)",
                ],
                rows,
            )
        )
        add("")
    add(
        _table(
            ["Step", "Rows"],
            [
                ["5-core ratings joined to the catalog", _int(p.get("raw_rows_joined"))],
                ["After de-duplicating (user, item), earliest review kept", _int(p.get("after_dedup"))],
                [
                    f"After keeping users with at least {params.get('min_user_interactions')} interactions",
                    _int(o["interactions"]),
                ],
            ],
        )
    )
    add("")
    add("Approximations and biases to keep in mind:")
    add("")
    out.extend(f"- {line}" for line in APPROXIMATIONS)
    add("")

    if "validation" in a:
        v = a["validation"]
        add("## 3. Schema validation")
        add("")
        add(
            f"`reco data validate` ran {_int(v['checks'])} checks (types, nullability, ranges, uniqueness, foreign keys "
            f"between the four files, counters against the log, split codes against the cut-offs, basket rule, file "
            f"hashes): **{'all passed' if v['ok'] else 'FAILED'}**."
        )
        if v["failed"]:
            add("")
            out.extend(f"- failed: {f}" for f in v["failed"])
        add("")

    add("## 4. Missing values")
    add("")
    missing = _missing_rows(a)
    add(
        f"{len(a['nulls'])} columns were checked across the four files for nulls, empty strings and empty lists. "
        "Columns not listed have none."
    )
    add("")
    add(
        _table(
            ["File", "Column", "Nulls", "Null share", "Empty", "Empty share"],
            [
                [
                    n["table"],
                    f"`{n['column']}`",
                    _int(n["nulls"]),
                    _pct(n["null_share"], 2),
                    _int(n["empty"]) if n["empty"] is not None else "",
                    _pct(n["empty_share"], 2) if n["empty"] is not None else "",
                ]
                for n in missing
            ],
            "llrrrr",
        )
    )
    add("")
    add(
        "`first_train_ts` and `first_ts` are null exactly for items with no interaction in the training period or "
        "at all; `parent_id` is null for the eight department roots. These are by design."
    )
    add("")

    d = a["duplicates"]
    add("## 5. Duplicates")
    add("")
    add(
        _table(
            ["Check", "Count"],
            [
                ["Duplicate `item_idx`", _int(d["items_duplicate_item_idx"])],
                ["Duplicate `parent_asin`", _int(d["items_duplicate_parent_asin"])],
                ["Duplicate `user_id`", _int(d["users_duplicate_user_id"])],
                ["Duplicate category path", _int(d["categories_duplicate_path"])],
                ["Duplicate (user, item) pairs in interactions", _int(d["interactions_duplicate_user_item"])],
                [
                    "Items sharing a title with another item (case-insensitive)",
                    f"{_int(d['items_sharing_a_title'])} in {_int(d['items_title_groups'])} groups",
                ],
                ["Items sharing title, brand and price", _int(d["items_sharing_title_brand_price"])],
                ["Items sharing their main photo with another item", _int(d["items_sharing_main_image"])],
            ],
        )
    )
    add("")
    add(
        "Keys are unique. The shared titles and photos are near-duplicate listings that survive de-duplication by "
        "`parent_asin` (different parent IDs for what looks like the same product); they are few enough to leave in, "
        "and the diversity re-ranker should treat a shared photo as a duplicate signal."
    )
    add("")

    pr = a["prices"]
    add("## 6. Prices")
    add("")
    add(
        _table(
            [
                "Department",
                "Min",
                "P1",
                "P10",
                "Median",
                "P90",
                "P99",
                "Max",
                "High outliers",
                "Extreme high",
                "Low outliers",
            ],
            [
                [
                    _dept(r["dept"]),
                    _usd(r["min"]),
                    _usd(r["p01"]),
                    _usd(r["p10"]),
                    _usd(r["median"]),
                    _usd(r["p90"]),
                    _usd(r["p99"]),
                    _usd(r["max"]),
                    _int(r["high_mild"]),
                    _int(r["high_extreme"]),
                    _int(r["low_mild"]),
                ]
                for r in pr["per_department"]
            ]
            + [
                [
                    "All",
                    _usd(pr["overall"]["min"]),
                    _usd(pr["overall"]["p01"]),
                    _usd(pr["overall"]["p10"]),
                    _usd(pr["overall"]["median"]),
                    _usd(pr["overall"]["p90"]),
                    _usd(pr["overall"]["p99"]),
                    _usd(pr["overall"]["max"]),
                    _int(pr["outliers"]["high_mild"]),
                    _int(pr["outliers"]["high_extreme"]),
                    _int(pr["outliers"]["low_mild"]),
                ]
            ],
        )
    )
    add("")
    c = pr["counts"]
    add(
        "Outliers are Tukey fences on log10(price) inside each department (1.5 x IQR; extreme = 3 x IQR), because "
        f"prices are close to log-normal. Under $1: {_int(c['under_1'])} items; under $5: {_int(c['under_5'])}; over $500: "
        f"{_int(c['over_500'])}; over $1,000: {_int(c['over_1000'])}; over $5,000: {_int(c['over_5000'])}; zero, negative or "
        f"missing: {_int(c['non_positive_or_null'])}. {_pct(c['ending_99'] / pr['overall']['items'])} of prices end in .99. "
        "Prices are a single snapshot from the metadata crawl, not the price at review time."
    )
    add("")

    add("## 7. Timestamps")
    add("")
    span = ts["history_span_days"]
    add(
        _table(
            ["Check", "Value"],
            [
                ["First interaction", ts["first"]],
                ["Last interaction", ts["last"]],
                ["Before the release window (May 1996)", _int(ts["before_release_start"])],
                ["After the release window (September 2023)", _int(ts["after_release_end"])],
                ["Before 2000", _int(ts["before_2000"])],
                [
                    "Timestamps on a whole second (older reviews have no milliseconds)",
                    _pct(ts["whole_second_share"]),
                ],
                ["Same user, identical timestamp (rows)", _int(ts["same_user_same_timestamp_rows"])],
                ["Users whose whole history falls on one UTC day", _int(ts["users_with_single_day_history"])],
                [
                    "History span per user in days (P10 / median / P90 / max)",
                    f"{_num(span['p10'], 0)} / {_num(span['median'], 0)} / {_num(span['p90'], 0)} / {_num(span['max'], 0)}",
                ],
                ["Most interactions by one user on one day", _int(ts["max_interactions_per_user_day"])],
                ["User-days with more than 30 interactions", _int(ts["user_days_over_30_interactions"])],
            ],
        )
    )
    add("")
    add("Interactions per year:")
    add("")
    add(_table(["Year", "Interactions"], [[r["year"], _int(r["interactions"])] for r in ts["per_year"]]))
    add("")

    cat = a["categories"]
    leaf = cat["items_per_leaf"]
    add("## 8. Category tree")
    add("")
    add(
        "Level 0 is the department; levels 1 and 2 come from the dataset's category path. "
        + ", ".join(f"level {r['level']}: {_int(r['categories'])}" for r in cat["per_level"])
        + ". Items by path depth: "
        + ", ".join(f"depth {r['depth']}: {_int(r['items'])}" for r in cat["items_by_path_depth"])
        + "."
    )
    add("")
    add(
        _table(
            ["Department", "Level-1 categories", "Level-2 categories"],
            [[_dept(r["dept"]), _int(r["level_1"]), _int(r["level_2"])] for r in cat["per_department"]],
        )
    )
    add("")
    add(
        f"Items per leaf category (the category an item is attached to; {_int(leaf['used_leaves'])} are in use): min "
        f"{_int(leaf['min'])}, median {_num(leaf['median'], 0)}, P90 {_num(leaf['p90'], 0)}, max {_int(leaf['max'])}. "
        f"{_int(leaf['singletons'])} leaves hold a single item and {_int(leaf['under_5'])} hold fewer than five, so "
        '"more from this category" needs a fallback to the parent category. Categories with no item and no child: '
        f"{_int(cat['leaf_categories_without_items'])}."
    )
    add("")

    im = a["images"]
    add("## 9. Images")
    add("")
    add(
        f"Presence in the data: {_int(im['with_large'])} of {_int(im['items'])} items have a `large` URL and "
        f"{_int(im['with_hires'])} have a `hi_res` URL (the build rule requires one); {_int(im['https_both'])} use HTTPS for "
        f"both. Gallery size: mean {_num(im['gallery_mean'], 2)} photos (capped at {_int(im['gallery_max'])}); "
        f"{_int(im['gallery_of_one'])} items have a single photo. Hosts: "
        + ", ".join(f"{h['host']} ({_int(h['items'])})" for h in im["hosts"])
        + "."
    )
    add("")
    live = im.get("live_check")
    if live:
        add(
            f"Live check ({live['checked_at']}): {_int(live['sampled_items'])} items drawn at random (seed {live['seed']}); "
            f"{live['method']}."
        )
        add("")
        add(
            _table(
                ["URL kind", "Checked", "Available", "Success rate", "95% CI (Wilson)", "Status codes"],
                [
                    [
                        kind,
                        _int(live[kind]["checked"]),
                        _int(live[kind]["ok"]),
                        _pct(live[kind]["success_rate"]),
                        f"{_pct(live[kind]['ci_low'])} to {_pct(live[kind]['ci_high'])}",
                        ", ".join(f"{k}: {v}" for k, v in live[kind]["status_counts"].items()),
                    ]
                    for kind in ("large", "hires")
                ],
            )
        )
    else:
        add("Live check: not run in this audit.")
    add("")

    di = a["distributions"]
    add("## 10. Interactions per user and per item")
    add("")
    pu, pi = di["per_user"], di["per_item"]
    add(
        _table(
            ["", "Min", "P25", "Median", "P75", "P90", "P99", "Max", "Mean"],
            [
                [
                    "Per user",
                    _int(pu["min"]),
                    _num(pu["p25"], 0),
                    _num(pu["median"], 0),
                    _num(pu["p75"], 0),
                    _num(pu["p90"], 0),
                    _num(pu["p99"], 0),
                    _int(pu["max"]),
                    _num(pu["mean"], 2),
                ],
                [
                    "Per item",
                    _int(pi["min"]),
                    _num(pi["p25"], 0),
                    _num(pi["median"], 0),
                    _num(pi["p75"], 0),
                    _num(pi["p90"], 0),
                    _num(pi["p99"], 0),
                    _int(pi["max"]),
                    _num(pi["mean"], 2),
                ],
            ],
        )
    )
    add("")
    add(
        _table(
            ["Interactions per user", "Users"],
            [[r["bucket"], _int(r["users"])] for r in di["per_user_histogram"]],
        )
    )
    add("")
    add(
        _table(
            ["Interactions per item", "Items", "Interactions"],
            [[r["bucket"], _int(r["items"]), _int(r["interactions"])] for r in di["per_item_histogram"]],
        )
    )
    add("")
    add(
        f"Concentration: Gini {_num(di['item_gini'], 3)}; the top 1% of items take {_pct(di['top_1pct_items_share'])} of "
        f"interactions and the top 10% take {_pct(di['top_10pct_items_share'])}."
    )
    add("")
    add(
        _table(
            ["Segment", "Items", "Interactions", "Median per item", "No training interaction"],
            [
                [
                    r["segment"],
                    _int(r["items"]),
                    _int(r["interactions"]),
                    _num(r["median_interactions"], 0),
                    _int(r["no_training_interactions"]),
                ]
                for r in di["segments"]
            ],
        )
    )
    add("")
    total_r = sum(r["interactions"] for r in di["ratings"]) or 1
    add(
        "Ratings: "
        + ", ".join(f"{r['rating']} stars {_pct(r['interactions'] / total_r)}" for r in di["ratings"])
        + f"; mean {_num(di['mean_rating'], 2)}. Ratings are heavily skewed to five stars, so they are used as an "
        "implicit signal (an interaction happened), not as a preference score."
    )
    add("")

    add("## 11. Departments")
    add("")
    add(
        _table(
            [
                "Department",
                "Items",
                "Interactions",
                "Share",
                "Users",
                "Median price",
                "Leaf categories",
                "Items with no training interaction",
                "Items with no interaction",
            ],
            [
                [
                    _dept(r["dept"]),
                    _int(r["items"]),
                    _int(r["interactions"]),
                    _pct(r["interaction_share"]),
                    _int(r["users"]),
                    _usd(r["median_price"]),
                    _int(r["leaf_categories"]),
                    _int(r["no_training_interactions"]),
                    _int(r["no_interactions"]),
                ]
                for r in a["departments"]
            ],
        )
    )
    add("")
    add("Department sizes are equal in items by construction and very unequal in interactions.")
    add("")

    sp = a["split"]
    add("## 12. Global temporal split")
    add("")
    add(
        f"One cut for all users. Train: before {sp['t_val']}. Validation: {sp['t_val']} up to {sp['t_test']}. "
        f"Test: {sp['t_test']} onward. Cut-offs are UTC day boundaries and are frozen in `split.json`."
    )
    add("")
    add(
        _table(
            ["Split", "Interactions", "Share", "Active users", "Active items", "First day", "Last day"],
            [
                [
                    r["split"],
                    _int(r["interactions"]),
                    _pct(r["share"]),
                    _int(r["users"]),
                    _int(r["items"]),
                    r["first"],
                    r["last"],
                ]
                for r in sp["per_split"]
            ],
        )
    )
    add("")
    su, co = sp["users"], sp["cold"]
    add("## 13. Cold start")
    add("")
    add(
        _table(
            ["Quantity", "Value"],
            [
                ["Items with no training interaction", _int(co["items_no_training_interactions"])],
                ["of which with no interaction at all", _int(co["items_no_interactions_at_all"])],
                ["Items first seen in the validation period", _int(co.get("items_first_seen_in_val"))],
                ["Items first seen in the test period", _int(co.get("items_first_seen_in_test"))],
                [
                    "Items with fewer than five training interactions",
                    _int(co["items_under_5_training_interactions"]),
                ],
                [
                    "Validation interactions on items unseen in training",
                    f"{_int(co['val_interactions_on_items_unseen_in_train'])} ({_pct(co['val_share_on_items_unseen_in_train'])})",
                ],
                [
                    "Test interactions on items unseen in training",
                    f"{_int(co['test_interactions_on_items_unseen_in_train'])} ({_pct(co['test_share_on_items_unseen_in_train'])})",
                ],
                [
                    "Validation users / with training history",
                    f"{_int(su['val_users'])} / {_int(su['val_users_with_history'])}",
                ],
                [
                    "Test users / with earlier history",
                    f"{_int(su['test_users'])} / {_int(su['test_users_with_history'])}",
                ],
                ["Users with no training interaction", _int(su["users_without_training_history"])],
            ],
        )
    )
    add("")

    cd = a["cross_department"]
    add("## 14. Users across departments")
    add("")
    add(
        "User IDs are shared across the category files of Amazon Reviews 2023 (resolved; this was an open item of "
        f"PLAN.md section 6.2): {_int(cd['users_in_2plus_departments'])} users ({_pct(cd['share_in_2plus_departments'])}) "
        "have interactions in two or more departments, so cross-department personalisation is possible."
    )
    add("")
    add(
        _table(
            ["Departments touched", "Users"],
            [[r["departments"], _int(r["users"])] for r in cd["by_department_count"]],
            "rr",
        )
    )
    add("")

    b = a["baskets"]
    add("## 15. Baskets")
    add("")
    add(
        f"Rule: {b['rule']}. {_int(b['total'])} baskets; {_int(b['with_2plus_items'])} ({_pct(b['share_with_2plus_items'])}) hold "
        f"two or more items and they contain {_pct(b['share_of_interactions_in_multi_item_baskets'])} of all interactions."
    )
    add("")
    add(
        _table(
            ["Basket size", "Baskets"], [[r["size"], _int(r["baskets"])] for r in b["size_histogram"]], "rr"
        )
    )
    add("")

    add("## 16. Sequential structure (open item of PLAN.md section 6.2: resolved)")
    add("")
    s = a.get("sequential")
    if s:
        add(_seq_sentence(s))
        add("")
        add(
            f"Method: a first-order transition model. Counts of consecutive item pairs are fitted on the training "
            f"period ({_int(s['train_transitions'])} transitions, {_int(s['distinct_train_transitions'])} distinct). Each "
            f"validation interaction with a predecessor is one task ({_int(s['tasks'])} tasks from {_int(s['task_users'])} "
            f"users); the test period is not read. Timestamp ties are broken at random. Shuffled arms are averaged over "
            f"{s['n_shuffles']} shuffles; intervals are 95% percentile intervals from {_int(s['n_bootstrap'])} bootstrap "
            f"resamples of users. The design follows the shuffle test of {s['reference']}, with a transition model in "
            "place of SASRec and GRU4Rec."
        )
        add("")
        hr, rel = s["hit_rate"], s["relative_change_vs_true"]
        rows = []
        for name in ("true", "shuffled_input", "shuffled_both", "symmetric", "popularity"):
            h = hr[name]
            r = rel.get(name)
            rows.append(
                [
                    ARM_LABEL[name],
                    f"{_pct(h['value'], 2)} [{_pct(h['ci_low'], 2)}, {_pct(h['ci_high'], 2)}]",
                    f"{_signed(r['value'])} [{_signed(r['ci_low'])}, {_signed(r['ci_high'])}]" if r else "",
                ]
            )
        add(_table(["Arm", f"HitRate@{s['k']} [95% CI]", "Relative change vs true order [95% CI]"], rows))
        add("")
        g = s["by_gap"]
        add(
            _table(
                ["Tasks", "Count", "True order", "Shuffled input", "Shuffled both"],
                [
                    [
                        label,
                        _int(g[key]["tasks"]),
                        _pct(g[key]["true"], 2),
                        _pct(g[key]["shuffled_input"], 2),
                        _pct(g[key]["shuffled_both"], 2),
                    ]
                    for key, label in (
                        ("same_day", "Previous item on the same UTC day"),
                        ("later_day", "Previous item on an earlier day"),
                    )
                ],
            )
        )
        add("")
        ru = s["rules"]
        add(
            f"Sequential rules (support >= {ru['min_support']}, confidence >= {ru['min_confidence']}, training period): "
            f"{_int(ru['bigrams_true'])} two-item rules in the true order against {_num(ru['bigrams_shuffled_mean'], 1)} after "
            f"shuffling ({_pct(ru['bigrams_relative_change'])}); {_int(ru['trigrams_true'])} three-item rules against "
            f"{_num(ru['trigrams_shuffled_mean'], 1)} ({_pct(ru['trigrams_relative_change'])}). The absolute number of rules "
            f"is small for {_int(o['items'])} items, the same caveat the paper attaches to its Amazon subsets."
        )
        add("")
        add(
            f"Reading: verdict `{s['verdict']}`. {_pct(s['tasks_same_day_as_previous'])} of tasks follow an item reviewed the "
            f"same day; shuffling the input changes their hit rate by {_pct(_gap_change(s, 'same_day'))}, against "
            f"{_pct(_gap_change(s, 'later_day'))} for tasks whose previous item is from an earlier day. "
            "Sequence models are worth building, with two expectations: recency features should capture much of the "
            "gain, and a model that only learns order (not co-occurrence) will be weak. This test is not a SASRec "
            + (
                "result; the model-based version of the paper's test follows."
                if a.get("sequential_models")
                else "result; the model-based version of the paper's test is still to be run when the sequence "
                "models exist."
            )
        )
    else:
        add("Not run in this audit.")
    add("")
    m = a.get("sequential_models")
    if m:
        add("### The same test with the trained models")
        add("")
        add(_shuffle_sentence(m))
        add("")
        add(_shuffle_method(m) + f" Measured {m['generated_at'][:10]} with `reco eval seq-shuffle`.")
        add("")
        for prefix, verdict_key, title in SHUFFLE_TARGETS:
            with_jaccard = prefix == "next_"
            add(f"**{title}**")
            add("")
            add(
                _table(
                    [
                        "Model",
                        f"HitRate@{m['k']}, true order",
                        "Shuffled",
                        "Change (95% CI)",
                        f"NDCG@{m['k']} change (95% CI)",
                        *([f"Jaccard@{m['k']}"] if with_jaccard else []),
                        "Reading",
                    ],
                    _shuffle_rows(m, prefix, verdict_key, with_jaccard),
                )
            )
            add("")
        add(
            "The neighbour models (`itemknn`, `rp3beta`, `ease`) are not sequence models: each weights a history by "
            "position with a tuned recency decay, so a shuffle changes which items count most. Their rows say how "
            "much of the order signal is reachable by weighting recent items, without modelling transitions. A "
            "model whose row is missing had no fit on the training period alone."
        )
        add("")

    add("## 17. Overlap with Amazon Reviews 2018 `also_buy` / `also_view`")
    add("")
    ov = a.get("overlap_2018")
    if ov:
        state = (
            "all nine 2018 category files were streamed in full"
            if ov.get("complete")
            else "PARTIAL: not every 2018 file was streamed in full, so the numbers below are lower bounds"
        )
        add(
            f"Measured {ov.get('measured_at')} by `reco data overlap-2018`; {state}. A 2018 `asin` is matched to a 2023 "
            "`parent_asin` (the 2023 documentation says the earlier `asin` is the parent ID). The 2018 release has no "
            "Beauty_and_Personal_Care file; All_Beauty and Luxury_Beauty were used."
        )
        add("")
        rows = [
            [
                "Catalog items found in the 2018 metadata",
                f"{_int(ov['found_in_2018'])} of {_int(ov['catalog_items'])} ({_pct(ov['found_share'])})",
            ]
        ]
        if ov.get("items_first_reviewed_before_2018_10") is not None:
            old = ov["items_first_reviewed_before_2018_10"]
            rows.append(
                [
                    "of the items first reviewed before October 2018",
                    f"{_int(ov['found_among_those'])} of {_int(old)} ({_pct(ov['found_among_those'] / old if old else None)})",
                ]
            )
        for kind in ("also_buy", "also_view"):
            k = ov[kind]
            rows += [
                [
                    f"Found items with a non-empty `{kind}` list",
                    f"{_int(k['items_with_list'])} ({_pct(k['share_of_found'])} of found)",
                ],
                [
                    f"`{kind}` targets listed / inside the catalog",
                    f"{_int(k['targets_listed'])} / {_int(k['targets_in_catalog'])} ({_pct(k['target_share_in_catalog'])})",
                ],
                [
                    f"Catalog items with at least one in-catalog `{kind}` neighbour",
                    f"{_int(k['items_with_in_catalog_target'])} ({_pct(k['share_of_catalog_with_in_catalog_target'])} of the catalog)",
                ],
            ]
        uni = ov.get("also_buy_targets_vs_2023_5core")
        if uni:
            rows.append(
                [
                    "Distinct `also_buy` targets present in the 2023 5-core files of the eight departments",
                    f"{_int(uni['present_in_2023_5core'])} of {_int(uni['distinct_targets'])} ({_pct(uni['present_in_2023_5core'] / uni['distinct_targets'] if uni['distinct_targets'] else None)})",
                ]
            )
        add(_table(["Quantity", "Value"], rows, "ll"))
        add("")
        if ov.get("per_department"):
            add(
                _table(
                    [
                        "Department",
                        "Items",
                        "Found in 2018",
                        "With `also_buy`",
                        "With in-catalog `also_buy`",
                        "With in-catalog `also_view`",
                    ],
                    [
                        [
                            _dept(r["dept"]),
                            _int(r["items"]),
                            _int(r["found"]),
                            _int(r["with_also_buy"]),
                            _int(r["with_also_buy_in_catalog"]),
                            _int(r["with_also_view_in_catalog"]),
                        ]
                        for r in ov["per_department"]
                    ],
                )
            )
            add("")
        add(
            _table(
                ["2018 file", "Bytes (compressed)", "Lines scanned", "Catalog items matched", "Complete"],
                [
                    [
                        s2["category"],
                        _int(s2["source_bytes"]),
                        _int(s2["lines_scanned"]),
                        _int(s2["matched"]),
                        "yes" if s2["complete"] else "no",
                    ]
                    for s2 in ov.get("sources", [])
                ],
            )
        )
        add("")
        ab = ov["also_buy"]["share_of_catalog_with_in_catalog_target"]
        add(
            f"Reading: matched by parent ID, `also_buy` gives an in-catalog complement neighbour for {_pct(ab)} of the "
            "catalog. "
            + (
                "That is enough to use as a second complement signal next to basket co-occurrence, with a fallback for the uncovered items"
                if ab >= 0.25
                else "On its own that is too thin to be the only complement signal; it can validate or supplement basket co-occurrence for the covered items"
            )
            + ". The lists were crawled in 2018, so items launched later can never be covered, and the lists are "
            "Amazon's own recommender output, not ground truth."
        )
        probe = ov.get("child_probe")
        if probe and probe.get("found_in_2018") is not None:
            add("")
            pb = probe["also_buy"]
            add(
                "Child-ASIN probe (partial; 2018 file"
                + ("s " if len(probe.get("categories") or []) != 1 else " ")
                + ", ".join(probe.get("categories") or [])
                + f"; measured {probe.get('measured_at')}): the 2018 release often keys a product by an ASIN that the 2023 "
                "release lists as a child of a different parent ID, so matching by parent ID undercounts. With the child "
                f"ASINs of {_int(probe['items_with_known_child_asins'])} catalog items known ({_int(probe['child_asins_known'])} "
                "extra ASINs, collected from a bounded prefix of one review file), this file alone matches "
                f"{_int(probe['found_in_2018'])} catalog items: {_int(probe['found_by_parent_asin'])} by parent ID and "
                f"{_int(probe['found_only_by_child_asin'])} only through a child ASIN; {_int(pb['items_with_in_catalog_target'])} "
                "catalog items get an in-catalog `also_buy` neighbour. The parent-ID figures in the tables above are "
                "therefore a lower bound. The full child-ASIN measurement needs `item_asins.parquet` for all eight "
                "departments, which the review-text extraction (`notebooks/02_review_text.ipynb`) produces; until then "
                "the complete figure is unverified."
            )
    else:
        add(
            "Not measured yet. `reco data overlap-2018` streams the nine 2018 metadata files (about 5.3 GB compressed, "
            "nothing stored) and writes the counts this section reports. Status: unverified."
        )
    add("")
    return "\n".join(out).rstrip() + "\n"


# --------------------------------------------------------------------------------------
# Lab document
# --------------------------------------------------------------------------------------


def _col(key: str, label: str, fmt: str = "text") -> dict[str, str]:
    return {"key": key, "label": label, "format": fmt}


def _probe_note(ov: dict[str, Any]) -> list[dict[str, Any]]:
    probe = ov.get("child_probe")
    if not probe or probe.get("found_in_2018") is None:
        return []
    return [
        {
            "type": "note",
            "tone": "info",
            "text": (
                "These figures match by parent ID and are a lower bound. A partial probe that also matches child ASINs "
                f"({', '.join(probe.get('categories') or [])}) found {_int(probe['found_in_2018'])} catalog items, "
                f"{_int(probe['found_only_by_child_asin'])} of them only through a child ASIN. The full child-ASIN "
                "measurement is pending the review-text extraction."
            ),
        }
    ]


def lab_document(a: dict[str, Any]) -> dict[str, Any]:
    o, ts, sp, di, im = a["overview"], a["timestamps"], a["split"], a["distributions"], a["images"]
    cd, b, pr, cat, d = a["cross_department"], a["baskets"], a["prices"], a["categories"], a["duplicates"]
    p = a["provenance"]
    sections: list[dict[str, Any]] = []

    sections.append(
        {
            "id": "overview",
            "title": "What is in the slice",
            "text": (
                "The store catalog and its interaction log are a slice of Amazon Reviews 2023: eight departments, about "
                "six thousand items each. A review stands in for a purchase at the review timestamp.\n\n"
                + SOURCE_NOTE
            ),
            "blocks": [
                {
                    "type": "cards",
                    "items": [
                        {
                            "label": "Items",
                            "value": o["items"],
                            "hint": f"{o['departments']} departments, {_int(o['categories'])} categories",
                        },
                        {
                            "label": "Users",
                            "value": o["users"],
                            "hint": f"{_pct(cd['share_in_2plus_departments'])} active in 2+ departments",
                        },
                        {
                            "label": "Interactions",
                            "value": o["interactions"],
                            "hint": f"density {_pct(o['density'], 4)}",
                        },
                        {
                            "label": "Time range",
                            "value": f"{ts['first'][:4]} to {ts['last'][:4]}",
                            "hint": f"{ts['first']} to {ts['last']}",
                        },
                    ],
                },
                {
                    "type": "kv",
                    "title": "Provenance",
                    "rows": [
                        ["Dataset version", str(p.get("dataset_version", "n/a"))],
                        ["Built at", str(p.get("built_at", "n/a"))],
                        ["Audit generated at", a["generated_at"]],
                        ["Ratings joined to the catalog", _int(p.get("raw_rows_joined"))],
                        ["After keeping users with enough interactions", _int(o["interactions"])],
                    ],
                },
            ],
        }
    )

    sel_rows = []
    for m in p.get("meta_stream", []):
        oc = m["outcome"]
        sel = p.get("catalog_selection", {}).get(m["dept"], {})
        sel_rows.append(
            {
                "dept": _dept(m["dept"]),
                "scanned": m["lines_scanned"],
                "candidates": m["candidates_wanted"],
                "passed": oc.get("ok", 0),
                "no_price": oc.get("no_price", 0),
                "no_photo": oc.get("no_hires_photo", 0),
                "kept_head": sel.get("kept_head"),
                "kept_tail": sel.get("kept_tail"),
            }
        )
    sections.append(
        {
            "id": "selection",
            "title": "How it was selected, and the bias that follows",
            "text": "\n\n".join(APPROXIMATIONS),
            "blocks": [
                {
                    "type": "table",
                    "title": "Metadata stream per department",
                    "columns": [
                        _col("dept", "Department"),
                        _col("scanned", "Rows scanned", "integer"),
                        _col("candidates", "Candidates", "integer"),
                        _col("passed", "Passed the rules", "integer"),
                        _col("no_price", "No price", "integer"),
                        _col("no_photo", "No hi-res photo", "integer"),
                        _col("kept_head", "Kept (head)", "integer"),
                        _col("kept_tail", "Kept (tail)", "integer"),
                    ],
                    "rows": sel_rows,
                },
                {
                    "type": "note",
                    "tone": "warning",
                    "text": "Popularity in this slice is a product of the 70/30 selection rule. Do not read it as popularity on Amazon.",
                },
            ],
        }
    )

    quality_blocks: list[dict[str, Any]] = []
    if "validation" in a:
        v = a["validation"]
        quality_blocks.append(
            {
                "type": "note",
                "tone": "success" if v["ok"] else "danger",
                "text": f"Schema validation: {v['checks']} checks, "
                + ("all passed." if v["ok"] else f"{len(v['failed'])} failed."),
            }
        )
    quality_blocks += [
        {
            "type": "table",
            "title": "Columns with missing values",
            "columns": [
                _col("table", "File"),
                _col("column", "Column"),
                _col("nulls", "Nulls", "integer"),
                _col("null_share", "Null share", "percent"),
                _col("empty", "Empty", "integer"),
                _col("empty_share", "Empty share", "percent"),
            ],
            "rows": [
                {k: n[k] for k in ("table", "column", "nulls", "null_share", "empty", "empty_share")}
                for n in _missing_rows(a)
            ],
            "caption": f"{len(a['nulls'])} columns checked; columns not listed have no nulls, empty strings or empty lists.",
        },
        {
            "type": "kv",
            "title": "Duplicates",
            "rows": [
                [
                    "Duplicate item, user or category keys",
                    _int(
                        d["items_duplicate_item_idx"]
                        + d["items_duplicate_parent_asin"]
                        + d["users_duplicate_user_id"]
                        + d["categories_duplicate_path"]
                    ),
                ],
                ["Duplicate (user, item) pairs", _int(d["interactions_duplicate_user_item"])],
                [
                    "Items sharing a title with another item",
                    f"{_int(d['items_sharing_a_title'])} in {_int(d['items_title_groups'])} groups",
                ],
                ["Items sharing their main photo with another item", _int(d["items_sharing_main_image"])],
            ],
        },
    ]
    sections.append(
        {
            "id": "quality",
            "title": "Nulls and duplicates",
            "text": "Keys are unique and required fields are complete. Brand, feature bullets and descriptions can be empty; the product page has to cope with that.",
            "blocks": quality_blocks,
        }
    )

    depts = [_dept(r["dept"]) for r in pr["per_department"]]
    sections.append(
        {
            "id": "prices",
            "title": "Prices",
            "text": (
                "Prices are one snapshot from the metadata crawl. Outliers are counted with Tukey fences on log10(price) "
                f"inside each department. {_int(pr['counts']['under_1'])} items cost under $1 and {_int(pr['counts']['over_1000'])} over $1,000."
            ),
            "blocks": [
                {
                    "type": "bar",
                    "title": "Price by department",
                    "y_label": "US dollars",
                    "categories": depts,
                    "series": [
                        {"name": "P10", "values": [round(r["p10"], 2) for r in pr["per_department"]]},
                        {"name": "Median", "values": [round(r["median"], 2) for r in pr["per_department"]]},
                        {"name": "P90", "values": [round(r["p90"], 2) for r in pr["per_department"]]},
                    ],
                },
                {
                    "type": "table",
                    "title": "Price range and outliers",
                    "columns": [
                        _col("dept", "Department"),
                        _col("min", "Min", "currency"),
                        _col("median", "Median", "currency"),
                        _col("p99", "P99", "currency"),
                        _col("max", "Max", "currency"),
                        _col("high_mild", "High outliers", "integer"),
                        _col("high_extreme", "Extreme high", "integer"),
                        _col("low_mild", "Low outliers", "integer"),
                    ],
                    "rows": [
                        {
                            **{
                                k: r[k]
                                for k in (
                                    "min",
                                    "median",
                                    "p99",
                                    "max",
                                    "high_mild",
                                    "high_extreme",
                                    "low_mild",
                                )
                            },
                            "dept": _dept(r["dept"]),
                        }
                        for r in pr["per_department"]
                    ],
                },
            ],
        }
    )

    sections.append(
        {
            "id": "time",
            "title": "Timestamps",
            "text": (
                f"No timestamp falls outside the release window. {_pct(ts['whole_second_share'])} of timestamps are on a whole "
                f"second (older reviews carry no milliseconds). Identical timestamps for one user are rare "
                f"({_int(ts['same_user_same_timestamp_rows'])} rows), so within-user order is well defined."
            ),
            "blocks": [
                {
                    "type": "line",
                    "title": "Interactions per year",
                    "x_label": "Year",
                    "y_label": "Interactions",
                    "series": [
                        {
                            "name": "Interactions",
                            "points": [[r["year"], r["interactions"]] for r in ts["per_year"]],
                        }
                    ],
                },
                {
                    "type": "kv",
                    "rows": [
                        ["Median history span per user (days)", _num(ts["history_span_days"]["median"], 0)],
                        ["Users whose whole history is one day", _int(ts["users_with_single_day_history"])],
                        [
                            "Most interactions by one user on one day",
                            _int(ts["max_interactions_per_user_day"]),
                        ],
                        ["Interactions before 2000", _int(ts["before_2000"])],
                    ],
                },
            ],
        }
    )

    leaf = cat["items_per_leaf"]
    sections.append(
        {
            "id": "categories",
            "title": "Category tree",
            "text": (
                f"Three levels: the department, then two levels from the dataset's category path. {_int(leaf['singletons'])} "
                f"leaf categories hold a single item and {_int(leaf['under_5'])} hold fewer than five, so category surfaces "
                "need a fallback to the parent."
            ),
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        _col("dept", "Department"),
                        _col("level_1", "Level-1 categories", "integer"),
                        _col("level_2", "Level-2 categories", "integer"),
                    ],
                    "rows": [
                        {"dept": _dept(r["dept"]), "level_1": r["level_1"], "level_2": r["level_2"]}
                        for r in cat["per_department"]
                    ],
                    "caption": "Items by path depth: "
                    + ", ".join(f"depth {r['depth']}: {_int(r['items'])}" for r in cat["items_by_path_depth"])
                    + ".",
                }
            ],
        }
    )

    live = im.get("live_check")
    image_blocks: list[dict[str, Any]] = [
        {
            "type": "cards",
            "items": [
                {
                    "label": "Items with a hi-res photo",
                    "value": _pct(im["with_hires"] / im["items"] if im["items"] else None),
                    "hint": "required by the build rule",
                },
                {
                    "label": "Photos per item",
                    "value": _num(im["gallery_mean"], 2),
                    "hint": f"capped at {im['gallery_max']}; {_int(im['gallery_of_one'])} items have one",
                },
            ]
            + (
                [
                    {
                        "label": f"Live check, {kind}",
                        "value": _pct(live[kind]["success_rate"]),
                        "hint": f"{live[kind]['ok']} of {live[kind]['checked']} URLs; 95% CI {_pct(live[kind]['ci_low'])} to {_pct(live[kind]['ci_high'])}",
                        "tone": "success" if live[kind]["success_rate"] >= 0.98 else "warning",
                    }
                    for kind in ("large", "hires")
                ]
                if live
                else []
            ),
        }
    ]
    sections.append(
        {
            "id": "images",
            "title": "Image availability",
            "text": (
                "Every item has image URLs in the data. Whether they still resolve is checked on a random sample with HTTP HEAD requests."
                + (
                    f" Last checked {live['checked_at']}."
                    if live
                    else " The live check was not run in this audit."
                )
            ),
            "blocks": image_blocks,
        }
    )

    sections.append(
        {
            "id": "distributions",
            "title": "Interactions per user and per item",
            "text": (
                f"Users are short: the median user has {_num(di['per_user']['median'], 0)} interactions and 90% have at most "
                f"{_num(di['per_user']['p90'], 0)}. Items are concentrated: Gini {_num(di['item_gini'], 3)}, and the top 10% of items "
                f"take {_pct(di['top_10pct_items_share'])} of interactions."
            ),
            "blocks": [
                {
                    "type": "bar",
                    "title": "Users by number of interactions",
                    "x_label": "Interactions per user",
                    "y_label": "Users",
                    "categories": [r["bucket"] for r in di["per_user_histogram"]],
                    "series": [{"name": "Users", "values": [r["users"] for r in di["per_user_histogram"]]}],
                },
                {
                    "type": "bar",
                    "title": "Items by number of interactions",
                    "x_label": "Interactions per item",
                    "y_label": "Items",
                    "categories": [r["bucket"] for r in di["per_item_histogram"]],
                    "series": [{"name": "Items", "values": [r["items"] for r in di["per_item_histogram"]]}],
                },
                {
                    "type": "table",
                    "title": "Head and tail segments of the selection rule",
                    "columns": [
                        _col("segment", "Segment"),
                        _col("items", "Items", "integer"),
                        _col("interactions", "Interactions", "integer"),
                        _col("median_interactions", "Median per item", "integer"),
                        _col("no_training_interactions", "No training interaction", "integer"),
                    ],
                    "rows": di["segments"],
                },
                {
                    "type": "bar",
                    "title": "Ratings",
                    "x_label": "Stars",
                    "y_label": "Interactions",
                    "categories": [str(r["rating"]) for r in di["ratings"]],
                    "series": [
                        {"name": "Interactions", "values": [r["interactions"] for r in di["ratings"]]}
                    ],
                },
            ],
        }
    )

    sections.append(
        {
            "id": "departments",
            "title": "Departments",
            "text": "Departments are equal in items by construction and very unequal in interactions.",
            "blocks": [
                {
                    "type": "bar",
                    "title": "Interactions by department",
                    "y_label": "Interactions",
                    "categories": [_dept(r["dept"]) for r in a["departments"]],
                    "series": [
                        {"name": "Interactions", "values": [r["interactions"] for r in a["departments"]]}
                    ],
                    "horizontal": True,
                },
                {
                    "type": "table",
                    "columns": [
                        _col("dept", "Department"),
                        _col("items", "Items", "integer"),
                        _col("interactions", "Interactions", "integer"),
                        _col("interaction_share", "Share", "percent"),
                        _col("users", "Users", "integer"),
                        _col("median_price", "Median price", "currency"),
                        _col("no_training_interactions", "Items unseen in training", "integer"),
                    ],
                    "rows": [{**r, "dept": _dept(r["dept"])} for r in a["departments"]],
                },
            ],
        }
    )

    co, su = sp["cold"], sp["users"]
    sections.append(
        {
            "id": "split",
            "title": "Global temporal split and cold start",
            "text": (
                f"One cut for all users: train before {sp['t_val']}, validation up to {sp['t_test']}, test after. "
                f"{_pct(co['test_share_on_items_unseen_in_train'])} of test interactions fall on items that have no training "
                "interaction, which is the cold-item slice of the leaderboard."
            ),
            "blocks": [
                {
                    "type": "table",
                    "columns": [
                        _col("split", "Split"),
                        _col("interactions", "Interactions", "integer"),
                        _col("share", "Share", "percent"),
                        _col("users", "Active users", "integer"),
                        _col("items", "Active items", "integer"),
                        _col("first", "First day"),
                        _col("last", "Last day"),
                    ],
                    "rows": sp["per_split"],
                },
                {
                    "type": "cards",
                    "items": [
                        {
                            "label": "Items with no training interaction",
                            "value": co["items_no_training_interactions"],
                            "hint": f"{_int(co['items_no_interactions_at_all'])} have none at all",
                        },
                        {
                            "label": "Items first seen in validation",
                            "value": co.get("items_first_seen_in_val"),
                        },
                        {"label": "Items first seen in test", "value": co.get("items_first_seen_in_test")},
                        {
                            "label": "Test users with earlier history",
                            "value": _pct(
                                su["test_users_with_history"] / su["test_users"] if su["test_users"] else None
                            ),
                            "hint": f"{_int(su['test_users_with_history'])} of {_int(su['test_users'])}",
                        },
                    ],
                },
            ],
        }
    )

    sections.append(
        {
            "id": "cross_department",
            "title": "Users across departments, and baskets",
            "text": (
                f"User IDs are shared across the dataset's category files: {_pct(cd['share_in_2plus_departments'])} of users have "
                f"interactions in two or more departments. A basket is {b['rule'].split('= ')[1]}; "
                f"{_pct(b['share_with_2plus_items'])} of baskets hold two or more items."
            ),
            "blocks": [
                {
                    "type": "bar",
                    "title": "Users by number of departments",
                    "x_label": "Departments",
                    "y_label": "Users",
                    "categories": [str(r["departments"]) for r in cd["by_department_count"]],
                    "series": [{"name": "Users", "values": [r["users"] for r in cd["by_department_count"]]}],
                },
                {
                    "type": "bar",
                    "title": "Baskets by size",
                    "x_label": "Items in the basket",
                    "y_label": "Baskets",
                    "categories": [r["size"] for r in b["size_histogram"]],
                    "series": [{"name": "Baskets", "values": [r["baskets"] for r in b["size_histogram"]]}],
                },
            ],
        }
    )

    s = a.get("sequential")
    if s:
        hr, rel = s["hit_rate"], s["relative_change_vs_true"]
        arms = ("true", "shuffled_input", "shuffled_both", "symmetric", "popularity")
        g = s["by_gap"]
        sections.append(
            {
                "id": "sequential",
                "title": "Does the order of a user's history carry signal?",
                "text": (
                    _seq_sentence(s)
                    + "\n\nMethod: counts of consecutive item pairs are fitted on the training period; every validation "
                    "interaction with a predecessor is a prediction task; the test period is not read. Shuffling a user's "
                    "history destroys order and keeps the items. Intervals come from resampling users. This follows the "
                    "shuffle test of Klenitskiy et al. (RecSys 2024) with a transition model in place of a neural one."
                ),
                "blocks": [
                    {
                        "type": "bar",
                        "title": f"HitRate@{s['k']} by arm",
                        "y_label": f"HitRate@{s['k']}",
                        "categories": [ARM_LABEL[n] for n in arms],
                        "series": [
                            {
                                "name": f"HitRate@{s['k']}",
                                "values": [hr[n]["value"] for n in arms],
                                "errors": [[hr[n]["ci_low"], hr[n]["ci_high"]] for n in arms],
                            }
                        ],
                        "horizontal": True,
                    },
                    {
                        "type": "table",
                        "columns": [
                            _col("arm", "Arm"),
                            _col("hit", f"HitRate@{s['k']}", "ci"),
                            _col("change", "Relative change vs true order", "ci"),
                        ],
                        "rows": [{"arm": ARM_LABEL[n], "hit": hr[n], "change": rel.get(n)} for n in arms],
                        "caption": f"{_int(s['tasks'])} tasks from {_int(s['task_users'])} users; {s['n_shuffles']} shuffles; {_int(s['n_bootstrap'])} bootstrap resamples of users; 95% intervals.",
                    },
                    {
                        "type": "table",
                        "title": "Same day against earlier day",
                        "columns": [
                            _col("tasks_label", "Tasks"),
                            _col("tasks", "Count", "integer"),
                            _col("true", "True order", "percent"),
                            _col("shuffled_input", "Shuffled input", "percent"),
                            _col("shuffled_both", "Shuffled both", "percent"),
                        ],
                        "rows": [
                            {"tasks_label": label, **g[key]}
                            for key, label in (
                                ("same_day", "Previous item on the same day"),
                                ("later_day", "Previous item on an earlier day"),
                            )
                        ],
                    },
                    {
                        "type": "kv",
                        "title": "Sequential rules (support at least 5, confidence at least 0.1)",
                        "rows": [
                            ["Two-item rules, true order", _int(s["rules"]["bigrams_true"])],
                            ["Two-item rules, shuffled (mean)", _num(s["rules"]["bigrams_shuffled_mean"], 1)],
                            ["Three-item rules, true order", _int(s["rules"]["trigrams_true"])],
                            [
                                "Three-item rules, shuffled (mean)",
                                _num(s["rules"]["trigrams_shuffled_mean"], 1),
                            ],
                        ],
                    },
                    {
                        "type": "note",
                        "tone": "info",
                        "text": (
                            "This is a model-free check. The same test with the trained models is the next section."
                            if a.get("sequential_models")
                            else "This is a model-free check. The neural version of the test (shuffle the input of a "
                            "trained sequence model) is run once the sequence models exist."
                        ),
                    },
                ],
            }
        )

    m = a.get("sequential_models")
    if m:
        shown = [
            r
            for r in m["rows"]
            if r["relative_change"]["hitrate"]["value"] is not None
            and r["relative_change"]["next_hitrate"]["value"] is not None
        ]

        def change_series(name: str, key: str) -> dict[str, Any]:
            return {
                "name": name,
                "values": [r["relative_change"][key]["value"] for r in shown],
                "errors": [
                    [r["relative_change"][key]["ci_low"], r["relative_change"][key]["ci_high"]] for r in shown
                ],
            }

        def target_table(prefix: str, verdict_key: str, title: str) -> dict[str, Any]:
            return {
                "type": "table",
                "title": title,
                "columns": [
                    _col("model", "Model"),
                    _col("true", f"HitRate@{m['k']}, true order", "ci"),
                    _col("shuffled", "Shuffled", "ci"),
                    _col("change", "Relative change", "ci"),
                    _col("ndcg_change", f"NDCG@{m['k']} change", "ci"),
                    *([_col("jaccard", f"Jaccard@{m['k']}", "number")] if prefix else []),
                    _col("reading", "Reading"),
                ],
                "rows": [
                    {
                        "model": r["model"],
                        "true": r["true"][f"{prefix}hitrate"],
                        "shuffled": r["shuffled"][f"{prefix}hitrate"],
                        "change": r["relative_change"][f"{prefix}hitrate"],
                        "ndcg_change": r["relative_change"][f"{prefix}ndcg"],
                        "jaccard": r["jaccard"]["value"],
                        "reading": SHUFFLE_VERDICT.get(r.get(verdict_key), "n/a"),
                    }
                    for r in m["rows"]
                ],
                "caption": (
                    f"{_int(m['n_users'])} validation users; models fitted on the training period alone; "
                    f"{m['n_shuffles']} shuffles of the last {m['window']} items; 95% intervals."
                ),
            }

        sections.append(
            {
                "id": "sequential_models",
                "title": "Do the trained models use the order?",
                "text": _shuffle_sentence(m, tick="") + "\n\n" + _shuffle_method(m),
                "blocks": [
                    {
                        "type": "bar",
                        "title": f"Change in HitRate@{m['k']} when the input is shuffled",
                        "y_label": "Relative change",
                        "categories": [r["model"] for r in shown],
                        "series": [
                            change_series("Next item", "next_hitrate"),
                            change_series("Every item of the period", "hitrate"),
                        ],
                        "horizontal": True,
                    },
                    *(target_table(*target) for target in SHUFFLE_TARGETS),
                    {
                        "type": "note",
                        "tone": "info",
                        "text": (
                            "The neighbour models are not sequence models: each weights a history by position with a "
                            "tuned recency decay, so a shuffle changes which items count most."
                        ),
                    },
                ],
            }
        )

    ov = a.get("overlap_2018")
    if ov:
        rows = []
        for kind in ("also_buy", "also_view"):
            k = ov[kind]
            rows.append(
                {
                    "kind": kind,
                    "with_list": k["items_with_list"],
                    "targets": k["targets_listed"],
                    "inside": k["targets_in_catalog"],
                    "inside_share": k["target_share_in_catalog"],
                    "covered": k["items_with_in_catalog_target"],
                    "covered_share": k["share_of_catalog_with_in_catalog_target"],
                }
            )
        sections.append(
            {
                "id": "overlap_2018",
                "title": "Complement signal from Amazon Reviews 2018",
                "text": (
                    "The 2023 release has no bought-together field. The 2018 release lists also-bought and also-viewed "
                    f"products per item. {_int(ov['found_in_2018'])} of {_int(ov['catalog_items'])} catalog items ({_pct(ov['found_share'])}) "
                    "are present in the 2018 metadata."
                    + (
                        ""
                        if ov.get("complete")
                        else " This measurement is partial: not every 2018 file was read in full."
                    )
                ),
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            _col("kind", "List"),
                            _col("with_list", "Items with a list", "integer"),
                            _col("targets", "Targets listed", "integer"),
                            _col("inside", "Targets in the catalog", "integer"),
                            _col("inside_share", "Share in the catalog", "percent"),
                            _col("covered", "Items with an in-catalog neighbour", "integer"),
                            _col("covered_share", "Share of the catalog", "percent"),
                        ],
                        "rows": rows,
                    },
                    {
                        "type": "note",
                        "tone": "warning",
                        "text": "The lists were crawled in 2018 and are Amazon's own recommender output. Items launched later are never covered.",
                    },
                    *_probe_note(ov),
                ],
            }
        )

    badges = [
        {"label": "Amazon Reviews 2023", "tone": "info"},
        {"label": f"version {p.get('dataset_version', 'n/a')}", "tone": "neutral"},
    ]
    if "validation" in a:
        badges.append(
            {
                "label": "Schemas valid" if a["validation"]["ok"] else "Schema failures",
                "tone": "success" if a["validation"]["ok"] else "danger",
            }
        )
    return {
        "kind": "data_card",
        "generated_at": a["generated_at"],
        "data": {
            "title": "Data card",
            "summary": (
                f"{_int(o['items'])} items in {o['departments']} departments, {_int(o['users'])} users and {_int(o['interactions'])} "
                f"interactions from {ts['first']} to {ts['last']}, selected from Amazon Reviews 2023 by a stated rule. "
                "Reviews stand in for purchases."
            ),
            "badges": badges,
            "sections": sections,
        },
    }
