"""Lab documents for Stage 7: `presets` (the reward-preset view) and `rl` (R1 and R3).

Both are built from the result files under `artifacts/rl/` and written through
`reco.sim.labdoc.write_doc`, which puts the "Simulated data" badge on every document. Sentences that
state a finding are assembled from the measured numbers; where a result file is missing the section
says so instead of showing nothing.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from reco.rl import experiments as ex
from reco.rl import rewards as rw
from reco.sim import labdoc as ld
from reco.sim.variants import VARIANTS

REAL_BADGE = {"label": "RetailRocket section: real data", "tone": "info"}


def _ci(cell: dict[str, Any] | None) -> dict[str, float] | None:
    if not cell or cell.get("value") is None:
        return None
    return ld.ci(cell["value"], cell.get("ci_low", cell["value"]), cell.get("ci_high", cell["value"]))


def _scale(study: dict[str, Any]) -> str:
    w = study["world"]
    of = (
        f" (the {w['n_items']:,} most popular of {w['subset_of_items']:,})"
        if w.get("subset_of_items")
        else ""
    )
    seeds = study.get("seeds", [])
    return f"{w['n_items']:,} items{of}, {len(seeds)} seed{'s' if len(seeds) != 1 else ''}"


def _variant_label(v: str) -> str:
    return VARIANTS.get(v, {}).get("label", v)


def _flip_rows(flips: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for variant, f in flips["variants"].items():
        rows.append(
            {
                "variant": _variant_label(variant),
                "winner": f["ranking"][0],
                "order": " > ".join(f["ranking"]),
                "same_winner": "yes" if f["same_winner"] else "NO",
                "clear_flips": "; ".join(f"{a} vs {b}" for a, b in f["clear_flips"]) or "none",
            }
        )
    return rows


FLIP_COLUMNS = [
    ("variant", "Simulator variant", "text"),
    ("winner", "Best", "text"),
    ("order", "Order", "text"),
    ("same_winner", "Same best as base", "text"),
    ("clear_flips", "Pairs that swap with non-overlapping intervals", "text"),
]


def _flip_sentence(flips: dict[str, Any], what: str) -> str:
    changed = [v for v, f in flips["variants"].items() if not f["same_winner"]]
    clear = [v for v, f in flips["variants"].items() if f["clear_flips"]]
    n = len(flips["variants"])
    if not changed and not clear:
        return f"The best policy by {what} is the same in all {n} simulator variants and no pair swaps places clearly."
    parts = []
    if changed:
        parts.append(
            f"the best policy by {what} changes in {len(changed)} of {n} variants ({', '.join(_variant_label(v) for v in changed)})"
        )
    if clear:
        parts.append(
            f"{len(clear)} variant{'s' if len(clear) != 1 else ''} hold a pair that swaps with non-overlapping intervals"
        )
    return "A finding, not a nuisance: " + " and ".join(parts) + "."


# --------------------------------------------------------------------------------------
# presets
# --------------------------------------------------------------------------------------

PANEL_COLUMNS = [
    ("preset", "Preset", "text"),
    ("purchase_hr10", "Purchase hit rate@10", "ci"),
    ("purchase_ndcg10", "Purchase NDCG@10", "ci"),
    ("click_ndcg10", "Click NDCG@10", "ci"),
    ("coverage", "Coverage@10", "ci"),
    ("diversity", "Intra-list diversity", "ci"),
    ("popularity_rank", "Mean popularity rank", "ci"),
    ("price", "Mean price", "ci"),
]
SIM_COLUMNS = [
    ("preset", "Policy", "text"),
    ("sim_clicks", "Clicks per session", "ci"),
    ("sim_purchases", "Purchases per session", "ci"),
    ("sim_revenue", "Revenue per session", "ci"),
    ("sim_length", "Requests per session", "ci"),
    ("sim_price", "Mean price shown", "ci"),
    ("sim_diversity", "Diversity of slates", "ci"),
]


def _panel_rows(
    table: dict[str, Any], columns: list[tuple[str, str, str]], names: list[str]
) -> list[dict[str, Any]]:
    rows = []
    for name in names:
        if name not in table:
            continue
        row: dict[str, Any] = {"preset": name}
        for key, _, fmt in columns[1:]:
            row[key] = _ci(table[name].get(key)) if fmt == "ci" else table[name].get(key)
        rows.append(row)
    return rows


def _guardrails(
    table: dict[str, Any], names: list[str], reference: str
) -> tuple[list[dict[str, Any]], list[str]]:
    """Each preset's guardrail metrics relative to the reference model, and plain sentences for the
    ones that moved by more than 10%."""
    rows, sentences = [], []
    ref = table[reference]
    watch = (
        ("coverage", "catalog coverage"),
        ("diversity", "intra-list diversity"),
        ("head_share", "the share of the list taken by the 10% most popular items"),
        ("popularity_rank", "the mean popularity rank"),
        ("price", "the mean price"),
    )
    for name in names:
        if name == reference or name not in table:
            continue
        row: dict[str, Any] = {"preset": name}
        for key, label in watch:
            base, mine = ref[key]["value"], table[name][key]["value"]
            change = (mine - base) / base if base else 0.0
            row[key] = change
            lo, hi = table[name][key].get("ci_low", mine), table[name][key].get("ci_high", mine)
            outside = not (ref[key].get("ci_low", base) <= hi and lo <= ref[key].get("ci_high", base))
            # One seed has no interval, so it can never support a claim that something moved.
            seeds = min(ref[key].get("n_seeds", 1), table[name][key].get("n_seeds", 1))
            if abs(change) > 0.10 and outside and seeds >= 2:
                sentences.append(
                    f"{name}: {label} is {abs(change):.0%} {'higher' if change > 0 else 'lower'} than {reference}"
                )
        rows.append(row)
    return rows, sentences


SMALL_SUFFIX = ".small"  # r2_presets.small.json: the same study on a subset of the catalog
SCALE_KEYS = (
    ("sim_revenue", "revenue per session"),
    ("sim_purchases", "purchases per session"),
    ("sim_clicks", "clicks per session"),
    ("price", "mean price of the lists"),
)


def _scale_section(study: dict[str, Any], small: dict[str, Any], names: list[str]) -> dict[str, Any]:
    """The presets at two catalog sizes: does the smaller run order them as the larger one does?

    Levels are not compared (a hit rate over 3,000 items and one over 48,000 are different
    quantities); the order of the presets and the pairs that swap with non-overlapping intervals
    at both sizes are.
    """
    full_t = study["summary"][study["variants"][0]]
    small_t = small["summary"][small["variants"][0]]
    both = tuple(n for n in names if n in full_t and n in small_t)
    pair = {"summary": {"full": full_t, "small": small_t}}
    rows, same_best, swaps = [], [], []
    for key, label in SCALE_KEYS:
        if not all(key in full_t[n] and key in small_t[n] for n in both):
            continue
        flips = ex.rank_flips(pair, key, both, reference="full")["variants"]["small"]
        full_rank = ex.ranking({n: full_t[n][key]["value"] for n in both})
        rows.append(
            {
                "by": label,
                "full": " > ".join(full_rank),
                "small": " > ".join(flips["ranking"]),
                "same_winner": "yes" if flips["same_winner"] else "NO",
                "clear_flips": "; ".join(f"{x} vs {y}" for x, y in flips["clear_flips"]) or "none",
            }
        )
        same_best.append(flips["same_winner"])
        swaps.extend(f"{x} vs {y} by {label}" for x, y in flips["clear_flips"])
    level_rows = [
        {
            "preset": name,
            "revenue_full": _ci(full_t[name].get("sim_revenue")),
            "revenue_small": _ci(small_t[name].get("sim_revenue")),
            "purchases_full": _ci(full_t[name].get("sim_purchases")),
            "purchases_small": _ci(small_t[name].get("sim_purchases")),
        }
        for name in both
    ]
    n_full, n_small = study["world"]["n_items"], small["world"]["n_items"]
    if not rows:
        verdict = "The two runs share no measure to order the presets by."
    elif all(same_best) and not swaps:
        verdict = (
            f"The smaller run names the same best preset by all {len(rows)} measures and no pair of presets "
            "swaps places with non-overlapping intervals at both sizes."
        )
    else:
        parts = []
        if not all(same_best):
            parts.append(f"the best preset differs by {same_best.count(False)} of {len(rows)} measures")
        if swaps:
            parts.append(f"pairs that swap clearly: {'; '.join(swaps)}")
        verdict = "The smaller catalog did not tell the same story: " + " and ".join(parts) + "."
    return ld.section(
        "scale",
        "The same study on a smaller catalog",
        f"Everything above ran on {n_full:,} items. The same study was first run on {n_small:,} items "
        f"({_scale(small)}), which a laptop GPU can hold. Levels are not comparable between the two (a list of "
        "ten is a larger share of a small catalog, and a session's outcomes depend on what there is to show); "
        "the order of the presets is. " + verdict,
        [
            ld.table(
                [
                    ("by", "Ordered by", "text"),
                    ("full", f"Order at {n_full:,} items", "text"),
                    ("small", f"Order at {n_small:,} items", "text"),
                    ("same_winner", "Same best", "text"),
                    ("clear_flips", "Pairs that swap with non-overlapping intervals", "text"),
                ],
                rows,
                caption="Simulated data, base variant of each run.",
            ),
            ld.table(
                [
                    ("preset", "Preset", "text"),
                    ("revenue_full", f"Revenue per session, {n_full:,} items", "ci"),
                    ("revenue_small", f"Revenue per session, {n_small:,} items", "ci"),
                    ("purchases_full", f"Purchases per session, {n_full:,} items", "ci"),
                    ("purchases_small", f"Purchases per session, {n_small:,} items", "ci"),
                ],
                level_rows,
                caption="Simulated data. Intervals over seeds. Read down a column, not across.",
            ),
        ],
    )


def build_presets(out_dir: Path | None = None, results_dir: Path | None = None) -> Path | None:
    study = ex.load_result("r2_presets", results_dir)
    if study is None:
        return None
    base_variant = study["variants"][0]
    table = study["summary"][base_variant]
    preset_names = [p for p in rw.PRESET_NAMES if p in table]
    reference = "supervised" if "supervised" in table else preset_names[0]
    names = [*preset_names, *([reference] if reference == "supervised" else [])]
    cell0 = study["cells"][0]
    log_info = cell0["log"]
    mode = cell0.get("mode", "sac")
    scale = _scale(study)

    definition_rows = [
        {
            "preset": p.name,
            "reward": p.formula(),
            "expected": p.expected,
            "mean_reward": log_info["mean_reward"].get(p.name),
        }
        for p in (rw.PRESETS[n] for n in preset_names)
    ]
    sections = [
        ld.section(
            "what",
            "What a reward preset is",
            "One sequence model (a GRU with a supervised next-item head and a Q-head) is trained several times on the "
            "same simulated click log. The only thing that changes between the runs is the reward attached to each "
            "logged click. The lists come from the supervised head; in the SAC form used here the Q-value of the "
            "logged click weights that head's loss, so a click that led to a rewarded outcome counts for more "
            "(Xin et al., SIGIR 2020).\n\n"
            "The rule-based presets the storefront switches between today re-rank a candidate pool with fixed "
            'weights. These are their trained counterpart and carry the same names. The column "Expected effect" is '
            "what the plan predicted before anything was measured; the panels below are the measurements.",
            [
                ld.table(
                    [
                        ("preset", "Preset", "text"),
                        ("reward", "Reward of a logged click", "text"),
                        ("expected", "Expected effect (hypothesis)", "text"),
                        ("mean_reward", "Mean reward in the log", "number"),
                    ],
                    definition_rows,
                ),
                ld.kv(
                    [
                        (
                            "Training log",
                            f"{log_info['sessions']:,} simulated sessions, {log_info['requests']:,} requests, "
                            f"{log_info['clicks']:,} clicks, {log_info['carts']:,} carts, {log_info['purchases']:,} purchases",
                        ),
                        (
                            "Logging policy",
                            "category ranker behind a wide exploration layer (temperature 3, uniform floor 0.2), 5 slots from a pool of 20",
                        ),
                        ("Split", "by session, 80% train, 10% validation, 10% test"),
                        (
                            "Budget",
                            f"every preset: {cell0['policies'][preset_names[0]]['training']['epochs']} passes over the log, last "
                            f"pass kept, nothing stopped early, mode {mode.upper()}. The two Q-learning copies take turns, "
                            "so the supervised reference trains for half as many passes: the same number of gradient "
                            "steps on the network that is served",
                        ),
                        (
                            "Reference price",
                            f"{log_info['ref_price']:.2f} (median price of purchased items in the training log)",
                        ),
                        ("Scale", scale),
                    ],
                    "The run",
                ),
            ],
        )
    ]

    # ---- the metrics panel
    purchases = cell0["log"].get("test_purchases")
    sections.append(
        ld.section(
            "panel",
            "Per-preset metrics",
            "Held-out sessions of the same simulated log. Hit rate and NDCG ask whether the next logged click is in "
            "the model's top 10 over the whole catalog, separately for clicks that ended in a purchase and clicks "
            "that did not. Coverage, diversity, popularity rank and price describe the top-10 lists themselves "
            f"(popularity rank 1 is the most popular item). Brackets are 95% intervals over {len(study['seeds'])} seeds."
            + (
                f" A test split holds about {purchases:,} purchases, so the purchase columns are noisy."
                if purchases
                else ""
            ),
            [
                ld.table(
                    PANEL_COLUMNS,
                    _panel_rows(table, PANEL_COLUMNS, names),
                    caption=f"Simulated data, base variant, {scale}.",
                )
            ],
        )
    )

    # ---- simulator outcomes
    sim_names = [*names, "category", "popular", "logging"]
    best = {
        key: max(preset_names, key=lambda n, key=key: table[n][key]["value"])
        for key in ("sim_clicks", "sim_purchases", "sim_revenue")
    }
    sections.append(
        ld.section(
            "outcomes",
            "What each preset earns in the simulator",
            "Each model ranks the candidate pool of a simulated shopper (5 slots from 20 candidates, behind the "
            "store's exploration layer) for whole sessions; shoppers get bored and leave. These are Monte Carlo "
            "returns from the simulator, not estimates from the model's own Q-head. "
            f"Most clicks per session: {best['sim_clicks']}. Most purchases: {best['sim_purchases']}. Most revenue: {best['sim_revenue']}. "
            "Read the intervals before reading the order: revenue rests on a few purchases per thousand sessions.",
            [
                ld.table(
                    SIM_COLUMNS,
                    _panel_rows(table, SIM_COLUMNS, sim_names),
                    caption=f"Simulated data, base variant, {scale}. category, popular and logging are rule-based rankers for reference.",
                ),
                ld.bar(
                    "Revenue per session by preset",
                    "revenue per session",
                    preset_names,
                    [
                        {
                            "name": "revenue",
                            "values": [table[n]["sim_revenue"]["value"] for n in preset_names],
                            "errors": [
                                [table[n]["sim_revenue"]["ci_low"], table[n]["sim_revenue"]["ci_high"]]
                                for n in preset_names
                            ],
                        }
                    ],
                ),
            ],
        )
    )

    # ---- do the presets differ
    overlap_rows = [
        {"preset": n, "overlap": _ci(table[n].get("overlap_with_reference"))}
        for n in preset_names
        if "overlap_with_reference" in table[n]
    ]
    blocks: list[dict[str, Any]] = [
        ld.table(
            [
                ("preset", "Preset", "text"),
                ("overlap", f"Share of top-10 items in common with {reference}", "ci"),
            ],
            overlap_rows,
        )
    ]
    modes = ex.load_result("r2_modes", results_dir)
    differ_text = (
        "Presets only differ visibly if the rewards disagree in the data and the training rule lets the reward "
        "reach the lists. The table says how much of each preset's top 10 is shared with the plain supervised model."
    )
    if modes is not None:
        rows = [
            {
                "mode": m.upper(),
                "preset": n,
                "overlap": _ci(tbl[n].get("overlap_with_reference")),
                "price": _ci(tbl[n].get("price")),
                "coverage": _ci(tbl[n].get("coverage")),
                "click_ndcg10": _ci(tbl[n].get("click_ndcg10")),
            }
            for m, tbl in modes["modes"].items()
            for n in tbl
            if n in rw.PRESET_NAMES
        ]
        blocks.append(
            ld.table(
                [
                    ("mode", "Training rule", "text"),
                    ("preset", "Preset", "text"),
                    ("overlap", "Overlap with supervised", "ci"),
                    ("price", "Mean price", "ci"),
                    ("coverage", "Coverage@10", "ci"),
                    ("click_ndcg10", "Click NDCG@10", "ci"),
                ],
                rows,
                title="SQN against SAC",
                caption="SQN adds the Q-loss next to the supervised loss; SAC weights the supervised loss by the Q-value.",
            )
        )
        differ_text += (
            "\n\nThe second table trains the same presets with both rules. Under SQN the reward only shapes the "
            "shared representation through the Q-loss, which is the mechanism Labarca Silva et al. (ICML 2024) argue "
            "is an auxiliary loss and not policy learning; under SAC it re-weights the supervised head directly."
        )
    sections.append(ld.section("differ", "Do the presets produce different lists?", differ_text, blocks))

    # ---- ratio sweep
    ratio = ex.load_result("r2_ratio", results_dir)
    if ratio is not None:
        tbl = ratio["summary"]["base"]
        ratios = ratio["ratios"]

        def series(key: str, label: str):
            pts = [tbl[f"ratio_{r:g}"][key] for r in ratios]
            return ld.series(
                label,
                list(ratios),
                [p["value"] for p in pts],
                [p["ci_low"] for p in pts],
                [p["ci_high"] for p in pts],
            )

        sections.append(
            ld.section(
                "ratio",
                "Sweeping the purchase to click ratio",
                "The conversion preset with the purchase reward set to 1, 2, 5, 10 and 20 times the click reward "
                "(the cart reward stays at 0.6 of it). Xin et al. sweep the same ratio. The engagement preset is ratio 0.",
                [
                    ld.line(
                        "Next-item accuracy against the ratio",
                        "purchase : click reward ratio",
                        "hit rate@10",
                        [series("purchase_hr10", "purchases"), series("click_hr10", "clicks")],
                        log_x=True,
                    ),
                    ld.line(
                        "Simulator outcomes against the ratio",
                        "purchase : click reward ratio",
                        "per session",
                        [series("sim_purchases", "purchases"), series("sim_clicks", "clicks")],
                        log_x=True,
                    ),
                    ld.line(
                        "Mean price of the top 10 against the ratio",
                        "purchase : click reward ratio",
                        "price",
                        [series("price", "mean price")],
                        log_x=True,
                    ),
                ],
            )
        )
    else:
        sections.append(
            ld.section(
                "ratio",
                "Sweeping the purchase to click ratio",
                "NOT RUN. The conversion preset above uses one ratio (purchase 5, cart 3, click 1). The sweep over "
                "ratios 1, 2, 5, 10 and 20 is `reco rl ratio`; it and the comparison of the SQN and SAC training "
                "rules (`reco rl modes`) are still owed.",
                [],
            )
        )

    # ---- constrained
    cons = [
        c["policies"]["constrained"]["training"]
        for c in study["cells"]
        if c["variant"] == base_variant and "constrained" in c["policies"]
    ]
    if cons and cons[0].get("lambda"):
        floor = rw.PRESETS["constrained"].diversity_floor
        floor = study["settings"].get("diversity_floor") or floor
        epochs = list(range(1, len(cons[0]["lambda"]) + 1))
        sections.append(
            ld.section(
                "constrained",
                "The constrained preset",
                f"Revenue reward plus lambda times a category-switch term. After every epoch the intra-list diversity of "
                f"the model's own top-10 lists is measured on validation states; lambda rises by 5 times the shortfall "
                f"below the floor of {floor:g} and falls when the floor is met (dual ascent on a Lagrangian). The floor "
                f"is a business choice; it was set after seeing where the revenue preset's diversity lies. "
                f"Whether the constraint ends up satisfied is in the panel above (column intra-list diversity).",
                [
                    ld.line(
                        "Measured diversity during training",
                        "epoch",
                        "intra-list diversity@10",
                        [ld.series(f"seed {i}", epochs, c["constraint"]) for i, c in enumerate(cons)],
                        reference=(float(floor), "floor"),
                    ),
                    ld.line(
                        "The multiplier lambda",
                        "epoch",
                        "lambda",
                        [ld.series(f"seed {i}", epochs, c["lambda"]) for i, c in enumerate(cons)],
                    ),
                ],
            )
        )

    # ---- unintended consequences
    guard_rows, moved = _guardrails(table, preset_names, reference)
    sections.append(
        ld.section(
            "guardrails",
            "Unintended consequences and guardrail metrics",
            "A reward is a proxy. A model trained to collect one number will give up things nobody asked it to keep: "
            "a click-only reward is the textbook case, drifting toward whatever is clicked most and narrowing what "
            "people see. So no preset is judged by its own reward alone. The table shows every preset's guardrail "
            f"metrics as a change from the plain supervised model ({reference}); a preset ships only if these stay "
            "inside limits someone has agreed to.\n\n"
            + (
                "Measured here, with intervals that do not overlap the reference: " + "; ".join(moved) + "."
                if moved
                else "Measured here: no preset moved a guardrail metric by more than 10% with an interval clear of the reference."
            ),
            [
                ld.table(
                    [
                        ("preset", "Preset", "text"),
                        ("coverage", "Coverage", "percent"),
                        ("diversity", "Diversity", "percent"),
                        ("head_share", "Head share", "percent"),
                        ("popularity_rank", "Popularity rank", "percent"),
                        ("price", "Mean price", "percent"),
                    ],
                    guard_rows,
                    caption=f"Relative change from {reference}. Simulated data, base variant.",
                ),
                ld.note(
                    "Guardrails for a real launch, none of which the simulator can stand in for: return and refund rate, "
                    "repeat visits, complaints, the share of exposure going to new sellers. The simulator has no notion "
                    "of regret after a purchase.",
                    "warning",
                ),
            ],
        )
    )

    # ---- robustness
    if len(study["variants"]) > 1:
        robust_blocks = []
        sentences = []
        for key, label in (
            ("sim_revenue", "revenue per session"),
            ("sim_purchases", "purchases per session"),
            ("sim_clicks", "clicks per session"),
            ("price", "mean price of the lists"),
        ):
            if key in study.get("flips", {}):
                robust_blocks.append(
                    ld.table(
                        FLIP_COLUMNS,
                        _flip_rows(study["flips"][key]),
                        title=f"Order of the presets by {label}",
                    )
                )
                sentences.append(_flip_sentence(study["flips"][key], label))
        sections.append(
            ld.section(
                "robustness",
                "Across simulator variants",
                "Every variant changes one assumption about shoppers and is a different world: the log is generated "
                "in it, the presets are trained on that log, and they are measured in it. "
                + " ".join(sentences),
                robust_blocks,
            )
        )
    else:
        sections.append(
            ld.section(
                "robustness",
                "Across simulator variants",
                f"NOT RUN. This study covers the {_variant_label(base_variant)} simulator only, over "
                f"{len(study['seeds'])} seeds. Whether the order of the presets survives a change of assumption "
                "about shoppers (cascade examination, noisier taste, stronger price pressure, drifting appeal) is "
                "not known; nothing above should be read as robust to it. "
                "`reco rl presets --variants all` runs the missing cells.",
                [ld.note("The robustness check of the reward presets is still owed.", "warning")],
            )
        )

    # ---- the same study at another catalog size
    small = ex.load_result(f"r2_presets{SMALL_SUFFIX}", results_dir)
    if small is not None and small["world"]["n_items"] != study["world"]["n_items"]:
        sections.append(_scale_section(study, small, names))

    # ---- RetailRocket
    bench = ex.load_result("retailrocket", results_dir)
    badges = []
    if bench is not None:
        badges.append(dict(REAL_BADGE))
        sections.append(_benchmark_section(bench))
    else:
        sections.append(
            ld.section(
                "benchmark",
                "RetailRocket benchmark",
                "Not run yet. `reco rl benchmark` trains GRU, GRU-SQN, GRU-SAC and a tuned GRU4Rec on RetailRocket "
                "(real data) under the protocol of Xin et al.; the full run needs a GPU.",
                [],
            )
        )

    sections.append(
        ld.section(
            "limits",
            "Scale and limits",
            f"Run at {scale}. The world is the fitted simulator; its behavioural parameters are assumptions "
            "(see the Simulator document). The presets were trained on clicks produced by one logging policy, so they "
            "inherit its exposure: an item the logging policy rarely showed is rarely a target. The novelty and "
            "diversity terms are computed on the logged item, not on the model's prediction as in SMORL. "
            "Nothing here is evidence about real shoppers.",
            [],
        )
    )

    winner = best["sim_revenue"]
    summary = (
        f"{len(preset_names)} reward{'s' if len(preset_names) != 1 else ''}, one model, "
        f"one simulated click log ({scale}). "
        f"In the simulator the most revenue per session comes from the {winner} preset "
        f"({table[winner]['sim_revenue']['value']:.3f} [{table[winner]['sim_revenue']['ci_low']:.3f}, {table[winner]['sim_revenue']['ci_high']:.3f}]) "
        f"and the supervised model without any reward earns {table[reference]['sim_revenue']['value']:.3f}"
        f" [{table[reference]['sim_revenue']['ci_low']:.3f}, {table[reference]['sim_revenue']['ci_high']:.3f}]. "
        + (
            f"{len(moved)} guardrail movement{'s' if len(moved) != 1 else ''} above 10% recorded."
            if moved
            else "No guardrail metric moved by more than 10%."
        )
    )
    return ld.write_doc("presets", "Reward presets", summary, sections, badges=badges, out_dir=out_dir)


BENCH_PAIRS = (("GRU-SQN", "GRU"), ("GRU-SAC", "GRU"), ("GRU4Rec", "GRU-SQN"), ("GRU4Rec", "GRU"))
BENCH_PAIR_KEYS = ("purchase_hr10", "click_hr10")


def _benchmark_pairs(bench: dict[str, Any]) -> list[dict[str, Any]]:
    """Differences of two models inside each seed. A seed has its own random split, so the models of
    one seed were scored on the same test sequences and the models of two seeds were not."""
    seeds = bench.get("per_seed") or []
    rows: list[dict[str, Any]] = []
    if len(seeds) < 2:
        return rows
    for first, second in BENCH_PAIRS:
        if not all(first in s["models"] and second in s["models"] for s in seeds):
            continue
        row: dict[str, Any] = {"pair": f"{first} minus {second}"}
        for key in BENCH_PAIR_KEYS:
            diffs = [s["models"][first][key] - s["models"][second][key] for s in seeds]
            row[key] = _ci(ex.t_interval(diffs))
            if key == "purchase_hr10":
                row["ahead"] = f"{sum(d > 0 for d in diffs)} of {len(diffs)}"
        rows.append(row)
    return rows


def _benchmark_sac_sentence(bench: dict[str, Any]) -> str:
    """Whether the Q-weighted phase of GRU-SAC ever produced the model that validation chose."""
    from reco.rl.benchmark import SAC_WARMUP_EPOCHS

    warmup = int(bench.get("sac_warmup_epochs", SAC_WARMUP_EPOCHS))
    epochs = [
        s["models"]["GRU-SAC"]["best_epoch"]
        for s in bench.get("per_seed") or []
        if s["models"].get("GRU-SAC", {}).get("best_epoch") is not None
    ]
    before = sum(e <= warmup for e in epochs)
    if not before:
        return ""
    return (
        f" GRU-SAC trains with the SQN loss for {warmup} warm-up epochs and weights the supervised loss by the "
        f"Q-value after them. In {before} of {len(epochs)} seed{'s' if len(epochs) != 1 else ''} the model chosen on "
        f"validation is from epoch {warmup} or earlier: from before the weighting began, so the actor-critic step "
        "itself did not produce it."
    )


def _benchmark_section(bench: dict[str, Any]) -> dict[str, Any]:
    used = bench["data"]["used"]
    filt = bench["data"]["filtered"]
    paper = bench["data"]["paper_table1"]
    rows = []
    for name, row in bench["summary"].items():
        rows.append(
            {
                "model": name,
                "source": "this run",
                **{
                    k: _ci(row[k])
                    for k in (
                        "purchase_hr10",
                        "purchase_ndcg10",
                        "click_hr10",
                        "click_ndcg10",
                        "purchase_hr20",
                        "click_hr20",
                    )
                },
            }
        )
    for name, row in bench["paper_table3"].items():
        rows.append(
            {
                "model": name,
                "source": "Xin et al. 2020, Table 3",
                # a published number has no interval here: the page then shows the value alone
                **{k: {"value": v, "ci_low": None, "ci_high": None} for k, v in row.items()},
            }
        )
    summary = bench["summary"]
    full = bench["full_scale"]
    verdict = ""
    if "GRU4Rec" in summary and "GRU-SQN" in summary:
        for kind in ("purchase", "click"):
            a, b = summary["GRU4Rec"][f"{kind}_hr10"], summary["GRU-SQN"][f"{kind}_hr10"]
            sac = summary.get("GRU-SAC", {}).get(f"{kind}_hr10")
            verdict += (
                f" {kind.capitalize()} hit rate@10: tuned GRU4Rec {a['value']:.4f}, GRU-SQN {b['value']:.4f}"
                + (f", GRU-SAC {sac['value']:.4f}" if sac else "")
                + "."
            )
    pairs = _benchmark_pairs(bench)
    by_pair = {row["pair"]: row for row in pairs}
    for pair, lead in (
        ("GRU4Rec minus GRU-SQN", "Inside each seed the tuned GRU4Rec is ahead of GRU-SQN"),
        ("GRU-SQN minus GRU", "GRU-SQN differs from the plain GRU it is built on"),
        ("GRU-SAC minus GRU", "GRU-SAC differs from the plain GRU"),
    ):
        if pair in by_pair:
            d = by_pair[pair]["purchase_hr10"]
            verdict += (
                f" {lead} by {d['value']:+.3f} [{d['ci_low']:+.3f}, {d['ci_high']:+.3f}] in purchase hit rate@10 "
                f"(higher in {by_pair[pair]['ahead']} seeds)."
            )
    verdict += _benchmark_sac_sentence(bench)
    text = (
        "REAL DATA. RetailRocket under the protocol of Xin et al. (SIGIR 2020): views are clicks, add-to-carts are "
        "purchases, one sequence per visitor, random 8:1:1 split by sequence, state of the last 10 items, every "
        "event ranked against all items. Each model gets the same grid, tuned on the validation split; the chosen "
        "model is scored on the test split once. "
        f"After the paper's filters this loader has {filt['sequences']:,} sequences, {filt['items']:,} items, "
        f"{filt['clicks']:,} clicks and {filt['purchases']:,} purchases; the paper's Table 1 has {paper['sequences']:,}, "
        f"{paper['items']:,}, {paper['clicks']:,} and {paper['purchases']:,}. "
        + (
            "This run used all of them."
            if full
            else f"THIS IS A REDUCED RUN on a random sample of {used['sequences']:,} sequences ({used['items']:,} items, "
            f"{used['clicks']:,} clicks, {used['purchases']:,} purchases): a check that the pipeline works, not a "
            "reproduction. Its numbers must not be compared with the paper's rows below, which are on the full data."
        )
        + verdict
        + f" Seeds: {len(bench['seeds'])}."
        + (
            # a result file without the field was written before the fault of 2027-01-01 was fixed
            " The GRU-SQN and GRU-SAC rows of this run were trained by an earlier trainer that left dropout "
            "off in those two models and not in the other two; read the comparison with that in mind."
            if int(bench.get("trainer_revision", 1)) < 2
            else ""
        )
        + " The plan expected a tuned GRU4Rec to win or tie (Rajapakse and Jannach, SIGIR 2025, report hit rate@20 of "
        f"{bench['reassessment_hr20']['clicks']['GRU4Rec']:.3f} against {bench['reassessment_hr20']['clicks']['GRU-SQN']:.3f} "
        "for clicks on this dataset under this protocol, with the official GRU4Rec); the GRU4Rec here is this project's implementation."
    )
    return ld.section(
        "benchmark",
        "RetailRocket benchmark (real data)",
        text,
        [
            ld.table(
                [
                    ("model", "Model", "text"),
                    ("source", "Source", "text"),
                    ("purchase_hr10", "Purchase HR@10", "ci"),
                    ("purchase_ndcg10", "Purchase NDCG@10", "ci"),
                    ("click_hr10", "Click HR@10", "ci"),
                    ("click_ndcg10", "Click NDCG@10", "ci"),
                    ("purchase_hr20", "Purchase HR@20", "ci"),
                    ("click_hr20", "Click HR@20", "ci"),
                ],
                rows,
                caption=("Full data." if full else "Reduced run: not comparable with the paper's rows.")
                + " Real data, CC BY-NC-SA 4.0. Intervals are over seeds; a seed fixes the random split and the "
                "initial weights.",
            ),
            *(
                [
                    ld.table(
                        [
                            ("pair", "Difference", "text"),
                            ("purchase_hr10", "Purchase HR@10", "ci"),
                            ("click_hr10", "Click HR@10", "ci"),
                            ("ahead", "First is higher in", "text"),
                        ],
                        pairs,
                        caption="Differences inside each seed, mean and 95% interval over seeds. Every seed has its "
                        "own test split, so two models are compared on the same sequences only inside a seed. The "
                        "last column counts the seeds where the first model has the higher purchase HR@10.",
                    )
                ]
                if pairs
                else []
            ),
            ld.note(
                "Reduced run. The full comparison is `reco rl benchmark --epochs 20 --seeds 0,1,2` on a GPU, or notebook 06."
                if not full
                else "Full data.",
                "warning" if not full else "info",
            ),
        ],
    )


# --------------------------------------------------------------------------------------
# rl: R1 and R3
# --------------------------------------------------------------------------------------

R1_LABELS = {
    "ips": "IPS gradient",
    "snips": "Self-normalised gradient",
    "dr": "Doubly robust gradient",
    "topk": "Top-K corrected gradient",
    "logging": "Logging policy",
    "category": "Category ranker (rule)",
    "popular": "Popularity ranker (rule)",
    "uniform": "Uniform random",
}
R3_LABELS = {
    "logging": "Logging policy",
    "uniform": "Uniform random",
    "bc": "Behaviour cloning (sampled)",
    "bc_greedy": "Behaviour cloning (greedy)",
    "dqn": "Double DQN (no correction)",
    "bcq": "Discrete BCQ (tau 0.3)",
}


def _r3_label(name: str) -> str:
    if name.startswith("cql_"):
        return f"Discrete CQL (alpha {name[4:]})"
    return R3_LABELS.get(name, name)


def _r1_section(study: dict[str, Any]) -> list[dict[str, Any]]:
    base = study["variants"][0]
    table = study["summary"][base]
    k = study["settings"].get("k", 5)
    rows = [
        {
            "policy": R1_LABELS.get(name, name),
            "one_slot": _ci(row.get("one_slot")),
            "softmax_k": _ci(row.get("softmax_k")),
            "served_k": _ci(row.get("served_k")),
        }
        for name, row in table.items()
    ]
    learned = [n for n in ex.R1_METHODS if n in table]
    best_one = max(learned, key=lambda n: table[n]["one_slot"]["value"])
    best_served = max(learned, key=lambda n: table[n]["served_k"]["value"])
    logging = table["logging"]["one_slot"]
    cat = table["category"]["served_k"]
    topk, ips = table["topk"], table["ips"]
    text = (
        "A softmax policy over the candidate pool, linear in nine observable features, trained from one-slot logs "
        "of the logging policy with the exact propensities the exploration layer recorded. Four gradients: IPS, "
        "self-normalised, doubly robust, and the Top-K correction of Chen et al. (WSDM 2019). Values are true "
        "simulator values (clicks per request), not estimates.\n\n"
        f"One slot: the best learned policy is the {R1_LABELS[best_one].lower()} at {table[best_one]['one_slot']['value']:.4f} "
        f"against {logging['value']:.4f} for the logging policy that produced its data. "
        f"Serving {k} slots through the store's exploration layer: {R1_LABELS[best_served].lower()} {table[best_served]['served_k']['value']:.4f}, "
        f"the hand-written category ranker {cat['value']:.4f}. "
        f"The Top-K correction against plain IPS: {topk['one_slot']['value']:.4f} against {ips['one_slot']['value']:.4f} in one slot, "
        f"{topk['served_k']['value']:.4f} against {ips['served_k']['value']:.4f} when {k} slots are served by rank, and "
        f"{topk['softmax_k']['value']:.4f} against {ips['softmax_k']['value']:.4f} when the {k} items are drawn from the softmax itself."
    )
    cells = [c for c in study["cells"] if c["variant"] == base]
    weight_rows = []
    for name in learned:
        w = cells[0]["policies"][name]["training"]["weights"]
        weight_rows.append(
            {"policy": R1_LABELS[name], **w, "max_probability": cells[0]["policies"][name]["max_probability"]}
        )
    weight_cols = [
        ("policy", "Gradient", "text"),
        *[
            (f, f.replace("_", " "), "number")
            for f in cells[0]["policies"][learned[0]]["training"]["weights"]
        ],
        ("max_probability", "mean largest probability", "number"),
    ]

    ope = study["ope_summary"]
    ope_rows = []
    labels = {
        "ope_one_slot:ips": "IPS (one slot)",
        "ope_one_slot:snips": "SNIPS (one slot)",
        "ope_one_slot:dr": "Doubly robust (one slot)",
        "ope_served_k:slate_ips": f"Whole-slate IPS ({k} slots)",
        "ope_served_k:slate_iips": f"Independent IPS ({k} slots)",
        "ope_served_k:slate_pbm": f"Position-based IPS ({k} slots)",
        "ope_served_k:slate_rips": f"Reward-interaction IPS ({k} slots)",
        "ope_served_k:slate_cascade_dr": f"Cascade-DR ({k} slots)",
    }
    for key, label in labels.items():
        if key in ope:
            o = ope[key]
            ope_rows.append(
                {
                    "estimator": label,
                    "coverage": o["coverage"],
                    "abs_error": o["mean_abs_error"],
                    "ess": o["mean_ess_share"],
                    "min_ess": o["min_ess_share"],
                    "n": o["n"],
                }
            )
    slate = ope.get("ope_served_k:slate_ips")
    one = ope.get("ope_one_slot:ips")
    ope_text = (
        "Each learned policy is also estimated from a second, independent log, never from the log it was trained on. "
        "Coverage is the share of (policy, seed, variant) cells whose 95% interval holds the true value. "
        + (
            f"One slot: IPS keeps {one['mean_ess_share']:.0%} of the log as effective sample on average (worst cell {one['min_ess_share']:.1%}). "
            if one
            else ""
        )
        + (
            f"Whole slates: {slate['mean_ess_share']:.2%} on average, so the whole-slate estimate is an interval that covers almost anything; "
            if slate
            else ""
        )
        + "the position-marginal estimators keep a usable sample and carry their independence assumption, which the cascade, "
        "single-choice and redundancy variants break."
    )
    sections = [
        ld.section(
            "r1",
            "R1: off-policy policy gradient",
            text,
            [
                ld.table(
                    [
                        ("policy", "Policy", "text"),
                        ("one_slot", "True value, 1 slot", "ci"),
                        ("softmax_k", f"True value, {k} slots drawn from the softmax", "ci"),
                        ("served_k", f"True value, {k} slots by rank with exploration", "ci"),
                    ],
                    rows,
                    caption=f"Simulated data, base variant, {_scale(study)}. 95% intervals over seeds.",
                ),
                ld.table(
                    weight_cols,
                    weight_rows,
                    title="What was learned (seed 0)",
                    caption="Weights of the linear softmax policy on its features.",
                ),
            ],
        ),
        ld.section(
            "r1_ope",
            "R1: what the logs say about the learned policies",
            ope_text,
            [
                ld.table(
                    [
                        ("estimator", "Estimator", "text"),
                        ("coverage", "Interval covers truth", "percent"),
                        ("abs_error", "Mean absolute error", "number"),
                        ("ess", "Mean effective sample share", "percent"),
                        ("min_ess", "Worst effective sample share", "percent"),
                        ("n", "Cells", "integer"),
                    ],
                    ope_rows,
                    caption="Held-out logs with exact propensities. Simulated data.",
                )
            ],
        ),
    ]
    if len(study["variants"]) > 1:
        blocks = []
        sentences = []
        for key, label in (
            ("one_slot", "true value in one slot"),
            ("served_k", f"true value serving {k} slots"),
        ):
            blocks.append(ld.table(FLIP_COLUMNS, _flip_rows(study["flips"][key]), title=f"Order by {label}"))
            sentences.append(_flip_sentence(study["flips"][key], label))
        sections.append(
            ld.section(
                "r1_robust",
                "R1 across simulator variants",
                "The log is generated, the policies are trained and the truth is measured inside each variant. "
                "With one slot the position-bias, cascade, single-choice and redundancy variants are the same world "
                "as the base (the first slot is always examined), and the price-sensitivity variant changes carts and "
                "purchases only, so with a click reward it is the base world too. In the first table only noisy "
                "taste and drifting appeal are independent checks; in the second, every variant except price "
                "sensitivity is. " + " ".join(sentences),
                blocks,
            )
        )
    return sections


def _r3_table(study: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    cells = [c for c in study["cells"] if c["variant"] == variant]
    rows = []
    for name, row in study["summary"][variant].items():
        per = [c["policies"][name] for c in cells]

        def mean_of(path: str, per=per) -> dict[str, float] | None:
            values = []
            for p in per:
                node: Any = p
                for part in path.split("."):
                    node = node.get(part) if isinstance(node, dict) else None
                    if node is None:
                        break
                if node is not None:
                    values.append(node)
            return _ci(ex.t_interval(values)) if values else None

        rows.append(
            {
                "policy": _r3_label(name),
                "true": _ci(row["true"]),
                "own": mean_of("own_value.value"),
                "fqe": mean_of("estimates.fqe.value"),
                "wpdis": mean_of("estimates.wpdis.value"),
                "pdis": mean_of("estimates.pdis.value"),
                "dr": mean_of("estimates.dr.value"),
                "ess": float(sum(p["ess_share"] for p in per) / len(per)),
                "rare": float(sum(p["mass_on_rare_actions"] for p in per) / len(per)),
                "length": float(sum(p["length"]["value"] for p in per) / len(per)),
            }
        )
    return rows


R3_COLUMNS = [
    ("policy", "Policy", "text"),
    ("true", "True return (simulator)", "ci"),
    ("own", "Its own Q-function says", "ci"),
    ("fqe", "Fitted Q evaluation", "ci"),
    ("wpdis", "Weighted per-decision IS", "ci"),
    ("pdis", "Per-decision IS", "ci"),
    ("dr", "Sequential doubly robust", "ci"),
    ("ess", "Effective sample share", "percent"),
    ("rare", "Probability on rarely logged actions", "percent"),
    ("length", "Requests per session", "number"),
]


def _r3_findings(study: dict[str, Any], variant: str) -> list[str]:
    table = study["summary"][variant]
    cells = [c for c in study["cells"] if c["variant"] == variant]
    out = []
    logging = table["logging"]["true"]
    learned = [n for n in table if n not in ("logging", "uniform")]
    best = max(learned, key=lambda n: table[n]["true"]["value"])
    out.append(
        f"Best learned policy: {_r3_label(best)} at {table[best]['true']['value']:.4f} "
        f"[{table[best]['true']['ci_low']:.4f}, {table[best]['true']['ci_high']:.4f}] clicks per session; the logging policy earns "
        f"{logging['value']:.4f} [{logging['ci_low']:.4f}, {logging['ci_high']:.4f}] and greedy behaviour cloning "
        f"{table['bc_greedy']['true']['value']:.4f}."
    )
    own = study.get("own_value_error", {})
    if own:
        worst = max(own, key=lambda n: abs(own[n]["mean_error"]))
        out.append(
            "Own-Q claims against the truth, mean error over cells: "
            + ", ".join(f"{_r3_label(n)} {own[n]['mean_error']:+.3f}" for n in own)
            + f". The largest is {_r3_label(worst)}."
        )
        if any(n.startswith("cql_") for n in own):
            out.append(
                "The CQL numbers are not a slip: its penalty (log-sum-exp of Q minus Q of the logged action) is the "
                "cross-entropy of a behaviour-cloning classifier, it fixes the gaps between actions but not the "
                "level, and with clicks worth at most 1 the Bellman term is too small to hold the level down once "
                "alpha reaches 1. Conservative about which action to take, not about how much it is worth."
            )
    ess = {n: sum(c["policies"][n]["ess_share"] for c in cells) / len(cells) for n in learned}
    low = min(ess, key=lambda n: ess[n])
    out.append(
        f"Importance sampling keeps {ess[low]:.1%} of the sessions as effective sample for {_r3_label(low)} "
        f"and {ess['bc']:.0%} for sampled behaviour cloning: the further a policy moves from the log, the less the log can say about it."
    )
    return out


def _r3_sections(results_dir: Path | None) -> list[dict[str, Any]]:
    sections = []
    studies = {name: ex.load_result(f"r3_{name}", results_dir) for name in ("broad", "narrow")}
    intro = (
        "One recommendation slot per request, whole sessions: a shopper has a patience budget, repeated categories "
        "bore them, a click buys patience, and they leave when it runs out. The state is what a policy can observe "
        "(the history, the candidates, how often it has shown each category in this session, the step, the clicks "
        "so far). Policies are trained on a log of the logging policy and then valued four ways. Only the first "
        "column is the truth: Monte Carlo sessions in the simulator. The second is what the trained Q-function "
        "claims about its own policy, shown because it is the number one is tempted to believe. Fitted Q evaluation "
        "and the importance-sampling estimators use a second, held-out log, split in two so the Q-model of the "
        "doubly robust estimator never sees the sessions it corrects. Every learned policy keeps 5% uniform "
        "exploration, so every action has a known propensity."
    )
    first = True
    for name, study in studies.items():
        if study is None:
            continue
        base = study["variants"][0]
        log_info = study["cells"][0]["log"]
        what = (
            "The logging policy explores widely (rank temperature 3, uniform floor 0.2): every candidate is shown often."
            if name == "broad"
            else "The logging policy is close to greedy (rank temperature 0.5, uniform floor 0.02): most candidates are almost never shown. This is the failure case."
        )
        findings = _r3_findings(study, base)
        sections.append(
            ld.section(
                f"r3_{name}",
                f"R3: offline RL from a {name} log",
                (intro + "\n\n" if first else "")
                + what
                + f" Log: {log_info['episodes']:,} sessions, {log_info['transitions']:,} requests, {log_info['mean_length']:.2f} requests per session.\n\n"
                + " ".join(findings),
                [
                    ld.table(
                        R3_COLUMNS,
                        _r3_table(study, base),
                        caption=f"Simulated data, base variant, {_scale(study)}. Intervals over seeds.",
                    )
                ],
            )
        )
        first = False
        if len(study["variants"]) > 1:
            sections.append(
                ld.section(
                    f"r3_{name}_robust",
                    f"R3 ({name} log) across simulator variants",
                    _flip_sentence(study["flips"]["true"], "true return"),
                    [ld.table(FLIP_COLUMNS, _flip_rows(study["flips"]["true"]))],
                )
            )
    if studies["broad"] is not None:
        est = studies["broad"]["estimator_summary"]
        rows = []
        for key, v in est.items():
            policy, name = key.split(":")
            rows.append(
                {
                    "policy": _r3_label(policy),
                    "estimator": name,
                    "mean_error": v["mean_error"],
                    "abs_error": v["mean_abs_error"],
                    "coverage": v["coverage"],
                    "ess": v["mean_ess_share"],
                }
            )
        sections.append(
            ld.section(
                "r3_estimators",
                "R3: how far each estimator is from the truth",
                "All cells of the broad-log study (every variant and seed). Mean error is estimate minus true return. "
                "A 95% interval that covers the truth much less often than 95% of the time is an estimator that is "
                "confidently wrong.",
                [
                    ld.table(
                        [
                            ("policy", "Policy", "text"),
                            ("estimator", "Estimator", "text"),
                            ("mean_error", "Mean error", "number"),
                            ("abs_error", "Mean absolute error", "number"),
                            ("coverage", "Interval covers truth", "percent"),
                            ("ess", "Effective sample share", "percent"),
                        ],
                        rows,
                    )
                ],
            )
        )
    return sections


R4_LABELS = {
    "logging": "Logging policy",
    "bc": "Behaviour cloning (all sessions)",
    "dt_bc": "Transformer without the return token",
}


def _r4_label(name: str, row: dict[str, Any] | None = None) -> str:
    if name.startswith("bc_top"):
        return f"Behaviour cloning, best {name[6:]}% of steps"
    if name.startswith("dt_") and name != "dt_bc":
        head = "Decision Transformer"
        multiple = name[3:].removesuffix("_greedy")
        return f"{head}, asked {int(multiple) / 100:g} x best" + (
            ", greedy" if name.endswith("_greedy") else ""
        )
    return R4_LABELS.get(name, name)


R4_COLUMNS = [
    ("policy", "Policy", "text"),
    ("asked", "Return asked for", "number"),
    ("true", "True return (simulator)", "ci"),
    ("wpdis", "Weighted per-decision IS", "ci"),
    ("moved", "Moved by the asked return", "percent"),
    ("ess", "Effective sample share", "percent"),
    ("rare", "On rarely logged actions", "percent"),
]


def _r4_table(study: dict[str, Any], variant: str) -> list[dict[str, Any]]:
    cells = [c for c in study["cells"] if c["variant"] == variant]
    rows = []
    for name, row in study["summary"][variant].items():
        per = [c["policies"][name] for c in cells]
        out = {
            "policy": _r4_label(name),
            "true": _ci(row["true"]),
            "wpdis": _ci(ex.t_interval([p["estimates"]["wpdis"]["value"] for p in per])),
            "ess": float(sum(p["ess_share"] for p in per) / len(per)),
            "rare": float(sum(p["mass_on_rare_actions"] for p in per) / len(per)),
        }
        if "asked" in row:
            out["asked"] = row["asked"]["value"]
            out["moved"] = float(sum(p["moved"]["value"] for p in per) / len(per))
        rows.append(out)
    return rows


def _r4_findings(study: dict[str, Any], variant: str) -> list[str]:
    table = study["summary"][variant]
    log = study["log_summary"][variant]
    track = study["tracking"][variant]
    out = [
        f"The log: {log['logged_return']['value']:.3f} clicks per session on average, {log['best_return']['value']:.1f} in its best "
        f"session, and {log['share_of_sessions_at_best']['value']:.2%} of the sessions reach that best."
    ]
    low, high = track[0], track[-1]
    top = max(track, key=lambda r: r["true"]["value"])
    out.append(
        f"Asked for {low['asked']['value']:.1f} the model earns {low['true']['value']:.3f}; asked for {high['asked']['value']:.1f} "
        f"it earns {high['true']['value']:.3f}. Its best is {top['true']['value']:.3f} "
        f"[{top['true']['ci_low']:.3f}, {top['true']['ci_high']:.3f}] when asked for {top['asked']['value']:.1f}."
    )
    refs = {n: table[n]["true"] for n in table if n == "bc" or n.startswith("bc_top") or n == "dt_bc"}
    best_ref = max(refs, key=lambda n: refs[n]["value"])
    out.append(
        "Against cloning: "
        + ", ".join(
            f"{_r4_label(n)} {v['value']:.3f} [{v['ci_low']:.3f}, {v['ci_high']:.3f}]"
            for n, v in refs.items()
        )
        + f". The highest of these means is that of {_r4_label(best_ref).lower()}; the logging policy earns {table['logging']['true']['value']:.3f}."
    )
    return out


def _r4_session_sd(study: dict[str, Any], variant: str, policy: str = "logging") -> float | None:
    """Standard deviation of one session's return under `policy`, from the standard error of its
    Monte Carlo value and the number of sessions that value was taken over."""
    n = study.get("settings", {}).get("n_truth")
    cells = [c for c in study["cells"] if c["variant"] == variant]
    if not n or not cells:
        return None
    return float(sum(c["policies"][policy]["true"]["se"] for c in cells) / len(cells) * float(n) ** 0.5)


def _r4_dial(study: dict[str, Any], variant: str, results_dir: Path | None) -> list[str]:
    """What the study measured about the return token, in sentences. Nothing here is assumed: the
    range obtained, how far the asked return moves the policy, and how much of a session's return a
    policy decides at all."""
    track = study["tracking"][variant]
    table = study["summary"][variant]
    values = [r["true"]["value"] for r in track]
    moved = max(r["moved"]["value"] for r in track)
    widest = max(r["true"]["ci_high"] - r["true"]["ci_low"] for r in track) / 2
    out = [
        f"Asked for between {track[0]['asked']['value']:.1f} and {track[-1]['asked']['value']:.1f} clicks, the model "
        f"obtains between {min(values):.3f} and {max(values):.3f} (the widest interval over seeds is "
        f"\u00b1{widest:.3f}); the logging policy obtains {table['logging']['true']['value']:.3f}. How far the number asked "
        f"moves what the model shows: at most {moved:.1%} of its probability over the pool (total variation from "
        "the same model asked for the least)."
    ]
    sd = _r4_session_sd(study, variant)
    if sd is not None:
        text = (
            f"How much a policy can decide here: under the logging policy one session's return has a standard "
            f"deviation of {sd:.2f} clicks"
        )
        r3 = ex.load_result(f"r3_{study['cells'][0]['logging']}", results_dir)
        if r3 is not None and variant in r3["summary"]:
            t3 = r3["summary"][variant]
            learned = [n for n in t3 if n not in ("logging", "uniform")]
            best = max(learned, key=lambda n: t3[n]["true"]["value"])
            gain = t3[best]["true"]["value"] - t3["logging"]["true"]["value"]
            text += (
                f", and the best policy R3 found on the same log ({_r3_label(best)}) is {gain:.3f} clicks above the "
                "logging policy on average"
            )
        out.append(
            text
            + ". A logged session with many clicks therefore says little about what was shown in it, and a "
            "model trained to reproduce sessions by their return has little to learn from the return. This is the "
            "known weakness of return conditioning where outcomes are random (Paster, McIlraith and Ba, 2022, "
            "arXiv 2205.15967)."
        )
    return out


def _r4_sections(results_dir: Path | None) -> list[dict[str, Any]]:
    study = ex.load_result("r4_broad", results_dir)
    if study is None:
        return [
            ld.section(
                "r4",
                "R4: Decision Transformer",
                "Built (`reco/rl/dt.py`), not run yet: `reco rl r4` writes the study this section is made from.",
                [],
            )
        ]
    base = study["variants"][0]
    log_info = study["cells"][0]["log"]
    intro = (
        "A return-conditioned sequence model (Chen et al., NeurIPS 2021) on the same sessions, the same logging "
        "policy and the same seeds as R3. A session is read as the tokens (return still to come, request, what was "
        "shown) per step; the model is trained to predict what the log showed, and at test time it is told how many "
        "clicks to get, and that number is reduced by every click it receives. Because a request here is a pool of "
        "candidates, not a fixed action set, a candidate is encoded from its features and the model scores every "
        "candidate of the pool against its output at the request token. Next to it: behaviour cloning on all "
        "sessions, on the best sessions only (the paper's %BC baseline), and the same transformer with the return "
        "token blanked. The truth is a simulator rollout; the two estimators use a second log. Fitted Q evaluation "
        "is not shown because it assumes a policy that reads only the current request. Every policy keeps 5% "
        "uniform exploration."
    )
    sections = [
        ld.section(
            "r4",
            "R4: Decision Transformer",
            intro
            + f" Log: {log_info['episodes']:,} sessions, {log_info['transitions']:,} requests.\n\n"
            + " ".join(_r4_findings(study, base)),
            [
                ld.table(
                    R4_COLUMNS,
                    _r4_table(study, base),
                    caption=(
                        f"Simulated data, base variant, {_scale(study)}. Intervals over seeds. Moved by the asked "
                        "return: total variation distance from the same model asked for the least. On rarely "
                        "logged actions: the policy's probability on candidates the logging policy showed with less "
                        "than half the uniform probability."
                    ),
                )
            ],
        )
    ]
    series = []
    for variant in study["variants"]:
        track = study["tracking"][variant]
        series.append(
            ld.series(
                VARIANTS[variant]["label"] if variant in VARIANTS else variant,
                [r["asked"]["value"] for r in track],
                [r["true"]["value"] for r in track],
                [r["true"]["ci_low"] for r in track],
                [r["true"]["ci_high"] for r in track],
            )
        )
    sections.append(
        ld.section(
            "r4_tracking",
            "R4: the return asked for against the return obtained",
            "If conditioning worked as a dial, the obtained return would follow the asked one; the line is flat "
            "where asking for more changes nothing. " + " ".join(_r4_dial(study, base, results_dir)),
            [
                ld.line(
                    "Obtained return by asked return (simulated sessions)",
                    "Clicks per session asked for",
                    "Clicks per session obtained",
                    series,
                    reference=(
                        study["summary"][base]["logging"]["true"]["value"],
                        "Logging policy (base variant)",
                    ),
                )
            ],
        )
    )
    narrow = ex.load_result("r4_narrow", results_dir)
    if narrow is not None:
        v = narrow["variants"][0]
        sections.append(
            ld.section(
                "r4_narrow",
                "R4: the same from a narrow log",
                "The logging policy here explores little (the narrow log of R3), so the log holds fewer kinds of "
                "session to imitate. " + " ".join(_r4_findings(narrow, v)),
                [
                    ld.table(
                        R4_COLUMNS,
                        _r4_table(narrow, v),
                        caption=f"Simulated data, narrow log, {_variant_label(v)}, {_scale(narrow)}. Intervals over seeds.",
                    )
                ],
            )
        )
    return sections


def build_rl(out_dir: Path | None = None, results_dir: Path | None = None) -> Path | None:
    r1 = ex.load_result("r1", results_dir)
    r3 = ex.load_result("r3_broad", results_dir)
    if r1 is None and r3 is None:
        return None
    sections: list[dict[str, Any]] = []
    bits = []
    if r1 is not None:
        sections += _r1_section(r1)
        t = r1["summary"][r1["variants"][0]]
        best = max((n for n in ex.R1_METHODS if n in t), key=lambda n: t[n]["served_k"]["value"])
        bits.append(
            f"R1: the best policy-gradient policy serves {t[best]['served_k']['value']:.4f} clicks per request against "
            f"{t['category']['served_k']['value']:.4f} for a hand-written category ranker and {t['logging']['served_k']['value']:.4f} for the logging policy ({_scale(r1)})."
        )
    r3_sections = _r3_sections(results_dir)
    sections += r3_sections
    if r3 is not None:
        t = r3["summary"][r3["variants"][0]]
        learned = [n for n in t if n not in ("logging", "uniform")]
        best = max(learned, key=lambda n: t[n]["true"]["value"])
        bits.append(
            f"R3: from a broad log the best offline policy is {_r3_label(best)} at {t[best]['true']['value']:.4f} clicks per session "
            f"against {t['logging']['true']['value']:.4f} for the logging policy ({_scale(r3)})."
        )
    from reco.rl import constrained

    constrained_study = constrained.load(results_dir)
    if constrained_study is not None and constrained_study.get("summary"):
        sections.append(
            constrained.lab_section(constrained_study, ex.load_result(constrained.CHECK_NAME, results_dir))
        )
        mix = constrained_study["summary"].get("fqe:mixture")
        if mix:
            fixed = constrained_study["summary"].get("corrected:mixture")
            bits.append(
                f"Constrained: a policy learned from the log for clicks subject to floors met every floor in the "
                f"simulator in {mix['feasible']} of {mix['n_seeds']} seeds"
                + (
                    f", and in {fixed['feasible']} of {fixed['n_seeds']} after one measured correction of the floors."
                    if fixed
                    else "."
                )
            )
    r4_sections = _r4_sections(results_dir)
    sections += r4_sections
    r4 = ex.load_result("r4_broad", results_dir)
    if r4 is not None:
        t = r4["summary"][r4["variants"][0]]
        asked = [n for n in t if "asked" in t[n] and not n.endswith("_greedy")]
        best = max(asked, key=lambda n: t[n]["true"]["value"])
        bits.append(
            f"R4: the Decision Transformer earns at most {t[best]['true']['value']:.4f} clicks per session (asked for "
            f"{t[best]['asked']['value']:.1f}) against {t['bc']['true']['value']:.4f} for behaviour cloning ({_scale(r4)})."
        )
    sections.append(
        ld.section(
            "rules",
            "How these numbers were kept honest",
            "A policy is never valued by the model that trained it: the truth is a simulator rollout, and estimates "
            "come from separately fitted models on logs the policy was not trained on. Everything is repeated over "
            "seeds and over simulator variants that each change one assumption about shoppers. The world is a model "
            "fitted on the real catalog and real histories; its behaviour is assumed. See docs/rl.md for what this "
            "did and did not buy.",
            [],
        )
    )
    return ld.write_doc("rl", "Reinforcement learning", " ".join(bits), sections, out_dir=out_dir)


BUILDERS = {"presets": build_presets, "rl": build_rl}
