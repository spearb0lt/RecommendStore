"""The Lab document `experiments` (docs/lab-documents.md), built from `reco.experiments.demo`.

SIMULATED DATA. The document always carries the "Simulated data" badge: every number in it comes
from the traffic simulator in `reco.experiments.simulate`, where the truth is known, and none from
shoppers. Results of live experiments are added by the API at read time, in their own section and
under their own warning.
"""

from __future__ import annotations

import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from reco import config
from reco.experiments import SIMULATED_LABEL
from reco.experiments.demo import AB_METHODS

KIND = "experiments"
LAB_DIR = config.ARTIFACTS / "lab"


# ------------------------------------------------------------------ block builders


def _clean(x: Any) -> Any:
    """JSON-safe: NumPy scalars to Python, NaN and infinity to None."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if hasattr(x, "item") and not isinstance(x, (str, bytes)):
        try:
            x = x.item()
        except (ValueError, AttributeError):
            return _clean(list(x))
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x


def section(id: str, title: str, text: str, blocks: list[dict[str, Any]]) -> dict[str, Any]:
    return {"id": id, "title": title, "text": text, "blocks": blocks}


def cards(items: list[tuple]) -> dict[str, Any]:
    out = []
    for label, value, *rest in items:
        card: dict[str, Any] = {"label": label, "value": value}
        if rest and rest[0]:
            card["hint"] = rest[0]
        if len(rest) > 1:
            card["tone"] = rest[1]
        out.append(card)
    return {"type": "cards", "items": out}


def table(
    columns: list[tuple[str, str, str]], rows: list[dict[str, Any]], title: str = "", caption: str = ""
):
    """`columns` are (key, label, format); numeric formats are right-aligned."""
    block: dict[str, Any] = {
        "type": "table",
        "columns": [
            {"key": k, "label": label, "format": fmt, "align": "left" if fmt == "text" else "right"}
            for k, label, fmt in columns
        ],
        "rows": rows,
    }
    if title:
        block["title"] = title
    if caption:
        block["caption"] = caption
    return block


def series(name: str, xs: list[float], ys: list[Any]) -> dict[str, Any]:
    """`ys` are numbers, or {value, ci_low, ci_high} cells, which also give the band."""
    if ys and isinstance(ys[0], dict):
        return {
            "name": name,
            "points": [[x, y["value"]] for x, y in zip(xs, ys, strict=True)],
            "band": [[x, y["ci_low"], y["ci_high"]] for x, y in zip(xs, ys, strict=True)],
        }
    return {"name": name, "points": [[x, y] for x, y in zip(xs, ys, strict=True)]}


def line(
    title: str,
    x_label: str,
    y_label: str,
    lines: list[dict[str, Any]],
    log_x: bool = False,
    reference: tuple[float, str] | None = None,
) -> dict[str, Any]:
    block: dict[str, Any] = {
        "type": "line",
        "title": title,
        "x_label": x_label,
        "y_label": y_label,
        "series": lines,
        "log_x": log_x,
    }
    if reference is not None:
        block["reference"] = {"y": reference[0], "label": reference[1]}
    return block


def note(text: str, tone: str = "info") -> dict[str, Any]:
    return {"type": "note", "tone": tone, "text": text}


def kv(rows: list[tuple[str, Any]], title: str = "") -> dict[str, Any]:
    block: dict[str, Any] = {"type": "kv", "rows": [[a, b] for a, b in rows]}
    if title:
        block["title"] = title
    return block


def code(text: str, language: str = "text") -> dict[str, Any]:
    return {"type": "code", "language": language, "text": text}


def pct(x: float | None, digits: int = 1) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


# ------------------------------------------------------------------ sections


def _aa(r: dict[str, Any]) -> dict[str, Any]:
    aa, power, cuped = r["aa"], r["power"], r["cuped"]
    fpr = aa["fpr"]
    rows = [
        {"method": AB_METHODS[m], "fpr": fpr[m], "valid": "no" if m == "naive" else "yes"} for m in AB_METHODS
    ]
    cal = aa["calibration"]
    return section(
        "aa",
        "An A/A test holds its false-positive rate",
        f"Both arms get the same experience, {aa['n_per_arm']:,} simulated visitors each, {aa['reps']:,} times over. "
        f"A valid test at alpha = {aa['alpha']} should call a difference in about {pct(aa['alpha'], 0)} of these "
        "experiments, and its p-values should be uniform. Visitors differ in how often they come and how "
        "readily they click, so the impressions of one visitor are not independent.\n\n"
        "Three analyses hold the rate: a two-sample test on clicks per visitor, the same with CUPED, and the "
        "click-through rate with its delta-method variance. The fourth treats every impression as an "
        "independent coin flip. It is the textbook mistake for a per-impression metric under per-visitor "
        f"randomisation, and it rejects {pct(fpr['naive']['value'])} of true nulls.",
        [
            table(
                [
                    ("method", "Analysis", "text"),
                    ("fpr", "False-positive rate [95% interval]", "ci"),
                    ("valid", "Valid", "text"),
                ],
                rows,
                caption=f"Share of {aa['reps']:,} A/A experiments with p < {aa['alpha']}. Intervals are Wilson intervals for the simulation error.",
            ),
            line(
                "Calibration of the p-values under A/A",
                "Nominal level",
                "Share of experiments with p at or below it",
                [series("Ideal", cal["nominal"], cal["nominal"])]
                + [series(AB_METHODS[m].split(" (")[0], cal["nominal"], cal["share"][m]) for m in AB_METHODS],
            ),
            line(
                f"Power against a planted lift, {power['n_per_arm']:,} visitors per arm",
                "Relative lift in click probability",
                "Power",
                [series(AB_METHODS[m], power["lifts"], power["power"][m]) for m in power["power"]],
                reference=(0.8, "80% power"),
            ),
            table(
                [
                    ("pre_scale", "Pre-period length (experiment = 1)", "number"),
                    ("rho", "Correlation rho", "number"),
                    ("theory", "1 - rho squared", "number"),
                    ("measured", "Measured variance ratio", "number"),
                    ("ci_width_ratio", "Interval width, CUPED / raw", "number"),
                ],
                cuped["rows"],
                title="CUPED removes the share rho squared of the variance",
                caption=f"Variance of the CUPED estimate over the variance of the raw difference of means, across "
                f"{cuped['reps']:,} A/A experiments of {cuped['n_per_arm']:,} visitors per arm. The covariate is the "
                "visitor's clicks before the experiment.",
            ),
        ],
    )


def _peeking(r: dict[str, Any]) -> dict[str, Any]:
    p = r["peeking"]
    null, alt, n = p["null"], p["alt"], p["n"]
    rows = [
        {"looks": s["looks"], "naive": s["naive"], "sequential": s["sequential"]} for s in null["schedule"]
    ]
    return section(
        "peeking",
        "Peeking: stopping at the first significant look",
        f"A conversion rate of {pct(p['p0'], 0)} is compared after every {p['per_look']:,} visitors per arm, "
        f"{p['looks']} looks in all, in {p['reps']:,} A/A experiments. The naive habit is to run an ordinary test "
        "at each look and stop the first time p < 0.05. Each look is a new chance for a false alarm, so the "
        f"false-positive rate is {pct(null['naive'][-1]['value'])} by the last look instead of {pct(p['alpha'], 0)}.\n\n"
        "The mixture sequential probability ratio test (Johari, Koomen, Pekelis and Walsh, 2017) gives a p-value "
        "that stays valid however often it is looked at, and an interval that covers the true effect at every "
        f"look at once. Stopping when it falls to {p['alpha']} or below rejects {pct(null['sequential'][-1]['value'])} "
        "of the true nulls here. The price is power: with a real effect it rejects less often than a test that "
        "waits for the planned end, but when it does reject it usually does so early.",
        [
            cards(
                [
                    (
                        "Naive, stop at first p < 0.05",
                        pct(null["naive"][-1]["value"]),
                        f"false-positive rate after {p['looks']} looks",
                        "danger",
                    ),
                    (
                        "Always-valid p-value",
                        pct(null["sequential"][-1]["value"]),
                        f"false-positive rate, same looks (nominal {pct(p['alpha'], 0)})",
                        "success",
                    ),
                    (
                        "One look at the end",
                        pct(null["fixed"]["value"]),
                        "the fixed-horizon test, for reference",
                    ),
                    (
                        "Always-valid interval",
                        pct(null["coverage"]["value"]),
                        "experiments where it held the truth at every look",
                    ),
                ]
            ),
            line(
                "False-positive rate if you stop at the first significant look (A/A)",
                "Visitors per arm so far",
                "Share of experiments stopped",
                [
                    series("Naive p-value at every look", n, null["naive"]),
                    series("Always-valid p-value (mixture SPRT)", n, null["sequential"]),
                ],
                reference=(p["alpha"], "alpha"),
            ),
            table(
                [
                    ("looks", "Looks at the data", "integer"),
                    ("naive", "Naive false-positive rate", "ci"),
                    ("sequential", "Always-valid false-positive rate", "ci"),
                ],
                rows,
                caption="The same experiments, looked at more or less often. One look is the ordinary fixed-horizon test.",
            ),
            line(
                f"With a real effect ({pct(p['p0'], 0)} against {pct(p['p0'] + p['effect'], 0)}): share of experiments that have rejected",
                "Visitors per arm so far",
                "Share rejected",
                [
                    series("Always-valid, stop when significant", n, alt["sequential"]),
                    series("Fixed-horizon test planned for exactly this size", n, alt["single_look"]),
                ],
                reference=(0.8, "80% power"),
            ),
            cards(
                [
                    (
                        "Power at the planned end",
                        pct(alt["fixed"]["value"]),
                        f"fixed-horizon test at {p['n_max']:,} per arm",
                    ),
                    (
                        "Power, always-valid",
                        pct(alt["sequential"][-1]["value"]),
                        f"within {p['n_max']:,} per arm",
                    ),
                    (
                        "Mean visitors per arm used",
                        f"{alt['mean_stop']:,.0f}",
                        "always-valid test, stopping when significant",
                    ),
                    (
                        "Median when it rejects",
                        f"{alt['median_stop_rejected']:,.0f}" if alt["median_stop_rejected"] else "n/a",
                        "visitors per arm",
                    ),
                ]
            ),
            note(
                f"The interval pays for its guarantee in width: at the last look it is {alt['ci_width_sequential'] / alt['ci_width_fixed']:.2f} "
                "times as wide as the fixed-horizon interval. The mixing standard deviation of the test was set to "
                f"{p['tau']:.4f} before any data, from the baseline rate and half the planned traffic. The guarantee "
                "is exact for normal data with known variance; for a conversion rate it rests on the normal "
                "approximation, which is why it is checked here by simulation.",
            ),
        ],
    )


def _interleaving(r: dict[str, Any]) -> dict[str, Any]:
    il = r["interleaving"]
    eff, null, grid = il["effect"], il["null"], il["grid"]
    w = il["world"]
    ratio = il["traffic_ratio"]
    worlds = [
        {
            "world": x["world"],
            "lift": x["true_lift"],
            "sd": x["sd_clicks"],
            "n_ab": x["n_ab"],
            "n_il": x["n_interleaving"],
            "ratio": x["ratio"],
        }
        for x in il["worlds"]
    ]
    null_rows = [{"n": n, "ab": null["ab"][i], "il": null["il"][i]} for i, n in enumerate(grid)]
    return section(
        "interleaving",
        "A/B test against team-draft interleaving at equal traffic",
        f"Two rankers order the same {w['m']} candidates per visitor and show {w['k']}. Ranker B sees the items' true "
        f"attractiveness through less noise than ranker A, which is worth {pct(eff['true_lift'])} more clicks. In the "
        "A/B test each visitor is assigned one ranker by a fair coin and the arms are compared on clicks per "
        "visitor. In the interleaved test every visitor sees one list drafted from both rankers (Radlinski, Kurup "
        "and Joachims, 2008), each click is credited to the ranker that picked the item, and a sign test counts "
        "which ranker more visitors preferred.\n\n"
        "Interleaving needs far fewer visitors because every visitor is their own control: how much a visitor "
        "clicks in general cancels out. It answers a narrower question, though. It says which ranker is "
        "preferred, not how much a business metric would move, and it cannot compare anything but two rankings.",
        [
            cards(
                [
                    (
                        "Visitors for 80% power, A/B",
                        f"{il['n80_ab']:,.0f}" if il["n80_ab"] else f"more than {grid[-1]:,}",
                        "both arms together",
                    ),
                    (
                        "Visitors for 80% power, interleaving",
                        f"{il['n80_interleaving']:,.0f}"
                        if il["n80_interleaving"]
                        else f"more than {grid[-1]:,}",
                        "everyone sees the interleaved list",
                    ),
                    (
                        "Traffic ratio",
                        f"{ratio:.1f}x" if ratio else "n/a",
                        "A/B visitors per interleaving visitor at 80% power",
                        "success",
                    ),
                    ("True lift of ranker B", pct(eff["true_lift"]), "expected clicks per impression"),
                ]
            ),
            line(
                "Power at equal traffic",
                "Visitors in the experiment",
                "Power",
                [
                    series("A/B test, clicks per visitor", grid, eff["ab"]),
                    series("Team-draft interleaving, sign test", grid, eff["il"]),
                ],
                log_x=True,
                reference=(0.8, "80% power"),
            ),
            table(
                [
                    ("n", "Visitors", "integer"),
                    ("ab", "A/B false-positive rate", "ci"),
                    ("il", "Interleaving false-positive rate", "ci"),
                ],
                null_rows,
                title="Two rankers of equal quality",
                caption=f"Share of {il['reps']:,} experiments that called a winner at alpha = {il['alpha']} when neither ranker is better. "
                "The sign test is exact and therefore a little conservative.",
            ),
            table(
                [
                    ("world", "Visitors' engagement", "text"),
                    ("lift", "True lift", "percent"),
                    ("sd", "SD of clicks per visitor", "number"),
                    ("n_ab", "A/B visitors for 80% power", "integer"),
                    ("n_il", "Interleaving visitors for 80% power", "integer"),
                    ("ratio", "Ratio", "number"),
                ],
                worlds,
                title="Where the advantage comes from",
                caption="Normal-approximation sample sizes from one large simulated sample per row. The more visitors "
                "differ from each other in how much they click, the more an A/B test has to average away, and the "
                "larger the advantage of a within-visitor comparison. The power curves above use the third row.",
            ),
        ],
    )


def _srm(r: dict[str, Any]) -> dict[str, Any]:
    s = r["srm"]
    b = s["bucketing"]
    grid = s["grid"]
    at_20k = grid.index(20_000) if 20_000 in grid else len(grid) - 1
    names = {"0.50": "Fair 50 / 50", "0.51": "Actual split 51 / 49", "0.52": "Actual split 52 / 48"}
    t = b["independence_table"]
    return section(
        "srm",
        "The sample-ratio alarm",
        "An experiment configured as 50 / 50 that logs 52 / 48 is broken: something assigns, drops or double-counts "
        "visitors differently in the two arms, and whatever does that can also move the metrics. The check is a "
        f"chi-square goodness-of-fit test of the exposure counts against the configured split, with an alarm at "
        f"p < {s['threshold']} (the threshold Microsoft's experimentation platform reports using). A strict threshold "
        "keeps false alarms rare on a check that is read on every look.",
        [
            cards(
                [
                    (
                        "52 / 48 caught",
                        pct(s["detect"]["0.52"][at_20k]["value"]),
                        f"at {grid[at_20k]:,} visitors",
                        "success",
                    ),
                    (
                        "False alarms on a fair split",
                        pct(s["detect"]["0.50"][at_20k]["value"], 2),
                        f"at {grid[at_20k]:,} visitors (nominal {pct(s['threshold'], 2)})",
                    ),
                    (
                        "Real bucketing, fair",
                        f"p = {b['fair']['p_value']:.2f}",
                        f"{b['fair']['observed'][0]:,} / {b['fair']['observed'][1]:,} of {b['visitors']:,} ids",
                    ),
                    (
                        "Real bucketing, with a planted bug",
                        "alarm" if b["broken"]["mismatch"] else "no alarm",
                        f"treatment share {pct(b['broken_share'])}, chi-square {b['broken']['chi2']:.0f}",
                        "danger",
                    ),
                ]
            ),
            line(
                "How often the alarm fires",
                "Visitors in the experiment",
                "Share of experiments flagged",
                [series(names[k], grid, v) for k, v in s["detect"].items()],
                log_x=True,
            ),
            table(
                [
                    ("row", "", "text"),
                    ("c", "Experiment two: control", "integer"),
                    ("t", "Experiment two: treatment", "integer"),
                ],
                [
                    {"row": "Experiment one: control", "c": t[0][0], "t": t[0][1]},
                    {"row": "Experiment one: treatment", "c": t[1][0], "t": t[1][1]},
                ],
                title="Two experiments split the same visitors independently",
                caption=f"The production hash on {b['visitors']:,} synthetic visitor ids. Chi-square test of independence: "
                f"p = {b['independence_p']:.2f}. The planted bug loses one treatment exposure in twelve.",
            ),
        ],
    )


def _position(r: dict[str, Any]) -> dict[str, Any]:
    pb = r["position_bias"]
    pos = list(range(1, pb["k"] + 1))
    est = [
        {"value": v, "ci_low": lo, "ci_high": hi}
        for v, lo, hi in zip(pb["estimate"], pb["ci_low"], pb["ci_high"], strict=True)
    ]
    rows = [
        {
            "position": k,
            "truth": pb["truth"][k - 1],
            "estimate": est[k - 1],
            "naive": pb["naive"][k - 1],
            "relevance": pb["relevance"][k - 1],
            "weight": pb["weights"][k - 1],
            "true_weight": pb["true_weights"][k - 1],
        }
        for k in pos
    ]
    return section(
        "position_bias",
        "Position bias: the examination curve from swap interventions",
        "Shoppers click what they look at, and they look at the first tiles most. Click rates by position cannot "
        "show how steep that is, because the ranker puts the better items first: the first tile is clicked more "
        "both because it is first and because it is better. The intervention separates the two. On a tenth of "
        "the impressions one adjacent pair of positions is drawn and, with probability one half, its two items "
        "trade places. Within those impressions the same items appear at both positions equally often, so the "
        "ratio of click rates is the ratio of examination probabilities (Joachims, Swaminathan and Schnabel, "
        "2017; the adjacent-pair design is Wang et al., 2018).\n\n"
        f"Here the true curve is 1 / position. The estimate from {pb['designated']:,} designated impressions out of "
        f"{pb['impressions']:,} is within {pb['max_abs_error']:.3f} of it at every position; the click rate by position is "
        f"off by up to {pb['naive_max_abs_error']:.3f} and would overweight clicks low in the list.",
        [
            line(
                "Examination probability relative to position 1",
                "Position",
                "Relative examination",
                [
                    series("Truth", pos, pb["truth"]),
                    series("Swap-intervention estimate", pos, est),
                    series("Click rate by position (confounded)", pos, pb["naive"]),
                ],
            ),
            table(
                [
                    ("position", "Position", "integer"),
                    ("truth", "True examination", "number"),
                    ("estimate", "Estimate [95% interval]", "ci"),
                    ("naive", "Click rate by position", "number"),
                    ("relevance", "Mean attractiveness there", "number"),
                    ("true_weight", "True weight", "number"),
                    ("weight", "Estimated weight", "number"),
                ],
                rows,
                caption=f"The interval covers the truth at {pb['covered']} of {pb['k']} positions (position 1 is 1 by definition). "
                "Weights are the inverse of the relative examination; a click at position k counts that many times in "
                "position-debiased training and evaluation.",
            ),
            note(
                "On the live store the swap runs on recommendation rails only, never on bundles, listings or search, "
                "and never changes what the logged propensities mean: each item keeps the propensity it was drawn "
                "with, and the swap decision is logged with its own probability.",
            ),
        ],
    )


def _position_model(r: dict[str, Any]) -> dict[str, Any]:
    pm = r["position_model"]
    by_key = {lg["key"]: lg for lg in pm["logging"]}
    store, greedy = by_key["store"], by_key["greedy"]
    pos = list(range(1, pm["k"] + 1))
    rows = [
        {
            "logging": lg["label"],
            "naive": lg["max_abs_error"]["naive"],
            "by_item": lg["max_abs_error"]["by_item"],
            "by_features": lg["max_abs_error"]["by_features"],
            "swap": lg["max_abs_error"]["swap"],
            "rounds": lg["rounds_used"],
            "gap": lg["relevance_gap"],
        }
        for lg in pm["logging"]
    ]
    part = store["quality_only"]
    return section(
        "position_model",
        "Position bias: the same curve learned from ordinary clicks",
        "The swap costs a little relevance on the impressions it touches. The curve can also be fitted to the "
        "impressions nothing touched, by expectation-maximisation on the same click model (Wang, Golbandi, "
        "Bendersky, Metzler and Najork, 2018): a click means examined and relevant; a non-click splits its blame "
        "between the position and the item in proportion to the current estimates, and the estimates are updated "
        "from those shares. What the relevance is allowed to depend on decides whether this works. With one "
        "number per item it does not here, because this ranker personalises: it shows an item higher to the "
        "shoppers who like it more, so within one item the higher impressions are also the more relevant ones. "
        "With the relevance a boosted-tree function of the features the ranker ranked by (their regression-based "
        "EM), position tells nothing more about relevance once the features are known, and the fit is right.\n\n"
        f"Three ways of filling the slate from the same ranker, {pm['impressions']:,} impressions each, true curve "
        f"1 / position. Under the store's exploration rule the regression-based fit is within "
        f"{store['max_abs_error']['by_features']:.3f} of the truth at every position; one relevance per item is off by "
        f"{store['max_abs_error']['by_item']:.3f}, little better than the click rate by position "
        f"({store['max_abs_error']['naive']:.3f}).",
        [
            line(
                "Examination relative to position 1, under the store's exploration rule",
                "Position",
                "Relative examination",
                [
                    series("Truth", pos, store["truth"]),
                    series(
                        "Regression-based EM on the ranker's features", pos, store["curves"]["by_features"]
                    ),
                    series("EM with one relevance per item", pos, store["curves"]["by_item"]),
                    series("Click rate by position", pos, store["curves"]["naive"]),
                ],
            ),
            table(
                [
                    ("logging", "How the slate is filled", "text"),
                    ("naive", "Click rate by position", "number"),
                    ("by_item", "EM, one relevance per item", "number"),
                    ("by_features", "Regression-based EM", "number"),
                    ("swap", "Swap intervention", "number"),
                    ("rounds", "EM rounds", "integer"),
                    ("gap", "Relevance gap", "number"),
                ],
                rows,
                title="Largest gap to the true curve over the eight positions",
                caption="The three learned columns use the nine tenths of the impressions that were not designated; the "
                "swap column uses the designated tenth, so it is unbiased but noisier at this size. Relevance gap: "
                "the impressions are cut into tenths by the relevance the regression gives them, and this is the "
                "largest difference between the mean learned and the mean true relevance of a tenth.",
            ),
            note(
                f"The condition is the features, not the exploration. With the taste the ranker saw withheld from the "
                f"regression (item quality only), the same fit under the store's rule is off by {part['max_abs_error']:.3f}, "
                f"like the per-item one. With both features it is right even with no exploration at all "
                f"({greedy['max_abs_error']['by_features']:.3f}), because other candidates move an item up and down the "
                "list. The store logs with every impression the pool its slate was drawn from and each candidate's "
                "score, and an item's position depends on the item through nothing else, so those can be the "
                "features. A log without them would need the swap.",
            ),
            note(
                "Not run on the live log: it has too few impressions for either method, and nothing on this page is "
                "measured on shoppers. The swap stays the reference because its answer does not depend on having "
                "the right features.",
                "neutral",
            ),
        ],
    )


def _method(r: dict[str, Any]) -> dict[str, Any]:
    ss = r["sample_size"]
    return section(
        "method",
        "Why simulated, and how to reproduce it",
        f"Detecting a click-through change from {pct(ss['baseline'], 1)} to {pct(ss['target'], 1)} at 80% power takes about "
        f"{ss['per_arm']:,} visitors per arm ({ss['rule_of_thumb']:,} by the 16 p (1 - p) / delta squared rule of thumb). "
        "A portfolio store will not see that traffic, so the framework is shown on simulated traffic where the true "
        "effect is known and every claim can be checked. The same code analyses the live experiments; their "
        "results are illustrative only.",
        [
            kv(
                [
                    ("Seed", str(r["seed"])),
                    ("Significance level", str(r["alpha"])),
                    ("A/A experiments", f"{r['aa']['reps']:,} of {r['aa']['n_per_arm']:,} visitors per arm"),
                    (
                        "Peeking experiments",
                        f"{r['peeking']['reps']:,} of {r['peeking']['n_max']:,} visitors per arm, {r['peeking']['looks']} looks",
                    ),
                    ("Interleaving experiments", f"{r['interleaving']['reps']:,} per traffic level"),
                    ("Sample-ratio experiments", f"{r['srm']['reps']:,} per traffic level and split"),
                    ("Position-bias impressions", f"{r['position_bias']['impressions']:,}"),
                    (
                        "Learned position model",
                        f"{r['position_model']['impressions']:,} impressions per way of filling the slate, "
                        f"up to {r['position_model']['rounds']} EM rounds",
                    ),
                    ("Run time", f"{sum(r['seconds'].values()):.0f} s"),
                ],
                title="This run",
            ),
            code(
                "uv run reco experiments demo        # rewrites this page; the same seed gives the same numbers",
                "bash",
            ),
            note("Formulas, sources and limits are in docs/experiments.md.", "neutral"),
        ],
    )


def build_document(r: dict[str, Any]) -> dict[str, Any]:
    """The whole Lab document from the output of `demo.run_demo`."""
    aa, pk, il, srm, pb = r["aa"], r["peeking"], r["interleaving"], r["srm"], r["position_bias"]
    learned = next(lg for lg in r["position_model"]["logging"] if lg["key"] == "store")
    at_20k = srm["grid"].index(20_000) if 20_000 in srm["grid"] else len(srm["grid"]) - 1
    ratio = il["traffic_ratio"]
    summary = (
        f"On simulated traffic with known truth: an A/A test rejects {pct(aa['fpr']['delta']['value'])} of the time at "
        f"alpha = {aa['alpha']}; stopping at the first significant look raises that to {pct(pk['null']['naive'][-1]['value'])} "
        f"while the always-valid test stays at {pct(pk['null']['sequential'][-1]['value'])}; team-draft interleaving reaches "
        f"80% power with {f'{ratio:.1f} times' if ratio else 'far'} fewer visitors than an A/B test; a 52 / 48 split is "
        f"flagged {pct(srm['detect']['0.52'][at_20k]['value'])} of the time at {srm['grid'][at_20k]:,} visitors; swap "
        f"interventions recover the examination curve to within {pb['max_abs_error']:.3f}; and a position model fitted "
        f"to untouched impressions recovers it to within {learned['max_abs_error']['by_features']:.3f} when its relevance "
        "reads the ranker's own features."
    )
    overview = section(
        "overview",
        "What the demonstrations show",
        "Each tile is one claim of the experimentation platform, checked against simulated traffic where the "
        "answer is known. The sections below give the experiment behind each number.",
        [
            cards(
                [
                    (
                        "A/A false-positive rate",
                        pct(aa["fpr"]["delta"]["value"]),
                        f"click-through rate, delta method (nominal {pct(aa['alpha'], 0)})",
                        "success",
                    ),
                    (
                        "Impressions treated as independent",
                        pct(aa["fpr"]["naive"]["value"]),
                        "false-positive rate of the naive test",
                        "danger",
                    ),
                    (
                        "Peeking, naive",
                        pct(pk["null"]["naive"][-1]["value"]),
                        f"false-positive rate after {pk['looks']} looks",
                        "danger",
                    ),
                    (
                        "Peeking, always-valid",
                        pct(pk["null"]["sequential"][-1]["value"]),
                        "false-positive rate, same looks",
                        "success",
                    ),
                    (
                        "Interleaving against A/B",
                        f"{ratio:.1f}x" if ratio else "n/a",
                        "fewer visitors for 80% power",
                        "success",
                    ),
                    (
                        "52 / 48 split flagged",
                        pct(srm["detect"]["0.52"][at_20k]["value"]),
                        f"at {srm['grid'][at_20k]:,} visitors",
                        "success",
                    ),
                    (
                        "Examination curve error",
                        f"{pb['max_abs_error']:.3f}",
                        f"largest gap to the truth ({pb['naive_max_abs_error']:.3f} for click rates)",
                    ),
                    (
                        "Curve learned without swaps",
                        f"{learned['max_abs_error']['by_features']:.3f}",
                        f"regression-based EM ({learned['max_abs_error']['by_item']:.3f} with one relevance per item)",
                    ),
                ]
            ),
            note(
                "Simulated data. Every number on this page comes from a traffic simulator, not from shoppers. "
                "Live experiments, when any are running, are listed in their own section and are illustrative only.",
                "warning",
            ),
        ],
    )
    sections = [
        overview, _aa(r), _peeking(r), _interleaving(r), _srm(r), _position(r), _position_model(r), _method(r),
    ]  # fmt: skip
    return {
        "kind": KIND,
        "generated_at": datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "data": {
            "title": "Experimentation",
            "summary": summary,
            "badges": [
                {"label": SIMULATED_LABEL, "tone": "warning"},
                {"label": f"Seed {r['seed']}", "tone": "neutral"},
            ],
            "sections": sections,
        },
    }


def write_document(doc: dict[str, Any], out_dir: Path | None = None) -> Path:
    """Write <out_dir>/experiments.json (artifacts/lab by default). Refuses a document without the
    simulated-data badge, so a simulated number cannot reach the Lab unlabelled."""
    badges = doc.get("data", {}).get("badges", [])
    if not any(b.get("label") == SIMULATED_LABEL for b in badges):
        raise ValueError('the experiments document must carry the "Simulated data" badge')
    out_dir = Path(out_dir or LAB_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{KIND}.json"
    path.write_text(json.dumps(_clean(doc), indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    return path
