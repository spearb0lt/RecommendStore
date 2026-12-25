"""Write the Lab's off-policy evaluation page (artifacts/lab/ope.json).

The page answers one question with numbers: when a policy's value is estimated from another policy's
log, how close is the estimate to the truth? The truth is known only in the simulator, so the main
sections are SIMULATED DATA; the last section runs the same estimators on real logs (the Open Bandit
Dataset sample), where the truth is the click rate the evaluated policy actually obtained.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from scipy.stats import binomtest

from reco.ope import experiments as ex
from reco.ope import obd_experiment
from reco.ope.propensity import marginal_method
from reco.sim import labdoc as ld
from reco.sim.world import World

LABELS = {
    "logged_mean": "Logged mean (no correction)",
    "dm": "Direct method",
    "ips": "IPS",
    "snips": "SNIPS",
    "clipped_ips": "Clipped IPS",
    "dr": "Doubly robust",
    "switch_dr": "Switch-DR",
    "mips": "MIPS (category embedding)",
    "replay": "Replay",
    "slate_ips": "Slate IPS",
    "slate_ips_sn": "Slate IPS, self-normalised",
    "slate_iips": "Independent IPS",
    "slate_pbm": "Position-based IPS",
    "slate_rips": "Reward-interaction IPS",
    "slate_rips_sn": "Reward-interaction IPS, self-normalised",
    "slate_cascade_dr": "Cascade-DR",
}


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _curve_block(result: dict[str, Any], names: list[str], title: str) -> dict[str, Any]:
    sizes = result["sizes"]
    return ld.line(
        title,
        "Logged requests",
        "Estimated value (clicks per request)",
        [
            ld.series(
                LABELS[name],
                sizes,
                [r["mean"] for r in result["estimators"][name]],
                [r["lo"] for r in result["estimators"][name]],
                [r["hi"] for r in result["estimators"][name]],
            )
            for name in names
        ],
        log_x=True,
        reference=(result["truth"], "True value"),
    )


def _summary_table(result: dict[str, Any], title: str) -> dict[str, Any]:
    rows = []
    for name, by_n in result["estimators"].items():
        r = by_n[-1]
        rows.append(
            {
                "estimator": LABELS[name],
                "estimate": ld.ci(r["mean"], r["lo"], r["hi"]),
                "bias": r["rel_bias"],
                "z": r["bias_z"],
                "rmse": r["rmse"],
                "coverage": r["coverage"],
                "ess": r["ess"],
            }
        )
    return ld.table(
        [
            ("estimator", "Estimator", "text"),
            ("estimate", "Mean estimate [2.5%, 97.5% of logs]", "ci"),
            ("bias", "Bias", "percent"),
            ("z", "Bias in standard errors", "number"),
            ("rmse", "RMSE", "number"),
            ("coverage", "Coverage of the 95% interval", "percent"),
            ("ess", "Effective sample size", "integer"),
        ],
        rows,
        title,
        f"{result['n_reps']} independent logs of {result['sizes'][-1]:,} requests. True value {result['truth']:.4f} "
        f"(Monte Carlo standard error {result['truth_se']:.4f}); the logging policy's own value is {result['logging_value']:.4f}. "
        "Bias in standard errors beyond about 3 means the bias is real, not noise.",
    )


def _detected(r: dict[str, float]) -> bool:
    return abs(r["bias_z"]) > 3.0


def build(
    world: World,
    out_dir: Path | None = None,
    seed: int = 0,
    n_reps: int = 30,
    failure_reps: int = 20,
    sizes: tuple[int, ...] = (500, 1000, 2000, 5000, 10_000, 20_000, 50_000),
    include_obd: bool = True,
    truth_n: int = 1_000_000,
) -> Path:
    bench = ex.Bench(truth_n=truth_n)
    log("ope report: slate recovery curves")
    slate = ex.recovery_curves(world, bench=bench, sizes=sizes, n_reps=n_reps, seed=seed)
    log("ope report: one-item recovery curves")
    single = ex.recovery_curves(
        world, bench=ex.Bench(k=1, truth_n=truth_n), sizes=sizes, n_reps=n_reps, seed=seed
    )
    log("ope report: failure cases")
    fails = ex.failure_cases(
        world,
        bench=bench,
        n=min(20_000, sizes[-1]),
        n_reps=failure_reps,
        seed=seed,
        truth_n=min(400_000, truth_n),
    )
    log("ope report: weights under serving settings")
    weights = ex.serving_weights(world, n=min(20_000, sizes[-1]), seed=seed)
    obd = (
        obd_experiment.run(seed=seed)
        if include_obd
        else {"status": "not run", "reason": "skipped", "campaigns": []}
    )
    log(f"ope report: OBD {obd['status']}")

    big = {name: rows[-1] for name, rows in slate["estimators"].items()}
    big1 = {name: rows[-1] for name, rows in single["estimators"].items()}
    base_ok = [
        n
        for n in ("slate_iips", "slate_pbm", "slate_rips", "slate_cascade_dr", "slate_ips")
        if not _detected(big[n])
    ]
    case_names = list(fails["cases"])
    est_names = list(next(iter(fails["cases"].values()))["estimators"])
    fail_rows = []
    for name in est_names:
        row: dict[str, Any] = {"estimator": LABELS[name]}
        for case in case_names:
            r = fails["cases"][case]["estimators"][name]
            mark = " *" if _detected(r) else ""
            row[case] = f"{100 * r['rel_bias']:+.1f}%{mark}"
        fail_rows.append(row)
    wrong = fails["cases"]["wrong_propensity"]["estimators"]
    detected = {
        case: [
            LABELS[n]
            for n in est_names
            if _detected(fails["cases"][case]["estimators"][n]) and n != "logged_mean"
        ]
        for case in case_names
    }

    sections = [
        ld.section(
            "validation",
            "Do the estimators recover the truth?",
            f"A logging policy (popularity, {bench.logging.describe()}) serves slates of {bench.k} from pools of "
            f"{bench.n_candidates}. The target policy ranks by popularity inside the shopper's categories "
            f"({bench.target.describe()}). Each estimator sees only the log. The band is where 95% of {n_reps} independent "
            "logs put the estimate; the reference line is the target's true value. The base world has position-based "
            "clicks, so every slate estimator's assumption holds here. The logging policy explores far more than the "
            "storefront does; the section on serving settings shows why that matters.",
            [
                ld.cards(
                    [
                        (
                            "True value of the target",
                            round(slate["truth"], 4),
                            f"Monte Carlo SE {slate['truth_se']:.4f}",
                        ),
                        (
                            "Value of the logging policy",
                            round(slate["logging_value"], 4),
                            "what the uncorrected log mean estimates",
                        ),
                        ("Largest log", f"{sizes[-1]:,} requests", f"{n_reps} independent logs per size"),
                        (
                            "Estimators without detectable bias",
                            f"{len(base_ok)} of 5",
                            "unbiased in theory: slate, independent, position-based, reward-interaction IPS and Cascade-DR",
                        ),
                    ]
                ),
                _curve_block(
                    slate,
                    ["slate_iips", "slate_pbm", "dm"],
                    "Position-marginal estimators and the direct method",
                ),
                _curve_block(
                    slate,
                    ["slate_rips", "slate_cascade_dr", "slate_ips"],
                    "Estimators built on the logged conditional propensities",
                ),
                _summary_table(slate, f"Slates of {bench.k}, at the largest log size"),
                ld.note(
                    f"At {sizes[-1]:,} requests slate IPS keeps an effective sample of {big['slate_ips']['ess']:.0f}: its weight is a "
                    f"product of one ratio per position. Its nominal 95% interval covered the truth in {big['slate_ips']['coverage']:.0%} "
                    f"of the logs. The direct method's interval covered the truth in {big['dm']['coverage']:.0%} of the logs; that "
                    "interval treats the fitted reward model as exact, so it measures sampling noise only.",
                    "warning",
                ),
            ],
        ),
        ld.section(
            "single",
            "One item per request",
            "The same two policies choosing a single item, where the classic estimators apply directly. "
            "MIPS uses the item's level-1 category as its embedding; an item affects clicks beyond its category, "
            "so MIPS trades a bias for a lower variance here.",
            [
                _curve_block(single, ["ips", "snips", "dr"], "IPS, SNIPS and doubly robust"),
                _curve_block(
                    single,
                    ["clipped_ips", "switch_dr", "mips", "dm"],
                    "Clipped IPS, Switch-DR, MIPS and the direct method",
                ),
                _summary_table(single, "One item per request, at the largest log size"),
            ],
        ),
        ld.section(
            "failures",
            "Where they fail",
            f"One assumption is broken at a time. Each cell is the estimator's bias as a share of the true value, over "
            f"{fails['n_reps']} logs of {fails['n']:,} requests; a star marks a bias beyond 3 standard errors.",
            [
                ld.table(
                    [("estimator", "Estimator", "text")]
                    + [(c, fails["cases"][c]["label"], "text") for c in case_names],
                    fail_rows,
                    "Relative bias by broken assumption",
                ),
                ld.bar(
                    "Relative bias (percent of the true value)",
                    "Bias (%)",
                    [fails["cases"][c]["label"] for c in case_names],
                    [
                        {
                            "name": LABELS[name],
                            "values": [
                                100 * fails["cases"][c]["estimators"][name]["rel_bias"] for c in case_names
                            ],
                        }
                        for name in (
                            "slate_ips_sn",
                            "slate_iips",
                            "slate_pbm",
                            "slate_rips",
                            "slate_cascade_dr",
                            "dm",
                        )
                    ],
                ),
                ld.kv(
                    [
                        (
                            fails["cases"][c]["label"],
                            fails["cases"][c]["what"]
                            + (
                                " Detected bias: " + ", ".join(detected[c]) + "."
                                if detected[c]
                                else " No bias detected at this sample size."
                            )
                            + (
                                f" {100 * fails['cases'][c]['unsupported_mass']:.0f}% of the target's first-position probability is on items the logging policy could not show."
                                if fails["cases"][c]["unsupported_mass"] > 0
                                else ""
                            ),
                        )
                        for c in case_names
                    ],
                    "What each case breaks, and what the runs show",
                ),
                ld.note(
                    "Theory, for reading the table: independent and position-based IPS need a position's clicks to depend only "
                    "on the item there; reward-interaction IPS and Cascade-DR allow dependence on the positions above; only "
                    "slate IPS allows any dependence. No estimator is protected against missing support or a world that "
                    "changed after logging. Self-normalised estimators divide by the sum of the weights, which cancels a "
                    f"common factor of propensity error: under reconstructed propensities reward-interaction IPS is off by "
                    f"{100 * wrong['slate_rips']['rel_bias']:+.1f}% and its self-normalised form by {100 * wrong['slate_rips_sn']['rel_bias']:+.1f}%, "
                    f"with a mean weight of {wrong['slate_rips']['mean_weight']:.2f} where 1 is expected.",
                ),
            ],
        ),
        ld.section(
            "serving",
            "What the storefront's exploration settings do to the weights",
            "The same two rankers, with the exploration settings changed. The effective sample size says how many of the "
            f"{weights[0]['n']:,} logged requests still count after importance weighting.",
            [
                ld.table(
                    [
                        ("label", "Setting", "text"),
                        ("k", "Slots", "integer"),
                        ("pool", "Pool", "integer"),
                        ("logging", "Logging exploration", "text"),
                        ("ess_first_position", "ESS, first position", "integer"),
                        ("ess_whole_slate", "ESS, whole slate", "integer"),
                        ("mean_weight_whole_slate", "Mean slate weight (should be 1)", "number"),
                    ],
                    weights,
                ),
                ld.note(
                    f"With the serving defaults and a rail of {weights[-1]['k']} from a pool of {weights[-1]['pool']}, "
                    f"{weights[-1]['ess_whole_slate']:.0f} of {weights[-1]['n']:,} requests carry the whole-slate estimate, and the "
                    f"mean weight is {weights[-1]['mean_weight_whole_slate']:.2g} instead of 1: the log almost never contains a "
                    "slate the other ranker would show. Comparing two different rankers from serving logs therefore needs "
                    "either position-marginal estimators with their independence assumption, more exploration on some "
                    "traffic, or randomising which policy serves a request, which is what the policy-selection bandit logs.",
                    "warning",
                ),
            ],
        ),
    ]

    badges = []
    if obd["status"] == "ran":
        badges.append({"label": "Real logs: Open Bandit Dataset sample", "tone": "info"})
        rows = []
        for c in obd["campaigns"]:
            for r in c["estimates"]:
                if r["truth"] is None:
                    continue
                rows.append(
                    {
                        "campaign": c["campaign"],
                        "policy": r["policy"],
                        "log": r["log"],
                        "estimator": LABELS.get(r["estimator"], r["estimator"]),
                        "estimate": ld.ci(100 * r["value"], 100 * r["ci_low"], 100 * r["ci_high"]),
                        "truth": 100 * r["truth"],
                        "ess": r["ess"],
                        "max_weight": r["max_weight"],
                    }
                )
        new_rows = []
        for c in obd["campaigns"]:
            new_rows.extend(
                {
                    "campaign": c["campaign"],
                    "policy": r["policy"],
                    "estimator": LABELS.get(r["estimator"], r["estimator"]),
                    "estimate": ld.ci(100 * r["value"], 100 * r["ci_low"], 100 * r["ci_high"]),
                    "ess": r["ess"],
                }
                for r in c["estimates"]
                if r["truth"] is None and r["estimator"] in ("snips", "dr")
            )
            rep = c["bernoulli_ts_replay"]
            if rep["matched"]:
                # exact binomial interval on the matched events (a normal interval collapses at zero clicks)
                exact = binomtest(round(rep["clicks"]), int(rep["matched"])).proportion_ci(
                    0.95, method="exact"
                )
                new_rows.append(
                    {
                        "campaign": c["campaign"],
                        "policy": "Bernoulli Thompson sampling learned online (B1)",
                        "estimator": f"Replay ({rep['matched']} of {rep['events']:,} events matched; "
                        f"clicks among them: {rep['clicks']:.0f})",
                        "estimate": ld.ci(100 * rep["value"], 100 * exact.low, 100 * exact.high),
                        "ess": rep["matched"],
                    }
                )
        reverse = [
            (r, c["campaign"])
            for c in obd["campaigns"]
            for r in c["estimates"]
            if r["policy"].startswith("Uniform random") and r["estimator"] == "ips"
        ]
        heavy, heavy_campaign = max(reverse, key=lambda rc: rc[0]["max_weight"])
        clicks = ", ".join(
            f"{c['campaign']}: {c['clicks_random']} and {c['clicks_bts']}" for c in obd["campaigns"]
        )
        sections.append(
            ld.section(
                "obd",
                "Real logs: Open Bandit Dataset",
                "Not simulated. ZOZO logged a week of recommendations under a uniformly random policy and under Bernoulli "
                "Thompson sampling. Each policy's value is estimated from the other policy's log and compared with the click "
                "rate that policy actually obtained. Only the official 10,000-row sample of each log is used; click counts "
                f"(random log and Thompson log) are {clicks}. With so few clicks every interval is wide and no ranking of "
                "policies should be read from this table.",
                [
                    ld.table(
                        [
                            ("campaign", "Campaign", "text"),
                            ("policy", "Policy evaluated", "text"),
                            ("log", "Log used", "text"),
                            ("estimator", "Estimator", "text"),
                            ("estimate", "Estimated click rate (%)", "ci"),
                            ("truth", "Click rate it obtained (%)", "number"),
                            ("ess", "Effective sample size", "integer"),
                            ("max_weight", "Largest weight", "number"),
                        ],
                        rows,
                        "Estimate against the on-policy click rate",
                        "Intervals are percentile bootstraps (500 resamples). The Thompson policy changed during the week, so "
                        "its target distribution is the week's action frequencies per position.",
                    ),
                    ld.table(
                        [
                            ("campaign", "Campaign", "text"),
                            ("policy", "Policy", "text"),
                            ("estimator", "Estimator", "text"),
                            ("estimate", "Estimated click rate (%)", "ci"),
                            ("ess", "Effective sample size", "integer"),
                        ],
                        new_rows,
                        "New policies on the random log (no ground truth available)",
                        "Rankers and the linear model are fitted on the first half of the week and evaluated on the second half. "
                        "The replay row has an exact binomial interval that treats the matched events as independent.",
                    ),
                    ld.note(
                        "The random policy evaluated from the Thompson log is the serving problem on real data. Thompson sampling "
                        f"had nearly stopped showing some items, so the largest importance weight is {heavy['max_weight']:,.0f} and the "
                        f"effective sample size of IPS is {heavy['ess']:.0f} of {heavy['n']:,} rows ({heavy_campaign} campaign).",
                    ),
                ],
            )
        )
    else:
        sections.append(
            ld.section(
                "obd",
                "Real logs: Open Bandit Dataset",
                f"Not run: {obd.get('reason', 'no data')}.",
                [
                    ld.note(
                        "Fetch the sample with `reco ope obd --download` and rebuild this page.", "neutral"
                    )
                ],
            )
        )

    from reco.ope import catalog_scale

    at_scale = catalog_scale.load()
    if at_scale is not None and at_scale.get("n_items") == world.n_items:
        sections.append(catalog_scale.lab_section(at_scale))

    sections.append(
        ld.section(
            "method",
            "How this was computed",
            "",
            [
                ld.kv(
                    [
                        (
                            "Propensities",
                            "Logged at decision time, per position, conditional on the positions above; the simulator's vectorised sampler is audited against reco.explore.sampler on every log.",
                        ),
                        (
                            "Position marginals",
                            "Needed by independent and position-based IPS; computed "
                            + (
                                "exactly"
                                if marginal_method(bench.n_candidates, bench.k, bench.logging) == "exact"
                                else "by Monte Carlo"
                            )
                            + f" from the sampler's distribution for a pool of {bench.n_candidates} and {bench.k} slots.",
                        ),
                        (
                            "Reward models",
                            "Ridge or logistic regression on eight observable features, cross-fitted on two folds. Deliberately simple.",
                        ),
                        (
                            "True value",
                            f"{bench.truth_n:,} simulated requests; the expected clicks of each sampled slate are computed exactly from the behaviour model.",
                        ),
                        (
                            "Intervals in the tables",
                            "Normal approximation from each estimator's influence function; the bands in the charts are the empirical spread over independent logs.",
                        ),
                        (
                            "Not implemented",
                            "The pseudo-inverse estimator (not in the plan). MIPS is implemented for categorical embeddings only, "
                            "and with the embedding a known function of the item, so its weights are computed, not estimated.",
                        ),
                    ]
                )
            ],
        )
    )

    best = min(
        ("slate_iips", "slate_pbm", "slate_rips", "slate_cascade_dr", "slate_ips"),
        key=lambda n: big[n]["rmse"],
    )
    summary = (
        f"In the simulator's base world the target policy is worth {slate['truth']:.3f} clicks per slate and the uncorrected "
        f"log says {big['logged_mean']['mean']:.3f}. With {sizes[-1]:,} logged requests the most accurate slate estimator "
        f"is {LABELS[best]} (RMSE {big[best]['rmse']:.4f}); slate IPS has RMSE {big['slate_ips']['rmse']:.4f} on an effective "
        f"sample of {big['slate_ips']['ess']:.0f}. For one item per request, doubly robust has RMSE {big1['dr']['rmse']:.4f} against "
        f"{big1['ips']['rmse']:.4f} for IPS. Each estimator fails where its assumption is broken, and under the storefront's "
        "exploration settings whole-slate weights collapse."
    )
    return ld.write_doc("ope", "Off-policy evaluation", summary, sections, badges=badges, out_dir=out_dir)
