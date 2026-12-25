"""Write the Lab's bandits page (artifacts/lab/bandits.json). SIMULATED DATA.

Regret curves for B1 to B5 of PLAN.md section 8.2, each over several seeds with a 95% band.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from reco import config
from reco.bandits import experiments as ex
from reco.bandits import live
from reco.sim import labdoc as ld
from reco.sim.variants import base_behavior
from reco.sim.world import World


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def _regret_block(
    result: dict[str, Any], title: str, y_label: str = "Cumulative regret (clicks)"
) -> dict[str, Any]:
    return ld.line(
        title,
        "Requests",
        y_label,
        [ld.series(name, result["t"], c["mean"], c["lo"], c["hi"]) for name, c in result["curves"].items()],
    )


def _final_table(result: dict[str, Any], extra: list[tuple[str, str, str]] | None = None) -> dict[str, Any]:
    rows = [
        {
            "algorithm": name,
            "regret": ld.ci(f["regret"], f["regret_lo"], f["regret_hi"]),
            "late": f["per_request_last_half"],
            **{key: f.get(key) for key, _, _ in extra or []},
        }
        for name, f in result["final"].items()
    ]
    return ld.table(
        [
            ("algorithm", "Algorithm", "text"),
            ("regret", "Cumulative regret", "ci"),
            ("late", "Regret per request, second half", "number"),
            *(extra or []),
        ],
        rows,
        caption=f"{result['requests']:,} requests, {result['n_seeds']} seeds, decisions in batches of {result['batch']}. "
        "Intervals are the mean over seeds plus and minus 1.96 standard errors.",
    )


def zoo_arms(world: World, k: int) -> dict[str, Any]:
    """Arms for the policy-selection bandit: fitted models when their artifacts match the catalog."""
    from reco.sim.report import zoo_policies

    arms = ex.default_arms(world, k)
    if (config.ARTIFACTS / "models").is_dir():
        arms.update(zoo_policies(world, k, ("itemknn", "rp3beta", "ease")))
    return arms


def build(
    world: World,
    out_dir: Path | None = None,
    seed: int = 0,
    n_seeds: int = 10,
    scale: float = 1.0,
    use_models: bool = True,
) -> Path:
    def r(x: int) -> int:
        return max(int(x * scale), 10)

    log("bandits report: B1")
    b1 = ex.arm_regret(world, rounds=r(400), n_seeds=n_seeds, seed=seed)
    log("bandits report: B2 and B3")
    b2 = ex.contextual_regret(world, rounds=r(150), n_seeds=n_seeds, seed=seed)
    log("bandits report: B4")
    arms = zoo_arms(world, 5) if use_models else ex.default_arms(world, 5)
    value_n = max(int(100_000 * min(scale, 1.0)), 10_000)
    b4 = ex.policy_selection_regret(
        world, arms, rounds=r(150), n_seeds=max(n_seeds // 2, 2), seed=seed, value_n=value_n
    )
    base = base_behavior(world)
    shift = {"cat_scale": -4.0, "pref_scale": 0.0, "intercept": base.intercept + 3.5}
    b4s = ex.policy_selection_regret(
        world,
        ex.default_arms(world, 5),
        rounds=r(300),
        n_seeds=n_seeds,
        seed=seed,
        shift=shift,
        value_n=value_n,
    )
    log("bandits report: B5")
    b5 = ex.bundle_regret(world, rounds=r(400), n_seeds=n_seeds, seed=seed)

    ts, uni = b4["final"]["Thompson sampling"], b4["final"]["uniform split"]
    best_arm = max(b4["arm_values"][0], key=b4["arm_values"][0].get)
    disc_name = next(n for n in b4s["final"] if n.startswith("discounted"))
    v0, v1 = b4s["arm_values"]
    best0, best1 = max(v0, key=v0.get), max(v1, key=v1.get)
    lv = b5["levels"]
    bandit_rev = b5["final"]["thompson"]
    fixed = {name: f for name, f in b5["final"].items() if name.startswith("fixed")}
    best_fixed = max(fixed, key=lambda n: fixed[n]["revenue_per_impression"])
    lin_best = min((n for n in b2["final"] if "B2" in n), key=lambda n: b2["final"][n]["regret"])
    neural = next(n for n in b2["final"] if "B3" in n)
    state = live.new_state(["for_you", "rp3beta", "popular"])
    example = live.choose(state, u=0.42)

    sections = [
        ld.section(
            "b4",
            "B4: which policy serves the request",
            f"The arms are whole recommender policies ({', '.join(b4['arms'])}), each exploring with the storefront's "
            "settings. The bandit assigns every request to one arm; the reward is the request's clicks per slot. "
            "Regret is counted against the best single policy. Every arm keeps at least 5% of traffic, so regret "
            "never stops growing: that floor is the price of logs that can still evaluate the other arms. "
            "This is the code that runs on the live site (reco/bandits/live.py), driven here by simulated shoppers.",
            [
                ld.cards(
                    [
                        (
                            "Best single policy",
                            best_arm,
                            f"{b4['arm_values'][0][best_arm]:.4f} clicks per slot (simulated)",
                        ),
                        (
                            "Regret, Thompson sampling",
                            round(ts["regret"], 1),
                            f"even split: {uni['regret']:.1f}",
                        ),
                        (
                            "Traffic on the best arm at the end",
                            f"{ts['share_best_arm_last_tenth']:.0%}",
                            "Thompson sampling, last tenth of the run",
                        ),
                    ]
                ),
                _regret_block(b4, "Policy selection, stationary shoppers"),
                _final_table(
                    b4, [("share_best_arm_last_tenth", "Share on the best arm at the end", "percent")]
                ),
                ld.table(
                    [("arm", "Policy (arm)", "text"), ("value", "True clicks per slot", "number")],
                    [
                        {"arm": a, "value": v}
                        for a, v in sorted(b4["arm_values"][0].items(), key=lambda kv: -kv[1])
                    ],
                    "True value of each arm in the simulator",
                ),
            ],
        ),
        ld.section(
            "b4_shift",
            "B4 when shoppers change",
            f"Halfway through ({b4s['shift_at']:,} requests) behaviour switches: category affinity turns negative and taste "
            "stops following the history, as if shoppers wanted something unlike what they own. The best arm changes from "
            f"{best0} to {best1}. Discounted Thompson sampling forgets old evidence (factor {disc_name.split('(')[1].rstrip(')')} per update).",
            [
                _regret_block(b4s, "Policy selection with a change of regime"),
                _final_table(
                    b4s, [("share_best_arm_last_tenth", "Share on the new best arm at the end", "percent")]
                ),
                ld.table(
                    [
                        ("arm", "Policy (arm)", "text"),
                        ("before", "Before the change", "number"),
                        ("after", "After the change", "number"),
                    ],
                    [{"arm": a, "before": v0[a], "after": v1[a]} for a in v0],
                    "True clicks per slot of each arm",
                ),
            ],
        ),
        ld.section(
            "b1",
            "B1: a fixed set of arms",
            f"One slot, the {b1['n_arms']} most popular items as arms, a click as the reward. The best arm's click rate is "
            f"{b1['best_arm_ctr']:.3f}, the average arm's {b1['mean_arm_ctr']:.3f}. The two fixed policies are the stochastic "
            "logging policies of the plan (epsilon-greedy and softmax over the popularity ranking, built from the "
            "exploration layer); they do not learn, so their regret is a straight line.",
            [
                _regret_block(b1, "Fixed arms"),
                _final_table(b1),
                ld.note(
                    f"UCB1 ends at a regret of {b1['final']['ucb1']['regret']:.0f} against "
                    f"{b1['final']['bernoulli_ts']['regret']:.0f} for Thompson sampling. Decisions are made in batches of "
                    f"{b1['batch']} without feedback in between, and UCB1 is deterministic, so a whole batch goes to one "
                    "arm; the randomised algorithms spread a batch over arms and are not held back by the delay.",
                ),
            ],
        ),
        ld.section(
            "b2",
            "B2 and B3: linear bandits over a candidate pool",
            f"One slot chosen from a pool of {b2['n_candidates']}. Regret is counted against the best item of each pool, which "
            f"needs the shopper's latent taste; a click rate of {b2['oracle_click_rate']:.3f} is the ceiling. B2 uses eight observable "
            f"features. B3 puts the same Bayesian linear head on frozen embedding features ({b2['embedding']}); the plan "
            "names the two-tower's embeddings; this run does not use them.",
            [
                _regret_block(b2, "Linear bandits"),
                _final_table(b2, [("click_rate", "Click rate", "number")]),
                ld.note(
                    f"Best B2 algorithm: {lin_best}, click rate {b2['final'][lin_best]['click_rate']:.3f}. "
                    f"B3: click rate {b2['final'][neural]['click_rate']:.3f}, cumulative regret {b2['final'][neural]['regret']:.0f} against "
                    f"{b2['final'][lin_best]['regret']:.0f}. Regret per request in the second half of the run is "
                    f"{b2['final'][lin_best]['per_request_last_half']:.3f} for {lin_best} ({b2['final'][lin_best]['per_request']:.3f} over the "
                    "whole run): it does not vanish, because the best item of a pool depends on latent taste that no "
                    "observable feature carries. The comparison between algorithms is what the curves show.",
                ),
            ],
        ),
        ld.section(
            "b5",
            "B5: bundle discount",
            "A discount level is chosen for every bundle impression. The demand curve is assumed, not estimated: "
            f"acceptance = sigmoid({b5['demand']['base_logit']} + {b5['demand']['discount_slope']} x price sensitivity x discount). "
            "The storefront's current rule is a fixed 5% or 8%.",
            [
                ld.bar(
                    "Revenue per bundle impression",
                    "Dollars per impression",
                    ["Thompson sampling"] + [f"fixed {100 * x:g}%" for x in lv],
                    [
                        {
                            "name": "Revenue per impression",
                            "values": [bandit_rev["revenue_per_impression"]]
                            + [fixed[f"fixed {100 * x:g}%"]["revenue_per_impression"] for x in lv],
                            "errors": [[bandit_rev["revenue_lo"], bandit_rev["revenue_hi"]]]
                            + [
                                [
                                    fixed[f"fixed {100 * x:g}%"]["revenue_lo"],
                                    fixed[f"fixed {100 * x:g}%"]["revenue_hi"],
                                ]
                                for x in lv
                            ],
                        }
                    ],
                ),
                _regret_block(
                    {
                        **b5,
                        "curves": {
                            n: c
                            for n, c in b5["curves"].items()
                            if n in ("thompson", "fixed 5%", "fixed 8%", best_fixed)
                        },
                    },
                    "Regret against the best fixed discount",
                    "Cumulative regret (dollars)",
                ),
                ld.note(
                    f"Best fixed level under the assumed demand: {100 * b5['best_level']:g}%. The bandit earns "
                    f"${bandit_rev['revenue_per_impression']:.2f} per impression against ${fixed[best_fixed]['revenue_per_impression']:.2f} for "
                    f"the best fixed level and ${fixed['fixed 5%']['revenue_per_impression']:.2f} for a fixed 5%. These dollar figures "
                    "say what the assumed curve implies and nothing about real shoppers.",
                    "warning",
                ),
            ],
        ),
        ld.section(
            "live_code",
            "How the live bandit works",
            "reco/bandits/live.py holds the same bandit as pure functions over a JSON state, one row of the bandit_state "
            "table per arm. The store runs it on the surfaces named in configs/bandits.yaml: a request draws its policy "
            "from the stored state, the arm and its probability are logged with the impression, and rewards are counted "
            "once the attribution window has closed. The propensity is the probability the arm was drawn with, so the "
            "choice of policy can be evaluated off-policy with ordinary IPS over a handful of arms.",
            [
                ld.code(
                    "state = live.new_state(['for_you', 'rp3beta', 'popular'])\n"
                    "choice = live.choose(state, u=0.42)\n"
                    f"# choice.arm = {example.arm!r}, choice.propensity = {example.propensity:.3f}\n"
                    "state = live.update(state, choice.arm, reward=1.0, propensity=choice.propensity, discount=0.999)",
                    "python",
                ),
            ],
        ),
    ]
    summary = (
        f"In the simulator, Thompson sampling over {len(b4['arms'])} recommender policies ends with {ts['share_best_arm_last_tenth']:.0%} of "
        f"traffic on the best one ({best_arm}) and a cumulative regret of {ts['regret']:.0f} clicks over {b4['requests']:,} requests, "
        f"against {uni['regret']:.0f} for an even split. After a change of regime the discounted version has regret "
        f"{b4s['final'][disc_name]['regret']:.0f} against {b4s['final']['Thompson sampling']['regret']:.0f} without discounting."
    )
    return ld.write_doc("bandits", "Bandits", summary, sections, out_dir=out_dir)
