"""Write the Lab's simulator page (artifacts/lab/simulator.json). SIMULATED DATA.

uv run --no-sync python -m reco.sim.report            # simulator, OPE and bandits documents
uv run --no-sync python -m reco.sim.report --only simulator
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.explore.sampler import ExploreConfig
from reco.sim import labdoc as ld
from reco.sim.logs import collect_log, session_value
from reco.sim.policies import ModelScorer, SlatePolicy, category_scorer, popularity_scorer, uniform_policy
from reco.sim.variants import VARIANTS, funnel_targets, make_env
from reco.sim.world import World, load_or_fit_world

ZOO_ARMS = ("category_popular", "itemknn", "rp3beta", "ease", "als")
SERVING = ExploreConfig()


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def get_world(seed: int = 0) -> World:
    """The world fitted on the real catalog, or a labelled synthetic one when the dataset is absent."""
    if (config.PROCESSED / "manifest.json").is_file():
        return load_or_fit_world(seed)
    return World.synthetic(seed=seed)


def zoo_policies(world: World, k: int, names: tuple[str, ...] = ZOO_ARMS) -> dict[str, SlatePolicy]:
    """Policies backed by the fitted models under artifacts/models that match this catalog."""
    from reco.models import load_model

    out: dict[str, SlatePolicy] = {}
    root = config.ARTIFACTS / "models"
    for name in names:
        if not (root / name / "model.json").is_file():
            continue
        try:
            model = load_model(root / name)
        except Exception as exc:  # an artifact being written by another job must not stop the report
            log(f"skipping model {name}: {type(exc).__name__}: {exc}")
            continue
        if model.n_items == world.n_items:
            out[name] = SlatePolicy(ModelScorer(model, world.public, name), SERVING, k, name)
    return out


def builtin_policies(world: World, k: int) -> dict[str, SlatePolicy]:
    return {
        "uniform": uniform_policy(world.n_items, k),
        "popular": SlatePolicy(popularity_scorer(world.public), SERVING, k, "popular"),
        "category": SlatePolicy(category_scorer(world.public), SERVING, k, "category"),
    }


def variant_values(
    world: World, policies: dict[str, SlatePolicy], n: int = 40_000, k: int = 5, m: int = 20, seed: int = 0
) -> dict[str, dict[str, tuple[float, float]]]:
    """True value of every policy in every variant, on the same requests and the same slates.

    Slates are drawn once per policy; each variant then states what those slates are worth to its
    shoppers. The variants share histories and candidate sets by construction (same seed), which is
    checked, so differences between variants are differences of behaviour and nothing else.
    """
    batch = 4000
    rng = np.random.default_rng(seed)
    envs = {v: make_env(world, v, n_users=batch, slate_size=k, n_candidates=m) for v in VARIANTS}
    sums: dict[str, dict[str, list[np.ndarray]]] = {p: {v: [] for v in VARIANTS} for p in policies}
    for b in range(max(n // batch, 1)):
        obs = {v: env.reset(seed=seed + 1000 + b) for v, env in envs.items()}
        for v in VARIANTS:
            assert np.array_equal(obs[v]["candidates"], obs["base"]["candidates"]), (
                "variants must share requests"
            )
        for name, policy in policies.items():
            slates = policy.act(obs["base"], rng).items
            for v, env in envs.items():
                sums[name][v].append(env.expected_reward(slates))
    out: dict[str, dict[str, tuple[float, float]]] = {}
    for name in policies:
        out[name] = {}
        for v in VARIANTS:
            x = np.concatenate(sums[name][v])
            out[name][v] = (float(x.mean()), float(x.std(ddof=1) / np.sqrt(len(x))))
    return out


def build(
    world: World | None = None,
    out_dir: Path | None = None,
    seed: int = 0,
    n: int = 40_000,
    calibration_n: int = 100_000,
    n_sessions: int = 6000,
    use_models: bool = True,
) -> Path:
    world = world or get_world(seed)
    k, m = 5, 20
    targets = funnel_targets()
    measured = targets.source != "assumed"
    policies = {**builtin_policies(world, k), **(zoo_policies(world, k) if use_models else {})}
    log(f"simulator report: {world.n_items} items, policies {list(policies)}")

    # ---- calibration and speed, measured on a uniform log
    env = make_env(world, "base", n_users=5000, slate_size=k, n_candidates=m)
    t0 = time.perf_counter()
    uni = collect_log(env, policies["uniform"], calibration_n, seed=seed)
    per_second = len(uni) / (time.perf_counter() - t0)
    clicks = float(uni.click.sum())
    by_position = {}
    for v in ("base", "steep_examination", "cascade", "single_choice"):
        lg = collect_log(
            make_env(world, v, n_users=5000, slate_size=k, n_candidates=m),
            policies["uniform"],
            calibration_n,
            seed,
        )
        by_position[v] = lg.click.mean(axis=0)

    # ---- every policy under every variant
    values = variant_values(world, policies, n=n, k=k, m=m, seed=seed)
    ranks = {
        v: {p: r + 1 for r, p in enumerate(sorted(policies, key=lambda q: -values[q][v][0]))}
        for v in VARIANTS
    }
    flips = []
    names = list(policies)
    for i, a in enumerate(names):
        for b in names[i + 1 :]:
            signs = {}
            for v in VARIANTS:
                diff = values[a][v][0] - values[b][v][0]
                se = float(np.hypot(values[a][v][1], values[b][v][1]))
                signs[v] = 0 if abs(diff) < 3 * se else int(np.sign(diff))
            if 1 in signs.values() and -1 in signs.values():
                ahead = [VARIANTS[v]["label"] for v, s in signs.items() if s > 0]
                behind = [VARIANTS[v]["label"] for v, s in signs.items() if s < 0]
                flips.append(f"{a} beats {b} in {', '.join(ahead)} and loses in {', '.join(behind)}")
    log(f"variant table done; {len(flips)} rank flips")

    # ---- sessions
    session_env = make_env(world, "base", n_users=2000, slate_size=k, n_candidates=m, horizon=30)
    sessions = {name: session_value(session_env, p, n_sessions, seed=seed) for name, p in policies.items()}
    log("sessions done")

    variant_rows = []
    for name in policies:
        row: dict[str, Any] = {"policy": name}
        for v in VARIANTS:
            mean, se = values[name][v]
            row[v] = ld.ci(mean, mean - 1.96 * se, mean + 1.96 * se)
        variant_rows.append(row)
    rank_rows = [{"policy": name, **{v: ranks[v][name] for v in VARIANTS}} for name in policies]
    best_first = max(sessions, key=lambda p: sessions[p]["first_step_reward"])
    best_return = max(sessions, key=lambda p: sessions[p]["return"])
    source = world.meta.get("source", "fitted")

    sections = [
        ld.section(
            "what",
            "What is simulated",
            "There is no real traffic, so bandits and reinforcement learning are trained and checked against a "
            "model of shoppers. Policies never see the model: they see a shopper's history, a candidate pool and "
            "the public catalog. Everything on this page, and every result elsewhere that carries the same badge, "
            "comes from this model and not from people.",
            [
                ld.cards(
                    [
                        (
                            "Items",
                            world.n_items,
                            "the real catalog" if source == "fitted" else "synthetic catalog",
                        ),
                        (
                            "Shopper histories",
                            len(world.hist_items),
                            "sampled from real users" if source == "fitted" else "synthetic",
                        ),
                        ("Latent dimensions", int(world.item_vec.shape[1])),
                        (
                            "Requests simulated per second",
                            round(per_second),
                            f"slates of {k} from pools of {m}, one process",
                        ),
                    ]
                ),
                ld.kv(
                    [
                        (
                            "Fitted from data: item factors",
                            "Truncated SVD of the user-item matrix after a popularity correction (exponent "
                            f"{world.cfg.pop_alpha}), shrunk towards the item's shelf (pseudo-count {world.cfg.cat_shrink}). Fitted on all periods; "
                            "the served models are neighbourhood models, EASE and ALS fitted on the training period.",
                        ),
                        ("Fitted from data: item quality", "Mean star rating shrunk to the global mean."),
                        (
                            "Fitted from data: shoppers",
                            "Real histories; taste is the mean factor of the history, the reference price is the history's mean log price.",
                        ),
                        (
                            "Assumed: taste noise",
                            f"{world.cfg.taste_noise} of a unit vector is unrelated to the history.",
                        ),
                        (
                            "Assumed: new visitors",
                            "10% of shoppers have no history and a taste centred on one random category.",
                        ),
                        ("Assumed: examination", "Position-based, 1/k, in the base variant."),
                        (
                            "Assumed: attraction of a random item",
                            f"{targets.random_item_attraction:.0%} of shoppers who look at a random item find it worth a click.",
                        ),
                        (
                            ("Measured elsewhere" if measured else "Assumed") + ": funnel targets",
                            f"{targets.cart_given_click:.1%} of clicks add to cart; {targets.purchase_given_cart:.1%} of carts buy. "
                            + (
                                f"These are carts per product view and purchases per cart in the {targets.source} benchmark's "
                                "manifest: store-wide rates of another shop, with a recommendation click read as a product view."
                                if measured
                                else "The plan calls for REES46 rates; no REES46 manifest is on disk, so these are round numbers."
                            ),
                        ),
                        (
                            "Assumed: session",
                            "A patience budget (mean about 6 steps), a cost per step, a boredom cost for repeated categories, a gain per click.",
                        ),
                    ],
                    "What is fitted and what is assumed",
                ),
                ld.note(
                    "The simulator is a test bench first: logs with exact propensities and a known true value are what the "
                    "off-policy evaluation page is checked against. It is not evidence about real shoppers.",
                    "warning",
                ),
            ],
        ),
        ld.section(
            "calibration",
            "Calibration check",
            f"Measured on {calibration_n:,} simulated requests served by the uniform policy. Click rates fall with position "
            "because of the examination model; the three alternative models are the misspecified variants used below.",
            [
                ld.cards(
                    [
                        ("Clicks per slate", round(clicks / len(uni), 3), "uniform policy, base variant"),
                        (
                            "Cart per click",
                            round(float(uni.cart.sum()) / max(clicks, 1.0), 3),
                            f"target {targets.cart_given_click:.3f} on random pairs ({targets.source})",
                        ),
                        (
                            "Purchase per cart",
                            round(float(uni.purchase.sum()) / max(float(uni.cart.sum()), 1.0), 3),
                            f"target {targets.purchase_given_cart:.3f} ({targets.source})",
                        ),
                        (
                            "Largest propensity audit gap",
                            f"{uni.audit_max_diff:.1e}",
                            "against reco.explore.sampler, 256 rows",
                        ),
                    ]
                ),
                ld.line(
                    "Click rate by position, uniform policy",
                    "Position",
                    "Click rate",
                    [
                        ld.series(VARIANTS[v]["label"], list(range(1, k + 1)), [float(x) for x in rates])
                        for v, rates in by_position.items()
                    ],
                ),
            ],
        ),
        ld.section(
            "variants",
            "Every policy under every variant",
            f"True clicks per slate of {k}, from {n:,} requests; the same requests and the same slates in every column. "
            "Policies explore with the storefront's settings. Intervals are 95% for the Monte Carlo error over shoppers.",
            [
                ld.table(
                    [("policy", "Policy", "text")] + [(v, VARIANTS[v]["label"], "ci") for v in VARIANTS],
                    variant_rows,
                    "Value by simulator variant",
                ),
                ld.table(
                    [("policy", "Policy", "text")] + [(v, VARIANTS[v]["label"], "integer") for v in VARIANTS],
                    rank_rows,
                    "Rank by simulator variant (1 is best)",
                ),
                ld.note(
                    (
                        "Pairs of policies whose order reverses between variants (differences beyond 3 standard errors): "
                        + "; ".join(flips)
                        + "."
                    )
                    if flips
                    else "No pair of policies reverses order between variants beyond 3 standard errors.",
                    "warning" if flips else "success",
                ),
                ld.note(
                    "The reward here is clicks, and price sensitivity acts on add-to-cart and purchase only, so the "
                    "price-sensitivity column equals the base column. It differs under the conversion and revenue rewards.",
                    "neutral",
                ),
                ld.kv([(spec["label"], spec["what"]) for spec in VARIANTS.values()], "The variants"),
            ],
        ),
        ld.section(
            "sessions",
            "The next click is not the whole session",
            "Sessions of up to 30 requests. A shopper leaves when patience runs out; repeated categories cost patience "
            "and attract less. The policy with the best first slate need not have the best session.",
            [
                ld.table(
                    [
                        ("policy", "Policy", "text"),
                        ("first", "Clicks on the first slate", "number"),
                        ("ret", "Clicks per session", "ci"),
                        ("length", "Slates per session", "number"),
                    ],
                    [
                        {
                            "policy": name,
                            "first": s["first_step_reward"],
                            "ret": ld.ci(
                                s["return"],
                                s["return"] - 1.96 * s["return_se"],
                                s["return"] + 1.96 * s["return_se"],
                            ),
                            "length": s["length"],
                        }
                        for name, s in sessions.items()
                    ],
                    caption=f"{n_sessions:,} simulated sessions per policy.",
                ),
                ld.note(
                    f"Best first slate: {best_first}. Best session: {best_return}."
                    + (
                        ""
                        if best_first == best_return
                        else " They differ, which is what makes the long-horizon problem non-trivial."
                    ),
                ),
            ],
        ),
    ]
    best_base = max(policies, key=lambda p: values[p]["base"][0])
    summary = (
        f"A shopper model seeded by the {'real' if source == 'fitted' else 'synthetic'} catalog ({world.n_items:,} items) and "
        f"{'real' if source == 'fitted' else 'synthetic'} histories; how shoppers examine, click and leave is assumed. "
        f"In the base variant the best of {len(policies)} policies is {best_base} at {values[best_base]['base'][0]:.3f} clicks per slate "
        f"against {values['uniform']['base'][0]:.3f} for uniform; "
        + (
            f"{len(flips)} pairs of policies change order across the nine variants."
            if flips
            else "no pair changes order across the nine variants."
        )
    )
    return ld.write_doc("simulator", "Simulator", summary, sections, out_dir=out_dir)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    only = argv[argv.index("--only") + 1].split(",") if "--only" in argv else ["simulator", "ope", "bandits"]
    world = get_world()
    if "simulator" in only:
        log(f"wrote {build(world)}")
    if "ope" in only:
        from reco.ope.report import build as build_ope

        log(f"wrote {build_ope(world)}")
    if "bandits" in only:
        from reco.bandits.report import build as build_bandits

        log(f"wrote {build_bandits(world)}")


if __name__ == "__main__":
    main()
