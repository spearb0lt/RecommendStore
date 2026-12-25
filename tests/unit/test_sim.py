"""The simulator: world, behaviour model, environment, logs, variants. SIMULATED DATA throughout.

Statistical checks compare a sample mean with an exactly known expectation. The tolerance is stated
in standard errors of that mean; seeds are fixed, so each test is deterministic, and a threshold of
4.5 standard errors would be crossed by chance about 7 times in a million under a normal law.
"""

from __future__ import annotations

import json
import subprocess
import sys
import typing
from dataclasses import replace

import numpy as np
import pytest

from reco.explore.sampler import ExploreConfig
from reco.sim import SIMULATED_LABEL
from reco.sim import behavior as bh
from reco.sim import labdoc as ld
from reco.sim.behavior import BehaviorConfig, FunnelTargets, RewardSpec
from reco.sim.env import MixedCandidates
from reco.sim.logs import collect_log, policy_value, session_value, to_events
from reco.sim.policies import (
    FEATURE_NAMES,
    ModelScorer,
    NoisyOracleScorer,
    SlatePolicy,
    category_scorer,
    pool_features,
    popularity_scorer,
    uniform_policy,
)
from reco.sim.variants import VARIANTS, base_behavior, behavior_for, funnel_targets, make_env
from reco.sim.world import World, WorldConfig

Z = 4.5
EXPLORE = ExploreConfig(temperature=2.0, epsilon=0.1)


@pytest.fixture(scope="module")
def world() -> World:
    return World.synthetic(seed=0)


# --------------------------------------------------------------------------------------
# packaging rules
# --------------------------------------------------------------------------------------


def test_core_modules_import_neither_torch_nor_gymnasium():
    code = (
        "import sys\n"
        "import reco.sim.env, reco.sim.logs, reco.sim.report, reco.sim.cli\n"
        "import reco.ope.estimators, reco.ope.simbench, reco.ope.report, reco.ope.cli\n"
        "import reco.bandits.live, reco.bandits.experiments, reco.bandits.report, reco.bandits.cli\n"
        "bad = [m for m in ('torch', 'gymnasium', 'obp') if m in sys.modules]\n"
        "assert not bad, bad\n"
    )
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr[-2000:]


# --------------------------------------------------------------------------------------
# world
# --------------------------------------------------------------------------------------


def test_synthetic_world_is_labelled_and_round_trips(world, tmp_path):
    assert world.meta["simulated"] is True and world.meta["source"] == "synthetic"
    assert np.allclose(np.linalg.norm(world.item_vec, axis=1), 1.0, atol=1e-5)
    back = World.load(world.save(tmp_path / "w.npz"))
    for name in (
        "item_vec",
        "item_quality",
        "item_price",
        "item_cat",
        "item_cat_l1",
        "item_pop",
        "hist_items",
    ):
        assert np.array_equal(getattr(back, name), getattr(world, name)), name
    assert back.cfg == world.cfg and back.meta == world.meta


def test_world_fits_on_a_dataset(tiny_ds):
    w = World.fit(tiny_ds, WorldConfig(dim=8, n_histories=300, history_len=10), seed=1)
    assert w.n_items == tiny_ds.n_items
    assert w.meta["source"] == "fitted" and w.meta["simulated"] is True
    assert np.allclose(np.linalg.norm(w.item_vec, axis=1), 1.0, atol=1e-5)
    assert np.isfinite(w.item_price).all() and (w.item_price > 0).all()
    assert w.hist_items.shape[1] == 10 and w.hist_items.max() < w.n_items
    # histories are right-aligned: once a row has started, it has no padding
    started = np.maximum.accumulate(w.hist_items >= 0, axis=1)
    assert ((w.hist_items >= 0) == started).all()
    assert (w.hist_items >= 0).any(axis=1).all()
    # the public view never exposes the latent factors
    assert not hasattr(w.public, "item_vec")
    again = World.fit(tiny_ds, WorldConfig(dim=8, n_histories=300, history_len=10), seed=1)
    assert np.array_equal(again.hist_items, w.hist_items)


def test_users_are_reproducible_and_cold_visitors_have_no_history(world):
    a = world.sample_users(500, np.random.default_rng(3), cold_share=0.3)
    b = world.sample_users(500, np.random.default_rng(3), cold_share=0.3)
    assert np.array_equal(a.history, b.history) and np.array_equal(a.vec, b.vec)
    assert 0.2 < a.cold.mean() < 0.4
    assert (a.history[a.cold] == -1).all() and (a.hist_len[a.cold] == 0).all()
    assert (a.hist_len[~a.cold] > 0).all()
    assert np.allclose(a.cat_aff.sum(axis=1), 1.0, atol=1e-5)


# --------------------------------------------------------------------------------------
# behaviour model: the exact click probabilities are what the ground truth rests on
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("examination", ["pbm", "cascade", "mnl"])
def test_exact_click_probabilities_match_sampled_clicks(examination):
    cfg = BehaviorConfig(examination=examination, pbm_eta=1.3)
    n = 200_000
    attraction = np.tile(np.array([[0.30, 0.55, 0.10, 0.40]]), (n, 1))
    exact = bh.click_probabilities(attraction, cfg)[0]
    examined, click = bh.sample_clicks(attraction, cfg, np.random.default_rng(11))
    se = np.sqrt(exact * (1 - exact) / n)
    assert (np.abs(click.mean(axis=0) - exact) < Z * se).all(), (click.mean(axis=0), exact)
    assert not (click & ~examined).any()
    if examination == "mnl":
        assert click.sum(axis=1).max() == 1
    if examination == "cascade":
        # reading stops for good: examined is a prefix
        assert (examined[:, 1:] <= examined[:, :-1]).all()
        # and a later position is clicked less often than the same item would be in first position
        assert exact[3] < attraction[0, 3]
    if examination == "pbm":
        assert np.allclose(exact, attraction[0] * cfg.theta(4))


def test_examination_models_differ_in_what_a_position_depends_on():
    base = np.array([[0.3, 0.3, 0.3]])
    above = np.array([[0.9, 0.3, 0.3]])  # a better item above position 2
    below = np.array([[0.3, 0.3, 0.9]])  # a better item below position 2
    p = {m: BehaviorConfig(examination=m) for m in ("pbm", "cascade", "mnl")}
    click = bh.click_probabilities
    assert click(above, p["pbm"])[0, 1] == click(base, p["pbm"])[0, 1] == click(below, p["pbm"])[0, 1]
    assert click(above, p["cascade"])[0, 1] != click(base, p["cascade"])[0, 1]
    assert click(below, p["cascade"])[0, 1] == click(base, p["cascade"])[0, 1]
    assert click(above, p["mnl"])[0, 1] < click(base, p["mnl"])[0, 1]
    assert click(below, p["mnl"])[0, 1] < click(base, p["mnl"])[0, 1]


def test_calibration_hits_its_targets(world):
    targets = FunnelTargets(random_item_attraction=0.05, cart_given_click=0.2, purchase_given_cart=0.6)
    cfg = bh.calibrate(world, BehaviorConfig(), targets, n=40_000, seed=0)
    # fresh shoppers and items, so this is not the calibration sample
    rng = np.random.default_rng(99)
    n = 100_000
    users = world.sample_users(n, rng, cold_share=0.1)
    items = rng.integers(0, world.n_items, size=(n, 1))
    p = bh.sigmoid(bh.attraction_logits(world, users, items, cfg, slate=False))[:, 0]
    p_cart, p_buy = (x[:, 0] for x in bh.funnel_probabilities(world, users, items, cfg))
    assert abs(p.mean() - 0.05) < 0.004
    assert abs(np.average(p_cart, weights=p) - 0.2) < 0.01
    assert abs(np.average(p_buy, weights=p * p_cart) - 0.6) < 0.015


def test_funnel_targets_from_counts_and_from_a_manifest(tmp_path):
    t = FunnelTargets.from_event_counts(1000, 100, 40, source="unit")
    assert (t.cart_given_click, t.purchase_given_cart, t.source) == (0.1, 0.4, "unit")
    with pytest.raises(ValueError):
        FunnelTargets.from_event_counts(0, 1, 1, source="unit")
    assert funnel_targets(tmp_path) == FunnelTargets()  # nothing on disk: the assumed defaults
    folder = tmp_path / "rees46_electronics"
    folder.mkdir()
    stats = {"stats": {"by_event": {"view": 2000, "cart": 100, "purchase": 50}}}
    (folder / "manifest.json").write_text(json.dumps(stats), encoding="utf-8")
    got = funnel_targets(tmp_path)
    assert (got.cart_given_click, got.purchase_given_cart, got.source) == (0.05, 0.5, "rees46_electronics")
    (folder / "manifest.json").write_text("{}", encoding="utf-8")  # a manifest without counts is skipped
    assert funnel_targets(tmp_path).source == "assumed"


# --------------------------------------------------------------------------------------
# environment
# --------------------------------------------------------------------------------------


def test_reset_and_step_are_reproducible_from_the_seed(world):
    def run(seed: int):
        env = make_env(world, "base", n_users=300, slate_size=4, n_candidates=12, horizon=3, seed=5)
        obs = env.reset(seed=seed)
        out = [obs["candidates"].copy(), obs["history"].copy()]
        for _ in range(3):
            obs, reward, term, trunc, info = env.step(obs["candidates"][:, :4])
            out += [reward, term, trunc, info["click"], info["purchase"], obs["candidates"]]
        return out

    a, b, c = run(7), run(7), run(8)
    assert all(np.array_equal(x, y) for x, y in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])


def test_candidate_sets_are_unique_and_exclude_the_history(world):
    env = make_env(world, "base", n_users=2000, slate_size=5, n_candidates=24)
    obs = env.reset(seed=1)
    cand = obs["candidates"]
    assert cand.shape == (2000, 24) and cand.min() >= 0 and cand.max() < world.n_items
    assert all(len(set(row)) == 24 for row in cand.tolist())
    assert not (cand[:, :, None] == obs["history"][:, None, :]).any()
    with pytest.raises(ValueError):
        MixedCandidates(world.public)(obs["history"], world.n_items, np.random.default_rng(0))


def test_step_api_shapes_and_input_checks(world):
    env = make_env(world, "base", n_users=64, slate_size=3, n_candidates=10)
    with pytest.raises(AssertionError):
        env.observe()
    obs = env.reset(seed=0)
    assert set(obs) == {"history", "hist_len", "candidates", "active", "t"}
    slates = obs["candidates"][:, :3]
    nxt, reward, terminated, truncated, info = env.step(slates)
    assert reward.shape == terminated.shape == truncated.shape == (64,)
    assert info["click"].shape == info["position_reward"].shape == (64, 3)
    assert np.array_equal(reward, info["position_reward"].sum(axis=1))
    assert (terminated | truncated).all() and not nxt["active"].any()  # horizon 1: one request per shopper
    # the purchase funnel is nested
    assert not (info["cart"] & ~info["click"]).any() and not (info["purchase"] & ~info["cart"]).any()
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(slates[:10])
    with pytest.raises(ValueError):
        env.step(np.full((64, 3), world.n_items))
    with pytest.raises(ValueError):
        env.step(np.repeat(slates[:, :1], 3, axis=1))


@pytest.mark.parametrize(
    "variant,reward", [("base", "conversion"), ("cascade", "engagement"), ("single_choice", "revenue")]
)
def test_exact_expected_reward_matches_the_sampled_reward(world, variant, reward):
    """The Monte Carlo truth uses `expected_reward`; this is the check that it is the mean of `step`."""
    env = make_env(world, variant, reward=reward, n_users=80_000, slate_size=4, n_candidates=12)
    obs = env.reset(seed=2)
    slates = obs["candidates"][:, :4]
    expected = env.expected_reward(slates)
    _, got, _, _, _ = env.step(slates)
    diff = got - expected
    assert abs(diff.mean()) < Z * diff.std(ddof=1) / np.sqrt(len(diff)), (got.mean(), expected.mean())
    assert got.mean() > 0


def test_session_dynamics_boredom_shortens_sessions(world):
    k, horizon = 4, 30
    by_l1 = [np.flatnonzero(world.item_cat_l1 == g) for g in range(world.n_l1)]

    def lengths(slate_for_step) -> np.ndarray:
        env = make_env(
            world,
            "base",
            n_users=3000,
            slate_size=k,
            n_candidates=12,
            horizon=horizon,
            behavior_overrides={"click_gain": 0.0},
        )
        obs = env.reset(seed=4)
        steps = np.zeros(3000)
        t = 0
        while obs["active"].any():
            steps += obs["active"]
            obs, reward, _, _, info = env.step(np.tile(slate_for_step(t), (3000, 1)))
            assert (reward[~info["was_active"]] == 0).all()  # a shopper who left earns nothing
            t += 1
        assert t <= horizon
        return steps

    same_shelf = lengths(lambda t: by_l1[0][(t * k + np.arange(k)) % len(by_l1[0])])
    varied = lengths(lambda t: np.array([by_l1[g][t % len(by_l1[g])] for g in range(k)]))
    assert (same_shelf <= varied).all()
    assert same_shelf.mean() < varied.mean() - 0.3
    assert same_shelf.min() >= 1 and varied.max() <= horizon


def test_clicks_extend_the_history(world):
    env = make_env(world, "base", n_users=4000, slate_size=3, n_candidates=10, horizon=2)
    obs = env.reset(seed=6)
    before = obs["history"].copy()
    slates = obs["candidates"][:, :3]
    nxt, _, _, _, info = env.step(slates)
    clicked = info["click"].any(axis=1)
    assert clicked.any()
    last_click = np.where(info["click"], np.arange(3)[None, :], -1).max(axis=1)
    rows = np.flatnonzero(clicked)
    assert np.array_equal(nxt["history"][rows, -1], slates[rows, last_click[rows]])
    assert np.array_equal(nxt["history"][~clicked], before[~clicked])
    # the next pool never offers what the shopper has just clicked
    assert not (nxt["candidates"][:, :, None] == nxt["history"][:, None, :]).any()


# --------------------------------------------------------------------------------------
# variants
# --------------------------------------------------------------------------------------


def test_variants_share_requests_and_change_only_behaviour(world):
    assert set(VARIANTS) >= {"base", "steep_examination", "cascade", "single_choice", "noisy_taste", "drift"}
    envs = {v: make_env(world, v, n_users=2000, slate_size=4, n_candidates=12) for v in VARIANTS}
    obs = {v: env.reset(seed=9) for v, env in envs.items()}
    slates = obs["base"]["candidates"][:, :4]
    value = {}
    for v, env in envs.items():
        assert np.array_equal(obs[v]["candidates"], obs["base"]["candidates"]), v
        assert env.behavior.intercept == envs["base"].behavior.intercept  # variants are not recalibrated
        value[v] = env.expected_position_rewards(slates)
    # steeper examination lowers every position below the first and leaves the first alone
    assert np.allclose(value["steep_examination"][:, 0], value["base"][:, 0])
    assert (value["steep_examination"][:, 1:] < value["base"][:, 1:]).all()
    assert (value["flat_examination"][:, 1:] > value["base"][:, 1:]).all()
    for v in ("cascade", "single_choice", "noisy_taste", "drift"):
        assert not np.allclose(value[v], value["base"]), v
    # price sensitivity acts on the funnel, not on clicks
    assert np.allclose(value["price_sensitive"], value["base"])
    with pytest.raises(KeyError):
        behavior_for(world, "no_such_variant")


def test_drift_moves_the_truth_over_time(world):
    obs_slates = None
    values = []
    for time in (0.0, 0.25):
        env = make_env(world, "drift", n_users=2000, slate_size=4, n_candidates=12, time=time)
        obs = env.reset(seed=3)
        obs_slates = obs["candidates"][:, :4] if obs_slates is None else obs_slates
        values.append(env.expected_reward(obs_slates))
    assert not np.allclose(values[0], values[1])
    still = make_env(world, "base", n_users=2000, slate_size=4, n_candidates=12, time=0.25)
    still.reset(seed=3)
    base = make_env(world, "base", n_users=2000, slate_size=4, n_candidates=12)
    base.reset(seed=3)
    assert np.allclose(still.expected_reward(obs_slates), base.expected_reward(obs_slates))


def test_base_behaviour_is_cached_per_world(world):
    assert base_behavior(world) is base_behavior(world)
    assert replace(base_behavior(world), pbm_eta=1.8) == behavior_for(world, "steep_examination")


# --------------------------------------------------------------------------------------
# policies, logs, ground truth
# --------------------------------------------------------------------------------------


def test_pool_features_use_observables_only(world):
    env = make_env(world, "base", n_users=200, slate_size=3, n_candidates=10)
    obs = env.reset(seed=0)
    feats = pool_features(obs, world.public)
    assert feats.shape == (200, 10, len(FEATURE_NAMES)) and np.isfinite(feats).all()
    new = obs["hist_len"] == 0
    assert new.any()
    assert (feats[new][:, :, FEATURE_NAMES.index("category_share")] == 0).all()
    assert (feats[new][:, :, FEATURE_NAMES.index("new_visitor")] == 1).all()


def test_policies_rank_as_expected(world):
    env = make_env(world, "base", n_users=5000, slate_size=4, n_candidates=12)
    greedy = ExploreConfig(temperature=0.05, epsilon=0.005)
    value = {}
    for name, scorer in (
        ("popular", popularity_scorer(world.public)),
        ("category", category_scorer(world.public)),
        ("oracle", NoisyOracleScorer(env, noise=0.0)),
    ):
        value[name] = policy_value(env, SlatePolicy(scorer, greedy, 4, name), 40_000, seed=1)[0]
    value["uniform"] = policy_value(env, uniform_policy(world.n_items, 4), 40_000, seed=1)[0]
    assert value["oracle"] > value["category"] > value["uniform"]
    assert value["oracle"] > value["popular"]
    assert SlatePolicy(NoisyOracleScorer(env), greedy, 4).privileged
    assert not SlatePolicy(popularity_scorer(world.public), greedy, 4).privileged


def test_logged_mean_agrees_with_the_true_value_of_the_logging_policy(world):
    env = make_env(world, "base", n_users=5000, slate_size=4, n_candidates=12)
    policy = SlatePolicy(category_scorer(world.public), EXPLORE, 4, "category")
    truth, truth_se = policy_value(env, policy, 100_000, seed=10)
    log = collect_log(env, policy, 40_000, seed=11, audit=False)
    r = log.reward.sum(axis=1)
    se = float(np.hypot(r.std(ddof=1) / np.sqrt(len(r)), truth_se))
    assert abs(r.mean() - truth) < Z * se
    assert policy_value(env, policy, 10_000, seed=10) == policy_value(env, policy, 10_000, seed=10)


def test_log_has_exact_propensities_and_the_documented_fields(world):
    env = make_env(world, "base", n_users=1000, slate_size=4, n_candidates=12)
    logging = SlatePolicy(popularity_scorer(world.public), EXPLORE, 4, "popular")
    target = SlatePolicy(category_scorer(world.public), EXPLORE, 4, "category")
    log = collect_log(env, logging, 2500, seed=3, targets=[target])
    assert len(log) == 2500 and log.k == 4 and log.simulated is True
    assert log.audit_max_diff is not None and log.audit_max_diff < 1e-9  # against reco.explore.sampler
    assert ((log.propensity > 0) & (log.propensity <= 1)).all()
    assert np.array_equal(np.take_along_axis(log.candidates, log.order, axis=1), log.items)
    assert np.array_equal(log.target_scores["category"], target.scores(log.obs()))
    assert np.array_equal(log.scores, logging.scores(log.obs()))
    head = log.head(100)
    assert len(head) == 100 and np.array_equal(head.items, log.items[:100])
    assert head.target_scores["category"].shape[0] == 100
    same = collect_log(env, logging, 2500, seed=3, targets=[target])
    assert np.array_equal(same.items, log.items) and np.array_equal(same.reward, log.reward)


def test_pool_rule_restricts_a_policy_to_the_top_of_its_own_ranking(world):
    env = make_env(world, "base", n_users=1000, slate_size=3, n_candidates=12)
    narrow = ExploreConfig(temperature=2.0, epsilon=0.3, pool=5, pool_per_slot=1.0)
    policy = SlatePolicy(popularity_scorer(world.public), narrow, 3, "popular")
    log = collect_log(env, policy, 2000, seed=0)  # the audit passes the sampler the eligible pool only
    eligible = policy.eligible(log.scores)
    assert eligible.sum(axis=1).tolist() == [5] * 2000
    assert np.take_along_axis(eligible, log.order, axis=1).all()
    assert log.audit_max_diff < 1e-9


def test_events_follow_the_production_schema_and_are_flagged_simulated(world):
    models = pytest.importorskip("recoapi.models")
    env = make_env(world, "base", reward="conversion", n_users=500, slate_size=4, n_candidates=12)
    log = collect_log(env, SlatePolicy(category_scorer(world.public), EXPLORE, 4, "category"), 500, seed=1)
    impressions, outcomes = to_events(log, world.item_price, dataset_version="synthetic")
    assert len(impressions) == 500 and outcomes
    imp_cols = set(models.Impression.__table__.columns.keys())
    out_cols = set(models.Outcome.__table__.columns.keys())
    assert all(set(row) <= imp_cols for row in impressions)
    assert all(set(row) <= out_cols for row in outcomes)
    assert all(row["is_simulated"] is True and row["visitor_id"].startswith("sim") for row in impressions)
    assert all(row["is_simulated"] is True for row in outcomes)
    assert len({row["request_id"] for row in impressions}) == 500
    schemas = pytest.importorskip("recoapi.schemas")
    assert {row["event_type"] for row in outcomes} <= set(typing.get_args(schemas.EventType))
    first = impressions[0]
    assert [s["position"] for s in first["slate"]] == [0, 1, 2, 3]
    assert np.isclose(np.prod([s["propensity"] for s in first["slate"]]), log.propensity[0].prod())
    json.dumps(impressions[:5]), json.dumps(outcomes[:5])  # plain JSON types only


def test_zoo_model_acts_as_a_policy(tiny_ds, tiny_models):
    w = World.fit(tiny_ds, WorldConfig(dim=8, n_histories=300, history_len=10), seed=0)
    model = tiny_models.get("itemknn")
    policy = SlatePolicy(ModelScorer(model, w.public, "itemknn"), EXPLORE, 3, "itemknn")
    env = make_env(w, "base", n_users=500, slate_size=3, n_candidates=12)
    log = collect_log(env, policy, 500, seed=0)
    assert log.audit_max_diff < 1e-9 and log.policy_name == "itemknn"
    value, se = policy_value(env, policy, 2000, seed=0)
    assert value > 0 and se > 0


def test_session_value_reports_whole_sessions(world):
    env = make_env(world, "base", n_users=1000, slate_size=4, n_candidates=12, horizon=10)
    out = session_value(env, SlatePolicy(category_scorer(world.public), EXPLORE, 4), 2000, seed=0)
    assert out["n"] == 2000 and 1.0 <= out["length"] <= 10.0
    assert out["return"] >= out["first_step_reward"] > 0


# --------------------------------------------------------------------------------------
# gymnasium wrapper and lab documents
# --------------------------------------------------------------------------------------


def test_gymnasium_wrapper(world):
    pytest.importorskip("gymnasium")
    from reco.sim.gym_env import GymSlateEnv

    with pytest.raises(ValueError):
        GymSlateEnv(make_env(world, "base", n_users=2))
    env = GymSlateEnv(make_env(world, "base", n_users=1, slate_size=3, n_candidates=10, horizon=5))
    obs, info = env.reset(seed=0)
    assert info["simulated"] is True and env.observation_space.contains(obs)
    for _ in range(5):
        obs, reward, terminated, truncated, info = env.step(np.array([0, 1, 2]))
        assert env.observation_space.contains(obs) and isinstance(reward, float)
        if terminated or truncated:
            break
    assert terminated or truncated
    env.reset(seed=0)
    with pytest.raises(ValueError):
        env.step(np.array([1, 1, 2]))


def test_lab_documents_always_carry_the_simulated_badge(tmp_path):
    section = ld.section(
        "s",
        "Section",
        "text",
        [
            ld.cards([("A", 1.0), ("B", float("nan"), "hint")]),
            ld.table([("x", "X", "number"), ("c", "C", "ci")], [{"x": np.float64(1.5), "c": ld.ci(1, 0, 2)}]),
            ld.line("L", "x", "y", [ld.series("s", [1, 2], [0.1, float("inf")], [0.0, 0.1], [0.2, 0.3])]),
            ld.note("n"),
        ],
    )
    path = ld.write_doc("simulator", "T", "S", [section], out_dir=tmp_path)
    assert path == tmp_path / "simulator.json"
    doc = json.loads(path.read_text(encoding="utf-8"))  # strict JSON: NaN and infinity are written as null
    assert doc["kind"] == "simulator" and "generated_at" in doc
    assert doc["data"]["badges"][0]["label"] == SIMULATED_LABEL == "Simulated data"
    assert "NaN" not in path.read_text(encoding="utf-8") and "Infinity" not in path.read_text(
        encoding="utf-8"
    )
    kinds = [b["type"] for b in doc["data"]["sections"][0]["blocks"]]
    assert kinds == ["cards", "table", "line", "note"]
    real = ld.write_doc("ope", "T", "S", [section], badges=[{"label": "x", "tone": "info"}], out_dir=tmp_path)
    labels = [b["label"] for b in json.loads(real.read_text(encoding="utf-8"))["data"]["badges"]]
    assert labels[0] == "Simulated data" and "x" in labels


def test_reward_presets():
    assert RewardSpec.preset("engagement").click == 1.0
    assert RewardSpec.preset("revenue").revenue == 1.0 and RewardSpec.preset("revenue").click == 0.0
    with pytest.raises(KeyError):
        RewardSpec.preset("nope")
    with pytest.raises(ValueError):
        BehaviorConfig(examination="eye-tracking")


@pytest.mark.slow
def test_the_three_lab_documents_build_on_a_synthetic_world(world, tmp_path):
    """The report builders end to end, at toy sizes: the numbers mean nothing, the structure must hold."""
    from reco.bandits.report import build as build_bandits
    from reco.ope.report import build as build_ope
    from reco.sim.report import build as build_simulator

    paths = {
        "simulator": build_simulator(
            world, tmp_path, n=4000, calibration_n=5000, n_sessions=500, use_models=False
        ),
        "ope": build_ope(
            world, tmp_path, n_reps=2, failure_reps=2, sizes=(500, 2000), include_obd=False, truth_n=20_000
        ),
        "bandits": build_bandits(world, tmp_path, n_seeds=2, scale=0.05, use_models=False),
    }
    allowed = {"cards", "table", "line", "bar", "scatter", "items", "note", "kv", "code"}
    for kind, path in paths.items():
        doc = json.loads(path.read_text(encoding="utf-8"))
        assert doc["kind"] == kind and path.name == f"{kind}.json"
        assert doc["data"]["badges"][0] == {"label": "Simulated data", "tone": "warning"}
        assert doc["data"]["title"] and doc["data"]["summary"]
        ids = [s["id"] for s in doc["data"]["sections"]]
        assert len(ids) == len(set(ids)) >= 4
        for section in doc["data"]["sections"]:
            assert {b["type"] for b in section["blocks"]} <= allowed
            for block in section["blocks"]:
                if block["type"] == "table":
                    keys = {c["key"] for c in block["columns"]}
                    assert block["rows"] and all(keys & set(row) for row in block["rows"])
                    assert keys <= set().union(*block["rows"])  # no column without data
    ope = json.loads(paths["ope"].read_text(encoding="utf-8"))
    by_id = {s["id"]: s for s in ope["data"]["sections"]}
    assert {"validation", "single", "failures", "serving", "obd", "method"} <= set(by_id)
    curves = [b for b in by_id["validation"]["blocks"] if b["type"] == "line"]
    assert curves and all("reference" in b and b["log_x"] for b in curves)  # truth line, log-size axis
    assert all("band" in s for b in curves for s in b["series"])  # intervals around every estimator
    bandits = json.loads(paths["bandits"].read_text(encoding="utf-8"))
    assert sum(b["type"] == "line" for s in bandits["data"]["sections"] for b in s["blocks"]) >= 4
