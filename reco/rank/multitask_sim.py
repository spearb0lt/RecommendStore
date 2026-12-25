"""Training rows for the store's multi-task ranker, from simulated logs. SIMULATED DATA.

Every label written here was drawn from the simulator's behaviour model (`reco.sim.behavior`), not
observed from shoppers. The spec of the dataset, of the model trained on it and of every report says
`simulated: true`.

How the log is made. Requests arrive in batches of fresh simulated shoppers (one request each, the
contextual-bandit setting of `reco.sim.logs.collect_log`). Each batch is served by one of the
stochastic logging policies in turn (uniform random, popularity, category affinity), through the same
exploration layer the store uses, so every shown item has a known propensity. Batches are small
(1,000 requests by default) so that the validation and test periods each see the three policies in
near-equal shares; with batches of 4,000 the policy mix, and with it the click rate, differed between
the two periods. One row is one shown item: its slot, its observable features
(`reco.rank.multitask.store_features`), and whether it was clicked, carted and bought.

Time. The simulator's base variant is stationary and requests carry no clock, so the "temporal" split
is by request order: the first 80% of requests train, the next 10% validate, the last 10% test. It
rules out leakage by construction but, unlike a split of real traffic, it tests no drift. With
`variant="drift"` the simulator's clock advances with the request index and the split does test it.

The true probabilities of each row (computed from the behaviour model before the outcome is drawn)
are stored as `truth` for evaluation: how far a prediction is from the probability that generated the
label. They are never a feature.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from reco.rank.multitask import StoreItems, store_features, store_spec
from reco.rank.multitask_data import TEST, TRAIN, VAL, FunnelData, data_dir

LOGGING_POLICIES = ("uniform", "popular", "category")


def prepare_sim(
    world=None,
    n_requests: int = 120_000,
    slate: int = 5,
    pool: int = 20,
    variant: str = "base",
    seed: int = 0,
    batch: int = 1000,
    out_dir: Path | None = None,
    save: bool = True,
) -> tuple[FunnelData, StoreItems]:
    """Simulate `n_requests` requests and return one row per shown item. SIMULATED DATA.

    `world` defaults to the cached world of the real catalog (`reco.sim.report.get_world`), which is
    loaded, never refitted here.
    """
    from reco.sim import behavior as bh
    from reco.sim.report import builtin_policies, get_world
    from reco.sim.variants import make_env

    world = world if world is not None else get_world(seed)
    items = StoreItems.from_catalog(world.public)
    batch = int(min(batch, n_requests))
    env = make_env(world, variant, n_users=batch, slate_size=slate, n_candidates=pool)
    policies = builtin_policies(world, slate)
    rng = np.random.default_rng([seed, 19])
    n_batches = int(np.ceil(n_requests / batch))
    xs, ys, truths, props, groups, policy_ids = [], [], [], [], [], []
    for b in range(n_batches):
        env.time = b / n_batches  # only the drift variant reads the clock
        obs = env.reset(seed=int(np.random.SeedSequence([seed, 7907, b]).generate_state(1)[0]))
        which = b % len(LOGGING_POLICIES)
        decision = policies[LOGGING_POLICIES[which]].act(obs, rng)
        shown = decision.items
        cfg = env.behavior
        # ground truth of this batch, read before the outcomes are drawn (privileged: evaluation only)
        attraction = bh.sigmoid(bh.attraction_logits(world, env.users, shown, cfg, None, env.time))
        p_click = bh.click_probabilities(attraction, cfg)
        p_cart, p_buy = bh.funnel_probabilities(world, env.users, shown, cfg)
        xs.append(store_features(items, obs["history"], shown, np.arange(slate)[None, :]))
        _, _, _, _, info = env.step(shown)
        ys.append(np.stack([info["click"], info["cart"], info["purchase"]], axis=2).reshape(-1, 3))
        truths.append(
            np.stack(
                [p_click, p_click * p_cart, p_click * p_cart * p_buy, p_click, p_cart, p_buy], axis=2
            ).reshape(-1, 6)
        )
        props.append(decision.propensity.reshape(-1))
        groups.append(np.repeat(b * batch + np.arange(batch), slate))
        policy_ids.append(np.full(batch * slate, which, dtype=np.int8))
    keep = n_requests * slate
    group = np.concatenate(groups)[:keep]
    y = np.concatenate(ys)[:keep].astype(np.uint8)
    policy_of_row = np.concatenate(policy_ids)[:keep]
    split = np.where(group < 0.8 * n_requests, TRAIN, np.where(group < 0.9 * n_requests, VAL, TEST))
    behavior = env.behavior
    spec = store_spec(
        items,
        source="sim",
        simulated=True,
        meta={
            "label": "SIMULATED DATA: labels are drawn from reco.sim.behavior, not observed from shoppers",
            "world": {k: world.meta.get(k) for k in ("source", "dataset_version", "seed")},
            "variant": variant,
            "examination": behavior.examination,
            "requests": int(n_requests),
            "slate": int(slate),
            "pool": int(pool),
            "seed": int(seed),
            "logging_policies": {
                name: int((policy_of_row == i).sum()) for i, name in enumerate(LOGGING_POLICIES)
            },
            "exploration": policies["popular"].explore.to_json(),
            "split_rule": "by request order: first 80% train, next 10% validation, last 10% test",
            "n_items": int(world.n_items),
        },
    )
    data = FunnelData(
        x=np.concatenate(xs)[:keep],
        y=y,
        split=split.astype(np.int8),
        group=group.astype(np.int64),
        spec=spec,
        truth=np.concatenate(truths)[:keep].astype(np.float32),
        propensity=np.concatenate(props)[:keep].astype(np.float32),
    ).check()
    if save:
        out = Path(out_dir) if out_dir is not None else data_dir("sim")
        data.save(out)
        items.save(out / "items.npz")
    return data, items
