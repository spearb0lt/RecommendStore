"""R4: the Decision Transformer against a toy log whose answers are known, and against the simulator.

The toy: three requests a session, three candidates a request in random order, one of them "good"
(a feature says which). Showing the good one pays 1, anything else 0, with no noise, and the log was
made by a uniform policy. So the return of a session is the number of good choices in it, and a
model asked for a return of 3 must always choose the good candidate, asked for 0 never, and asked for
1 about a third of the time at the first request.
"""

from __future__ import annotations

import numpy as np
import pytest

pytestmark = pytest.mark.train

import torch  # noqa: E402

from reco.explore.sampler import ExploreConfig  # noqa: E402
from reco.rl import dt  # noqa: E402
from reco.rl.sessions import LoggingPoolPolicy, Transitions, rollout  # noqa: E402
from reco.sim.policies import SlatePolicy, category_scorer  # noqa: E402
from reco.sim.variants import make_env  # noqa: E402
from reco.sim.world import World  # noqa: E402

H, M = 3, 3


def toy_log(n: int, seed: int = 0) -> tuple[Transitions, np.ndarray]:
    """n sessions of the toy. Returns the log and, per row, the pool index of the good candidate."""
    rng = np.random.default_rng(seed)
    rows = n * H
    good = rng.integers(0, M, rows)
    feats = np.zeros((rows, M, 2), dtype=np.float32)
    feats[np.arange(rows), good, 0] = 1.0  # feature 0: this candidate is the good one
    feats[:, :, 1] = rng.normal(size=(rows, M))  # feature 1: noise
    action = rng.integers(0, M, rows)
    episode, t = np.arange(rows) // H, np.arange(rows) % H
    data = Transitions(
        feats=feats,
        action=action,
        reward=(action == good).astype(np.float64),
        done=t == H - 1,
        next_index=np.where(t < H - 1, np.arange(rows) + 1, -1),
        propensity=np.full(rows, 1.0 / M),
        pi_log=np.full((rows, M), 1.0 / M, dtype=np.float32),
        episode=episode,
        t=t,
        n_episodes=n,
    )
    return data, good


CFG = dt.DTConfig(d=32, n_layers=2, n_heads=2, dropout=0.0, steps=1200, batch=128, seed=0)


@pytest.fixture(scope="module")
def toy():
    torch.set_num_threads(2)
    train, _ = toy_log(6000, seed=0)
    model, info = dt.fit_dt(train, CFG)
    held, good = toy_log(3000, seed=1)
    return model, info, held, good


def test_sessions_are_laid_out_by_step_with_the_return_still_to_come():
    data, _ = toy_log(5, seed=3)
    short = data.take_episodes(np.array([True, False, True, True, False]))
    ep = dt.episodes_of(short)
    assert ep.feats.shape == (3, H, M, 2) and ep.length.tolist() == [H, H, H]
    assert np.array_equal(ep.row, np.arange(9).reshape(3, H))
    for e in range(3):
        r = short.reward[short.episode == e]
        assert ep.rtg[e].tolist() == [r.sum(), r[1:].sum(), r[2:].sum()]
    assert np.allclose(ep.returns, short.episode_returns())
    # a session that ended early is padded, and the log's horizon sets the width
    cut = Transitions(
        short.feats[:4], short.action[:4], short.reward[:4], np.array([0, 0, 1, 1], bool),
        np.array([1, 2, -1, -1]), short.propensity[:4], short.pi_log[:4],
        np.array([0, 0, 0, 1]), np.array([0, 1, 2, 0]), 2, {"horizon": 5},
    )  # fmt: skip
    ep = dt.episodes_of(cut)
    assert ep.feats.shape[:2] == (2, 5) and ep.length.tolist() == [3, 1]
    assert ep.row[1].tolist() == [3, -1, -1, -1, -1] and ep.rtg[1, 1:].tolist() == [0, 0, 0, 0]


def test_top_sessions_hold_the_asked_share_of_steps_and_the_best_returns():
    data, _ = toy_log(2000, seed=4)
    returns = data.episode_returns()
    top = dt.top_sessions(data, 0.25)
    assert abs(len(top) / len(data) - 0.25) < 0.01
    kept = top.episode_returns()
    assert kept.min() >= np.sort(returns)[::-1][top.n_episodes - 1]
    assert kept.mean() > returns.mean() + 0.5
    assert len(dt.top_sessions(data, 1.0)) == len(data)
    with pytest.raises(ValueError):
        dt.top_sessions(data, 0.0)


def test_the_model_does_what_the_asked_return_requires(toy):
    model, info, held, good = toy
    assert info["loss"] < info["first_loss"] and info["return_scale"] == 3.0 and info["horizon"] == H
    rows = np.arange(len(held))
    first = held.t == 0

    def p_good(target: float) -> np.ndarray:
        policy = dt.DTPolicy(model, target, epsilon=0.01)
        return policy.on_log(held)[rows, good]

    assert p_good(3.0).mean() > 0.95  # every request must pay
    assert p_good(0.0).mean() < 0.05  # none may
    # asked for 1 of 3: a third of the sessions of the log with that return began with the good one
    assert abs(p_good(1.0)[first].mean() - 1 / 3) < 0.08
    assert abs(p_good(2.0)[first].mean() - 2 / 3) < 0.08


def test_the_target_is_reduced_by_what_was_received(toy):
    model, _, held, good = toy
    p = dt.DTPolicy(model, 1.0, epsilon=0.01).on_log(held)[np.arange(len(held)), good]
    ep = dt.episodes_of(held)
    paid_first = ep.reward[:, 0] == 1.0
    second = ep.row[:, 1]
    # the one asked for has been received: nothing more is wanted
    assert p[second[paid_first]].mean() < 0.06
    # two requests without it: the last one has to pay
    nothing_yet = (ep.reward[:, 0] == 0.0) & (ep.reward[:, 1] == 0.0)
    assert p[ep.row[nothing_yet, 2]].mean() > 0.94


def test_without_the_return_token_the_model_is_a_behaviour_cloner():
    torch.set_num_threads(2)
    train, _ = toy_log(6000, seed=0)
    model, info = dt.fit_dt(train, dt.DTConfig(d=32, dropout=0.0, steps=400, conditioned=False))
    held, good = toy_log(1000, seed=2)
    rows = np.arange(len(held))
    low = dt.DTPolicy(model, 0.0, epsilon=0.01).on_log(held)
    high = dt.DTPolicy(model, 3.0, epsilon=0.01).on_log(held)
    assert np.allclose(low, high)  # the asked return is not read
    assert abs(high[rows, good].mean() - 1 / 3) < 0.05  # the log was uniform
    assert info["conditioned"] is False


def test_a_step_is_not_told_what_comes_after_it(toy):
    model, _, held, _ = toy
    ep = dt.episodes_of(held)
    feats, action, rtg = ep.feats[:64].copy(), ep.action[:64].copy(), ep.rtg[:64].copy()
    base = model.logits(feats, action, rtg)
    feats[:, 2] += 5.0  # the last request's pool
    action[:, 1:] = (action[:, 1:] + 1) % M  # what was shown at the second and third
    rtg[:, 2] -= 7.0
    changed = model.logits(feats, action, rtg)
    assert np.allclose(base[:, 0], changed[:, 0], atol=1e-6)  # the first request saw none of it
    assert np.allclose(base[:, 1], changed[:, 1], atol=1e-6)  # nor the second its own action
    assert not np.allclose(base[:, 2], changed[:, 2], atol=1e-3)


def test_policy_keeps_a_floor_and_refuses_to_guess_the_session(toy):
    model, _, held, _ = toy
    for greedy in (False, True):
        p = dt.DTPolicy(model, 3.0, epsilon=0.06, greedy=greedy).on_log(held)
        assert np.allclose(p.sum(axis=1), 1.0) and p.min() >= 0.06 / M - 1e-12
    assert np.isclose(
        dt.DTPolicy(model, 3.0, epsilon=0.06, greedy=True).on_log(held).max(), 1 - 0.06 + 0.06 / M
    )
    with pytest.raises(ValueError):
        dt.DTPolicy(model, 3.0, epsilon=0.0)
    policy = dt.DTPolicy(model, 3.0)
    with pytest.raises(ValueError):
        policy.probs(held.feats[:4], None)  # no session to condition on
    policy.probs(held.feats[:4], {"t": 0})
    with pytest.raises(RuntimeError):
        policy.probs(held.feats[:4], {"t": 1})  # the outcome of the first request was never reported


def test_played_in_the_simulator_the_policy_is_the_one_replayed_on_its_own_log():
    torch.set_num_threads(2)
    world = World.synthetic(n_items=400, seed=0)
    env = make_env(world, "base", n_users=300, slate_size=1, n_candidates=10, horizon=6)
    logger = LoggingPoolPolicy(
        SlatePolicy(category_scorer(world.public), ExploreConfig(temperature=3.0, epsilon=0.3), 1)
    )
    log = rollout(env, logger, 900, seed=1, record=True).transitions
    model, info = dt.fit_dt(log, dt.DTConfig(d=32, steps=150, seed=1))
    assert info["horizon"] == 6
    policy = dt.DTPolicy(model, float(log.episode_returns().max()), epsilon=0.05, name="dt")
    played = rollout(env, policy, 700, seed=2, record=True)  # three batches: the session memory is reset
    mine = played.transitions
    assert mine.meta["policy"] == "dt" and len(played.returns) == 700
    replayed = policy.on_log(mine)
    assert np.allclose(replayed, mine.pi_log, atol=1e-5)
    assert np.allclose(mine.propensity, replayed[np.arange(len(mine)), mine.action], atol=1e-5)
