"""Session logs from the simulator. SIMULATED DATA. NumPy only.

Two views of the same thing, a stochastic logging policy playing whole sessions against shoppers who
get bored and leave (`reco.sim.env.SlateEnv` with a horizon above 1):

`collect_interactions`  what a sequence model trains on (R2): one row per click, with the items the
                        shopper had interacted with before it, and whether the click became a cart
                        and a purchase. This is the shape of a real click log.
`rollout`               what offline RL trains on (R3): one row per request of a one-slot session, with
                        the features of every candidate, the action taken, its exact propensity, the
                        reward, and a pointer to the next request of the same session.

The features of R3 are observable ones only. The session part (how often each category has been
shown, the step, the clicks so far) is tracked from the policy's own actions and the outcomes it saw;
the simulator's patience and exposure state are never read.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol

import numpy as np

from reco.rl.policy_gradient import PG_FEATURES, policy_features
from reco.sim.env import SlateEnv
from reco.sim.policies import SlatePolicy
from reco.sim.world import PublicItems

SESSION_FEATURES = (*PG_FEATURES, "category_shown", "category_shown_share", "step", "session_clicks")


# --------------------------------------------------------------------------------------
# R2: interaction sequences
# --------------------------------------------------------------------------------------


@dataclass
class InteractionLog:
    """One row per click, ordered by session and time. SIMULATED unless `simulated` is False."""

    state: np.ndarray  # [n, L] item ids before the click, oldest first, -1 padded on the left
    item: np.ndarray  # [n] the clicked item
    cart: np.ndarray  # [n] bool
    purchase: np.ndarray  # [n] bool
    session: np.ndarray  # [n] session id
    last: np.ndarray  # [n] bool: the last click of its session
    n_sessions: int = 0
    n_requests: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    simulated: bool = True

    def __len__(self) -> int:
        return len(self.item)

    def next_state(self) -> np.ndarray:
        """The state after each click: the state shifted left with the clicked item appended."""
        out = np.empty_like(self.state)
        out[:, :-1] = self.state[:, 1:]
        out[:, -1] = self.item
        return out

    def take(self, rows: np.ndarray) -> InteractionLog:
        return InteractionLog(
            self.state[rows],
            self.item[rows],
            self.cart[rows],
            self.purchase[rows],
            self.session[rows],
            self.last[rows],
            len(np.unique(self.session[rows])),
            self.n_requests,
            dict(self.meta),
            self.simulated,
        )

    def split(self, fractions: tuple[float, float, float] = (0.8, 0.1, 0.1), seed: int = 0):
        """Random split by session into train, validation and test (the protocol of Xin et al. 2020)."""
        ids = np.unique(self.session)
        rng = np.random.default_rng(seed)
        rng.shuffle(ids)
        a = round(fractions[0] * len(ids))
        b = a + round(fractions[1] * len(ids))
        part = np.full(int(self.session.max()) + 1 if len(self) else 1, 2, dtype=np.int8)
        part[ids[:a]] = 0
        part[ids[a:b]] = 1
        code = part[self.session]
        return tuple(self.take(np.flatnonzero(code == c)) for c in (0, 1, 2))


def collect_interactions(
    env: SlateEnv, policy: SlatePolicy, n_sessions: int, seed: int = 0
) -> InteractionLog:
    """Play `n_sessions` sessions with `policy` and return every click as a row."""
    rng = np.random.default_rng(seed)
    parts: dict[str, list[np.ndarray]] = {
        k: [] for k in ("state", "item", "cart", "purchase", "session", "step", "pos")
    }
    done = 0
    requests = 0
    first = True
    while done < n_sessions:
        obs = env.reset(seed=seed if first else None)
        first = False
        hist = obs["history"].copy()
        step = 0
        while obs["active"].any():
            decision = policy.act(obs, rng)
            requests += int(obs["active"].sum())
            obs, _, _, _, info = env.step(decision.items)
            for j in range(decision.items.shape[1]):  # the shopper's history grows in slate order
                hit = np.flatnonzero(info["click"][:, j])
                if not len(hit):
                    continue
                parts["state"].append(hist[hit].copy())
                parts["item"].append(decision.items[hit, j])
                parts["cart"].append(info["cart"][hit, j])
                parts["purchase"].append(info["purchase"][hit, j])
                parts["session"].append(done + hit)
                parts["step"].append(np.full(len(hit), step))
                parts["pos"].append(np.full(len(hit), j))
                hist[hit, :-1] = hist[hit, 1:]
                hist[hit, -1] = decision.items[hit, j]
            step += 1
        done += env.n_users
    if not parts["item"]:
        raise RuntimeError("the sessions produced no click; log more sessions")
    arr = {k: np.concatenate(v) for k, v in parts.items()}
    keep = arr["session"] < n_sessions
    arr = {k: v[keep] for k, v in arr.items()}
    order = np.lexsort((arr["pos"], arr["step"], arr["session"]))
    arr = {k: v[order] for k, v in arr.items()}
    last = np.ones(len(order), dtype=bool)
    last[:-1] = arr["session"][1:] != arr["session"][:-1]
    return InteractionLog(
        state=arr["state"].astype(np.int32),
        item=arr["item"].astype(np.int32),
        cart=arr["cart"].astype(bool),
        purchase=arr["purchase"].astype(bool),
        session=arr["session"].astype(np.int64),
        last=last,
        n_sessions=n_sessions,
        n_requests=requests,
        meta={
            "simulated": True,
            "variant": env.variant,
            "policy": policy.describe(),
            "slate_size": env.slate_size,
            "n_candidates": env.n_candidates,
            "horizon": env.horizon,
            "seed": seed,
        },
    )


def session_outcomes(
    env: SlateEnv, policy: Any, n_sessions: int, seed: int = 0, items: PublicItems | None = None
) -> dict[str, float]:
    """What whole sessions under `policy` are worth, per session, in every currency at once, plus what
    the shown slates look like. Plain Monte Carlo; `*_se` are standard errors over sessions."""
    from reco.eval.metrics import intra_list_diversity

    rng = np.random.default_rng(seed)
    keys = ("clicks", "carts", "purchases", "revenue", "length")
    totals: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    shown: list[np.ndarray] = []
    ild: list[float] = []
    done = 0
    first = True
    while done < n_sessions:
        obs = env.reset(seed=seed if first else None)
        first = False
        acc = {k: np.zeros(env.n_users) for k in keys}
        while obs["active"].any():
            active = obs["active"]
            decision = policy.act(obs, rng)
            obs, _, _, _, info = env.step(decision.items)
            acc["clicks"] += info["click"].sum(axis=1)
            acc["carts"] += info["cart"].sum(axis=1)
            acc["purchases"] += info["purchase"].sum(axis=1)
            acc["revenue"] += info["revenue"].sum(axis=1)
            acc["length"] += active
            if items is not None:
                shown.append(decision.items[active].ravel())
                if decision.items.shape[1] > 1:
                    ild.append(float(intra_list_diversity(items.cat_l1[decision.items[active]]).mean()))
        for k in keys:
            totals[k].append(acc[k])
        done += env.n_users
    out: dict[str, float] = {"n": float(n_sessions)}
    for k in keys:
        v = np.concatenate(totals[k])[:n_sessions]
        out[k] = float(v.mean())
        out[f"{k}_se"] = float(v.std(ddof=1) / np.sqrt(len(v)))
    if items is not None and shown:
        all_shown = np.concatenate(shown)
        pop_rank = np.empty(items.n_items, dtype=np.int64)
        pop_rank[np.argsort(-items.pop, kind="stable")] = np.arange(1, items.n_items + 1)
        out["shown_coverage"] = float(len(np.unique(all_shown)) / items.n_items)
        out["shown_popularity_rank"] = float(pop_rank[all_shown].mean())
        out["shown_price"] = float(items.price[all_shown].mean())
        out["shown_diversity"] = float(np.mean(ild)) if ild else float("nan")
    return out


# --------------------------------------------------------------------------------------
# R3: one-slot sessions as transitions
# --------------------------------------------------------------------------------------


class PoolPolicy(Protocol):
    """A stochastic policy over the candidate pool of one-slot requests."""

    name: str

    def probs(self, feats: np.ndarray, obs: dict[str, Any]) -> np.ndarray:
        """Distribution over the pool for every request, [B, M]."""
        ...


@dataclass
class LoggingPoolPolicy:
    """A `SlatePolicy` (scorer plus exploration layer) seen as a distribution over the pool."""

    policy: SlatePolicy
    name: str = "logging"

    def probs(self, feats: np.ndarray, obs: dict[str, Any]) -> np.ndarray:
        return self.policy.first_distribution(self.policy.scores(obs))


def session_features(
    obs: dict[str, Any], items: PublicItems, shown: np.ndarray, clicks: np.ndarray, horizon: int
) -> np.ndarray:
    """Features of every candidate in the current session state, [B, M, len(SESSION_FEATURES)].

    shown   [B, n_l1] how many times each level-1 category has been shown in this session
    clicks  [B] clicks so far in this session
    """
    base = policy_features(obs, items)
    cand = np.asarray(obs["candidates"], dtype=np.int64)
    rows = np.arange(len(cand))[:, None]
    count = shown[rows, items.cat_l1[cand]]
    t = float(obs["t"])
    extra = np.stack(
        [
            np.log1p(count),
            count / max(t, 1.0),
            np.full(cand.shape, t / max(horizon, 1)),
            np.broadcast_to(np.log1p(clicks)[:, None], cand.shape),
        ],
        axis=2,
    )
    return np.concatenate([base, extra], axis=2).astype(np.float32)


@dataclass
class Transitions:
    """One row per request of a one-slot session. SIMULATED DATA."""

    feats: np.ndarray  # [n, M, F] float32
    action: np.ndarray  # [n] index into the pool
    reward: np.ndarray  # [n]
    done: np.ndarray  # [n] bool: the session ended with this request (the shopper left, or the horizon)
    next_index: np.ndarray  # [n] row of the session's next request, -1 when done
    propensity: np.ndarray  # [n] the logging policy's probability of the action
    pi_log: np.ndarray  # [n, M] the logging policy's whole distribution
    episode: np.ndarray  # [n]
    t: np.ndarray  # [n] step within the session
    n_episodes: int = 0
    meta: dict[str, Any] = field(default_factory=dict)
    simulated: bool = True

    def __len__(self) -> int:
        return len(self.action)

    @property
    def start(self) -> np.ndarray:
        return self.t == 0

    def episode_returns(self, gamma: float = 1.0) -> np.ndarray:
        """Discounted return of every logged session."""
        out = np.zeros(self.n_episodes)
        np.add.at(out, self.episode, self.reward * np.power(gamma, self.t))
        return out

    def split(self, share: float = 0.5) -> tuple[Transitions, Transitions]:
        """Two logs made of the first `share` of the sessions and of the rest (sessions are i.i.d.)."""
        cut = round(share * self.n_episodes)
        parts = []
        for mask, offset, count in (
            (self.episode < cut, 0, cut),
            (self.episode >= cut, cut, self.n_episodes - cut),
        ):
            new_row = np.cumsum(mask) - 1
            nxt = np.where(self.next_index >= 0, new_row[np.maximum(self.next_index, 0)], -1)[mask]
            parts.append(
                Transitions(
                    self.feats[mask],
                    self.action[mask],
                    self.reward[mask],
                    self.done[mask],
                    nxt,
                    self.propensity[mask],
                    self.pi_log[mask],
                    self.episode[mask] - offset,
                    self.t[mask],
                    count,
                    dict(self.meta),
                    self.simulated,
                )
            )
        return parts[0], parts[1]


@dataclass
class RolloutResult:
    returns: np.ndarray  # [episodes] undiscounted return
    discounted: np.ndarray  # [episodes]
    lengths: np.ndarray  # [episodes]
    transitions: Transitions | None = None

    def summary(self) -> dict[str, float]:
        n = len(self.returns)
        return {
            "return": float(self.returns.mean()),
            "return_se": float(self.returns.std(ddof=1) / np.sqrt(n)),
            "discounted": float(self.discounted.mean()),
            "discounted_se": float(self.discounted.std(ddof=1) / np.sqrt(n)),
            "length": float(self.lengths.mean()),
            "n": float(n),
        }


def rollout(
    env: SlateEnv,
    policy: PoolPolicy,
    n_episodes: int,
    seed: int = 0,
    gamma: float = 1.0,
    record: bool = False,
) -> RolloutResult:
    """Play one-slot sessions with `policy`. With `record` the transitions are kept (a log); without,
    only the returns are (the true value of the policy, by Monte Carlo)."""
    items = env.world.public
    rng = np.random.default_rng(seed)
    rets, discs, lens = [], [], []
    rec: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("feats", "action", "reward", "done", "propensity", "pi_log", "episode", "t", "row_user")
    }
    next_parts: list[tuple[np.ndarray, np.ndarray]] = []
    n_rows = 0
    done_eps = 0
    first = True
    while done_eps < n_episodes:
        obs = env.reset(seed=seed if first else None)
        first = False
        b = env.n_users
        shown = np.zeros((b, items.n_l1), dtype=np.float64)
        clicks = np.zeros(b)
        total, disc, steps = np.zeros(b), np.zeros(b), np.zeros(b)
        prev_row = np.full(b, -1, dtype=np.int64)
        while obs["active"].any():
            active = obs["active"]
            t = int(obs["t"])
            feats = session_features(obs, items, shown, clicks, env.horizon)
            probs = policy.probs(feats, obs)
            cdf = np.cumsum(probs, axis=1)
            u = (1.0 - rng.random(b)) * cdf[:, -1]
            action = np.minimum((cdf < u[:, None]).sum(axis=1), probs.shape[1] - 1)
            cand = np.asarray(obs["candidates"], dtype=np.int64)
            chosen = cand[np.arange(b), action]
            obs, reward, _, _, info = env.step(chosen[:, None])
            total += reward
            disc += reward * gamma**t
            steps += active
            shown[np.flatnonzero(active), items.cat_l1[chosen[active]]] += 1.0
            clicks += info["click"][:, 0]
            if record:
                who = np.flatnonzero(active)
                rows = n_rows + np.arange(len(who))
                linked = prev_row[who] >= 0
                next_parts.append((prev_row[who][linked], rows[linked]))
                prev_row[who] = rows
                n_rows += len(who)
                rec["feats"].append(feats[who])
                rec["action"].append(action[who])
                rec["reward"].append(reward[who])
                rec["done"].append(~obs["active"][who])
                rec["propensity"].append(probs[who, action[who]])
                rec["pi_log"].append(probs[who].astype(np.float32))
                rec["episode"].append(done_eps + who)
                rec["t"].append(np.full(len(who), t))
        rets.append(total)
        discs.append(disc)
        lens.append(steps)
        done_eps += b
    result = RolloutResult(
        np.concatenate(rets)[:n_episodes],
        np.concatenate(discs)[:n_episodes],
        np.concatenate(lens)[:n_episodes],
    )
    if record:
        arr = {k: np.concatenate(v) for k, v in rec.items() if v}
        next_index = np.full(n_rows, -1, dtype=np.int64)
        for src, dst in next_parts:
            next_index[src] = dst
        keep = arr["episode"] < n_episodes
        if not keep.all():  # drop the surplus sessions of the last batch and re-number the pointers
            new_row = np.cumsum(keep) - 1
            next_index = np.where(next_index >= 0, new_row[np.maximum(next_index, 0)], -1)[keep]
            arr = {k: v[keep] for k, v in arr.items()}
        result.transitions = Transitions(
            feats=arr["feats"],
            action=arr["action"].astype(np.int64),
            reward=arr["reward"].astype(np.float64),
            done=arr["done"].astype(bool),
            next_index=next_index,
            propensity=arr["propensity"].astype(np.float64),
            pi_log=arr["pi_log"],
            episode=arr["episode"].astype(np.int64),
            t=arr["t"].astype(np.int64),
            n_episodes=n_episodes,
            meta={
                "simulated": True,
                "variant": env.variant,
                "policy": policy.name,
                "reward": env.reward.name,
                "horizon": env.horizon,
                "n_candidates": env.n_candidates,
                "seed": seed,
                "features": list(SESSION_FEATURES),
            },
        )
    return result
