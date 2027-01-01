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

from dataclasses import dataclass, field, replace
from typing import Any, Protocol

import numpy as np

from reco.rl.policy_gradient import PG_FEATURES, policy_features
from reco.sim.env import SlateEnv
from reco.sim.policies import SlatePolicy
from reco.sim.world import PublicItems

SESSION_FEATURES = (*PG_FEATURES, "category_shown", "category_shown_share", "step", "session_clicks")
# What a one-slot request produced, recorded per request next to the reward. `new_category`: the item's
# level-1 category had not been shown in this session. `tail`: the item is outside the most popular
# HEAD_SHARE of the catalog. Both are functions of the session features and the action. `shown` is 1
# for every request, so that a share of the session can be written as a sum.
SIGNALS = ("click", "cart", "purchase", "revenue", "new_category", "tail", "shown")
HEAD_SHARE = 0.2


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
    """A stochastic policy over the candidate pool of one-slot requests.

    A policy that depends on what happened earlier in the session (R4) also has
    `observe(action, reward, active)`; `rollout` calls it after every request with the pool index
    that was shown, the reward and who was still in the session. A new batch of sessions is
    recognised by `obs["t"] == 0`.
    """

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


def tail_items(items: PublicItems) -> np.ndarray:
    """[n_items] bool: outside the most popular HEAD_SHARE of the catalog (ties broken by item id)."""
    out = np.ones(items.n_items, dtype=bool)
    out[np.argsort(-items.pop, kind="stable")[: round(HEAD_SHARE * items.n_items)]] = False
    return out


CONTEXT_FEATURES = (
    *SESSION_FEATURES,
    "is_tail",
    "is_new_category",
    "pool_tail_share",
    "pool_new_category_share",
    "pool_tail_and_new_share",
    "pool_same_category_share",
    "pool_same_category_tail_share",
    "categories_shown",
)


def context_features(
    obs: dict[str, Any], items: PublicItems, shown: np.ndarray, clicks: np.ndarray, horizon: int
) -> np.ndarray:
    """`session_features` plus what a value function needs to see of the rest of the request and of
    the session, [B, M, len(CONTEXT_FEATURES)]: whether the candidate is a long-tail item and whether
    its category is new to the session (the two constrained signals, exactly), the share of the
    pool that is each and both, how much of the pool (and of its long-tail items) shares the
    candidate's category, and how many distinct categories the session has shown. All observable.

    A network that sees one candidate at a time cannot otherwise tell a request with many new
    categories left from one with none, and that decides what later requests can deliver."""
    base = session_features(obs, items, shown, clicks, horizon)
    cand = np.asarray(obs["candidates"], dtype=np.int64)
    rows = np.arange(len(cand))[:, None]
    tail = tail_items(items)[cand].astype(np.float64)
    cat = items.cat_l1[cand]
    new = (shown[rows, cat] == 0.0).astype(np.float64)
    same = (cat[:, :, None] == cat[:, None, :]).astype(np.float64)  # [B, M, M]: shares a category
    m = cand.shape[1]
    extra = np.stack(
        [
            tail,
            new,
            np.broadcast_to(tail.mean(axis=1, keepdims=True), cand.shape),
            np.broadcast_to(new.mean(axis=1, keepdims=True), cand.shape),
            np.broadcast_to((tail * new).mean(axis=1, keepdims=True), cand.shape),
            same.sum(axis=2) / m,  # showing this candidate makes that much of a like pool "seen"
            (same * tail[:, None, :]).sum(axis=2) / m,
            np.broadcast_to(np.log1p((shown > 0).sum(axis=1))[:, None], cand.shape),
        ],
        axis=2,
    )
    return np.concatenate([base, extra], axis=2).astype(np.float32)


FEATURE_SETS = {
    "session": (session_features, SESSION_FEATURES),
    "context": (context_features, CONTEXT_FEATURES),
}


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
    signals: dict[str, np.ndarray] = field(default_factory=dict)  # [n] each, see SIGNALS

    def __len__(self) -> int:
        return len(self.action)

    @property
    def start(self) -> np.ndarray:
        return self.t == 0

    def with_reward(self, reward: np.ndarray) -> Transitions:
        """The same log with another reward per request (the arrays are shared, not copied)."""
        reward = np.asarray(reward, dtype=np.float64)
        if reward.shape != self.reward.shape:
            raise ValueError(f"reward must have shape {self.reward.shape}; got {reward.shape}")
        return replace(self, reward=reward)

    def episode_returns(self, gamma: float = 1.0) -> np.ndarray:
        """Discounted return of every logged session."""
        out = np.zeros(self.n_episodes)
        np.add.at(out, self.episode, self.reward * np.power(gamma, self.t))
        return out

    def split(self, share: float = 0.5) -> tuple[Transitions, Transitions]:
        """Two logs made of the first `share` of the sessions and of the rest (sessions are i.i.d.)."""
        cut = round(share * self.n_episodes)
        first = np.arange(self.n_episodes) < cut
        return self.take_episodes(first), self.take_episodes(~first)

    def take_episodes(self, keep: np.ndarray) -> Transitions:
        """The log of the sessions marked in `keep` ([n_episodes] bool), renumbered from 0 in their
        old order. Whole sessions only, so the pointers to the next request stay valid."""
        keep = np.asarray(keep, dtype=bool)
        if keep.shape != (self.n_episodes,):
            raise ValueError(f"keep must have shape ({self.n_episodes},); got {keep.shape}")
        mask = keep[self.episode]
        new_row = np.cumsum(mask) - 1
        new_episode = np.cumsum(keep) - 1
        nxt = np.where(self.next_index >= 0, new_row[np.maximum(self.next_index, 0)], -1)[mask]
        return Transitions(
            self.feats[mask],
            self.action[mask],
            self.reward[mask],
            self.done[mask],
            nxt,
            self.propensity[mask],
            self.pi_log[mask],
            new_episode[self.episode[mask]],
            self.t[mask],
            int(keep.sum()),
            dict(self.meta),
            self.simulated,
            {k: v[mask] for k, v in self.signals.items()},
        )


@dataclass
class RolloutResult:
    returns: np.ndarray  # [episodes] undiscounted return
    discounted: np.ndarray  # [episodes]
    lengths: np.ndarray  # [episodes]
    transitions: Transitions | None = None
    totals: dict[str, np.ndarray] = field(
        default_factory=dict
    )  # [episodes] per signal, summed over the session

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

    def signal_means(self) -> dict[str, dict[str, float]]:
        """Per session: the mean of every signal's total and its standard error."""
        n = len(self.returns)
        return {
            k: {"value": float(v.mean()), "se": float(v.std(ddof=1) / np.sqrt(n))}
            for k, v in self.totals.items()
        }


def rollout(
    env: SlateEnv,
    policy: PoolPolicy,
    n_episodes: int,
    seed: int = 0,
    gamma: float = 1.0,
    record: bool = False,
    features: str = "session",
) -> RolloutResult:
    """Play one-slot sessions with `policy`. With `record` the transitions are kept (a log); without,
    only the returns are (the true value of the policy, by Monte Carlo). `features` names the feature
    set the policy is given and the log stores (`FEATURE_SETS`)."""
    items = env.world.public
    feature_fn, feature_names = FEATURE_SETS[features]
    rng = np.random.default_rng(seed)
    rets, discs, lens = [], [], []
    rec: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("feats", "action", "reward", "done", "propensity", "pi_log", "episode", "t", "row_user")
    }
    sig_rows: dict[str, list[np.ndarray]] = {k: [] for k in SIGNALS}
    sig_totals: dict[str, list[np.ndarray]] = {k: [] for k in SIGNALS}
    in_tail = tail_items(items)
    observe = getattr(policy, "observe", None)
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
        sums = {k: np.zeros(b) for k in SIGNALS}
        prev_row = np.full(b, -1, dtype=np.int64)
        while obs["active"].any():
            active = obs["active"]
            t = int(obs["t"])
            feats = feature_fn(obs, items, shown, clicks, env.horizon)
            probs = policy.probs(feats, obs)
            cdf = np.cumsum(probs, axis=1)
            u = (1.0 - rng.random(b)) * cdf[:, -1]
            action = np.minimum((cdf < u[:, None]).sum(axis=1), probs.shape[1] - 1)
            cand = np.asarray(obs["candidates"], dtype=np.int64)
            chosen = cand[np.arange(b), action]
            obs, reward, _, _, info = env.step(chosen[:, None])
            if observe is not None:
                observe(action, reward, active)
            total += reward
            disc += reward * gamma**t
            steps += active
            signal = {
                "click": info["click"][:, 0],
                "cart": info["cart"][:, 0],
                "purchase": info["purchase"][:, 0],
                "revenue": info["revenue"][:, 0],
                "new_category": active & (shown[np.arange(b), items.cat_l1[chosen]] == 0.0),
                "tail": active & in_tail[chosen],
                "shown": active,
            }
            for k in SIGNALS:
                sums[k] += signal[k]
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
                for k in SIGNALS:
                    sig_rows[k].append(np.asarray(signal[k][who], dtype=np.float32))
        for k in SIGNALS:
            sig_totals[k].append(sums[k])
        rets.append(total)
        discs.append(disc)
        lens.append(steps)
        done_eps += b
    result = RolloutResult(
        np.concatenate(rets)[:n_episodes],
        np.concatenate(discs)[:n_episodes],
        np.concatenate(lens)[:n_episodes],
        totals={k: np.concatenate(v)[:n_episodes] for k, v in sig_totals.items()},
    )
    if record:
        arr = {k: np.concatenate(v) for k, v in rec.items() if v}
        sig = {k: np.concatenate(v) for k, v in sig_rows.items()}
        next_index = np.full(n_rows, -1, dtype=np.int64)
        for src, dst in next_parts:
            next_index[src] = dst
        keep = arr["episode"] < n_episodes
        if not keep.all():  # drop the surplus sessions of the last batch and re-number the pointers
            new_row = np.cumsum(keep) - 1
            next_index = np.where(next_index >= 0, new_row[np.maximum(next_index, 0)], -1)[keep]
            arr = {k: v[keep] for k, v in arr.items()}
            sig = {k: v[keep] for k, v in sig.items()}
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
                "features": list(feature_names),
                "feature_set": features,
                "head_share": HEAD_SHARE,
            },
            signals=sig,
        )
    return result
