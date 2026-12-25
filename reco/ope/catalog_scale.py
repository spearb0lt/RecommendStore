"""Off-policy evaluation when the action space is the whole catalog. SIMULATED DATA.

The benchmark of `reco.ope.experiments` evaluates policies that choose from a pool of 20 candidates.
A recommender chooses from the catalog. Saito and Joachims (ICML 2022, arXiv 2202.06317) show what
that does to importance weighting and what an action embedding buys:

    IPS    (1/n) sum_i  pi(a_i | x_i) / pi_0(a_i | x_i)  r_i            needs common support over actions
    MIPS   (1/n) sum_i  p(e_i | x_i, pi) / p(e_i | x_i, pi_0)  r_i      their section 3

MIPS needs common support over embeddings only (Assumption 3.1) and is unbiased when the action
affects the reward only through its embedding (Assumption 3.2, "no direct effect"). When it does
not, the bias is their Theorem 3.5; the variance is never above that of IPS (Theorem 3.6). A
coarser embedding lowers the variance and raises the bias, so the embedding is a choice (their
section 3.2).

What is run here. One item is shown per request, chosen from `n_actions` catalog items; the
reward is a click with the simulator's true probability. The two policies are the benchmark's
(logging: popularity; target: popularity inside the shopper's categories), each drawing from its own
ranking by the store's rule, (1 - epsilon) * softmax(-rank / temperature) + epsilon / n. The
embeddings are deterministic codes of the item (its category, a cluster of its text vector), so
p(e | x, pi) is the sum of pi over the items with that code and is computed exactly: this is the
paper's "MIPS (true)", with nothing to estimate.

Because both policies and the reward model are known, the mean and the variance of IPS, clipped IPS
and MIPS are computed in closed form for a fixed population of shoppers:

    E[w r]   = mean_x sum_a pi_0(a|x) w(x,a) q(x,a)
    E[(w r)^2] = mean_x sum_a pi_0(a|x) w(x,a)^2 q(x,a)          (r is 0 or 1)

so bias and RMSE at any log size follow without sampling. Logs are sampled as well, for SNIPS
(a ratio, no closed form) and as a check of the closed forms.

Three designs:
    full support   the exploration pool is the whole action set, so every action has probability
                   of at least epsilon / n under the logging policy. IPS is unbiased; its weights grow
                   with n.
    mediated       the same, in a world changed so that Assumption 3.2 holds for one embedding: the
                   click probability of an item is replaced by the mean over the items that share
                   its code. This is the control: MIPS with that embedding must have no bias, and
                   the paper's result (the gain over IPS grows with the number of actions) must
                   appear if the code is right.
    the store's    the engine's rule: only the top `pool` (60) of a policy's own ranking can be
                   shown. At catalog scale the target's choices are mostly outside the logging
                   policy's 60, so IPS has no support there and is biased whatever the log size.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.explore.sampler import ExploreConfig
from reco.ope import propensity as pp
from reco.ope.experiments import BENCH_LOGGING, BENCH_TARGET
from reco.sim import behavior as bh
from reco.sim.policies import Scorer, category_scorer, popularity_scorer
from reco.sim.variants import behavior_for
from reco.sim.world import Users, World

RESULT_PATH = config.ARTIFACTS / "ope" / "catalog_scale.json"
LAB_DIR = config.ARTIFACTS / "lab"
SECTION_ID = "catalog_scale"
EMBEDDING_LABELS = {
    "text_16": "16 clusters of the product text",
    "category": "category",
    "shelf": "shelf (leaf category)",
    "text_256x256": "pairs of 256 text clusters",
}
ITEM = "item"  # the finest embedding: the item itself, which is IPS


@dataclass(frozen=True)
class Setup:
    n: int = 10_000  # rows of one log
    reps: int = 200  # sampled logs per design
    population: int = 2_000  # shoppers; a log draws its contexts from them uniformly
    clip: float = 10.0
    logging: ExploreConfig = BENCH_LOGGING
    target: ExploreConfig = BENCH_TARGET
    chunk: int = 32  # shoppers scored at once; memory is about chunk * n_actions * 400 bytes


@dataclass
class _Moments:
    """Running sums over shoppers of the exact first and second moment of one weighted estimator."""

    first: float = 0.0
    second: float = 0.0
    max_weight: float = 0.0

    def add(self, pi0: np.ndarray, w: np.ndarray, q: np.ndarray) -> None:
        self.first += float((pi0 * w * q).sum())
        self.second += float((pi0 * w * w * q).sum())
        self.max_weight = max(self.max_weight, float(w[pi0 > 0].max()))


@dataclass
class _Groups:
    """Columns of an action set sorted by embedding code, for row-wise sums per code."""

    order: np.ndarray
    starts: np.ndarray
    group_of: np.ndarray  # [actions] dense group index of each action
    n_groups: int = field(init=False)

    def __post_init__(self) -> None:
        self.n_groups = len(self.starts)

    @classmethod
    def of(cls, codes: np.ndarray) -> _Groups:
        _, dense = np.unique(np.asarray(codes), return_inverse=True)
        order = np.argsort(dense, kind="stable")
        starts = np.flatnonzero(np.diff(dense[order], prepend=-1))
        return cls(order, starts, dense)

    def marginal(self, pi: np.ndarray) -> np.ndarray:
        """[B, actions] action probabilities to [B, actions]: the probability of each action's code."""
        sums = np.add.reduceat(pi[:, self.order], self.starts, axis=1)
        return sums[:, self.group_of]

    def mean(self, values: np.ndarray) -> np.ndarray:
        """[B, actions] values to [B, actions]: the mean over the actions that share the code."""
        size = np.diff(np.append(self.starts, len(self.order)))
        return (np.add.reduceat(values[:, self.order], self.starts, axis=1) / size)[:, self.group_of]


def _slice(users: Users, idx: np.ndarray) -> Users:
    return Users(**{f.name: getattr(users, f.name)[idx] for f in dataclasses.fields(Users)})


def _distribution(scorer: Scorer, obs: dict[str, Any], explore: ExploreConfig) -> np.ndarray:
    scores = pp.ordinal_scores(scorer.score(obs))
    eligible = pp.top_pool(scores, explore.pool_size(1, scores.shape[1]))
    return pp.first_position_distribution(scores, explore, eligible)


def marginal_weights(pi_target: np.ndarray, pi_log: np.ndarray, groups: _Groups) -> np.ndarray:
    """w(x, e(a)) for every action, [B, actions]: zero where the logging policy never shows the code."""
    num, den = groups.marginal(pi_target), groups.marginal(pi_log)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 0)


def evaluate(
    world: World,
    actions: np.ndarray,
    embeddings: dict[str, np.ndarray],
    setup: Setup | None = None,
    full_support: bool = True,
    seed: int = 0,
    mediated: str | None = None,
) -> dict[str, Any]:
    """Exact moments and sampled logs for one action set.

    `actions` are catalog item ids; `embeddings` maps a name to one integer code per catalog item.
    `mediated` names an embedding through which alone the action is made to affect the click.
    """
    setup = setup or Setup()
    actions = np.asarray(actions, dtype=np.int64)
    n_actions = len(actions)
    rng = np.random.default_rng(seed)
    cfg = behavior_for(world, "base")
    users = world.sample_users(setup.population, np.random.default_rng(seed + 1))
    pool = n_actions if full_support else None
    explore_log = dataclasses.replace(setup.logging, pool=pool) if pool else setup.logging
    explore_tgt = dataclasses.replace(setup.target, pool=pool) if pool else setup.target
    scorer_log, scorer_tgt = popularity_scorer(world.public), category_scorer(world.public)
    groups = {name: _Groups.of(np.asarray(codes)[actions]) for name, codes in embeddings.items()}

    names = ["ips", "clipped_ips", *[f"mips:{g}" for g in groups]]
    moments = {name: _Moments() for name in names}
    truth = logging_value = outside = 0.0

    total = setup.reps * setup.n
    user_of = rng.integers(0, setup.population, total)
    by_user = np.argsort(user_of, kind="stable")
    bounds = np.concatenate([[0], np.cumsum(np.bincount(user_of, minlength=setup.population))])
    reward = np.zeros(total, dtype=np.float32)
    weights = {name: np.zeros(total, dtype=np.float32) for name in names if name != "clipped_ips"}

    for start in range(0, setup.population, setup.chunk):
        idx = np.arange(start, min(start + setup.chunk, setup.population))
        part = _slice(users, idx)
        cand = np.broadcast_to(actions, (len(idx), n_actions))
        obs = {"candidates": cand, "history": part.history}
        pi0 = _distribution(scorer_log, obs, explore_log)
        pi1 = _distribution(scorer_tgt, obs, explore_tgt)
        if cfg.examination != "pbm":
            raise ValueError("one item per request is defined for the position-based base behaviour")
        # one item, shown first: examined with probability 1, so a click is the attraction itself.
        # (`click_probabilities` is not used: it reads columns as slate positions.)
        q = bh.sigmoid(bh.attraction_logits(world, part, cand, cfg, slate=False))
        if mediated is not None:
            q = groups[mediated].mean(q)
        shown = pi0 > 0
        w = {"ips": np.divide(pi1, pi0, out=np.zeros_like(pi1), where=shown)}
        for name, g in groups.items():
            w[f"mips:{name}"] = marginal_weights(pi1, pi0, g)
        truth += float((pi1 * q).sum())
        logging_value += float((pi0 * q).sum())
        outside += float((pi1 * ~shown).sum())
        for name, wn in w.items():
            moments[name].add(pi0, wn, q)
        moments["clipped_ips"].add(pi0, np.minimum(w["ips"], setup.clip), q)

        for row, m in enumerate(idx):
            where = by_user[bounds[m] : bounds[m + 1]]
            if len(where) == 0:
                continue
            a = rng.choice(n_actions, size=len(where), p=pi0[row] / pi0[row].sum())
            reward[where] = rng.random(len(where)) < q[row, a]
            for name, wn in w.items():
                weights[name][where] = wn[row, a]

    m = float(setup.population)
    truth, logging_value, outside = truth / m, logging_value / m, outside / m
    r = reward.reshape(setup.reps, setup.n).astype(np.float64)
    sampled = {"logged_mean": r.mean(axis=1)}
    for name, wn in weights.items():
        wr = wn.reshape(setup.reps, setup.n).astype(np.float64)
        sampled[name] = (wr * r).mean(axis=1)
        if name == "ips":
            sampled["clipped_ips"] = (np.minimum(wr, setup.clip) * r).mean(axis=1)
            sampled["snips"] = (wr * r).sum(axis=1) / np.maximum(wr.sum(axis=1), 1e-12)

    estimators: dict[str, dict[str, float]] = {}
    for name, values in sampled.items():
        row: dict[str, float] = {
            "sampled_mean": float(values.mean()),
            "sampled_sd": float(values.std(ddof=1)),
            "sampled_bias": float(values.mean() - truth),
            "sampled_rmse": float(np.sqrt(np.mean((values - truth) ** 2))),
        }
        if name in moments:
            mo = moments[name]
            mean, second = mo.first / m, mo.second / m
            sd = float(np.sqrt(max(second - mean * mean, 0.0) / setup.n))
            row |= {
                "bias": mean - truth,
                "sd": sd,
                "rmse": float(np.sqrt((mean - truth) ** 2 + sd * sd)),
                "max_weight": mo.max_weight,
            }
        estimators[name] = row
    return {
        "n_actions": n_actions,
        "full_support": full_support,
        "mediated": mediated,
        "pool": int(explore_log.pool_size(1, n_actions)),
        "truth": truth,
        "logging_value": logging_value,
        "target_mass_outside_support": outside,
        "codes": {name: g.n_groups for name, g in groups.items()},
        "estimators": estimators,
    }


def text_codes(world: World, seed: int = 0) -> dict[str, np.ndarray]:
    """Clusters of the items' text vectors as embeddings, coarse and fine. Empty when the vectors are
    absent or belong to another catalog."""
    path = config.ARTIFACTS / "embeddings" / "text.npy"
    if not path.is_file():
        return {}
    vectors = np.load(path)
    if len(vectors) != world.n_items:
        return {}
    from reco.models.semantic import kmeans, residual_kmeans

    _, coarse = kmeans(vectors, 16, iters=15, seed=seed)
    _, pair, _ = residual_kmeans(vectors, levels=2, k=256, iters=15, seed=seed)
    return {
        "text_16": coarse.astype(np.int64),
        "text_256x256": pair[:, 0].astype(np.int64) * 256 + pair[:, 1],
    }


def embeddings_for(world: World, seed: int = 0) -> dict[str, np.ndarray]:
    """Embeddings from coarse to fine. The categories are what a policy may see (`World.public`)."""
    text = text_codes(world, seed)
    out: dict[str, np.ndarray] = {}
    if "text_16" in text:
        out["text_16"] = text["text_16"]
    out["category"] = world.item_cat_l1.astype(np.int64)
    out["shelf"] = world.item_cat.astype(np.int64)
    if "text_256x256" in text:
        out["text_256x256"] = text["text_256x256"]
    return out


def run(
    world: World,
    sizes: tuple[int, ...] = (20, 200, 2_000, 20_000),
    setup: Setup | None = None,
    seed: int = 0,
    embeddings: dict[str, np.ndarray] | None = None,
    log: Any = None,
    mediated: str | None = "shelf",
) -> dict[str, Any]:
    """The study: nested action sets up to the whole catalog under full support, the same in the
    control world where clicks depend on the item through `mediated` only, and the store's pool rule
    on the whole catalog."""
    setup = setup or Setup()
    say = log or (lambda _msg: None)
    t0 = time.perf_counter()
    embeddings = embeddings_for(world, seed) if embeddings is None else embeddings
    perm = np.random.default_rng(seed).permutation(world.n_items)
    sizes = tuple(sorted({int(min(s, world.n_items)) for s in sizes} | {world.n_items}))
    rows, control = [], []
    through = mediated if mediated in embeddings else None
    for size in sizes:
        say(f"catalog scale: {size:,} actions, full support")
        rows.append(evaluate(world, np.sort(perm[:size]), embeddings, setup, True, seed))
        if through:
            say(f"catalog scale: {size:,} actions, full support, clicks through '{through}' only")
            control.append(evaluate(world, np.sort(perm[:size]), embeddings, setup, True, seed, through))
    say(f"catalog scale: {world.n_items:,} actions, the store's pool of {setup.logging.pool}")
    store = evaluate(world, np.arange(world.n_items), embeddings, setup, False, seed)
    return {
        "simulated": True,
        "seed": seed,
        "n_items": world.n_items,
        "world": world.meta.get("source", "fitted"),
        "setup": {
            "n": setup.n,
            "reps": setup.reps,
            "population": setup.population,
            "clip": setup.clip,
            "logging": setup.logging.to_json(),
            "target": setup.target.to_json(),
        },
        "embeddings": {name: len(np.unique(codes)) for name, codes in embeddings.items()},
        "sizes": rows,
        "mediated": through,
        "control": control,
        "store_pool": store,
        "seconds": round(time.perf_counter() - t0, 1),
    }


def save(result: dict[str, Any], path: Path | None = None) -> Path:
    path = Path(path or RESULT_PATH)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1, allow_nan=False), encoding="utf-8", newline="\n")
    return path


def load(path: Path | None = None) -> dict[str, Any] | None:
    path = Path(path or RESULT_PATH)
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


# ------------------------------------------------------------------ the Lab section


def _label(name: str) -> str:
    if name.startswith("mips:"):
        key = name.split(":", 1)[1]
        return f"MIPS, {EMBEDDING_LABELS.get(key, key)}"
    return {"ips": "IPS", "clipped_ips": "Clipped IPS", "snips": "SNIPS", "logged_mean": "Mean of the log"}[
        name
    ]


def _rmse(e: dict[str, float]) -> float:
    return e["rmse"] if "rmse" in e else e["sampled_rmse"]


def _bias(e: dict[str, float]) -> float:
    return e["bias"] if "bias" in e else e["sampled_bias"]


def _table(row: dict[str, Any], title: str, caption: str) -> dict[str, Any]:
    from reco.sim import labdoc as ld

    names = [n for n in row["estimators"] if n != "logged_mean"]
    rows = [
        {
            "estimator": _label(n),
            "bias": _bias(row["estimators"][n]) / row["truth"],
            "sd": row["estimators"][n].get("sd", row["estimators"][n]["sampled_sd"]),
            "rmse": _rmse(row["estimators"][n]),
            "max_weight": row["estimators"][n].get("max_weight"),
        }
        for n in names
    ]
    return ld.table(
        [
            ("estimator", "Estimator", "text"),
            ("bias", "Bias, share of the true value", "percent"),
            ("sd", "Standard deviation", "number"),
            ("rmse", "RMSE", "number"),
            ("max_weight", "Largest weight", "number"),
        ],
        rows,
        title=title,
        caption=caption,
    )


def lab_section(result: dict[str, Any]) -> dict[str, Any]:
    """The section of the Lab's off-policy evaluation page."""
    from reco.sim import labdoc as ld

    sizes, control, store, setup = result["sizes"], result["control"], result["store_pool"], result["setup"]
    small, full = sizes[0], sizes[-1]
    e = full["estimators"]
    mips = [n for n in e if n.startswith("mips:")]
    best = min(mips, key=lambda n: e[n]["rmse"])
    xs = [float(r["n_actions"]) for r in sizes]
    shown = ["ips", "snips", "clipped_ips", *mips]
    growth = e["ips"]["rmse"] / small["estimators"]["ips"]["rmse"]
    text = (
        "The benchmark above chooses among 20 candidates. A recommender chooses from the catalog, and importance "
        "weights grow with the number of actions: the logging policy gives most items a probability near "
        "epsilon / n, the target puts real probability on a few of them, and the ratio is large exactly where it "
        "matters. Marginalised IPS (Saito and Joachims, 2022) weights by an embedding of the action instead, here "
        "a deterministic code of the item, so the weight is the ratio of the two policies' probabilities of the "
        "code. It is unbiased only if the item affects the click through the code alone.\n\n"
        f"One item per request, the same two policies as above, each drawing from its own ranking of the whole "
        f"action set; logs of {setup['n']:,} requests. From {small['n_actions']:,} to {full['n_actions']:,} actions the "
        f"error of IPS grows {growth:.0f}-fold, to {e['ips']['rmse']:.3f} against a true value of {full['truth']:.3f}. "
        f"{_label(best)} has an error of {e[best]['rmse']:.3f}, {e['ips']['rmse'] / e[best]['rmse']:.1f} times lower, and is "
        f"{abs(e[best]['bias']) / full['truth']:.0%} {'low' if e[best]['bias'] < 0 else 'high'}: in this world an item "
        "matters beyond its code. Clipping the weights at "
        f"{setup['clip']:g} removes the variance and {abs(e['clipped_ips']['bias']) / full['truth']:.0%} of the value with it."
    )
    blocks: list[dict[str, Any]] = [
        ld.line(
            f"Root-mean-square error of a log of {setup['n']:,} requests",
            "Actions the policies choose from",
            "RMSE",
            [ld.series(_label(n), xs, [_rmse(r["estimators"][n]) for r in sizes]) for n in shown],
            log_x=True,
            reference=(full["truth"], "true value at the whole catalog"),
        ),
        _table(
            full,
            f"The whole catalog ({full['n_actions']:,} actions), every action possible under the logging policy",
            "IPS, clipped IPS and MIPS are exact: both policies and the click model are known, so the mean and the "
            f"variance of each estimate are computed, not sampled. SNIPS is a ratio and comes from {setup['reps']} sampled logs.",
        ),
    ]
    if control:
        through = result["mediated"]
        last = control[-1]["estimators"]
        ratios = [
            (r["estimators"]["ips"]["rmse"] / r["estimators"][f"mips:{through}"]["rmse"]) ** 2
            for r in control
        ]
        lowest = min((n for n in last if n.startswith("mips:")), key=lambda n: last[n]["rmse"])
        coarser = [lowest] if last[lowest]["rmse"] < last[f"mips:{through}"]["rmse"] else []
        blocks += [
            ld.table(
                [
                    ("actions", "Actions", "integer"),
                    ("ips", "IPS, RMSE", "number"),
                    ("mips", f"MIPS by {through}, RMSE", "number"),
                    ("ratio", "MSE of IPS / MSE of MIPS", "number"),
                    ("bias", "MIPS bias", "number"),
                ],
                [
                    {
                        "actions": r["n_actions"],
                        "ips": r["estimators"]["ips"]["rmse"],
                        "mips": r["estimators"][f"mips:{through}"]["rmse"],
                        "ratio": ratio,
                        "bias": r["estimators"][f"mips:{through}"]["bias"],
                    }
                    for r, ratio in zip(control, ratios, strict=True)
                ],
                title=f"Control: a world in which an item affects the click through its {through} only",
                caption="The click probability of an item is replaced by the mean over the items that share its code, "
                "so the estimator's assumption holds by construction. Its bias is then zero and its advantage over "
                "IPS grows with the number of actions, which is the paper's result (their section 4.1.2, in their "
                "synthetic world and with estimated weights: a ratio of 1.38 at 10 actions and 12.38 at 5,000)."
                + (
                    f" A coarser code is biased here and still has the lower error ({_label(coarser[0])}: "
                    f"{last[coarser[0]]['rmse']:.3f} against {last[f'mips:{through}']['rmse']:.3f}), the trade their section 3.2 describes."
                    if coarser
                    else ""
                ),
            )
        ]
    se = store["estimators"]
    least = min((n for n in se if n != "logged_mean"), key=lambda n: _rmse(se[n]))
    blocks += [
        _table(
            store,
            f"The store's own rule: each policy draws from the top {store['pool']} of its ranking",
            f"{store['target_mass_outside_support']:.0%} of the target's probability is on items the logging policy "
            "could never show for that shopper.",
        ),
        ld.note(
            f"Under the engine's pool rule no estimator is right. IPS is {abs(se['ips']['bias']) / store['truth']:.0%} low with "
            f"a largest weight of {se['ips']['max_weight']:.0f} and a small spread, so its interval would be narrow and "
            "wrong: what is missing is the reward of items that were never eligible. The one symptom in the log is "
            f"the mean weight, {1 - store['target_mass_outside_support']:.2f} instead of 1, which is the share of the "
            f"target's probability the log can speak for. The least wrong here is {_label(least)} "
            f"({_bias(se[least]) / store['truth']:+.0%}), which divides by exactly that sum. The store's logs support "
            "off-policy evaluation of policies that re-order the logged pool, which is what the sections above do; a "
            "policy that retrieves different items has to be judged on the temporal split or in an experiment.",
            "warning",
        ),
    ]
    return ld.section(SECTION_ID, "One item from the whole catalog", text, blocks)


def update_lab_document(result: dict[str, Any], lab_dir: Path | None = None) -> Path | None:
    """Put the section into an existing artifacts/lab/ope.json, replacing an earlier one. The page
    builder (`reco.ope.report.build`) adds it too when the result file exists. Returns None when
    there is no page to update."""
    path = Path(lab_dir or LAB_DIR) / "ope.json"
    if not path.is_file():
        return None
    doc = json.loads(path.read_text(encoding="utf-8"))
    sections = [sec for sec in doc["data"]["sections"] if sec["id"] != SECTION_ID]
    at = next((i for i, sec in enumerate(sections) if sec["id"] in ("obd", "method")), len(sections))
    from reco.sim.labdoc import _clean

    sections.insert(at, _clean(lab_section(result)))
    doc["data"]["sections"] = sections
    path.write_text(json.dumps(doc, indent=1, allow_nan=False), encoding="utf-8")
    return path
