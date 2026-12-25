"""Training tables for the multi-task ranker: the container, the REES46 benchmark, a planted funnel.

A `FunnelData` holds one row per entry event with nested stage labels and a global temporal split
(0 train, 1 validation, 2 test). Simulated store logs are prepared in `reco.rank.multitask_sim`.

REES46 (benchmark, real data)
-----------------------------
REES46 logs product views, cart additions and purchases. It has no impressions, so nothing in it
says what a shopper was shown and did not open: the click stage cannot be trained on it. The funnel
here is view -> cart -> purchase and a row is the first view of an item in a session.

    cart       a cart or purchase event for that item in that session, at or after the view
    purchase   a purchase event for that item in that session, at or after the view

A purchase without a logged cart event counts as having reached the cart, which keeps the stages
nested (the share is reported in the spec). Purchases with no view in the session have no row.

Leakage rules:

  * A row belongs to the period of its view. An outcome that falls into a later period is not
    counted (and is reported), so a training label never uses an event from after the cut.
  * Item statistics (views, cart rate, purchase rate) count training-period events strictly before
    the row's own view: a training row never sees its own outcome, and validation and test rows see
    the whole training period and nothing later.
  * Vocabularies, price bands and category price levels come from training rows only.
  * User and session features count events strictly before the view. They are the history handed to
    the model, not statistics, so they may come from any period.

DuckDB reads and filters the event file; the counting is a handful of sorts in NumPy (`sum_before`),
which holds one integer per event and so also fits the multi-category month in Colab.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.rank.multitask import BENCHMARK_TASKS, STORE_TASKS, FeatureSpec

ROOT = config.ARTIFACTS / "multitask"
TRAIN, VAL, TEST = 0, 1, 2
SPLIT_NAMES = ("train", "validation", "test")

REES46_CATEGORICAL = ("category", "brand", "department", "price_band", "hour", "weekday")
REES46_DENSE = (
    "log_price",
    "price_vs_category",
    "item_view_share",
    "item_cart_rate",
    "item_purchase_rate",
    "session_events",
    "session_carts",
    "session_seconds",
    "session_same_category",
    "price_vs_session",
    "session_has_views",
    "user_events",
    "user_carts",
    "user_purchases",
    "user_viewed_item",
    "user_carted_item",
)
RATE_PRIOR = 20.0  # pseudo-views behind the smoothed item rates


@dataclass
class FunnelData:
    x: np.ndarray  # [n, C + D] float32: categorical codes, then raw dense features
    y: np.ndarray  # [n, T] uint8, nested: y[:, k] implies y[:, k - 1]
    split: np.ndarray  # [n] int8
    group: np.ndarray  # [n] int64: rows that are resampled together (request, user)
    spec: FeatureSpec
    truth: np.ndarray | None = None  # [n, 2T] float32, simulated data only: true entry-space
    # probabilities, then true conditional probabilities. Never a feature; evaluation only.
    propensity: np.ndarray | None = None  # [n] float32, simulated logs only

    def __len__(self) -> int:
        return len(self.x)

    @property
    def n_tasks(self) -> int:
        return self.y.shape[1]

    def rows(self, *splits: int) -> np.ndarray:
        return np.flatnonzero(np.isin(self.split, splits))

    def summary(self) -> dict[str, Any]:
        out: dict[str, Any] = {"rows": len(self), "clusters": len(np.unique(self.group))}
        for s, name in enumerate(SPLIT_NAMES):
            m = self.split == s
            out[name] = {
                "rows": int(m.sum()),
                **{t: int(self.y[m, k].sum()) for k, t in enumerate(self.spec.tasks)},
            }
        return out

    def check(self) -> FunnelData:
        """The invariants every consumer relies on."""
        n, t = self.y.shape
        assert self.x.shape == (n, self.spec.width), (self.x.shape, self.spec.width)
        assert t == len(self.spec.tasks) and len(self.split) == n and len(self.group) == n
        assert np.isfinite(self.x).all(), "feature rows hold NaN or infinity"
        codes = self.x[:, : self.spec.n_cat]
        assert (codes >= 0).all() and (codes < np.asarray(self.spec.cardinalities)).all(), "code out of range"
        assert (codes == np.rint(codes)).all()
        assert (self.y[:, 1:] <= self.y[:, :-1]).all(), "stage labels are not nested"
        return self

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        arrays = {"x": self.x, "y": self.y, "split": self.split, "group": self.group}
        if self.truth is not None:
            arrays["truth"] = self.truth
        if self.propensity is not None:
            arrays["propensity"] = self.propensity
        np.savez_compressed(path / "data.npz", simulated=np.array(self.spec.simulated), **arrays)
        self.spec.save(path / "spec.json")
        return path

    @classmethod
    def load(cls, path: Path) -> FunnelData:
        path = Path(path)
        spec = FeatureSpec.load(path / "spec.json")
        with np.load(path / "data.npz", allow_pickle=False) as z:
            return cls(
                x=z["x"],
                y=z["y"],
                split=z["split"],
                group=z["group"],
                spec=spec,
                truth=z["truth"] if "truth" in z.files else None,
                propensity=z["propensity"] if "propensity" in z.files else None,
            )


def data_dir(source: str) -> Path:
    return ROOT / source


# --------------------------------------------------------------------------------------
# a planted funnel, for tests and for the notebook's self-test
# --------------------------------------------------------------------------------------


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def synthetic_funnel(
    n: int = 40_000,
    seed: int = 0,
    levels: int = 6,
    shelves: int = 40,
    cross: float = 2.0,
    shared: float = 1.0,
    rates: tuple[float, float, float] = (-1.2, -0.6, 0.0),
) -> FunnelData:
    """A funnel whose true probabilities are known. SYNTHETIC: nothing here describes shoppers.

    Features: categorical `a`, `b` (`levels` each) and `shelf` (`shelves`); dense `d1`..`d4`, standard
    normal. With s_a, s_b fixed random signs per level and u a fixed random effect per shelf:

        click              sigmoid(rates[0] + d1 + shared * u[shelf])
        cart | click       sigmoid(rates[1] + 0.8 * d2 + shared * u[shelf])
        purchase | cart    sigmoid(rates[2] + cross * s_a[a] * s_b[b] + cross * d3 * d4 / 2)

    Purchase given cart depends only on two crosses (categorical x categorical, dense x dense) with no
    main effects, so a model without feature interactions cannot rank it at all. Click and cart share
    the shelf effect, so the cart stage can borrow what the click stage learned about a shelf.
    Rows are independent; the split is by row order (80 / 10 / 10).
    """
    rng = np.random.default_rng(seed)
    s_a = rng.choice([-1.0, 1.0], levels)
    s_b = rng.choice([-1.0, 1.0], levels)
    u = rng.normal(size=shelves)
    a, b = rng.integers(0, levels, n), rng.integers(0, levels, n)
    shelf = rng.integers(0, shelves, n)
    d = rng.normal(size=(n, 4))
    p_click = _sigmoid(rates[0] + d[:, 0] + shared * u[shelf])
    p_cart = _sigmoid(rates[1] + 0.8 * d[:, 1] + shared * u[shelf])
    p_buy = _sigmoid(rates[2] + cross * s_a[a] * s_b[b] + 0.5 * cross * d[:, 2] * d[:, 3])
    click = rng.random(n) < p_click
    cart = click & (rng.random(n) < p_cart)
    buy = cart & (rng.random(n) < p_buy)
    order = np.arange(n)
    spec = FeatureSpec(
        source="synthetic",
        simulated=True,
        tasks=STORE_TASKS,
        entry="synthetic impression",
        cat_names=("a", "b", "shelf"),
        cardinalities=(levels, levels, shelves),
        dense_names=("d1", "d2", "d3", "d4"),
        meta={"generator": "synthetic_funnel", "seed": seed, "cross": cross, "shared": shared},
    )
    return FunnelData(
        x=np.column_stack([a, b, shelf, d]).astype(np.float32),
        y=np.column_stack([click, cart, buy]).astype(np.uint8),
        split=np.where(order < 0.8 * n, TRAIN, np.where(order < 0.9 * n, VAL, TEST)).astype(np.int8),
        group=order.astype(np.int64),
        spec=spec,
        truth=np.column_stack(
            [p_click, p_click * p_cart, p_click * p_cart * p_buy, p_click, p_cart, p_buy]
        ).astype(np.float32),
    ).check()


# --------------------------------------------------------------------------------------
# REES46
# --------------------------------------------------------------------------------------

_EVENTS_SQL = """
SELECT ts, user_id, session_id, item_id,
       (CASE event WHEN 'view' THEN 0 WHEN 'cart' THEN 1 ELSE 2 END)::TINYINT AS kind,
       coalesce(category_id, -1) AS category,
       (hash(coalesce(brand, '')) >> 1)::BIGINT AS brand,
       (hash(coalesce(split_part(category_code, '.', 1), '')) >> 1)::BIGINT AS department,
       coalesce(price, 0)::DOUBLE AS price, split
FROM read_parquet('{path}')
WHERE event IN ('view', 'cart', 'purchase'){sample}
ORDER BY ts, user_id, item_id, kind
"""
VIEW, CART, PURCHASE = 0, 1, 2


def _dense(*keys: np.ndarray) -> np.ndarray:
    """One int64 id per distinct combination of the given key columns."""
    out = np.zeros(len(keys[0]), dtype=np.int64)
    for key in keys:
        uniq, code = np.unique(key, return_inverse=True)
        out = out * len(uniq) + code
    return out


def sum_before(key: np.ndarray, ts: np.ndarray, value: np.ndarray) -> np.ndarray:
    """For every event: the sum of `value` over events with the same key and a strictly earlier time.

    Events of the same key at the same millisecond do not count for each other, so nothing that
    happens "at the same time" as a row can leak into it.
    """
    n = len(ts)
    if n == 0:
        return np.zeros(0)
    order = np.lexsort((ts, key))
    k, t = key[order], ts[order]
    v = np.asarray(value, dtype=np.float64)[order]
    before_all = np.cumsum(v) - v
    index = np.arange(n)
    new_key = np.r_[True, k[1:] != k[:-1]]
    new_time = new_key | np.r_[True, t[1:] != t[:-1]]
    key_start = np.maximum.accumulate(np.where(new_key, index, 0))
    time_start = np.maximum.accumulate(np.where(new_time, index, 0))
    out = np.empty(n)
    out[order] = before_all[time_start] - before_all[key_start]
    return out


def _latest(key: np.ndarray, ts: np.ndarray, lookup: np.ndarray) -> np.ndarray:
    """The latest `ts` among the events with each key, looked up for `lookup` keys (-1 when absent)."""
    if len(key) == 0:
        return np.full(len(lookup), -1, dtype=np.int64)
    order = np.lexsort((ts, key))
    k, t = key[order], ts[order]
    last = np.r_[k[1:] != k[:-1], True]
    keys, times = k[last], t[last]
    pos = np.minimum(np.searchsorted(keys, lookup), len(keys) - 1)
    return np.where(keys[pos] == lookup, times[pos], -1)


def _vocabulary(values: np.ndarray, train: np.ndarray, min_count: int) -> tuple[np.ndarray, int]:
    """Codes 1.. for values seen at least `min_count` times in training rows; 0 for everything else."""
    uniq, inverse = np.unique(values, return_inverse=True)
    counts = np.bincount(inverse[train], minlength=len(uniq))
    keep = counts >= min_count
    code_of = np.zeros(len(uniq), dtype=np.int64)
    code_of[keep] = np.arange(1, int(keep.sum()) + 1)
    return code_of[inverse], int(keep.sum()) + 1


def read_events(
    events: Path, user_sample_pct: int = 100, memory: str = "1GB", threads: int = 2
) -> dict[str, np.ndarray]:
    """The view, cart and purchase events of a benchmark file as arrays, in time order.

    DuckDB reads and filters the Parquet file; strings are reduced to hashes there, so no Python
    string ever exists for an event. `user_sample_pct` keeps a hash sample of users with all their
    events (the rule of `reco.data.benchmarks.rees46`).
    """
    import duckdb

    sample = ""
    if user_sample_pct < 100:
        sample = f" AND ((user_id::HUGEINT * 2654435761) % 4294967296) % 100 < {int(user_sample_pct)}"
    con = duckdb.connect()
    try:
        con.execute(f"SET memory_limit='{memory}'")
        con.execute(f"SET threads={int(threads)}")
        tmp = config.DATA / "interim" / "duckdb_tmp"
        tmp.mkdir(parents=True, exist_ok=True)
        con.execute(f"SET temp_directory='{tmp.as_posix()}'")
        raw = con.execute(_EVENTS_SQL.format(path=Path(events).as_posix(), sample=sample)).fetchnumpy()
    finally:
        con.close()
    return {k: np.ascontiguousarray(np.ma.filled(v, 0)) for k, v in raw.items()}


def rees46_table(
    ev: dict[str, np.ndarray], name: str = "rees46", min_count: int = 20, meta: dict[str, Any] | None = None
) -> FunnelData:
    """The view -> cart -> purchase table from event arrays (see the module docstring for the rules).

    `ev` holds ts (ms), user_id, session_id, item_id, kind (0 view, 1 cart, 2 purchase), category,
    brand, department (any integer ids), price and split, one entry per event.
    """
    ts = np.asarray(ev["ts"], dtype=np.int64)
    kind = np.asarray(ev["kind"], dtype=np.int64)
    split_ev = np.asarray(ev["split"], dtype=np.int8)
    is_view, is_cart, is_buy = kind == VIEW, kind == CART, kind == PURCHASE
    in_train = split_ev == TRAIN
    session = _dense(ev["session_id"])
    item = _dense(ev["item_id"])
    user = _dense(ev["user_id"])
    session_item = _dense(session, item)
    user_item = _dense(user, item)
    session_category = _dense(session, ev["category"])
    everything = np.zeros(len(ts), dtype=np.int64)
    log_price_ev = np.log1p(np.maximum(np.asarray(ev["price"], dtype=np.float64), 0.0))

    # the rows: the first view of every (session, item)
    seen_before = sum_before(session_item, ts, is_view)
    candidates = np.flatnonzero(is_view & (seen_before == 0))
    _, first = np.unique(session_item[candidates], return_index=True)  # ties at one millisecond: keep one
    rows = np.sort(candidates[first])
    if len(rows) == 0:
        raise ValueError("no product views in the events")
    r_ts, r_split, r_key = ts[rows], split_ev[rows], session_item[rows]
    train = r_split == TRAIN

    # outcomes: an event of the same (session, item), in the same period, at or after the view
    period_key = session_item * 3 + split_ev
    t_cart = _latest(period_key[is_cart], ts[is_cart], r_key * 3 + r_split)
    t_buy = _latest(period_key[is_buy], ts[is_buy], r_key * 3 + r_split)
    t_any = _latest(session_item[~is_view], ts[~is_view], r_key)
    purchase = t_buy >= r_ts
    cart_logged = t_cart >= r_ts
    cart = cart_logged | purchase
    censored = (t_any >= r_ts) & (t_any > np.maximum(t_cart, t_buy))  # an outcome in a later period
    bought_pairs = len(np.unique(session_item[is_buy]))

    def at_rows(key: np.ndarray, value: np.ndarray) -> np.ndarray:
        return sum_before(key, ts, value)[rows]

    # item statistics: training-period events strictly before the view
    views = at_rows(item, is_view & in_train)
    all_views = at_rows(everything, is_view & in_train)
    item_carts = at_rows(item, is_cart & in_train)
    item_buys = at_rows(item, is_buy & in_train)
    # history: this session and this user, strictly before the view
    sess_events = at_rows(session, np.ones(len(ts)))
    sess_carts = at_rows(session, is_cart)
    sess_views = at_rows(session, is_view)
    sess_price_sum = at_rows(session, np.where(is_view, log_price_ev, 0.0))
    sess_cat = at_rows(session_category, np.ones(len(ts)))
    order = np.lexsort((ts, session))
    starts = np.r_[True, session[order][1:] != session[order][:-1]]
    sess_start = np.empty(len(ts), dtype=np.int64)
    sess_start[order] = ts[order][np.maximum.accumulate(np.where(starts, np.arange(len(ts)), 0))]
    user_events = at_rows(user, np.ones(len(ts)))
    user_carts = at_rows(user, is_cart)
    user_buys = at_rows(user, is_buy)
    ui_views = at_rows(user_item, is_view)
    ui_carts = at_rows(user_item, is_cart)

    log_price = log_price_ev[rows]
    cat_code, n_cat = _vocabulary(np.asarray(ev["category"])[rows], train, min_count)
    brand_code, n_brand = _vocabulary(np.asarray(ev["brand"])[rows], train, min_count)
    dept_code, n_dept = _vocabulary(np.asarray(ev["department"])[rows], train, min_count)
    edges = np.quantile(log_price[train], np.linspace(0.0, 1.0, 11)[1:-1]) if train.any() else np.zeros(9)
    band = np.searchsorted(edges, log_price, side="right")
    hour = (r_ts // 3_600_000) % 24
    weekday = (r_ts // 86_400_000 + 3) % 7  # 1970-01-01 was a Thursday; 0 = Monday

    # category price level from training rows; categories outside the vocabulary share code 0
    level_sum = np.bincount(cat_code[train], weights=log_price[train], minlength=n_cat)
    level_n = np.bincount(cat_code[train], minlength=n_cat)
    overall = float(log_price[train].mean()) if train.any() else 0.0
    level = np.where(level_n > 0, level_sum / np.maximum(level_n, 1), overall)

    cart_rate0 = float(cart[train].mean()) if train.any() else 0.0
    purchase_rate0 = float(purchase[train].mean()) if train.any() else 0.0
    n_items = max(len(np.unique(item[rows][train])), 1)
    has_views = sess_views > 0
    dense = [
        log_price,
        log_price - level[cat_code],
        np.log((views + 1.0) / (all_views + n_items)) - np.log(1.0 / n_items),
        (item_carts + RATE_PRIOR * cart_rate0) / (views + RATE_PRIOR),
        (item_buys + RATE_PRIOR * purchase_rate0) / (views + RATE_PRIOR),
        np.log1p(sess_events),
        np.log1p(sess_carts),
        np.log1p(np.maximum(r_ts - sess_start[rows], 0) / 1000.0),
        np.log1p(sess_cat),
        np.where(has_views, log_price - sess_price_sum / np.maximum(sess_views, 1.0), 0.0),
        has_views,
        np.log1p(user_events),
        np.log1p(user_carts),
        np.log1p(user_buys),
        ui_views > 0,
        ui_carts > 0,
    ]
    x = np.column_stack([cat_code, brand_code, dept_code, band, hour, weekday, *dense]).astype(np.float32)

    day = 86_400_000
    periods = {}
    for s, label in enumerate(SPLIT_NAMES):
        m = split_ev == s
        if m.any():
            periods[label] = {
                "first": str(np.datetime64(int(ts[m].min()) // day, "D")),
                "last": str(np.datetime64(int(ts[m].max()) // day, "D")),
            }
    spec = FeatureSpec(
        source=name,
        simulated=False,
        tasks=BENCHMARK_TASKS,
        entry="product view (first view of an item in a session)",
        cat_names=REES46_CATEGORICAL,
        cardinalities=(n_cat, n_brand, n_dept, 10, 24, 7),
        dense_names=REES46_DENSE,
        meta={
            "events": {"view": int(is_view.sum()), "cart": int(is_cart.sum()), "purchase": int(is_buy.sum())},
            "min_count": int(min_count),
            "rate_prior": RATE_PRIOR,
            "periods": periods,
            "purchases": int(purchase.sum()),
            "purchases_without_logged_cart": int((purchase & ~cart_logged).sum()),
            "rows_with_outcome_after_period_end": int(censored.sum()),
            "session_items_purchased": int(bought_pairs),
            "session_items_purchased_without_a_row": int(bought_pairs) - int(purchase.sum()),
            "licence": "REES46: free to use with attribution; no standard licence named. Not for git.",
            **(meta or {}),
        },
    )
    return FunnelData(
        x=x,
        y=np.column_stack([cart, purchase]).astype(np.uint8),
        split=r_split.astype(np.int8),
        group=user[rows].astype(np.int64),
        spec=spec,
    ).check()


def prepare_rees46(
    events: Path | None = None,
    name: str = "rees46_electronics",
    out_dir: Path | None = None,
    min_count: int = 20,
    user_sample_pct: int = 100,
    save: bool = True,
) -> FunnelData:
    """Build the view -> cart -> purchase table from a benchmark `events.parquet` and save it.

    `events` defaults to data/benchmarks/<name>/events.parquet, whose `split` column is the global
    temporal split. `user_sample_pct` keeps a hash sample of users (all of a user's events), for a
    machine that cannot hold the whole table.
    """
    events = Path(events) if events is not None else config.DATA / "benchmarks" / name / "events.parquet"
    if not events.is_file():
        raise FileNotFoundError(f"{events} is missing; see docs/data-cards/ for how to prepare `{name}`")
    ev = read_events(events, user_sample_pct)
    data = rees46_table(
        ev, name, min_count, {"events_file": events.name, "user_sample_pct": int(user_sample_pct)}
    )
    if save:
        data.save(Path(out_dir) if out_dir is not None else data_dir(name))
    return data


def write_json(path: Path, payload: Any) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=1, default=float), encoding="utf-8", newline="\n")
    return path
