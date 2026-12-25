"""Drift: has the data moved away from what the models were trained on?

Measures (formulas and sources in docs/mlops.md):

    psi            population stability index of a numeric feature, binned at the reference
                   sample's quantiles: sum over bins of (q - p) * ln(q / p)
    ks             two-sample Kolmogorov-Smirnov: the largest gap D between the two empirical
                   distribution functions, with its asymptotic p-value
    categorical    total variation distance, half the sum of |p - q| over categories, with a
                   chi-square test of homogeneity
    embedding      cosine distance between the two mean vectors, and the held-out AUC of a linear
                   classifier trained to tell the two samples apart (0.5: it cannot)

With hundreds of thousands of rows every p-value is tiny, so no alarm is raised on a p-value
alone. An alarm needs an effect size: PSI at or above `psi_alarm`, or D at or above `ks_alarm`
with p below `alpha`, or total variation at or above `tv_alarm` with p below `alpha`, or an AUC at
or above `auc_alarm`.

The measures sit behind `DriftBackend`, so a library such as Evidently can replace `NativeBackend`
without touching the report. `collect` reads the processed dataset with DuckDB (nothing is loaded
whole into Python) and `build_report` compares the training period with the validation and test
periods.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import yaml
from scipy import stats as sps

from reco import config

PERIODS = ("train", "validation", "test")  # split codes 0, 1, 2
STABLE, MODERATE, SHIFT = "stable", "moderate", "shift"


@dataclass(frozen=True)
class DriftConfig:
    sample_rows: int = 200_000
    bins: int = 10
    psi_alarm: float = 0.25
    psi_moderate: float = 0.10
    ks_alarm: float = 0.10
    tv_alarm: float = 0.10
    alpha: float = 0.01
    auc_alarm: float = 0.70
    embedding_rows: int = 4_000
    seed: int = 20261225

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


def parse_config(doc: Mapping[str, Any] | None) -> DriftConfig:
    raw = dict((doc or {}).get("drift") or {})
    unknown = set(raw) - set(DriftConfig.__dataclass_fields__)
    if unknown:
        raise ValueError(f"drift: unknown keys {sorted(unknown)}")
    cfg = DriftConfig(**raw)
    if cfg.bins < 2 or cfg.sample_rows < 100 or cfg.embedding_rows < 100:
        raise ValueError("drift: bins must be at least 2, sample_rows and embedding_rows at least 100")
    if not 0 < cfg.psi_moderate <= cfg.psi_alarm:
        raise ValueError("drift: psi_moderate must be positive and at most psi_alarm")
    if not 0 < cfg.alpha < 1 or not 0.5 < cfg.auc_alarm <= 1:
        raise ValueError("drift: alpha must be in (0, 1) and auc_alarm in (0.5, 1]")
    return cfg


def load_config(path: Path | None = None) -> DriftConfig:
    path = Path(path or config.CONFIGS / "monitors.yaml")
    if not path.is_file():
        return DriftConfig()
    return parse_config(yaml.safe_load(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ the measures


def psi(reference: np.ndarray, current: np.ndarray, bins: int = 10, eps: float = 1e-4) -> float:
    """Population stability index. Bin edges are the reference sample's quantiles (so each bin holds
    about the same share of the reference); a feature with few distinct values gets fewer bins. An
    empty bin's share is replaced by `eps`, the usual fix for the logarithm."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    if ref.size == 0 or cur.size == 0:
        return float("nan")
    edges = np.unique(np.quantile(ref, np.linspace(0.0, 1.0, bins + 1)[1:-1]))
    p = np.bincount(np.searchsorted(edges, ref, side="right"), minlength=len(edges) + 1) / ref.size
    q = np.bincount(np.searchsorted(edges, cur, side="right"), minlength=len(edges) + 1) / cur.size
    p, q = np.maximum(p, eps), np.maximum(q, eps)
    return float(((q - p) * np.log(q / p)).sum())


def ks(reference: np.ndarray, current: np.ndarray) -> tuple[float, float]:
    """(D, p-value) of the two-sample Kolmogorov-Smirnov test, asymptotic p-value. With ties (counts,
    prices) the p-value is conservative; D itself is still the largest gap between the two curves."""
    result = sps.ks_2samp(np.asarray(reference), np.asarray(current), method="asymp")
    return float(result.statistic), float(result.pvalue)


def categorical(reference: Mapping[Any, float], current: Mapping[Any, float]) -> dict[str, float]:
    """Total variation distance and a chi-square test of homogeneity between two count tables."""
    keys = sorted(set(reference) | set(current), key=str)
    a = np.array([float(reference.get(k, 0.0)) for k in keys])
    b = np.array([float(current.get(k, 0.0)) for k in keys])
    keep = (a + b) > 0
    a, b = a[keep], b[keep]
    if a.sum() == 0 or b.sum() == 0 or len(a) < 2:
        return {"tv": float("nan"), "chi2": float("nan"), "p_value": float("nan"), "dof": 0.0}
    tv = 0.5 * float(np.abs(a / a.sum() - b / b.sum()).sum())
    chi2, p, dof, _ = sps.chi2_contingency(np.vstack([a, b]), correction=False)
    return {"tv": tv, "chi2": float(chi2), "p_value": float(p), "dof": float(dof)}


def cosine_distance(a: np.ndarray, b: np.ndarray) -> float:
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    return float("nan") if denom == 0 else 1.0 - float(a @ b) / denom


def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    """Area under the ROC curve by the rank-sum formula, ties sharing their average rank."""
    labels = np.asarray(labels, dtype=bool)
    n1, n0 = int(labels.sum()), int((~labels).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    ranks = sps.rankdata(scores, method="average")
    return float((ranks[labels].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))


def domain_auc(reference: np.ndarray, current: np.ndarray, seed: int = 0, ridge: float = 1.0) -> float:
    """Held-out AUC of a linear classifier that tries to tell `current` rows from `reference` rows.

    The classifier is a regularised linear discriminant, w = (S + ridge * I)^-1 (mean1 - mean0) on
    standardised features: closed form, deterministic and cheap. It is fitted on one half of the
    rows and scored on the other, both ways, and the two AUCs are averaged, so the number is never
    measured on rows the classifier saw. 0.5 means the samples cannot be told apart."""
    ref = np.asarray(reference, dtype=np.float64)
    cur = np.asarray(current, dtype=np.float64)
    x = np.vstack([ref, cur])
    y = np.concatenate([np.zeros(len(ref), dtype=bool), np.ones(len(cur), dtype=bool)])
    order = np.random.default_rng(seed).permutation(len(x))
    x, y = x[order], y[order]
    half = len(x) // 2
    folds = ((slice(0, half), slice(half, None)), (slice(half, None), slice(0, half)))
    out = []
    for fit, held in folds:
        xf, yf = x[fit], y[fit]
        if yf.all() or not yf.any():
            return float("nan")
        mu, sd = xf.mean(axis=0), xf.std(axis=0)
        sd[sd == 0] = 1.0
        z = (xf - mu) / sd
        diff = z[yf].mean(axis=0) - z[~yf].mean(axis=0)
        centred = z - np.where(yf[:, None], z[yf].mean(axis=0), z[~yf].mean(axis=0))
        cov = centred.T @ centred / max(len(z) - 2, 1)
        w = np.linalg.solve(cov + ridge * np.eye(cov.shape[0]), diff)
        out.append(auc(((x[held] - mu) / sd) @ w, y[held]))
    return float(np.mean(out))


# ------------------------------------------------------------------ results and the backend interface


@dataclass(frozen=True)
class FeatureDrift:
    feature: str
    kind: str  # numeric | categorical | embedding
    reference: str
    current: str
    n_reference: int
    n_current: int
    stats: dict[str, float] = field(default_factory=dict)
    level: str = STABLE  # stable | moderate | shift
    reasons: tuple[str, ...] = ()

    @property
    def alarm(self) -> bool:
        return self.level == SHIFT

    def to_json(self) -> dict[str, Any]:
        return {**asdict(self), "reasons": list(self.reasons), "alarm": self.alarm}


class DriftBackend(Protocol):
    """What the report needs from a drift library. `NativeBackend` is the NumPy / SciPy one."""

    name: str

    def numeric(
        self,
        feature: str,
        reference: np.ndarray,
        current: np.ndarray,
        periods: tuple[str, str],
        cfg: DriftConfig,
    ) -> FeatureDrift: ...

    def categorical(
        self, feature: str, reference: Mapping[Any, float], current: Mapping[Any, float],
        periods: tuple[str, str], cfg: DriftConfig,
    ) -> FeatureDrift: ...  # fmt: skip

    def embedding(
        self, feature: str, reference: np.ndarray, current: np.ndarray, periods: tuple[str, str], cfg: DriftConfig,
        means: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> FeatureDrift: ...  # fmt: skip


class NativeBackend:
    name = "native (NumPy, SciPy)"

    def numeric(
        self,
        feature: str,
        reference: np.ndarray,
        current: np.ndarray,
        periods: tuple[str, str],
        cfg: DriftConfig,
    ) -> FeatureDrift:
        value = psi(reference, current, cfg.bins)
        d, p = ks(reference, current)
        reasons = []
        if value >= cfg.psi_alarm:
            reasons.append(f"PSI {value:.3f} is at or above {cfg.psi_alarm:g}")
        if d >= cfg.ks_alarm and p < cfg.alpha:
            reasons.append(f"KS D {d:.3f} is at or above {cfg.ks_alarm:g} (p below {cfg.alpha:g})")
        level = SHIFT if reasons else (MODERATE if value >= cfg.psi_moderate else STABLE)
        stats = {"psi": value, "ks_d": d, "ks_p": p}
        return FeatureDrift(
            feature, "numeric", *periods, len(reference), len(current), stats, level, tuple(reasons)
        )

    def categorical(
        self, feature: str, reference: Mapping[Any, float], current: Mapping[Any, float],
        periods: tuple[str, str], cfg: DriftConfig,
    ) -> FeatureDrift:  # fmt: skip
        stats = categorical(reference, current)
        reasons = []
        if stats["tv"] >= cfg.tv_alarm and stats["p_value"] < cfg.alpha:
            reasons.append(
                f"total variation {stats['tv']:.3f} is at or above {cfg.tv_alarm:g} (chi-square p below {cfg.alpha:g})"
            )
        level = SHIFT if reasons else (MODERATE if stats["tv"] >= cfg.tv_alarm / 2 else STABLE)
        n_ref, n_cur = int(sum(reference.values())), int(sum(current.values()))
        return FeatureDrift(feature, "categorical", *periods, n_ref, n_cur, stats, level, tuple(reasons))

    def embedding(
        self, feature: str, reference: np.ndarray, current: np.ndarray, periods: tuple[str, str], cfg: DriftConfig,
        means: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> FeatureDrift:  # fmt: skip
        ref_mean, cur_mean = means if means is not None else (reference.mean(axis=0), current.mean(axis=0))
        stats = {
            "cosine_distance": cosine_distance(ref_mean, cur_mean),
            "domain_auc": domain_auc(reference, current, cfg.seed),
        }
        reasons = []
        if stats["domain_auc"] >= cfg.auc_alarm:
            reasons.append(
                f"domain-classifier AUC {stats['domain_auc']:.3f} is at or above {cfg.auc_alarm:g}"
            )
        middle = 0.5 + (cfg.auc_alarm - 0.5) / 2
        level = SHIFT if reasons else (MODERATE if stats["domain_auc"] >= middle else STABLE)
        return FeatureDrift(
            feature, "embedding", *periods, len(reference), len(current), stats, level, tuple(reasons)
        )


# ------------------------------------------------------------------ reading the dataset

NUMERIC = (
    ("item_popularity", "Popularity of the interacted item: its interaction count in the training period"),
    ("price", "Price of the interacted item, in dollars"),
    ("history_length", "Interactions the user already had when this one happened"),
)
CATEGORICAL = (
    ("department", "Department of the interacted item"),
    ("category_l1", "Level-1 category of the interacted item"),
)
EMBEDDING = ("text_embedding", "Text embedding of the interacted item")


@dataclass
class Collected:
    """What `collect` reads: per period, a sample of each numeric feature, exact category counts,
    and (when the embeddings exist) a sample of item vectors with the exact mean vector."""

    numeric: dict[str, dict[str, np.ndarray]]  # feature -> period -> values
    counts: dict[str, dict[str, dict[Any, float]]]  # feature -> period -> category -> interactions
    rows: dict[str, int]  # period -> interactions
    embeddings: dict[str, np.ndarray] = field(default_factory=dict)  # period -> [n, d] sample
    embedding_means: dict[str, np.ndarray] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    dataset_version: str = ""
    cuts: dict[str, str] = field(default_factory=dict)


def _sql_path(path: Path) -> str:
    return str(path).replace("\\", "/").replace("'", "''")


def collect(
    root: Path | None = None, cfg: DriftConfig | None = None, embeddings: Path | None = None
) -> Collected:
    """Read the processed dataset with DuckDB. The interaction file is scanned, never loaded whole
    into Python; what comes back is a sample of `sample_rows` rows per period and small count tables."""
    import duckdb

    cfg = cfg or DriftConfig()
    root = Path(root or config.PROCESSED)
    inter, items = _sql_path(root / "interactions.parquet"), _sql_path(root / "items.parquet")
    out = Collected(
        numeric={name: {} for name, _ in NUMERIC}, counts={name: {} for name, _ in CATEGORICAL}, rows={}
    )
    manifest = root / "manifest.json"
    if manifest.is_file():
        out.dataset_version = str(json.loads(manifest.read_text(encoding="utf-8")).get("dataset_version", ""))
    split = root / "split.json"
    if split.is_file():
        doc = json.loads(split.read_text(encoding="utf-8"))
        out.cuts = {"validation": str(doc.get("t_val", "")), "test": str(doc.get("t_test", ""))}
    with tempfile.TemporaryDirectory(prefix="reco-drift-") as tmp:
        con = duckdb.connect()
        try:
            con.execute("SET threads = 2")
            con.execute("SET memory_limit = '1GB'")
            con.execute(f"SET temp_directory = '{_sql_path(Path(tmp))}'")
            con.execute(
                f"""
                CREATE TEMP TABLE x AS
                SELECT i.split AS split, i.item_idx AS item_idx, it.n_train AS n_train, it.price AS price,
                       it.dept AS dept, it.category_l1_id AS cat_l1, hash(i.user_idx, i.item_idx, i.ts) AS h,
                       row_number() OVER (PARTITION BY i.user_idx ORDER BY i.ts, i.item_idx) - 1 AS history_length
                FROM read_parquet('{inter}') i JOIN read_parquet('{items}') it USING (item_idx)
                """
            )
            for code, period in enumerate(PERIODS):
                out.rows[period] = int(
                    con.execute("SELECT count(*) FROM x WHERE split = ?", [code]).fetchone()[0]
                )
                # A sample that is the same on every run: the rows with the smallest hash of
                # (row key, seed). A reservoir sample is not repeatable across runs once the scan
                # is parallel, even with REPEATABLE.
                sample = con.execute(
                    f"""
                    SELECT item_idx, n_train, price, history_length FROM x WHERE split = {code}
                    ORDER BY hash(h, {int(cfg.seed)}), h, item_idx LIMIT {int(cfg.sample_rows)}
                    """
                ).fetchnumpy()
                out.numeric["item_popularity"][period] = np.asarray(sample["n_train"], dtype=np.float64)
                price = np.asarray(sample["price"], dtype=np.float64)
                out.numeric["price"][period] = price[np.isfinite(price)]
                out.numeric["history_length"][period] = np.asarray(sample["history_length"], dtype=np.float64)
                out.numeric.setdefault("_items", {})[period] = np.asarray(sample["item_idx"], dtype=np.int64)
                for name, column in (("department", "dept"), ("category_l1", "cat_l1")):
                    rows = con.execute(
                        f"SELECT {column}, count(*) FROM x WHERE split = ? GROUP BY 1", [code]
                    ).fetchall()
                    out.counts[name][period] = {k: float(n) for k, n in rows}
            item_counts = con.execute(
                "SELECT split, item_idx, count(*) AS n FROM x GROUP BY 1, 2"
            ).fetchnumpy()
        finally:
            con.close()
    sampled_items = out.numeric.pop("_items")
    _embeddings(out, cfg, embeddings, sampled_items, item_counts)
    return out


def _embeddings(
    out: Collected,
    cfg: DriftConfig,
    path: Path | None,
    sampled_items: dict[str, np.ndarray],
    item_counts: Any,
) -> None:
    path = Path(path or config.ARTIFACTS / "embeddings" / "text.npy")
    meta_path = path.with_suffix(".json")
    if not path.is_file():
        out.notes.append("Embedding drift was not computed: no item text embeddings on this machine.")
        return
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.is_file() else {}
    if out.dataset_version and meta.get("dataset_version") not in (None, out.dataset_version):
        out.notes.append(
            "Embedding drift was not computed: the embeddings belong to another dataset version."
        )
        return
    vectors = np.load(path, mmap_mode="r")
    rng = np.random.default_rng(cfg.seed)
    splits = np.asarray(item_counts["split"])
    idx = np.asarray(item_counts["item_idx"], dtype=np.int64)
    n = np.asarray(item_counts["n"], dtype=np.float64)
    for code, period in enumerate(PERIODS):
        mask = (splits == code) & (idx < vectors.shape[0])
        weights = np.zeros(vectors.shape[0], dtype=np.float64)
        weights[idx[mask]] = n[mask]
        if weights.sum() == 0:
            continue
        total = np.zeros(vectors.shape[1], dtype=np.float64)
        for start in range(0, vectors.shape[0], 8192):  # in chunks: the matrix is never held as float64
            chunk = slice(start, start + 8192)
            total += weights[chunk] @ np.asarray(vectors[chunk], dtype=np.float64)
        out.embedding_means[period] = total / weights.sum()
        pool = sampled_items[period]
        pool = pool[pool < vectors.shape[0]]
        take = rng.choice(len(pool), size=min(cfg.embedding_rows, len(pool)), replace=False)
        out.embeddings[period] = np.asarray(vectors[np.sort(pool[take])], dtype=np.float64)
    if meta.get("model"):
        out.notes.append(
            f"Text embeddings: {meta['model']}, {meta.get('dim', vectors.shape[1])} dimensions, "
            f"built from {meta.get('input', 'item text')}."
        )


# ------------------------------------------------------------------ the report


def compare(
    data: Collected, reference: str, current: str, cfg: DriftConfig, backend: DriftBackend | None = None
) -> list[FeatureDrift]:
    """Every feature of `current` against `reference`."""
    backend = backend or NativeBackend()
    periods = (reference, current)
    out = [
        backend.numeric(name, data.numeric[name][reference], data.numeric[name][current], periods, cfg)
        for name, _ in NUMERIC
        if reference in data.numeric.get(name, {}) and current in data.numeric.get(name, {})
    ]
    out += [
        backend.categorical(name, data.counts[name][reference], data.counts[name][current], periods, cfg)
        for name, _ in CATEGORICAL
        if reference in data.counts.get(name, {}) and current in data.counts.get(name, {})
    ]
    if reference in data.embeddings and current in data.embeddings:
        means = (data.embedding_means[reference], data.embedding_means[current])
        out.append(
            backend.embedding(
                EMBEDDING[0], data.embeddings[reference], data.embeddings[current], periods, cfg, means
            )
        )
    return out


def build_report(
    data: Collected, cfg: DriftConfig | None = None, backend: DriftBackend | None = None
) -> dict[str, Any]:
    """Training period against validation and against test, as a plain dictionary."""
    cfg = cfg or DriftConfig()
    backend = backend or NativeBackend()
    comparisons = {
        current: compare(data, "train", current, cfg, backend) for current in ("validation", "test")
    }
    return {
        "backend": backend.name,
        "config": cfg.to_json(),
        "rows": dict(data.rows),
        "cuts": dict(data.cuts),
        "dataset_version": data.dataset_version,
        "notes": list(data.notes),
        "comparisons": {k: [f.to_json() for f in v] for k, v in comparisons.items()},
        "department_mix": {
            period: _shares(counts) for period, counts in data.counts.get("department", {}).items()
        },
        "quantiles": {
            name: {
                period: [float(q) for q in np.quantile(values, [0.1, 0.25, 0.5, 0.75, 0.9])]
                for period, values in by_period.items()
                if len(values)
            }
            for name, by_period in data.numeric.items()
        },
    }


def _shares(counts: Mapping[Any, float]) -> dict[str, float]:
    total = float(sum(counts.values())) or 1.0
    return {str(k): float(v) / total for k, v in sorted(counts.items(), key=lambda kv: str(kv[0]))}


def _stat(feature: Mapping[str, Any], key: str) -> float | None:
    value = feature["stats"].get(key)
    return None if value is None or not np.isfinite(value) else float(value)


def lab_document(report: Mapping[str, Any]) -> dict[str, Any]:
    """The Lab document `drift` (docs/lab-documents.md)."""
    from reco.ops.labdoc import col, document

    cfg = report["config"]
    labels = dict(NUMERIC) | dict(CATEGORICAL) | {EMBEDDING[0]: EMBEDDING[1]}
    sections = []
    in_alarm: dict[str, list[str]] = {}
    for current, features in report["comparisons"].items():
        in_alarm[current] = [f["feature"] for f in features if f["alarm"]]
        rows = [
            {
                "feature": f["feature"],
                "what": labels.get(f["feature"], ""),
                "psi": _stat(f, "psi"),
                "ks": _stat(f, "ks_d"),
                "tv": _stat(f, "tv"),
                "cos": _stat(f, "cosine_distance"),
                "auc": _stat(f, "domain_auc"),
                "level": f["level"],
                "why": "; ".join(f["reasons"]) or "no threshold crossed",
            }
            for f in features
        ]
        n_ref, n_cur = report["rows"].get("train", 0), report["rows"].get(current, 0)
        sections.append(
            {
                "id": f"train_vs_{current}",
                "title": f"Training period against the {current} period",
                "text": f"{n_ref:,} training interactions against {n_cur:,} {current} interactions"
                + (f" (from {report['cuts'][current]})." if report.get("cuts", {}).get(current) else "."),
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            col("feature", "Feature"),
                            col("what", "What it is"),
                            col("psi", "PSI", "number"),
                            col("ks", "KS D", "number"),
                            col("tv", "Total variation", "number"),
                            col("cos", "Cosine distance of means", "number"),
                            col("auc", "Domain-classifier AUC", "number"),
                            col("level", "Level"),
                            col("why", "Why"),
                        ],
                        "rows": rows,
                        "caption": f"Numeric features: a sample of up to {cfg['sample_rows']:,} interactions per period. "
                        'Category mixes: every interaction. "shift" is the alarm level.',
                    }
                ],
            }
        )
    mix = report.get("department_mix") or {}
    if mix:
        depts = sorted({d for shares in mix.values() for d in shares})
        sections.append(
            {
                "id": "department_mix",
                "title": "Department mix by period",
                "text": "Share of interactions per department. This is the category feature of the tables above, drawn.",
                "blocks": [
                    {
                        "type": "bar",
                        "y_label": "Share of interactions",
                        "categories": depts,
                        "series": [
                            {"name": period, "values": [mix[period].get(d, 0.0) for d in depts]}
                            for period in PERIODS
                            if period in mix
                        ],
                    }
                ],
            }
        )
    quantiles = report.get("quantiles") or {}
    if quantiles:
        rows = [
            {
                "feature": name,
                "period": period,
                **dict(zip(("p10", "p25", "p50", "p75", "p90"), qs, strict=True)),
            }
            for name, by_period in quantiles.items()
            for period, qs in by_period.items()
        ]
        sections.append(
            {
                "id": "quantiles",
                "title": "Quantiles of the numeric features",
                "text": "The same samples the tests ran on, so a reader can see which way a feature moved.",
                "blocks": [
                    {
                        "type": "table",
                        "columns": [col("feature", "Feature"), col("period", "Period")]
                        + [col(q, q, "number") for q in ("p10", "p25", "p50", "p75", "p90")],
                        "rows": rows,
                    }
                ],
            }
        )
    notes = [
        "Item popularity is counted on the training period itself, so the training column is the reference by "
        "construction: later periods contain items that were new or rare during training, and this feature is "
        "expected to move. It is the cold-start problem seen as drift.",
        "History length also moves by construction: with one time cut for all users, a later interaction of the "
        "same user always has a longer history behind it. Its shift says the split is temporal, not that the "
        "users changed. Price and the category mixes carry no such built-in direction.",
        "With this many rows every p-value is tiny. An alarm therefore needs an effect size (PSI, D, total "
        "variation or AUC) to cross its threshold; a small p-value alone raises nothing.",
        "The periods are consecutive slices of one dataset of reviews, not live traffic. The store's own events "
        "are too few to test for drift.",
        *report.get("notes", []),
    ]
    sections.append(
        {
            "id": "method",
            "title": "Thresholds and method",
            "text": "Thresholds are in configs/monitors.yaml (`drift`). Formulas and sources are in docs/mlops.md.",
            "blocks": [
                {
                    "type": "kv",
                    "rows": [
                        ["Backend", str(report.get("backend", ""))],
                        ["PSI", f"moderate from {cfg['psi_moderate']:g}, alarm from {cfg['psi_alarm']:g}; "
                                f"{cfg['bins']} bins at the training sample's quantiles"],
                        ["Kolmogorov-Smirnov", f"alarm when D is at least {cfg['ks_alarm']:g} and p is below {cfg['alpha']:g}"],
                        ["Category mix", f"alarm when the total variation distance is at least {cfg['tv_alarm']:g} "
                                         f"and the chi-square p is below {cfg['alpha']:g}"],
                        ["Embeddings", f"alarm when the domain-classifier AUC is at least {cfg['auc_alarm']:g}; "
                                       f"up to {cfg['embedding_rows']:,} interactions per period. The cosine distance "
                                       "between the mean vectors is reported without a threshold"],
                        ["Seed", str(cfg["seed"])],
                    ],
                },
                *[{"type": "note", "tone": "info", "text": text} for text in notes],
            ],
        }
    )  # fmt: skip
    latest = "test" if "test" in in_alarm else next(iter(in_alarm), "")
    total = len(report["comparisons"].get(latest, []))
    summary = "; ".join(
        f"training against {current}: {len(names)} of {len(report['comparisons'][current])} features shifted"
        + (f" ({', '.join(names)})" if names else "")
        for current, names in in_alarm.items()
    )
    data = {
        "title": "Drift",
        "summary": summary[:1].upper() + summary[1:] + "." if summary else "No comparison could be made.",
        "badges": [{"label": f"dataset {report['dataset_version']}", "tone": "neutral"}]
        if report.get("dataset_version")
        else [],
        "sections": sections,
        # read by the `drift_features_in_alarm` monitor (reco.ops.monitors.drift_reading)
        "monitor": {
            "comparison": f"train vs {latest}",
            "features": total,
            "features_in_alarm": len(in_alarm.get(latest, [])),
            "in_alarm": in_alarm.get(latest, []),
        },
    }
    return document("drift", data)


def synthetic(
    n: int = 5000, shift: float = 0.0, seed: int = 0, dim: int = 8
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Two samples of a small feature set for tests and demonstrations: SIMULATED DATA. `shift` moves
    the second sample (0 leaves both drawn from the same distribution)."""
    out = []
    for k, move in enumerate((0.0, shift)):
        rng = np.random.default_rng([seed, k])
        probs = np.array([0.4, 0.3, 0.2, 0.1])
        if move:
            probs = probs + move * np.array([-0.3, -0.1, 0.1, 0.3])
            probs = np.clip(probs, 0.01, None)
            probs = probs / probs.sum()
        out.append(
            {
                "numeric": rng.lognormal(mean=3.0 + move, sigma=1.0, size=n),
                "category": rng.choice(4, size=n, p=probs),
                "embedding": rng.normal(size=(n, dim)) + move * np.linspace(0.0, 1.0, dim),
            }
        )
    return out[0], out[1]


def counts_of(values: Sequence[Any] | np.ndarray) -> dict[Any, float]:
    keys, n = np.unique(np.asarray(values), return_counts=True)
    return {k.item() if hasattr(k, "item") else k: float(c) for k, c in zip(keys, n, strict=True)}
