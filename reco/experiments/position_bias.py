"""Position bias: the adjacent-swap intervention and the examination curve it identifies.

A shopper clicks what they look at, and they look at the first tiles more than the later ones. Under
the position-based model (Joachims, Swaminathan and Schnabel, WSDM 2017, section 5.1)

    P(click on item d at position k) = p_k * relevance(d)

the examination probabilities p_k cannot be read off click rates by position, because the ranker
puts the more relevant items first: position and relevance are confounded. An intervention breaks
the tie. Joachims et al. swap a landmark position with another one; swapping ADJACENT positions is
the gentler variant of Wang et al. (WSDM 2018, "RandPair"), and it is what runs here:

    with probability `rate` an impression is designated
    one adjacent pair (k, k+1) among the first `top_k` positions is drawn uniformly
    with probability `swap_prob` the two items trade places

Within the designated impressions of a pair the swap is independent of the items, so the same items
are seen at k and at k+1 equally often (after weighting each arm by its own size) and relevance
cancels in the ratio of click rates. That ratio estimates p_{k+1} / p_k; the product of the ratios
down the list estimates p_k / p_1 (the "AdjacentChain" form in Agarwal et al., WSDM 2019). The
curve is identified up to a constant, which is all inverse-examination weighting needs.

The swap is a randomised step AFTER the slate is drawn. What is logged keeps every probability
exact: each item keeps the propensity it was drawn with, and the swap record gives the probability of
the swap decision itself (`log_prob`). Undo the logged swap and the drawn slate is back.
"""

from __future__ import annotations

import dataclasses
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from scipy import stats as sps

SWAP_STREAM = 0x5A17  # the swap has its own random stream, so the slate drawn for a seed is unchanged


@dataclass(frozen=True)
class SwapConfig:
    enabled: bool = False
    rate: float = 0.1  # share of impressions designated for the intervention
    top_k: int = 6  # adjacent pairs are drawn among the first top_k positions
    swap_prob: float = 0.5  # a designated pair trades places with this probability
    surfaces: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not (0.0 <= self.rate <= 1.0):
            raise ValueError("rate must be in [0, 1]")
        if self.top_k < 2:
            raise ValueError("top_k must be at least 2")
        if not (0.0 < self.swap_prob < 1.0):
            raise ValueError("swap_prob must be strictly between 0 and 1")

    def to_json(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "surfaces": list(self.surfaces)}


@dataclass(frozen=True)
class SwapRecord:
    """The swap decision of one impression, as it is logged."""

    designated: bool
    rate: float
    pair: tuple[int, int] | None = None  # 0-based positions (k, k+1)
    swapped: bool = False
    n_pairs: int = 0
    swap_prob: float = 0.5

    @property
    def log_prob(self) -> float:
        """Log-probability of this decision. Added to the slate's log-probability it gives the exact
        log-probability of (slate drawn, swap decision)."""
        if not self.designated:
            return math.log1p(-self.rate)
        q = self.swap_prob if self.swapped else 1.0 - self.swap_prob
        return math.log(self.rate) - math.log(self.n_pairs) + math.log(q)

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"designated": self.designated, "rate": self.rate, "log_prob": self.log_prob}
        if self.designated:
            out |= {
                "pair": list(self.pair or ()),
                "swapped": self.swapped,
                "n_pairs": self.n_pairs,
                "swap_prob": self.swap_prob,
            }
        return out


def draw_swap(cfg: SwapConfig | None, n_items: int, seed: int) -> SwapRecord | None:
    """Decide the intervention for one slate of `n_items`. None when the layer is off for this request
    (nothing is logged then); otherwise a record, designated or not, so the probability of what
    happened can always be recomputed. Deterministic in `seed`."""
    if cfg is None or not cfg.enabled or n_items < 2:
        return None
    n_pairs = min(cfg.top_k, n_items) - 1
    u = np.random.default_rng([SWAP_STREAM, int(seed)]).random(3)
    if not u[0] < cfg.rate:
        return SwapRecord(designated=False, rate=cfg.rate)
    k = min(int(u[1] * n_pairs), n_pairs - 1)
    return SwapRecord(
        designated=True,
        rate=cfg.rate,
        pair=(k, k + 1),
        swapped=bool(u[2] < cfg.swap_prob),
        n_pairs=n_pairs,
        swap_prob=cfg.swap_prob,
    )


def swap_positions(record: SwapRecord | None, n: int) -> np.ndarray:
    """The permutation to apply: displayed[j] = drawn[perm[j]]."""
    perm = np.arange(n)
    if record is not None and record.swapped and record.pair is not None:
        i, j = record.pair
        perm[i], perm[j] = j, i
    return perm


def swap_sampled(sampled: Any, record: SwapRecord | None) -> Any:
    """Apply the swap to a `SampledSlate`: order, propensity and greedy rank move together, so each
    item keeps the propensity it was drawn with."""
    if record is None or not record.swapped:
        return sampled
    perm = swap_positions(record, len(sampled.order))
    return dataclasses.replace(
        sampled,
        order=sampled.order[perm],
        propensity=sampled.propensity[perm],
        greedy_rank=sampled.greedy_rank[perm],
    )


# ------------------------------------------------------------------ the estimator


@dataclass
class SwapCounts:
    """Sufficient statistics of the intervention: per adjacent pair and per arm (column 0 = designated
    and not swapped, column 1 = swapped), the impressions and the clicks at the pair's two positions."""

    n: np.ndarray
    clicks_upper: np.ndarray
    clicks_lower: np.ndarray

    @classmethod
    def empty(cls, n_pairs: int) -> SwapCounts:
        z = np.zeros((n_pairs, 2), dtype=np.int64)
        return cls(z.copy(), z.copy(), z.copy())

    @classmethod
    def from_arrays(
        cls, pair: np.ndarray, swapped: np.ndarray, clicks: np.ndarray, n_pairs: int
    ) -> SwapCounts:
        """`pair` [n] is the upper position of each designated impression's pair, `swapped` [n] the
        coin, `clicks` [n, K] whether each displayed position was clicked."""
        pair = np.asarray(pair, dtype=np.int64)
        arm = np.asarray(swapped, dtype=np.int64)
        clicks = np.asarray(clicks)
        rows = np.arange(len(pair))
        out = cls.empty(n_pairs)
        np.add.at(out.n, (pair, arm), 1)
        np.add.at(out.clicks_upper, (pair, arm), clicks[rows, pair].astype(np.int64))
        np.add.at(out.clicks_lower, (pair, arm), clicks[rows, pair + 1].astype(np.int64))
        return out

    def add(self, pair: int, swapped: bool, clicked_positions: set[int]) -> None:
        """One designated impression from the event log."""
        if not (0 <= pair < len(self.n)):
            return
        arm = int(bool(swapped))
        self.n[pair, arm] += 1
        self.clicks_upper[pair, arm] += pair in clicked_positions
        self.clicks_lower[pair, arm] += (pair + 1) in clicked_positions


@dataclass
class ExaminationCurve:
    """p_k / p_1 for positions 1..K, with a confidence interval, and a power-law summary
    p_k = k^(-eta) fitted to it (the shape Joachims et al. use in their simulations)."""

    relative: list[float]  # [1.0, p_2/p_1, ...]; NaN from the first pair without enough data on
    ci_low: list[float]
    ci_high: list[float]
    ratios: list[float]  # p_{k+1}/p_k per adjacent pair
    n_designated: list[int]  # designated impressions per pair
    eta: float | None
    surface: str | None = None
    notes: list[str] = field(default_factory=list)

    def examination(self, positions: Any) -> np.ndarray:
        """Relative examination probability at 0-based positions. Positions the interventions did not
        reach use the fitted power law; with no fit at all the answer is 1 (no correction)."""
        pos = np.asarray(positions, dtype=np.int64)
        rel = np.asarray(self.relative, dtype=np.float64)
        known = np.where(pos < len(rel), rel[np.minimum(pos, len(rel) - 1)], np.nan)
        fallback = (pos + 1.0) ** (-self.eta) if self.eta is not None else np.ones(pos.shape)
        return np.where(np.isfinite(known) & (known > 0), known, fallback)

    def weights(self, positions: Any, clip: float = 20.0) -> np.ndarray:
        """Inverse-examination weights 1 / (p_k / p_1), capped at `clip`. A click at a position that
        is rarely looked at counts for more, which is what makes click-based training and evaluation
        unbiased under the position-based model (Joachims et al., equation 5)."""
        return np.minimum(1.0 / self.examination(positions), clip)

    def to_json(self) -> dict[str, Any]:
        def clean(xs: list[float]) -> list[float | None]:
            return [float(x) if math.isfinite(x) else None for x in xs]

        return {
            "relative": clean(self.relative),
            "ci_low": clean(self.ci_low),
            "ci_high": clean(self.ci_high),
            "ratios": clean(self.ratios),
            "n_designated": [int(n) for n in self.n_designated],
            "eta": self.eta,
            "surface": self.surface,
            "notes": list(self.notes),
        }

    @classmethod
    def from_json(cls, doc: dict[str, Any]) -> ExaminationCurve:
        def back(xs: list[float | None]) -> list[float]:
            return [float("nan") if x is None else float(x) for x in xs]

        return cls(
            relative=back(doc["relative"]), ci_low=back(doc["ci_low"]), ci_high=back(doc["ci_high"]),
            ratios=back(doc["ratios"]), n_designated=[int(n) for n in doc["n_designated"]], eta=doc.get("eta"),
            surface=doc.get("surface"), notes=list(doc.get("notes", [])),
        )  # fmt: skip

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json(), indent=1), encoding="utf-8", newline="\n")
        return path

    @classmethod
    def load(cls, path: Path) -> ExaminationCurve:
        return cls.from_json(json.loads(Path(path).read_text(encoding="utf-8")))


def examination_curve(
    counts: SwapCounts, alpha: float = 0.05, min_clicks: int = 5, surface: str | None = None
) -> ExaminationCurve:
    """Estimate p_k / p_1 from swap interventions.

    For the pair (k, k+1), with u = not swapped and s = swapped, and click rates per impression of
    each arm:

        p_{k+1} / p_k  =  (rate at k+1 | u  +  rate at k+1 | s) / (rate at k | u  +  rate at k | s)

    Numerator and denominator each see both items of the pair once, so relevance cancels whatever
    the swap probability. With a fair coin this is the ratio of click counts of Wang et al. The
    interval is a delta-method interval on the log scale that treats the four rates as independent
    binomial proportions; the links use disjoint impressions, so their log-variances add down the
    chain. A pair with fewer than `min_clicks` clicks at either position ends the chain: positions
    after it are reported as unknown.
    """
    n = counts.n.astype(np.float64)
    n_pairs = len(n)
    z = float(sps.norm.ppf(1 - alpha / 2))
    ratios, log_var = np.full(n_pairs, np.nan), np.full(n_pairs, np.nan)
    notes: list[str] = []
    for k in range(n_pairs):
        up, low = counts.clicks_upper[k], counts.clicks_lower[k]
        if n[k].min() < 1 or up.sum() < min_clicks or low.sum() < min_clicks:
            notes.append(
                f"positions {k + 1} and {k + 2}: not enough swapped and unswapped impressions with clicks"
            )
            continue
        r_up, r_low = up / n[k], low / n[k]
        num, den = r_low.sum(), r_up.sum()
        ratios[k] = num / den
        log_var[k] = (r_low * (1 - r_low) / n[k]).sum() / num**2 + (r_up * (1 - r_up) / n[k]).sum() / den**2
    log_rel = np.concatenate([[0.0], np.cumsum(np.log(ratios))])  # NaN propagates down the chain
    var_rel = np.concatenate([[0.0], np.cumsum(log_var)])
    half = z * np.sqrt(var_rel)
    relative = np.exp(log_rel)
    # power law through (1, 1): weighted least squares of log p_k on log k
    known = np.isfinite(log_rel[1:])
    eta = None
    if known.any():
        lk = np.log(np.arange(2, n_pairs + 2))[known]
        w = 1.0 / np.maximum(var_rel[1:][known], 1e-12)
        eta = float(-(w * lk * log_rel[1:][known]).sum() / (w * lk * lk).sum())
    return ExaminationCurve(
        relative=[float(x) for x in relative],
        ci_low=[float(x) for x in np.exp(log_rel - half)],
        ci_high=[float(x) for x in np.exp(log_rel + half)],
        ratios=[float(x) for x in ratios],
        n_designated=[int(x) for x in counts.n.sum(axis=1)],
        eta=eta,
        surface=surface,
        notes=notes,
    )


def inverse_examination_weights(curve: ExaminationCurve, positions: Any, clip: float = 20.0) -> np.ndarray:
    """Weights for clicks observed at 0-based `positions`; see `ExaminationCurve.weights`."""
    return curve.weights(positions, clip)
