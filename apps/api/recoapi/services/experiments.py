"""Experiments in the request path and in the Lab.

Request path: which experiment owns a surface, which variant this visitor gets, the exposure row
(written once), the position-swap settings of a surface, and the interleaved slate of an
interleaving experiment. The statistics live in `reco.experiments`; this module owns the database.

Lab: exposure counts, the sample-ratio check and the metric table of each experiment, read from the
event log. Results from real visitors are labelled illustrative: the store has far too little
traffic for them to mean anything.
"""

from __future__ import annotations

import dataclasses
import logging
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

import numpy as np
from sqlalchemy import and_, case, func, select
from sqlalchemy.dialects import postgresql, sqlite
from sqlalchemy.orm import Session

from reco.experiments import ILLUSTRATIVE_LABEL, analysis
from reco.experiments import stats as st
from reco.experiments.assignment import assign
from reco.experiments.config import HOLDOUT, INTERLEAVED, Experiment, ExperimentBook, load_experiments
from reco.experiments.interleaving import NO_TEAM, TEAM_A, credit, team_draft
from reco.experiments.position_bias import ExaminationCurve, SwapConfig, SwapCounts, examination_curve
from reco.serving.engine import RecContext, Slate
from reco.serving.policy import SURFACES, PolicySpec
from recoapi.deps import Visitor
from recoapi.models import Assignment, Impression, Outcome
from recoapi.models import Experiment as ExperimentRow
from recoapi.state import AppState

log = logging.getLogger("recoapi.experiments")

BOOK = "experiments"  # key in AppState.extras; tests put their own book there
SYNCED = "experiments_synced"
INTERLEAVE_STREAM = 0x117E  # the draft's coins come from their own random stream


# ------------------------------------------------------------------ definitions


def book(state: AppState) -> ExperimentBook:
    """The experiment definitions, loaded once per process from configs/experiments.yaml. A broken
    definition is dropped and logged; it never takes a recommendation request down."""
    found = state.extras.get(BOOK)
    if found is None:
        try:
            found = load_experiments(policies=set(state.engine.book.policies), strict=False)
        except Exception as exc:  # unreadable file: run without experiments
            log.warning("experiments are off: could not read the definitions (%s)", type(exc).__name__)
            found = ExperimentBook()
        for problem in found.problems:
            log.warning("experiment definition dropped: %s", problem)
        state.extras[BOOK] = found
    return found


def swap_config(state: AppState, surface: str) -> SwapConfig | None:
    """The position-swap settings for a surface, or None where the intervention does not run."""
    return book(state).swap_for(surface)


def _insert_ignore(db: Session, model: Any, values: dict[str, Any]) -> None:
    """INSERT ... ON CONFLICT DO NOTHING: two first requests of one visitor can race for the row."""
    dialect = db.get_bind().dialect.name
    insert = postgresql.insert if dialect == "postgresql" else sqlite.insert
    db.execute(insert(model).values(**values).on_conflict_do_nothing())


def _row_fields(exp: Experiment) -> dict[str, Any]:
    return {
        "name": exp.name,
        "surface": exp.surfaces[0],  # the table has one surface column; the definition file has them all
        "kind": exp.kind,
        "variants": [{"name": v.name, "policy_id": v.policy, "weight": v.weight} for v in exp.variants],
        "status": exp.status,
        "salt": exp.salt,
        "primary_metric": exp.primary_metric,
    }


def sync(state: AppState) -> bool:
    """Mirror the definitions into the `experiments` table (exposure rows point at it), once per
    process, in a transaction of its own so a request that later fails cannot undo it. Returns
    False if it could not be done; experiments then stay off for that request."""
    if state.extras.get(SYNCED):
        return True
    stamp = datetime.now(UTC)
    try:
        with state.db() as db:
            for exp in book(state).experiments.values():
                fields = _row_fields(exp)
                row = db.get(ExperimentRow, exp.id)
                if row is None:
                    started = stamp if exp.running else None
                    _insert_ignore(
                        db,
                        ExperimentRow,
                        {"id": exp.id, "created_at": stamp, "started_at": started, **fields},
                    )
                    continue
                for key, value in fields.items():
                    if getattr(row, key) != value:
                        setattr(row, key, value)
                if exp.running and (row.started_at is None or row.stopped_at is not None):
                    row.started_at, row.stopped_at = row.started_at or stamp, None
                if exp.status == "stopped" and row.stopped_at is None:
                    row.stopped_at = stamp
            db.commit()
    except Exception as exc:
        log.warning("experiments are off: could not write the definitions (%s)", type(exc).__name__)
        return False
    state.extras[SYNCED] = True
    return True


# ------------------------------------------------------------------ assignment and exposure


@dataclass(frozen=True)
class Enrolment:
    experiment: Experiment
    variant: str  # the logged name: a variant, "interleaved" or "holdout"

    @property
    def tag(self) -> tuple[str, str]:
        return self.experiment.id, self.variant

    @property
    def interleave(self) -> bool:
        return self.variant == INTERLEAVED

    @property
    def policy_id(self) -> str | None:
        """The policy this visitor is served. None for a held-out visitor (the surface default) and
        for an interleaved one (two policies, drafted into one list)."""
        v = self.experiment.variant(self.variant)
        return v.policy if v is not None else None


def enrol(db: Session, state: AppState, me: Visitor, surface: str) -> Enrolment | None:
    """The visitor's place in the running experiment on this surface, if there is one.

    The variant is a pure function of visitor, experiment and salt. The first time a visitor reaches
    an experiment's surface an exposure row is written; after that the row is the record, so a visitor
    keeps their variant even if the weights are edited mid-flight. Exposure is logged when the
    surface is requested, whatever the variant then shows: a trigger that depended on the variant
    would itself unbalance the arms. Crawlers and internal requests are never enrolled.
    """
    exp = book(state).running_on(surface)
    if exp is None or me.is_bot or me.is_internal or not sync(state):
        return None
    row = db.get(Assignment, (exp.id, me.id))
    if row is not None and row.variant in exp.expected_shares:
        return Enrolment(exp, row.variant)
    variant = assign(exp, me.id)
    if row is not None:  # the variant it names no longer exists
        row.variant = variant
    else:
        _insert_ignore(
            db,
            Assignment,
            {
                "experiment_id": exp.id,
                "visitor_id": me.id,
                "variant": variant,
                "assigned_at": datetime.now(UTC),
                "is_simulated": bool(me.user.is_simulated),
            },
        )
    return Enrolment(exp, variant)


# ------------------------------------------------------------------ interleaving in the request path


def interleaved_slate(state: AppState, ctx: RecContext, enrolment: Enrolment) -> Slate:
    """One rail drafted from the experiment's two policies (team-draft interleaving).

    Each policy produces its own sampled slate; the draft takes turns between them. The result is
    not a draw from either policy, so its positions are logged without propensities; both source
    slates, with theirs, go into the impression's `interleave_teams`, next to the team of every
    position."""
    exp = enrolment.experiment
    a, b = exp.variants
    engine = state.engine
    base = dataclasses.replace(ctx, position_swap=None)
    slate_a = engine.recommend(dataclasses.replace(base, policy_id=a.policy))
    slate_b = engine.recommend(dataclasses.replace(base, policy_id=b.policy, seed=slate_a.rng_seed + 1))
    if not slate_a.items and not slate_b.items:
        return slate_a
    k = int(ctx.k or SURFACES[ctx.surface].k)
    rng = np.random.default_rng([INTERLEAVE_STREAM, slate_a.rng_seed])
    mix = team_draft(slate_a.items, slate_b.items, rng, k=k)
    where_a = {item: i for i, item in enumerate(slate_a.items)}
    where_b = {item: i for i, item in enumerate(slate_b.items)}
    scores, props, greedy, traces = [], [], [], []
    for item, team in zip(mix.items, mix.teams, strict=True):
        from_a = team == TEAM_A or (team == NO_TEAM and item in where_a)
        src, i = (slate_a, where_a[item]) if from_a else (slate_b, where_b[item])
        scores.append(src.scores[i])
        props.append(src.propensities[i])
        greedy.append(src.greedy_ranks[i])
        if src.traces is not None:
            traces.append(src.traces[i])
    policy = PolicySpec(
        id=f"interleave:{exp.id}"[:64],
        name=f"Interleaved: {slate_a.policy.name} / {slate_b.policy.name}",
        family="experiment",
        description=exp.description,
        retrievers=slate_a.policy.retrievers + slate_b.policy.retrievers,
        explore=slate_a.explore,
        trained_on="simulated"
        if "simulated" in (slate_a.policy.trained_on, slate_b.policy.trained_on)
        else slate_a.policy.trained_on,
        fallback=None,
        version=f"{slate_a.policy.version}+{slate_b.policy.version}",
    )

    def source(variant: str, s: Slate) -> dict[str, Any]:
        return {
            "variant": variant,
            "policy_id": s.policy.id,
            "policy_version": s.policy.version,
            "requested_policy": s.requested_policy,
            "rng_seed": s.rng_seed,
            "items": s.items,
            "propensities": s.propensities,
            "fallback_used": s.fallback_used,
        }

    return Slate(
        request_id=slate_a.request_id,
        surface=ctx.surface,
        title=slate_a.title,
        subtitle=slate_a.subtitle,
        policy=policy,
        requested_policy=policy.id,
        items=mix.items,
        propensities=props,
        scores=scores,
        greedy_ranks=greedy,
        pool_ids=slate_a.pool_ids,
        pool_scores=slate_a.pool_scores,
        seed_items=slate_a.seed_items or slate_b.seed_items,
        rng_seed=slate_a.rng_seed,
        explore=slate_a.explore,
        reward_preset=ctx.reward_preset,
        fallback_used=slate_a.fallback_used or slate_b.fallback_used,
        latency_ms=slate_a.latency_ms + slate_b.latency_ms,
        traces=traces if ctx.trace else None,
        notes=[f"team-draft interleaving of {a.policy} and {b.policy}", *slate_a.notes, *slate_b.notes],
        interleave={
            "experiment": exp.id,
            "method": "team_draft",
            "teams": mix.teams,
            "first": mix.first,
            "a": source(a.name, slate_a),
            "b": source(b.name, slate_b),
        },
    )


# ------------------------------------------------------------------ reading the event log


def _real(table: Any, simulated: bool) -> list[Any]:
    """Rows of real shoppers (or of simulated ones), never crawlers or internal requests."""
    return [table.is_bot.is_(False), table.is_internal.is_(False), table.is_simulated.is_(simulated)]


def exposure_counts(db: Session, simulated: bool = False) -> dict[str, dict[str, int]]:
    """experiment id -> logged variant -> visitors exposed."""
    out: dict[str, dict[str, int]] = defaultdict(dict)
    rows = db.execute(
        select(Assignment.experiment_id, Assignment.variant, func.count())
        .where(Assignment.is_simulated.is_(simulated))
        .group_by(Assignment.experiment_id, Assignment.variant)
    )
    for experiment_id, variant, n in rows:
        out[experiment_id][variant] = int(n)
    return out


def _click_positions(db: Session, exp_id: str, simulated: bool) -> dict[str, set[int]]:
    """request id -> positions clicked, for the experiment's impressions."""
    out: dict[str, set[int]] = defaultdict(set)
    rows = db.execute(
        select(Outcome.request_id, Outcome.position)
        .join(Impression, Impression.request_id == Outcome.request_id)
        .where(
            Impression.experiment_id == exp_id, Outcome.event_type == "click", Outcome.position.is_not(None)
        )
        .where(*_real(Outcome, simulated))
    )
    for request_id, position in rows:
        out[request_id].add(int(position))
    return out


def unit_table(db: Session, exp: Experiment, simulated: bool = False) -> analysis.Units:
    """One row per exposed visitor: their totals inside the experiment and their clicks before it."""
    units: dict[str, dict[str, Any]] = {}
    for visitor, variant in db.execute(
        select(Assignment.visitor_id, Assignment.variant).where(
            Assignment.experiment_id == exp.id, Assignment.is_simulated.is_(simulated)
        )
    ):
        units[visitor] = {"variant": variant}
    for visitor, n, latency, fallbacks in db.execute(
        select(
            Impression.visitor_id,
            func.count(),
            func.sum(Impression.latency_ms),
            func.sum(case((Impression.fallback_used.is_(True), 1), else_=0)),
        )
        .where(Impression.experiment_id == exp.id, *_real(Impression, simulated))
        .group_by(Impression.visitor_id)
    ):
        if visitor in units:
            units[visitor] |= {
                "impressions": int(n),
                "latency_ms": float(latency or 0.0),
                "fallbacks": int(fallbacks or 0),
            }
    seen: set[tuple[str, int | None]] = set()
    for visitor, kind, request_id, position, revenue in db.execute(
        select(
            Outcome.visitor_id,
            Outcome.event_type,
            Outcome.request_id,
            Outcome.position,
            Outcome.revenue_cents,
        )
        .join(Impression, Impression.request_id == Outcome.request_id)
        .where(
            Impression.experiment_id == exp.id, Outcome.event_type.in_(("click", "add_to_cart", "purchase"))
        )
        .where(*_real(Outcome, simulated))
    ):
        row = units.get(visitor)
        if row is None:
            continue
        if kind == "click":
            if (request_id, position) in seen:  # a tile opened twice is one click
                continue
            seen.add((request_id, position))
            row["clicks"] = row.get("clicks", 0) + 1
        elif kind == "add_to_cart":
            row["add_to_cart"] = row.get("add_to_cart", 0) + 1
        else:
            row["purchases"] = row.get("purchases", 0) + 1
            row["revenue"] = row.get("revenue", 0.0) + (revenue or 0) / 100.0
    for visitor, n in db.execute(
        select(Outcome.visitor_id, func.count())
        .join(
            Assignment, and_(Assignment.visitor_id == Outcome.visitor_id, Assignment.experiment_id == exp.id)
        )
        .where(Outcome.event_type == "click", Outcome.ts < Assignment.assigned_at)
        .group_by(Outcome.visitor_id)
    ):
        if visitor in units:
            units[visitor]["pre_clicks"] = int(n)
    return analysis.Units.from_rows(list(units.values()))


def analysis_of(db: Session, exp: Experiment, simulated: bool = False) -> dict[str, Any]:
    """Exposures, sample-ratio check and results of one experiment, from the event log."""
    if not exp.interleave:
        return analysis.analyze(exp, unit_table(db, exp, simulated), simulated=simulated)
    variants = [
        v
        for (v,) in db.execute(
            select(Assignment.variant).where(
                Assignment.experiment_id == exp.id, Assignment.is_simulated.is_(simulated)
            )
        )
    ]
    clicks = _click_positions(db, exp.id, simulated)
    h_a, h_b, visitors = [], [], []
    for request_id, visitor, teams in db.execute(
        select(Impression.request_id, Impression.visitor_id, Impression.interleave_teams).where(
            Impression.experiment_id == exp.id,
            Impression.variant == INTERLEAVED,
            *_real(Impression, simulated),
        )
    ):
        a, b = credit((teams or {}).get("teams", []), clicks.get(request_id, ()))
        h_a.append(a)
        h_b.append(b)
        visitors.append(visitor)
    return analysis.analyze_interleaving(
        exp, np.asarray(variants, dtype=object), np.asarray(h_a, dtype=np.int64), np.asarray(h_b, dtype=np.int64),
        np.asarray(visitors, dtype=object), simulated=simulated,
    )  # fmt: skip


def swap_counts(
    db: Session, surface: str | None = None, n_pairs: int = 5, simulated: bool = False
) -> SwapCounts:
    """Sufficient statistics of the logged swap interventions (designated impressions only)."""
    where = [Impression.position_randomized.is_(True), *_real(Impression, simulated)]
    if surface:
        where.append(Impression.surface == surface)
    designated = {
        request_id: (ctx or {}).get("position_swap") or {}
        for request_id, ctx in db.execute(
            select(Impression.request_id, Impression.context_snapshot).where(*where)
        )
    }
    clicked: dict[str, set[int]] = defaultdict(set)
    if designated:
        rows = db.execute(
            select(Outcome.request_id, Outcome.position)
            .join(Impression, Impression.request_id == Outcome.request_id)
            .where(*where, Outcome.event_type == "click", Outcome.position.is_not(None))
        )
        for request_id, position in rows:
            clicked[request_id].add(int(position))
    counts = SwapCounts.empty(n_pairs)
    for request_id, record in designated.items():
        pair = record.get("pair")
        if pair:
            counts.add(int(pair[0]), bool(record.get("swapped")), clicked.get(request_id, set()))
    return counts


def examination(db: Session, experiments: ExperimentBook, surface: str | None = None) -> ExaminationCurve:
    """The examination curve estimated from the live swap interventions."""
    n_pairs = max(experiments.position_bias.top_k - 1, 1)
    return examination_curve(swap_counts(db, surface, n_pairs), surface=surface)


# ------------------------------------------------------------------ the Lab


def _srm(exp: Experiment, counts: dict[str, int]) -> st.SrmResult:
    names = list(exp.expected_shares)
    return st.srm_check([counts.get(n, 0) for n in names], [exp.expected_shares[n] for n in names])


def info(exp: Experiment, counts: dict[str, int], row: ExperimentRow | None = None) -> dict[str, Any]:
    """Definition, exposure counts and sample-ratio status of one experiment."""
    srm = _srm(exp, counts)
    expected = exp.expected_shares
    total = sum(counts.get(n, 0) for n in expected)
    definition = {k: v for k, v in exp.to_json().items() if k != "salt"}  # the salt stays server-side
    return definition | {
        "exposures": total,
        "arms": [
            {
                "variant": name,
                "policy": exp.variant(name).policy if exp.variant(name) else None,
                "expected_share": share,
                "exposures": counts.get(name, 0),
                "observed_share": counts.get(name, 0) / total if total else None,
            }
            for name, share in expected.items()
        ],
        "srm": srm.to_json(),
        "started_at": row.started_at if row else None,
        "stopped_at": row.stopped_at if row else None,
    }


def listing(db: Session, state: AppState) -> dict[str, Any]:
    """Every defined experiment with its live exposure counts, for the Lab."""
    experiments = book(state)
    sync(state)
    counts = exposure_counts(db)
    rows = {r.id: r for r in db.scalars(select(ExperimentRow))}
    designated = dict(
        db.execute(
            select(Impression.surface, func.count())
            .where(Impression.position_randomized.is_(True), *_real(Impression, False))
            .group_by(Impression.surface)
        ).all()
    )
    return {
        "experiments": [
            info(e, counts.get(e.id, {}), rows.get(e.id)) for e in experiments.experiments.values()
        ],
        "position_bias": experiments.position_bias.to_json()
        | {"designated_impressions": {k: int(v) for k, v in designated.items()}},
        "problems": list(experiments.problems),
        "caveat": ILLUSTRATIVE_LABEL,
    }


def result(db: Session, state: AppState, exp: Experiment) -> dict[str, Any]:
    """One experiment in full: its listing entry plus the analysis of the event log."""
    sync(state)
    row = db.get(ExperimentRow, exp.id)
    out = analysis_of(db, exp)
    counts = {r["variant"]: r["exposures"] for r in out["exposures"]}
    return info(exp, counts, row) | {
        "units": out["units"],
        "alpha": out["alpha"],
        "comparisons": out["comparisons"],
        "interleaving": out["interleaving"],
        "warnings": out["warnings"],
        "illustrative": out["illustrative"],
        "caveat": out["caveat"],
    }


def _fmt(x: float | None, digits: int = 4) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def live_section(db: Session, state: AppState) -> dict[str, Any] | None:
    """A section for the Lab document `experiments` (docs/lab-documents.md) with the live experiments.
    None when no experiment is defined."""
    data = listing(db, state)
    if not data["experiments"]:
        return None
    rows = []
    for e in data["experiments"]:
        srm = e["srm"]
        status = "mismatch" if srm["mismatch"] else ("ok" if srm["checked"] else "too few visitors")
        rows.append({
            "id": e["id"],
            "status": e["status"],
            "kind": "interleaving" if e["kind"] == "interleave" else "A/B",
            "surfaces": ", ".join(e["surfaces"]),
            "arms": "; ".join(f"{a['variant']} {a['expected_share']:.0%}" for a in e["arms"]),
            "exposures": "; ".join(f"{a['variant']} {a['exposures']:,}" for a in e["arms"]),
            "srm": status if srm["p_value"] is None else f"{status} (p = {srm['p_value']:.3f})",
        })  # fmt: skip
    blocks: list[dict[str, Any]] = [
        {
            "type": "note",
            "tone": "warning",
            "text": f"{ILLUSTRATIVE_LABEL}. These are real visitors of a portfolio store, a handful at most. The numbers "
            "show that assignment, exposure logging and the analysis run end to end; they are not evidence about "
            "any policy.",
        },
        {
            "type": "table",
            "title": "Experiments defined in configs/experiments.yaml",
            "columns": [
                {"key": "id", "label": "Experiment", "format": "text", "align": "left"},
                {"key": "status", "label": "Status", "format": "text", "align": "left"},
                {"key": "kind", "label": "Kind", "format": "text", "align": "left"},
                {"key": "surfaces", "label": "Surfaces", "format": "text", "align": "left"},
                {"key": "arms", "label": "Configured split", "format": "text", "align": "left"},
                {"key": "exposures", "label": "Visitors exposed", "format": "text", "align": "left"},
                {"key": "srm", "label": "Sample-ratio check", "format": "text", "align": "left"},
            ],
            "rows": rows,
        },
    ]
    for e in data["experiments"]:
        if e["status"] != "running" or not e["exposures"]:
            continue
        exp = book(state).get(e["id"])
        res = analysis_of(db, exp)
        if res["interleaving"]:
            il = res["interleaving"]
            blocks.append({
                "type": "kv",
                "title": f"{e['id']}: preference (illustrative only)",
                "rows": [
                    [f"Visitors preferring {il['a']['variant']}", str(il["wins_a"])],
                    [f"Visitors preferring {il['b']['variant']}", str(il["wins_b"])],
                    ["Tied / no click", f"{il['ties']} / {il['no_click']}"],
                    ["Sign test p-value", _fmt(il["p_value"], 3)],
                ],
            })  # fmt: skip
        for comp in res["comparisons"]:
            metric_rows = [
                {
                    "metric": m["label"],
                    "role": m["role"],
                    "control": m["control"],
                    "treatment": m["treatment"],
                    "diff": None
                    if m["diff"] is None
                    else {"value": m["diff"], "ci_low": m["av_ci_low"], "ci_high": m["av_ci_high"]},
                    "p": m["av_p_value"],
                }
                for m in comp["metrics"]
                if m["role"] != "secondary"
            ]
            blocks.append({
                "type": "table",
                "title": f"{e['id']}: {comp['treatment']} against {comp['control']} (illustrative only)",
                "columns": [
                    {"key": "metric", "label": "Metric", "format": "text", "align": "left"},
                    {"key": "role", "label": "Role", "format": "text", "align": "left"},
                    {"key": "control", "label": f"{comp['control']} (n = {comp['n_control']})", "format": "number", "align": "right"},
                    {"key": "treatment", "label": f"{comp['treatment']} (n = {comp['n_treatment']})", "format": "number", "align": "right"},
                    {"key": "diff", "label": "Difference [always-valid 95% interval]", "format": "ci", "align": "right"},
                    {"key": "p", "label": "Always-valid p-value", "format": "number", "align": "right"},
                ],
                "rows": metric_rows,
                "caption": "Empty cells mean there is not enough data to compute the value.",
            })  # fmt: skip
    pb = data["position_bias"]
    if pb["enabled"]:
        seen = sum(pb["designated_impressions"].values())
        blocks.append({
            "type": "kv",
            "title": "Position-swap intervention (live)",
            "rows": [
                ["Share of impressions designated", f"{pb['rate']:.0%}"],
                ["Pairs drawn among the first", f"{pb['top_k']} positions"],
                ["Surfaces", ", ".join(pb["surfaces"])],
                ["Designated impressions logged so far", f"{seen:,}"],
            ],
        })  # fmt: skip
    return {
        "id": "live",
        "title": "Live experiments (real visitors, illustrative only)",
        "text": "What the store is running now. An explicit policy choice in the Lab always wins over an experiment, "
        "and crawlers are never enrolled. Held-out visitors are served the default and counted as holdout.",
        "blocks": blocks,
    }


def with_live(db: Session, state: AppState, data: dict[str, Any]) -> dict[str, Any]:
    """The stored (simulated) document plus the live section. The stored document is served as it is
    if the live part cannot be built."""
    try:
        with db.begin_nested():  # a failed query must not poison the request's transaction
            section = live_section(db, state)
    except Exception as exc:
        log.warning("live experiments section skipped: %s", type(exc).__name__)
        return data
    if section is None or not isinstance(data.get("sections"), list):
        return data
    return {**data, "sections": [*data["sections"], section]}


__all__ = [
    "HOLDOUT",
    "INTERLEAVED",
    "Enrolment",
    "analysis_of",
    "book",
    "enrol",
    "interleaved_slate",
    "swap_config",
    "sync",
]
