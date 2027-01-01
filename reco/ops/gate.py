"""The promotion gate (PLAN.md 12.1, step 5).

`evaluate` is a pure function of stored evaluation rows (`artifacts/eval/test/<model>.json`, written
by `reco.eval.runner.save_result`) and the thresholds in configs/gate.yaml. It returns one line per
rule. A rule has three states:

    pass          the stored number clears the threshold
    fail          it does not
    not checked   the number the rule needs is not stored anywhere

and the verdict has three to match: `pass` (every rule passed), `fail` (a rule failed) and
`incomplete` (nothing failed, but a rule could not be checked). An unchecked rule never counts as
a pass.

What each rule reads:

    accuracy     the candidate's NDCG@10 against the popularity baseline's, both from the test rows.
                 When the candidate row carries a bootstrap interval, its lower bound must clear
                 baseline * (1 + margin); otherwise the point estimate is compared and the line says so.
    coverage     the candidate's coverage@10 against the champion's, at most a relative drop.
    latency      (a) the whole evaluation's wall time divided by the users scored: an upper bound on
                 batched scoring time, the only timing the rows record; (b) the serving p95, which no
                 row records and which is "not checked" unless a measurement is supplied.
    memory       (a) the size of the saved artifact on disk; (b) the resident memory of a serving
                 process, again "not checked" without a measurement.

Measurements for the two (b) rules come from `reco ops gate --measure` (reco.ops.measure), which
times the serving engine itself and stores what it measured under artifacts/ops/gate/.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import yaml

from reco import config

PASS, FAIL, NOT_CHECKED = "pass", "fail", "not checked"
INCOMPLETE = "incomplete"
EVAL_DIR = config.ARTIFACTS / "eval" / "test"
MODEL_DIR = config.ARTIFACTS / "models"
MEASURED_DIR = config.ARTIFACTS / "ops" / "gate"


# ------------------------------------------------------------------ thresholds


@dataclass(frozen=True)
class GateConfig:
    baseline: str = "popular"
    metric: str = "ndcg@10"
    min_relative_lift: float = 0.10  # the candidate must beat the baseline by this share
    use_interval: bool = True  # compare the bootstrap lower bound when the row has one
    coverage_metric: str = "coverage@10"
    max_coverage_drop: float = 0.20  # relative, against the champion
    champion_model: str | None = None  # name the champion model outright, or ...
    champion_surface: str | None = "home_for_you"  # ... take the first retriever of this surface's default
    max_eval_ms_per_user: float | None = 5.0
    max_serving_p95_ms: float | None = 150.0  # PLAN.md 10.5
    max_artifact_mb: float | None = 200.0
    max_resident_mb: float | None = 450.0  # PLAN.md 10.5
    # a surface's challenger policy may be short of a full slate this much more often than its
    # champion, as a share of requests (reco.ops.fill); None leaves the rule out
    max_short_increase: float | None = 0.05

    def to_json(self) -> dict[str, Any]:
        return asdict(self)


_SECTIONS: dict[str, dict[str, str]] = {
    "accuracy": {
        "metric": "metric",
        "min_relative_lift": "min_relative_lift",
        "use_interval": "use_interval",
    },
    "coverage": {"metric": "coverage_metric", "max_relative_drop": "max_coverage_drop"},
    "champion": {"model": "champion_model", "surface": "champion_surface"},
    "latency": {"max_eval_ms_per_user": "max_eval_ms_per_user", "max_serving_p95_ms": "max_serving_p95_ms"},
    "memory": {"max_artifact_mb": "max_artifact_mb", "max_resident_mb": "max_resident_mb"},
    "fill": {"max_short_increase": "max_short_increase"},
}


def parse_config(doc: Mapping[str, Any] | None) -> GateConfig:
    """Thresholds from the parsed YAML. Unknown keys and impossible values raise ValueError."""
    doc = dict(doc or {})
    values: dict[str, Any] = {}
    if "baseline" in doc:
        values["baseline"] = str(doc.pop("baseline"))
    for section, keys in _SECTIONS.items():
        raw = doc.pop(section, None) or {}
        if not isinstance(raw, Mapping):
            raise ValueError(f"{section} must be a mapping")
        unknown = set(raw) - set(keys)
        if unknown:
            raise ValueError(f"{section}: unknown keys {sorted(unknown)}")
        for key, attr in keys.items():
            if key in raw:
                values[attr] = raw[key]
    if doc:
        raise ValueError(f"unknown keys {sorted(doc)}")
    if "champion_model" in values and values["champion_model"] is not None:
        values.setdefault("champion_surface", None)
    cfg = GateConfig(**values)
    if not 0.0 <= float(cfg.min_relative_lift) < 10.0:
        raise ValueError("accuracy.min_relative_lift must be between 0 and 10")
    if not 0.0 <= float(cfg.max_coverage_drop) <= 1.0:
        raise ValueError("coverage.max_relative_drop must be between 0 and 1")
    for name in ("max_eval_ms_per_user", "max_serving_p95_ms", "max_artifact_mb", "max_resident_mb"):
        value = getattr(cfg, name)
        if value is not None and float(value) <= 0:
            raise ValueError(f"{name} must be positive, or null to leave the budget out")
    if cfg.max_short_increase is not None and not 0.0 <= float(cfg.max_short_increase) <= 1.0:
        raise ValueError("fill.max_short_increase must be between 0 and 1, or null to leave the rule out")
    return cfg


def load_config(path: Path | None = None) -> GateConfig:
    path = Path(path or config.CONFIGS / "gate.yaml")
    if not path.is_file():
        return GateConfig()
    return parse_config(yaml.safe_load(path.read_text(encoding="utf-8")))


# ------------------------------------------------------------------ the verdict


@dataclass(frozen=True)
class Rule:
    rule: str
    state: str  # pass | fail | not checked
    detail: str
    value: float | None = None
    threshold: float | None = None


@dataclass(frozen=True)
class Verdict:
    model: str
    verdict: str  # pass | fail | incomplete
    rules: tuple[Rule, ...] = field(default_factory=tuple)

    @property
    def passed(self) -> bool:
        return self.verdict == PASS

    def to_json(self) -> dict[str, Any]:
        return {"model": self.model, "verdict": self.verdict, "rules": [asdict(r) for r in self.rules]}


def _metric(row: Mapping[str, Any] | None, name: str) -> dict[str, float | None] | None:
    cell = ((row or {}).get("metrics") or {}).get(name)
    if not isinstance(cell, Mapping) or cell.get("value") is None:
        return None
    return {"value": float(cell["value"]), "ci_low": cell.get("ci_low"), "ci_high": cell.get("ci_high")}


def _same_sample(a: Mapping[str, Any], b: Mapping[str, Any]) -> str:
    if a.get("n_users") == b.get("n_users") and a.get("split") == b.get("split"):
        return ""
    return (
        f" Caution: the rows were scored on different samples ({a.get('n_users')} {a.get('split')} "
        f"users against {b.get('n_users')} {b.get('split')})."
    )


def _accuracy(candidate: Mapping[str, Any], baseline: Mapping[str, Any] | None, cfg: GateConfig) -> Rule:
    name = f"accuracy: {cfg.metric} against {cfg.baseline}"
    cand, base = _metric(candidate, cfg.metric), _metric(baseline, cfg.metric)
    if cand is None:
        return Rule(name, NOT_CHECKED, f"the candidate row has no {cfg.metric}")
    if base is None:
        return Rule(name, NOT_CHECKED, f"no test row with {cfg.metric} for the baseline {cfg.baseline}")
    need = base["value"] * (1.0 + cfg.min_relative_lift)
    low = cand["ci_low"]
    if cfg.use_interval and low is not None:
        got, how = float(low), "lower bound of the 95% bootstrap interval"
    else:
        got = cand["value"]
        how = "point estimate (the row carries no interval)" if cfg.use_interval else "point estimate"
    state = PASS if got >= need and candidate.get("model") != cfg.baseline else FAIL
    detail = (
        f"{how} {got:.5f} {'>=' if got >= need else '<'} {need:.5f} "
        f"({cfg.baseline} {base['value']:.5f} plus {cfg.min_relative_lift:.0%})."
    )
    if candidate.get("model") == cfg.baseline:
        detail = "the candidate is the baseline itself, which cannot beat itself by a margin."
    return Rule(name, state, detail + _same_sample(candidate, baseline or {}), got, need)


def _coverage(candidate: Mapping[str, Any], champion: Mapping[str, Any] | None, cfg: GateConfig) -> Rule:
    name = f"coverage: {cfg.coverage_metric} against the champion"
    cand = _metric(candidate, cfg.coverage_metric)
    if cand is None:
        return Rule(name, NOT_CHECKED, f"the candidate row has no {cfg.coverage_metric}")
    if champion is None:
        return Rule(name, NOT_CHECKED, "no champion was named, or it has no test row")
    champ = _metric(champion, cfg.coverage_metric)
    if champ is None:
        return Rule(name, NOT_CHECKED, f"the champion row has no {cfg.coverage_metric}")
    need = champ["value"] * (1.0 - cfg.max_coverage_drop)
    got = cand["value"]
    who = champion.get("model", "champion")
    if candidate.get("model") == who:
        return Rule(name, PASS, f"the candidate is the champion's own model ({who}).", got, need)
    detail = (
        f"{got:.4f} {'>=' if got >= need else '<'} {need:.4f} "
        f"({who} {champ['value']:.4f} less at most {cfg.max_coverage_drop:.0%})."
    )
    return Rule(name, PASS if got >= need else FAIL, detail + _same_sample(candidate, champion), got, need)


def _budget(
    name: str, value: float | None, limit: float | None, unit: str, missing: str, digits: int = 1
) -> Rule:
    if limit is None:
        return Rule(name, NOT_CHECKED, "no budget is configured for this rule")
    if value is None:
        return Rule(name, NOT_CHECKED, f"{missing}; the budget is {limit:g} {unit}", None, float(limit))
    ok = value <= limit
    detail = f"{value:.{digits}f} {unit} {'<=' if ok else '>'} {limit:g} {unit}"
    return Rule(name, PASS if ok else FAIL, detail, float(value), float(limit))


def evaluate(
    candidate: Mapping[str, Any],
    baseline: Mapping[str, Any] | None,
    champion: Mapping[str, Any] | None,
    cfg: GateConfig | None = None,
    *,
    artifact_mb: float | None = None,
    measured: Mapping[str, Any] | None = None,
) -> Verdict:
    """The verdict for one candidate. `candidate`, `baseline` and `champion` are evaluation rows;
    `artifact_mb` is the size of the candidate's saved artifact; `measured` may carry
    `serving_p95_ms` and `resident_mb` from a run of the serving engine."""
    cfg = cfg or GateConfig()
    measured = measured or {}
    seconds, n_users = candidate.get("seconds"), candidate.get("n_users")
    per_user = float(seconds) / float(n_users) * 1000.0 if seconds is not None and n_users else None
    rules = (
        _accuracy(candidate, baseline, cfg),
        _coverage(candidate, champion, cfg),
        _budget(
            "latency: evaluation time per user (offline, batched)",
            per_user,
            cfg.max_eval_ms_per_user,
            "ms",
            "the row records no evaluation time",
            digits=2,
        ),
        _budget(
            "latency: serving p95",
            measured.get("serving_p95_ms"),
            cfg.max_serving_p95_ms,
            "ms",
            "no serving measurement is stored for this model (run the gate with --measure)",
        ),
        _budget(
            "memory: artifact size on disk",
            artifact_mb,
            cfg.max_artifact_mb,
            "MB",
            "no saved artifact was found",
        ),
        _budget(
            "memory: resident, serving process",
            measured.get("resident_mb"),
            cfg.max_resident_mb,
            "MB",
            "no serving measurement is stored for this model (run the gate with --measure)",
        ),
    )
    states = {r.state for r in rules}
    verdict = FAIL if FAIL in states else (INCOMPLETE if NOT_CHECKED in states else PASS)
    return Verdict(model=str(candidate.get("model", "")), verdict=verdict, rules=rules)


def missing_row(model: str) -> Verdict:
    """A model that was never evaluated: nothing can be checked, so nothing passes."""
    rule = Rule("evaluation row", NOT_CHECKED, f"no test row for {model} under artifacts/eval/test")
    return Verdict(model=model, verdict=INCOMPLETE, rules=(rule,))


# ------------------------------------------------------------------ reading what is stored


def load_rows(eval_dir: Path | None = None) -> dict[str, dict[str, Any]]:
    """Every test row on disk, by model name."""
    rows: dict[str, dict[str, Any]] = {}
    for path in sorted(Path(eval_dir or EVAL_DIR).glob("*.json")):
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        if isinstance(doc, dict) and isinstance(doc.get("metrics"), dict):
            rows[str(doc.get("model") or path.stem)] = doc
    return rows


def artifact_mb(model: str, model_dir: Path | None = None) -> float | None:
    """Size of the saved model directory, the same number the model cards show."""
    path = Path(model_dir or MODEL_DIR) / model
    if not path.is_dir():
        return None
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file()) / 1e6


def load_measured(model: str, measured_dir: Path | None = None) -> dict[str, Any] | None:
    path = Path(measured_dir or MEASURED_DIR) / f"{model}.json"
    if not path.is_file():
        return None
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) else None


def champion_model(cfg: GateConfig, book: Any | None, surface: str | None = None) -> tuple[str | None, str]:
    """(model, how it was chosen). A pipeline has no test row of its own (the leaderboard scores
    models), so a surface's champion is read from the first-listed retriever of its default policy,
    which carries the highest weight in every shipped pipeline."""
    if surface is None and cfg.champion_model:
        return cfg.champion_model, "named in configs/gate.yaml"
    surface = surface or cfg.champion_surface
    if surface is None or book is None:
        return None, "no champion configured"
    try:
        policy = book.get(book.default_for(surface))
    except KeyError:
        return None, f"unknown surface {surface}"
    if policy is None or not policy.retrievers:
        return None, f"surface {surface} has no default policy"
    return (
        policy.retrievers[0].model,
        f"first retriever of {policy.id}, the default policy of {surface}",
    )


def check(
    model: str,
    rows: Mapping[str, Mapping[str, Any]],
    cfg: GateConfig,
    champion: str | None,
    *,
    model_dir: Path | None = None,
    measured_dir: Path | None = None,
) -> Verdict:
    """The gate for a model by name, from what is on disk."""
    row = rows.get(model)
    if row is None:
        return missing_row(model)
    return evaluate(
        row,
        rows.get(cfg.baseline),
        rows.get(champion) if champion else None,
        cfg,
        artifact_mb=artifact_mb(model, model_dir),
        measured=load_measured(model, measured_dir),
    )


def format_table(verdict: Verdict) -> str:
    """The verdict as fixed-width text for a terminal."""
    width = max(len(r.rule) for r in verdict.rules)
    lines = [f"{verdict.model}: {verdict.verdict.upper()}"]
    lines += [f"  {r.rule:<{width}}  {r.state:<11}  {r.detail}" for r in verdict.rules]
    return "\n".join(lines)


# ------------------------------------------------------------------ the Lab document


def lab_document(
    verdicts: list[Verdict],
    rows: Mapping[str, Mapping[str, Any]],
    cfg: GateConfig,
    champion: str | None,
    champion_how: str,
    dataset_version: str = "",
) -> dict[str, Any]:
    from reco.ops.labdoc import col, document

    count = {s: sum(v.verdict == s for v in verdicts) for s in (PASS, FAIL, INCOMPLETE)}
    tone = {PASS: "success", FAIL: "danger", INCOMPLETE: "warning"}
    overview = []
    for v in sorted(
        verdicts, key=lambda v: -(_metric(rows.get(v.model), cfg.metric) or {"value": 0.0})["value"]
    ):
        row = rows.get(v.model) or {}
        by_state = {s: sum(r.state == s for r in v.rules) for s in (PASS, FAIL, NOT_CHECKED)}
        overview.append(
            {
                "model": v.model,
                "family": row.get("family", ""),
                "ndcg": (row.get("metrics") or {}).get(cfg.metric),
                "coverage": ((row.get("metrics") or {}).get(cfg.coverage_metric) or {}).get("value"),
                "verdict": v.verdict,
                "rules": f"{by_state[PASS]} pass, {by_state[FAIL]} fail, {by_state[NOT_CHECKED]} not checked",
                "failed": "; ".join(r.rule.split(":")[0] for r in v.rules if r.state == FAIL) or "none",
            }
        )
    lines = [
        {"model": v.model, "rule": r.rule, "state": r.state, "detail": r.detail}
        for v in verdicts
        for r in v.rules
    ]
    thresholds = [
        ["Baseline", cfg.baseline],
        [
            "Accuracy",
            f"{cfg.metric} at least {cfg.min_relative_lift:.0%} above the baseline"
            + (", judged on the lower bound of the bootstrap interval" if cfg.use_interval else ""),
        ],
        ["Champion (for coverage)", f"{champion or 'none'} ({champion_how})"],
        ["Coverage", f"{cfg.coverage_metric} at most {cfg.max_coverage_drop:.0%} below the champion"],
        ["Evaluation time", _limit(cfg.max_eval_ms_per_user, "ms per user")],
        ["Serving p95", _limit(cfg.max_serving_p95_ms, "ms")],
        ["Artifact size", _limit(cfg.max_artifact_mb, "MB")],
        ["Resident memory", _limit(cfg.max_resident_mb, "MB")],
        [
            "Rail fill (a surface's challenger policy, checked at promotion)",
            "no budget"
            if cfg.max_short_increase is None
            else f"short of a full slate at most {cfg.max_short_increase * 100:g} points more often than "
            "the champion",
        ],
    ]
    summary = (
        f"{len(verdicts)} models with a test row: {count[PASS]} pass, {count[FAIL]} fail, "
        f"{count[INCOMPLETE]} incomplete (no rule failed, but at least one could not be checked)."
    )
    data = {
        "title": "Promotion gate",
        "summary": summary,
        "badges": [{"label": f"dataset {dataset_version}", "tone": "neutral"}] if dataset_version else [],
        "sections": [
            {
                "id": "verdicts",
                "title": "Verdict per model",
                "text": "The gate reads the stored test rows and the thresholds in configs/gate.yaml. It decides "
                "whether a model may become a challenger; it does not deploy anything.",
                "blocks": [
                    {
                        "type": "cards",
                        "items": [
                            {"label": state.capitalize(), "value": str(count[state]), "tone": tone[state]}
                            for state in (PASS, FAIL, INCOMPLETE)
                        ],
                    },
                    {
                        "type": "table",
                        "columns": [
                            col("model", "Model"),
                            col("family", "Family"),
                            col("ndcg", f"Test {cfg.metric.upper()}", "ci"),
                            col("coverage", cfg.coverage_metric.capitalize(), "percent"),
                            col("verdict", "Verdict"),
                            col("rules", "Rules"),
                            col("failed", "Failed on"),
                        ],
                        "rows": overview,
                    },
                    {
                        "type": "note",
                        "tone": "warning",
                        "text": '"Incomplete" is not a pass. The serving p95 and the resident memory of a serving '
                        'process are not recorded by the offline evaluation, so those two rules stay "not checked" '
                        "until `reco ops gate --model NAME --measure` has timed the model in the serving engine.",
                    },
                ],
            },
            {
                "id": "rules",
                "title": "Every rule, every model",
                "text": "",
                "blocks": [
                    {
                        "type": "table",
                        "columns": [
                            col("model", "Model"),
                            col("rule", "Rule"),
                            col("state", "State"),
                            col("detail", "What was compared"),
                        ],
                        "rows": lines,
                    }
                ],
            },
            {
                "id": "thresholds",
                "title": "Thresholds and what they read",
                "text": "A pipeline policy has no test row of its own, so the champion's coverage is read from one "
                "model, named below. The evaluation time is the wall time of the whole offline evaluation "
                "(scoring, metrics and the bootstrap) divided by the users scored: an upper bound on batched "
                "scoring time, not the serving latency.",
                "blocks": [{"type": "kv", "rows": thresholds}],
            },
        ],
    }
    return document("gate", data)


def _limit(value: float | None, unit: str) -> str:
    return "no budget configured" if value is None else f"at most {value:g} {unit}"
