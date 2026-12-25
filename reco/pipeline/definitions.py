"""The two pipelines as Dagster assets (PLAN.md section 12.1).

    dagster dev -m reco.pipeline.definitions          # the UI, on http://127.0.0.1:3000 by default
    reco pipeline run refresh | events                # one run in this process, no UI

Assets pass nothing to each other through Dagster: every step reads and writes the project's own
files under `artifacts/` and `data/`, exactly as the matching `reco ...` command does, and returns
what it did as metadata. That keeps a pipeline run and a run by hand interchangeable.

The gate is a blocking asset check. `gate_verdicts` materialises the verdict of every refreshed
model; the check `champion_passes_gate` fails when the model the gate treats as the surface's
champion fails it after the refresh, and then nothing downstream runs: no export, no registry
write. A refreshed model that fails the gate on its own is simply left out of the export.

Both schedules are defined and stopped. Turning one on is a decision for whoever runs the machine.
"""

# No `from __future__ import annotations` here: Dagster reads the config classes from the real
# annotations of the asset functions, and a string annotation cannot be resolved.

from typing import Any

from dagster import (
    AssetCheckResult,
    AssetCheckSeverity,
    AssetExecutionContext,
    AssetSelection,
    Config,
    DefaultScheduleStatus,
    Definitions,
    MaterializeResult,
    MetadataValue,
    ScheduleDefinition,
    asset,
    asset_check,
    define_asset_job,
)

from reco.pipeline import steps

REFRESH, EVENTS = "model_refresh", "event_loop"


class RefreshConfig(Config):
    """Which models a refresh retrains, and how many users each row is scored on."""

    models: list[str] = list(steps.CHEAP_MODELS)
    max_users: int = 50_000  # 0 = every user
    surface: str = "home_for_you"  # whose champion the gate compares coverage with


class ExportConfig(Config):
    k: int = 100  # neighbours kept per item
    check_items: int = 200  # items whose exported row is compared with the model


class StreamConfig(Config):
    bootstrap: str = "127.0.0.1:9092"
    idle_exit_s: float = 5.0


class FeatureConfig(Config):
    online: str = "sqlite"  # or "valkey": the cache of the Compose `core` profile


def _table(rows: list[dict[str, Any]]) -> MetadataValue:
    if not rows:
        return MetadataValue.md("(nothing)")
    keys = list(rows[0])
    lines = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
    lines += ["| " + " | ".join(str(r.get(k, "")) for k in keys) + " |" for r in rows]
    return MetadataValue.md("\n".join(lines))


# ---------------------------------------------------------------------------------------
# model refresh
# ---------------------------------------------------------------------------------------


@asset(group_name=REFRESH, description="Ingest: the processed dataset, checked against its manifest.")
def dataset() -> MaterializeResult:
    found = steps.validate_dataset()
    return MaterializeResult(metadata=found)


@asset(
    group_name=REFRESH,
    deps=[dataset],
    description="Train and evaluate: refit the cheap models, score validation and test, save the served artifacts.",
)
def trained_models(context: AssetExecutionContext, config: RefreshConfig) -> MaterializeResult:
    rows = steps.refresh_models(config.models, config.max_users or None)
    for row in rows:
        context.log.info(
            f"{row['model']}: test ndcg@10 {row['test_ndcg@10']}, coverage {row['test_coverage@10']}"
        )
    return MaterializeResult(metadata={"models": len(rows), "results": _table(rows)})


@asset(group_name=REFRESH, deps=[trained_models], description="Evaluate: leaderboard and model cards.")
def evaluation_reports() -> MaterializeResult:
    version = steps.validate_dataset()["dataset_version"]
    return MaterializeResult(metadata=steps.build_reports(version))


@asset(
    group_name=REFRESH,
    deps=[evaluation_reports],
    description="Gate: the promotion rules for every refreshed model (configs/gate.yaml).",
)
def gate_verdicts(config: RefreshConfig) -> MaterializeResult:
    version = steps.validate_dataset()["dataset_version"]
    decided = steps.gate_models(config.models, config.surface, version)
    rows = [
        {
            "model": name,
            "verdict": verdict,
            "failed": "; ".join(decided["failed_rules"].get(name, [])) or "none",
        }
        for name, verdict in decided["verdicts"].items()
    ]
    return MaterializeResult(
        metadata={
            "champion": str(decided["champion"]),
            "champion_verdict": str(decided["champion_verdict"]),
            "may_publish": ", ".join(decided["may_publish"]) or "none",
            "verdicts": _table(rows),
        }
    )


@asset_check(
    asset=gate_verdicts,
    blocking=True,
    description="The surface's champion model must not fail the gate after a refresh.",
)
def champion_passes_gate() -> AssetCheckResult:
    decided = steps.last_gate() or {}
    verdict = decided.get("champion_verdict")
    return AssetCheckResult(
        passed=verdict != "fail",
        severity=AssetCheckSeverity.ERROR,
        metadata={"champion": str(decided.get("champion")), "verdict": str(verdict)},
        description=None
        if verdict != "fail"
        else "the champion fails the gate: nothing is exported or registered",
    )


@asset(
    group_name=REFRESH,
    deps=[gate_verdicts],
    description="Export: item-to-item tables for the models the gate did not fail, verified against the model.",
)
def serving_exports(config: ExportConfig) -> MaterializeResult:
    decided = steps.last_gate() or {}
    rows = steps.export_models(decided.get("may_publish", []), k=config.k, check_items=config.check_items)
    return MaterializeResult(metadata={"exports": _table(rows)})


@asset(
    group_name=REFRESH,
    deps=[serving_exports],
    description="Publish: register every surface's default policy; set a champion where none is set.",
)
def registry_versions() -> MaterializeResult:
    rows = steps.publish()
    return MaterializeResult(metadata={"surfaces": len(rows), "versions": _table(rows)})


# ---------------------------------------------------------------------------------------
# event loop
# ---------------------------------------------------------------------------------------


@asset(group_name=EVENTS, description="Events from the stream, written to the Parquet lake.")
def event_lake(config: StreamConfig) -> MaterializeResult:
    found = steps.drain_stream(config.bootstrap, config.idle_exit_s)
    lake = found.pop("lake")
    meta: dict[str, Any] = {k: v for k, v in found.items()}
    for table, summary in lake.items():
        meta[f"{table}_rows"] = int(summary["rows"])
        meta[f"{table}_files"] = int(summary["files"])
    return MaterializeResult(metadata=meta)


@asset(group_name=EVENTS, deps=[event_lake], description="The dbt models over the lake, and their tests.")
def warehouse_models() -> MaterializeResult:
    return MaterializeResult(metadata=steps.build_warehouse())


@asset(
    group_name=EVENTS,
    deps=[warehouse_models],
    description="Features: export the two feature tables, register them, load the online store.",
)
def feature_store(config: FeatureConfig) -> MaterializeResult:
    found = steps.refresh_features(online=config.online)
    return MaterializeResult(metadata={**found, "views": ", ".join(found["views"])})


# ---------------------------------------------------------------------------------------
# jobs, schedules, definitions
# ---------------------------------------------------------------------------------------

refresh_job = define_asset_job(
    "model_refresh_job",
    selection=AssetSelection.groups(REFRESH),
    description="Validate, retrain the cheap models, evaluate, gate, export, register.",
)
events_job = define_asset_job(
    "event_loop_job",
    selection=AssetSelection.groups(EVENTS),
    description="Stream to lake, dbt models and tests, feature store.",
)

schedules = [
    ScheduleDefinition(
        name="weekly_model_refresh",
        job=refresh_job,
        cron_schedule="0 3 * * 1",  # Mondays 03:00
        default_status=DefaultScheduleStatus.STOPPED,
    ),
    ScheduleDefinition(
        name="hourly_event_loop",
        job=events_job,
        cron_schedule="15 * * * *",
        default_status=DefaultScheduleStatus.STOPPED,
    ),
]

defs = Definitions(
    assets=[
        dataset,
        trained_models,
        evaluation_reports,
        gate_verdicts,
        serving_exports,
        registry_versions,
        event_lake,
        warehouse_models,
        feature_store,
    ],
    asset_checks=[champion_passes_gate],
    jobs=[refresh_job, events_job],
    schedules=schedules,
)

JOBS = {"refresh": "model_refresh_job", "events": "event_loop_job"}
