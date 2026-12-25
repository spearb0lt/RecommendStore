"""`reco pipeline ...`: run the Dagster jobs without the UI (docs/mlops.md).

Needs the `mlops` dependency group. For the UI: `dagster dev -m reco.pipeline.definitions`.
"""

from __future__ import annotations

import os

import typer

app = typer.Typer(no_args_is_help=True, help="Pipelines: model refresh and the event loop, as Dagster jobs.")


def refresh_run_config(models: list[str], max_users: int, surface: str = "home_for_you") -> dict:
    """The two assets that read the model list must be given the same one."""
    shared = {"config": {"models": models, "max_users": max_users, "surface": surface}}
    return {"ops": {"trained_models": shared, "gate_verdicts": shared}}


def events_run_config(bootstrap: str, online: str) -> dict:
    return {
        "ops": {
            "event_lake": {"config": {"bootstrap": bootstrap}},
            "feature_store": {"config": {"online": online}},
        }
    }


def execute(job: str, run_config: dict | None = None):
    """Run one job in this process. With DAGSTER_HOME set the run is recorded there (and shows in
    the UI); without it the run's history is kept in memory and gone when the process ends."""
    from dagster import DagsterInstance

    from reco.pipeline.definitions import JOBS, defs

    instance = DagsterInstance.get() if os.environ.get("DAGSTER_HOME") else DagsterInstance.ephemeral()
    return defs.resolve_job_def(JOBS[job]).execute_in_process(
        run_config=run_config or {}, instance=instance, raise_on_error=False
    )


def _report(result) -> None:
    for event in result.all_events:
        if event.is_step_success:
            typer.echo(f"  ok       {event.step_key}")
        elif event.is_step_failure:
            typer.echo(f"  FAILED   {event.step_key}")
        elif event.event_type_value == "ASSET_CHECK_EVALUATION":
            data = event.event_specific_data
            typer.echo(f"  check    {data.check_name}: {'passed' if data.passed else 'FAILED'}")
    typer.echo("run " + ("succeeded" if result.success else "FAILED"))


@app.command()
def run(
    job: str = typer.Argument(..., help="refresh (retrain, evaluate, gate, export, register) or events."),
    models: str = typer.Option("", help="refresh: comma-separated models. Default: the cheap models."),
    max_users: int = typer.Option(50_000, help="refresh: users each row is scored on. 0 = all."),
    surface: str = typer.Option("home_for_you", help="refresh: whose champion the gate compares with."),
    bootstrap: str = typer.Option(
        "", help="events: the broker. Default: RECO_KAFKA_BOOTSTRAP or 127.0.0.1:9092."
    ),
    online: str = typer.Option("sqlite", help="events: the online feature store, sqlite or valkey."),
) -> None:
    """Run one pipeline now, in this process. Exit code 1 when a step or the gate check fails."""
    from reco.pipeline import steps

    if job == "refresh":
        picked = [m.strip() for m in models.split(",") if m.strip()] or list(steps.CHEAP_MODELS)
        config = refresh_run_config(picked, max_users, surface)
    elif job == "events":
        broker = bootstrap or os.environ.get("RECO_KAFKA_BOOTSTRAP", "") or "127.0.0.1:9092"
        config = events_run_config(broker, online)
    else:
        raise typer.BadParameter("job must be refresh or events")
    result = execute(job, config)
    _report(result)
    if not result.success:
        raise typer.Exit(1)


@app.command()
def assets() -> None:
    """List the assets, their group and what each does."""
    from reco.pipeline.definitions import defs

    for a in defs.resolve_all_asset_specs():
        typer.echo(f"{a.group_name:14s} {a.key.to_user_string():20s} {a.description or ''}")
