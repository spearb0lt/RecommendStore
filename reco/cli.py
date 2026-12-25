"""`reco` command line. Sub-commands are registered by the modules that own them."""

from __future__ import annotations

import typer

from reco.bandits import cli as bandits_cli
from reco.data import cli as data_cli
from reco.eval import cli as eval_cli
from reco.experiments import cli as experiments_cli
from reco.features import cli as features_cli
from reco.ope import cli as ope_cli
from reco.ops import cli as ops_cli
from reco.pipeline import cli as pipeline_cli
from reco.rank import cli as rank_cli
from reco.rl import cli as rl_cli
from reco.serving import cli as serving_cli
from reco.sim import cli as sim_cli
from reco.stream import cli as stream_cli
from reco.train import cli as train_cli

app = typer.Typer(no_args_is_help=True, add_completion=False, help="RecommendStore pipelines.")
app.add_typer(bandits_cli.app, name="bandits")
app.add_typer(data_cli.app, name="data")
app.add_typer(eval_cli.app, name="eval")
app.add_typer(experiments_cli.app, name="experiments")
app.add_typer(features_cli.app, name="features")
app.add_typer(ope_cli.app, name="ope")
app.add_typer(ops_cli.app, name="ops")
app.add_typer(pipeline_cli.app, name="pipeline")
app.add_typer(rank_cli.app, name="rank")
app.add_typer(rl_cli.app, name="rl")
app.add_typer(serving_cli.app, name="serve")
app.add_typer(sim_cli.app, name="sim")
app.add_typer(stream_cli.app, name="stream")
app.add_typer(train_cli.app, name="train")

if __name__ == "__main__":
    app()
