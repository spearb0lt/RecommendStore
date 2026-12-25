"""`reco` command line. Sub-commands are registered by the modules that own them."""

from __future__ import annotations

import typer

from reco.data import cli as data_cli
from reco.eval import cli as eval_cli
from reco.serving import cli as serving_cli

app = typer.Typer(no_args_is_help=True, add_completion=False, help="RecommendStore pipelines.")
app.add_typer(data_cli.app, name="data")
app.add_typer(eval_cli.app, name="eval")
app.add_typer(serving_cli.app, name="serve")

if __name__ == "__main__":
    app()
