"""`reco` command line. Sub-commands are registered by the modules that own them."""

from __future__ import annotations

import typer

app = typer.Typer(no_args_is_help=True, add_completion=False, help="RecommendStore pipelines.")


def _register() -> None:
    from reco.data import cli as data_cli

    app.add_typer(data_cli.app, name="data")
    try:
        from reco.eval import cli as eval_cli

        app.add_typer(eval_cli.app, name="eval")
    except ImportError:  # eval commands arrive in Stage 2
        pass
    try:
        from reco.serving import cli as serving_cli

        app.add_typer(serving_cli.app, name="artifacts")
    except ImportError:
        pass


_register()

if __name__ == "__main__":
    app()
