"""`python -m reco ...` is the same as the `reco` command.

Long-running processes (the API server, training runs) should be started this way on Windows: the
`reco.exe` launcher is locked while it runs, and `uv sync` cannot replace a locked launcher.
"""

from reco.cli import app

if __name__ == "__main__":
    app()
