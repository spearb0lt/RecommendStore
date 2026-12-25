"""Execute a notebook from `notebooks/` locally in its self-test mode, without Jupyter.

    uv run --no-sync python scripts/run_notebook_smoke.py notebooks/05_train_neural_models.ipynb

Every notebook honours `RECO_NB_SMOKE=1` (a bounded run on a small input) and `RECO_NB_WORK` (its
work folder). This runner sets both, then executes the code cells in order in one namespace:

    %pip ...             skipped: the local environment already has the pinned packages
    %%writefile <path>   the cell body is written to <path>, as Jupyter would
    anything else        executed

It is a check that the notebook's own code runs end to end. It does not exercise the Colab-only
branches (Drive mount, upload and download).
"""

from __future__ import annotations

import os
import sys
import tempfile
import time
from pathlib import Path

import nbformat


def run(path: Path, work: Path | None = None) -> None:
    work = work or Path(tempfile.mkdtemp(prefix="reco_nb_"))
    os.environ["RECO_NB_SMOKE"] = "1"
    os.environ["RECO_NB_WORK"] = str(work)
    nb = nbformat.read(path, as_version=4)
    namespace: dict = {"__name__": "__main__"}
    start_dir = os.getcwd()
    t0 = time.time()
    try:
        for index, cell in enumerate(nb.cells):
            if cell.cell_type != "code":
                continue
            source = cell.source
            first = source.split("\n", 1)[0].strip()
            if first.startswith(("%pip", "!pip")):
                print(f"[cell {index}] skipped: {first[:70]}")
                continue
            if first.startswith("%%writefile"):
                target = Path(first.split(None, 1)[1].strip())
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(source.split("\n", 1)[1] + "\n", encoding="utf-8", newline="\n")
                print(f"[cell {index}] wrote {target}")
                continue
            if any(line.lstrip().startswith(("%", "!")) for line in source.splitlines()):
                raise RuntimeError(f"cell {index} uses a magic this runner does not know: {first[:70]}")
            print(f"[cell {index}] running ({len(source.splitlines())} lines)")
            exec(compile(source, f"<{path.name} cell {index}>", "exec"), namespace)
    finally:
        os.chdir(start_dir)
    print(f"OK {path.name} in {time.time() - t0:.0f}s; work folder {work}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("usage: run_notebook_smoke.py NOTEBOOK [WORK_DIR]")
    run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else None)
