"""Notebook 07 carries copies of the multi-task ranker's modules. These tests fail when a copy goes
stale or when the notebook stops being self-contained."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NAME = "07_multitask_ranker.ipynb"


def _builder():
    path = ROOT / "scripts" / "build_multitask_notebook.py"
    spec = importlib.util.spec_from_file_location("build_multitask_notebook", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_on_disk_is_what_the_generator_builds_today():
    fresh = _builder().nb_07()
    nbformat.validate(fresh)
    on_disk = nbformat.read(ROOT / "notebooks" / NAME, as_version=4)
    assert [(c.cell_type, c.source) for c in on_disk.cells] == [
        (c.cell_type, c.source) for c in fresh.cells
    ], f"notebooks/{NAME} is stale: run `uv run --no-sync python scripts/build_multitask_notebook.py`"


def test_notebook_is_self_contained_labelled_and_documented():
    nb = nbformat.read(ROOT / "notebooks" / NAME, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    written = {c.split("\n", 1)[0].split()[1] for c in code if c.startswith("%%writefile")}
    assert "src/reco/train/multitask.py" in written and "src/reco/rank/multitask.py" in written
    # every `reco` module a carried module imports is itself carried, wherever the import sits
    for cell in (c for c in code if c.startswith("%%writefile")):
        for line in cell.splitlines():
            line = line.strip()
            if line.startswith("from reco.") and " import " in line:
                module = line.split()[1]
                as_file = "src/" + module.replace(".", "/") + ".py"
                as_package = "src/" + module.replace(".", "/") + "/__init__.py"
                assert as_file in written or as_package in written, f"{module} is imported but not carried"
            assert not line.startswith("import reco."), line
    assert not any("git clone" in c for c in code)
    assert any(c.startswith("%pip install") and "==" in c for c in code), "dependencies must be pinned"
    assert nb.metadata.get("accelerator") == "GPU"
    # the simulator is not carried, and the simulated half is announced where it is loaded and trained
    assert not any(name.startswith("src/reco/sim/") for name in written)
    text = "\n".join(c.source for c in nb.cells)
    assert text.count("SIMULATED") >= 4 and "no click stage" in text
    readme = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    assert f"`{NAME}`" in readme and "T4 GPU" in readme
    assert "build_multitask_notebook.py" in readme
