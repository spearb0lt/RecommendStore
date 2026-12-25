"""Notebook 06 carries copies of the RL modules and of the simulator. These tests fail when a copy goes
stale or when the notebook stops being self-contained."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NAME = "06_rl_reward_presets.ipynb"


def _builder():
    path = ROOT / "scripts" / "build_rl_notebooks.py"
    spec = importlib.util.spec_from_file_location("build_rl_notebooks", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_notebook_on_disk_is_what_the_generator_builds_today():
    fresh = _builder().nb_06()
    nbformat.validate(fresh)
    on_disk = nbformat.read(ROOT / "notebooks" / NAME, as_version=4)
    assert [(c.cell_type, c.source) for c in on_disk.cells] == [
        (c.cell_type, c.source) for c in fresh.cells
    ], f"notebooks/{NAME} is stale: run `uv run --no-sync python scripts/build_rl_notebooks.py`"


def test_notebook_is_self_contained_labelled_and_documented():
    builder = _builder()
    nb = nbformat.read(ROOT / "notebooks" / NAME, as_version=4)
    code = [c.source for c in nb.cells if c.cell_type == "code"]
    written = {c.split("\n", 1)[0].split()[1] for c in code if c.startswith("%%writefile")}
    for needed in ("reco/rl/sqn.py", "reco/rl/sqn_job.py", "reco/rl/benchmark.py", "reco/sim/env.py"):
        assert f"src/{needed}" in written
    # every `reco` module a carried module imports is itself carried, wherever the import sits
    for cell in (c for c in code if c.startswith("%%writefile")):
        for line in cell.splitlines():
            line = line.strip()
            if line.startswith("from reco") and " import " in line:
                module = line.split()[1]
                if module in builder.NOT_CARRIED:
                    continue  # inside a function the notebook never calls
                as_file = "src/" + module.replace(".", "/") + ".py"
                as_package = "src/" + module.replace(".", "/") + "/__init__.py"
                assert as_file in written or as_package in written, f"{module} is imported but not carried"
            assert not line.startswith("import reco."), line
    # the cells the notebook runs itself never reach for a module that is not carried
    for cell in (c for c in code if not c.startswith(("%%writefile", "%pip"))):
        assert not any(skipped in cell for skipped in builder.NOT_CARRIED)
    assert not any("git clone" in c for c in code)
    assert any(c.startswith("%pip install") and "==" in c for c in code), "dependencies must be pinned"
    assert nb.metadata.get("accelerator") == "GPU"
    # both kinds of data are named for what they are, where they are loaded and where they are used
    text = "\n".join(c.source for c in nb.cells if not c.source.startswith("%%writefile"))
    assert text.count("SIMULATED") >= 5 and text.count("REAL DATA") >= 3
    assert "RECO_NB_SMOKE" in text
    readme = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    assert f"`{NAME}`" in readme and "T4 GPU" in readme
    assert "build_rl_notebooks.py" in readme


def test_carried_modules_do_not_include_what_serving_must_not_need():
    paths = _builder().carried_paths()
    assert "reco/rl/experiments.py" in paths and "reco/models/onnx_models.py" in paths
    assert not any(p.startswith(("reco/serving/", "reco/experiments/", "reco/llm/")) for p in paths)
