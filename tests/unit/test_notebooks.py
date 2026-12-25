"""The Colab notebooks carry copies of library code. These tests fail when a copy goes stale."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(script: str):
    spec = importlib.util.spec_from_file_location(script, ROOT / "scripts" / f"{script}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _sources(nb) -> list[tuple[str, str]]:
    return [(c.cell_type, c.source) for c in nb.cells]


@pytest.mark.parametrize(
    ("script", "builder", "name"),
    [
        ("build_data_notebooks", "nb_01", "01_data_stream_filter.ipynb"),
        ("build_data_notebooks", "nb_02", "02_review_text.ipynb"),
        ("build_data_notebooks", "nb_03", "03_rees46_month.ipynb"),
        ("build_train_notebooks", "nb_04", "04_content_embeddings.ipynb"),
        ("build_train_notebooks", "nb_05", "05_train_neural_models.ipynb"),
    ],
)
def test_notebook_on_disk_is_what_the_generator_builds_today(script, builder, name):
    fresh = getattr(_load(script), builder)()
    nbformat.validate(fresh)
    on_disk = nbformat.read(ROOT / "notebooks" / name, as_version=4)
    assert _sources(on_disk) == _sources(fresh), (
        f"notebooks/{name} is stale: run `uv run --no-sync python scripts/{script}.py`"
    )


def test_gpu_notebooks_are_self_contained_and_documented():
    readme = (ROOT / "notebooks" / "README.md").read_text(encoding="utf-8")
    for name in ("04_content_embeddings.ipynb", "05_train_neural_models.ipynb"):
        nb = nbformat.read(ROOT / "notebooks" / name, as_version=4)
        code = [c.source for c in nb.cells if c.cell_type == "code"]
        written = {c.split("\n", 1)[0].split()[1] for c in code if c.startswith("%%writefile")}
        # every `reco` module a written module imports is itself written by the notebook
        for cell in (c for c in code if c.startswith("%%writefile")):
            for line in cell.splitlines():
                line = line.strip()
                if line.startswith("from reco.") and " import " in line:
                    module = line.split()[1]
                    as_file = "src/" + module.replace(".", "/") + ".py"
                    as_package = "src/" + module.replace(".", "/") + "/__init__.py"
                    if module in ("reco.rank.ltr", "reco.rank.train", "reco.eval.cli"):
                        continue  # imported inside functions the notebooks never call
                    assert as_file in written or as_package in written, (
                        f"{name}: {module} is imported but not carried"
                    )
        assert not any("git clone" in c for c in code)
        assert any(c.startswith("%pip install") and "==" in c for c in code), "dependencies must be pinned"
        assert nb.metadata.get("accelerator") == "GPU"
        assert f"`{name}`" in readme, f"{name} is missing from notebooks/README.md"
    assert "T4 GPU" in readme
