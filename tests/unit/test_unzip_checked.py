"""`scripts/local/unzip_checked.py`: a downloaded zip goes into a new folder, or nowhere."""

from __future__ import annotations

import importlib.util
import zipfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]


@pytest.fixture(scope="module")
def unzip():
    spec = importlib.util.spec_from_file_location(
        "unzip_checked", ROOT / "scripts" / "local" / "unzip_checked.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _zip(path: Path, members: dict[str, str]) -> Path:
    with zipfile.ZipFile(path, "w") as archive:
        for name, text in members.items():
            archive.writestr(name, text)
    return path


def test_a_sound_archive_is_unpacked_into_a_new_folder(unzip, tmp_path):
    source = _zip(tmp_path / "a.zip", {"configs/models/x.yaml": "a: 1", "artifacts/eval/test/x.json": "{}"})
    assert unzip.unpack(source, tmp_path / "out") == (2, 6)
    assert (tmp_path / "out/configs/models/x.yaml").read_text() == "a: 1"


def test_a_folder_that_holds_something_is_refused(unzip, tmp_path):
    source = _zip(tmp_path / "a.zip", {"x.txt": "1"})
    (tmp_path / "out").mkdir()
    (tmp_path / "out/earlier.txt").write_text("from another download")
    with pytest.raises(SystemExit, match="not empty"):
        unzip.unpack(source, tmp_path / "out")
    assert not (tmp_path / "out/x.txt").exists()


@pytest.mark.parametrize("name", ["../escape.txt", "a/../../escape.txt", "/abs.txt"])
def test_a_member_that_leaves_the_folder_is_refused_before_anything_is_written(unzip, tmp_path, name):
    source = _zip(tmp_path / "a.zip", {"ok.txt": "1", name: "2"})
    with pytest.raises(SystemExit, match="would leave the target folder"):
        unzip.unpack(source, tmp_path / "out")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "escape.txt").exists()
