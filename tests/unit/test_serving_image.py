"""The serving image and the start-up behaviour it relies on (infra/docker, docs/deploy.md).

Nothing here starts Docker. The image was built and measured by hand; what is checked on every
run is what must not drift: that data cannot enter the build context, that the image installs the
core dependencies only, and that a small host loads each model once, before the first request.
"""

from __future__ import annotations

import fnmatch
import threading
import time
from pathlib import Path

from recoapi.settings import Settings

from reco.serving import engine as engine_module
from reco.serving import heap
from reco.serving.engine import ModelStore

ROOT = Path(__file__).resolve().parents[2]
DOCKERFILE = (ROOT / "infra" / "docker" / "api.Dockerfile").read_text(encoding="utf-8")
ENTRYPOINT = (ROOT / "infra" / "docker" / "entrypoint.sh").read_text(encoding="utf-8")


def ignore_rules() -> list[str]:
    lines = (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
    return [line.strip() for line in lines if line.strip() and not line.startswith("#")]


def in_context(path: str) -> bool:
    """Docker's rule: the last matching pattern decides; `!` re-includes."""
    included = True
    for rule in ignore_rules():
        negate = rule.startswith("!")
        pattern = rule.lstrip("!")
        hit = (
            fnmatch.fnmatch(path, pattern)
            or fnmatch.fnmatch(path, pattern.replace("/**", "/*"))
            or (pattern.startswith("**/") and fnmatch.fnmatch(path, "*" + pattern[2:]))
            or (pattern.startswith("**/") and fnmatch.fnmatch(path, pattern[3:]))
            or (pattern.endswith("/**") and path.startswith(pattern[:-2]))
        )
        if hit:
            included = negate
    return included


def test_the_build_context_is_an_allow_list_and_data_cannot_get_in():
    rules = ignore_rules()
    assert rules[0] == "*", "everything is ignored first; what the image needs is listed after"
    for wanted in ("pyproject.toml", "uv.lock", "reco/serving/engine.py", "apps/api/recoapi/main.py",
                   "configs/policies.yaml", "infra/docker/entrypoint.sh"):  # fmt: skip
        assert in_context(wanted), wanted
    for forbidden in (
        "data/processed/interactions.parquet", "artifacts/models/sasrec/model.onnx", "artifacts/pack/live/pack.json",
        ".env.local", ".env", "apps/web/package.json", "notebooks/01_data.ipynb", "tests/conftest.py",
        "apps/api/.env.local", "reco/__pycache__/config.cpython-312.pyc", ".git/config", "PROGRESS.md",
    ):  # fmt: skip
        assert not in_context(forbidden), forbidden


def test_the_image_installs_the_locked_core_only_and_copies_only_code():
    sync = [line.strip() for line in DOCKERFILE.splitlines() if line.strip().startswith("RUN uv sync")]
    assert sync and all("--frozen" in s and "--no-dev" in s for s in sync)
    assert not any("--group" in s or "--all-groups" in s for s in sync), "no training or MLOps group"
    copied = [
        line.split()[1:]
        for line in DOCKERFILE.splitlines()
        if line.startswith("COPY") and "--from=" not in line
    ]
    sources = {src for parts in copied for src in parts[:-1] if not src.startswith("--")}
    assert sources == {"pyproject.toml", "uv.lock", "README.md", "LICENSE", "reco", "apps/api", "configs",
                       "infra/docker/entrypoint.sh"}  # fmt: skip
    assert "torch" not in DOCKERFILE.replace("PyTorch", "")
    for setting in ("RECO_PROFILE=live", "RECO_DATA_DIR=/srv/data", "RECO_ARTIFACTS_DIR=/srv/artifacts",
                    "MALLOC_ARENA_MAX=2", "OMP_NUM_THREADS=1"):  # fmt: skip
        assert setting in DOCKERFILE, setting
    assert "USER reco" in DOCKERFILE and "HEALTHCHECK" in DOCKERFILE
    # the build fails when the image cannot import the gateway or lost its entry script
    check = DOCKERFILE.split("USER reco", 1)[1].split("EXPOSE", 1)[0]
    assert "test -s /app/entrypoint.sh" in check and "import recoapi.main" in check
    # the pack comes from a named build context, in a target that is not the default one
    assert "COPY --from=pack" in DOCKERFILE and DOCKERFILE.rstrip().splitlines()[-1] == "FROM runtime"
    # one worker (canary windows, the shadow queue and the rate limiter live in the process)
    assert "--workers 1" in ENTRYPOINT and "exec python -m uvicorn recoapi.main:app" in ENTRYPOINT
    assert "\r" not in ENTRYPOINT, "a shell script with Windows line endings does not start in the container"


def test_a_model_is_loaded_once_however_many_requests_ask_for_it(tiny_models, tmp_path, monkeypatch):
    """Four request threads that arrive before the first load has finished must not each read the
    archive: on a 512 MB host that was the moment the process was killed."""
    tiny_models.loaded()["itemknn"].save(tmp_path / "itemknn")
    real = engine_module.load_model
    loads: list[str] = []

    def slow(path):
        loads.append(Path(path).name)
        time.sleep(0.2)
        return real(path)

    monkeypatch.setattr(engine_module, "load_model", slow)
    store = ModelStore(root=tmp_path)
    got: list[object] = []
    threads = [threading.Thread(target=lambda: got.append(store.get("itemknn"))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert loads == ["itemknn"] and len(got) == 6 and len({id(m) for m in got}) == 1 and got[0] is not None
    assert store.get("itemknn") is got[0] and loads == ["itemknn"]


def test_preload_loads_what_is_there_and_reports_it(tiny_models, tmp_path):
    for name in ("popular", "itemknn", "ease"):
        tiny_models.loaded()[name].save(tmp_path / name)
    store = ModelStore(root=tmp_path, only={"popular", "itemknn", "sasrec"})
    # `ease` is on the disk but withheld by the profile; `sasrec` is published but not on the disk
    assert store.preload(["ease", "itemknn", "popular", "sasrec"]) == ["itemknn", "popular"]
    assert sorted(store.loaded()) == ["itemknn", "popular"]


def test_preloading_is_on_for_the_live_profile_unless_it_is_set():
    secret = "x" * 48
    assert Settings(reco_profile="live", session_secret=secret, _env_file=None).preload_models is True
    assert Settings(reco_profile="local", _env_file=None).preload_models is False
    assert Settings(reco_profile="local", reco_preload_models=True, _env_file=None).preload_models is True
    # an empty value, as .env.example ships it, is "not set", not an error
    assert Settings(reco_profile="local", reco_preload_models="", _env_file=None).preload_models is False
    live_off = Settings(reco_profile="live", session_secret=secret, reco_preload_models=False, _env_file=None)
    assert live_off.preload_models is False


def test_releasing_the_heap_is_safe_everywhere():
    import sys

    assert heap.release() is sys.platform.startswith("linux")
