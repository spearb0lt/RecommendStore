"""The commit guard: data, weights and secrets are refused; ordinary source files pass."""

from __future__ import annotations

import importlib.util
import random
import string
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location("check_staged", ROOT / "scripts" / "check_staged.py")
guard = importlib.util.module_from_spec(spec)
spec.loader.exec_module(guard)


def _random_tail(n: int, seed: int = 7) -> str:
    rng = random.Random(seed)
    return "".join(rng.choice(string.ascii_letters + string.digits) for _ in range(n))


def test_data_and_weights_are_refused_by_name(tmp_path):
    for name in (
        "data/core/items.parquet", "artifacts/models/ease.npz", "reco/models/weights.pt", "notebooks/out.onnx",
        "mlruns/0/meta.yaml", "index.faiss", "apps/api/dump.sqlite", "embeddings.NPY",
    ):  # fmt: skip
        assert guard.problems_of(name, tmp_path), name
    for name in (
        "reco/models/ease.py",
        "docs/data-card.md",
        "tests/fixtures/tiny.npz",
        "apps/web/src/app/page.tsx",
    ):
        assert guard.problems_of(name, tmp_path) == [], name


def test_secret_files_are_refused_and_the_example_is_not(tmp_path):
    for name in (".env", ".env.local", "infra/.env.production", "certs/server.pem", "deploy/id_rsa", "x.key"):
        assert any("secrets file" in p for p in guard.problems_of(name, tmp_path)), name
    assert guard.problems_of(".env.example", tmp_path) == []
    assert guard.problems_of("reco/environment.py", tmp_path) == []


def test_a_key_shaped_string_is_refused_without_being_printed(tmp_path):
    made_up = "sk-ant-" + _random_tail(48)  # random characters, not a key of any account
    (tmp_path / "notes.md").write_text(f"first line\nkey = {made_up}\n", encoding="utf-8")
    found = guard.problems_of("notes.md", tmp_path)
    assert len(found) == 1 and found[0].startswith("notes.md:2:")
    assert made_up not in found[0] and _random_tail(48)[:12] not in found[0]
    # placeholders in docs and tests pass
    (tmp_path / "docs.md").write_text(
        "OPENAI_API_KEY=sk-xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx\n"
        "ANTHROPIC_API_KEY=sk-ant-example-example-example-example-example\nGROQ_API_KEY=\n",
        encoding="utf-8",
    )
    assert guard.problems_of("docs.md", tmp_path) == []
    # written in two halves so that this test file does not itself look like a key file
    (tmp_path / "id.txt").write_text("-----BEGIN OPENSSH " + "PRIVATE KEY-----\nabc\n", encoding="utf-8")
    assert guard.problems_of("id.txt", tmp_path)


def test_the_location_of_the_keys_file_is_refused(tmp_path):
    # made-up paths, built from halves so that this test file passes its own guard
    (tmp_path / "a.md").write_text(
        "Set RECO_SECRETS_FILE" + "=C:\\Users\\someone\\keys\\.env first.\n", encoding="utf-8"
    )
    (tmp_path / "b.py").write_text('PATH = "D:/work/private/' + '.env"\n', encoding="utf-8")
    (tmp_path / "c.md").write_text(
        "Set `RECO_SECRETS_FILE` in `.env.local` to wherever your keys are.\n", encoding="utf-8"
    )
    assert any("keys file" in p for p in guard.problems_of("a.md", tmp_path))
    assert any("keys file" in p for p in guard.problems_of("b.py", tmp_path))
    assert guard.problems_of("c.md", tmp_path) == []


def test_a_large_source_file_is_refused_and_a_missing_one_is_a_name_check(tmp_path):
    (tmp_path / "big.csv").write_bytes(b"a,b\n" * 600_000)
    assert any("too large" in p for p in guard.problems_of("big.csv", tmp_path))
    assert guard.problems_of("deleted_in_this_commit.py", tmp_path) == []
    (tmp_path / "blob.dat").write_bytes(bytes(range(256)) * 10)
    assert guard.problems_of("blob.dat", tmp_path) == []  # binary and small: only the name rules apply


def test_every_tracked_file_passes():
    listed = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=False)
    if listed.returncode != 0 or not listed.stdout.strip():
        return  # not a git checkout (a source archive): nothing to check
    bad = [p for name in listed.stdout.splitlines() for p in guard.problems_of(name, ROOT)]
    assert bad == []


def test_the_command_fails_with_a_message_and_passes_clean(tmp_path):
    script = str(ROOT / "scripts" / "check_staged.py")
    (tmp_path / "ok.py").write_text("x = 1\n", encoding="utf-8")
    clean = subprocess.run(
        [sys.executable, script, "ok.py"], cwd=tmp_path, capture_output=True, text=True, check=False
    )
    assert clean.returncode == 0 and clean.stderr == ""
    dirty = subprocess.run(
        [sys.executable, script, "ok.py", "data/x.parquet"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )
    assert dirty.returncode == 1 and "never committed" in dirty.stderr
