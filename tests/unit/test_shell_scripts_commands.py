"""The shell scripts call `reco` commands that exist, with options those commands have.

The scripts run for hours (a clean-clone run, the rebuild after tuning): a renamed command or
option would stop one of them in the middle of the night. This reads every `reco ...` call of
`scripts/**/*.sh` and checks it against the command tree, without running anything.
"""

from __future__ import annotations

import re
import shlex
from pathlib import Path

import pytest
import typer

from reco.cli import app

ROOT = Path(__file__).resolve().parents[2]
# `reco x y ...` through the scripts' own `reco()` helper, or `python -m reco x y ...`
CALL = re.compile(r"(?:^|\s)(?:python -m reco|reco)\s+(?=[a-z])(?P<rest>.*)$")
SHELL_END = {"|", "||", "&&", ";", "&", ">", ">>", "2>&1", "then", "do"}


def calls() -> list[tuple[str, int, list[str]]]:
    found = []
    for script in sorted((ROOT / "scripts").rglob("*.sh")):
        for no, line in enumerate(script.read_text(encoding="utf-8").splitlines(), start=1):
            text = line.strip()
            if text.startswith(("#", "reco()", "step ", "echo ")):  # comments, the helper, messages
                continue
            match = CALL.search(text)
            if not match:
                continue
            words: list[str] = []
            for word in shlex.split(match.group("rest").rstrip(";")):
                if word in SHELL_END or word.startswith((">", "2>")):
                    break
                words.append(word.rstrip(";"))
            found.append((script.relative_to(ROOT).as_posix(), no, words))
    return found


def test_the_scripts_are_read():
    scripts = {script for script, _, _ in calls()}
    assert {
        "scripts/rebuild_after_tuning.sh",
        "scripts/clean_clone_run.sh",
        "scripts/colab/tune_loop.sh",
    } <= scripts
    assert len(calls()) >= 35


@pytest.mark.parametrize(
    ("script", "line", "words"), calls(), ids=lambda v: str(v) if not isinstance(v, list) else ""
)
def test_the_command_and_its_options_exist(script: str, line: int, words: list[str]):
    command = typer.main.get_command(app)
    rest = list(words)
    while rest and hasattr(command, "commands"):
        assert rest[0] in command.commands, (
            f"{script}:{line}: no command `{rest[0]}` in `reco {' '.join(words)}`"
        )
        command = command.commands[rest.pop(0)]
    assert not hasattr(command, "commands"), (
        f"{script}:{line}: `reco {' '.join(words)}` names a group, not a command"
    )
    known = {opt for param in command.params for opt in (*param.opts, *param.secondary_opts)}
    used = [word.split("=")[0] for word in rest if word.startswith("--")]
    unknown = [opt for opt in used if opt not in known]
    assert not unknown, f"{script}:{line}: `reco {' '.join(words)}` has no option {unknown}"
