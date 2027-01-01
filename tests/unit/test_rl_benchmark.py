"""The RetailRocket benchmark keeps every finished seed: a run that stops continues, and a saved
seed is reused only for the same data and settings. Training itself is faked here (it needs torch
and is tested in test_rl_sqn.py)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import polars as pl
import pytest

from reco.rl import benchmark as bm
from reco.rl import jobs
from reco.rl import preset_eval as pe


@pytest.fixture()
def events(tmp_path):
    rng = np.random.default_rng(0)
    rows = [
        (user, int(rng.integers(0, 30)), "cart" if rng.random() < 0.2 else "view", step)
        for user in range(120)
        for step in range(int(rng.integers(3, 9)))
    ]
    path = tmp_path / "events.parquet"
    pl.DataFrame(rows, schema=["user_id", "item_id", "event", "ts"], orient="row").write_parquet(path)
    return path


kept: list = []  # the job folder each call of the fake trainer was given


@pytest.fixture()
def fake_training(monkeypatch):
    calls: list[int] = []
    kept.clear()

    def fit_models(n_items, data, fits, **kw):
        calls.append(fits[0]["seed"])
        kept.append(kw.get("keep_dir"))
        return {
            f["label"]: SimpleNamespace(
                model=n_items,
                report={
                    "best_val": 0.1 + 0.01 * i + 0.001 * f["seed"],
                    "best_epoch": 1,
                    "seconds": 1.0,
                    "parity_max_abs_diff": 0.0,
                },
            )
            for i, f in enumerate(fits)
        }

    def encoder_score_fn(n_items):
        return lambda states: np.tile(np.arange(n_items, dtype=np.float32), (len(states), 1))

    monkeypatch.setattr(jobs, "fit_models", fit_models)
    monkeypatch.setattr(pe, "encoder_score_fn", encoder_score_fn)
    return calls


def _run(events, out_dir, **kw):
    settings = {"epochs": 2, "grid": bm.GRID[:2], "models": ("GRU", "GRU4Rec"), "isolate": False}
    return bm.run(path=events, out_dir=out_dir, label="synthetic", **{**settings, **kw})


def test_a_finished_seed_is_kept_and_read_back(events, tmp_path, fake_training):
    out = tmp_path / "rl"
    first = _run(events, out, seeds=(0, 1))
    assert fake_training == [0, 1]
    assert sorted(p.name for p in (out / "cells").iterdir()) == [
        "retailrocket__all__e2__s0.json",
        "retailrocket__all__e2__s1.json",
    ]
    again = _run(events, out, seeds=(0, 1, 2))  # a later run with one seed more trains only that one
    assert fake_training == [0, 1, 2]
    assert again["seeds"] == [0, 1, 2] and len(again["per_seed"]) == 3
    assert again["per_seed"][:2] == first["per_seed"]
    assert again["summary"]["GRU"]["purchase_hr10"]["n_seeds"] == 3


def test_a_saved_seed_is_not_reused_for_other_settings_or_other_data(events, tmp_path, fake_training):
    out = tmp_path / "rl"
    _run(events, out, seeds=(0,))
    _run(events, out, seeds=(0,), grid=bm.GRID[1:3])  # another grid, same file name
    assert fake_training == [0, 0]
    _run(events, out, seeds=(0,), grid=bm.GRID[1:3])
    assert fake_training == [0, 0]  # that one is now the saved one
    _run(events, out, seeds=(0,), epochs=3)  # another epoch cap has its own file
    assert fake_training == [0, 0, 0]
    reduced = _run(events, out, seeds=(0,), max_sequences=50)  # a sample is not the full data
    assert fake_training == [0, 0, 0, 0] and not reduced["full_scale"]
    assert (out / "cells" / "retailrocket__50__e2__s0.json").is_file()


def test_nothing_is_kept_when_the_result_is_not_saved(events, tmp_path, fake_training):
    _run(events, tmp_path / "rl", seeds=(0,), save=False)
    _run(events, tmp_path / "rl", seeds=(0,), save=False)
    assert fake_training == [0, 0] and not (tmp_path / "rl").exists()


def test_a_worker_job_gets_a_folder_that_outlives_a_failure(events, tmp_path, fake_training):
    out = tmp_path / "rl"
    _run(events, out, seeds=(0,))
    assert kept == [None]  # fits in this process keep nothing on disk
    _run(events, out, seeds=(1,), isolate=True)
    assert kept[-1] == out / "jobs" / "retailrocket__all__e2__s1"
