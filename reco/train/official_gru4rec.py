"""Check of this project's GRU4Rec against the official PyTorch implementation.

Hidasi and Czapp (RecSys 2023, "The Effect of Third Party Implementations on Reproducibility")
show that re-implementations of GRU4Rec often lose a large part of its accuracy. This module
answers the question that paper raises for this repository: on the same interactions, the same
users and the same metric, does the official code beat `reco.train.sequential`'s GRU4Rec?

The official code (github.com/hidasib/GRU4Rec_PyTorch_Official; its README says it is free for
research and education and that commercial use needs the author's permission) is **not** part of
this repository. The caller names a directory that holds a clone, and the module loads it from
there. Nothing from it is copied.

How the comparison is made:

1. A user's history is one session, oldest first, which is also what this project's GRU4Rec is
   trained on. Users with fewer than two interactions have no transition and are left out.
2. For each shipped parameter file asked for, the official model is trained on the training
   period and scored on the validation period. The best one is refitted on training plus
   validation and scored once on the test period. That is the leaderboard's own rule.
3. Scoring uses `reco.eval.evaluator.evaluate`, so the users, the exclusion of items already
   bought, the metrics and the bootstrap are those of every other row. `OfficialAdapter` runs the
   official network over a history with the official layers' own methods and maps the scores back
   to this project's item indices.

One official option is changed: `compatibility_mode` is off (see `train_official` for why).

The official parameter files were tuned by its author on other datasets, not on this one, and the
official tuning script (200 trials) is not run. The result therefore says whether this project's
model keeps up with the reference at the reference's published settings, not which of the two is
better when both are tuned.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from collections.abc import Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np

from reco import config
from reco.data.store import TEST, TRAIN, VAL, Dataset
from reco.eval.evaluator import EvalConfig, EvalResult, evaluate
from reco.models.base import HistoryBatch, Recommender

REPO_URL = "https://github.com/hidasib/GRU4Rec_PyTorch_Official"
DEFAULT_PARAMFILES = ("retailrocket_bprmax_shared_best", "rees46_xe_shared_best")
OUT_PATH = config.ARTIFACTS / "eval" / "checks" / "gru4rec_official.json"


def _log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def load_official(repo: Path) -> Any:
    """The official `gru4rec_pytorch` module, imported from a clone at `repo`."""
    path = Path(repo) / "gru4rec_pytorch.py"
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Clone {REPO_URL} and pass its directory with --repo "
            "(the code is not redistributed with this project)."
        )
    spec = importlib.util.spec_from_file_location("gru4rec_pytorch_official", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def load_params(repo: Path, name: str) -> dict[str, Any]:
    """One of the parameter files the official repository ships (`paramfiles/<name>.py`)."""
    path = Path(repo) / "paramfiles" / f"{name}.py"
    if not path.is_file():
        raise FileNotFoundError(f"parameter file {path} not found")
    spec = importlib.util.spec_from_file_location(f"gru4rec_params_{name}", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return dict(module.gru4rec_params)


def sessions_frame(ds: Dataset, upto: int) -> Any:
    """Every user's history up to `upto` as one session, in the official column names."""
    import pandas as pd

    hist = ds.histories(upto)
    lengths = hist.lengths()
    keep = np.repeat(lengths >= 2, lengths)
    users = np.repeat(np.arange(ds.n_users, dtype=np.int32), lengths)
    return pd.DataFrame(
        {
            "SessionId": users[keep],
            "ItemId": np.asarray(hist.items, dtype=np.int64)[keep],
            "Time": np.asarray(hist.ts, dtype=np.int64)[keep],
        }
    )


class OfficialAdapter(Recommender):
    """Scores a history with a trained official GRU4Rec. Evaluation only: it is never served."""

    name = "gru4rec_official"
    family = "sequential"
    needs_torch_to_fit = True

    def __init__(self, gru: Any, n_items: int, label: str = "gru4rec_official") -> None:
        super().__init__(label=label)
        self.name = label
        self.gru = gru
        self.n_items = n_items
        item_ids = np.asarray(gru.data_iterator.itemidmap.index.values, dtype=np.int64)
        positions = np.asarray(gru.data_iterator.itemidmap.values, dtype=np.int64)
        # this project's item index -> the official model's row, -1 for an item it never saw
        self.to_official = np.full(n_items, -1, dtype=np.int64)
        self.to_official[item_ids] = positions
        self.ours = np.empty(len(item_ids), dtype=np.int64)  # official row -> this project's index
        self.ours[positions] = item_ids

    def fit(self, ds: Dataset, upto: int = 0) -> OfficialAdapter:
        raise RuntimeError("the official model is trained by reco.train.official_gru4rec.train_official")

    def score(self, batch: HistoryBatch) -> np.ndarray:
        import torch

        model = self.gru.model
        device = self.gru.device
        seqs = []
        for h in batch.items:
            mapped = self.to_official[np.asarray(h, dtype=np.int64)]
            seqs.append(mapped[mapped >= 0])
        n = len(seqs)
        lengths = np.array([len(s) for s in seqs], dtype=np.int64)
        longest = int(lengths.max()) if n else 0
        padded = np.zeros((n, longest), dtype=np.int64)  # right-aligned: every history ends at the last step
        for row, s in enumerate(seqs):
            if len(s):
                padded[row, longest - len(s) :] = s
        with torch.no_grad():
            hidden = [torch.zeros((n, size), dtype=torch.float32, device=device) for size in model.layers]
            for step in range(longest):
                active = np.flatnonzero(lengths >= longest - step)
                idx = torch.as_tensor(active, device=device)
                x = torch.as_tensor(padded[active, step], device=device)
                h_active = [h[idx] for h in hidden]
                # the body of GRU4RecModel.forward, without scoring the catalog at every step
                e, _, _ = model.embed(x, h_active, None)
                if not (model.constrained_embedding or model.embedding):
                    h_active[0] = e
                model.hidden_step(e, h_active, training=False)
                for layer, h in enumerate(h_active):
                    hidden[layer][idx] = h
            scores = model.score_items(hidden[-1], model.Wy.weight, model.By.weight).cpu().numpy()
        out = np.full((n, self.n_items), -np.inf, dtype=np.float32)
        out[:, self.ours] = scores
        return out

    def _save(self, path: Path) -> None:
        raise RuntimeError("the official model is not saved: it is a reference for one comparison")

    def _load(self, path: Path) -> None:
        raise RuntimeError("the official model is not saved: it is a reference for one comparison")


def train_official(
    official: Any, ds: Dataset, upto: int, params: dict[str, Any], device: str, label: str
) -> tuple[OfficialAdapter, float]:
    """Train the official model on the sessions up to `upto`, the way its own run.py does."""
    import torch

    gru = official.GRU4Rec(device=torch.device(device))
    gru.set_params(**params)
    data = sessions_frame(ds, upto)
    t0 = time.time()
    # compatibility_mode re-draws the initial weights with NumPy so that they match the Theano
    # version bit for bit. Under NumPy 2 that code promotes to float64 and PyTorch refuses the
    # assignment, so it is switched off: the weights then come from the model's own
    # reset_parameters(), which draws the same uniform distribution with PyTorch.
    gru.fit(data, compatibility_mode=False)
    seconds = time.time() - t0
    if getattr(gru, "error_during_train", False):
        raise RuntimeError(f"official GRU4Rec ({label}) stopped with a NaN loss")
    gru.model.eval()
    return OfficialAdapter(gru, ds.n_items, label=label), seconds


def _plain(params: dict[str, Any]) -> dict[str, Any]:
    """Parameters as they are written to JSON and compared with a saved copy."""
    return {k: (list(v) if isinstance(v, (list, tuple)) else v) for k, v in params.items()}


def partial_path(out_path: Path) -> Path:
    """Where the validation results of a run in progress are kept, next to its final file."""
    return out_path.with_name(out_path.stem + ".partial.json")


def write_partial(
    path: Path, dataset_version: str, eval_users: int | None, tried: list[dict[str, Any]]
) -> None:
    """Save the validation results so far: one parameter file takes hours to train."""
    path.parent.mkdir(parents=True, exist_ok=True)
    body = {"dataset_version": dataset_version, "eval_users": eval_users, "tried": tried}
    path.write_text(json.dumps(body, indent=2, default=float), encoding="utf-8")


def read_partial(
    path: Path, dataset_version: str, eval_users: int | None, paramfile: str, params: dict[str, Any]
) -> dict[str, Any] | None:
    """
    The saved validation result of one parameter file, or None.

    Only a result measured on the same dataset, with the same number of users and with exactly the
    parameters the file holds now is reused; anything else is trained again.
    """
    try:
        saved = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(saved, dict) or saved.get("dataset_version") != dataset_version:
        return None
    if saved.get("eval_users") != eval_users:
        return None
    for entry in saved.get("tried") or []:
        if (
            entry.get("paramfile") == paramfile
            and entry.get("params") == _plain(dict(params))
            and "val" in entry
        ):
            return entry
    return None


def _row(result: EvalResult) -> dict[str, Any]:
    return {
        "n_users": result.n_users,
        "metrics": {k: result.metrics[k] for k in _ROW_KEYS if k in result.metrics},
    }


def verdict(ours: dict[str, float], official: dict[str, float]) -> str:
    """A plain reading of the two NDCG@10 intervals."""
    ratio = ours["value"] / official["value"] if official["value"] else float("inf")
    if ours["ci_low"] > official["ci_high"]:
        return f"this project's GRU4Rec is ahead ({ratio:.2f} of the official score; the intervals do not overlap)"
    if official["ci_low"] > ours["ci_high"]:
        return f"the official GRU4Rec is ahead (this project's reaches {ratio:.2f} of its score; the intervals do not overlap)"
    return f"the two are not separated (ratio {ratio:.2f}; the intervals overlap)"


_ROW_KEYS = ("ndcg@10", "recall@10", "mrr@10", "coverage@10", "ndcg@20", "recall@20")


def refresh_ours(
    ds: Dataset,
    out_path: Path = OUT_PATH,
    test_row: Path | None = None,
    ours_dir: Path | None = None,
) -> dict[str, Any]:
    """Put this project's side of a saved check up to date after its GRU4Rec was trained again,
    without training the official model again (hours) and without reading the test period again.

    The official side does not depend on this project's model. This project's side of the check is
    the evaluator's test score of the served model on the leaderboard's users, and that is what the
    model's saved test row holds (the two were equal to the last digit when the check ran). So the
    row is copied in, if it is the served model's (same settings) and of the same number of users,
    and the verdict is read again.
    """
    test_row = test_row or config.ARTIFACTS / "eval" / "test" / "gru4rec.json"
    ours_dir = ours_dir or config.ARTIFACTS / "models" / "gru4rec"
    saved = json.loads(out_path.read_text(encoding="utf-8"))
    row = json.loads(test_row.read_text(encoding="utf-8"))
    params = json.loads((ours_dir / "model.json").read_text(encoding="utf-8"))["params"]
    if saved.get("dataset_version") != ds.version:
        raise ValueError(f"the saved check is of dataset {saved.get('dataset_version')}, not {ds.version}")
    if row.get("split") != "test" or row.get("params") != params:
        raise ValueError(f"{test_row} is not the test row of the model in {ours_dir}")
    if row.get("n_users") != saved["official_test"]["n_users"]:
        raise ValueError(
            f"the test row has {row.get('n_users')} users, the official model was scored on "
            f"{saved['official_test']['n_users']}"
        )
    saved["ours_test"] = {
        "n_users": row["n_users"],
        "metrics": {k: row["metrics"][k] for k in _ROW_KEYS if k in row["metrics"]},
    }
    saved["ours_params"] = params
    saved["verdict"] = verdict(
        saved["ours_test"]["metrics"]["ndcg@10"], saved["official_test"]["metrics"]["ndcg@10"]
    )
    now = datetime.now(UTC)
    saved["ours_refreshed_at"] = now.isoformat(timespec="seconds")
    saved["ours_note"] = (
        f"This project's row is the test score of its model as served since {now.date().isoformat()}, "
        f"put in from the model's saved test row; the official row was measured on "
        f"{str(saved.get('generated_at', ''))[:10]} and is unchanged. The two did not have the same "
        "tuning budget (caveat above), so a lead of either is not a statement about the implementations."
    )
    out_path.write_text(json.dumps(saved, indent=2, default=float), encoding="utf-8")
    o, f = saved["ours_test"]["metrics"]["ndcg@10"], saved["official_test"]["metrics"]["ndcg@10"]
    _log(
        f"test ndcg@10: this project {o['value']:.4f} [{o['ci_low']:.4f}, {o['ci_high']:.4f}] (from its "
        f"test row), official {f['value']:.4f} [{f['ci_low']:.4f}, {f['ci_high']:.4f}] (as saved) -> "
        f"{saved['verdict']}"
    )
    return saved


def run_check(
    repo: Path,
    ds: Dataset,
    paramfiles: Sequence[str] = DEFAULT_PARAMFILES,
    eval_users: int | None = 50_000,
    device: str | None = None,
    ours_dir: Path | None = None,
    out_path: Path | None = OUT_PATH,
) -> dict[str, Any]:
    import torch

    from reco.models import load_model

    device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    if device == "cuda":
        device = "cuda:0"
    official = load_official(repo)
    val_cfg = EvalConfig(split=VAL, max_users=eval_users)
    test_cfg = EvalConfig(split=TEST, max_users=eval_users)

    partial = partial_path(out_path) if out_path is not None else None
    tried: list[dict[str, Any]] = []
    for name in paramfiles:
        params = load_params(repo, name)
        done = read_partial(partial, ds.version, eval_users, name, params) if partial else None
        if done is not None:
            tried.append(done)
            _log(
                f"official GRU4Rec, {name}: validation result of an earlier, stopped run reused "
                f"(ndcg@10={done['val']['metrics']['ndcg@10']['value']:.4f})"
            )
            continue
        _log(f"official GRU4Rec, {name}: training on the training period ({device})")
        model, seconds = train_official(official, ds, TRAIN, params, device, f"gru4rec_official[{name}]")
        result = evaluate(model, ds, val_cfg)
        tried.append(
            {
                "paramfile": name,
                "params": _plain(params),
                "train_seconds": round(seconds, 1),
                "val": _row(result),
            }
        )
        _log(
            f"official GRU4Rec, {name}: val ndcg@10={result.metrics['ndcg@10']['value']:.4f} "
            f"recall@10={result.metrics['recall@10']['value']:.4f} ({seconds:.0f}s to train)"
        )
        del model
        if device.startswith("cuda"):
            torch.cuda.empty_cache()
        if partial is not None:
            write_partial(partial, ds.version, eval_users, tried)

    best = max(tried, key=lambda t: t["val"]["metrics"]["ndcg@10"]["value"])
    _log(f"official GRU4Rec: {best['paramfile']} chosen on validation; refitting on training + validation")
    model, seconds = train_official(
        official, ds, VAL, load_params(repo, best["paramfile"]), device, "gru4rec_official"
    )
    official_test = evaluate(model, ds, test_cfg)
    del model

    ours = load_model(Path(ours_dir or config.ARTIFACTS / "models" / "gru4rec"))
    ours_test = evaluate(ours, ds, test_cfg)
    o, f = ours_test.metrics["ndcg@10"], official_test.metrics["ndcg@10"]
    summary = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "dataset_version": ds.version,
        "official_repo": REPO_URL,
        "protocol": (
            "One session per user history. Official model: each listed parameter file trained on the "
            "training period and scored on validation; the best refitted on training + validation and "
            "scored once on the test period. Both models are scored by reco.eval.evaluator on the same "
            "users, with items already bought excluded."
        ),
        "caveat": (
            "The official parameter files were tuned on other datasets and the official tuning script "
            "was not run; this project's GRU4Rec had its own tuning budget (see its model card)."
        ),
        "tried": tried,
        "chosen": best["paramfile"],
        "official_refit_seconds": round(seconds, 1),
        "official_test": _row(official_test),
        "ours_test": _row(ours_test),
        "ours_params": ours.params,
        "verdict": verdict(o, f),
    }
    _log(
        f"test ndcg@10: this project {o['value']:.4f} [{o['ci_low']:.4f}, {o['ci_high']:.4f}], "
        f"official {f['value']:.4f} [{f['ci_low']:.4f}, {f['ci_high']:.4f}] -> {summary['verdict']}"
    )
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, default=float), encoding="utf-8")
        partial_path(out_path).unlink(missing_ok=True)  # everything in it is in the summary now
    return summary
