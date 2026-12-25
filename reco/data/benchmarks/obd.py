"""Open Bandit Dataset (ZOZO Research): loader for the small official sample.

Source and facts, checked against the live sources on 2026-12-25 (see docs/data-cards/obd.md):

- Paper: Saito, Aihara, Matsutani, Narita, "Open Bandit Dataset and Pipeline: Towards Realistic and
  Reproducible Off-Policy Evaluation", arXiv 2008.07146 (NeurIPS 2021 Datasets and Benchmarks).
- Full data: https://research.zozo.com/data.html links one zip, `open_bandit_dataset.zip`,
  412,931,917 bytes by HTTP Content-Length, about 26M rows by the page's own description. It is NOT
  downloaded by this project.
- Small sample: the `obd/` directory of https://github.com/st-tech/zr-obp (Apache-2.0 repository),
  10,000 rows for each pair of behaviour policy (random, bts) and campaign (all, men, women), 24.3 MB
  in total, no credentials. This is what `download_sample` fetches.

Each row is one item shown in one of three positions of a recommendation slot, with the click and
the probability with which the behaviour policy showed that item in that position.

Column names differ between the upstream README and the files: the README says `action_prob`,
`user_features`, `user_item_affinity`; the CSV header has `propensity_score`, `user_feature_0..3`
and `user-item_affinity_<item>`. The loader follows the files.

This loader does not use the common event schema of `reco.data.benchmarks`: OBD is logged bandit
feedback (action, propensity, reward), not a clickstream.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from reco import config

NAME = "obd"
PAGE_URL = "https://research.zozo.com/data.html"
FULL_ZIP_URL = "https://research.zozo.com/data_release/open_bandit_dataset.zip"
FULL_ZIP_BYTES = 412_931_917  # HTTP Content-Length on 2026-12-25; never downloaded
REPO_URL = "https://github.com/st-tech/zr-obp"
SAMPLE_BASE = "https://raw.githubusercontent.com/st-tech/zr-obp/master/obd"
PAPER_URL = "https://arxiv.org/abs/2008.07146"
BEHAVIOR_POLICIES = ("random", "bts")
CAMPAIGNS = ("all", "men", "women")
N_ACTIONS = {"all": 80, "men": 34, "women": 46}
LEN_LIST = 3
MAX_SAMPLE_BYTES = 200 * 1024 * 1024
OBD_DIR = config.DATA / "benchmarks" / NAME
REQUIRED = ("timestamp", "item_id", "position", "click", "propensity_score")
USER_FEATURES = tuple(f"user_feature_{i}" for i in range(4))
AFFINITY_PREFIX = "user-item_affinity_"


@dataclass
class ObdLog:
    behavior_policy: str
    campaign: str
    n_actions: int
    timestamp: np.ndarray  # [n] int64 milliseconds since the epoch, UTC
    action: np.ndarray  # [n] item id
    position: np.ndarray  # [n] 0, 1, 2 (the files use 1, 2, 3)
    reward: np.ndarray  # [n] click, 0.0 or 1.0
    pscore: np.ndarray  # [n] logged probability of the shown item at its position
    user_features: np.ndarray  # [n, 4] integer codes of the hashed categorical user features
    affinity: np.ndarray  # [n, n_actions] user-item affinity (count of past clicks)
    item_features: np.ndarray  # [n_actions, 4]: column 0 numeric, columns 1-3 integer codes
    len_list: int = LEN_LIST

    def __len__(self) -> int:
        return len(self.action)

    def sorted_by_time(self) -> ObdLog:
        order = np.argsort(self.timestamp, kind="stable")
        return self.take(order)

    def take(self, idx: np.ndarray) -> ObdLog:
        return ObdLog(
            self.behavior_policy,
            self.campaign,
            self.n_actions,
            self.timestamp[idx],
            self.action[idx],
            self.position[idx],
            self.reward[idx],
            self.pscore[idx],
            self.user_features[idx],
            self.affinity[idx],
            self.item_features,
        )


def sample_files() -> list[str]:
    """Relative paths of the twelve files of the official small sample."""
    out = []
    for policy in BEHAVIOR_POLICIES:
        for campaign in CAMPAIGNS:
            out += [f"{policy}/{campaign}/{campaign}.csv", f"{policy}/{campaign}/item_context.csv"]
    return out


def download_sample(root: Path | None = None) -> Path:
    """Fetch the official small sample (about 24 MB) into data/benchmarks/obd/. Refuses to exceed 200 MB."""
    from reco.data.download import fetch_file, remote_size

    root = Path(root or OBD_DIR)
    sizes = {rel: remote_size(f"{SAMPLE_BASE}/{rel}") for rel in sample_files()}
    total = sum(s or 0 for s in sizes.values())
    if total > MAX_SAMPLE_BYTES:
        raise RuntimeError(f"the sample is {total} bytes, above the {MAX_SAMPLE_BYTES} byte limit")
    for rel in sample_files():
        fetch_file(f"{SAMPLE_BASE}/{rel}", root / rel)
    write_manifest(root)
    return root


LICENCE_NOTE = (
    "The sample files are part of the st-tech/zr-obp repository, which is licensed Apache-2.0. The data page "
    "(research.zozo.com/data.html) carried no licence statement for the dataset itself when checked on "
    "2026-12-25, so the dataset's own licence is unverified. The files stay under data/ (gitignored); nothing "
    "derived from them is committed. Cite arXiv 2008.07146 when using the data."
)


def write_manifest(root: Path | None = None) -> Path:
    """Write data/benchmarks/obd/manifest.json: sources, licence note, and size, hash and row counts of
    the files that are present."""
    import hashlib
    import json

    root = Path(root or OBD_DIR)
    files = {}
    for rel in sample_files():
        path = root / rel
        if path.is_file():
            files[rel] = {
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
    manifest = {
        "name": NAME,
        "page": PAGE_URL,
        "paper": PAPER_URL,
        "licence": LICENCE_NOTE,
        "source": {
            "sample": f"{REPO_URL}/tree/master/obd",
            "sample_base_url": SAMPLE_BASE,
            "full_zip": FULL_ZIP_URL,
            "full_zip_bytes": FULL_ZIP_BYTES,
            "full_zip_downloaded": False,
        },
        "files": files,
        "bytes": sum(f["bytes"] for f in files.values()),
        "pairs": describe(root)["pairs"],
        "written_at": datetime.now(UTC).isoformat(timespec="seconds"),
    }
    out = root / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return out


def _codes(values: list[Any]) -> np.ndarray:
    """Stable integer codes for hashed categorical values (sorted order, so runs agree)."""
    table = {v: i for i, v in enumerate(sorted({str(v) for v in values}))}
    return np.array([table[str(v)] for v in values], dtype=np.int32)


def load(behavior_policy: str, campaign: str, root: Path | None = None) -> ObdLog:
    """Load one (behaviour policy, campaign) pair of the sample."""
    if behavior_policy not in BEHAVIOR_POLICIES or campaign not in CAMPAIGNS:
        raise ValueError(f"behaviour policy must be in {BEHAVIOR_POLICIES} and campaign in {CAMPAIGNS}")
    folder = Path(root or OBD_DIR) / behavior_policy / campaign
    path = folder / f"{campaign}.csv"
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; run `reco.data.benchmarks.obd.download_sample()` first")
    df = pl.read_csv(path, infer_schema_length=2000)
    missing = [c for c in (*REQUIRED, *USER_FEATURES) if c not in df.columns]
    if missing:
        raise ValueError(f"{path} lacks the documented columns {missing}")
    aff_cols = sorted(
        (c for c in df.columns if c.startswith(AFFINITY_PREFIX)), key=lambda c: int(c[len(AFFINITY_PREFIX) :])
    )
    items = pl.read_csv(folder / "item_context.csv").sort("item_id")
    n_actions = items.height
    if len(aff_cols) != n_actions:
        raise ValueError(
            f"{path}: {len(aff_cols)} affinity columns but {n_actions} items in item_context.csv"
        )
    action = df["item_id"].to_numpy().astype(np.int64)
    position = df["position"].to_numpy().astype(np.int64) - 1
    pscore = df["propensity_score"].to_numpy().astype(np.float64)
    if action.min() < 0 or action.max() >= n_actions:
        raise ValueError(f"{path}: item_id outside 0..{n_actions - 1}")
    if position.min() < 0 or position.max() >= LEN_LIST:
        raise ValueError(f"{path}: position outside 1..{LEN_LIST}")
    if not ((pscore > 0) & (pscore <= 1)).all():
        raise ValueError(f"{path}: propensity_score outside (0, 1]")
    ts = df["timestamp"].str.to_datetime(time_zone="UTC").dt.epoch("ms").to_numpy().astype(np.int64)
    item_features = np.column_stack(
        [items["item_feature_0"].to_numpy().astype(np.float64)]
        + [_codes(items[f"item_feature_{i}"].to_list()).astype(np.float64) for i in (1, 2, 3)]
    )
    return ObdLog(
        behavior_policy=behavior_policy,
        campaign=campaign,
        n_actions=n_actions,
        timestamp=ts,
        action=action,
        position=position,
        reward=df["click"].to_numpy().astype(np.float64),
        pscore=pscore,
        user_features=np.column_stack([_codes(df[c].to_list()) for c in USER_FEATURES]),
        affinity=df.select(aff_cols).to_numpy().astype(np.float32),
        item_features=item_features,
    )


def describe(root: Path | None = None) -> dict[str, Any]:
    """Row counts, click counts, propensity ranges and file sizes of whatever part of the sample is present."""
    root = Path(root or OBD_DIR)
    out: dict[str, Any] = {"name": NAME, "root": str(root), "pairs": [], "bytes": 0}
    for rel in sample_files():
        if (root / rel).is_file():
            out["bytes"] += (root / rel).stat().st_size
    for policy in BEHAVIOR_POLICIES:
        for campaign in CAMPAIGNS:
            if not (root / policy / campaign / f"{campaign}.csv").is_file():
                continue
            log = load(policy, campaign, root)
            out["pairs"].append(
                {
                    "behavior_policy": policy,
                    "campaign": campaign,
                    "rows": len(log),
                    "n_actions": log.n_actions,
                    "clicks": int(log.reward.sum()),
                    "ctr": float(log.reward.mean()),
                    "pscore_min": float(log.pscore.min()),
                    "pscore_max": float(log.pscore.max()),
                    "first": datetime.fromtimestamp(int(log.timestamp.min()) / 1000, UTC).isoformat(),
                    "last": datetime.fromtimestamp(int(log.timestamp.max()) / 1000, UTC).isoformat(),
                }
            )
    return out
