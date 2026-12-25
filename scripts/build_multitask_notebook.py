"""Regenerate `notebooks/07_multitask_ranker.ipynb` from the library source.

Built the same way as the other GPU notebooks (`scripts/build_train_notebooks.py`, whose helpers and
Colab setup cell are reused): the notebook carries the modules it runs as `%%writefile` cells,
verbatim, and imports them from the folder it has just written. No git clone, no import from this
repository.

    uv run --no-sync python scripts/build_multitask_notebook.py

Run it again whenever a module listed in `PATHS` changes, or when the shared setup cell changes.
`tests/unit/test_multitask_notebook.py` fails when the notebook on disk is stale.
`scripts/run_notebook_smoke.py notebooks/07_multitask_ranker.ipynb` runs it locally on a planted funnel.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
NAME = "07_multitask_ranker.ipynb"


def _shared():
    spec = importlib.util.spec_from_file_location(
        "build_train_notebooks", ROOT / "scripts" / "build_train_notebooks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = _shared()

# Everything the notebook runs. The simulator is not carried: simulated logs are prepared on the
# machine that holds the fitted world and arrive here as a finished table.
PATHS = (
    "reco/__init__.py",
    "reco/config.py",
    "reco/rank/__init__.py",
    "reco/rank/multitask.py",
    "reco/rank/multitask_metrics.py",
    "reco/rank/multitask_data.py",
    "reco/rank/multitask_report.py",
    "reco/train/__init__.py",
    "reco/train/export.py",
    "reco/train/multitask.py",
)
SECTION = {
    "reco/config.py": "Paths. `RECO_ROOT` points every path at the notebook's work folder.",
    "reco/rank/multitask.py": "The served side: the feature specification, the store's feature rows and the ONNX scorer.",
    "reco/rank/multitask_metrics.py": "AUC, log loss, calibration error and the cluster bootstrap.",
    "reco/rank/multitask_data.py": "The training table, the REES46 preparation and the planted funnel of the self-test.",
    "reco/rank/multitask_report.py": "The LightGBM baseline, the evaluation and the Lab document.",
    "reco/train/export.py": "ONNX export and the parity check against PyTorch.",
    "reco/train/multitask.py": "The network (DCN-V2 cross layers, MMoE, ESMM chain), its baselines and the training protocol.",
}

DATA = '''
import json
import shutil
import zipfile

import numpy as np

from reco.rank import multitask_data as D

assert Path(D.__file__).resolve().is_relative_to((WORK / "src").resolve()), "the notebook must run its own copy"
TABLES = []  # names under artifacts/multitask/ that will be trained on


def fetch(rel, names):
    """Copy files from Drive (MyDrive/RecommendStore/<rel>/) into the work folder, when they are there."""
    target = WORK / rel
    if all((target / n).exists() for n in names):
        return True
    if DRIVE_DIR is not None and all((DRIVE_DIR / rel / n).exists() for n in names):
        target.mkdir(parents=True, exist_ok=True)
        for n in names:
            shutil.copy2(DRIVE_DIR / rel / n, target / n)
        return True
    return False


def upload(rel, names, what):
    """Ask for a zip that holds the named files (Colab only)."""
    from google.colab import files

    print(f"Upload a zip with {what}: {', '.join(names)}")
    target = WORK / rel
    target.mkdir(parents=True, exist_ok=True)
    for name in files.upload():
        with zipfile.ZipFile(name) as z:
            for member in z.namelist():
                if Path(member).name in names:
                    (target / Path(member).name).write_bytes(z.read(member))
    return all((target / n).exists() for n in names)


if SMOKE:
    # a planted funnel with known probabilities: SYNTHETIC, not shoppers
    D.synthetic_funnel(n=20_000, seed=SEED).save(D.data_dir("synthetic"))
    TABLES.append("synthetic")
else:
    if "rees46" in SOURCES:
        rel = f"benchmarks/{REES46_NAME}"
        have = fetch(rel, ["events.parquet"]) or (
            IN_COLAB and upload(rel, ["events.parquet"], "the benchmark events of notebook 03")
        )
        if have:
            table = D.prepare_rees46(WORK / rel / "events.parquet", name=REES46_NAME, user_sample_pct=REES46_USER_PCT)
            print(REES46_NAME, json.dumps(table.summary()))
            print("REES46 has no impressions: the funnel is view -> cart -> purchase, with no click stage.")
            TABLES.append(REES46_NAME)
        else:
            print(f"no {rel}/events.parquet: run notebook 03 first; skipping the benchmark")
    if "sim" in SOURCES:
        rel = "artifacts/multitask/sim"
        names = ["data.npz", "spec.json", "items.npz"]
        have = fetch(rel, names) or (
            IN_COLAB and upload(rel, names, "the simulated table (`reco rank multitask prepare --source sim`)")
        )
        if have:
            table = D.FunnelData.load(WORK / rel)
            assert table.spec.simulated, "the store table must be labelled as simulated"
            print("SIMULATED DATA: every label of this table was drawn from the simulator.")
            print("sim", json.dumps(table.summary()))
            TABLES.append("sim")
        else:
            print(f"no {rel}: prepare it on the machine that holds the simulator; skipping the store model")
assert TABLES, "nothing to train on"
'''

TRAIN = """
from reco.rank.multitask import StoreItems
from reco.rank.multitask_report import LABELS, run_source_isolated
from reco.train import multitask as T

cfg = T.TrainConfig(epochs=EPOCHS, batch_size=BATCH_SIZE, lr=LEARNING_RATE, patience=PATIENCE, seed=SEED)
if SMOKE:
    cfg = T.TrainConfig(epochs=6, batch_size=512, patience=2, seed=SEED, device="cpu", threads=2)

results = {}
for name in TABLES:
    folder = D.data_dir(name)
    table = D.FunnelData.load(folder)
    if table.spec.simulated:
        print(f"SIMULATED DATA: the model trained on `{name}` is labelled as simulated.")
    items = StoreItems.load(folder / "items.npz") if (folder / "items.npz").exists() else None
    summary = T.train_all(table, cfg=cfg, out_dir=folder, items=items)
    print(name, "ONNX against PyTorch, largest difference:", summary["export"]["parity_max_abs_diff"])
    (folder / "predictions_lightgbm.npz").unlink(missing_ok=True)
    # the tree baseline and the metrics run in a fresh process: LightGBM never shares one with PyTorch
    results[name] = run_source_isolated(name, n_boot=40 if SMOKE else BOOT, seed=SEED)
"""

RESULTS = """
for name, result in results.items():
    tag = "SIMULATED " if result["simulated"] else ""
    for task in result["tasks"]:
        stage = result["stages"][task]
        print(f"\\n{tag}{name} / {task}: {stage['positives']:,} positives in {result['test_rows']:,} test rows")
        for model, m in stage["models"].items():
            print(
                f"  {LABELS.get(model, model):42s} AUC {m['auc']['value']:.4f} "
                f"[{m['auc']['ci_low']:.4f}, {m['auc']['ci_high']:.4f}]  log loss {m['log_loss']['value']:.5f}  "
                f"vs base rate {m['rel_log_loss']['value']:.4f}  {m.get('vs_multitask', '')}"
            )

from reco.rank.multitask_report import write_lab_doc

print("\\nLab document:", write_lab_doc())
"""


def nb_07() -> nbformat.NotebookNode:
    intro = f"""
# 07. Multi-task ranker: click, cart and purchase

Trains model 19 of the plan: one network with a tower per funnel stage. Embeddings and dense features
go through DCN-V2 cross layers (Wang et al., WWW 2021) into an MMoE shared bottom (Ma et al., KDD
2018); the towers are tied by an ESMM-style probability chain (Ma et al., SIGIR 2018), so every stage
is fitted and scored over all rows, not over the rows that reached the earlier stage. The same code
trains the baselines: the model without cross layers, with a single expert, one MLP per stage, the
conventional chain of conditional models, and one LightGBM classifier per stage.

Two tables, each split by time (train, validation, test):

| Table | What it is | Stages |
|---|---|---|
| `rees46` | REES46 events, **real**. No impressions, so there is no click stage: a row is a product view | view -> cart -> purchase |
| `sim` | Logs of the store's simulator, **SIMULATED**. A row is an impression with its slot | click -> cart -> purchase |

Protocol, the same for every model: fit on the training period with early stopping on the validation
period, refit on train plus validation for the chosen number of epochs, score the test period once.

**Runtime settings:** runtime type Python 3, hardware accelerator **T4 GPU**, high-RAM **not
needed**.

**Input.** For the benchmark: `events.parquet` of notebook 03
(`MyDrive/RecommendStore/benchmarks/rees46/`, or a zip upload). For the store model: the prepared
simulated table (`data.npz`, `spec.json`, `items.npz` under
`MyDrive/RecommendStore/artifacts/multitask/sim/`, or a zip upload). The simulated table is made on the
machine that holds the fitted simulator, with `reco rank multitask prepare --source sim`; this notebook
does not run the simulator. A missing input skips its half.

**Output** (to `MyDrive/RecommendStore/` when Drive is mounted, otherwise a zip download):
`artifacts/multitask/<table>/model/` (`model.onnx`, `spec.json`, and `items.npz` for the store model),
`training.json`, `results.json`, the saved predictions, and the Lab document
`artifacts/lab/multitask.json`. Copy `artifacts/multitask/` and `artifacts/lab/multitask.json` into the
repository root on the serving machine.

**Expected runtime:** not yet timed in Colab. On a laptop CPU (2 threads) one epoch over 506,000 rows
took about 5 seconds, all neural fits on that table about 3 minutes (176 s), and the LightGBM baseline
with 300 bootstrap resamples a little over 2 minutes on the simulated table of 1,000,000 rows. The
multi-category month of notebook 03 is larger than the 631,000-row electronics table those numbers come
from, so expect longer.

**Compute units:** a T4 draws about 1.2 to 1.9 units per hour on current plans (read the live rate
under Resources; unverified here), so this notebook should cost well under 1 unit.

Everything trained on the simulated table is labelled as simulated in its files and in the Lab
document. {B.LICENCE_NOTE} REES46 allows free use with attribution and names no standard licence.
"""
    return B.notebook(
        [
            B.md(intro),
            B.code(
                "%pip install -q "
                + B.pins("duckdb", "lightgbm", "python-dotenv", "onnx", "onnxruntime", "onnxscript")
            ),
            B.code(
                f"""
USE_DRIVE = True          # False: upload the inputs as zips and download the results as a zip
SOURCES = ["rees46", "sim"]
REES46_NAME = "rees46"    # folder under benchmarks/: the month prepared by notebook 03
REES46_USER_PCT = 100     # keep a hash sample of users (all their events) if memory is short
EPOCHS = 30               # upper limit; early stopping on the validation period decides
BATCH_SIZE = 4096
LEARNING_RATE = 2e-3
PATIENCE = 3
BOOT = 300                # bootstrap resamples for the intervals
SEED = 0
SOURCE_FOLDERS = {B.folders(PATHS)!r}
"""
                + B.SETUP
            ),
            B.md(
                "## Library source\n\nThe modules this notebook runs, written to `src/` exactly as they are in the repository."
            ),
            *source_cells(),
            B.md(
                "## Tables\n\nThe benchmark table is built here from the events of notebook 03. The simulated "
                "table is read as prepared. The self-test uses a small planted funnel instead of both."
            ),
            B.code(DATA),
            B.md(
                "## Train, export, evaluate\n\nEvery neural model is fitted twice (train, then train plus "
                "validation). The multi-task model is exported to ONNX and checked against PyTorch."
            ),
            B.code(TRAIN),
            B.md(
                "## Results\n\nEvery stage is scored over all test rows. Intervals are 95% cluster-bootstrap "
                'intervals; "better", "worse" and "not separated" compare log loss with the multi-task model.'
            ),
            B.code(RESULTS),
            B.md("## Save"),
            B.code(
                B.SAVE.replace("OUTPUT_NAME", "recommendstore_multitask").replace(
                    "OUTPUT_FOLDERS", "['artifacts/multitask', 'artifacts/lab']"
                )
            ),
        ]
    )


def source_cells() -> list:
    cells = []
    for rel in PATHS:
        text = (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")
        if rel in SECTION:
            cells.append(B.md(f"**`{rel}`**: {SECTION[rel]}"))
        cells.append(B.code(f"%%writefile src/{rel}\n{text}"))
    return cells


def main() -> None:
    OUT.mkdir(exist_ok=True)
    nb = nb_07()
    nbformat.validate(nb)
    (OUT / NAME).write_text(nbformat.writes(nb) + "\n", encoding="utf-8", newline="\n")
    print(f"wrote notebooks/{NAME}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
