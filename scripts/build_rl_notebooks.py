"""Regenerate `notebooks/06_rl_reward_presets.ipynb` from the library source.

Built the same way as the other GPU notebooks (`scripts/build_train_notebooks.py`, whose helpers and
Colab setup cell are reused): the notebook carries the modules it runs as `%%writefile` cells,
verbatim, and imports them from the folder it has just written. No git clone, no import from this
repository.

The list of carried modules is not typed by hand. It is every `reco` module that the entry modules
in `ENTRY` import, followed transitively, so a new import in the library cannot leave the notebook
with a missing module.

    uv run --no-sync python scripts/build_rl_notebooks.py

Run it again whenever a carried module changes. `tests/unit/test_rl_notebook.py` fails when the
notebook on disk is stale. `scripts/run_notebook_smoke.py notebooks/06_rl_reward_presets.ipynb` runs
it locally on a small synthetic world and a planted click log.
"""

from __future__ import annotations

import importlib.util
import re
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"
NAME = "06_rl_reward_presets.ipynb"


def _shared():
    spec = importlib.util.spec_from_file_location(
        "build_train_notebooks", ROOT / "scripts" / "build_train_notebooks.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


B = _shared()

# What the notebook calls directly. Everything these import is carried too.
ENTRY = ("reco.rl.experiments", "reco.rl.benchmark", "reco.rl.report", "reco.rl.worlds", "reco.rl.sqn_job")
# Imported inside a function the notebook never calls: `rl_world` fits or loads the world from the
# dataset, and the notebook is handed a finished world file instead.
NOT_CARRIED = ("reco.sim.report",)

SECTION = {
    "reco/config.py": "Paths. `RECO_ROOT` points every path at the notebook's work folder.",
    "reco/sim/world.py": "The simulated world: items, latent factors, histories. SIMULATED.",
    "reco/sim/behavior.py": "How a simulated shopper examines, clicks, adds to cart, buys and leaves.",
    "reco/sim/env.py": "The slate environment built on the world and the behaviour model.",
    "reco/sim/variants.py": "The misspecified simulators: each changes one assumption about shoppers.",
    "reco/explore/sampler.py": "The exploration layer and its exact propensities.",
    "reco/models/onnx_models.py": "Models served as an ONNX graph plus an item embedding matrix.",
    "reco/train/sequential.py": "SASRec and GRU4Rec; the encoders the Q-head sits on.",
    "reco/train/export.py": "ONNX export and the parity check against PyTorch.",
    "reco/rl/rewards.py": "The reward presets as functions of a logged interaction.",
    "reco/rl/sessions.py": "Simulated click sessions as logged interactions and as RL transitions.",
    "reco/rl/sqn.py": "The sequence model with a Q-head: supervised, SQN and SAC losses, the Lagrange multiplier.",
    "reco/rl/sqn_job.py": "The training worker: fits a list of models and saves each as it finishes.",
    "reco/rl/dt.py": "R4: the return-conditioned Decision Transformer on session logs. SIMULATED.",
    "reco/rl/jobs.py": "Runs the worker in its own process, restarts it when it dies, checks parity.",
    "reco/rl/preset_eval.py": "Next-item accuracy by outcome and the properties of the recommended lists.",
    "reco/rl/experiments.py": "The runs: one cell per simulator variant and seed, intervals over seeds.",
    "reco/rl/benchmark.py": "RetailRocket under the protocol of Xin et al. REAL DATA.",
    "reco/rl/report.py": "The Lab documents `presets` and `rl`.",
}


def _module_path(module: str) -> Path | None:
    as_file = ROOT / (module.replace(".", "/") + ".py")
    if as_file.is_file():
        return as_file
    as_package = ROOT / module.replace(".", "/") / "__init__.py"
    return as_package if as_package.is_file() else None


def carried_paths() -> tuple[str, ...]:
    """Every `reco` module reachable from `ENTRY` through imports, parents first, in a stable order."""
    seen: set[str] = set()

    def visit(module: str) -> None:
        if module in seen or module in NOT_CARRIED:
            return
        path = _module_path(module)
        if path is None:
            return
        seen.add(module)
        parts = module.split(".")
        for i in range(1, len(parts)):
            visit(".".join(parts[:i]))
        for line in path.read_text(encoding="utf-8").splitlines():
            m = re.match(r"\s*from (reco[\w.]*) import (.+)", line)
            if m:
                visit(m.group(1))
                for name in m.group(2).strip("()").split(","):
                    visit(f"{m.group(1)}.{name.split(' as ')[0].strip()}")
            m = re.match(r"\s*import (reco[\w.]*)", line)
            if m:
                visit(m.group(1))

    for entry in ENTRY:
        visit(entry)
    return tuple(sorted(str(_module_path(m).relative_to(ROOT)).replace("\\", "/") for m in seen))


INPUTS = '''
import json
import shutil
import zipfile

import numpy as np

import reco
from reco.rl import benchmark as bm
from reco.rl import experiments as ex
from reco.rl.worlds import describe, subset_world
from reco.sim.world import World

assert Path(reco.__file__).resolve().is_relative_to((WORK / "src").resolve()), "the notebook must run its own copy"
# with ISOLATE the training worker is started as `python -m reco.rl.sqn_job`; it has to find the same copy
os.environ["PYTHONPATH"] = str(WORK / "src") + os.pathsep + os.environ.get("PYTHONPATH", "")
DEVICE = "cuda" if torch.cuda.is_available() and not SMOKE else "cpu"  # the self-test stays on the CPU
# False: the fits run in this process, one Python process in all. True: each batch of fits runs in a worker
# process that saves every model as it finishes and is restarted if it dies (costs a second copy of torch in memory).
ISOLATE = False
# With Drive mounted the results are written there directly: every finished cell of a study is a file,
# so a session that ends early loses one cell and running the notebook again continues from the rest.
RESULTS = (DRIVE_DIR if DRIVE_DIR is not None and not SMOKE else WORK) / "artifacts" / "rl"


def fetch(rel, pattern):
    """Copy files matching `pattern` from Drive (MyDrive/RecommendStore/<rel>/) into the work folder."""
    target = WORK / rel
    found = sorted(target.glob(pattern)) if target.exists() else []
    if not found and DRIVE_DIR is not None and (DRIVE_DIR / rel).exists():
        target.mkdir(parents=True, exist_ok=True)
        for src in sorted((DRIVE_DIR / rel).glob(pattern)):
            shutil.copy2(src, target / src.name)
        found = sorted(target.glob(pattern))
    return found


def upload(rel, suffix, what):
    """Ask for the file, or a zip that holds it (Colab only)."""
    from google.colab import files

    print(f"Upload {what}")
    target = WORK / rel
    target.mkdir(parents=True, exist_ok=True)
    for name, blob in files.upload().items():
        if name.endswith(".zip"):
            with zipfile.ZipFile(name) as z:
                for member in z.namelist():
                    if member.endswith(suffix):
                        (target / Path(member).name).write_bytes(z.read(member))
        elif name.endswith(suffix):
            (target / name).write_bytes(blob)
    return sorted(target.glob("*" + suffix))


def planted_events(path, n_users=1500, n_items=300, seed=0):
    """A small click log in the benchmark event schema with a planted next-item rule. SYNTHETIC."""
    import polars as pl

    rng = np.random.default_rng(seed)
    users, items, events, ts = [], [], [], []
    for u in range(n_users):
        item = int(rng.integers(n_items))
        for step in range(int(rng.integers(4, 12))):
            item = (item + 1) % n_items if rng.random() < 0.8 else int(rng.integers(n_items))
            users.append(u)
            items.append(item)
            events.append("view")
            ts.append(1_000_000 * u + 10 * step)
            if rng.random() < 0.1:
                users.append(u)
                items.append(item)
                events.append("cart")
                ts.append(1_000_000 * u + 10 * step + 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame({"user_id": users, "item_id": items, "event": events, "ts": ts}).write_parquet(path)
    return path


WORLD, EVENTS = None, None
if SMOKE:
    WORLD = World.synthetic(n_items=300, n_histories=1500, seed=0)
    EVENTS = planted_events(WORK / "data" / "benchmarks" / "synthetic" / "events.parquet")
    print("self-test: a synthetic world and a planted click log; neither is the store nor RetailRocket")
else:
    if set(PARTS) & {"presets", "ratio", "modes", "export"}:
        found = fetch("artifacts/sim", "world_*.npz") or (
            IN_COLAB and upload("artifacts/sim", ".npz", "the fitted world, artifacts/sim/world_<hash>_seed0.npz")
        )
        if found:
            WORLD = World.load(found[-1])
        else:
            print("no world file under artifacts/sim: the preset parts are skipped")
    if "benchmark" in PARTS:
        found = fetch("benchmarks/retailrocket", "events.parquet") or (
            IN_COLAB and upload("benchmarks/retailrocket", ".parquet", "data/benchmarks/retailrocket/events.parquet")
        )
        if found:
            EVENTS = found[-1]
        else:
            print("no benchmarks/retailrocket/events.parquet: the benchmark is skipped")
if WORLD is not None:
    FULL_WORLD = WORLD
    if ITEMS and ITEMS < WORLD.n_items:
        WORLD = subset_world(WORLD, ITEMS)
    print("SIMULATED DATA:", describe(WORLD))
assert WORLD is not None or EVENTS is not None, "nothing to run"
'''

BENCHMARK = """
bench = None
if EVENTS is not None and "benchmark" in PARTS:
    kw = dict(epochs=BENCH_EPOCHS, seeds=tuple(BENCH_SEEDS), max_sequences=BENCH_MAX_SEQUENCES or None)
    if SMOKE:  # two models, one grid point, two epochs; not saved, so nothing synthetic is filed as RetailRocket
        kw = dict(epochs=2, seeds=(0,), grid=bm.GRID[:1], models=("GRU-SQN", "GRU4Rec"), save=False)
        kw["label"] = "synthetic self-test"
    bench = bm.run(path=EVENTS, isolate=ISOLATE, device=DEVICE, out_dir=RESULTS, **kw)
    print("SYNTHETIC click log (self-test)" if SMOKE else "REAL DATA: RetailRocket", "|", bench["data"]["used"])
    print("matches the paper's Table 1 counts:", bench["data"]["matches_paper_table1"])
    for name, row in bench["summary"].items():
        print(
            f"  {name:8s} purchase HR@10 {row['purchase_hr10']['value']:.4f} NDCG@10 {row['purchase_ndcg10']['value']:.4f}"
            f" | click HR@10 {row['click_hr10']['value']:.4f} NDCG@10 {row['click_ndcg10']['value']:.4f}"
        )
    if not SMOKE:
        print("Xin et al. 2020, Table 3:", json.dumps(bm.PAPER_TABLE3))
"""

PRESETS = """
study = None
if WORLD is not None and "presets" in PARTS:
    kw = dict(n_sessions=SESSIONS, n_eval=EVAL_SESSIONS, epochs=EPOCHS, mode=MODE, arch=ARCH)
    variants, seeds = tuple(VARIANTS), tuple(SEEDS)
    if SMOKE:  # one variant besides the base, one seed, three presets
        kw = dict(n_sessions=3000, n_eval=1000, epochs=2, presets=("engagement", "revenue", "constrained"))
        variants, seeds = ("base", "cascade"), (0,)
    # resume=True: every finished cell is saved, so running this cell again after a disconnect continues
    study = ex.r2_study(
        WORLD, variants, seeds, out_dir=RESULTS, resume=True, isolate=ISOLATE, device=DEVICE,
        diversity_floor=DIVERSITY_FLOOR, **kw,
    )
    print("SIMULATED DATA. Base variant, mean over seeds:")
    for name, row in study["summary"][variants[0]].items():
        if "price" in row:
            print(
                f"  {name:12s} purchase HR@10 {row['purchase_hr10']['value']:.3f} | coverage {row['coverage']['value']:.3f}"
                f" | diversity {row['diversity']['value']:.3f} | price {row['price']['value']:.1f}"
                f" | simulator revenue per session {row['sim_revenue']['value']:.3f}"
            )
"""

SWEEPS = """
if WORLD is not None and "ratio" in PARTS and not SMOKE:
    ex.r2_ratio_sweep(
        WORLD, tuple(SEEDS), out_dir=RESULTS, resume=True, isolate=ISOLATE, device=DEVICE,
        n_sessions=SESSIONS, n_eval=EVAL_SESSIONS, epochs=EPOCHS, mode=MODE, arch=ARCH,
    )
if WORLD is not None and "modes" in PARTS and not SMOKE:
    ex.r2_modes(
        WORLD, tuple(SEEDS), out_dir=RESULTS, resume=True, isolate=ISOLATE, device=DEVICE,
        n_sessions=SESSIONS, n_eval=EVAL_SESSIONS, epochs=EPOCHS, arch=ARCH,
    )
print("result files:", sorted(p.name for p in RESULTS.glob("*.json")) if RESULTS.exists() else "none")
"""

EXPORT = """
if WORLD is not None and "export" in PARTS:
    world = WORLD if SMOKE else FULL_WORLD  # a restricted world has its own item numbering and cannot be served
    kw = dict(n_sessions=EXPORT_SESSIONS, epochs=EPOCHS, mode=MODE, arch=ARCH)
    if SMOKE:
        kw = dict(n_sessions=3000, n_eval=500, epochs=2, presets=("engagement", "revenue"))
    cell = ex.r2_run(
        world, "base", 0, isolate=ISOLATE, device=DEVICE, keep_models=True, diversity_floor=DIVERSITY_FLOOR, **kw
    )
    for name, model in cell["_models"].items():
        model.meta.update(
            simulated=True,
            trained_on="simulated click sessions (reco.sim), base variant",
            reward_preset=name,
            dataset_version=world.meta.get("dataset_version", ""),
        )
        out = WORK / "artifacts" / "models" / f"rl_{name}"
        model.save(out)
        print("saved", out, "(SIMULATED training data; ONNX parity", cell["policies"][name]["training"]["parity_max_abs_diff"], ")")
"""

REPORT = """
from reco.rl import report

LAB = WORK / "artifacts" / "lab"
if study is not None:
    print(report.build_presets(out_dir=LAB, results_dir=RESULTS))
    doc = json.loads((LAB / "presets.json").read_text(encoding="utf-8"))
    assert any(b["label"] == "Simulated data" for b in doc["data"]["badges"]), "the document must carry the badge"
    print(doc["data"]["summary"])
"""


def nb_06() -> nbformat.NotebookNode:
    paths = carried_paths()
    cells = [
        B.md(
            """
# 06. Reward presets and the RetailRocket benchmark

Two GPU jobs of the reinforcement-learning stage.

1. **Reward presets (SIMULATED DATA).** One sequence model (a GRU or SASRec encoder with a supervised
   next-item head and a Q-head, after Xin et al., SIGIR 2020) is trained once per reward preset
   (engagement, conversion, revenue, discovery, balanced, constrained) on the same click log. The
   click log comes from the store's simulator, so every number of this part is simulated and says
   nothing about real shoppers. Each preset is then measured on held-out sessions and by rollouts in
   the simulator, over several seeds and several misspecified simulators.
2. **RetailRocket benchmark (REAL DATA).** GRU, GRU-SQN and GRU-SAC against a tuned GRU4Rec under the
   protocol of Xin et al.: random 8:1:1 split by visitor sequence, state of the last 10 items, every
   event ranked against all items, hit rate and NDCG split by click and purchase.

The policy-gradient and offline-RL experiments (R1 and R3) are NumPy on a CPU and need no notebook:
`reco rl r1` and `reco rl r3`.

**Runtime settings:** runtime type Python 3, hardware accelerator **T4 GPU**, high-RAM **not needed**.

**Input:**
- for the presets, the fitted world `artifacts/sim/world_<hash>_seed0.npz` (made locally by
  `reco sim fit-world`), from `MyDrive/RecommendStore/artifacts/sim/` or an upload;
- for the benchmark, `benchmarks/retailrocket/events.parquet` (made locally by
  `reco data bench-retailrocket` from the Kaggle archive, which needs a Kaggle login), from
  `MyDrive/RecommendStore/benchmarks/retailrocket/` or an upload.

A missing input skips its part.

**Output** (to `MyDrive/RecommendStore/` when Drive is mounted, otherwise a zip download):
`artifacts/rl/*.json` (results), `artifacts/lab/presets.json` (the Lab document) and, for the part
`export`, `artifacts/models/rl_<preset>` (served form: ONNX encoder plus head, trained on simulated
data and labelled so in `meta.json`).

**Expected runtime:** not yet timed in Colab. Measured on a laptop CPU at a 3,000-item catalog: 8 to
24 s per model fit. The full catalog (48,000 items) and the full benchmark (70,837 items, 1.2
million events, 16 fits of up to 20 epochs per seed) are what the GPU is for; expect one to three
hours for everything at the defaults (estimate).

**Compute units:** a T4 draws about 1.2 to 1.9 units per hour on current plans (read the live rate
under Resources; unverified here).

The world is derived from a dataset that states no licence, and RetailRocket is CC BY-NC-SA 4.0. Keep
every output private: no weights or result files go into a public repository.
"""
        ),
        B.code(
            "%pip install -q "
            + B.pins(
                "polars", "pyarrow", "pyyaml", "python-dotenv", "onnx", "onnxruntime", "onnxscript", "duckdb"
            )
        ),
        B.code(
            f"""
USE_DRIVE = True              # False: upload the inputs and download the results as a zip
PARTS = ["benchmark", "presets", "ratio", "modes", "export"]
# reward presets (simulated)
ITEMS = 0                     # 0: the whole catalog; N: only the N most popular items
VARIANTS = ["base", "cascade", "redundancy", "noisy_taste", "price_sensitive"]  # simulators to repeat the study in
SEEDS = [0, 1, 2]
SESSIONS = 400_000            # simulated sessions in the click log of each cell
EVAL_SESSIONS = 50_000        # simulated sessions each trained preset is measured on
EXPORT_SESSIONS = 400_000
EPOCHS = 12                   # passes per preset; the supervised reference gets half (same steps on the served network)
MODE = "sac"                  # "sac": the Q-value weights the supervised loss; "sqn": the Q-loss is added to it
ARCH = "gru4rec"              # or "sasrec"
DIVERSITY_FLOOR = None        # None: the floor of the constrained preset in reco/rl/rewards.py
# RetailRocket benchmark (real data)
BENCH_EPOCHS = 20
BENCH_SEEDS = [0, 1, 2]
BENCH_MAX_SEQUENCES = 0       # 0: all sequences; N: a random sample (a reduced run, not comparable with the paper)
SOURCE_FOLDERS = {B.folders(paths)!r}
"""
            + B.SETUP
        ),
        B.md(
            "## Library source\n\nThe modules this notebook runs, written to `src/` exactly as they are in the "
            "repository. The simulator is among them: the click logs are generated here, from the world file."
        ),
    ]
    for rel in paths:
        text = (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")
        if rel in SECTION:
            cells.append(B.md(f"**`{rel}`**: {SECTION[rel]}"))
        cells.append(B.code(f"%%writefile src/{rel}\n{text}"))
    cells += [
        B.md(
            "## Inputs\n\nThe fitted world (SIMULATED: a model of shoppers, fitted on the catalog) and the "
            "RetailRocket events (REAL). The self-test uses a synthetic world and a planted click log instead."
        ),
        B.code(INPUTS),
        B.md(
            "## RetailRocket benchmark (REAL DATA)\n\nEach model gets the same grid, tuned on the validation split; "
            "the chosen model is scored on the test split once. With `BENCH_MAX_SEQUENCES` set, the run is a sample "
            "and its numbers are not comparable with the paper's."
        ),
        B.code(BENCHMARK),
        B.md(
            "## Reward presets (SIMULATED DATA)\n\nEvery cell of the study generates its own click log in its own "
            "simulator variant, trains every preset on it with the same budget, and measures them in that variant."
        ),
        B.code(PRESETS),
        B.md(
            "## Ratio sweep and SQN against SAC (SIMULATED DATA)\n\nThe conversion preset with the purchase to click "
            "ratio swept, and the same presets under both training rules."
        ),
        B.code(SWEEPS),
        B.md(
            "## Models for serving (SIMULATED training data)\n\nOne model per preset, trained on a simulated click "
            "log of the whole catalog and saved in the served form. `meta.json` of each says it was trained on "
            "simulated data."
        ),
        B.code(EXPORT),
        B.md('## Lab document\n\nThe reward-preset view, with the "Simulated data" badge.'),
        B.code(REPORT),
        B.md("## Save"),
        B.code(
            B.SAVE.replace("OUTPUT_NAME", "recommendstore_rl").replace(
                "OUTPUT_FOLDERS", "['artifacts/rl', 'artifacts/lab', 'artifacts/models']"
            )
        ),
    ]
    return B.notebook(cells)


def main() -> None:
    OUT.mkdir(exist_ok=True)
    nb = nb_06()
    nbformat.validate(nb)
    nbformat.write(nb, OUT / NAME)
    print(f"wrote notebooks/{NAME}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
