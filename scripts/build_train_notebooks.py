"""Regenerate the GPU notebooks in `notebooks/` from the library source.

The Colab notebooks must be self-contained: no git clone and no import from this repository. A GPU
job uses many modules, so each notebook carries the modules it needs as `%%writefile` cells, verbatim,
and imports them from the folder it has just written. The logic that runs in Colab is therefore the
logic in `reco/`, character for character.

    uv run --no-sync python scripts/build_train_notebooks.py

Run it again whenever a module listed below changes. `scripts/run_notebook_smoke.py` executes a
generated notebook locally on a small synthetic dataset.
"""

from __future__ import annotations

import re
from pathlib import Path

import nbformat
from nbformat.v4 import new_code_cell, new_markdown_cell, new_notebook

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks"

# Modules every GPU notebook needs: the dataset view, the served model classes and the evaluator.
CORE = (
    "reco/__init__.py",
    "reco/config.py",
    "reco/data/__init__.py",
    "reco/data/store.py",
    "reco/models/__init__.py",
    "reco/models/base.py",
    "reco/models/popularity.py",
    "reco/models/neighbors.py",
    "reco/models/complement.py",
    "reco/models/latent.py",
    "reco/models/onnx_models.py",
    "reco/models/semantic.py",
    "reco/eval/__init__.py",
    "reco/eval/metrics.py",
    "reco/eval/evaluator.py",
    "reco/eval/zoo.py",
    "reco/eval/tracking.py",
    "reco/eval/runner.py",
    "reco/train/__init__.py",
    "reco/train/common.py",
    "reco/train/export.py",
)
TRAINERS = (
    "reco/train/sequential.py",
    "reco/train/pooled.py",
    "reco/train/multvae.py",
    "reco/train/twotower.py",
    "reco/train/semantic.py",
    "reco/train/runner.py",
)
EMBEDDERS = ("reco/data/photos.py", "reco/train/embed.py")

SECTION = {
    "reco/config.py": "Paths. `RECO_ROOT` points every path at the notebook's work folder.",
    "reco/data/store.py": "The in-memory dataset: interactions, the global temporal split, histories and targets.",
    "reco/data/photos.py": "Sized addresses of catalog photos: the image job fetches each photo at 320 pixels.",
    "reco/models/base.py": "The recommender interface: every model scores the catalog from a history.",
    "reco/models/latent.py": "Embedding models as they are served (pooled embeddings, the graph model, ALS).",
    "reco/models/onnx_models.py": "Models served as an ONNX graph plus an item embedding matrix.",
    "reco/models/semantic.py": "Semantic IDs (residual k-means) and the beam search that serves generative retrieval.",
    "reco/eval/metrics.py": "Ranking metrics and bootstrap intervals.",
    "reco/eval/evaluator.py": "The offline evaluator: full-catalog ranking under the temporal split.",
    "reco/eval/runner.py": "Saving results; the classical protocol the neural one extends.",
    "reco/train/common.py": "Shared training pieces: device, seeding, padded sequences, early stopping.",
    "reco/train/export.py": "ONNX export and the parity check against PyTorch.",
    "reco/train/sequential.py": "SASRec and GRU4Rec with full, sampled, gBCE and BCE losses.",
    "reco/train/pooled.py": "BPR and the item-only LightGCN.",
    "reco/train/multvae.py": "Mult-VAE.",
    "reco/train/twotower.py": "Two-tower retrieval with the logQ-corrected in-batch softmax.",
    "reco/train/semantic.py": "Generative retrieval: the encoder-decoder over semantic IDs (TIGER-style).",
    "reco/train/runner.py": "The protocol: tune on validation, refit on train plus validation, score test once.",
    "reco/train/embed.py": "Text and image embeddings, and the content-neighbour models built on them.",
}


def locked(name: str) -> str:
    """The version uv.lock pins for a package."""
    text = (ROOT / "uv.lock").read_text(encoding="utf-8")
    m = re.search(rf'name = "{re.escape(name)}"\nversion = "([^"+]+)', text)
    if not m:
        raise KeyError(name)
    return m.group(1)


def pins(*names: str) -> str:
    return " ".join(f"{n}=={locked(n)}" for n in names)


def md(text: str):
    return new_markdown_cell(text.strip())


def code(text: str):
    return new_code_cell(text.strip("\n"))


def source_cells(paths: tuple[str, ...]) -> list:
    cells = []
    for rel in paths:
        text = (ROOT / rel).read_text(encoding="utf-8").rstrip("\n")
        if rel in SECTION:
            cells.append(md(f"**`{rel}`**: {SECTION[rel]}"))
        cells.append(code(f"%%writefile src/{rel}\n{text}"))
    return cells


def notebook(cells: list) -> nbformat.NotebookNode:
    nb = new_notebook(cells=cells)
    nb.metadata["kernelspec"] = {"display_name": "Python 3", "language": "python", "name": "python3"}
    nb.metadata["language_info"] = {"name": "python"}
    nb.metadata["colab"] = {"provenance": [], "gpuType": "T4"}
    nb.metadata["accelerator"] = "GPU"
    for i, cell in enumerate(nb.cells):
        cell["id"] = f"cell-{i:02d}"
    return nb


SETUP = """
import os
import sys
from pathlib import Path

try:
    import google.colab  # noqa: F401

    IN_COLAB = True
except ImportError:
    IN_COLAB = False

# RECO_NB_SMOKE=1 runs a bounded self-test on a small synthetic dataset in a few minutes, on CPU.
SMOKE = os.environ.get("RECO_NB_SMOKE") == "1"
WORK = Path(os.environ.get("RECO_NB_WORK", "/content/recostore"))
WORK.mkdir(parents=True, exist_ok=True)
os.chdir(WORK)
os.environ["RECO_ROOT"] = str(WORK)          # reco.config builds every path from this
os.environ.setdefault("RECO_TRACKING", "0")  # no MLflow server in Colab; results are saved as files
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
for folder in SOURCE_FOLDERS:
    (WORK / "src" / folder).mkdir(parents=True, exist_ok=True)
if str(WORK / "src") not in sys.path:
    sys.path.insert(0, str(WORK / "src"))

DRIVE_DIR = None
if IN_COLAB and USE_DRIVE:
    from google.colab import drive

    drive.mount("/content/drive")
    DRIVE_DIR = Path("/content/drive/MyDrive/RecommendStore")
    DRIVE_DIR.mkdir(parents=True, exist_ok=True)

import torch

print("in Colab:", IN_COLAB, "| smoke test:", SMOKE, "| work dir:", WORK, "| Drive dir:", DRIVE_DIR)
print("torch", torch.__version__, "| CUDA:", torch.cuda.is_available(),
      "|", torch.cuda.get_device_name(0) if torch.cuda.is_available() else "no GPU: set the runtime type to T4 GPU")
"""

DATA = '''
import json
import shutil
import zipfile

import numpy as np
import polars as pl

PROCESSED = WORK / "data" / "processed"
PROCESSED.mkdir(parents=True, exist_ok=True)
NEEDED = ["interactions.parquet", "items.parquet", "split.json", "manifest.json"]


def synthetic_dataset(root, n_users=500, n_groups=5, per_group=40, seed=0):
    """A small dataset with planted structure, in the schema of notebook 01, for the self-test."""
    rng = np.random.default_rng(seed)
    n_items, day, t0 = n_groups * per_group, 86_400_000, 1_600_000_000_000
    users, items, ts = [], [], []
    for u in range(n_users):
        g, start = u % n_groups, int(rng.integers(0, 300))
        for e in range(12):
            within = min(int(rng.exponential(per_group / 8)), per_group // 2 - 1) * 2
            base = int(rng.integers(0, n_items // 2)) * 2 if rng.random() < 0.1 else g * per_group + within
            t = t0 + (start + e * 5) * day + int(rng.integers(0, day // 2))
            users += [u, u]
            items += [base, base + 1]
            ts += [t, t + 60_000]
    df = pl.DataFrame({"user_idx": users, "item_idx": items, "ts": ts}).unique(["user_idx", "item_idx"], keep="first")
    df = df.sort(["ts", "user_idx", "item_idx"])
    t_val = int(df["ts"].quantile(0.8)) // day * day
    t_test = int(df["ts"].quantile(0.9)) // day * day
    df = df.with_columns(
        rating=pl.lit(5.0, dtype=pl.Float32),
        split=pl.when(pl.col("ts") < t_val).then(0).when(pl.col("ts") < t_test).then(1).otherwise(2).cast(pl.Int8),
        basket_id=(pl.col("user_idx").cast(pl.Int64) * 100_000 + pl.col("ts") // day).rank("dense").cast(pl.Int32),
    ).with_columns(pl.col("user_idx").cast(pl.Int32), pl.col("item_idx").cast(pl.Int32))
    df.select(["user_idx", "item_idx", "rating", "ts", "split", "basket_id"]).write_parquet(root / "interactions.parquet")
    idx = np.arange(n_items)
    nouns = ["speaker", "kettle", "lamp", "backpack", "notebook"]
    pl.DataFrame(
        {
            "item_idx": idx.astype(np.int32),
            "dept": [f"dept{g % 3}" for g in idx // per_group],
            "title": [f"{nouns[g]} model {i}" for i, g in zip(idx, idx // per_group)],
            "brand": [f"brand{i % 6}" for i in idx],
            "price": (5.0 + (idx % 17) * 3.0).astype(np.float64),
            "category_id": (idx // 8).astype(np.int32),
            "category_l1_id": (idx // per_group).astype(np.int32),
            "category_path": [[f"dept{g % 3}", nouns[g]] for g in idx // per_group],
            "features": [[f"feature {i % 5}"] for i in idx],
            "image_large": [""] * n_items,
            "image_hires": [""] * n_items,
        }
    ).write_parquet(root / "items.parquet")
    (root / "split.json").write_text(json.dumps({"t_val_ms": t_val, "t_test_ms": t_test}))
    (root / "manifest.json").write_text(json.dumps({"dataset_version": "synthetic"}))


if SMOKE:
    synthetic_dataset(PROCESSED)
elif all((PROCESSED / f).exists() for f in NEEDED):
    print("dataset already in the work folder")
elif DRIVE_DIR is not None and all((DRIVE_DIR / "processed" / f).exists() for f in NEEDED):
    for f in NEEDED:
        shutil.copy2(DRIVE_DIR / "processed" / f, PROCESSED / f)
elif IN_COLAB:
    from google.colab import files

    print("Upload a zip of the processed dataset (the output of notebook 01).")
    for name in files.upload():
        with zipfile.ZipFile(name) as z:
            for member in z.namelist():
                if Path(member).name in NEEDED:
                    (PROCESSED / Path(member).name).write_bytes(z.read(member))
missing = [f for f in NEEDED if not (PROCESSED / f).exists()]
assert not missing, f"missing {missing}: run notebook 01 first, or copy its output to {PROCESSED}"

import reco
from reco.data.store import Dataset

assert Path(reco.__file__).resolve().is_relative_to((WORK / "src").resolve()), "the notebook must run its own copy"
ds = Dataset.load()
print(f"dataset {ds.version}: {ds.n_users:,} users, {ds.n_items:,} items, {len(ds.user):,} interactions")
'''

SAVE = """
import shutil

bundle = WORK / "OUTPUT_NAME"
if bundle.exists():
    shutil.rmtree(bundle)
for rel in OUTPUT_FOLDERS:
    src = WORK / rel
    if src.exists():
        shutil.copytree(src, bundle / rel)
archive = shutil.make_archive(str(bundle), "zip", bundle)
print("wrote", archive, f"({Path(archive).stat().st_size / 1e6:.1f} MB)")
if DRIVE_DIR is not None:
    for rel in OUTPUT_FOLDERS:
        if (WORK / rel).exists():
            shutil.copytree(WORK / rel, DRIVE_DIR / rel, dirs_exist_ok=True)
    print("copied to", DRIVE_DIR)
elif IN_COLAB:
    from google.colab import files

    files.download(archive)
"""

LICENCE_NOTE = (
    "The dataset page states no licence. Keep every output private: no embeddings, model weights or "
    "result files derived from the data go into a public repository."
)


def folders(paths: tuple[str, ...]) -> list[str]:
    return sorted({str(Path(p).parent).replace("\\", "/") for p in paths})


def nb_04() -> nbformat.NotebookNode:
    paths = CORE + EMBEDDERS
    return notebook(
        [
            md(
                f"""
# 04. Content embeddings: product text and product images

Computes one vector per catalog item from its text (sentence-transformers `all-MiniLM-L6-v2`, 384
dimensions) and from its main photo (OpenCLIP `ViT-B-32`, `laion2b_s34b_b79k`, 512 dimensions), and
builds the two content-neighbour models `text_emb` and `image_emb` from them. These models use no
interaction data, which is what lets them rank items nobody has bought yet. The two-tower model in
notebook 05 reads the text vectors as item features.

**Runtime settings:** runtime type Python 3, hardware accelerator **T4 GPU**, high-RAM **not
needed**.

**Input:** the processed dataset from notebook 01 (`MyDrive/RecommendStore/processed/`, or a zip
upload). The image step downloads each item's main photo from the URL in the dataset (48,000 photos,
held in memory only, never written to disk).

**Output** (to `MyDrive/RecommendStore/` when Drive is mounted, otherwise a zip download):
`artifacts/embeddings/text.npy`, `artifacts/embeddings/image.npy`, the served models under
`artifacts/models/text_emb` and `artifacts/models/image_emb`, their result files under
`artifacts/eval/`, and `configs/models/*.yaml`.

**Expected runtime:** text about 2 minutes on a T4 (98 s measured on an RTX 3050 laptop GPU); images
20 to 40 minutes, bound by photo downloads (estimate; not yet timed in Colab).

**Compute units:** a T4 draws about 1.2 to 1.9 units per hour on current plans (read the live rate
under Resources; unverified here), so this notebook costs about 1 unit.

{LICENCE_NOTE}
"""
            ),
            code(
                "%pip install -q "
                + pins("polars", "pyarrow", "pyyaml", "python-dotenv", "onnx", "onnxruntime")
                + " "
                + pins("sentence-transformers", "open-clip-torch", "httpx", "pillow")
            ),
            code(
                f"""
USE_DRIVE = True          # False: upload the dataset as a zip and download the results as a zip
DO_TEXT = True
DO_IMAGES = True
IMAGE_WORKERS = 16        # parallel photo downloads
SOURCE_FOLDERS = {folders(paths)!r}
"""
                + SETUP
            ),
            md(
                "## Library source\n\nThe modules this notebook runs, written to `src/` exactly as they are in the repository."
            ),
            *source_cells(paths),
            md("## Dataset"),
            code(DATA),
            md(
                "## Text embeddings\n\nTitle, brand, category path and the first five feature bullets of each item. "
                "The recency weight of the content model is chosen on the validation period; the test period is "
                "scored once."
            ),
            code(
                """
from reco.train import embed

if DO_TEXT:
    text = embed.run_text(ds)
    print(text.shape)
"""
            ),
            md(
                "## Image embeddings\n\nThe main photo of each item, embedded with CLIP. Items whose photo cannot "
                "be fetched keep a zero vector and are reported. The self-test skips this step: its synthetic items "
                "have no photos."
            ),
            code(
                """
if DO_IMAGES and not SMOKE:
    image = embed.run_images(ds, workers=IMAGE_WORKERS)
    print(image.shape, "items with an embedding:", int((np.linalg.norm(image, axis=1) > 0).sum()))
"""
            ),
            md("## Save"),
            code(
                SAVE.replace("OUTPUT_NAME", "recommendstore_embeddings").replace(
                    "OUTPUT_FOLDERS",
                    "['artifacts/embeddings', 'artifacts/models', 'artifacts/eval', 'configs/models']",
                )
            ),
        ]
    )


def nb_05() -> nbformat.NotebookNode:
    paths = CORE + TRAINERS
    return notebook(
        [
            md(
                f"""
# 05. Train the neural recommenders

Trains every PyTorch model of the store and exports each one in the form the store serves (plain
arrays or ONNX), with a parity check between the exported model and the PyTorch one:

| Model | What it is | Served as |
|---|---|---|
| `bpr` | Pairwise ranking, mean-pooled history | item embeddings |
| `lightgcn` | Graph propagation without user-id embeddings | item embeddings + degree weights |
| `multvae` | Variational autoencoder, multinomial likelihood | ONNX |
| `gru4rec` | GRU over the history, full cross-entropy | ONNX encoder + item embeddings |
| `sasrec` | Causal Transformer, cross-entropy over the catalog | ONNX encoder + item embeddings |
| `sasrec_sampled` | SASRec with a sampled softmax | same |
| `sasrec_gbce` | SASRec with the gBCE loss (gSASRec) | same |
| `hstu` | HSTU layers (pointwise attention gated by the input) in place of SASRec's, same inputs and loss | same |
| `twotower` | User and item towers, logQ-corrected in-batch softmax, content features | ONNX user tower + item embeddings |
| `semantic_ids` | Generative retrieval: an encoder-decoder writes the next item's semantic ID (needs the text vectors of notebook 04) | two ONNX graphs + the code table, beam search |

Protocol, the same for every model: each tuning trial fits on the training period and stops on the
validation period; the chosen settings are refitted on train plus validation for the chosen number
of epochs; the test period is scored once, through the exported model.

**Runtime settings:** runtime type Python 3, hardware accelerator **T4 GPU** (16 GB; any larger GPU
also works), high-RAM **not needed** (peak about 6 GB).

**Input:** the processed dataset from notebook 01 (`MyDrive/RecommendStore/processed/`, or a zip
upload). Optional: `artifacts/embeddings/text.npy` from notebook 04; without it the two-tower model
trains on ids and categories only.

**Output** (to `MyDrive/RecommendStore/` when Drive is mounted, otherwise a zip download):
`artifacts/models/<name>` (served, fitted on train plus validation), `artifacts/models_train/<name>`
(fitted on train only, for the ranker's features), `artifacts/eval/` (validation and test rows,
tuning logs), `configs/models/<name>.yaml` (chosen settings). Copy the folders into the repository
root on the serving machine.

**Expected runtime:** with `TRIALS = 1`, about 2 to 3 hours for all eight models on a T4 (estimate
from an RTX 3050 laptop GPU: one epoch of SASRec with full cross-entropy takes 261 s there, of
gSASRec 76 s, of LightGCN 120 s; not yet timed in Colab). Each extra trial adds one tuning fit per
model.

**Compute units:** a T4 draws about 1.2 to 1.9 units per hour on current plans (read the live rate
under Resources; unverified here), so one pass costs about 3 to 6 units.

{LICENCE_NOTE}
"""
            ),
            code(
                "%pip install -q "
                + pins("polars", "pyarrow", "pyyaml", "python-dotenv", "onnx", "onnxruntime", "onnxscript")
            ),
            code(
                f"""
USE_DRIVE = True          # False: upload the dataset as a zip and download the results as a zip
MODELS = ["twotower", "bpr", "sasrec", "gru4rec", "multvae", "lightgcn", "sasrec_sampled", "sasrec_gbce", "hstu", "semantic_ids"]
TRIALS = 1                # tuning trials per model; trial 0 is always the default settings
MAX_MINUTES = 90          # time limit for one tuning fit
EVAL_USERS = 50_000       # users per split for the reported scores (a fixed-seed sample)
SEED = 0
SOURCE_FOLDERS = {folders(paths)!r}
"""
                + SETUP
            ),
            md(
                "## Library source\n\nThe modules this notebook runs, written to `src/` exactly as they are in the repository."
            ),
            *source_cells(paths),
            md("## Dataset"),
            code(
                DATA
                + """
# the text vectors of notebook 04, when they exist, become item features of the two-tower model;
# semantic_ids cuts its item codes from them and is reported as failed without them
EMB = WORK / "artifacts" / "embeddings"
if DRIVE_DIR is not None and (DRIVE_DIR / "artifacts" / "embeddings" / "text.npy").exists() and not (EMB / "text.npy").exists():
    EMB.mkdir(parents=True, exist_ok=True)
    shutil.copy2(DRIVE_DIR / "artifacts" / "embeddings" / "text.npy", EMB / "text.npy")
print("text vectors (two-tower features, semantic IDs):", (EMB / "text.npy").exists())
"""
            ),
            md(
                "## Train, export, evaluate\n\nOne model at a time. A model that fails (for example, out of memory) "
                "is reported and the queue goes on."
            ),
            code(
                """
import json
import shutil

from reco.train import runner

if SMOKE:  # two small models, a few seconds each
    MODELS, TRIALS, MAX_MINUTES, EVAL_USERS = ["bpr", "sasrec"], 1, 0.5, None



def keep(name):
    # Copy one finished model to Drive at once: a session that ends early loses only the model in flight.
    if DRIVE_DIR is None:
        return
    for rel in (f"artifacts/models/{name}", f"artifacts/models_train/{name}", "artifacts/eval", f"configs/models/{name}.yaml"):
        src = WORK / rel
        if src.is_dir():
            shutil.copytree(src, DRIVE_DIR / rel, dirs_exist_ok=True)
        elif src.is_file():
            (DRIVE_DIR / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, DRIVE_DIR / rel)
    print("kept on Drive:", name)


summaries, failed = {}, []
for name in MODELS:
    try:
        summaries[name] = runner.train_and_evaluate(
            name, ds, trials=TRIALS, max_minutes=MAX_MINUTES or None, eval_users=EVAL_USERS, seed=SEED
        )
    except Exception as exc:
        failed.append(name)
        print(f"FAILED {name}: {type(exc).__name__}: {str(exc)[:500]}")
        continue
    out = WORK / "artifacts" / "eval" / "training"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{name}.json").write_text(json.dumps(summaries[name], indent=2, default=float))
    keep(name)
print("failed:", failed or "none")
"""
            ),
            md("## Results"),
            code(
                """
rows = [
    {
        "model": name,
        "val_ndcg@10": s["val"]["ndcg@10"],
        "test_ndcg@10": s["test"]["ndcg@10"],
        "test_recall@10": s["test"]["recall@10"],
        "test_coverage@10": s["test"]["coverage@10"],
        "epochs": s["params"].get("epochs"),
        "onnx_parity": s.get("parity_max_abs_diff"),
        "fit_seconds": s["fit_seconds"],
    }
    for name, s in summaries.items()
]
print(pl.DataFrame(rows).sort("test_ndcg@10", descending=True) if rows else "nothing trained")
"""
            ),
            md("## Save"),
            code(
                SAVE.replace("OUTPUT_NAME", "recommendstore_models").replace(
                    "OUTPUT_FOLDERS",
                    "['artifacts/models', 'artifacts/models_train', 'artifacts/eval', 'configs/models']",
                )
            ),
        ]
    )


def main() -> None:
    OUT.mkdir(exist_ok=True)
    for name, build in (("04_content_embeddings.ipynb", nb_04), ("05_train_neural_models.ipynb", nb_05)):
        nb = build()
        nbformat.validate(nb)
        nbformat.write(nb, OUT / name)
        print(f"wrote notebooks/{name}: {len(nb.cells)} cells")


if __name__ == "__main__":
    main()
