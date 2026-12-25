# Colab notebooks

Every notebook here is self-contained: it installs its own pinned dependencies, carries its own code and
never imports from this repository. Open it in Google Colab, set the runtime as listed, and run all cells.

Every notebook is generated from the library source, so its logic is identical to `reco/`. Change the
library and regenerate; do not edit a notebook by hand. `tests/unit/test_notebooks.py` fails when a
notebook is stale.

| Notebooks | Generator | How the code gets in |
|---|---|---|
| 01 to 03 | `scripts/build_data_notebooks.py` | Functions copied into cells |
| 04, 05 | `scripts/build_train_notebooks.py` | Whole modules as `%%writefile` cells, imported from the folder the notebook writes |

`scripts/run_notebook_smoke.py NOTEBOOK` runs a GPU notebook locally in its self-test mode.

| Notebook | Purpose | Input data | Output | Runtime type | Hardware accelerator | High-RAM | Expected runtime | Compute units |
|---|---|---|---|---|---|---|---|---|
| `01_data_stream_filter.ipynb` | Build the eight-department store slice from Amazon Reviews 2023 under the rules of PLAN.md section 6.2 | Official 5-core rating files (1.06 GB, downloaded) and metadata files (8.18 GB, streamed, not stored) | `items`, `categories`, `users`, `interactions` Parquet plus `stats.json`, `split.json`, `manifest.json`, to `MyDrive/RecommendStore/processed/` or a zip download | Python 3 | None (CPU) | No | 20 to 40 min (21 min measured locally; not yet timed in Colab) | No GPU; see note 1 |
| `02_review_text.ipynb` | Extract review text (at most 20 reviews per item) and child ASINs for the kept items | `items.parquet` from notebook 01; the eight review files (27.3 GB, streamed, not stored) | `reviews.parquet`, `item_asins.parquet`, `reviews.manifest.json`, to `MyDrive/RecommendStore/processed/` or a zip download | Python 3 | None (CPU) | No | 1.5 to 5.5 h, resumable per department (estimate from measured download speeds; not yet timed in Colab) | No GPU; see note 1 |
| `03_rees46_month.ipynb` | Download one month of the REES46 multi-category store, convert it to the benchmark event schema and keep a 20% user sample | `2019-Oct.csv.gz` from `data.rees46.com` (1.74 GB, no login; deleted after conversion) | `events.parquet`, `manifest.json`, to `MyDrive/RecommendStore/benchmarks/rees46/` or a zip download | Python 3 | None (CPU) | No | 15 to 30 min (estimate; not yet timed in Colab) | No GPU; see note 1 |
| `04_content_embeddings.ipynb` | Sentence embeddings of the product text (all-MiniLM-L6-v2, 384 d) and CLIP embeddings of the main photo (OpenCLIP ViT-B-32 laion2b_s34b_b79k, 512 d); builds the content models `text_emb` and `image_emb` | Processed dataset from notebook 01; 48,000 product photos fetched from the dataset's image URLs (in memory, not stored) | `artifacts/embeddings/{text,image}.npy`, `artifacts/models/{text_emb,image_emb}`, `artifacts/eval/`, `configs/models/`, to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** | No | Text about 2 min (98 s measured on an RTX 3050 laptop GPU); images 20 to 40 min, bound by photo downloads (estimate; not yet timed in Colab) | About 1 unit; see note 6 |
| `05_train_neural_models.ipynb` | Trains BPR, LightGCN, Mult-VAE, GRU4Rec, SASRec (full, sampled and gBCE losses) and the two-tower model; exports each to the served form with a parity check; writes validation and test rows | Processed dataset from notebook 01; optional `artifacts/embeddings/text.npy` from notebook 04 (item features of the two-tower model) | `artifacts/models/<name>`, `artifacts/models_train/<name>`, `artifacts/eval/`, `configs/models/<name>.yaml`, to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** (16 GB; a larger GPU also works) | No (peak about 6 GB) | 2 to 3 h for all eight models with one trial each (estimate from RTX 3050 timings: one epoch of SASRec full cross-entropy 261 s, gSASRec 76 s, LightGCN 120 s; not yet timed in Colab) | About 3 to 6 units; see note 6 |

Notes

1. These notebooks need no GPU. On a paid Colab plan a connected CPU runtime still draws compute units at a
   low rate. Google does not publish that rate; read the live figure in Colab under Resources. A third-party
   measurement reports about 0.08 units per hour for the default CPU runtime (unverified).
2. Runtime settings are under Runtime, Change runtime type. "None (CPU)" is listed as "CPU" in current Colab.
3. Each notebook mounts Google Drive when run in Colab (`SAVE_TO_DRIVE = True`) and writes under
   `MyDrive/RecommendStore/`. Set it to `False` to get a zip download instead.
4. Setting the environment variable `RECO_NB_SMOKE=1` before running makes each notebook do a bounded
   self-test (one small department, or a prefix of the file) in under two minutes.
5. Outputs are derived from datasets that either state no licence (Amazon Reviews 2023) or allow free use
   with attribution only (REES46). Keep them out of git and do not publish them.
6. GPU notebooks: set Runtime, Change runtime type, Hardware accelerator to **T4 GPU**. Colab does not
   publish a fixed unit rate; a T4 has been reported at roughly 1.2 to 1.9 units per hour (unverified
   here). Read the live rate under Resources before a long run. The notebooks use the PyTorch build that
   Colab ships and pin everything else to the versions in `uv.lock`.
7. Outputs of 04 and 05 go into the repository root on the serving machine: copy `artifacts/` and
   `configs/models/` from `MyDrive/RecommendStore/` (or from the zip) over the local folders, then run
   `uv run --no-sync python -m reco eval leaderboard`.

## Adding a notebook

Append one row to the table. Keep the columns: notebook, purpose, input data, output, runtime type, hardware
accelerator, high-RAM, expected runtime, compute units. State the measured runtime when there is one and
say so when it is an estimate.
