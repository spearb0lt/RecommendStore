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
| `01_data_stream_filter.ipynb` | Build the eight-department store slice from Amazon Reviews 2023 under the rules of PLAN.md section 6.2 | Official 5-core rating files (1.06 GB, downloaded) and metadata files (8.18 GB, streamed, not stored) | `items`, `categories`, `users`, `interactions` Parquet plus `stats.json`, `split.json`, `manifest.json`, to `MyDrive/RecommendStore/processed/` or a zip download | Python 3 | None (CPU) | No | 6 min measured in Colab on 2027-01-01 (build cell, same counts as the local build); 21 min measured locally | No GPU; see note 1 |
| `02_review_text.ipynb` | Extract review text (at most 20 reviews per item) and child ASINs for the kept items | `items.parquet` from notebook 01; the eight review files (27.3 GB, streamed, not stored) | `reviews.parquet`, `item_asins.parquet`, `reviews.manifest.json`, to `MyDrive/RecommendStore/processed/` or a zip download | Python 3 | None (CPU) | No | 1.5 to 5.5 h, resumable per department (estimate from measured download speeds; not yet timed in Colab) | No GPU; see note 1 |
| `03_rees46_month.ipynb` | Download one month of the REES46 multi-category store, convert it to the benchmark event schema and keep a 20% user sample | `2019-Oct.csv.gz` from `data.rees46.com` (1.74 GB, no login; deleted after conversion) | `events.parquet`, `manifest.json`, to `MyDrive/RecommendStore/benchmarks/rees46/` or a zip download | Python 3 | None (CPU) | No | 15 to 30 min (estimate; not yet timed in Colab) | No GPU; see note 1 |
| `04_content_embeddings.ipynb` | Sentence embeddings of the product text (all-MiniLM-L6-v2, 384 d) and CLIP embeddings of the main photo (OpenCLIP ViT-B-32 laion2b_s34b_b79k, 512 d); builds the content models `text_emb` and `image_emb` | Processed dataset from notebook 01; 48,000 product photos fetched from the dataset's image URLs (in memory, not stored) | `artifacts/embeddings/{text,image}.npy`, `artifacts/models/{text_emb,image_emb}`, `artifacts/eval/`, `configs/models/`, to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** | No | Text about 2 min (98 s measured on an RTX 3050 laptop GPU); images 34 min measured on the laptop's CPU (48,000 photos at 320 px, 24 a second); not yet timed in Colab | About 1 unit; see note 6 |
| `05_train_neural_models.ipynb` | Trains BPR, LightGCN, Mult-VAE, GRU4Rec, SASRec (full, sampled and gBCE losses), HSTU layers in the same harness (`hstu`, `docs/hstu.md`), the two-tower model and the semantic-ID generative retriever (`semantic_ids`, `docs/semantic-ids.md`); exports each to the served form with a parity check; writes validation and test rows | Processed dataset from notebook 01; `artifacts/embeddings/text.npy` from notebook 04 (optional item features of the two-tower model; required by `semantic_ids`, which is reported as failed without it) | `artifacts/models/<name>`, `artifacts/models_train/<name>`, `artifacts/eval/`, `configs/models/<name>.yaml`, to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** (16 GB; a larger GPU also works) | No (peak about 6 GB) | 2 to 3 h for the first eight models with one trial each (estimate from RTX 3050 timings: one epoch of SASRec full cross-entropy 261 s, gSASRec 76 s, LightGCN 120 s; not yet timed in Colab). `hstu` took 52 min on the RTX 3050 (one trial stopped early after 7 epochs, a 4-epoch refit at about 245 s per epoch, both evaluations). `semantic_ids` took 5 h 21 min there at its default one-hour training budget (65 min of training, 60 min of refit, 93 and 101 min for the validation and test rows, a beam search on the CPU). That run used the first exported decoder; the current one searches 4.7 times faster (measured on 200 histories), so about 2.5 to 3 h is expected and has not been timed end to end. Neither is timed in Colab | About 3 to 6 units; see note 6 |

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

## What running them in Colab showed (2027-01-01)

Measured on a Google AI Pro account, not taken from Colab's documentation:

- **One GPU session at a time.** A second GPU notebook answers "Too many sessions" while one is
  connected; a CPU session next to the GPU one was accepted. Run GPU jobs one after another, or in
  one VM (see the script below).
- **Opening a notebook right after a push can show the previous version.** Pin the commit in the
  address (`.../blob/<commit>/notebooks/<name>.ipynb`) when a change was just pushed.
- **Mounting Drive asks for permission once per session**, in a Colab dialog and then a Google
  window. Nothing is copied before it is answered.
- Notebook 01 on a T4 runtime with high RAM: 6 minutes for the build cell, the same counts as the
  local build. On a CPU runtime: about 10 minutes. A T4 with high RAM drew about 2.2 compute units an
  hour.
- Notebooks 05 and 06 keep their results on Drive as they go (05 after each model, 06 after each
  cell of a study), so a session that ends early loses little.

**The same pipeline without a notebook.** `scripts/clean_clone_run.sh` runs the repository itself
from a clean clone (install from the lock file, build the catalog, evaluate the classical models,
fit the neural ones with the settings `configs/models/` records, print the test scores). It checks
the models, not the searches that chose their settings: `reco train refit` fits a model's two
copies for the recorded number of epochs, two fits where a ten-trial search has twelve. Two more stages run only when named: `rest`
(Mult-VAE, LightGCN, the text and image vectors, the two learned rankers, the semantic-ID
retriever; it needs the stages before it) and `rl` (the reward-preset studies at the whole
catalog, simulated data). In a Colab VM, from a code cell or the Terminal panel:

```bash
cd /content && git clone https://github.com/spearb0lt/RecommendStore.git rs && cd rs
nohup bash scripts/clean_clone_run.sh > /content/cc.log 2>&1 &     # then: tail /content/cc.log
```

A cell that starts it stays "executing" until the script ends, and other cells (a Drive mount
among them) wait behind it: start it from the Terminal panel when the kernel is needed meanwhile.

**A VM can end without notice.** On 2027-01-02 the GPU VM was gone after 16 hours (a Colab Pro VM
may live 24), with no message; reconnecting gave a new, empty one. Everything that had not left the
VM was lost. So for long jobs from the Terminal panel:

- Mount Drive and copy results there as they are made, or take a zip after every finished piece
  and download it (`files.download` in a cell).
- Keep nothing in the VM that exists only there. The helper scripts are in `scripts/colab/`:

| Script | What it does |
| --- | --- |
| `tune_loop.sh <models>` | Same-budget tuning, one model after another (ten trials, 90 minutes at most for one fit); prints `ALLDONE` at the end |
| `governor.sh 2` | When the tuning and the full-catalog RL studies share one GPU and eight cores: tuning on the first half of the cores, `reco rl` on the second, two RL training workers awake; wakes everything when the tuning log says `ALLDONE` |
| `status.sh` | One screen: clock, GPU, tuning progress, finished RL cells, processes |
| `rl_cells.sh <variant:seeds> ...` | The named full-catalog preset cells side by side, one process each, then the `rl` stage of `clean_clone_run.sh`, which reads every cell; prints `RLDONE`. For a VM that continues an earlier one's studies: put the saved cells into `artifacts/rl/cells/` first and name only the missing ones |
| `pack.sh <zip> [models]` | Zip of settings, evaluation files, RL cells and logs; with `models` also the saved models |

- A study that caches its cells (`artifacts/rl/cells/`) reads them back in a new VM if the files
  are put there before the command starts: the 21 cells saved from the first VM were, and none was
  computed twice.
- Train the two-tower model only where `artifacts/embeddings/text.npy` exists (`reco train
  embed-text`). Without the file it trains without text features and says so in one log line.

**A page that has been connected for hours.** Measured on Windows with Chrome on 2027-01-02: the
browser process of a Colab tab that was connected to a VM gained ten shared-memory blocks of
2 MB every minute (1.2 GB an hour). One tab held 15.8 GB after 19.5 hours, which no process list
shows, and the laptop's pagefile grew by 9.5 GB. The cause: every 11 seconds the page asks the VM
for two Gemini CLI settings files that do not exist (`/root/.gemini/antigravity-cli/...`), gets a
404, and never reads the response; Chrome keeps the transfer buffer of each unread response.

**The fix is `scripts/colab/page_fix.js`:** paste the file into the DevTools console of the Colab
tab (F12, Console) after every page load. It cancels the unread bodies of failed requests and
changes nothing else; with it the tab stayed flat while the requests went on. The polling is not
always on (a fresh tab was flat for 80 minutes before it began), so a tab without the fix may or
may not grow; `scripts/local/section_census.ps1` shows which process holds such memory. What
leaked before the fix stays until the page is gone, and the memory comes back when the tab
leaves Colab. A VM moves to a fresh page without losing
anything, because jobs started with `nohup` from the Terminal panel run inside a tmux session of
the VM and not in the page:

1. Download the notebook of the old page if its cell outputs matter (File > Download).
2. End the cell that is running (for the keep-alive loop: `touch /content/stop` in the terminal,
   up to a minute). A fresh page stays at "Connecting" as long as a cell runs.
3. Open the same notebook address in a new tab. It attaches to the VM by itself: the RAM and disk
   indicator and the runtime type appear, with no click on Connect.
4. Open the Terminal panel there: it shows the same tmux session. `rm -f /content/stop`, add the
   keep-alive cell again and run it (Colab asks once more whether to run a notebook from GitHub).
   Paste `scripts/colab/page_fix.js` into the console of the new page.
5. Send the old tab to any other site. Its "Leave site?" question is about the cells added by
   hand, which the download of step 1 holds.

**A page that has lost its VM is not a lost VM.** On 2027-01-02 the page of a GPU VM that was
eleven hours old showed `[disconnected]` in the terminal and offered "Reconnect". Reconnect gave
an empty CPU runtime, because the notebook's runtime type had fallen back to CPU; the GPU session
was still listed under Runtime > Manage sessions, and a new tab opened on it stayed at "Resuming
execution" for minutes. It was ended there as hung, and in the minute before that took effect the
terminal attached again and showed that every job had been running the whole time. Two finished
RL cells and the content vectors were lost with it. So:

1. A session that "Manage sessions" lists is working until shown otherwise. Do not end one whose
   results are not downloaded.
2. Set the runtime type back to the one the jobs run on (Runtime > Change runtime type; this
   deletes only the empty runtime that Reconnect made) and wait in the same tab, ten minutes at
   least. What made the page attach again in that minute is not established.
3. Take a zip after every finished piece of work, not only after every model: then a VM that
   does end costs an hour, not an afternoon.

## Adding a notebook

Append one row to the table. Keep the columns: notebook, purpose, input data, output, runtime type, hardware
accelerator, high-RAM, expected runtime, compute units. State the measured runtime when there is one and
say so when it is an estimate.

## 07: multi-task ranker

`07_multitask_ranker.ipynb` is generated by `scripts/build_multitask_notebook.py` (whole modules as
`%%writefile` cells, like 04 and 05; it reuses the setup cell of `scripts/build_train_notebooks.py`).
`tests/unit/test_multitask_notebook.py` fails when it is stale. Notebook 06 is the RL notebook, described
in its own section below.

| Notebook | Purpose | Input data | Output | Runtime type | Hardware accelerator | High-RAM | Expected runtime | Compute units |
|---|---|---|---|---|---|---|---|---|
| `07_multitask_ranker.ipynb` | Trains the multi-task ranker (click, cart and purchase towers; DCN-V2 cross layers, MMoE shared bottom, ESMM probability chain) and its baselines, exports it to ONNX with a parity check, and writes the Lab document | Benchmark half: `benchmarks/rees46/events.parquet` from notebook 03 (real events; no impressions, so no click stage). Store half: the prepared **simulated** table `artifacts/multitask/sim/{data.npz,spec.json,items.npz}`, made locally with `reco rank multitask prepare --source sim` (the notebook does not run the simulator). A missing input skips its half | `artifacts/multitask/<table>/model/` (`model.onnx`, `spec.json`, `items.npz`), `training.json`, `results.json`, predictions, and `artifacts/lab/multitask.json`, to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** | No | Not yet timed in Colab. Measured on a laptop CPU with 2 threads: about 5 s per epoch over 506,000 rows and about 3 minutes (176 s) of fitting for all neural models on that table | Estimated well under 1 unit; see note 6 |

Notes for 07

- Runtime settings: Runtime, Change runtime type, Python 3, hardware accelerator **T4 GPU**, high-RAM off.
  The notebook also runs on a CPU runtime, more slowly.
- Everything trained on the simulated table is labelled as simulated in `spec.json`, `training.json`,
  `results.json` and the Lab document.
- The LightGBM baseline and the metrics run in a separate Python process started by the notebook, so
  LightGBM and PyTorch never load their OpenMP runtimes into one process.
- Outputs go into the repository root on the serving machine: copy `artifacts/multitask/` and
  `artifacts/lab/multitask.json` from `MyDrive/RecommendStore/` (or from the zip).
- `uv run --no-sync python scripts/run_notebook_smoke.py notebooks/07_multitask_ranker.ipynb` runs it locally
  on a small planted funnel (synthetic data, 20,000 rows); 24 s measured on a laptop CPU.
- The simulated table is not kept on disk between sessions: make it again with
  `reco rank multitask prepare --source sim --requests 200000` (about 15 s) before uploading it.

## 06: reward presets and the RetailRocket benchmark (RL)

`06_rl_reward_presets.ipynb` is generated by `scripts/build_rl_notebooks.py` (whole modules as
`%%writefile` cells, like 04 and 05; it reuses the setup cell of `scripts/build_train_notebooks.py`). The
list of carried modules is computed: every `reco` module the RL entry points import, followed transitively.
`tests/unit/test_rl_notebook.py` fails when the notebook is stale.

| Notebook | Purpose | Input data | Output | Runtime type | Hardware accelerator | High-RAM | Expected runtime | Compute units |
|---|---|---|---|---|---|---|---|---|
| `06_rl_reward_presets.ipynb` | Two GPU jobs of the RL stage. (1) Trains the sequence model with a Q-head (SQN and SAC forms after Xin et al., SIGIR 2020) once per reward preset on **simulated** click logs, measures every preset on held-out sessions and in the simulator over seeds and misspecified simulators, sweeps the purchase to click ratio, and exports one served model per preset. (2) Runs the RetailRocket benchmark (real data): GRU, GRU-SQN and GRU-SAC against a tuned GRU4Rec under the protocol of Xin et al. | Presets: the fitted world `artifacts/sim/world_<hash>_seed0.npz`, made locally with `reco sim fit-world` (the notebook carries the simulator and generates the click logs itself). Benchmark: `benchmarks/retailrocket/events.parquet`, made locally with `reco data bench-retailrocket` from the Kaggle archive. A missing input skips its part | `artifacts/rl/{r2_presets,r2_ratio,r2_modes,retailrocket}.json`, `artifacts/lab/presets.json`, `artifacts/models/rl_<preset>` (ONNX encoder plus head; `meta.json` says the training data was simulated), to `MyDrive/RecommendStore/` or a zip download | Python 3 | **T4 GPU** | No | Not yet timed in Colab. Measured on a laptop CPU at a 3,000-item catalog: 8 to 24 s per model fit. At the defaults (48,000 items, 400,000 sessions per cell, 15 cells; benchmark with 16 fits per seed) expect one to three hours (estimate) | A few units (estimate); see note 6 |

Notes for 06

- Runtime settings: Runtime, Change runtime type, Python 3, hardware accelerator **T4 GPU**, high-RAM off.
- The policy-gradient and offline-RL experiments (R1, R3) are NumPy on a CPU and have no notebook:
  `reco rl r1`, `reco rl r3`.
- Everything in the preset part is simulated and is labelled so in the result files, the model metadata and
  the Lab document. The benchmark part is real data and is labelled so; with `BENCH_MAX_SEQUENCES` set it is
  a reduced run whose numbers are not comparable with the paper's.
- The fits run in the notebook's process. Setting `ISOLATE = True` runs them in a worker process that saves
  every model as it finishes and is restarted if it dies, at the cost of a second copy of PyTorch in memory.
- Outputs go into the repository root on the serving machine: copy `artifacts/rl/`, `artifacts/lab/presets.json`
  and `artifacts/models/rl_*` from `MyDrive/RecommendStore/` (or from the zip), then run
  `uv run --no-sync python -m reco rl report`.
- `uv run --no-sync python scripts/run_notebook_smoke.py notebooks/06_rl_reward_presets.ipynb` runs it
  locally on a synthetic world and a planted click log.
