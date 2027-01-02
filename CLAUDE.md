# RecommendStore: working notes for Claude

Read this first in every session. `PLAN.md` is the agreed plan; `PROGRESS.md` is the build log.
`PICKUP.md` is the handover: the exact state of the work in flight and the next steps, written so
that a new session continues without the old conversation. Read it second, and rewrite it
whenever the state changes (a job starts or ends, a step is finished, before a long wait).

## What this is

A multi-department storefront (Next.js) whose recommendation surfaces are served by a switchable
zoo of recommender policies (classical, neural, sequential, bandit, RL, generative), with a Lab
view, offline and off-policy evaluation, a simulator, and a full MLOps stack. Catalog: Amazon
Reviews 2023, eight departments. Store name: RecommendStore. Folder name stays `RecoApp`.

## Standing rules from the user

1. **Verify, do not recall.** Check versions, dataset facts, licences and limits against primary
   sources. Mark anything unconfirmed as unverified and say where it will be resolved. Ask about
   decisions that are the user's to make.
2. **Track progress.** When a roadmap task in `PLAN.md` section 16 is implemented *and verified*,
   tick its checkbox. Add a dated note to `PROGRESS.md` for every stage: what was built, measured
   results, deviations from the plan, and what is still open. Never tick something untested.
3. **Git.** Public repo `spearb0lt/RecommendStore`. Commit and push at the end of each stage.
   Commit messages carry no `Co-Authored-By` line and no AI attribution of any kind.
4. **Secrets.** API keys live outside the repo in the file named by `RECO_SECRETS_FILE` in
   `.env.local` (gitignored). Read keys at runtime only. Never print, log, copy or commit a key
   value. Never put the secrets path in a committed file.
5. **LLM providers.** Implement every provider named in the secrets file (15), including the ones
   whose key is empty. Providers without a key report "not configured" instead of failing.
6. **Colab.** Every GPU job also exists as a self-contained notebook in `notebooks/`, with the
   required Colab runtime settings documented in `notebooks/README.md`. When driving Chrome
   (Colab or the local store), never close a tab, not even one this work opened (it disturbs the
   owner's history); open new ones.
7. **Data never goes into git.** `data/` and `artifacts/` are gitignored. The dataset has no stated
   licence, so nothing derived from it is committed: no Parquet, no embeddings, no model weights.

## Hard technical rules

- **Python 3.12** via uv (`.python-version`). The system default (3.14) is not used.
- **The serving path never imports PyTorch.** Serving uses NumPy, SciPy, ONNX Runtime, FAISS and
  LightGBM only. Training code lives in `reco/train/` and imports torch lazily.
- **Every model is inductive over a history.** A recommender scores from a list of recent item
  indices, never from a stored user-ID embedding, so the same code serves dataset personas, new
  visitors and offline evaluation.
- **Offline evaluation uses the serving implementation.** There is one `score()` per model; the
  evaluator calls it. No separate "offline" copy of a model.
- **Global temporal split.** One cut for all users. Any statistic used in evaluation is computed
  from the training period only. The test period is read once per model per release.
- **Never serve a deterministic policy.** The exploration layer always applies and propensities are
  logged at decision time.
- **Everything trained on simulated data is labelled as simulated** in code, UI and docs.
- **A learned ranker serves only with every retriever it was trained on.** A ranked policy's
  retriever list repeats the ranker's sources with the same `n`; with a source missing the engine
  serves the merged order. Train a second ranker for a smaller source set, never reuse one.
- **Nothing routes traffic to a policy the deployment profile cannot serve as defined.** Registry
  aliases, experiments, bandits and rollouts that need a model the profile withholds are refused
  or dropped at load (`PolicyBook.withheld`, `not_routable`); only a surface's own profile default
  may run without one of its models.
- **The local MLOps stack is optional at every point.** Kafka, tracing and the registry are off
  unless their setting is set (`RECO_KAFKA_BOOTSTRAP`, `OTEL_EXPORTER_OTLP_ENDPOINT`,
  `RECO_REGISTRY_URI`); their packages are imported lazily. The live demo runs without them.
- **Generated traffic that must look like people is labelled by the gateway.** `reco ops traffic`
  sends `INTERNAL_TOKEN` in `X-Reco-Simulated`; the gateway then creates the visitor with
  `is_simulated` and the label follows every event into the lake and the marts. Never drive a
  recorded run with a plain user agent and no token: it is logged as people. Load tests
  (`reco ops loadtest`, Locust) use a crawler user agent instead and are kept out of everything.
- **Rows two requests can create at once are inserted with `recoapi.db.insert_ignore`** (content-
  addressed bundles, cart lines, experiment assignments). SQLite cannot reproduce the race; test
  such code on Postgres (`TEST_DATABASE_URL`).
- Quote every path: the user profile path contains a space.

## Machine constraints (measured 2026-12-25)

- RTX 3050 Laptop, 4 GB VRAM, driver 566.07. Use `torch==2.14.1+cu126`; the cu132 builds need a
  newer driver. Keep batch sizes small; prefer sampled softmax.
- 15 GB RAM. Use DuckDB for anything large; do not load whole rating files into memory.
- Free disk on C: follows the Windows pagefile, which grows with committed memory. Three heavy
  Python jobs at once took the disk from 10 GB to under 1 GB free; stopping one gave it back. Run
  at most one heavy job next to another. A torch CUDA process commits about 4 GB. The API, the
  web dev server, the observability containers and two CPU jobs together took it to 0.25 GB
  (2026-12-26): start one Compose profile at a time and stop it when the check is done. The
  Grafana image is 2 GB; `apps/web/.next/dev` grows to 0.5 GB and can be deleted; leftover
  `next dev` node processes must be stopped by hand.
- About 20 GB free disk. Stream and filter raw data; never store the 26 GB review files locally.
- Docker Desktop must be started manually; it is not always running. **Stop it when its containers
  are not in use** (`docker compose ... stop`, then `docker desktop stop`): left running for 13
  hours with only Postgres and Valkey up it held 8.5 GB of C: (disk file, pagefile, WSL swap),
  which came back within two minutes of the stop (2027-01-02; C: had fallen to 0.7 GB).
  **Starting it costs about 9 GB of C: at once**: on 2027-01-02 C: went from 11.0 GB free to 1.3 GB
  in the two minutes Docker ran for a browser check and was back at 10.6 GB one minute after the
  stop. Do not start it with less than 12 GB free, and not next to a heavy job. **And not while a
  Colab VM holds results that are not downloaded:** the GPU VM of 2027-01-01 was lost in those
  same two minutes (cause not established).
- **The pagefile grows in one step of 9.5 GB when committed memory crosses the commit limit**
  (measured 2027-01-02 with `scripts/local/disk_guard.ps1`: `pagefile.sys` 19.46 GB to 28.97 GB
  between two readings ten seconds apart, C: from 10.0 to 0.5 GB free; back to 19.9 GB half a
  minute after the job was stopped). Read the file's size with `Get-ChildItem C:\ -Force`;
  `Win32_PageFileUsage.AllocatedBaseSize` lags and showed 20.4 GB during such a step. That day
  the laptop also held about 15 GB of committed memory that belongs to no process (28 GB
  committed with 11.8 GB of private bytes in all processes and 1.6 GB of kernel pools, nothing
  running). With it, one torch job sits 1 GB under the limit and any second Python process tips
  it over. Check `\Memory\Committed Bytes` against `\Memory\Commit Limit` before starting a torch
  job: with less than 10 GB between them, do not start it; and run a long job under the guard,
  which stops it under 2 GB free.
- **A Colab page that is connected to a VM makes Chrome hold ever more committed memory, and
  that was the 15 GB. Install `scripts/colab/page_fix.js` in every Colab page, after every
  load** (cause found 2027-01-02 with `scripts/local/section_census.ps1` and a fetch log in the
  page). Every 11 seconds the page asks the VM for two Gemini CLI files that do not exist
  (`/root/.gemini/antigravity-cli/...`), gets a 404 and never reads the response; Chrome keeps
  each unread response's 2 MB transfer buffer, a shared-memory section that is in no process's
  private bytes, so Task Manager shows nothing: 10.7 sections a minute, 1.2 GB an hour, 15.8 GB
  in the tab that was 19.5 hours old. The fix cancels unread bodies of failed requests; with it
  the tab was flat while the requests went on. The polling is not always on (a fresh tab was
  flat for 80 minutes and began to grow at 14:38; what starts it is not known), so still read
  `artifacts/logs/commit-watch.log` (`scripts/local/commit_watch.ps1`) at every visit. What
  leaked before the fix stays until the page is gone: the memory is freed when the tab leaves
  Colab (commit fell from 31.9 to 16.5 GB, no reboot), and a VM moves to a fresh page without
  losing anything (`notebooks/README.md`, "A page that has been connected for hours").
- Colab VMs end without notice (one did after 16 hours). Their helper scripts live in
  `scripts/colab/`; download a zip after every finished model.

## Layout

- `reco/` the Python library: `data`, `models` (serving-side scorers), `train` (torch), `rank`,
  `rerank`, `explore`, `bandits`, `ope`, `sim`, `rl`, `eval`, `experiments`, `serving`, `llm`.
- `apps/api/recoapi/` FastAPI gateway. `apps/web/` Next.js storefront and Lab.
- `configs/` policy and model YAML. `pipelines/` Dagster. `infra/` Compose, dashboards.
- `notebooks/` Colab notebooks. `tests/` unit and integration. `docs/` cards and architecture.
- `infra/docker/` the serving image. Data never enters it: `.dockerignore` is an allow-list.

## Commands

```bash
uv sync                          # core + dev
uv sync --group train            # adds torch (CUDA 12.6), implicit, embeddings, mlflow
uv sync --group train --group mlops   # adds Kafka client, dbt, Feast, Dagster, Locust, OpenTelemetry
uv run pytest -q                 # tests
uv run ruff check . && uv run ruff format --check .
uv run reco --help               # data, train, eval, export, serve commands
uv run --no-sync python -m reco serve demo --port 8010   # the store on a made-up catalog (docs/demo.md)
docker compose -f infra/compose/docker-compose.yml --profile core up -d
# profiles: core (Postgres, Valkey), streaming (Kafka), tracing (Jaeger), observability (Prometheus, Grafana)
uv run --no-sync python -m reco ops measure-profile --profile live   # memory and p95 of a profile's default set
uv run --no-sync python -m reco ops measure-fill --surface pdp_similar   # rail fill of champion and challenger, read by `ops promote`
uv run --no-sync python -m reco eval similar                         # a similar-products rail through the engine (test period; --surface)
uv run --no-sync python -m reco eval seq-shuffle --max-users 100000  # do the train-only models use the order of a history (validation period)
uv run --no-sync python -m reco stream worker | models | report      # lake writer, dbt build, Lab page
uv run --no-sync python -m reco pipeline run refresh | events        # the Dagster jobs, in-process
uv run --no-sync python -m reco ops registry status                  # champion / challenger aliases
uv run --no-sync python -m reco serve pack --profile live            # the files a live API reads -> artifacts/pack/live
docker build -f infra/docker/api.Dockerfile -t recommendstore-api .  # serving image, no data (docs/deploy.md); needs 5 GB free
uv run --no-sync python -m reco ops traffic --seconds 300 --rps 10   # SIMULATED visitors (needs INTERNAL_TOKEN)
uv run --no-sync locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 --headless -u 20 -t 90s --csv artifacts/ops/locust/run
uv run --no-sync python -m reco ops locust-report --csv-prefix artifacts/ops/locust/run
```

Gotchas measured on this machine:

- `uv sync` fails in the system temp dir ("Failed to update Windows PE resources"). Run it with a
  project-local temp dir: `export TMP="$(pwd -W)/.uvtmp" TEMP="$(pwd -W)/.uvtmp"` first (Git Bash).
  `uv run` works without this.
- Only one `uv` command runs at a time (environment lock). Do not start `uv run` while a
  `uv sync` is in flight; it queues silently and looks like a hang.
- `reco.exe` is locked while a `reco ...` process runs, and then `uv sync`, `uv add` and even a
  plain `uv run` (it syncs first) fail with "failed to remove file ... reco.exe". Start anything
  long-running as `uv run --no-sync python -m reco ...` (API server, training, evaluation), and add
  dependencies with `uv add --no-sync X` followed by `uv sync --group train` once no launcher runs.
- Always pass `--group train` to `uv sync`; without it the torch stack is uninstalled. Once the
  `mlops` group is installed, pass `--group mlops` too, or its packages are removed again. The
  group pins pandas below 3 (Feast) and protobuf below 7 (dbt) for the whole environment.
- A deployment profile (`RECO_PROFILE`, `profiles:` in `configs/policies.yaml`) changes surface
  defaults and which saved models may load. `live` serves the compact pipeline (`ltr_lite`).
- Under `RECO_PROFILE=live` the session cookie is `Secure`: a client on plain http never sends it
  back and every request is a new visitor. Drive a local API under the local profile, or a
  live-profile container with `reco ops loadtest --behind-tls`.
- **A Docker image build costs 1 to 3 GB of C: for good** (Docker's disk file only grows; it
  shrinks only by a DiskPart compaction, which stops Docker and needs the owner's click). Two
  builds filled the disk and crashed Docker Desktop on 2026-12-26, and the second one left an
  image of empty files without any error (the image now checks itself while it is built). Check
  free space first, never build under 5 GB free, and never while a heavy Python job runs with
  less than 10 GB free. Never "Reset to factory defaults": it wipes the owner's other projects.
- `reco eval cold-start` saves after every model; continue a stopped run with `--resume`. It
  leaves out models trained on simulated logs and precomputed neighbour tables. To add one model to
  the saved file pass `--models X --resume`; `--models X` alone replaces the file with that model.
- A small host must not load models under concurrent requests: `ModelStore` loads each model once
  (a lock), and the live profile preloads at start (`RECO_PRELOAD_MODELS`). Keep both.
- Registry commands and pipeline steps read `RECO_PROFILE` and `RECO_ROLLOUT_FILE` like the
  gateway. A recorded run uses its own database, registry store and rollout file
  (`RECO_ROLLOUT_FILE`, `RECO_MONITOR_TRAFFIC=simulated`), never the development ones.
- Test files that import torch at module level carry `pytestmark = pytest.mark.train` on one line;
  `tests/conftest.py` then skips importing them under `-m "not train"` (4 GB of commit each).
- In CI, a background `uv run` holds the uv cache lock; stop it before the job ends or the
  setup-uv post step times out.
- The user's keys file contains non-assignment lines. `reco.config` parses it tolerantly and
  silently; never switch back to a parser that echoes unparsable lines.
- The notebooks carry copies of library modules (`scripts/build_*_notebook*.py`). After any change
  under `reco/`, rebuild them (`build_train_notebooks`, `build_rl_notebooks`,
  `build_multitask_notebook`, `build_data_notebooks`) or CI fails on the drift tests; the commit
  hook `notebooks-current` checks it.
- A bare `np.argpartition` cut is not reproducible when scores tie at the cut (it differs between
  machines; found 2027-01-01). The evaluator orders ties by `tie_keys` (neutral: item numbers
  follow popularity), serving code by the lower item number through `best_k`. Use one of the two.
- Evaluation rule: tune on VAL (fit on TRAIN), refit on TRAIN+VAL, score TEST once, and save that
  same fitted model for serving (`reco/eval/runner.py`).
- `reco train refit --models X` fits a tuned model again from `configs/models/X.yaml`, both copies,
  without a search (two fits instead of the search's many): the way a clean clone checks a tuned
  model. It reads the test period, so it refuses where a test row of the model exists; never
  pass `--replace` in the checkout that holds the release's rows. `reco train refit-train` makes
  only the training-period copy and never reads the test period.

## Open items owed by the user

See `PLAN.md` section 2.3 and `PROGRESS.md` "Needs the user".
