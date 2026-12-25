# RecommendStore: working notes for Claude

Read this first in every session. `PLAN.md` is the agreed plan; `PROGRESS.md` is the build log.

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
   required Colab runtime settings documented in `notebooks/README.md`. When driving Colab in the
   browser, never close tabs; open new ones.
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
- **The local MLOps stack is optional at every point.** Kafka, tracing and the registry are off
  unless their setting is set (`RECO_KAFKA_BOOTSTRAP`, `OTEL_EXPORTER_OTLP_ENDPOINT`,
  `RECO_REGISTRY_URI`); their packages are imported lazily. The live demo runs without them.
- Quote every path: the user profile path contains a space.

## Machine constraints (measured 2026-12-25)

- RTX 3050 Laptop, 4 GB VRAM, driver 566.07. Use `torch==2.14.1+cu126`; the cu132 builds need a
  newer driver. Keep batch sizes small; prefer sampled softmax.
- 15 GB RAM. Use DuckDB for anything large; do not load whole rating files into memory.
- Free disk on C: follows the Windows pagefile, which grows with committed memory. Three heavy
  Python jobs at once took the disk from 10 GB to under 1 GB free; stopping one gave it back. Run
  at most one heavy job next to another. A torch CUDA process commits about 4 GB.
- About 20 GB free disk. Stream and filter raw data; never store the 26 GB review files locally.
- Docker Desktop must be started manually; it is not always running.

## Layout

- `reco/` the Python library: `data`, `models` (serving-side scorers), `train` (torch), `rank`,
  `rerank`, `explore`, `bandits`, `ope`, `sim`, `rl`, `eval`, `experiments`, `serving`, `llm`.
- `apps/api/recoapi/` FastAPI gateway. `apps/web/` Next.js storefront and Lab.
- `configs/` policy and model YAML. `pipelines/` Dagster. `infra/` Compose, dashboards.
- `notebooks/` Colab notebooks. `tests/` unit and integration. `docs/` cards and architecture.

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
uv run --no-sync python -m reco stream worker | models | report      # lake writer, dbt build, Lab page
uv run --no-sync python -m reco pipeline run refresh | events        # the Dagster jobs, in-process
uv run --no-sync python -m reco ops registry status                  # champion / challenger aliases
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
- The user's keys file contains non-assignment lines. `reco.config` parses it tolerantly and
  silently; never switch back to a parser that echoes unparsable lines.
- Evaluation rule: tune on VAL (fit on TRAIN), refit on TRAIN+VAL, score TEST once, and save that
  same fitted model for serving (`reco/eval/runner.py`).

## Open items owed by the user

See `PLAN.md` section 2.3 and `PROGRESS.md` "Needs the user".
