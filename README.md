# RecommendStore

A department-store storefront whose recommendation surfaces are served by a switchable zoo of
recommender policies: classical, neural, sequential, bandit, reinforcement-learning and generative.
It ships with a Lab view that shows why each item was recommended, offline and off-policy
evaluation, a shopper simulator, and an MLOps stack that runs locally with Docker Compose.

**Headline result.** Ranking the whole catalog of 48,000 products for 50,000 held-out users in a
later period than anything the models saw, the full pipeline's ranker scores NDCG@10 0.0159 (95%
interval 0.0152 to 0.0166): four times the popularity baseline (0.0040) and 25% above the best
single model (SASRec, 0.0127). A ranker over classical retrievers alone reaches 0.0134 and serves
from a 512 MiB container. Reinforcement learning, tested in a simulator, added one clear result
and several negative ones, and they are all written up.

![A 24-second tour: the home page's rails, a product page, the inspector, a policy switch and two policies side by side](docs/media/preview.gif)

*Recorded on the made-up demo catalog (`reco serve demo`): every product in the picture is
generated. `npm run tour` in `apps/web` records it again, with a captioned video of the whole
walk ([docs/demo.md](docs/demo.md)).*

> **Status: under construction, not deployed.** No real visitor has used the store, so nothing here
> is a measurement of people. [PLAN.md](PLAN.md) is the full design; section 16 is the roadmap with
> a checkbox per task, ticked only when the task is built and verified.
> [PROGRESS.md](PROGRESS.md) is the dated build log.

## Where to start

| If you want to | Start here |
| --- | --- |
| See the store | `uv run python -m reco serve demo` runs it on a made-up catalog with no dataset, Docker or keys ([docs/demo.md](docs/demo.md)). There is no live URL yet |
| Judge the machine learning | [docs/report.md](docs/report.md): what was measured, what it means and what did not work. Then the Lab (`/lab`), which shows why each item was recommended |
| Judge the engineering | [docs/architecture.md](docs/architecture.md), [docs/mlops.md](docs/mlops.md) with a recorded closed-loop run, and [docs/deploy.md](docs/deploy.md) with the serving image measured against a 512 MiB limit |

## A typical project and this one

| | A typical recommender project | This one |
| --- | --- | --- |
| Split | Random, or the last item of each user | One cut in time for all users; the test period is read once per model |
| Candidates | The true item among 100 sampled negatives | The whole catalog, seen items excluded |
| Baselines | Untuned | Tuned by the same procedure, with popularity and trending rows that are hard to beat (budgets are not yet equal) |
| Uncertainty | One number | A 95% bootstrap interval on every row |
| What is scored | A notebook copy of the model | The `score()` the store serves, and the saved file is the one that was scored |
| Serving | None, or the training framework | NumPy, ONNX Runtime and LightGBM with no PyTorch, measured in a 512 MiB container |
| Policy | Deterministic top K | Exploration always on, propensities logged at decision time |
| Off-policy evaluation | An IPS number | Estimators checked against a known truth first, and a written account of where they fail |
| Reinforcement learning | A reward curve | Compared with supervised and rule-based baselines over three seeds, in nine variants of the simulator |
| Simulated results | Presented as results | Labelled as simulated in code, in the UI and in every document |
| What did not work | Left out | Reported next to what did |

## What it demonstrates

| Area | What is in the repo |
| --- | --- |
| Recommender models | Popularity baselines, co-purchase, ItemKNN, RP3beta, EASE, ALS, Mult-VAE, LightGCN, GRU4Rec, SASRec, two-tower retrieval, LightGBM and multi-task rankers, diversity re-rankers |
| Decision making | Contextual bandits, off-policy evaluation (IPS, SNIPS, DR and slate estimators), offline RL with configurable reward functions, a Gymnasium shopper simulator |
| Evaluation | One global temporal split, full-catalog ranking, bootstrap intervals, beyond-accuracy metrics, one tuning procedure for every model (budgets not yet equal, see Results) |
| Serving | FastAPI gateway, NumPy / ONNX Runtime / FAISS inference with no PyTorch on the serving path, exploration with logged propensities |
| Product | Next.js storefront with home, product, cart, checkout, wishlist and search surfaces, and a Lab for switching policies and comparing them side by side |
| MLOps | Experiment tracking, model registry, orchestration, feature store, monitoring, drift reports, shadow and canary releases |

## Results so far

Measured on the test period (from 2022-03-01) of one global temporal split of Amazon Reviews 2023,
eight departments, 48,000 items: 50,000 test users, full-catalog ranking with seen items excluded,
no sampled negatives, 95% bootstrap intervals. Every row is the model the store serves, scored
through the same `score()`.

| Model | Family | NDCG@10 | Interval | Recall@10 | Coverage@10 |
| --- | --- | ---: | --- | ---: | ---: |
| `ltr` | ranker | 0.0159 | 0.0152 to 0.0166 | 0.0262 | 23.5% |
| `ltr_lite` | ranker | 0.0134 | 0.0128 to 0.0141 | 0.0216 | 21.1% |
| `sasrec` | sequential | 0.0127 | 0.0121 to 0.0133 | 0.0207 | 17.6% |
| `hstu` | sequential | 0.0124 | 0.0118 to 0.0131 | 0.0196 | 16.7% |
| `gru4rec` | sequential | 0.0112 | 0.0106 to 0.0118 | 0.0177 | 10.0% |
| `twotower` | two-tower | 0.0104 | 0.0098 to 0.0109 | 0.0170 | 13.1% |
| `rp3beta` | item-item | 0.0081 | 0.0076 to 0.0086 | 0.0130 | 68.7% |
| `multvae` | latent | 0.0080 | 0.0075 to 0.0085 | 0.0128 | 21.1% |
| `bpr` | latent | 0.0078 | 0.0073 to 0.0083 | 0.0126 | 14.1% |
| `ease` | item-item | 0.0075 | 0.0070 to 0.0079 | 0.0119 | 24.2% |
| `trending` | baseline | 0.0073 | 0.0069 to 0.0078 | 0.0132 | 0.0% |
| `lightgcn` | graph | 0.0072 | 0.0068 to 0.0077 | 0.0116 | 2.1% |
| `semantic_ids` | generative | 0.0072 | 0.0068 to 0.0077 | 0.0125 | 3.8% |
| `itemknn` | item-item | 0.0065 | 0.0061 to 0.0070 | 0.0104 | 69.5% |
| `als` | latent | 0.0062 | 0.0058 to 0.0066 | 0.0102 | 6.7% |
| `text_emb` | content | 0.0043 | 0.0040 to 0.0047 | 0.0070 | 68.2% |
| `popular` | baseline | 0.0040 | 0.0036 to 0.0044 | 0.0059 | 0.0% |
| `image_emb` | content | 0.0036 | 0.0032 to 0.0039 | 0.0056 | 63.8% |
| `random` | baseline | 0.0001 | 0.0001 to 0.0001 | 0.0002 | 100.0% |

- The learned ranker over the merged retrievers is the best single step: as a served policy it
  lifts NDCG@10 from 0.0092 (merged retrievers) to 0.0140, and the diversity re-ranker then trades
  it down to 0.0129 for a more varied slate (10,000 users; `reco eval ablation`).
- The two content models score lowest of the trained models here and still earn their place: merged
  into the product page's "Similar items" they fill a rail that interaction neighbours alone leave
  short on 56% of catalog pages, and the product a shopper turned to next is in it more often
  (0.237 against 0.218 in the first twelve; 20,000 pairs; `reco eval similar`).
- `gru4rec` is this project's implementation, checked against the official one: the official
  code with its published settings scores 0.0102 (0.0097 to 0.0109) on the same users, not
  separated from the 0.0112 above (`reco train check-gru4rec`; the official tuning script was not
  run, so a tuned official model may do better).
- The numbers are small because the task is strict: a user's interactions in a later period than
  anything the model saw, ranked against the whole catalog.
- **Not yet equal:** tuning budgets differ between models (1 to 10 trials; each card says how many),
  so the order of close neighbours in this table is not settled.

All 24 models with their settings, validation and test scores and known limits:
[docs/model-cards.md](docs/model-cards.md). What each search on the validation period tried:
[docs/tuning.md](docs/tuning.md). The dataset: [docs/data-card.md](docs/data-card.md).
Everything else that was measured (cold start, off-policy evaluation, experiments, reinforcement
learning, operations) is summarised in the technical report: [docs/report.md](docs/report.md).
What was built stage by stage: [PROGRESS.md](PROGRESS.md).

## Principles the code holds to

- **Every model is inductive over a history.** A model scores from a list of recent item indices,
  never from a stored user embedding, so the same code serves dataset personas, brand-new visitors
  and offline evaluation.
- **Offline evaluation calls the serving implementation.** There is one `score()` per model.
- **The model that is served is the model that was evaluated.** Hyperparameters are tuned on the
  validation period, the model is refitted on train plus validation, scored once on the test period,
  and that same artifact is saved for serving.
- **No deterministic policies.** An exploration layer always applies and the propensity of every
  shown item is logged at decision time, which is what makes off-policy evaluation possible.
- **Simulated results are labelled as simulated** everywhere they appear.

## Quick start

Requirements: [uv](https://docs.astral.sh/uv/), Node 22+, Docker Desktop. Python 3.12 is installed by uv.

```bash
uv sync                                   # core + dev dependencies
uv run pytest -q                          # unit tests on a small synthetic dataset
uv run reco --help                        # data, eval and serving commands

cp .env.example .env.local                # then edit; nothing in it is a secret
docker compose -f infra/compose/docker-compose.yml --profile core up -d
```

To look at the store without building the catalog, run it on a made-up one. This needs no dataset,
no Docker and no keys ([docs/demo.md](docs/demo.md) says what it is and is not):

```bash
uv run python -m reco serve demo --port 8000     # 240 generated products, models fitted at start-up
cd apps/web && npm ci && npm run dev             # http://localhost:3000
```

Building the catalog (downloads about 1 GB of ratings and streams about 8 GB of metadata without
storing it):

```bash
uv run reco data all                      # ratings -> candidates -> metadata -> processed tables
uv run reco eval tune                     # same-budget random search on the validation period
uv run reco eval run                      # final fit, test scores, saved artifacts, leaderboard
```

Training the neural models needs the `train` dependency group (`uv sync --group train`). Each GPU job
also exists as a self-contained Colab notebook in [notebooks/](notebooks/).

## Repository layout

```
reco/            Python library: data, models (serving-side scorers), train (PyTorch), rank, rerank,
                 explore, bandits, ope, sim, rl, eval, experiments, serving, llm
apps/api/        FastAPI gateway
apps/web/        Next.js storefront and Lab
configs/         policy and model configuration
infra/           Docker Compose, dashboards
notebooks/       Colab notebooks for GPU jobs
tests/           unit and integration tests
docs/            the technical report, architecture, API contract, data and model cards, one
                 write-up per topic
```

How the parts fit together, the rules the code holds to and the reasons for the main decisions:
[docs/architecture.md](docs/architecture.md).

## Data and licence

Code is released under the [MIT licence](LICENSE).

The catalog is built from **Amazon Reviews 2023** (Hou et al., 2024, McAuley Lab, UC San Diego). The
dataset page states no redistribution licence, so this repository contains **no data, no embeddings
and no trained weights**; the pipeline downloads the public files and builds everything locally.
Product images are hot-linked, not copied. This is a non-commercial research and portfolio project.
It is not affiliated with or endorsed by Amazon, and it sells nothing: checkout is a demonstration.

> Hou, Y., Li, J., He, Z., Yan, A., Chen, X., McAuley, J. *Bridging Language and Items for Retrieval
> and Recommendation.* arXiv:2403.03952, 2024.
