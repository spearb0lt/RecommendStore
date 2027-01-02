# Architecture

How RecommendStore is put together: what runs where, what each part is responsible for, the rules
the code holds to, and why the main decisions were made. `PLAN.md` is the design this was built
from; `PROGRESS.md` is the dated record of what was built and measured. Parts that are still being
built are marked **in progress** here and tracked there. What the measurements say is summarised in
[report.md](report.md).

## 1. The shape of the system

Three programs and one library.

| Part | Where | What it is |
|---|---|---|
| Library | `reco/` | Everything about data, models, evaluation, simulation and serving logic. Plain Python; the API imports it. |
| API | `apps/api/recoapi/` | A FastAPI gateway: catalog, cart, checkout, recommendations, event logging, the Lab's endpoints. |
| Web | `apps/web/` | A Next.js storefront and the Lab, a set of pages that show how the recommendations are made. |
| Command line | `reco ...` | Data builds, training, evaluation, exports, simulations. Mounted in `reco/cli.py`. |

```mermaid
flowchart LR
  subgraph offline [Offline: command line and notebooks]
    D[reco data<br/>stream, filter, split] --> P[(data/processed<br/>Parquet)]
    P --> T[reco eval / reco train<br/>tune on VAL, refit, test once]
    T --> A[(artifacts/models<br/>npz, ONNX, LightGBM)]
    T --> L[(artifacts/lab<br/>JSON documents)]
    S[reco sim / ope / bandits / experiments<br/>simulated shoppers] --> L
  end
  subgraph online [Online]
    W[Next.js storefront and Lab] -->|/v1/...| G[FastAPI gateway]
    G --> E[Engine<br/>retrieve, merge, rank, re-rank, explore]
    A --> E
    G --> DB[(Postgres<br/>catalog, carts, orders,<br/>impressions, outcomes)]
    L --> G
  end
```

Nothing derived from the dataset is in git: `data/` and `artifacts/` are built locally or in Colab
(`notebooks/`), because the dataset states no licence.

## 2. A recommendation request, step by step

`GET /v1/recommendations?surface=...` and the page-level endpoints that bundle several rails all
end in `recoapi.services.recs.serve`, which builds a context and calls `reco.serving.engine.Engine`.

1. **Who is asking.** An anonymous cookie identifies the visitor. Their history is what they did in
   the store (views, cart, wishlist, orders), or the history of a dataset persona chosen in the Lab.
   A model never sees a user id, only a list of item indices, so a new visitor, a persona and an
   offline test user all go through the same code.
2. **Which policy.** A surface (one of eighteen: home rails, product-page rails, cart, checkout,
   listings, search) has a default policy in `configs/policies.yaml`. In order of precedence it can
   be replaced by: an explicit choice in the Lab; a running experiment (`configs/experiments.yaml`);
   the policy-selection bandit (`configs/bandits.yaml`). Crawlers always get the default.
3. **Eligibility.** The surface decides which items may appear at all: everything, the anchor's
   department, the anchor's own product type (substitutes), other product types (complements), new
   items, items under a price, or a given candidate list (listings and search).
4. **Retrieve.** Each retriever of the policy returns its top items for the history or the anchor.
5. **Merge.** Lists are fused by weighted reciprocal rank, which needs no common score scale.
6. **Rank** (optional). A LightGBM LambdaMART model re-scores the merged candidates from the merged
   retrieval score and each retriever's own, item statistics (popularity, rating, price, age) and
   how the item relates to the history (category, brand and price affinity, text similarity).
7. **Re-rank.** The rules the policy lists, in its order: category and brand diversity, MMR, DPP,
   calibration to the shopper's category mix, a cap on the exposure of the most popular items,
   merchandising rules (brand limit, price ceiling), and a reward preset that adds price, rating or
   novelty to relevance, optionally with a minimum share of long-tail items.
8. **Explore.** The final order is never served as it is. A slate is sampled without replacement
   (Plackett-Luce on ranks mixed with a uniform floor) and the probability of every shown item at
   its position is computed at that moment.
9. **Log.** One row per request in `events_impression`: the slate, the propensity of each slot, the
   policy, the random seed, the experiment or bandit tag, and a sample of the candidate pool.
   Clicks, add-to-carts and purchases arrive later in `events_outcome`, joined by request id and
   position.
10. **Explain.** With the Lab's inspector on, each item carries a trace of the stages above. With
    the LLM layer in `light` or `full` mode a one-line explanation is added from a cache; it is
    never computed inside the request.

Bundles ("frequently bought together") are a slate of complements turned into a priced offer by
`reco/serving/bundles.py`: add-ons of distinct product types, together at most 1.5 times the
anchor's price, with a demo discount that is labelled as such.

## 3. Component map

### Library (`reco/`)

| Package | Responsibility |
|---|---|
| `data` | Streams Amazon Reviews 2023 (eight departments), filters to the catalog, builds the processed tables and the global temporal split; loaders for the benchmark datasets; the data card and audit. |
| `models` | Serving-side scorers, all behind one `Recommender` interface with one `score()`: popularity baselines, co-purchase, ItemKNN, RP3beta, EASE, ALS, the complement model, and NumPy / ONNX Runtime wrappers for the trained neural models (two-tower, BPR, GRU4Rec, SASRec, HSTU, Mult-VAE, LightGCN), and generative retrieval over semantic IDs: the code table and the beam search (`docs/semantic-ids.md`). |
| `train` | PyTorch training for the neural models, text and image embeddings, ONNX export with a parity check. Imported lazily; never on the serving path. |
| `rank` | Candidate generation and features for the learned ranker, LightGBM LambdaMART training. The multi-task ranker (click, cart, purchase heads; trained on a real benchmark table and on simulated logs, `docs/multitask-ranker.md`). |
| `rerank` | Diversity re-rankers (MMR, DPP, calibration, exposure cap) and rule-based ones (reward presets, price and availability rules). |
| `explore` | The slate sampler and its exact per-position propensities. |
| `serving` | The engine, policy and surface definitions, the catalog view used at request time, bundles, exports (FAISS index, top-K tables). |
| `eval` | The offline harness: full-catalog ranking metrics with bootstrap intervals, same-budget tuning, the runner that enforces "tune on validation, refit, test once, save that model", cold-start and ablation studies, the study of the similar-product rails through the serving engine, the shuffle test of the trained models (does a model use the order of a history), basket-completion evaluation for complements, model cards. |
| `sim` | A shopper simulator fitted to the catalog with assumed behaviour models and deliberately misspecified variants; a Gymnasium wrapper; the playground behind `/lab/simulator`. |
| `ope` | Off-policy estimators (IPS, SNIPS, DR, Switch-DR, MIPS, slate and position-based estimators, Cascade-DR), each tested against exact truth in the simulator; a study of what is left of them when the action space is the catalog (`docs/ope-catalog-scale.md`). |
| `bandits` | Item-arm, linear contextual, policy-selection and bundle-discount bandits; the pure functions the live bandit runs on. |
| `experiments` | Assignment, exposure, A/B analysis (CUPED, delta method, sample-ratio check, always-valid tests), team-draft interleaving, the position-bias swap intervention and a position model learned from ordinary clicks (`docs/experiments.md`). |
| `rl` | Off-policy policy gradient, SQN-style sequential models with reward presets, offline RL (behaviour cloning, double DQN, CQL, BCQ, fitted Q evaluation), a return-conditioned Decision Transformer, constrained policy learning from a log. Measured in the simulator at laptop scale; the full-catalog runs are open (`docs/rl.md`). |
| `llm` | One interface over fifteen providers, the `off` / `light` / `full` modes, budgets, a persistent cache, the assistant's bounded tool loop, the LLM re-ranker, defences against instructions hidden in product text. |

### API (`apps/api/recoapi/`)

| Module | Responsibility |
|---|---|
| `routers/session`, `deps`, `security` | Anonymous visitor cookie, optional account, crawler detection, rate limits. |
| `routers/catalog`, `routers/commerce` | Departments, listings, search, product pages; cart, wishlist, simulated checkout, orders. No payment details are ever requested. |
| `routers/recs`, `services/recs` | Recommendation endpoints and the request path of section 2; `services/shopper` builds the history. |
| `services/events` | Impression and outcome logging, with ownership checks so a visitor can only report on their own requests. |
| `services/experiments`, `services/bandit` | Experiments and the live bandit in the request path, and their live sections in the Lab. |
| `routers/lab`, `routers/simulator`, `routers/experiments`, `routers/llm` | The Lab: stored documents, side-by-side comparison, personas, the simulator playground, experiment results, LLM status and the assistant. |
| `routers/ops`, `metrics` | Health checks and Prometheus metrics. |
| `models`, `db`, `loader` | SQLAlchemy tables (catalog, commerce, policies, experiments, bandit state, the two event tables) and the catalog loader. Postgres in development and CI; a SQLite file per test in the default test run. |

### Web (`apps/web/src/`)

Storefront routes: home, department and category listings, search, product page, cart, checkout,
orders, wishlist, compare, account. Lab routes: overview, policies, personas, side-by-side
comparison, leaderboard, simulator playground, LLM mode, shopping assistant, and one generic page,
`/lab/docs/[kind]`, that renders every analytical document (off-policy evaluation, bandits,
experiments, simulator, model cards, data card, ablation, cold start, similar rails, complements,
tuning, health and the operations pages) from the
JSON format described in `docs/lab-documents.md`. Data fetching is TanStack Query (`lib/api/`).

## 4. Rules the code holds to

Each of these is enforced by a test or by the structure of the code, not by convention alone.

| Rule | Why | Where it is enforced |
|---|---|---|
| The serving path never imports PyTorch | The live API has to fit a small free host; training frameworks do not | Neural models are exported to ONNX or NumPy arrays; the main CI job installs no torch at all and runs every serving and API test |
| Every model scores from a history, never from a user id | One code path for personas, new visitors and offline evaluation | The `Recommender` interface takes item indices only |
| Offline evaluation calls the serving `score()` | A separate offline copy of a model is how offline and online numbers drift apart | `reco/eval/evaluator.py` takes the same objects the engine serves |
| One global temporal split; test read once per model | Per-user splits leak the future into training | `reco/data/store.py`; the runner writes each test row once |
| The served model is the evaluated model | A leaderboard about a different artifact than the one in production says nothing | `reco/eval/runner.py` saves the model it scored |
| No deterministic policy is ever served | Without logged propensities nothing can be evaluated off-policy | The exploration layer cannot be switched off; propensities are logged at decision time |
| Simulated results are labelled as simulated | Numbers from a simulator are evidence about the simulator | A flag on events, a badge on every Lab document built from simulated data |
| Nothing derived from the data is committed, and no secret | The dataset states no licence; the repository is public | `.gitignore`, `scripts/check_staged.py` in pre-commit and CI |

## 5. Decisions and their reasons

| Decision | Reason |
|---|---|
| Exploration is Plackett-Luce on ranks with a uniform floor, not a softmax on scores | Model scores live on different scales (counts, cosines, fused ranks). Ranks give the same exploration behaviour for every policy and exact per-position propensities. |
| Rankers are not compared by whole-slate importance weights | Measured: with 12 slots from a pool of 60 the effective sample size of whole-slate IPS is 1 in 20,000. Rankers are compared with position-marginal estimators (stating their independence assumption), interleaving, and by randomising between whole policies. |
| Policies are YAML, not code | A policy is a list of retrievers with weights, an optional ranker, re-rankers and exploration settings. Adding one is a config change that the Lab, the experiments and the bandit can all refer to by id. |
| Lab pages are rendered from stored JSON documents | Analyses take minutes to hours; the site only displays them. One renderer serves every analysis, and a new analysis needs no new front-end code. |
| The complement model blends same-day baskets, whole-history co-occurrence and a basket embedding | Same-day baskets alone lost to plain co-purchase on held-out baskets; histories added accuracy and the embedding added coverage (95% of carts answered against 83%). |
| "Similar items" lead with the anchor's own product type | Item-to-item neighbours are mostly things bought with an item, not instead of it; a console's similar rail was full of its accessories. |
| The product page's "Similar items" merge interaction, description and photo neighbours | Interaction neighbours alone leave the rail short on 56% of catalog pages. The merge fills it on all of them, and the product a shopper turned to next was in the rail more often (0.237 against 0.218 at twelve). The live profile has no content vectors and keeps the interaction-only policy. The wishlist's "Cheaper alternatives" and the home page's "Because you viewed" follow by the same rule; on the home rail the gain is fill only. |
| A similar rail whose category is too small takes its pool from the department | 0.8% of the catalog's products sit in a category with fewer than twelve others (the source's promotional nodes), 102 of them alone. Their rail came back short or empty under every policy. The order stays closest first: product type, category, department. |
| A promotion also compares how often the challenger policy and the champion policy fill the surface | The gate judges models from test rows, and passed `rp3beta` as the successor of a policy that fills every similar rail; alone it is short on 69% of product pages. A count through the serving engine, stored like the latency measurement. |
| The live bandit settles rewards inside the serving process | With a handful of arms and a trickle of traffic a separate job is more machinery than the problem needs; one locked transaction at most every 30 seconds does it. |
| Experiments are defined in a file and read-only in the API | The definition is reviewed like code; the API only assigns, logs and reports. |
| LLM features are optional and off the request path | The recommenders must work with no key configured; explanations are cached and fall back to templates. |
| Postgres for everything transactional, files for model artifacts | One database to operate; artifacts are immutable and versioned by the dataset version they were built from. |

The full dated log, including decisions made by the owner, is in `PROGRESS.md` ("Decisions log").

## 6. What runs where

| Environment | What runs |
|---|---|
| Laptop (RTX 3050, 4 GB) | Data build, classical models, the smaller neural models, evaluation, the API and the storefront, Postgres and Valkey in Docker Compose (`core` profile). The optional MLOps stack, one Compose profile at a time: Kafka (`streaming`), Jaeger (`tracing`), Prometheus and Grafana (`observability`); the stream worker, dbt, Feast, Dagster and the MLflow registry run as local processes (`docs/mlops.md`). |
| Colab | Jobs that do not fit the laptop's disk or GPU: review text, the large benchmark month, heavier training. Each exists as a self-contained notebook generated from the library (`scripts/build_*_notebooks.py`); a test fails when a notebook drifts from the code. |
| CI (GitHub Actions) | Lint, the commit guard, unit and integration tests against Postgres, training tests on CPU torch, the stream, warehouse, feature-store, pipeline, registry and tracing tests with a Kafka service container, web lint, type-check and build, browser tests on the demo store. |
| Live demo | Not deployed yet. The design target is a free tier: static-friendly storefront, one small API container, a serverless Postgres. The container image exists and was measured against a 512 MiB limit (`docs/deploy.md`). |

Valkey is started by the `core` profile. The API does not use it; it is the online store of the
feature store (`reco features refresh --online valkey`).

## 7. Not built yet

The local MLOps stack of PLAN section 12 is built and was run end to end once, on simulated
visitors (`docs/mlops.md`, section 12). The model refresh pipeline ran on the real dataset on
2026-12-26 (`docs/mlops.md`, section 10). Open there: Alertmanager and the scheduled refresh job,
which needs a live deployment. Deployment waits for hosting accounts. Both are listed
with their reasons under "Needs the user" and "Resume here" in `PROGRESS.md`.
