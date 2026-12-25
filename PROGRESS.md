# Build log

The task checklist lives in `PLAN.md` section 16. This file records what was actually built,
what was measured, where the build deviated from the plan, and what is still open.

## Resume here

Kept current so that a new session can continue without re-reading everything. Last update:
2026-12-25, about 19:40 local.

Running in the background when this was written (a new session must check, they may have died):

| Job | How to check | If it died |
|---|---|---|
| Neural training queue: SASRec and GRU4Rec are done; Mult-VAE, LightGCN, SASRec sampled-softmax, SASRec gBCE remain (1 trial each, up to 90 minutes each) | `artifacts/logs/train-neural.log` ends with `TRAIN_NEURAL_DONE`; finished models have `artifacts/eval/test/<name>.json` | `HF_HUB_OFFLINE=1 uv run --no-sync python -m reco train run --models <the missing ones> --trials 1 --max-minutes 90` |
| API on port 8000, storefront on port 3000 | `curl localhost:8000/healthz`, open `localhost:3000` | `uv run --no-sync python -m reco serve api --port 8000`; `npm run dev -- --port 3000` in `apps/web` |
| Stage 7 agent (RL R1 to R4, reward presets): `reco/rl/`, `tests/unit/test_rl*`, `docs/rl.md`, `scripts/build_rl_notebooks.py`, notebook 06. Uncommitted until verified | `git status`; `uv run --no-sync pytest tests/unit -q -k rl` | Read what exists, finish it from PLAN.md 8.2, 8.3 and Stage 7. It must not be mounted in `reco/cli.py` until its tests pass |
| Multi-task ranker agent (model 19): `reco/train/multitask.py`, `reco/rank/multitask*.py`, `tests/unit/test_multitask*`, `docs/multitask-ranker.md`, notebook 07. Uncommitted until verified | `git status` | Finish it from PLAN.md section 7 (model 19) |
| Stage 8 agent: finished, verified and committed (see the Stage 8 note) | | |

Next steps, in order:

1. When the neural queue is done: `reco rank prepare` (fits TRAIN-only copies of the missing
   sources), `reco rank train` with all sources, add the `for_you_ranked` policy and the neural
   retriever policies to `configs/policies.yaml`, then `reco eval cold-start`, `reco eval ablation`,
   `reco serve export-faiss`, `reco serve export-topk`, `reco eval sync-tracking`,
   `reco eval leaderboard`. Rerun the notebook 05 self-test. Regenerate the notebooks
   (`scripts/build_*_notebooks.py`) if library modules changed; `tests/unit/test_notebooks.py`
   fails when they drift.
2. Verify and commit the Stage 7 and multi-task ranker work when the agents report; mount their
   commands in `reco/cli.py`, register their Lab documents (`DOC_KINDS` in
   `apps/api/recoapi/routers/lab.py`, `apps/web/src/lib/lab.ts`).
3. Stage 8 (MLOps stack; needs disk space), Stage 11, Stage 12.
4. Leftovers listed as "Open" under each stage below (pre-commit config, RecTools cross-check,
   end-to-end browser test, image embeddings, deployment).

## Needs the user

| # | Item | Why it cannot be done for you | Needed by |
|---|---|---|---|
| 1 | Accounts for the live demo (Vercel, Neon, and one API host) | Creating accounts and entering credentials is yours to do | Deployment |
| 2 | Free disk space: about 60 GB for Stage 8, and some of it now | Measured 2026-12-25 18:25: 6.8 GB free on C:; at 18:52 only 3.4 GB, because the pagefile grew from 20 GB to 23.4 GB while the Mult-VAE refit held 7.5 GB of committed memory (measured per process). At 19:20 it was 0.2 GB free with the pagefile at 26.3 GB (16 Python processes at once: training, the API and the agents' experiments); I deleted the web build cache (`apps/web/.next`, 0.74 GB, rebuilt on demand) to get to 1.2 GB and limited the agents to one process at a time. **A reboot gives the pagefile space back (about 20 GB); nothing else I am allowed to delete does.** If space runs out again the next things to go are re-downloadable project inputs: `data/raw/amazon2023/5core` (1.0 GB). The project's own files are small (`artifacts/` 0.8 GB, `data/` 1.6 GB). The space went to the Windows pagefile, which grew to 20 GB because training plus test runs hold about 31 GB of committed memory; it shrinks again after a reboot. If the disk fills, training crashes. The large things on the disk are not this project's and I did not touch them: Docker images and build cache of other projects (about 25 GB reclaimable by `docker system df`), the uv package cache (36 GB, shared with your other projects), the Hugging Face cache (19 GB), old session scratch folders under `%LOCALAPPDATA%\Temp\claude` (5.7 GB). A container of another project, `bermudes-s3`, is restarting in a loop | Now, and before Stage 8 |
| 3 | Purpose of the empty `Semantic Models` folder | Unknown; left untouched | Any time |
| 4 | Accent colour: keep cobalt `#2b5cff`? | A design choice that is yours; cobalt is in use until you say otherwise | Any time |
| 5 | Takedown contact address for the data-attribution page | It must be an address you want published; the page has a placeholder (`apps/web/src/app/data-attribution/page.tsx`) | Before the public launch |
| 6 | Dataset licence posture (PLAN 2.3 item 1) | Amazon Reviews 2023 states no licence. Working default: non-commercial research demo, nothing derived from the data in git, attribution page, takedown route | Before the public launch |
| 7 | `.wslconfig` memory limits | It is a system file in your profile and applying it restarts WSL and every container | Stage 8 |
| 8 | Branch protection on `main` | A setting on your GitHub account; I push directly to `main`, so the only rule that fits is "no force-push, no deletion" | Any time |
| 9 | Your keys file has non-assignment text from about line 26 on | It looks like a pasted code snippet. The project ignores it safely, other tools may not | Any time |
| 10 | Amazon Reviews 2018 access form | The 2018 files sit behind a Google form on the dataset page; the overlap figure (9.5%) was measured from the openly reachable files and is a lower bound | Only if `also_buy` is wanted as a complement signal |
| 11 | Licence posture for RetailRocket and REES46 | Both are Kaggle datasets with their own terms; the loaders download nothing until you run them with your Kaggle account | Stage 7 benchmarks |
| 12 | Run `notebooks/02_review_text.ipynb` and `03_benchmarks.ipynb` in Colab | 26 GB of review text does not fit on this disk. Review text exists for one department only, so the product page shows reviews only there | Any time |
| 13 | LLM choices: default Anthropic model, provider order, OpenRouter model, daily budget, default mode | They decide what your keys are spent on. Current defaults are in `configs/llm.yaml`: mode `off`, 600 requests a day, free tiers first | Any time |
| 14 | Key variable names for the nine providers without a key | The names I chose are listed in `docs/llm.md`; a key under a different name will not be found | When you add a key |
| 15 | 76 catalog items have no interaction at all | They can only be reached by content models; keep them or drop them at the next data build | Any time |
| 16 | Live experiment defaults in `configs/experiments.yaml` | It ships a running A/A test on the trending rail (both arms serve the same policy, so no shopper sees a difference) and a position-bias intervention that swaps two adjacent items on 10% of rail impressions. Both are what PLAN 9.3 asks for; set `status: draft` or `enabled: false` if you do not want them on the public site | Before the public launch |
| 17 | Simulator and bandit choices | Whether the simulated world should leave out the test period; which shop the funnel rates are calibrated on (now a REES46 sample); the live policy-selection bandit's surface (now the home feed), arms (now including plain popularity, which at the 5% floor serves a weaker feed to one visit in twenty), floor and half-life, all in `configs/bandits.yaml`; set `status: off` to switch it off | Before the public launch |
| 18 | Rollout and monitoring choices | Yours to set: the promotion-gate thresholds and what counts as the champion (with `rp3beta` as champion and a 20% coverage allowance, coverage alone fails 11 of 16 models); whether a per-model gate suits merged pipelines; which surface shadows which policy (shipped: `pdp_similar` shadows `rp3beta`; a canary on `home_because_viewed` is defined but off); the monitor thresholds in `configs/monitors.yaml` | Any time |

## Decisions log

| Date | Decision | Source |
|---|---|---|
| 2026-12-25 | Multi-category store; $0 live demo; 3+ month scope; LLM layer with off / light / full modes | User |
| 2026-12-25 | Store name RecommendStore; product photos mandatory; Colab via Google AI Pro (724.98 units shown) | User |
| 2026-12-25 | Public GitHub repo, push after each stage | User |
| 2026-12-25 | Train locally on the RTX 3050 with `torch 2.14.1+cu126`; every GPU job also ships as a Colab notebook | Claude (driver 566.07 does not support the cu132 builds) |
| 2026-12-25 | Review text (26 GB raw) is extracted by a Colab notebook, not locally | Claude (20 GB free disk) |
| 2026-12-25 | The catalog and product search are served from memory (NumPy arrays and a BM25 index built at start-up); Postgres holds long item text, mutable state and the event log | Claude. Deviation from the plan's Postgres full-text search: 48,000 items fit in about 300 MB, queries take 1 to 4 ms, and the free database tier is not on the request path |
| 2026-12-25 | Exploration is Plackett-Luce on ranks with a uniform floor, not a softmax on scores | Claude. Model scores are on different scales (counts, cosines, fused ranks); a score temperature gave erratic exploration. Ranks give the same behaviour for every policy and exact per-position propensities |
| 2026-12-25 | Final offline scores use one fixed-seed sample of 50,000 users per split, the same users for every model | Claude. Full test set is 368,539 users with history; 50,000 keeps a 10-model run in minutes and the bootstrap intervals are reported. `--max-users 0` scores everyone |
| 2026-12-25 | The model that is served is the model that was scored on the test period (tune on validation, refit on train+validation, score test once, save that object) | Claude. There is no second "production" fit that was never evaluated |
| 2026-12-25 | EASE is fitted on the 16,000 most-interacted items | Claude. The dense Gram matrix for 48,000 items needs about 9 GB; the machine has 15 GB |

## Measured facts

| Date | Fact |
|---|---|
| 2026-12-25 | Raw sizes for the eight departments: metadata 7.8 GB, reviews 26.0 GB, 5-core ratings 1.0 GB, 0-core ratings 4.5 GB (HTTP `Content-Length`) |
| 2026-12-25 | 5-core rating CSV columns: `user_id, parent_asin, rating, timestamp` (milliseconds) |
| 2026-12-25 | Metadata `price` is a float or null; `bought_together` is null |
| 2026-12-25 | Download speed from the dataset server: about 4.3 MB/s |

## Stage notes

Dates are when the work was verified. "Verified" means the command was run and the output read.

### Stage 0: Foundations (2026-12-25)

Built: git repository (public, `spearb0lt/RecommendStore`), licence, README, `.gitattributes`,
uv project pinned to Python 3.12, Ruff, pytest, Next.js toolchain with ESLint and TypeScript strict
mode, Compose `core` profile (Postgres 18.7 with `pg_trgm` and `unaccent`, Valkey 9), CI.

Verified: `uv run pytest -q` and `uv run ruff check .` pass locally; CI is green on `main` for
all three jobs (web lint/typecheck/build, Python lint/unit/integration, CPU-torch training tests);
`docker compose --profile core up -d` starts both services healthy.

Open: pre-commit hooks; branch protection and `.wslconfig` (both listed under "Needs the user");
accent colour confirmation.

Added later (2026-12-25): `.pre-commit-config.yaml` with three local hooks (they use the versions in
`uv.lock` and need no network): ruff check, ruff format, and `scripts/check_staged.py`, a guard
that refuses data, embedding and weight files, anything under `data/` or `artifacts/`, secrets
files, strings shaped like provider keys (the value is never printed) and any file that names the
location of a keys file. CI runs the same guard over every tracked file. Verified: 7 tests, the
hooks pass on the tree, and the git hook is installed in this clone (`uv run pre-commit install`
is needed once after cloning). Still open in Stage 0: branch protection, `.wslconfig` and the
accent colour, all three the owner's.

### Stage 1: Data (2026-12-25, partly open)

Built: `reco/data` streams the eight department files over HTTP, filters them and writes
`data/processed/{items,categories,users,interactions}.parquet` with `stats.json`, `split.json` and
a manifest (dataset version `41a308703b3f`). Nothing is stored raw.

Measured:

| Quantity | Value |
|---|---|
| Items | 48,000 (6,000 per department, 30% reserved for the tail) |
| Categories | 919 |
| Users (5 or more interactions) | 986,359 |
| Interactions | 9,369,167 (density 0.000198) |
| Time range | 1999-11-05 to 2023-09-04 |
| Split cut-offs | validation from 2021-03-23, test from 2022-03-01 |
| Interactions per split | train 7,491,445 / validation 938,691 / test 939,031 |
| Users active in more than one department | 788,225 (user IDs are shared across departments: confirmed) |
| Items with no training interaction | 5,941 (the cold-item slice) |
| Baskets with two or more items | 1,378,787 |
| Median interactions per user | 7 |

Added later the same day (`reco data validate | audit | overlap-2018 | reviews | bench-*`):

- **Schemas.** Pandera schemas for every table; `reco data validate` passes 171 of 171 checks on
  the processed files.
- **Audit and data card.** `docs/data-card.md` (aggregate counts only) and the Lab document
  `data_card`: nulls, duplicates, price outliers by Tukey fences on log price, timestamp
  anomalies, category depth, image availability.
- **Sequential-structure test.** Verdict "sequential": predicting the next item from the previous
  one gives HitRate@10 1.66%; from a random earlier item 0.99% (-40.0%, 95% CI -40.9% to -39.1%).
  The signal is recency, not direction. This is a transition-model version of the shuffle test,
  not yet the SASRec version.
- **2018 `also_buy` overlap.** 4,580 catalog items (9.5%) get an in-catalog neighbour when matched
  by parent ID. A child-ASIN probe on one department shows this is a lower bound.
- **Benchmarks.** Loaders and data cards for RetailRocket (full build) and REES46 (only a prefix
  was read locally). The Open Bandit Dataset loader belongs to the simulator stage.
- **Notebooks.** `01_build_dataset`, `02_review_text`, `03_benchmarks`, generated from the library
  source by `scripts/build_data_notebooks.py`; a test fails if they drift from the library.

Open: review text is extracted for one department only (`complete: false`; notebook 02 does the
rest in Colab) and is not loaded into Postgres yet (`reco serve load-reviews`); the full REES46
month; the Open Bandit Dataset; the model-based sequential test; `config.BENCH` points at
`data/bench` while the loaders write to `data/benchmarks` (to reconcile).

### Stage 2: Evaluation harness and baselines (2026-12-25, partly open)

Built: `reco/eval` (metrics with bootstrap intervals, slices by history length, target popularity,
cold items and department; the tuner; the runner; the leaderboard files in `artifacts/lab/`).
Metrics are unit-tested on hand-computed examples. The evaluator calls the serving `score()`.

Protocol: full-catalog ranking, seen items excluded, no sampled negatives, 10 random-search trials
per model on 15,000 validation users, then the rule in the decisions log.

Test-period results (50,000 users, fitted on train+validation):

| Model | NDCG@10 | Recall@10 | Coverage@10 |
|---|---|---|---|
| SASRec (full softmax) | 0.0127 | 0.0207 | 0.176 |
| GRU4Rec | 0.0112 | 0.0177 | 0.100 |
| Two-tower (in-batch softmax, logQ correction, text features) | 0.0104 | 0.0170 | 0.131 |
| RP3beta | 0.0081 | 0.0130 | 0.687 |
| BPR | 0.0078 | 0.0126 | 0.141 |
| Co-purchase | 0.0076 | 0.0121 | 0.339 |
| EASE (16,000 most-interacted items) | 0.0075 | 0.0119 | 0.242 |
| Trending (time-decayed popularity) | 0.0073 | 0.0132 | 0.000 |
| ItemKNN | 0.0065 | 0.0104 | 0.695 |
| Implicit ALS | 0.0062 | 0.0102 | 0.067 |
| Category popularity | 0.0055 | 0.0085 | 0.002 |
| Text-embedding neighbours (content only) | 0.0043 | 0.0070 | 0.682 |
| Most popular | 0.0040 | 0.0059 | 0.000 |
| Category affinity (content only) | 0.0031 | 0.0051 | 0.563 |
| Random | 0.0001 | 0.0002 | 1.000 |

The table is regenerated from `artifacts/eval/test/*.json`; the Lab leaderboard shows the same
rows with intervals and slices.

Findings worth keeping:

- Time-decayed popularity is level with the best personalised model on accuracy (it leads on
  validation, 0.0086 against 0.0085, and trails on test). It recommends about a dozen items to
  everyone, so coverage, not accuracy, is what separates the models here. This is stated in the
  Lab rather than hidden.
- Absolute numbers are small because the task is hard: 48,000 candidates, a strict temporal split
  and a median of 7 interactions per user.

Tracking: MLflow 3.19 is wired in (`reco/eval/tracking.py`). Every evaluation and training run
logs its parameters, metrics and result file; `reco eval sync-tracking` mirrors earlier result
files and is idempotent (11 runs recorded, 0 on the second call). Deviation: MLflow 3.19 refuses
the plain `./mlruns` file store, so the local store is SQLite (`artifacts/mlflow.db`) with
artifacts under `artifacts/mlartifacts`. Tests run with tracking off.

Deviations from "same budget for every model": ALS had 8 trials (each takes minutes), the neural
models 1 to 4 trials inside a wall-clock limit. The tuning files record the trials actually run.

Open: RecTools cross-check on ItemKNN.

### Stage 3: Storefront, API, event logging (2026-12-25, deployment open)

Built: database schema with one Alembic migration (15 tables); FastAPI gateway (session, catalog,
search, cart, wishlist, checkout, orders, recommendations, events, Lab); the serving engine
(retrievers, weighted reciprocal-rank fusion, re-rankers, exploration, fallback chain, traces);
bundles with demo pricing; 28 dataset personas; the Next.js storefront and Lab.

Verified:

- 26 integration tests pass on SQLite and on Postgres (`TEST_DATABASE_URL`); `alembic check`
  reports no drift; the catalog loads into Postgres (48,000 items, 919 categories).
- In the browser against the live API: home, department listing, search with typo correction
  ("blutooth speeker" returns Bluetooth speakers), product page, add to cart with the complement
  panel, cart with the free-shipping rail and a bundle, bundle discount applied per line, checkout
  with the demo wallet, order confirmation with a next-purchase rail, Lab overview, policies,
  leaderboard, side by side, personas.
- 49 impressions were logged during that session, each with the candidate set and scores, the
  exploration settings, the random seed and a propensity per position; outcomes (seen, click,
  add to cart, purchase, dwell) join on `request_id`.
- Engine latency is 1 to 7 ms per slate; search takes 1 to 4 ms.

Defects found by the walk-through and fixed: a popularity fallback could be presented as a
"bought together" bundle (bundles now need an item-to-item model); the Lab's policy pickers only
offered a surface's default policy; a persona button overflowed its card; a hydration warning from
browser-injected attributes on the search box.

Added on 2026-12-25 (evening), after an audit of PLAN.md section 4.1 against the code:

- Account page: "Your history" now lists what is logged for the visitor (counts by event type, the
  latest actions with the rail each came from, the latest recommendation lists and the policy that
  chose them), from the new `GET /v1/session/history`. One integration test.
- Wishlist: a second rail, "Cheaper alternatives" (surface `wishlist_cheaper`, a seventeenth
  surface): the same product type as a saved item and at least 10% below its price. Hidden when
  there is none. One unit test, one API check.
- A store icon replaces the framework's default favicon.
- End-to-end browser tests (`apps/web/e2e`, Playwright with the installed Chrome): search with a
  typo, product page, save, add to cart, cart, wishlist, checkout with the demo wallet, order,
  account history; a department listing sorted, filtered and paged; the 404 page. Each test also
  asserts that no page scrolls sideways. 6 of 6 pass (desktop and phone size). They need the API
  with a loaded catalog, so they run locally (`npm run e2e`), not in CI.
- About, Privacy and Data attribution were read through in the browser.

Deviation from section 4.1: there is no availability filter, because the dataset has no stock
information.

- Home page: "Bundle deals" (surface `home_bundles`, an eighteenth surface). The dataset has no
  list prices, so the only honest deal is the bundle discount: up to three priced bundles anchored
  on the last three products the shopper looked at, or on the six most popular products for a
  first-time visitor. The co-purchase evidence rule of the other bundle blocks applies. One unit
  test, one API test (the bundle can be added to the cart from the home page). Seen in the
  browser: Nintendo Switch with a memory card and a game at 8% off; a first-time visitor gets, for
  example, a pressure cooker with its silicone lid.
- Keyboard and motion tests (`apps/web/e2e/keyboard.spec.ts`): the skip link is the first stop and
  visible; search, results and a product page are reached with Tab and Enter; every stop on the
  way shows the focus ring; reduced motion leaves no transition or animation longer than 1 ms.
  The test found a defect, now fixed: closing the "Added to cart" sheet with Escape lost the
  keyboard focus (the button is disabled while the request runs); the sheet now hands the focus
  back to the button that opened it.
- The new bundle rail made the home page scroll sideways by 13 px (a visually hidden label inside
  a tile escaping the rail's scroll box); every scroll box is now a containing block. The browser
  tests assert no sideways scroll on each page they visit, at both sizes.

Browser tests now: 8 pass (5 at desktop size, 3 at phone size; the 2 keyboard tests do not apply
to a phone).

With this, every page of section 4.1 exists with the contents listed there, except the
availability filter (deviation above). Not verified: a screen reader pass, colour contrast
measured by a tool, a real touch device.

Open: Lighthouse and contrast gates; deployment (needs your accounts).

### Stage 4: Classical zoo and the policy pipeline (2026-12-25, partly open)

Built: co-purchase, ItemKNN, RP3beta, EASE, implicit ALS with a fold-in that matches the library's
own solver (unit-tested against `recalculate_user`), category affinity for cold items; the policy
registry (`configs/policies.yaml`) and 16 surfaces; tuned parameters in `configs/models/`.

Added later the same day:

- **Text-embedding neighbours.** 48,000 x 384 vectors from a sentence-transformers model in 98 s
  on the laptop GPU (`reco train embed-text`); served as `text_emb`, a history-pooled cosine
  retriever with a recency decay. Test NDCG@10 0.0043, coverage 0.682.
- **Exporters.** `reco serve export-topk` writes item-to-item top-K tables (served as
  `<name>_i2i`); `reco serve export-faiss` writes a flat and an HNSW index per embedding model and
  measures HNSW recall against exact search and the time per query. Unit-tested; not yet run for
  the neural models, which are still training.
- **Model cards.** `reco eval cards` builds one card per model (what it is, how it was tuned, its
  rows, what it is bad at, how it is served) as the Lab document `model_cards`. Checked in the
  browser.

Open: BPR, Mult-VAE and LightGCN final rows (training), image-embedding neighbours, FAISS export
of the trained models.

### Stage 5: Neural models, ranker, re-rankers (2026-12-25, partly open)

Built:

- **Training code** (`reco/train/`, torch imported lazily; serving never imports it): SASRec with
  three losses (full softmax, sampled softmax, gBCE), GRU4Rec, two-tower with logQ correction,
  BPR, LightGCN, Mult-VAE. Every model is exported to ONNX or NumPy arrays and the exported model
  is the one that is scored. Parity between torch and the exported model is unit-tested
  (at most 1e-6 difference in the notebook self-test).
- **Two-tower** is trained and scored: test NDCG@10 0.0104, Recall@10 0.0170, the best single
  model so far.
- **Learned ranker** (`reco/rank/`): LightGBM lambdarank over the union of the retrievers'
  candidates. Leak-free by construction: retrievers fitted on the training period only
  (`artifacts/models_train/`), item statistics cut at the end of training, labels from the
  validation period; the test period uses the train+validation retrievers with statistics cut at
  the end of validation. Per-item feature contributions are shown in the Lab inspector. A test
  asserts that the engine's ranked pool equals the offline `score()`.
  Smoke run on 20,000 users with the classical retrievers only: NDCG@10 0.0144 on 3,000 held-out
  users, against 0.0095 for the best single source on the same users. Those users are disjoint
  from the fitting users but not later in time, so this number is not comparable with the
  leaderboard. The full run waits for the neural retrievers.
- **Re-rankers**: MMR, DPP, calibration, an exposure cap and business rules, each a policy in
  `configs/policies.yaml`. Checked live for three personas: MMR and DPP raise the number of
  categories and brands in the slate.
- **Cold-start evaluation** (`reco eval cold-start`): new users with 0, 1, 2, 3 and 5 interactions
  against fixed targets, and new items ranked among cold items only. Unit-tested; the full run
  waits for the neural models.
- **Whole-policy evaluation** (`reco eval ablation`): scores what the engine actually serves
  (retrievers, fusion, ranker, re-rankers, with and without exploration) on the same harness.
  Unit-tested; the full run waits for the ranker.
- **Notebooks** `04_content_embeddings` and `05_train_neural_models`: the library modules are
  written into the notebook as files, so the Colab run and the local run execute the same code.
  Both pass their self-test locally (10 s and 11 s). Not yet run in Colab.

Defect found and fixed: the brand cap of the business-rules policy was undone by the exploration
layer, which samples from the whole candidate pool. Business rules are now a filter on the pool,
so exploration can only choose among items that satisfy them (12 brands in 12 items when checked
live).

- **Sequence models, first results.** SASRec with full softmax is the best single model so far
  (test NDCG@10 0.0127, Recall@10 0.0207), then GRU4Rec (0.0112) and the two-tower (0.0104). Each
  had one trial inside a 90-minute limit, so these are lower bounds for tuned models.
- **Complement model** (`reco/models/complement.py`, `reco eval complements`). Three signals,
  other product types only: same-day PMI, whole-history PMI, and a basket-pair embedding (SVD of
  the shifted positive PMI matrix, the closed form of item2vec). Tuned on validation baskets,
  refitted on train+validation, test baskets scored once.
  Task: a shopper's last basket in the period with one item removed; the model sees the rest.
  20,000 test baskets; in 80.7% the removed item is another product type than the rest.

  | Model (complement cases, other product types only) | Hit@10 | 95% interval |
  |---|---|---|
  | Complement | 0.0232 | 0.0206 to 0.0253 |
  | RP3beta | 0.0224 | 0.0201 to 0.0244 |
  | Two-tower | 0.0224 | 0.0203 to 0.0246 |
  | Co-purchase | 0.0216 | 0.0192 to 0.0237 |
  | Trending | 0.0114 | 0.0098 to 0.0130 |
  | Most popular | 0.0063 | 0.0051 to 0.0075 |

  The complement model leads on validation and on test, but its lead over RP3beta is inside the
  interval: the two are not separated. Two findings are stated in the Lab page. Same-day baskets
  alone were not enough (the first version, without whole histories, scored 0.0208 on validation
  against 0.0237 for co-purchase); and the tuned setting puts 99% of the weight on attested pairs,
  so the embedding adds coverage (95% of carts answered against 83% for co-purchase), not accuracy.
- **Bundles.** Add-ons are distinct product types and together cost at most 1.5 times the anchor
  (`pick_addons`, shared by the store and the evaluation). "Bought together" evidence always comes
  from the co-purchase model. Measured on the same test baskets: a bundle can be offered for 94%
  of anchors and contains an item really bought in that basket in 0.85% of cases (1.18% without
  the price ceiling: the ceiling is a merchandising rule and costs hits).
- **Substitutes.** "Similar items" now puts the anchor's own product type first (surface scope
  `substitute`). Found in the browser: a console's similar rail was filled with its accessories,
  because the neighbours of an item are mostly bought with it, not instead of it.

Checked in the browser after restarting the API: the complements Lab page; a product page (bundle
of console, game and memory card; six other consoles lead the similar rail); the cart (bundle
card and "Complete your cart"); no console errors (a duplicate React key on the product page was
found and fixed).

Limits: (user, item) pairs are unique in the data, so repeat purchases cannot be seen and the
buy-it-again baseline of PLAN 7.5 cannot be measured. "Product type" is the dataset's leaf
category, which is noisy (a grip case filed under another console family counts as another type).
The external check against hand-labelled bundle sets (Sun et al.) has not been run.

Open: final rows for Mult-VAE, LightGCN and the two other SASRec losses (training now); GRU4Rec
check against the official implementation; the full ranker run and its policy; the multi-task
ranker; image embeddings.

### Stage 6: Simulator, off-policy evaluation, bandits (2026-12-25, partly open)

Everything in this stage is measured on simulated shoppers unless it says otherwise, and is
labelled so in code and in the Lab.

Built:

- **Simulator** (`reco/sim/`). Item factors, quality, prices and categories are fitted from the
  real data; 60,000 real histories become shoppers. Assumed, and listed as assumptions in the Lab
  document: how attention falls with position (position-based, cascade and single-choice
  variants), price sensitivity, patience, boredom with repeated categories. Nine variants serve
  as misspecification checks. About 41,000 requests per second. Events are written in the
  production schema with `is_simulated = true`.
- **Off-policy estimators** (`reco/ope/`): replay, IPS, clipped IPS, SNIPS, direct method, doubly
  robust, Switch-DR, MIPS, slate IPS, independent IPS, position-based IPS, reward-interaction IPS,
  Cascade-DR. Each is tested against exact truth in the simulator: unbiased where theory says so,
  biased where theory says so, and the 95% interval covers the truth in 90 to 99% of 300 logs.
- **Bandits** (`reco/bandits/`): B1 item arms, B2 and B3 linear contextual, B4 policy selection
  (with a discounted variant for regime change), B5 bundle discount level.
- **Open Bandit Dataset** (real data): loader, data card, and the replay experiment on the public
  10,000-row sample of each campaign.
- `reco sim`, `reco ope`, `reco bandits` commands; Lab documents `simulator`, `ope`, `bandits`.
- **Simulator playground** (`/lab/simulator`, `reco/sim/playground.py`,
  `POST /v1/lab/simulator/run`). Pick up to four policies (three built-in baselines and every
  retriever model the store serves), a behaviour variant, a request count and a seed. All
  policies see the same shoppers, pools and random numbers. The page draws cumulative expected
  clicks and cumulative regret against a ranking by the simulator's true attraction (a reference
  no real policy can reach), and a table with intervals. The world is loaded from the cached file;
  a request never fits one. One run at a time (429 otherwise).

Measured (simulated; from the Lab documents):

- Slates of 5 from pools of 20, true value 0.2969, uncorrected log mean 0.2054. Independent and
  position-based IPS recover it (0.2973, RMSE 0.0032); whole-slate IPS is unbiased but noisy
  (RMSE 0.0174); the direct method's interval covers the truth 7% of the time.
- When the assumption breaks the estimators fail as expected: under single-choice behaviour the
  position-based estimators are off by about +9%; without common support whole-slate IPS is off
  by -96%.
- **Under the store's own exploration settings (12 items from a pool of 60) the effective sample
  size of whole-slate IPS is 1 in 20,000.** Comparing two different rankers from serving logs by
  whole-slate weighting is not possible. Decision: rankers are compared with the position-marginal
  estimators (stating their independence assumption), with interleaving, and by randomising
  between whole policies (bandit B4), never by whole-slate weights.
- Policy-selection bandit, 6 arms, 30,000 requests: Thompson sampling regret 220, Exp3 258, an
  even split 576; 74% of traffic reaches the best arm (ceiling 75% with the 5% floor).
- Open Bandit Dataset (real): 38 to 69 clicks per sample log. IPS and DR intervals cover the
  realised value in all three campaigns. Too few clicks to rank policies; said so in the Lab.

Verified: 96 unit tests pass (run again after the hand-over), lint clean, the core modules import
neither torch nor gymnasium.

Deviations and limits:

- The simulator samples slates with a vectorised copy of the exploration sampler, because the
  sampler handles one request at a time. A test holds the copy equal to the sampler to 1e-12.
- The world is fitted on all periods (as PLAN 8.4 says), and the ALS policy is a factor model like
  the simulator itself, so its simulated value flatters it.
- The funnel rates come from the REES46 prefix read locally (another shop); the bundle demand curve
  in B5 is invented, so its dollar figures say nothing about real shoppers.
- The full Open Bandit Dataset (413 MB by `Content-Length`) was not downloaded; its licence is not
  stated on the data page (unverified).

Checked in the browser: the three Lab documents (charts, tables, "Simulated data" badges, no
console errors) and a playground run (popular, category, EASE, RP3beta; 3,000 requests; base
variant). In that run the category baseline earned 0.374 expected clicks per slate of 5, RP3beta
0.293, EASE 0.292, popular 0.215, the reference 0.488. The category baseline beats the two
item-item models here, the reverse of the order on real held-out data (Stage 2 and Stage 4).
The cause has not been investigated; the simulator's assumed taste model is the likely one, so
this says something about the simulator and nothing about the models.

**The policy-selection bandit is live** (`configs/bandits.yaml`, `reco/bandits/config.py`,
`apps/api/recoapi/services/bandit.py`). The shipped selector owns the home feed with five arms
(hybrid, hybrid + MMR, hybrid + calibration, RP3beta alone, most popular as the weak arm),
Thompson sampling, a 5% floor per arm, a half-life of 2,000 observations, and a click on the rail
within 30 minutes as the reward. Precedence on a surface: an explicit Lab choice, then a running
experiment, then the bandit, then the default; crawlers and internal requests get no draw. The
arm and the probability it was drawn with go into the impression. There is no separate job: a
serving process counts the impressions whose window has closed at most every 30 seconds, in its
own transaction with the arm rows locked, so nothing is counted twice. The shipped A/A test moved
from the home feed to the trending rail to make room.

Verified: 16 unit and 7 integration tests (the draw and its logged probability; rewards counted
once and moving the probabilities to 95% / 5% when only one arm is ever clicked; the attribution
window; forgetting; precedence; a failed settlement does not fail the request; the live Lab
section), also against the local Postgres. On the running API fourteen requests with a browser
user agent were served by all five arms, the draws and propensities are in `events_impression`,
and `bandit_state` holds five rows. Those fourteen requests were mine, not visitors', and will be
counted as unclicked impressions in the local database.

Limits: the state is learned per request, not per visitor, so one visitor can see different
policies on two visits; with several serving processes each re-reads the state every 30 seconds,
so a new observation reaches the others with that delay; the reward of an impression is fixed
when its window closes, a later purchase is not added. Whether the home feed, these arms, the
floor and the half-life are the right choices is listed under "Needs the user".

Open: the multi-task ranker (an agent is building it).

### Stage 8: MLOps, the parts that need no new container (2026-12-25, partly open)

Built by an agent, then run and checked by me: `reco/ops/` (promotion gate, rollout rules,
monitors, drift, load-test runner), `configs/gate.yaml`, `configs/rollout.yaml`,
`configs/monitors.yaml`, the gateway services `rollout.py` and `monitors.py`, one migration (the
table `events_shadow`), `infra/observability/` (Prometheus config, 29 alert rules, a Grafana
dashboard), `loadtest/`, and `docs/mlops.md`. Commands: `reco ops gate | gate-report | promote |
drift | loadtest`. Lab pages: Recommender monitors, Promotion gate, Drift, Load test.

Request-path precedence is now: explicit policy, running experiment, bandit, canary, surface
default. A shadow copies only requests served by the plain default and is never shown to anyone.

Verified by me (2026-12-25 evening):

- 96 tests of this stage pass (79 unit, 17 integration); the whole suite without the two unfinished
  agents' files: 840 passed; all 81 integration tests pass on Postgres as well.
- The migration is applied to the dev database; after an API restart a product-page request wrote
  a shadow row (challenger `rp3beta` against `similar`, overlap at k 0.78 over the first 5 rows).
- `/metrics` carries the monitor series from the first scrape (I added `monitors.attach` to the API
  start-up and the shadow worker's shutdown to its exit).
- The four Lab pages render in the browser with no console errors.

Measured by the agent, not repeated by me:

| What | Result |
|---|---|
| Gate over the 16 models with a test row | 1 pass (`rp3beta`), 14 fail, 1 incomplete. Eleven fail on coverage alone, which says more about the shipped thresholds than about the models (owner decision 18) |
| `rp3beta` measured for serving | p95 8.0 ms, p50 4.1 ms over 300 slates of 20; 366 MB resident with the catalog |
| Drift, train against test | Item popularity PSI 0.41, history length PSI 0.74, department TV 0.14, top category TV 0.17: all "shift", as a temporal split must show; price stable (PSI 0.01); text embeddings moderate (domain-classifier AUC 0.65) |
| Drift detector on simulated samples | No shift: 0 alarms in 200 pairs. Planted shift 0.6: 50 of 50 detected; 0.2: 6 of 50; 0.1: none |
| Load test, 8 requests per second for 30 s, while a model was training | 238 requests, 0 errors, p50 14.6 ms, p95 42.2 ms, p99 193 ms. Measured against the API as it was before this stage's code was loaded |

Deviations and limits: canary and shadow state lives in one process (a restart forgets a rollback);
the rollout file is read at start, there are no registry aliases; canary rollback was tested only
with injected failing and slow policies; two monitors are missing (dead image links, memory per
policy); `process_resident_memory_bytes` does not exist on Windows, so the memory alert cannot fire
there; literature references in `docs/mlops.md` are cited from memory and marked so.

Unverified: Prometheus and Grafana were never started (no disk space for the images), so nothing
confirms the rules load or the dashboard opens; the Locust file has never been run.

Open: Kafka path, Parquet lake, dbt, Feast, Dagster, MLflow registry server, OpenTelemetry, the
scheduled refresh job. All wait for disk space or a live deployment.

### Stage 9: Experimentation platform (2026-12-25)

Built (`reco/experiments/`, `configs/experiments.yaml`, `docs/experiments.md`, API service and
router, `reco experiments` commands):

- **Assignment and exposure.** A visitor is hashed into a variant (salted, so a restart can
  re-randomise); the exposure is logged the first time the visitor is actually served. An explicit
  policy choice in the Lab always wins over an experiment, a holdout share can be kept out, and
  one experiment runs per surface.
- **Analysis.** Two-sample test on per-visitor metrics, delta-method variance for ratio metrics,
  CUPED, a sample-ratio check, and an always-valid (mixture sequential) p-value and interval.
- **Team-draft interleaving** of two policies into one list, with click credit and a sign test.
- **Position-bias intervention.** On a share of rail impressions two adjacent items trade places;
  the examination curve is estimated from those swaps. The scheme is the pair swap of Wang et al.
  (WSDM 2018); PLAN.md names Joachims et al. (2017), which swaps against a landmark rank. The
  document says which one is implemented.
- Lab document `experiments` (four demonstrations on simulated traffic plus a live section) and
  two read-only endpoints, `GET /v1/lab/experiments` and `/v1/lab/experiments/{id}`.

Measured (simulated traffic with known truth, seed 20261225):

| Demonstration | Result |
|---|---|
| A/A, 4,000 experiments of 2,000 visitors per arm | False-positive rate 4.9% (two-sample), 5.2% (CUPED), 5.2% (delta-method CTR); 11.9% when impressions are wrongly treated as independent |
| Power at 2,000 per arm, 20% lift | 0.73 two-sample, 0.83 CUPED |
| CUPED variance ratio at correlation 0.45 | 0.772 measured, 0.797 predicted (1 - rho squared) |
| Peeking, 100 looks | Naive stop-at-first-significant 38.3% false positives; always-valid 1.8%; one final look 5.1% |
| Price of the always-valid test under a real effect | Power 69% against 91% for the fixed-horizon test at the same size |
| Interleaving against A/B, true lift 14.2% | 80% power at 758 visitors against 4,471 (5.9 times fewer; 2.3 to 8.9 across simulated worlds) |
| Sample-ratio check | A 52 / 48 split is flagged 98.7% of the time at 20,000 visitors; false alarms under 0.1% |
| Examination curve from swaps, 1,000,000 impressions | Largest error 0.018 (0.137 if read from raw click rates) |

Verified: 77 tests of the stage and the full suite (`-m "not train"`) pass, also the integration
tests against the local Postgres; the Lab page renders (tiles, charts, tables, "Simulated data"
badge, live section, no console errors); the live endpoint counted the first exposure after the
API restart.

What consumers of the impression log must know: a swapped impression keeps each item's propensity
from the position it was drawn at (`drawn_position`), and an interleaved impression carries no
propensities. Off-policy code reading real logs must undo the swap or drop those rows (about 5%).
Nothing reads real logs for off-policy estimates yet.

Deviations and limits: the database row of an experiment mirrors the main fields only, the YAML
is the full definition (no migration was added); the live always-valid p-value is a single look,
since past looks are not stored (valid, conservative); CUPED for ratio metrics is not implemented;
the general-variance form of the sequential test and its mixing-scale rule were validated by
simulation only. Unverified: the sample-ratio threshold (0.0005, from one article), and dropping
ties in the sign test (common practice, not stated in the papers read).

### Stage 10: LLM layer (2026-12-25, partly open)

Built (`reco/llm/`, `configs/llm.yaml`, `docs/llm.md`): one provider interface with 15 providers,
every one named in the keys file. A provider without a key reports "not configured". Three modes:
`off` (no call is ever made), `light` (explanations and bundle names, off the request path, cached,
with a template fallback) and `full` (adds a shopping assistant with a bounded tool loop and an
LLM re-ranker). Per-day and per-request budgets, a persistent cache, and defences against
instructions hidden in product text (answers are validated; a re-ranking must be a permutation of
the candidates it was given).

Verified: 307 unit tests, including the injection cases. Live calls succeeded for three providers;
one returned a rate limit, one a payment error, one local runtime was not running, nine have no
key. Keys are read at run time only and never logged; a test asserts that no key value appears in
logs, errors or API responses.

Measured: the LLM re-ranker did not beat the pipeline. On 95 validation users whose top 20 held a
target, NDCG@10 was 0.239 without it, 0.231 with it, and 0.188 when the candidates were shuffled
first, so the model mostly follows the order it is shown. It stays a Lab feature, off by default.

Checked in the browser: the mode switch in the Lab (server default, off, light, full); in full
mode the shopping assistant answered a request with five real products through one
`search_products` tool call; the inspector shows the explanation of a recommended item above its
pipeline trace. No console errors.

Fixed after the browser check: the assistant's replies now render bullet lists, numbered lists
and bold (as React text nodes, never as HTML). A hydration error on the assistant page led to a
general fix in `apps/web/src/lib/api/hooks.ts`: the page shell could answer a shared query
(session, cart, Lab state) before a later page segment hydrated, so that segment rendered
something other than the server's skeleton. Every query now reads as pending during the
hydrating render. Checked by hard-loading the assistant, account, Lab, home, product and cart
pages: no hydration error.

Open: the optional persona simulator (not built); the owner decisions in "Needs the user"
items 13 and 14.

### Stage 12: Polish and launch (started 2026-12-25)

Written so far: `docs/architecture.md` (the shape of the system, a request step by step, a
component map of the library, the API and the web app, the rules the code holds to and where each
is enforced, the main decisions with their reasons, what runs where, what is not built). Checked
against the code when written: module and route lists, table names, exploration settings, ranker
features, re-ranker and preset names, what the API actually uses (Valkey is started but unused).
Not re-verified line by line: the one-sentence summaries of each package. The parts still in
progress are marked. Open: the README in its final form (it needs the final result tables), model cards as
documents, the demo video, the accessibility and performance pass, the clean-clone run.

Phone-width pass (2026-12-25 evening). Method: each page loaded in a same-origin frame 390 px
wide inside the running site (Chrome would not resize its window), measuring the document's
scroll width against its visible width; 28 pages at 390 px, then nine at 340 px (a 320 px
viewport, the smallest phones). Found and fixed, all verified at zero sideways scroll afterwards:

| Page | Sideways scroll before | Cause | Fix |
|---|---|---|---|
| Product page | 80 px | A grid with no column below `lg` grows to its content | One explicit `minmax(0, 1fr)` column, `min-w-0` on both halves |
| `/lab/llm` | 409 px | Same grid cause in the Lab layout, plus a visually hidden header label escaping the table's scroll box | Explicit column in the Lab layout; table scroll boxes are now the containing block (also leaderboard, compare, document tables, chart data tables) |
| `/lab/assistant` | 38 px | Starter prompts could not wrap | They wrap now |
| `/lab` | 48 px | The heading's longest word was wider than the screen | Smaller heading on phones, long words may break |
| Every page at 320 px | 17 px | Header icon row too wide | The Lab switch shows its icon only below 360 px (it keeps its accessible name) |

Also checked by hand in the browser the same evening: search, a department listing, wishlist,
compare, checkout with the demo wallet through to the order page, and the light theme on the home
page, a product page and a Lab document. Not done: a real phone or a touch device, Lighthouse, an
automated visual-regression run, a screen reader pass.
