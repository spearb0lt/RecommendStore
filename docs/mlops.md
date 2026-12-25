# MLOps: what runs inside the application

Stage 8 of `PLAN.md` asks for a full local MLOps stack. This document covers the part of it that was
built: the pieces that run inside the Python library and the API, with no new container and no new
dependency. The last section lists what was not built and why. Every number below was measured on
2026-12-25 on the development laptop; the conditions are stated next to each.

| Part | Built | Not built |
|---|---|---|
| Promotion gate | Rules over stored evaluation rows, a CLI with exit codes, a Lab page | As a Dagster asset |
| Champion / challenger | Shadow and canary in the gateway, automatic rollback, a printed promotion edit | MLflow registry aliases, reload without restart |
| Monitors | The monitors of plan section 12.3 as seventeen readings with states and Prometheus gauges, a Lab page | Nothing; the image-link check is run by hand (`reco ops check-images`), not on a schedule |
| Dashboards and alerts | Prometheus config, alert rules, a Grafana dashboard, a Compose profile | Never started. OpenTelemetry not at all |
| Drift | PSI, Kolmogorov-Smirnov, total variation with chi-square, embedding drift; a Lab page | Evidently (the interface it would plug into exists) |
| Load test | A runner on threads and httpx, a results page, a Locust file | The Locust file was never run |

Commands are written as `reco ops ...`. The same commands run as `python -m reco.ops ...`, which is
the form to use for anything long-running (`uv run --no-sync python -m reco.ops ...`, see `CLAUDE.md`).

**Before the API is restarted with this code**, apply the migration (`reco migrate`, or
`alembic -c apps/api/alembic.ini upgrade head`): it creates the table `events_shadow`. Without the
table the shipped shadow loses every request it copies (one warning in the log each) and the monitors
report that they could not be computed. Serving itself is not affected.

## 1. Promotion gate

**What it is.** A pure function over two or three stored test rows (`artifacts/eval/test/<model>.json`)
that answers: may this model become a challenger? It retrains nothing and re-scores nothing.

**Rules** (`configs/gate.yaml`; `PLAN.md` 12.1 step 5):

| Rule | Passes when |
|---|---|
| Accuracy | NDCG@10 of the candidate is at least `(1 + min_relative_lift)` times the baseline's (`popular`, margin 0.10). When the row carries a bootstrap interval, the **lower bound** of the candidate's interval is compared, and the verdict says so; otherwise the point value is compared, and the verdict says that. |
| Coverage | coverage@10 of the candidate is at least `(1 - max_relative_drop)` times the champion's (0.20). |
| Latency, offline | Evaluation wall time divided by users scored is at most `max_eval_ms_per_user` (5 ms). |
| Latency, serving | p95 engine time for a 20-item slate is at most 150 ms (`PLAN.md` 10.5). |
| Memory, disk | The saved model directory is at most 200 MB. |
| Memory, resident | The resident size of a serving process is at most 450 MB (`PLAN.md` 10.5). |

**Three states.** A rule is `pass`, `fail` or `not checked`. The stored evaluation rows record neither
serving latency nor resident memory, so those two rules are `not checked` until the model has been timed
(`--measure`). `not checked` is never counted as a pass: the verdict is then `incomplete`, and the
command exits with a code of its own.

| Verdict | Meaning | Exit code |
|---|---|---|
| pass | Every rule passed | 0 |
| fail | At least one rule failed | 1 |
| incomplete | Nothing failed, at least one rule was not checked | 2 (0 with `--allow-unchecked`) |

**The champion.** A pipeline policy has no test row of its own, so "the champion's coverage" is read from
the first-listed retriever of the default policy of a surface (`champion.surface`, shipped as
`home_for_you`, which resolves to `rp3beta`). `champion.model` names a model outright instead.

**Limits, stated plainly.**

- The offline latency rule uses the row's `seconds`, the wall time of the whole evaluation including the
  bootstrap. It is an upper bound on batched scoring per user, and a noisy one.
- `--measure` times one model behind the exploration layer in the real serving engine, with no HTTP and no
  database, and reads the resident size of that process: the catalog and one model. The plan's 450 MB budget
  is for a serving process with the whole default policy set, which this does not measure.
- The gate judges one model. A policy that merges several retrievers is gated model by model
  (`reco ops promote` does this), which is stricter than judging the merged slate and cannot credit a
  baseline that is there for breadth.
- The thresholds are first defaults, not tuned values.

**Measured** (dataset rows of 2026-12-25, champion `rp3beta` with coverage@10 0.6868, baseline `popular`
with NDCG@10 0.00401, so the accuracy bar is 0.00442):

- `reco ops gate-report`: 16 models, 1 pass, 14 fail, 1 incomplete. `rp3beta` passes (it was the one model
  timed with `--measure`). `itemknn` is incomplete: it passes accuracy (lower bound 0.00608) and coverage
  (0.6955) and has no serving measurement. Eleven fail on coverage against `rp3beta`, among them `sasrec`
  (0.1762 against a bar of 0.5494) and `multvae` (0.2110, and 232.0 MB on disk against 200 MB). Four fail
  on accuracy: `category_affinity`, `text_emb`, `random` and the baseline itself, which cannot beat itself
  by 10%.
- `reco ops gate --model rp3beta --measure`: p95 8.0 ms and p50 4.1 ms over 300 slates of 20 items, resident
  366.2 MB, on a laptop that was also training a model. Verdict pass, exit 0.
- `reco ops gate --model sasrec`: fail, exit 1. `reco ops gate --model itemknn`: incomplete, exit 2.

The coverage rule is what decides almost everything here. That is a property of the choice of champion
(an item-graph model with very wide coverage) and of the 20% threshold, both of which are the owner's to
set.

**Files.** `reco/ops/gate.py` (rules), `reco/ops/measure.py` (serving measurement, stored under
`artifacts/ops/gate/`), `configs/gate.yaml`, `reco/ops/cli.py`, `tests/unit/test_ops_gate.py`.
Lab page: `gate` (`artifacts/lab/gate.json`).

```bash
reco ops gate --model sasrec                 # one model against the configured champion
reco ops gate --model rp3beta --measure      # time it in the serving engine first
reco ops gate --model als --against itemknn  # name the champion; `--against none` skips the coverage rule
reco ops gate-report                         # every model with a test row; writes the Lab page
```

## 2. Champion, challenger, shadow, canary

**What it is.** The champion of a surface is its default policy in `configs/policies.yaml`.
`configs/rollout.yaml` names one challenger per surface and a mode.

**Where it sits in a request.** `recs.serve()` decides the policy in this order: an explicit policy (a Lab
override), a running experiment, the policy-selection bandit, a canary, the surface default. A rollout only
sees requests none of the earlier steps claimed, so it cannot disturb an experiment's assignment or the
bandit's propensities. Crawlers, internal requests and unlogged requests take no part. Department
listings (`serve_listing`) and bundle surfaces are out of scope.

**Shadow.** After the live slate is built and the impression logged, a copy of the request is offered to a
bounded queue (`shadow.queue_size`, 256). One daemon thread takes jobs off it, asks the engine for the
challenger's slate for the same context, and writes it to the table `events_shadow` with the id of the live
impression, the overlap@k with what was shown, the engine time, whether the fallback was used, and the
error class if it raised. Nothing a shadow produces is shown, and it never enters `events_impression`, so
it cannot leak into click-through rates or off-policy estimates. The LLM layer is forced off for shadow
slates.

Why a queue and a thread rather than FastAPI's `BackgroundTasks`: a background task runs in the same
request cycle after the response is sent, has no bound on how many pile up, and would have to be threaded
through every call site of `serve()`. The queue is bounded, a full queue drops the request and counts it
(`reco_shadow_requests_total{outcome="dropped"}`, monitor `shadow_drop_rate`), one worker caps the CPU a
shadow can take, and the worker uses its own database session. The cost that remains: the offer is one
`put_nowait`, and the worker competes with request threads for the interpreter lock, so a shadow is not
free under load. `sample` lowers the share of requests copied.

**Canary.** A visitor is in the canary when `bucket(visitor, surface, salt) < share * 10000`, the same
salted hash the experiments use, so the assignment is sticky and changing `salt` re-draws it. `share` is at
most 0.5. Every impression a running canary decides is tagged in `context_snapshot.rollout` with
`{surface, mode, arm, challenger, share, outcome}`, for both arms, so the two sides can be compared from
the log. If the challenger raises, the champion serves that request and the outcome is `failed`; if the
challenger's fallback had to serve, the outcome is `degraded`.

**Automatic rollback.** Each canary keeps a rolling window of its last `window` challenger requests in the
process. Once `min_requests` are in it, an error rate above `max_error_rate` (exceptions, failed and
degraded requests) or a p95 engine time above `max_p95_ms` trips it. A tripped canary serves the champion
to everyone until the process restarts or `rollout.reset(state)` is called; it logs a warning, sets
`reco_canary_state` to 2, increments `reco_canary_rollbacks_total`, and shows in the Lab. The percentile is
nearest-rank.

**Promotion.** `reco ops promote --surface S` gates every model of the challenger policy against the
champion of that surface and prints the edit of `configs/policies.yaml` and `configs/rollout.yaml` that
would promote it. It never applies the edit. Exit codes are the gate's.

**Shipped state.** One shadow and no canary: `pdp_similar` shadows `rp3beta` against the champion `similar`
(ItemKNN merged with RP3beta), and a canary of `rp3beta` on `home_because_viewed` is defined with
`mode: "off"`. Which surface shadows what is the owner's choice. `reco ops promote --surface pdp_similar`
on 2026-12-25: coverage is compared with `itemknn` (0.6868 against a bar of 0.5564), gate pass, exit 0.

**Limits.**

- State is per process. Two API workers would each keep their own canary window and their own shadow queue,
  and a restart forgets a rollback. The counter `reco_canary_rollbacks_total` also resets with the process.
- There is no HTTP endpoint to reset a canary, because the API has no authenticated admin surface. Restart,
  or call `recoapi.services.rollout.reset(state)` from code.
- `configs/rollout.yaml` is read once at start. The plan's "reload signal" and registry aliases do not exist.
- A rollout definition that does not validate is dropped with a warning and serving carries on without it.
  YAML reads a bare `off` as `false`; the loader accepts that as off.
- The rollback has been exercised with an injected failing policy and an injected slow one in tests, never
  with real traffic.

**Files.** `reco/ops/rollout.py` (definitions, assignment, the health window, the promotion edit),
`apps/api/recoapi/services/rollout.py` (the request path, the shadow worker, status),
`apps/api/recoapi/models.py` (`ShadowEvent`), the migration
`apps/api/migrations/versions/20261225_4d21092defe8_events_shadow.py`, `configs/rollout.yaml`,
`tests/unit/test_ops_rollout.py`, `tests/integration/test_rollout_api.py`.

## 3. Recommender monitors

**What it is.** The monitors of `PLAN.md` 12.3, computed from the event log by one function and shown in
three places: the Lab page `monitors`, three tiles on the `health` page, and Prometheus gauges on
`/metrics`. Each reading has one of three states: `ok`, `alarm`, `no data`. `no data` is a state of its
own, exported as -1, and never fires an alert: with a handful of visitors almost every monitor says
`no data`, and that is the correct reading.

| Monitor | Per | Value | Alarm when (`configs/monitors.yaml`) |
|---|---|---|---|
| `latency_p95_ms` | policy | 95th percentile of the logged engine time | above `max_latency_p95_ms` |
| `fallback_rate` | policy | impressions topped up by the fallback policy / impressions | above `max_fallback_rate` |
| `ctr`, `atc_rate` | policy and surface | impressions with a click (an add to cart) / impressions | relative drop against the previous window above `max_ctr_drop` (`max_atc_drop`) |
| `coverage` | policy | distinct items served / catalog size | below `min_coverage` |
| `popularity_percentile` | policy | mean popularity percentile of served items, from training-period counts | above `max_popularity_percentile` |
| `cold_item_share` | store | served slots holding an item with fewer than 5 training interactions / slots | at or below `min_cold_item_share` |
| `min_propensity` | policy and surface | smallest logged propensity of a sampled slot | below `min_propensity` |
| `ess_ratio` | policy and surface | Kish effective sample size of `1 / propensity` at position 0, over impressions | below `min_ess_ratio` |
| `srm_p_value` | running experiment | chi-square p of exposure counts against the configured split | the experiments module calls it a mismatch |
| `shadow_error_rate` | shadowed surface | shadow rows that raised, or were served by a policy other than the challenger / shadow rows | above `max_shadow_error_rate` |
| `shadow_drop_rate` | process | shadow requests dropped at a full queue / offered | above `max_shadow_drop_rate` |
| `canary_rolled_back` | canary | 1 if it has tripped in this process | 1 |
| `drift_features_in_alarm` | stored report | features at the shift level, training against test | above 0 |
| `process_resident_mb` | process | resident memory of the API process when the monitors are computed | above `max_resident_mb` |
| `policy_model_mb` | policy | MB of array data in the policy's models that are in memory | above `max_resident_mb` |
| `dead_image_share` | stored check | dead / answered image links in a seeded sample of the catalog | above `max_dead_image_share` |

`popular`, `trending` and `category_popular` serve the head by design and are exempt from the coverage and
popularity monitors (`head_exempt`).

**Formulas.**

- Effective sample size (Kish): `ESS = (sum w)^2 / sum w^2`. It is `n` for equal weights and tends to 1
  when one weight dominates. Source: L. Kish, *Survey Sampling*, 1965 (cited from memory, not re-read).
- The weights are `w = 1 / p` with `p` the logged propensity at position 0: the importance weights of a
  uniform-random target policy. Under the shipped exploration, `p(rank) = (1 - eps) * softmax(-rank / T) +
  eps / K`, the ratio `ESS / n` is small by construction: about 0.024 on rails (`T` 1.2, `eps` 0.02, pool
  60) and 0.010 on listings (`T` 0.5, `eps` 0.01, pool 200), and the smallest possible propensity is
  `eps / K`, 0.00033 and 0.00005. The alarm thresholds (0.005 and 0.00002) sit below what the weakest
  exploration the loader accepts (`eps` 0.005) would give, so an alarm means the logged propensities are
  smaller than any allowed setting explains. `tests/unit/test_ops_monitors.py` recomputes these values from
  the sampler.
- Sample-ratio mismatch: the chi-square goodness-of-fit test in `reco/experiments/stats.py`
  (`docs/experiments.md`), reused unchanged, including its rule not to test while an expected count is
  below 5.
- Popularity percentile: the rank of an item's training-period interaction count among all items, scaled
  to [0, 1], ties sharing their average rank.

**Cost.** Nothing is computed per request. The readings are recomputed at most once per `refresh_seconds`
(60) when `/metrics` is scraped or the Lab page is opened, over the last `window_hours` (24) and at most
`max_rows` (20,000) impressions for the slate statistics. A failed refresh keeps the previous readings and
sets `reco_monitor_refresh_ok` to 0; it never raises into a request.

**Traffic.** `traffic: real` counts real visitors only. Crawlers and internal requests never count.
`simulated` and `all` exist for demonstrations and are labelled as including simulated data on the page.

**Where the page lives.** A new Lab kind `monitors`, not a section of `health`: it needs the database and a
time window, has its own thresholds, and its table is long. `health` gets a three-tile summary that links
the two.

**Memory per policy.** A process has one resident size, not one per policy, so there are two readings.
`process_resident_mb` is the measured size of the API process (the number a host's limit is about; on
Windows it is the working set, which the system trims while a process is idle, so it can read low there).
`policy_model_mb` adds up, per policy, the arrays of its models that are in memory (`reco/ops/memory.py`):
NumPy arrays, sparse matrices and ONNX models kept as bytes. It is a lower bound, because memory inside
ONNX Runtime, FAISS or LightGBM is not visible from Python, and a model shared by two policies counts in
both. Its question is "could this policy be served within the budget if it were alone"; the gate's
`reco ops gate --measure` answers the same per model with a real process.

**Dead image links.** The storefront hotlinks product photos. `reco ops check-images` asks the image host
for the headers of a seeded sample of catalog photos (400 by default, four connections, no image is
downloaded) and writes `artifacts/lab/image_links.json`; the monitor reads that file, so its value changes
only when the check is run again. Dead means a 4xx or 5xx answer or an answer that is not an image. Links
that got no answer at all are counted apart, and if fewer than half answered the reading is "no data",
not an alarm: a check without a network says nothing about the links.

**Metrics.** `reco_monitor_value`, `reco_monitor_state` (0 ok, 1 alarm, -1 no data), `reco_monitor_samples`,
labelled `monitor, policy, surface, experiment`; `reco_monitor_age_seconds`; `reco_monitor_refresh_ok`.
Rollouts: `reco_canary_state`, `reco_canary_requests_total`, `reco_canary_rollbacks_total`,
`reco_shadow_requests_total`, `reco_shadow_seconds`, `reco_shadow_queue_depth`.

**Files.** `reco/ops/monitors.py` (definitions, formulas, states), `apps/api/recoapi/services/monitors.py`
(the queries, the cache, the Prometheus collector, the Lab page), `configs/monitors.yaml`,
`tests/unit/test_ops_monitors.py`, `tests/integration/test_monitors_api.py`.

### Dashboards and alerts: written, never started

`infra/observability/` holds `prometheus.yml`, `alerts.yml` (29 rules: API, one per monitor, rollouts), a
Grafana dashboard (`grafana/dashboards/recommendstore.json`) and its provisioning. The Compose profile
`observability` starts `prom/prometheus:v3.17.0` and `grafana/grafana:13.4.1`, the versions `PLAN.md`
section 12 pins.

**Status: unverified.** The images were not pulled and nothing was started, for disk space, by decision of
the owner. What was checked offline:

- both tags exist on Docker Hub (registry metadata read on 2026-12-25);
- `docker compose --profile observability config` accepts the file;
- `tests/unit/test_ops_observability.py`: every file parses; every metric name in a rule or a dashboard
  panel is one the API exports; every `monitor="..."` value is a monitor the library produces, and every
  monitor has exactly one rule; the label values typed in the rules are the strings the request path sets;
  the mounts in the Compose file point at files that exist.

What was not checked: that Prometheus 3.17 accepts the rule syntax and the command-line flags, that the
annotation templates render, that Grafana 13.4 loads the dashboard (it is written in the classic dashboard
JSON model with `schemaVersion` 39), and that `host.docker.internal:8000` reaches the API from the
container on this machine. There is no Alertmanager: rules are evaluated and shown, nothing is sent.

```bash
docker compose -f infra/compose/docker-compose.yml --profile observability up -d   # not yet run
# Prometheus http://127.0.0.1:9090/alerts      Grafana http://127.0.0.1:3001
```

## 4. Drift

**What it is.** `reco ops drift` compares the training period of the dataset with the validation and the
test periods, feature by feature, and writes the Lab page `drift`. The periods are consecutive slices of
one dataset of reviews. The store's own events are far too few to test for drift, and the page says so.

**Features.** Popularity of the interacted item (its training-period count), its price, the length of the
user's history at that moment, the department mix, the level-1 category mix, and the item text embeddings
weighted by interactions. All of them are known at the time of the interaction; none uses a label from the
period being judged.

**Measures.**

- Population stability index, numeric features: `PSI = sum over bins (q_i - p_i) * ln(q_i / p_i)`, with
  `p` the reference shares and `q` the current ones. Bins are cut at the reference sample's quantiles (10
  bins), and an empty bin's share is replaced by 0.0001. The reading "below 0.10 stable, 0.10 to 0.25
  moderate, above 0.25 a shift" is a convention from credit scoring (N. Siddiqi, *Credit Risk Scorecards*,
  2006; B. Yurdakul, *Statistical Properties of Population Stability Index*, 2018; both cited from memory,
  not re-read). It is a rule of thumb, not a test.
- Two-sample Kolmogorov-Smirnov, numeric features: `D = max over x |F_ref(x) - F_cur(x)|`, the largest gap
  between the two empirical distribution functions, with the asymptotic p-value from
  `scipy.stats.ks_2samp(method="asymp")`. With ties (counts, prices) the p-value is conservative.
- Total variation distance, categorical features: `TV = 0.5 * sum over categories |p_c - q_c|`, with a
  chi-square test of homogeneity (`scipy.stats.chi2_contingency`, no continuity correction) on the two rows
  of counts.
- Embedding drift: the cosine distance between the two interaction-weighted mean vectors,
  `1 - (a . b) / (|a| |b|)`, reported without a threshold; and the AUC of a domain classifier, a
  regularised linear discriminant fitted on half of a sample of 4,000 interactions per period and scored on
  the other half, both ways, averaged. 0.5 means the periods cannot be told apart. The idea is the
  classifier two-sample test (D. Lopez-Paz and M. Oquab, *Revisiting Classifier Two-Sample Tests*, 2017;
  cited from memory, not re-read).

**When it alarms.** With hundreds of thousands of rows every p-value is tiny, so no alarm is raised on a
p-value alone. An alarm (level `shift`) needs an effect size: PSI at or above 0.25; or D at or above 0.10
with p below 0.01; or TV at or above 0.10 with p below 0.01; or AUC at or above 0.70.

**Measured on the dataset** (2026-12-25; 7,491,445 training, 938,691 validation and 939,031 test
interactions; 200,000 sampled per period for the numeric features; the run takes about 10 seconds and two
runs give identical output):

| Feature | Against validation | Against test |
|---|---|---|
| item_popularity | shift: PSI 0.185, D 0.173 | shift: PSI 0.410, D 0.252 |
| price | stable: PSI 0.004, D 0.026 | stable: PSI 0.010, D 0.037 |
| history_length | shift: PSI 0.447, D 0.264 | shift: PSI 0.742, D 0.343 |
| department | shift: TV 0.133 | shift: TV 0.140 |
| category_l1 | shift: TV 0.151 | shift: TV 0.169 |
| text_embedding | moderate: cosine 0.0165, AUC 0.638 | moderate: cosine 0.0224, AUC 0.654 |

How to read it: two of the four shifted features move by construction. Item popularity is counted on the
training period, so later periods hold items that were new or rare then; this is the cold-start problem
seen as drift. History length grows because one time cut is used for all users, so a later interaction of
the same user always has a longer history. Price is the feature with no built-in direction, and it is
stable. The department and category mixes did move, by 13 to 17 points of total variation.

**False alarms and detection, on simulated samples** (`reco.ops.drift.synthetic`, labelled simulated):
200 pairs of samples of 2,000 rows drawn from one distribution raised no alarm on any of the three feature
kinds (largest PSI 0.034, D 0.059, TV 0.056, AUC 0.534), while 13 of the 200 Kolmogorov-Smirnov p-values
and 11 of the 200 chi-square p-values were below 0.05, as a calibrated test should give. With a planted
shift of 0.6 (in the generator's units) all three kinds alarmed in 50 of 50 pairs of 4,000 rows; at 0.3 the
numeric feature alarmed in 50, the categorical in 48 and the embedding in 0; at 0.1 nothing alarmed. The
thresholds are therefore deaf to small shifts by design, and the embedding threshold is the least sensitive.

**The interface.** `DriftBackend` is a protocol with three methods (`numeric`, `categorical`,
`embedding`) returning a `FeatureDrift`. `NativeBackend` implements it with NumPy and SciPy. Evidently
(`PLAN.md` section 12) was not added; it would be a second backend, and a test swaps the backend to show
the report does not depend on which one is used.

**Files.** `reco/ops/drift.py`, thresholds under `drift:` in `configs/monitors.yaml`,
`tests/unit/test_ops_drift.py`. The dataset is read with DuckDB (1 GB memory limit, 2 threads); the
interaction file is never loaded whole into Python.

```bash
reco ops drift                      # writes artifacts/lab/drift.json
reco ops drift --sample-rows 50000  # a smaller sample
```

## 5. Load test

**What it is.** `loadtest/scenario.py` defines the traffic mix with the standard library only: home page
(weight 4), department listing (3), product page with its two rails (5), add to cart with the rail shown
afterwards (1), search (1), and the browser's event batches. Two runners play it:

- `reco ops loadtest`: threads and httpx, already installed. Each thread is a visitor with its own cookie
  jar. `--rps` paces the whole run on a shared clock; `--rps 0` runs flat out. It writes the Lab page
  `loadtest` with requests per second, error rate and p50, p95 and p99 per endpoint, measured at the client.
- `loadtest/locustfile.py`: the same journeys and weights under Locust (`PLAN.md` names Locust 2.48.0).
  **Unverified: Locust is not installed and the file has never been run.** A test checks that it parses and
  that it takes its mix from `scenario.py`.

Every request carries the user agent `recommendstore-loadtest-bot/1.0`, which the API classifies as a
crawler: the traffic is logged with `is_bot = true`, is never enrolled in an experiment, a bandit or a
canary, and is counted by no monitor. It still writes rows: a run leaves anonymous visitors, impressions,
outcome events and a few cart lines in the database it is pointed at.

The API limits each client address to 600 requests a minute. A paced run at 8 requests a second stays under
that. A flat-out run against an API with the default limit measures 429 responses; start the API under test
with a higher `RATE_LIMIT_PER_MINUTE` for that.

**Measured** (2026-12-25, 4 threads, 30 seconds, paced at 8 requests a second, against the development API
on `127.0.0.1:8000`, on a laptop that was also training a model):

- 238 requests in 29.97 s, 7.94 a second, 0.0% errors (178 responses with status 200, 60 with 202).
- All requests: p50 14.6 ms, p95 42.2 ms, p99 193.0 ms.
- `GET /v1/home` (30 requests): p50 23.8, p95 33.0 ms. `GET /v1/items` (19): 25.6, 37.1 ms.
  `GET /v1/items/{id}` (33): 13.7, 317.8 ms. Rails `pdp_similar` (33): 14.1, 18.5 ms; `pdp_bundle` (33):
  15.8, 19.4 ms. `GET /v1/search` (10): 24.6, 193.0 ms. `POST /v1/events` (60): 9.0, 11.8 ms.

What this is and is not. It is a latency measurement at a light, fixed load, so the requests per second is
the rate that was asked for, not a capacity. With a few dozen requests per endpoint a p95 is one or two
slow requests and a p99 is the slowest one. And the API process had been started before the code of this
stage existed and was not restarted, so the rollout hook, the shadow worker and the monitors were not in
the request path that was measured. The numbers describe the API as it was before this stage.

**Files.** `loadtest/scenario.py`, `loadtest/locustfile.py`, `reco/ops/loadtest.py`,
`tests/unit/test_ops_loadtest.py`.

```bash
reco ops loadtest --threads 4 --seconds 30 --rps 8 --note "what else the machine was doing"
uvx locust -f loadtest/locustfile.py --host http://127.0.0.1:8000    # not yet run
```

## 6. What is not built, and why

| Item of `PLAN.md` Stage 8 | State | Reason |
|---|---|---|
| Free disk space first | Not done | The owner's to do. About 20 GB are free; the plan asks for 60 GB before this stage. |
| Kafka event path and stream worker | Not built | Needs a new container. Disk space, decision of the owner. Events are written to Postgres by the API. |
| Parquet lake | Not built | Disk space, decision of the owner. The event tables in Postgres are the only store of events. |
| dbt models over events | Not built | Follows the lake; and dbt is a new dependency, which this part of the stage does not add. |
| Feast feature definitions, point-in-time test | Not built | A new dependency and a new store. The models are inductive over a history and read no feature store today. |
| Dagster assets with the promotion gate | Not built | A new dependency. The gate exists as a pure function and a command with exit codes, so an asset or a CI step can call it. |
| MLflow registry with aliases | Not built | Needs the MLflow server (a container and a database). Disk space, decision of the owner. The champion is the surface default in `configs/policies.yaml` and the challenger is named in `configs/rollout.yaml`; promotion is a reviewed edit of those two files. |
| Prometheus and Grafana | Written, never started | Disk space, decision of the owner. See section 3. |
| OpenTelemetry | Not built | The API emits no traces, so a collector would have nothing to collect. Instrumenting the API is a separate piece of work with new dependencies. |
| Evidently | Not used | A new dependency. The drift measures are native, behind an interface a second backend can implement. |
| Locust | File written, never run | Not installed; the runner in the library plays the same scenario. |
| Scheduled GitHub Actions job that refreshes the cheap models | Not built | It needs a live deployment and a place to publish artifacts, which do not exist yet. |
| The stage's exit: a recorded run of the whole loop | Not done | The loop has no event stream, feature store, retraining pipeline or registry to run through. |
