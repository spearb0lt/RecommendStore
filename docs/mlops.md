# MLOps: the local stack, and what runs inside the application

Stage 8 of `PLAN.md` asks for a full local MLOps stack. This document describes what was built and
how each part was checked. Sections 1 to 5 are the parts that run inside the Python library and the
API with the core dependencies. Sections 6 to 11 are the parts that need the `mlops` dependency
group or a container: the event stream, the lake, the warehouse models, the feature store, the model
registry, the pipelines and tracing. Section 12 is one recorded run of the whole loop on 2026-12-26.
Section 13 lists what is still open. Every number was measured on the development laptop; the
conditions are stated next to each.

| Part | Built | Checked by | Open |
|---|---|---|---|
| Promotion gate (1) | Rules over stored evaluation rows, a CLI with exit codes, a Lab page, a blocking check in the pipeline | Tests; the recorded run | Thresholds are first defaults |
| Champion / challenger (2, 9) | Shadow and canary in the gateway with automatic rollback; champion and challenger as aliases in the MLflow registry; reload without a restart | Tests; the recorded run | State is per process |
| Monitors (3) | Seventeen readings with states and Prometheus gauges, a Lab page | Tests; the recorded run | The image-link check is run by hand |
| Dashboards and alerts (3) | Prometheus with 32 alert rules, a Grafana dashboard, a Compose profile | Started for the recorded run | No Alertmanager: nothing is sent |
| Drift (4) | PSI, Kolmogorov-Smirnov, total variation with chi-square, embedding drift; a Lab page | Tests; a run on the dataset | Evidently is not used |
| Load test (5) | A runner on threads and httpx, a Locust file, simulated visitors, a results page | Both runners run | Numbers are from a busy laptop |
| Event stream and lake (6) | API to Kafka to a worker to Parquet, exactly once in effect | Tests against a real broker (also in CI); the recorded run | Volume |
| Warehouse models (7) | dbt: 2 staging models, 6 marts, 22 tests, into DuckDB | Tests; the recorded run | |
| Feature store (8) | Two Feast views with a point-in-time join; SQLite or Valkey online | Tests (in CI on the locked versions) | Not read by any recommender, by design |
| Pipelines (10) | Dagster: a model refresh job and an event job, the gate as a blocking check | Tests; the event job in the recorded run; the refresh job on the real dataset (2026-12-26) | Schedules are defined and stopped; the Dagster web UI was not opened |
| Tracing (11) | OpenTelemetry spans for every stage of a recommendation, to Jaeger | Tests; the recorded run | |

**Everything from section 6 on is optional.** Kafka, the registry and tracing are off unless their
setting is set (`RECO_KAFKA_BOOTSTRAP`, `RECO_REGISTRY_URI`, `OTEL_EXPORTER_OTLP_ENDPOINT`), their
packages are imported only then, and the live demo runs without them.

Commands are written as `reco ops ...`. The same commands run as `python -m reco ops ...`, which is
the form to use for anything long-running (`uv run --no-sync python -m reco ops ...`, see `CLAUDE.md`).

**Before the API is restarted with this code**, apply the migrations (`reco migrate`, or
`alembic -c apps/api/alembic.ini upgrade head`): one creates the table `events_shadow`. Without the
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

**One rule more at a promotion: rail fill** (2027-01-01; `reco/ops/fill.py`, `fill.max_short_increase`
in `configs/gate.yaml`, shipped as 0.05). The rules above judge a model from its test row. A surface
serves a policy, and a policy can be accurate where it has candidates and have too few of them for the
surface's scope: the interaction neighbours of a product nobody bought do not fill a rail restricted to
its product type, and the fallback's best-sellers take the empty places. No test row shows that. So the
three commands that gate a challenger policy for a surface (`reco ops promote`, `reco ops registry
challenge`, `reco ops registry promote`) add a line for the policy on the surface:

| Rule | Passes when |
|---|---|
| Fill | The share of requests on which the challenger policy's own candidates do not fill the slate is at most `max_short_increase` (five points) above the champion policy's, on the same requests. |

- `reco ops measure-fill --surface S` serves the surface with its champion and its challenger through
  the serving engine (2,000 requests each by default) and stores the counts under
  `artifacts/ops/gate/fill/`. A surface seeded by the product on the page is asked for products drawn
  evenly from the catalog, because every product has a page; any other surface is asked with sampled
  shopper histories, as `measure-profile` does. `--policy` names other policies.
- Like the latency rules it is `not checked` until measured, and the verdict is then `incomplete`. A
  stored count is used only for the policy configuration, deployment profile and dataset version it was
  measured with, and only when both policies were asked the same requests.
- It counts. A rail filled with poor neighbours passes; quality is the model rules' and the
  experiments' business.
- What prompted it: every model rule passed `rp3beta` as the challenger of `pdp_similar`, whose
  champion `similar_blend` fills every rail. Measured on 2,000 product pages: `similar_blend` short on
  0.0%, `similar` on 56.1%, `rp3beta` on 69.3%. `reco ops promote --surface pdp_similar` now ends with
  `rp3beta on pdp_similar: FAIL`, proposes no edit and exits 1.
- `null` in the file leaves the rule out. Five points is a first default, like the other thresholds.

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
`artifacts/ops/gate/`), `reco/ops/fill.py` (rail fill), `configs/gate.yaml`, `reco/ops/cli.py`,
`tests/unit/test_ops_gate.py`, `tests/unit/test_ops_fill.py`.
Lab page: `gate` (`artifacts/lab/gate.json`).

```bash
reco ops gate --model sasrec                 # one model against the configured champion
reco ops gate --model rp3beta --measure      # time it in the serving engine first
reco ops gate --model als --against itemknn  # name the champion; `--against none` skips the coverage rule
reco ops gate-report                         # every model with a test row; writes the Lab page
reco ops measure-fill --surface pdp_similar  # how often champion and challenger fill the rail themselves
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

**Promotion.** There are two ways, and they do not conflict.

- Without a registry (the live demo): `reco ops promote --surface S` gates every model of the challenger
  policy against the champion of that surface and prints the edit of `configs/policies.yaml` and
  `configs/rollout.yaml` that would promote it. It never applies the edit. Exit codes are the gate's.
- With the registry (section 9): `reco ops registry promote --surface S` runs the same gate and moves the
  `champion` alias; `reco ops registry reload` tells a running gateway to read the aliases again.

**Shipped state.** One shadow and no canary: `pdp_similar` shadows `rp3beta` against the surface's champion,
and a canary of `rp3beta` on `home_because_viewed` is defined with `mode: "off"`. Which surface shadows
what is the owner's choice. The champion of `pdp_similar` and of `home_because_viewed` is `similar_blend` on
a full installation since 2027-01-01 (interaction, description and photo neighbours merged; report section
5) and `similar` (ItemKNN merged with RP3beta) under the live profile. `reco ops promote --surface pdp_similar` on 2027-01-01, against
`similar_blend`: the model rules pass as they did on 2026-12-25 against `similar` (coverage is compared with
`itemknn`, the first retriever of both: 0.6868 against a bar of 0.5564), and the fill rule of section 1
fails (`rp3beta` short on 69.3% of product pages, the champion on 0.0%): no edit is proposed, exit 1. The
shadow keeps running; it is the shipped example of a challenger the check refuses.

**A run can bring its own rollout file.** `RECO_ROLLOUT_FILE` names a file that is read instead of
`configs/rollout.yaml`, by the gateway and by the registry commands alike, so a demonstration can switch a
canary on without editing a committed file. A path that is not a file is reported in the log and the
committed file is used.

**Limits.**

- State is per process. Two API workers would each keep their own canary window and their own shadow queue,
  and a restart forgets a rollback. The counter `reco_canary_rollbacks_total` also resets with the process.
- There is no HTTP endpoint to reset a tripped canary. Restart, or call
  `recoapi.services.rollout.reset(state)` from code. A registry reload (section 9) clears the window of a
  surface only when its challenger changed.
- The rollout file is read once at start. A registry reload reads the aliases again, not the file.
- A rollout definition that does not validate is dropped with a warning and serving carries on without it.
  YAML reads a bare `off` as `false`; the loader accepts that as off.
- Under a deployment profile that publishes fewer models (`live`), a rollout whose challenger needs a
  withheld model is dropped at load, with the reason in the log. The same rule drops experiments and
  bandits whose arms need withheld models (`PolicyBook.not_routable`): an arm served by something else
  than its name says would make the comparison meaningless. A surface's own default under the profile is
  always allowed.
- The rollback has been exercised with an injected failing policy and an injected slow one in tests. In the
  recorded run (section 12) the canary stayed healthy, so no real rollback has been observed.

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
| `fallback_rate` | policy | impressions whose slate the policy could not fill from its own candidates (the fallback policy filled in) / impressions | above `max_fallback_rate` |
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
`RECO_MONITOR_TRAFFIC` overrides the file's value for one process, so a demonstration run can read its own
simulated visitors (section 5) without a change to the committed configuration.

**What "fallback" means.** The engine asks a policy for more candidates than the slate holds, because the
exploration layer samples from a pool, and tops that pool up from the surface's fallback policy. A slate
counts as a fallback slate only when the policy's own candidates were fewer than the slate size, so that
some of what was shown cannot have come from it. (Until 2026-12-26 the flag was set whenever the pool had
been topped up, which read close to 100% for every policy with a small candidate list and said nothing.)

**Empty slates have a reason.** `reco_empty_slates_total` is labelled `surface, reason`:
`not_applicable` (the rail has nothing to say for this request: no viewed item yet, free shipping already
reached), `no_candidates` and `no_policy`. The alert `EmptySlates` leaves `not_applicable` out, because a
rail that is hidden by design is not a fault.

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

### Dashboards and alerts

`infra/observability/` holds `prometheus.yml`, `alerts.yml` (32 rules in three groups: the API, one per
monitor, rollouts), a Grafana dashboard (`grafana/dashboards/recommendstore.json`) and its provisioning.
The Compose profile `observability` starts `prom/prometheus:v3.17.0` and `grafana/grafana:13.4.1`, the
versions `PLAN.md` section 12 pins.

**Checked offline, by `tests/unit/test_ops_observability.py`:** every file parses; every metric name in a
rule or a dashboard panel is one the API exports; every `monitor="..."` value is a monitor the library
produces, and every monitor has exactly one rule; the label values typed in the rules are the strings the
request path sets; the mounts in the Compose file point at files that exist.

**Checked running, on 2026-12-26** (the recorded run, section 12):

- Prometheus 3.17.0 accepted the configuration and all three rule groups (32 rules, all healthy), and the
  target `recommendstore-api` at `host.docker.internal:8000` was up.
- Grafana 13.4.1 loaded the provisioned data source and the dashboard. Of the 39 panel queries, 36 returned
  data at once. The other three were expressions that have no value until something has gone wrong (the
  share of 5xx answers and of dropped shadow requests) or that do not exist on Windows
  (`process_resident_memory_bytes`). They now read zero when nothing went wrong, and the memory panel falls
  back to the API's own `process_resident_mb` reading. All 39 were then checked against Prometheus.
- Alerts were evaluated on real series: `FallbackServing` fired for `pdp_similar` and
  `MonitorDriftFeaturesInAlarm` fired (both are true findings, see section 12); the rest were inactive or
  pending.

There is no Alertmanager: rules are evaluated and shown on Prometheus's `/alerts` page and in Grafana, and
nothing is sent anywhere. The Grafana image is 2 GB on disk, the Prometheus image 0.4 GB.

```bash
docker compose -f infra/compose/docker-compose.yml --profile observability up -d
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

## 5. Load test and simulated visitors

**What it is.** `loadtest/scenario.py` defines the traffic mix with the standard library only: home page
(weight 4), department listing (3), product page with its two rails (5), add to cart with the rail shown
afterwards (1), search (1), and the browser's event batches. Three things play it:

- `reco ops loadtest`: threads and httpx. Each thread is a visitor with its own cookie jar. `--rps` paces
  the whole run on a shared clock; `--rps 0` runs flat out. It writes the Lab page `loadtest` with requests
  per second, error rate and p50, p95 and p99 per endpoint, measured at the client.
- `loadtest/locustfile.py`: the same journeys and weights under Locust 2.48.0 (in the `mlops` dependency
  group). `reco ops locust-report --csv-prefix P` reads the files Locust writes with `--csv P` and adds its
  result to the same Lab page, next to the project's own runner.
- `reco ops traffic`: **simulated visitors** for a demonstration of the loop (section 12). Same journeys,
  different identity, see below.

**Load-test traffic is crawler traffic.** The first two send the user agent
`recommendstore-loadtest-bot/1.0`, which the API classifies as a crawler: the traffic is logged with
`is_bot = true`, is never enrolled in an experiment, a bandit or a canary, and is counted by no monitor. It
still writes rows: a run leaves anonymous visitors, impressions, outcome events and a few cart lines in the
database it is pointed at.

**Simulated visitors are labelled by the gateway, not by the client.** A canary, a shadow and the monitors
only see visitors that are not crawlers, so a demonstration needs traffic that looks like people and must
never be mistaken for people afterwards. `reco ops traffic` sends the operator's token (`INTERNAL_TOKEN`)
in the header `X-Reco-Simulated`. When a request with a valid token creates a visitor, the gateway stores
that visitor with `is_simulated = true`, and the label then travels with every impression, outcome,
experiment assignment and shadow row of that visitor, into the stream, the lake and the warehouse tables.
The rules:

- Only the token labels. A request without it, or with a wrong one, is a person. The comparison is
  constant-time.
- The label is set when the visitor is created and never changed afterwards. An existing visitor cannot be
  relabelled in either direction.
- The gateway answers a simulated visitor with the header `x-reco-simulated: 1`, so the client can check
  that its traffic was accepted as simulated.
- The tool refuses to send anything without the token (exit 2), and fails the run (exit 1, "NOT A VALID
  RUN") when visitors were not answered as simulated or never sent a cookie back.
- A thread starts over as a new visitor after `--journeys-per-visitor` journeys, so a run produces many
  short histories instead of four long ones.

**The cookie trap.** Under `RECO_PROFILE=live` the session cookie is marked `Secure`. A client talking
plain HTTP stores such a cookie and never sends it back, so every request is a new visitor: no history, no
click attribution, no stable canary side. Two recorded runs were thrown away for this before the runner
learned to detect it. Drive a local API under the local profile, or over HTTPS.

**The rate limit.** The API limits each client address to 600 requests a minute. A paced run at 8 requests
a second stays under that. A flat-out run against an API with the default limit measures 429 responses;
start the API under test with a higher `RATE_LIMIT_PER_MINUTE` for that.

**Measured.**

| Run | Conditions | Result |
|---|---|---|
| Own runner, 2026-12-25 | 4 threads, 30 s, paced at 8 a second; the laptop was also training a model; the API predates this stage's request-path code | 238 requests, 0 errors; p50 14.6, p95 42.2, p99 193.0 ms |
| Own runner, 2026-12-26 | 4 threads, about 45 s, paced at 8 a second; local profile with stream, registry, tracing, a shadow and a canary on; two CPU jobs running beside it | 353 requests, 7.81 a second, 0 errors; p50 27.9, p95 181.3, p99 894 ms |
| Locust 2.48.0, 2026-12-26 | Headless, 20 users, 90 s, same API and same busy machine | 2,913 requests, 32.73 a second, 0 failures; p50 63, p95 380, p99 630 ms; `GET /v1/home` p95 700 ms |
| Simulated visitors, 2026-12-26 | `reco ops traffic`, 300 s paced at 10 a second | 139 visitors, 2,966 requests, 0 errors |

How to read these. They are latency measurements on a laptop that was doing other work, with every
optional part of the stack switched on, so they are an upper bound for this machine and say nothing about
a host. The requests per second of a paced run is the rate that was asked for, not a capacity; the Locust
run is the only one that was not paced. With a few dozen requests per endpoint a p95 is one or two slow
requests and a p99 is the slowest one.

**Files.** `loadtest/scenario.py`, `loadtest/locustfile.py`, `reco/ops/loadtest.py`,
`apps/api/recoapi/deps.py` (the label), `tests/unit/test_ops_loadtest.py`, and in
`tests/integration/test_api.py` the test that only the operator's token labels a visitor.

```bash
reco ops loadtest --threads 4 --seconds 30 --rps 8 --note "what else the machine was doing"
uv run --no-sync locust -f loadtest/locustfile.py --host http://127.0.0.1:8000 \
    --headless -u 20 -t 90s --csv artifacts/ops/locust/run
reco ops locust-report --csv-prefix artifacts/ops/locust/run --note "..."
reco ops traffic --seconds 300 --rps 10        # SIMULATED visitors; needs INTERNAL_TOKEN
```

## 6. Event stream and lake

**What it is.** A copy of every stored impression and outcome, sent to Kafka after the database commit and
written by a worker into day-partitioned Parquet files.

```
API  --commit-->  Postgres (system of record)
 |
 +--after commit-->  Kafka  reco.impressions.v1 / reco.outcomes.v1  (3 partitions, keyed by visitor)
                       |
                 reco stream worker  -->  data/lake/impressions/dt=YYYY-MM-DD/part-pPPP-FROM-TO.parquet
                                          data/lake/outcomes/dt=YYYY-MM-DD/...
```

**The database stays the system of record.** The message is built from the stored row, after the commit;
a rollback sends nothing. So a consumer never sees an event the database does not have, and a re-send is
byte-identical. The producer queues in memory and sends from its own thread: with the broker away the
queue fills, further events are dropped and counted, and the request goes on. `reco stream backfill`
re-sends a time range from the database with the same event ids, and the warehouse models keep one row per
event id, so sending an event twice is harmless.

**Exactly once in effect.** A lake file is named after its Kafka partition and the offset range it holds.
The worker commits offsets only after the files of a batch are on disk. If it dies in between, the batch is
read again, and the writer first removes every file of that partition that starts at or after the batch's
first offset (they can only be uncommitted leftovers). Files appear by atomic rename, so a reader never
sees half a file.

**Shape.** `impressions` has one row per shown item (a slate of twelve is twelve rows) with position,
propensity, policy, surface, request id and the flags `is_bot`, `is_internal`, `is_simulated`. `outcomes`
has one row per action. The topic name carries the schema version: a change an old reader cannot ignore
gets a new topic.

**Checked.** Unit tests with a fake source (crash between write and commit, repeated batches, malformed
messages). One test against a real broker, also run in CI with a Kafka service container: 150 events
consumed exactly once across two workers, per-visitor order kept, lag 0. The recorded run (section 12):
36,163 lake rows from a real API under traffic, equal to the database row for row.

**Files.** `reco/stream/` (`events.py` the envelope, `sink.py` the API side, `worker.py`, `lake.py`,
`backfill.py`, `report.py`), `apps/api/recoapi/services/stream.py`, `tests/unit/test_stream.py`,
`tests/integration/test_stream_api.py`, `tests/integration/test_stream_kafka.py`.

```bash
docker compose -f infra/compose/docker-compose.yml --profile streaming up -d    # apache/kafka-native:4.4.0
reco stream topics            # create the two topics
reco stream worker            # Kafka -> lake, until stopped; --idle-exit 20 stops after 20 quiet seconds
reco stream status            # files, rows and days in the lake
reco stream backfill --since-hours 24
```

## 7. Warehouse models (dbt)

**What it is.** `pipelines/dbt` is a dbt project over the lake, built into one local DuckDB file
(`artifacts/lake/warehouse.duckdb`) by `reco stream models`, which calls dbt in-process with absolute paths.

| Model | Grain | Used for |
|---|---|---|
| `stg_impressions`, `stg_outcomes` | one row per event id (duplicates removed) | everything below |
| `fct_policy_surface_daily` | day, policy, surface | exposure, click-through, add-to-cart, fallback share |
| `fct_position_ctr` | surface, position | the examination curve |
| `fct_propensity_daily` | day, policy, surface | smallest propensity, effective sample size |
| `fct_item_daily` | day, item | exposure and actions per item |
| `fct_item_features_daily`, `fct_visitor_features_daily` | day, item / visitor | seven-day windows for the feature store |

**Tests.** 22: column tests (not null, unique, accepted values) and four of the project's own:
propensities lie in (0, 1]; clicks never exceed exposures; every slate's rows are conserved from staging to
the marts; feature rows are unique per key and day.

**Simulated data stays labelled.** The marts carry whether their rows are simulated, and the Lab page
`pipeline` (`reco stream report`) shows "All simulated data" or "Includes simulated data" accordingly.

**Checked.** Seven tests on a lake with hand-counted numbers, including an empty lake and repeated events.
The recorded run: 8 models built, 22 tests passed, and the warehouse held 2,658 distinct requests, 29,436
slot rows and 6,727 outcomes, the same three numbers the database gave.

**Files.** `pipelines/dbt/`, `reco/stream/models.py`, `tests/unit/test_stream_models.py`.

## 8. Feature store (Feast)

**What it is.** Two Feast feature views over the dbt feature tables: `item_activity_7d` (exposures, clicks,
carts, purchases, click-through rate per item) and `visitor_activity_7d` (clicks, carts, purchases, revenue
per visitor). The repository is configured in code, not in a `feature_store.yaml`, so every path is
absolute and the online store is chosen per call: SQLite (nothing has to run) or Valkey (the `core` Compose
profile; Feast's Redis store speaks its protocol).

**Point-in-time correctness rests on one column.** Each row's `feature_ts` is the *end* of the day it
summarises, the first instant at which it could have been known. Feast joins on it, so a training example
dated noon on the 26th gets the row that closed on the 25th and never a count that includes its own
afternoon. The time-to-live is two days: an older value reads as missing instead of being passed off as
current. A consequence that looks like a bug and is not: the features of the current day are stamped in the
future, so nothing of today is materialised into the online store until the day has closed.

**It does not feed the recommenders.** Every model here scores from a history (`CLAUDE.md`). The feature
store is built to show the point-in-time join done correctly, and is described that way.

**Checked.** `tests/unit/test_feature_store.py`: the definitions; a historical join in which a feature
is computed only from days that were over; the online store on SQLite serving the newest closed day; and
the online store on Valkey 9 returning what the SQLite store returns (it uses its own project name and tears itself
down, and the database held no keys before or after). The point-in-time test needs pandas below 3, which is
what Feast pins and what `uv.lock` holds; it passes in CI on the locked versions.

**Files.** `reco/features/store.py`, `reco/features/cli.py`, `tests/unit/test_feature_store.py`.

```bash
reco features refresh              # export the dbt tables, apply the definitions, materialise
reco features item 12,40           # read online features; --at for a point-in-time read
```

## 9. Model registry: champion and challenger as aliases

**What is registered.** One registered MLflow model per surface, `recommendstore.<surface>`. A version is
one policy configuration: the policy id and the hash of its configuration, the same hash the API stores
with every logged decision. The aliases `champion` and `challenger` point at versions. Moving an alias is
the promotion; nothing is copied or retrained.

**Who decides what.**

| Question | Answered by |
|---|---|
| What a policy *is* | `configs/policies.yaml` |
| Which policy a surface serves | the `champion` alias; without one, the surface default of the deployment profile |
| Who the challenger is | the `challenger` alias; without one, the rollout file |
| How a challenger is exposed (shadow or canary, share, rollback thresholds) | the rollout file. A challenger it says nothing about runs as a shadow, which shows it to nobody |

**What is refused.** An alias is applied only when all of this holds, and otherwise changes nothing for
that surface, with the reason reported:

- the policy exists in the running code with the same configuration hash (a registry that points at an
  older configuration of a policy is stale);
- the policy does not need a model the deployment profile withholds. The `live` profile publishes a
  compact set of models; an alias may not bring in a policy that needs others. An alias equal to the
  profile's own default is always accepted.

An unreachable registry leaves the files in charge. A reload that cannot read the registry keeps what is
being served.

**In the gateway.** With `RECO_REGISTRY_URI` set (`local` is the project's own SQLite store under
`artifacts/`), the gateway resolves the aliases at start and again on `POST /v1/ops/registry/reload`, which
answers 403 unless the request carries `INTERNAL_TOKEN` in `X-Reco-Internal`. A reload swaps two
references, the surface defaults and the rollout book; a request reads each once, so it sees the old state
or the new one, never a mix. `GET /v1/ops/registry` and the Lab page `registry` show what was resolved.

**Commands.** They read `RECO_PROFILE` and `RECO_ROLLOUT_FILE` as the gateway does, because champion and
challenger are statements about a deployment.

```bash
reco ops registry seed                                    # champions = the profile's defaults, where none is set
reco ops registry challenge --surface S --policy P        # gate, then the challenger alias (exit 0 / 1 / 2)
reco ops registry promote --surface S                     # gate, then challenger becomes champion
reco ops registry status                                  # what a gateway started now would do
reco ops registry reload                                  # tell a running gateway (needs INTERNAL_TOKEN)
reco ops registry clear --surface S --alias challenger
```

**Checked.** Unit tests on the pure resolution rules and one against a real MLflow SQLite store; API tests
(a reload applies, a removed alias stops applying, a stale or unreachable registry changes nothing, the
endpoint needs the token, a run can bring its own rollout file). The recorded run: one gateway process
served `similar` on `home_because_viewed` before a promotion and `rp3beta` after it, with no restart.

**Files.** `reco/ops/registry.py`, `apps/api/recoapi/services/registry.py`,
`tests/unit/test_ops_registry.py`, `tests/integration/test_registry_api.py`.

## 10. Pipelines (Dagster)

**What it is.** The steps are plain functions in `reco/pipeline/steps.py`, each calling the same library
function its `reco ...` command calls, so a pipeline run and a run by hand produce the same files.
`reco/pipeline/definitions.py` wraps them as Dagster assets in two jobs:

| Job | Steps |
|---|---|
| `model_refresh_job` | validate the dataset against its manifest, retrain the cheap models (`popular`, `trending`, `category_popular`, `copurchase`, `itemknn`, `rp3beta`), leaderboard and cards, the promotion gate, exports for the models the gate did not fail, register versions |
| `event_loop_job` | drain the stream into the lake, dbt models and tests, feature store |

**The gate blocks.** `gate_verdicts` materialises the verdict of every refreshed model. The asset check
`champion_passes_gate` fails when the model the gate treats as the champion fails after the refresh, and
then nothing downstream runs: no export, no registry write. A refreshed model that fails on its own is
left out of the export. The registry step registers versions and seeds missing champions and never moves
an alias: promotion stays a decision (section 9).

**Schedules** for both jobs are defined and stopped. Turning one on is a decision for whoever runs the
machine.

**Checked.** Six tests, two of them whole Dagster runs on the synthetic dataset: one green, one where a
failing champion stops export and registry. The recorded run: `reco pipeline run events` on the real
event stream (three assets, about 58 s). `reco pipeline run refresh` on the real dataset on 2026-12-26 (six steps and the asset check,
10 minutes, 7 min 41 s of it retraining and scoring the six cheap models on the leaderboard's 50,000
users): the run succeeded, the champion passed the gate, exports and the registry step ran, and no
alias moved. Every refreshed model came out byte for byte the file it replaced, with the same test
score, which is what a refresh on unchanged data must do (checked by hashing the model files before
and after; the old files are kept in `artifacts/backup/before-refresh/`). The export step added one
table, `itemknn_i2i`. Not opened: the Dagster web UI.

```bash
reco pipeline run events                    # one run in this process, no UI
reco pipeline run refresh                   # retrain, gate, export, register (rows on the leaderboard's 50,000 users)
reco pipeline assets
dagster dev -m reco.pipeline.definitions    # the UI
```

## 11. Tracing (OpenTelemetry)

**What it is.** With `OTEL_EXPORTER_OTLP_ENDPOINT` set, every request is a trace: one server span from the
FastAPI instrumentation and under it the engine's spans, `reco.recommend` with `reco.retrieve`,
`reco.rank`, `reco.rerank` and `reco.explore`, and `reco.log_impression`. Spans leave in batches over
OTLP/HTTP. The Compose profile `tracing` runs Jaeger 2.23.0, which is an OpenTelemetry Collector build
with storage and a UI in one container (the plan names the Collector itself; one container is what the
laptop can afford).

**What a span carries.** The surface, the policy, counts, the request id and the engine's own
`reco.latency_ms` (span times on Windows are coarse, about half a millisecond). Never a visitor id, a
cookie, a header or a request body. Probes and scrapes (`/healthz`, `/readyz`, `/metrics`) are not traced.

**Off means absent.** Without the `opentelemetry-api` package the engine's span helper is a context manager
that does nothing; with the package and no exporter, spans are non-recording. A test shows that a traced
engine decides the same slate as an untraced one.

**Checked.** Seven tests with an in-memory exporter. The recorded run: 200 traces with 1,103 spans read
back from Jaeger's query API for a 20-minute window, with the stages nested as above.

**Files.** `reco/serving/tracing.py`, `apps/api/recoapi/tracing.py`, `tests/integration/test_tracing.py`.

```bash
docker compose -f infra/compose/docker-compose.yml --profile tracing up -d     # UI http://127.0.0.1:16686
```

## 12. One recorded run of the whole loop (2026-12-26)

The exit of Stage 8: simulated traffic, events, features, gate, shadow, canary, promotion, dashboards, in
one session. **All traffic in this run was simulated** (section 5) and is labelled so in every table,
file and page it reached.

**Setup.** One API process under the local profile on a database of its own (`reco_loop`, so the
development database kept no trace of it), with Kafka, the registry (a SQLite store of its own), tracing,
Prometheus and Grafana on, a rollout file of its own (`RECO_ROLLOUT_FILE`) that shadows `rp3beta` on
`pdp_similar` and runs a 30% canary on `home_because_viewed`, and `RECO_MONITOR_TRAFFIC=simulated`. The
laptop was also running an evaluation job and a reinforcement-learning job on the CPU throughout.
The run predates the fill rule of section 1. Measured afterwards (2027-01-01, 2,000 sampled histories):
on `home_because_viewed`, whose scope is the whole catalog, `similar` and `rp3beta` are each short on
0.1% of requests, so the promotion below passes that rule too. It also passes against `similar_blend`
(0.0%), which is that rail's champion on a full installation since the same day.

| Step | What was done | What was seen |
|---|---|---|
| Registry | `registry seed`; `registry challenge --surface home_because_viewed --policy rp3beta`; `registry reload` | 18 champions seeded. Gate pass: NDCG@10 lower bound 0.00756 against a bar of 0.00442, coverage 0.6868 against 0.5564, 0.36 ms per user offline, p95 8.0 ms, 12.1 MB on disk, 366.2 MB resident. The reload answered "applied"; `rp3beta` replaced the file's challenger and kept the file's mode (canary, 30%) |
| Traffic | `reco ops traffic`, 300 s | 139 simulated visitors, 2,966 requests, no error, no HTTP 500. Database: 139 visitors, all labelled simulated; 2,658 impressions; outcomes: 5,844 seen, 397 clicks, 397 dwell, 88 add to cart, 1 remove; every click attributed to an impression |
| Canary | read from the log | 35 of 112 visitors of the surface on the challenger (64 impressions against 147). 105 challenger requests in the health window, 1.0% errors, p95 4.3 ms: running, not tripped |
| Shadow | read from `events_shadow` | `pdp_similar`: 399 shadow slates, 0% errors, overlap with the shown slate 70.9%, p95 8.8 ms, and 56.9% of them short of a full slate (see findings) |
| Monitors | Lab page `monitors`, badge "Simulated data" | 131 readings: 62 ok, 13 alarm, 56 no data |
| Stream and lake | `reco stream worker`, then `reco pipeline run events` (Dagster) | 36,163 lake rows; 8 dbt models built, 22 tests passed; warehouse and database agree exactly: 2,658 requests, 29,436 slot rows, 6,727 outcomes. Feature store refreshed; the online store stayed empty for the run's own day, as section 8 explains |
| Dashboards | Prometheus, Grafana | target up, 32 rules healthy, dashboard loaded (section 3) |
| Traces | Jaeger | 200 traces, 1,103 spans in a 20-minute window |
| Promotion | `registry promote --surface home_because_viewed`; `registry reload` | Gate pass; `champion` moved from `similar` (version 1) to `rp3beta` (version 2). The same process served `similar` before the reload and `rp3beta` after it. A reload without the token: 403 |
| After the promotion | `reco ops traffic`, 150 s | 72 visitors, 1,499 requests, no error. `rp3beta` served as champion (85 impressions, 41 visitors); the file's own canary challenger `itemknn` applied again (32 impressions, 15 visitors) |
| Load | Locust and the own runner | section 5 |

**What the run found.** A demonstration is worth its cost when it finds things tests did not.

1. **A real bug: concurrent requests could fail with HTTP 500.** Bundle offers are stored under an id
   derived from their content. Two requests that showed the same bundle at the same moment both inserted
   the row, and one failed on the primary key (two `GET /v1/home` answers in the first run). The insert is
   now `INSERT ... ON CONFLICT DO NOTHING` (`recoapi.db.insert_ignore`), as is the creation of a cart line
   (two quick taps on "add to cart"). The regression test fails on Postgres with the old code and passes
   with the new; SQLite, which serialises writers, cannot reproduce it.
2. **The `Secure` cookie over plain HTTP** makes every request a new visitor (section 5). The runner now
   detects it.
3. **Simulated visitors were logged as people.** The schema had the column; nothing set it. Fixed as
   section 5 describes, and the run was repeated from an empty database.
4. **The registry commands ignored the deployment profile** and could have pointed a champion at a policy
   whose models the profile does not publish. Fixed (section 9).
5. **The fallback flag said nothing** (section 3). Redefined. With the new meaning the rail `pdp_similar`
   still shows a true finding: on a third to a half of product pages the policy `similar` has fewer than
   twelve neighbours in the same category, and `rp3beta` alone falls short on 57%. The alert
   `FallbackServing` fires for it. Not changed in that run. Settled on 2027-01-01 for a full
   installation: the rail's default became `similar_blend`, which adds description and photo neighbours
   and was short on none of 4,000 catalog pages (`reco eval similar`; report section 5), and a promotion
   now compares the fill of challenger and champion (section 1). The live profile still serves `similar`
   (short on 56.5% of those pages), so the finding stands there.
6. **Rails hidden by design raised the empty-slate alert.** Now labelled `not_applicable` and left out.
7. **Three dashboard panels had no data** (section 3). Fixed.
8. **The memory budget is not met by a real process on this machine.** A real API process under
   `RECO_PROFILE=live`, with the optional stack off, after 60 s of load: working set 404 MB, peak working
   set 662 MB, with 11 models loaded. The plan's budget is 450 MB resident for a 512 MB host. Windows trims
   working sets under memory pressure, so the lower figure is not a steady state. The measurement that
   decides is a Linux container with a 512 MiB limit. It was taken the same night (`docs/deploy.md`):
   the container was killed for memory at first, and holds at a peak of 371 MiB after models are loaded
   once, at start, and the freed heap is returned.

**What the run did not cover.** Retraining inside the recorded run: the model refresh job ran on the real
dataset afterwards, on its own (section 10), on data that had not changed, so it reproduced the models it
replaced. A real rollback: the canary stayed healthy. Real visitors: none. More than one API process.

## 13. What is still open

| Item of `PLAN.md` Stage 8 | State | Reason |
|---|---|---|
| Free disk space first | Not done | The owner's to do. The stack was fitted into what there is by starting one Compose profile at a time and stopping it afterwards; see `PROGRESS.md` for what it cost. |
| Model refresh pipeline on new data | Run on the real dataset with unchanged data (2026-12-26): identical models | A refresh that changes a model needs new interactions, which need a live store. |
| Evidently | Not used | The drift measures are native, behind an interface a second backend can implement. |
| Alertmanager | Not built | Rules are evaluated and shown; nothing is sent. A laptop has nobody to page. |
| Scheduled GitHub Actions job that refreshes the cheap models | Not built | It needs a live deployment and a place to publish artifacts, which do not exist yet. |
| Memory of the live profile in a container | Measured: peak 371 MiB under a 512 MiB limit; the image as built 364 MiB, healthy 17 to 21 s after start | `docs/deploy.md`. A real host is open. |
| More than one API worker | Not supported by the rollout state | Canary windows and the shadow queue live in one process. |
