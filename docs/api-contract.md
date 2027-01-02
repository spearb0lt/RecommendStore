# API contract

Base path `/v1`. JSON in, JSON out. Shapes are defined in `apps/api/recoapi/schemas.py` (names in
*italics* below). The session is an http-only cookie set by the API; the web app reaches the API
through a same-origin proxy (`/api/*` on the web origin forwards to the API), so the browser always
sends the cookie. Errors are `{"detail": "..."}` with a 4xx or 5xx status.

## Session

| Method | Path | Body | Returns | Notes |
|---|---|---|---|---|
| GET | `/v1/session` | | *Session* | Creates an anonymous visitor on first call |
| POST | `/v1/session/signup` | *SignUp* | *Session* | Keeps the visitor's history |
| POST | `/v1/session/signin` | *SignIn* | *Session* | 401 on bad credentials |
| POST | `/v1/session/signout` | | *Session* | Returns a fresh anonymous session |
| GET | `/v1/personas` | | `Persona[]` | Curated dataset users to "shop as" |
| POST | `/v1/session/persona` | *PersonaSelect* | *Session* | `null` returns to the visitor's own identity |
| GET | `/v1/session/history` | | *History* | What is logged for this visitor: counts by event type, the latest 50 actions (not `seen` or `dwell`) with the rail each came from, the latest 20 recommendation lists with their policy |
| POST | `/v1/session/reset-history` | | *Session* | Deletes this visitor's events, cart and wishlist |

## Catalog and search

| Method | Path | Query | Returns |
|---|---|---|---|
| GET | `/v1/departments` | | `DepartmentOut[]` |
| GET | `/v1/categories` | `dept` (optional) | `CategoryNode[]` (tree) |
| GET | `/v1/items` | `dept, category_id, brand (repeatable), min_price, max_price, min_rating, sort, page, page_size, facets (bool)` | *ItemPage* |
| GET | `/v1/items/{id}` | | *ItemDetail* (404 if unknown) |
| GET | `/v1/items/{id}/summary` | | *ItemSummary*: `id, title, brand, dept_name, image` (the product page's first photo). Takes no visitor and sets no cookie; `cache-control: public, max-age=300`. Called by the web server for the page title and the photo preload. |
| GET | `/v1/items/{id}/reviews` | `page, page_size` | *ReviewPage* |
| GET | `/v1/search` | `q` plus the same filters as `/v1/items` | *ItemPage* |
| GET | `/v1/search/suggest` | `q` | *SuggestResponse* |

`sort` is one of `recommended, popular, rating, price_asc, price_desc, newest`. When the order came
from a recommender, *ItemPage* carries `request_id` and `policy`; clicks on those tiles must send
them back in events.

## Recommendations

| Method | Path | Query | Returns |
|---|---|---|---|
| GET | `/v1/home` | | *HomeResponse*: all home rails in one call |
| GET | `/v1/recommendations` | `surface` (required), `item_id`, `category_id`, `k` (default 12), `exclude` (repeatable item ids) | *RecResponse* |

Surfaces: `home_for_you, home_because_viewed, home_trending, home_new, home_bundles, listing_recommended,
pdp_similar, pdp_bundle, atc_goes_with, cart_complete, cart_shipping_filler, cart_bundles,
checkout_addons, wishlist_more, wishlist_cheaper, order_next, search_rerank, empty_state`.

`pdp_bundle`, `cart_bundles` and `home_bundles` fill `bundles`; the others fill `items`. A rail with zero items must
not be rendered. `RecItem.trace` is present only when the session's Lab inspector is on.

## Events

| Method | Path | Body | Returns |
|---|---|---|---|
| POST | `/v1/events` | *EventBatch* | *Accepted* (202) |

The browser sends:

- `seen` when a recommended tile has been at least half visible for one second (once per tile per
  request), with `request_id` and `position`;
- `click` when a tile is opened, with `request_id` and `position` if it came from a rail;
- `dwell` when leaving a product page, with `dwell_ms`.

`add_to_cart`, `wishlist`, `purchase` and `remove` are recorded by the server from the cart,
wishlist and order endpoints; the browser passes `request_id` and `position` to those endpoints
instead of sending the event itself.

## Cart, wishlist, orders

| Method | Path | Body | Returns |
|---|---|---|---|
| GET | `/v1/cart` | | *Cart* |
| POST | `/v1/cart/lines` | *CartAdd* | *Cart* |
| PATCH | `/v1/cart/lines/{item_id}` | *CartUpdate* | *Cart* |
| DELETE | `/v1/cart/lines/{item_id}` | | *Cart* |
| POST | `/v1/cart/bundle` | *CartBundleAdd* | *Cart* |
| POST | `/v1/cart/coupon` | *CouponApply* | *Cart* (400 with a reason if invalid) |
| DELETE | `/v1/cart/coupon` | | *Cart* |
| GET | `/v1/wishlist` | | *Wishlist* |
| POST | `/v1/wishlist` | *WishlistAdd* | *Wishlist* |
| DELETE | `/v1/wishlist/{item_id}` | | *Wishlist* |
| POST | `/v1/orders` | *OrderCreate* | *Order* (400 if the cart is empty) |
| GET | `/v1/orders` | | *OrderList* |
| GET | `/v1/orders/{id}` | | *Order* |

Demo coupon codes: `WELCOME10` (10% off), `FREESHIP` (free shipping). Free shipping threshold: $35.

## Lab

| Method | Path | Body / query | Returns |
|---|---|---|---|
| GET | `/v1/lab/policies` | | *PolicyList* |
| GET | `/v1/lab/state` | | *LabState* |
| PUT | `/v1/lab/state` | *LabStateUpdate* | *LabState* |
| GET | `/v1/lab/compare` | `surface, policy_a, policy_b, item_id, k` | *CompareResponse* |
| GET | `/v1/lab/leaderboard` | `split` (`val` or `test`) | *Leaderboard* |
| GET | `/v1/lab/docs/{kind}` | | *JsonDoc* |
| GET | `/v1/lab/experiments` | | *ExperimentList* |
| GET | `/v1/lab/experiments/{id}` | | *ExperimentResult* (404 for an unknown id) |
| GET | `/v1/lab/llm` | | *LlmStatus* |
| POST | `/v1/lab/llm/test` | *LlmTestRequest* | *LlmTestResponse* (409 when LLM mode is `off`) |
| GET | `/v1/lab/simulator/options` | | *SimulatorOptions*: policies, behaviour variants, limits, defaults, `ready` |
| POST | `/v1/lab/simulator/run` | *SimulatorRunRequest* | *JsonDoc* of kind `simulator_run` (404 unknown policy or variant, 409 no simulated world built, 422 out-of-range input, 429 while another run is in flight) |
| POST | `/v1/lab/assistant` | *AssistantRequest* | *AssistantResponse* (409 unless LLM mode is `full`) |

`kind` for `/v1/lab/docs/{kind}` is one of `ope, bandits, presets, rl, multitask, experiments, simulator,
model_cards, data_card, ablation, cold_start, rails, complements, tuning, health, monitors, gate, drift, loadtest, registry,
pipeline`. Each returns `{kind, generated_at, data}`; `data` is described in `docs/lab-documents.md`. A document that
has not been generated yet returns 404, and the UI shows a "not generated yet" state. `health`, `monitors` and
`registry` are computed when they are asked for and never return 404; `gate`, `drift` and `loadtest` are written by
`reco ops ...` and `pipeline` by `reco stream report` (`docs/mlops.md`).

## Ops

`GET /healthz` (*Health*), `GET /readyz`, `GET /metrics` (Prometheus text).

`/metrics` also carries the recommender monitors, recomputed at most once per `refresh_seconds` of
`configs/monitors.yaml` when the endpoint is read: `reco_monitor_value`, `reco_monitor_state` (0 ok, 1 alarm,
-1 no data) and `reco_monitor_samples`, each labelled `monitor, policy, surface, experiment` (empty where a label does
not apply), plus `reco_monitor_age_seconds` and `reco_monitor_refresh_ok`. Rollouts export `reco_canary_state`
(0 off, 1 running, 2 rolled back), `reco_canary_requests_total`, `reco_canary_rollbacks_total`,
`reco_shadow_requests_total` (`outcome`: `scored`, `error`, `dropped`), `reco_shadow_seconds` and
`reco_shadow_queue_depth`. The monitor gauges appear once the process has served a recommendation or a Lab document.

`reco_empty_slates_total` is labelled `surface, reason`; `reason` is `not_applicable` (the rail has nothing to say
for this request, for example no viewed item yet), `no_candidates` or `no_policy`.

`GET /v1/ops/registry` reports what the gateway resolved from the model registry: `{enabled, state, detail,
checked_at, resolved_at, store, defaults, challengers, applied, problems}`, or `{enabled: false, state: "off"}` when
`RECO_REGISTRY_URI` is not set. `POST /v1/ops/registry/reload` reads the aliases again and applies them; it answers
403 unless the request carries the value of `INTERNAL_TOKEN` in the header `X-Reco-Internal` (`docs/mlops.md`).

## Conventions that the shapes alone do not say

- **Simulated visitors.** A request that carries the value of `INTERNAL_TOKEN` in the header
  `X-Reco-Simulated` and creates a visitor creates it labelled as simulated; the label then travels
  with every event of that visitor and is never changed. The gateway answers such a visitor with
  `x-reco-simulated: 1`. A missing or wrong value labels nothing. Unlike `X-Reco-Internal`, the label
  does not keep a visitor out of experiments, canaries or shadows: that is its purpose
  (`docs/mlops.md`, section 5).
- **Fallback.** The metric label `fallback` of `reco_slates_total` and the logged flag
  `fallback_used` are true only when the policy's own candidates were fewer than the slate size, so
  that part of what was shown came from the surface's fallback policy.

- **Positions are 0-based.** `RecItem.position` is the index in the slate. In a paged listing the
  position of a tile is `(page - 1) * page_size + index`; send it back unchanged in events.
- **Percentages and fractions.** `Bundle.discount_pct` is a percentage (`5.0` means 5%).
  `CompareResponse.overlap_at_k` and `jaccard` are fractions in `[0, 1]`.
- **Lab state.** `PUT /v1/lab/state` leaves an omitted field unchanged; an explicit `null` clears
  `reward_preset` or `llm_mode`; `overrides` replaces the whole map. Overrides, the reward preset and
  the inspector take effect only while `enabled` is true, so an ordinary shopper always gets defaults.
- **Simulator playground.** `POST /v1/lab/simulator/run` runs up to four policies (`policies`: ids from
  the options call) against simulated shoppers: `variant` names the behaviour model, `requests` is 100
  to 20,000, `slate` 1 to 12, `pool` 2 to 60, `seed` makes the run repeatable. Every policy sees the
  same shoppers, candidate pools and random numbers, so differences are differences between policies.
  The answer is a Lab document with cumulative expected clicks, cumulative regret against a ranking by
  the simulator's true attraction, and a per-request table. Everything in it is simulated and labelled
  so. The world is read from `artifacts/sim/` (built by `reco sim report`); a request never fits one.
- **LLM layer.** `LlmStatus.providers` always lists all fifteen providers; one without a key has
  `configured: false` and is never called. `health` is the outcome of the last call to a provider
  (status code and error class, never provider text) and is `null` until there has been one.
  `budgets` and `cache` are `null` on a deployment that runs without the LLM layer.
  `POST /v1/lab/llm/test` sends one tiny prompt to one provider (`provider`), or to every configured
  one when it is omitted, and counts against the daily budget. The assistant never changes the cart:
  `AssistantResponse.cart_suggestions` lists what it proposes, and the page adds a suggestion with
  `POST /v1/cart/lines` when the shopper confirms it. Assistant errors: 400 (bad conversation, unknown
  provider, key without a provider, provider not configured and no key), 429 (rate limit or daily
  budget), 502 (no provider answered), 503 (no provider configured). `ItemTrace.explanation` is a
  sentence in `light` and `full` mode (a template until the model's sentence is cached) and `null` in
  `off`. See `docs/llm.md`.
- **Suggestion links** are frontend paths: `/p/{id}` for a product, `/c/{category_id}` for a category,
  `/search?q=...` for a brand or a query.
- **Attribution is verified.** A `request_id` sent with an event, a cart add or a wishlist add is kept
  only if that request was really served to the same visitor; otherwise the action is still recorded,
  without the attribution. `seen` is accepted once per request and position.
- **Browser events.** `/v1/events` accepts `seen`, `click` and `dwell`. Other types in a batch are
  ignored, because the cart, wishlist and order endpoints record them server-side.
- **Recommended listings are stable for a day.** For one visitor, filter and day, `sort=recommended`
  returns one order across pages. The first 48 positions (or two pages, if larger) are sampled by the
  exploration layer and logged with propensities; later positions follow by score and are logged with
  `sampled: false`.
- **Lab compare logs nothing.** Its slates are not shown in the store, so they never enter the event log.
- **The policy-selection bandit.** On a surface owned by a running selector of `configs/bandits.yaml`
  (the shipped file gives it `home_for_you`), a logged request with no explicit policy and no running
  experiment is served by the arm the bandit draws. `RecResponse.policy` names that arm. The impression's
  `context_snapshot.bandit` holds `{id, arm, propensity, probabilities, algorithm, updates}`. Rewards are
  counted by the serving process itself once an impression is older than the selector's window; there is
  no endpoint that changes the state. Its current state is the last section of `/v1/lab/docs/bandits`.
- **Champion / challenger rollouts.** Defined per surface in `configs/rollout.yaml`; no endpoint changes them.
  They apply last: explicit policy, then a running experiment, then the bandit, then a canary, then the surface
  default. Crawlers, internal requests and unlogged requests take no part, and `GET /v1/items` is not covered.
  In a **canary**, a fixed share of visitors (sticky per visitor and surface) is served the challenger, so
  `RecResponse.policy.id` can differ from the surface default; every impression decided by a running canary carries
  `context_snapshot.rollout` = `{surface, mode, arm, challenger, share, outcome}` with `arm` `challenger` or
  `champion` and `outcome` `served`, `degraded` (the challenger fell back) or `failed` (it raised and the champion
  served the request). A canary that crosses its error-rate or latency limit turns itself off for the life of the
  process. In a **shadow**, the visitor is served the champion exactly as without it; the challenger's slate for the
  same context is computed afterwards on a worker thread and stored in the table `events_shadow`
  (`live_request_id` names the impression it mirrors), never in `events_impression`, and never shown.
  Status is the `rollout` section of `/v1/lab/docs/monitors`. See `docs/mlops.md`.
- **Experiments are read-only in the API.** They are defined in `configs/experiments.yaml`; the two
  endpoints report definitions (never the salt), visitors exposed per logged variant (`arms`: the
  variants, plus `holdout`, or the single arm `interleaved`), the sample-ratio check (`srm.checked`
  is false while an expected count is below 5) and, per experiment, a metric table. In
  *ExperimentMetric*, `ci_*` and `p_value` are fixed-horizon and `av_*` are always-valid; fields are
  `null` while there is too little data. `caveat` is always "Illustrative only: far too little
  traffic" for real visitors and must be shown next to any live number. `/v1/lab/docs/experiments`
  returns the stored simulated document with one more section, `live`, built from the same data.
  A visitor in a running experiment is served the variant's policy, so `RecResponse.policy.id` can
  differ from the surface default; for an interleaving experiment it is `interleave:<experiment id>`.
  A Lab override always wins over an experiment. See `docs/experiments.md`.
- **What an impression logs for experiments.** `experiment_id` and `variant`; for an interleaved
  rail `interleave_teams` (team per position and both source slates) and slate rows with
  `sampled: false` and no propensity. For the position-bias intervention: `position_randomized`,
  `context_snapshot.position_swap` (`designated, rate, log_prob` and, when designated,
  `pair, swapped, n_pairs, swap_prob`), and `drawn_position` on the two rows that traded places.
  Slate rows are always in displayed order; a propensity belongs to the position the item was drawn
  at, so undo a swap before recomputing a slate's probability.
- **Empty rails.** A surface with nothing to show returns `items: []` (and `bundles: []`) with status 200.
