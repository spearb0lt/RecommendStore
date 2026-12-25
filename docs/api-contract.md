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
| POST | `/v1/session/reset-history` | | *Session* | Deletes this visitor's events, cart and wishlist |

## Catalog and search

| Method | Path | Query | Returns |
|---|---|---|---|
| GET | `/v1/departments` | | `DepartmentOut[]` |
| GET | `/v1/categories` | `dept` (optional) | `CategoryNode[]` (tree) |
| GET | `/v1/items` | `dept, category_id, brand (repeatable), min_price, max_price, min_rating, sort, page, page_size, facets (bool)` | *ItemPage* |
| GET | `/v1/items/{id}` | | *ItemDetail* (404 if unknown) |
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

Surfaces: `home_for_you, home_because_viewed, home_trending, home_new, listing_recommended,
pdp_similar, pdp_bundle, atc_goes_with, cart_complete, cart_shipping_filler, cart_bundles,
checkout_addons, wishlist_more, order_next, search_rerank, empty_state`.

`pdp_bundle` and `cart_bundles` fill `bundles`; the others fill `items`. A rail with zero items must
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
| GET | `/v1/lab/llm` | | *LlmStatus* |
| POST | `/v1/lab/llm/test` | *LlmTestRequest* | *LlmTestResponse* (409 when LLM mode is `off`) |
| POST | `/v1/lab/assistant` | *AssistantRequest* | *AssistantResponse* (409 unless LLM mode is `full`) |

`kind` for `/v1/lab/docs/{kind}` is one of `ope, bandits, presets, experiments, simulator,
model_cards, data_card, ablation, cold_start, complements, health`. Each returns `{kind, generated_at, data}`; `data` is
described in `docs/lab-documents.md`. A document that has not been generated yet returns 404, and
the UI shows a "not generated yet" state.

## Ops

`GET /healthz` (*Health*), `GET /readyz`, `GET /metrics` (Prometheus text).

## Conventions that the shapes alone do not say

- **Positions are 0-based.** `RecItem.position` is the index in the slate. In a paged listing the
  position of a tile is `(page - 1) * page_size + index`; send it back unchanged in events.
- **Percentages and fractions.** `Bundle.discount_pct` is a percentage (`5.0` means 5%).
  `CompareResponse.overlap_at_k` and `jaccard` are fractions in `[0, 1]`.
- **Lab state.** `PUT /v1/lab/state` leaves an omitted field unchanged; an explicit `null` clears
  `reward_preset` or `llm_mode`; `overrides` replaces the whole map. Overrides, the reward preset and
  the inspector take effect only while `enabled` is true, so an ordinary shopper always gets defaults.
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
- **Empty rails.** A surface with nothing to show returns `items: []` (and `bundles: []`) with status 200.
