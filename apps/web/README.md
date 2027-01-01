# RecommendStore web

The storefront and the Lab for RecommendStore: a Next.js App Router app that talks to the FastAPI
gateway in `apps/api`. The design system follows `PLAN.md` section 5; the API contract is
`docs/api-contract.md` and `apps/api/recoapi/schemas.py`.

## Run it

```bash
cd apps/web
npm install
cp .env.example .env.local     # optional: API_URL defaults to http://localhost:8000
npm run dev                    # http://localhost:3000
```

| Script | What it does |
|---|---|
| `npm run dev` | Development server (Turbopack). |
| `npm run build` | Production build. Does not need the API: every page that needs data fetches it in the browser. |
| `npm run start` | Serve the production build. |
| `npm run lint` | ESLint (`eslint-config-next`, core web vitals + TypeScript). |
| `npm run typecheck` | `next typegen && tsc --noEmit`. `next typegen` writes the route types (`PageProps`, `LayoutProps`) that the pages use. |
| `npm test` | Unit tests of the plain modules in `src/lib` and `tour` (`*.test.mjs`), with Node's own test runner; Node 24 reads the TypeScript files directly. |
| `npm run tour` | Records a captioned walk through the running site (`tour/record.mjs`): a video, its caption track and a short preview animation, into the git-ignored `artifacts/tour/`. Needs the site running and `ffmpeg` on the PATH; see `docs/demo.md`. |
| `npm run e2e` | Playwright tests in `e2e/` against the running site, at desktop and phone size, in the installed Chrome (no browser download). Needs the API on port 8000: the real catalog locally, or the made-up one (`reco serve demo`), which is what CI starts. `e2e/store.ts` holds the few values that differ between the two. Each test is a new anonymous visitor: it shops from search to a demo order and checks that no page scrolls sideways. |

The browser never calls the API host directly. `next.config.ts` rewrites `/api/:path*` to
`${API_URL}/:path*`, so every request is same-origin (`/api/v1/...`) and the visitor cookie is a
first-party cookie. `API_URL` is read when the server starts.

With the API down, pages still render: data regions show an error state with a retry, rails are
simply absent, and a banner says the API is not responding.

## Stack

Next.js 16 (App Router, `cacheComponents`), React 19, TypeScript strict, Tailwind CSS v4, Radix
primitives (the `radix-ui` package) wrapped in `src/components/ui`, TanStack Query v5,
Zustand, Geist and Geist Mono from the `geist` package (bundled, no font CDN), Recharts for the
Lab charts, `lucide-react` icons. No analytics SDK, no UI kit, no animation library: the one
entry animation (a rail fades and rises 8px when scrolled to) is CSS, started by `useRevealed`.
Geist Mono is not preloaded; it is fetched when a page shows monospaced text.

Because `cacheComponents` is on, each route is a small Server Component `page.tsx` (static
metadata, a `<Suspense>` boundary) that renders a colocated client view. Client views that read
`params` or the query string sit inside that boundary.

## Structure

```
src/
  app/                    routes
    page.tsx, _home/      home
    d/[dept]/             department listing
    c/[categoryId]/       category listing
    search/               search results
    p/[id]/               product page (gallery, buy box, bundle, similar, reviews)
    cart/, checkout/      cart page and demo checkout (no card fields)
    orders/, orders/[id]/ order history and confirmation
    wishlist/, account/, compare/
    about/, privacy/, data-attribution/
    lab/                  the Lab: overview, policies, personas, compare, leaderboard,
                          docs/[kind], llm, assistant
    error.tsx, not-found.tsx
  components/
    ui/                   owned primitives: button, input, dialog, popover, select, ...
    layout/               providers, header, footer, search box, theme toggle
    product/              product image, tile, grid, rating, wishlist and compare buttons
    rec/                  RecRail (the one rail component), scroller, inspector
    cart/                 cart drawer, add-to-cart sheet, cart rows and totals
    listing/              filter bar, pagination, the shared listing view
    lab/                  Lab bar, Lab nav, charts, generic document renderer
    states/               empty, error and loading states
  lib/
    api/types.ts          the API schemas, mirrored 1:1 by hand
    api/client.ts         one typed function per endpoint, ApiError
    api/keys.ts           TanStack Query keys
    api/hooks.ts          queries and mutations (invalidation, optimistic cart and wishlist)
    tracking.ts           outcome events (see below)
    rec.ts                request_id + position plumbing for attribution
    store/                Zustand: ui (drawer, sheet, toasts), compare, recently viewed
    format.ts, utils.ts, theme.ts, theme-script.ts, lab.ts
```

When `schemas.py` changes, change `src/lib/api/types.ts` in the same order, then `client.ts` if an
endpoint was added.

## Recommendation rails

Every recommendation surface renders through `components/rec/rec-rail.tsx`. It shows the title
the API sent (never a made-up one), a quiet caption naming the policy and version, a "trained on
simulated data" tag when `simulated_training_data` is true, and nothing at all when the response
has no items and no bundles. When the Lab inspector is on, the API attaches a trace to each item
and the tile shows a "why?" chip.

## Tracking contract

Implemented in `src/lib/tracking.ts`. The browser sends three event types to
`POST /api/v1/events`; the rest are recorded by the server.

| Event | When | Fields |
|---|---|---|
| `seen` | A recommended tile has been at least 50% visible for 1 continuous second. Sent once per `(request_id, item_id)` per page load. Only tiles that belong to a recommendation response are observed. | `item_id`, `request_id`, `position` |
| `click` | A product tile link is followed. | `item_id`, plus `request_id` and `position` when the tile came from a recommendation (both `null` otherwise) |
| `dwell` | The visitor leaves a product page: on client navigation or `pagehide`. Sent once per visit; time spent with the tab in the background is not counted. | `item_id`, `dwell_ms` (capped at 3,600,000), plus `request_id` and `position` when the page was reached from a recommendation |

- **Attribution across navigation.** A click on a recommended tile opens `/p/{id}?rid={request_id}&pos={position}`.
  The product page reads those two values and passes them to `POST /v1/cart/lines`,
  `POST /v1/wishlist` and the `dwell` event, so the server can credit the recommendation.
  Bundles send `request_id` with `position: null` (a bundle has no slot position).
- **Server-side events.** `add_to_cart`, `wishlist`, `purchase` and `remove` are not sent by the
  browser. The cart, wishlist and order endpoints record them; the browser only supplies
  `request_id` and `position` in those request bodies.
- **Batching.** Events queue in memory and are flushed every 3 seconds, as soon as 20 are queued,
  and on `visibilitychange` (hidden) and `pagehide`. Each flush is one `fetch` with
  `keepalive: true` and `credentials: "include"`, at most 100 events per request.
- **Failure.** Tracking never surfaces an error. A batch that fails with a network error or a 5xx
  is retried once; a 4xx batch is dropped.
- **Not tracked.** Lists on `/lab/compare` and products shown by the assistant are not logged as
  impressions: they are not served recommendation slates.

## Images

Product photos are hotlinked from the dataset's image host. They render as plain `<img>` (the
Next image optimiser is off) with `loading="lazy"`, `decoding="async"` and
`referrerPolicy="no-referrer"`, inside a reserved square so nothing shifts. A dead link becomes a
neutral placeholder.

The image host serves any photo at a smaller size when the address asks for one, and never
enlarges. `lib/photo.ts` writes those addresses: a tile, a thumbnail and the main product photo
each pass `sizes` to `ProductImage`, which then offers the browser a `srcset` from 96 to 1500
pixels, and the browser fetches the width that fits the screen (a tile photo is 5 to 20 KB instead
of 40 to 90 KB). An address the rule does not recognise (the made-up catalog's inline pictures,
another host) is used as it is, and a sized address that fails is tried once more at the plain one.

The first four tiles of a grid load their photo at once (they are on screen when a listing
opens) and the first two ask for it at high priority; the rest are lazy. On a product page the web
server asks the API for the product's title and main photo (`GET /v1/items/{id}/summary`, which
takes no visitor) and puts a `<link rel="preload">` with the same `srcset` in the HTML, so the
browser fetches the photo while the scripts load instead of after them. Listing, search and product
pages add a preconnect to the photo host, which the web server learns from a department's cover
photo (`PhotoHostHint`); `NEXT_PUBLIC_IMAGE_ORIGIN`, when set, adds it to every page.

## First requests

Every request waits for `GET /v1/session`, which creates the visitor's cookie. A one-line script
in the document head (`lib/session-start.ts`) starts that request before the page's scripts have
arrived, and the first session query takes its answer; if it failed, the query fetches as usual.

A second script (`lib/listing-start.ts`) does the same for a listing's products. On a department
or category page opened without filters, sort or page in its address, it waits for the session,
asks for the first page of products and then for the photos of the first two tiles, all while the
page's scripts are still on their way. The listing's first request takes that answer instead of
fetching, so the products are asked for once (one logged request, as before). The script and the
listing build the request from the same function (`lib/listing-request.ts`), and the answer is
handed over only to exactly that request; anything else (a filter, another page) fetches as usual.

Listing and department pages get their name and breadcrumb from the web server (the catalog
tree, no visitor), so the heading is in the first HTML and nothing moves when the products arrive.
A listing draws its grid from a deferred copy of the answer (`useDeferredValue`), so React builds
the 24 tiles in short slices and the page stays responsive meanwhile.

## Charts

Lab charts (`components/lab/charts.tsx`) use Recharts with a fixed eight-colour categorical
palette defined as `--viz-1` to `--viz-8` in `globals.css`, one set per theme. A ninth series gets
a neutral "other" colour rather than a generated hue, and scatter plots colour at most three
groups before the rest share "Other". Every chart has a legend, a hover tooltip and a "Show data"
table view.

Four light-theme chart colours (orange, aqua, yellow, pink) are below 3:1 against the white
background. The palette validator reports that as a warning which obliges a legend and a table
view; both are on every chart. The dark palette is at 3:1 or better throughout.

## Accessibility checks

Two automated checks, and what each one covers:

- `tests/unit/test_design_contrast.py` (repository root, runs in CI): computes the WCAG contrast
  ratio for every pair of design tokens the components may combine, in both themes. Text pairs must
  reach 4.5:1; control boundaries, the focus ring and the "photo unavailable" glyph 3:1. It also
  scans the components for what the tokens cannot guarantee: accent text on `surface-2` (4.37:1 in
  the light theme), translucent status fills under text, and colours written into a component
  instead of taken from a token.
- `e2e/a11y.spec.ts` (needs the running site; CI runs it on the demo store): axe-core's WCAG 2.x level A and
  AA rules on 13 pages (home, department, search, product, cart, wishlist, orders, about and five
  Lab pages), in the light and the dark theme, on the desktop and the phone project. Contrast is
  measured on the rendered page there, which covers nested backgrounds the token test cannot see.
- `e2e/reading.spec.ts` (same setup): what a screen reader is given, read from the accessibility
  tree of 15 pages. A title of its own per page, exactly one h1, no skipped heading level, one
  banner, main and footer, every navigation named and no two alike, axe's structural rules (which
  are not WCAG-tagged, so the scan above does not run them); a product tile, its rating and a
  bundle's price read out in words; the cart's two dialogs named, taking focus and giving it back
  to the control that opened them; the save button's pressed state; a title change on a page
  change made in the browser. It is not a session with a screen reader: nobody has listened to
  these pages.

## Visual regression

`e2e/visual.spec.ts` compares the first screen of six pages (home, a listing sorted by price, a
product, the cart and the checkout with one product, the Lab; plus the home page in the dark theme)
with baselines in `e2e/__screenshots__/`, at desktop and phone size. The baselines are of the
made-up demo catalog: it is the only catalog whose pictures may be committed and the only one that
is the same on every machine. Recommendation rails are sampled on every request, so they are
masked. Against the real catalog the tests are skipped.

There is one baseline set per operating system, because text is rasterised differently on each.
To refresh the set for your system, start the demo store and a production build, then run
`UPDATE_VISUAL=1 npx playwright test e2e/visual.spec.ts --update-snapshots`. The Linux set that CI
compares against is made by CI itself: run the CI workflow by hand with `update_visual` ticked,
download the `visual-baselines-linux` artifact, look at the pictures, and commit them.

Status badges use opaque wash tokens (`--success-wash`, `--sale-wash`, `--warning-wash`), so a
badge has the same contrast on every surface. An automated scan finds a subset of accessibility
problems: hover and focus states, open menus and dialogs, and screen-reader behaviour are not
covered by it. Keyboard use is covered by `e2e/keyboard.spec.ts`, and the structure a screen
reader reads by `e2e/reading.spec.ts`.

## Assumptions about the API

The API was not running while this app was built, so these are read from the contract and need
confirming against the real server.

1. Every query waits for `GET /v1/session` to settle, so the visitor cookie exists before any
   other request is made.
2. Lab state is read from `Session.lab`. `GET /v1/lab/state` has a client function but is not polled.
3. `PUT /v1/lab/state`: a field that is left out is unchanged; an explicit `null` for
   `reward_preset` or `llm_mode` clears it; `overrides` replaces the whole map.
4. Setting an override from the Policies page also sends `enabled: true`. Whether overrides apply
   while `enabled` is false is the server's decision.
5. Tile positions on listings are 0-based: `(page - 1) * page_size + index`. `RecItem.position` is
   sent back exactly as received.
6. `sort=recommended` is the default on listings and search and is sent explicitly.
7. `Suggestion.href` is a frontend path starting with `/`; anything else falls back to `/search?q=`.
8. Facet values: `departments[].value` is a department slug, `categories[].value` a category id,
   `ratings[].value` a number of stars.
9. `GET /v1/categories` without `dept` returns the whole tree (used for breadcrumbs).
10. `Bundle.discount_pct` is not used for display; the percentage is computed from
    `savings / list_total`.
11. In Lab documents, bar `errors` are absolute `[low, high]` bounds and the `percent` format
    takes fractions (0 to 1).
12. `CompareResponse.overlap_at_k` is shown as the API sends it; the count of shared items is
    computed in the browser from the two lists. The surfaces `pdp_similar`, `pdp_bundle` and
    `atc_goes_with` require an anchor `item_id`.
13. `Persona.top_departments` holds department slugs; a value that is not a known slug is shown as is.
14. `GET /v1/lab/leaderboard` answering 404 is treated like a Lab document that has not been
    generated yet.
15. The health check is at `/healthz` on the API root, so it is called as `/api/healthz`.
