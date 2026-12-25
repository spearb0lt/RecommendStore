# Demo mode: the store on a made-up catalog

The real catalog is derived from Amazon Reviews 2023, which has no stated licence, so nothing
derived from it is in this repository: no products, no interactions, no model weights. A clean
clone therefore has nothing to show. Demo mode is the answer to that. It runs the same API and the
same storefront over a small generated catalog, from the repository alone.

```bash
uv sync                                          # core + dev; the training group is not needed
uv run python -m reco serve demo --port 8000     # builds the demo store in a few seconds, then serves it
cd apps/web && npm ci && npm run dev             # http://localhost:3000
```

It needs no dataset, no artifacts, no Postgres, no Docker and no keys.

## What it is

| | Demo mode | The real store |
|---|---|---|
| Catalog | 240 made-up products in 3 departments, drawn placeholder pictures | 48,000 products in 8 departments, product photos |
| Interactions | generated: 600 shoppers in 6 taste groups, products bought in planted pairs | Amazon Reviews 2023, global temporal split |
| Models | the ten that fit from interactions alone, fitted at start-up (about 2 s) | the full zoo, tuned and evaluated |
| Database | a throwaway SQLite file, new on every start | Postgres |
| Lab documents (leaderboard, OPE, RL, ...) | none: they are measured results and do not ship | built by the evaluation commands |
| LLM features | off | three modes |
| Experiments, bandits, rollouts | none configured | from `configs/` |

The API says which one it is: `/healthz` reports `dataset_version: "synthetic"`, and the storefront
shows a notice on every page while that is the case.

## What it is not

A result. Every product, price, rating, review and shopper in demo mode is generated, and nothing
measured on it says anything about the models. The planted structure is deliberately easy: a
product's companion is bought with it in the same basket almost every time, so any sound
recommender finds it. That makes the demo a check that the whole path works (retrieval, merging,
re-ranking, exploration, logging, bundles, the storefront), not a benchmark.

## How it is built

`reco/data/synthetic.py` holds the generator the test suite has always used (`make_dataset`,
`make_catalog_frames`) and the demo dressing on top of it:

- `dress_for_demo` replaces what a visitor reads and looks at: product names that follow the
  category ("Cobalt Ceramic Speaker 120" in Electronics > Audio > Speakers 3), drawn pictures
  embedded as `data:` addresses (no image host), and prices in a narrow band. Item ids, categories
  and interactions are untouched. Each product's second feature line names its planted companion,
  so a reader can check a "goes well with" rail against the truth.
- `make_dataset(extras=0.5)` puts a third item in half the baskets, so a product has more than one
  companion. With exactly one, a bundle disappears whenever the exploration layer leaves that one
  item out of a draw.
- `demo_reviews` writes three reviews per product. Each says it is generated.

`apps/api/recoapi/demo.py` assembles the app: it fits the models on the catalog's view of product
types, loads the catalog and reviews into SQLite, defines six demo shoppers (one per taste group)
and calls the same `create_app` as the real server. Policies whose model is not among the ten are
listed in the Lab as not loaded, and their surfaces fall back, exactly as on a deployment that
lacks a model.

Two properties of the generated data were tuned for the demo and are not properties of the real
catalog: prices sit in a band of 19.99 to 43.99, because a bundle's add-ons may cost at most one
and a half times its anchor; and baskets carry the extra item described above.

## What it is used for

- **A first look from a clean clone**, without running the data pipeline.
- **Browser tests in CI.** The `e2e` job in `.github/workflows/ci.yml` builds the storefront, starts
  the demo store and runs the Playwright suite against it: the shopping flow from search to a demo
  order, keyboard use, and axe-core's WCAG A and AA rules on 13 pages in both themes at desktop
  and phone size. The same suite runs locally against the real catalog; `apps/web/e2e/store.ts`
  holds the three values that differ (a misspelt query, a query with many results, a product
  address).

Tests: `tests/unit/test_synthetic_demo.py` (the dressing) and `tests/integration/test_demo_app.py`
(the assembled app over HTTP).
