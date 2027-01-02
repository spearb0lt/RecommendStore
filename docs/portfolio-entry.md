# Portfolio entry (draft)

A draft of the project page for the portfolio site, in the format of its other `_projects/*.md`
pages. It is not published: copying it into the portfolio repository is the owner's step. Every
number in it is taken from [report.md](report.md) or the [README](../README.md); when those
change, this changes with them.

Before it is published:

- **Picture.** The page needs `assets/img/project/recommendstore.jpg` in the portfolio repository
  (a screenshot of the home page or the Lab). Not made yet.
- **Category.** `recommender-systems` is new for the site; it has to be added to
  `display_categories` in `_pages/projects.md`, or the entry put under an existing category.
- **Links.** There is no live URL and no demo video yet. The line under "Links" names only what
  exists; add the others when they do.
- **Status.** The sentence "not deployed" stays until the store is.

What to copy starts below the line.

---

```markdown
---
layout: page
title: RecommendStore
description: A department-store storefront whose recommendations come from a switchable set of recommender policies, with full-catalog evaluation on a later time period, off-policy evaluation, a shopper simulator and an MLOps stack.
img: assets/img/project/recommendstore.jpg
importance: 1
category: recommender-systems
tags: [recommender-systems, learning-to-rank, bandits, off-policy-evaluation, reinforcement-learning, mlops, fastapi, nextjs, onnx]
---

**Links:** [GitHub repository](https://github.com/spearb0lt/RecommendStore) and the [technical report](https://github.com/spearb0lt/RecommendStore/blob/main/docs/report.md)

> Ranking the whole catalog of 48,000 products for 50,000 users in a later period than anything the models saw, the full pipeline's ranker scores NDCG@10 **0.0159** (95% interval 0.0152 to 0.0166): **four times** the popularity baseline and **25% above** the best single model. A ranker over classical retrievers alone reaches 0.0134 and serves from a 512 MiB container.

RecommendStore is a working storefront (home, listings, search, product, cart, checkout, wishlist) on eight departments of Amazon Reviews 2023, where every recommendation rail is served by a policy that can be switched: popularity baselines, item-to-item models, latent-factor models, sequence models, a two-tower retriever, learned rankers, bandits, policies trained with reinforcement learning, and a generative retriever. A Lab view shows why each product was recommended and holds the analyses. The store is not deployed yet and has had no real visitors, so nothing below is a measurement of people.

## How it is evaluated

One cut in time for all users: models are fitted on the period before it and scored on the period after it, which is read once per model. A model ranks the whole catalog with the items a user already has removed, not the true item among a hundred sampled ones, and every row carries a 95% bootstrap interval. The function that is scored is the one the store serves, and the saved file is the one that was scored.

## What the measurements say

- **The learned ranker is the step that pays.** Merging fourteen retrievers does not beat the best single one (NDCG@10 0.0092 against 0.0110 for HSTU alone, intervals overlapping). A LambdaMART ranker over the merged candidates lifts that to 0.0140.
- **A ranker over seven classical retrievers is level with the best neural model** (0.0134 against 0.0127 for SASRec), with no neural network and no text vectors. That is the pipeline the small live profile serves.
- **Accuracy does not separate the classical models; coverage does.** Time-decayed popularity is level with the best item-to-item model on accuracy while recommending about a dozen products to everyone.
- **Only models that read product content reach a new product.** Every interaction-only model sits at the random level on products first seen in the test period.

## Decisions, not only predictions

The store never serves a fixed top K: an exploration layer samples the slate and logs the probability of what it showed, so the logs can be used for off-policy evaluation. The estimators (IPS, SNIPS, doubly robust and slate estimators) were first checked against a known truth in a simulator, and the write-up says where they fail: the error of importance sampling grows 110-fold from 20 to 48,000 actions, and under the store's own candidate rule no estimator tried is right, so its logs support evaluating policies that re-order the logged pool and nothing wider.

## What did not work

All of this is measured on simulated shoppers and labelled so in the code, the interface and the documents.

- **Reinforcement learning added one clear result and several negative ones.** A Top-K policy gradient for slates is robust across variants of the simulator. The reward presets did not do what their names say, and none beat the same model trained with no reward at all.
- **A language model did not improve the ranking.** Asked to re-order the top 20, it scored 0.231 against 0.239 without it.
- **The multi-task ranking architecture did not pay off** on the two tables it was tried on; gradient-boosted trees and simpler networks are equal or better.

## Serving and operations

The serving path has no PyTorch: NumPy, ONNX Runtime, FAISS and LightGBM behind a FastAPI gateway. The first container build was killed by the kernel within seconds under a 512 MiB limit; after a lock per model, preloading and allocator settings it starts at 340 MiB and peaks at 371 MiB under sustained load. Around it run an experiments platform with always-valid tests, a promotion gate, shadow and canary releases, an event stream into a warehouse, drift reports and dashboards, all with Docker Compose on a laptop. One closed-loop run is recorded end to end on simulated traffic: 2,966 requests without an error, a canary that held, and a promotion that the running process picked up.

## Limits

The store is not deployed, tuning budgets are not equal across models, the reinforcement-learning studies ran on a 3,000-product restriction of the catalog, and only the data build and sixteen of the models have been run again on a second machine from a clean clone (the rankers and the embedding models have not). The report lists the rest.
```

## CV lines

One line per area, each with its evidence in the repository:

- Built a recommender pipeline whose LambdaMART ranker over 14 retrievers scores NDCG@10 0.0159
  on a full-catalog ranking of 48,000 products for 50,000 held-out users in a later time period:
  4 times popularity and 25% above the best single model.
- Served it without PyTorch (NumPy, ONNX Runtime, LightGBM) from a 512 MiB container, peaking at
  371 MiB under load, behind a FastAPI gateway and a Next.js storefront.
- Logged exploration propensities at decision time and validated off-policy estimators against a
  known truth; showed where importance sampling fails at catalog scale.
- Compared reinforcement-learning policies with supervised and rule-based baselines over three
  seeds in nine variants of a shopper simulator, and reported the negative results.
- Ran the release loop locally: experiment platform with always-valid tests, promotion gate,
  shadow and canary releases, event stream, warehouse, drift reports.
