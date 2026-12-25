# Build log

The task checklist lives in `PLAN.md` section 16. This file records what was actually built,
what was measured, where the build deviated from the plan, and what is still open.

## Needs the user

| # | Item | Why it cannot be done for you | Needed by |
|---|---|---|---|
| 1 | Accounts for the live demo (Vercel, Neon, and one API host) | Creating accounts and entering credentials is yours to do | Deployment |
| 2 | Free about 60 GB of disk | The full local MLOps stack (Kafka, MLflow, Dagster, Grafana images) will not fit in 20 GB | Stage 8 |
| 3 | Purpose of the empty `Semantic Models` folder | Unknown; left untouched | Any time |

## Decisions log

| Date | Decision | Source |
|---|---|---|
| 2026-12-25 | Multi-category store; $0 live demo; 3+ month scope; LLM layer with off / light / full modes | User |
| 2026-12-25 | Store name RecommendStore; product photos mandatory; Colab via Google AI Pro (724.98 units shown) | User |
| 2026-12-25 | Public GitHub repo, push after each stage | User |
| 2026-12-25 | Train locally on the RTX 3050 with `torch 2.14.1+cu126`; every GPU job also ships as a Colab notebook | Claude (driver 566.07 does not support the cu132 builds) |
| 2026-12-25 | Review text (26 GB raw) is extracted by a Colab notebook, not locally | Claude (20 GB free disk) |

## Measured facts

| Date | Fact |
|---|---|
| 2026-12-25 | Raw sizes for the eight departments: metadata 7.8 GB, reviews 26.0 GB, 5-core ratings 1.0 GB, 0-core ratings 4.5 GB (HTTP `Content-Length`) |
| 2026-12-25 | 5-core rating CSV columns: `user_id, parent_asin, rating, timestamp` (milliseconds) |
| 2026-12-25 | Metadata `price` is a float or null; `bought_together` is null |
| 2026-12-25 | Download speed from the dataset server: about 4.3 MB/s |

## Stage notes

### Stage 0: Foundations

In progress.
