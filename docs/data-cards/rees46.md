# Data card: REES46 (benchmark)

Checked on 2026-12-25 against the Kaggle metadata of both datasets, the REES46 file server and a streamed
prefix of the October 2019 file. This card covers two datasets from the same publisher with the same columns:
the multi-category store (one month, prepared in Colab) and its small electronics-store sibling (prepared on
this machine).

## What it is and why it is here

Event logs with a full funnel (view, cart, purchase), sessions, brand, category and price. PLAN.md section
6.3 uses them for the multi-task ranker and for calibrating the simulator's funnel rates. Product IDs are
anonymous, so models trained here are benchmark results in the Lab and are never served in the store.

## Source

| | Multi-category store | Electronics store |
|---|---|---|
| Page | https://www.kaggle.com/datasets/mkechinov/ecommerce-behavior-data-from-multi-category-store (version 8) | https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-electronics-store |
| Size | 14,675,375,250 bytes unpacked for October and November 2019; archive 4.29 GB | `events.csv` 105,762,287 bytes; archive 21,264,160 bytes |
| Download without login | Monthly files at `https://data.rees46.com/datasets/marketplace/<YYYY>-<Mon>.csv.gz` | `https://www.kaggle.com/api/v1/datasets/download/mkechinov/ecommerce-events-history-in-electronics-store` |

Licence. Kaggle's licence field for the multi-category dataset reads "Data files © Original Authors". The
dataset card says: "You can use this dataset for free. Just mention the source of it: link to this page and
link to REES46 Marketing Platform." No standard licence is named. Any use therefore links the Kaggle page and
https://rees46.com; the loader writes both into `manifest.json`.

Monthly files on the file server (HTTP `Content-Length`, compressed; the server accepts range requests):

| Month | Bytes |
|---|---:|
| 2019-Oct | 1,741,928,540 |
| 2019-Nov | 2,890,421,023 |
| 2019-Dec | 2,951,549,375 |
| 2020-Jan | 2,390,063,923 |
| 2020-Feb | 2,347,087,112 |
| 2020-Mar | 2,417,362,205 |
| 2020-Apr | 2,929,933,389 |

Columns (header read from the stream): `event_time` (for example `2019-10-01 00:00:00 UTC`), `event_type`,
`product_id`, `category_id`, `category_code`, `brand`, `price`, `user_id`, `user_session`.

## How it is prepared

Code: `reco/data/benchmarks/rees46.py`. The same conversion runs in three places:

- `notebooks/03_rees46_month.ipynb` downloads one month in Colab (October 2019 by default, the smallest),
  converts it, keeps a 20% user sample and deletes the raw file. Only `events.parquet` and `manifest.json`
  come back, to `data/benchmarks/rees46/`. A month is several GB unpacked, which this machine's disk does not
  allow.
- `uv run reco data bench-rees46 --csv <file> --name rees46_electronics` converts the electronics file locally.
- `rees46.build()` accepts any CSV or CSV.GZ with these columns.

Rules:

- `event_type` is kept as published (`view`, `cart`, `remove_from_cart`, `purchase`); rows with another value
  are dropped and counted.
- `event_time` is parsed as UTC into milliseconds. `product_id` becomes `item_id`.
- `user_session` becomes a dense `session_id`; rows without a session are dropped and counted.
- Exact duplicate rows are dropped.
- Users are sampled, never events: a user is kept when `(user_id * 2654435761 mod 2^32) mod 100 < pct`, with
  all of that user's events, so sessions and funnels stay intact and the sample is reproducible from the ID.
- `transaction_id` is null: the source has no order ID. Purchases within one session form one order.
- Split: one global temporal cut at the 80% and 90% quantiles of event time.

## Measured: electronics store (full file, 100% of users)

From `data/benchmarks/rees46_electronics/manifest.json`.

| | |
|---|---:|
| Raw rows | 885,129 |
| Rows without a session, dropped | 165 |
| Exact duplicates dropped | 652 |
| Events kept | 884,312 |
| Views / carts / purchases | 792,943 / 54,026 / 37,343 |
| Users | 407,237 |
| Products | 53,452 |
| Sessions | 490,398 |
| Sessions with a cart / with a purchase | 41,270 / 24,344 |
| Period | 2020-09-24 to 2021-02-28 |
| Events with a category / price / brand | 100% / 100% / 76.0% |
| Categories | 718 |
| Events per user: median / 90th percentile / maximum | 1 / 4 / 572 |
| `events.parquet` | 13.0 MB |

| Split | From | To | Events | Users |
|---|---|---|---:|---:|
| Train | 2020-09-24 | 2021-01-29 | 705,739 | 331,608 |
| Validation | 2021-01-30 | 2021-02-12 | 87,555 | 39,970 |
| Test | 2021-02-13 | 2021-02-28 | 91,018 | 40,986 |

## Measured: multi-category store (prefix only)

The full month has not been processed yet. The conversion was run on the first 6.29 MB of the compressed
October 2019 file (133,545 rows) with a 20% user sample: 27,018 events from 5,358 users, of which 26,166
views, 378 carts and 474 purchases. This confirms the header, the time format and the conversion, and nothing
about the month as a whole.

## Contradictions found in the sources

- The electronics dataset's card describes the period as October 2019 to February 2020. The file holds events
  from 2020-09-24 to 2021-02-28. The file is what the loader uses; the card's dates are wrong for this version.
- The multi-category card's column table says of `event_type` "Only one kind of event: purchase", while the
  same card lists four event types and the data contains at least three.
- The electronics file contains no `remove_from_cart` events.

## Things to know before using it

- A view-to-purchase funnel measured here is a property of this shop and period. Rates taken from it to
  calibrate the simulator are labelled as borrowed from REES46 wherever they are used.
- A purchase does not always have a cart event. In the electronics file 3,582 of the 24,344 sessions with a
  purchase (14.7%) have no cart event in the same session, and 1,488 of the 24,395 purchased user-product
  pairs (6.1%) have no cart event at all. A model of the funnel must not assume cart precedes purchase.
- The median user has one event; report the minimum history length used.
- The data and anything trained on it stay out of the repository (`data/` and `artifacts/` are gitignored).

## Not verified

- Row count of a full month. From the prefix (about 21,000 rows per compressed MB) October 2019 is estimated
  at 37 to 42 million rows, and a 20% user sample at roughly 100 MB of Parquet. Both are estimates until
  notebook 03 has run.
- Whether `remove_from_cart` occurs in October 2019. It did not occur in the prefix.
- The Colab runtime of notebook 03 (estimated at 15 to 30 minutes).
- Whether the `data.rees46.com` files are byte-identical to the Kaggle files of the same month. The header and
  the first rows agree with the Kaggle column list; the full files were not compared.
