# Data card: RetailRocket (benchmark)

Checked on 2026-12-25 against the dataset's Kaggle metadata and the downloaded archive. Numbers under
"Measured" come from `data/benchmarks/retailrocket/manifest.json`, written by the loader on this machine.

## What it is and why it is here

An anonymised event log of an e-commerce site: views, add-to-carts and transactions over 4.5 months in 2015.
PLAN.md section 6.3 uses it as the benchmark for the SQN-style sequential reinforcement-learning model, and it
is small enough for a 4 GB GPU. Item IDs and all item properties except the category are hashed, so models
trained on it appear in the Lab leaderboard as benchmark results and are never served in the store.

## Source

| | |
|---|---|
| Page | https://www.kaggle.com/datasets/retailrocket/ecommerce-dataset (version 2) |
| Licence | CC BY-NC-SA 4.0: non-commercial, share-alike, attribution |
| Download | `https://www.kaggle.com/api/v1/datasets/download/retailrocket/ecommerce-dataset` redirected to the archive without a login on 2026-12-25. If that changes, download `archive.zip` from the page by hand (needs a Kaggle account) and pass it with `--archive` |
| Archive | `archive.zip`, 304,719,974 bytes, SHA-256 `5dc06173eaa4a4d3b0a5f6afc4daffb0218d95e409aaacba5fdaa0214eacf2a2` |

| File in the archive | Bytes | Columns |
|---|---:|---|
| `events.csv` | 94,237,913 | `timestamp`, `visitorid`, `event`, `itemid`, `transactionid` |
| `category_tree.csv` | 14,454 | `categoryid`, `parentid` |
| `item_properties_part1.csv` | 484,315,749 | `timestamp`, `itemid`, `property`, `value` |
| `item_properties_part2.csv` | 408,929,907 | `timestamp`, `itemid`, `property`, `value` |

The publisher states 2,756,101 events (2,664,312 views, 69,332 add-to-carts, 22,457 transactions) from
1,407,580 visitors. The downloaded `events.csv` matches all five figures exactly.

## How it is prepared

`uv run reco data bench-retailrocket` downloads the archive, converts it and deletes the raw files
(`--keep-raw` keeps them). Code: `reco/data/benchmarks/retailrocket.py`.

- Events: `view` to `view`, `addtocart` to `cart`, `transaction` to `purchase`. `timestamp` is already Unix
  milliseconds.
- Category: the item's `categoryid` property in force at the event time. The property files are a change log,
  so this is an as-of join; an event that precedes the item's first snapshot gets the first known category.
  Only the `categoryid` rows are read, straight from the zip; the 0.9 GB of property files is never unpacked.
- Sessions: the source has none. A new session starts after 30 minutes of inactivity by the same visitor.
- Exact duplicate rows are dropped.
- Split: one global temporal cut for all users at the 80% and 90% quantiles of event time.
- `price`, `brand` and `category_code` are null: the source hides them.

Output: `data/benchmarks/retailrocket/events.parquet` in the common event schema documented in
`reco/data/benchmarks/__init__.py`, `categories.parquet` (the category tree) and `manifest.json`.

## Measured

| | |
|---|---:|
| Raw rows | 2,756,101 |
| Exact duplicates dropped | 460 |
| Events kept | 2,755,641 |
| Views / carts / purchases | 2,664,218 / 68,966 / 22,457 |
| Visitors | 1,407,580 |
| Items | 235,061 |
| Derived sessions | 1,761,675 |
| Sessions with a cart / with a purchase | 43,924 / 14,297 |
| Period | 2015-05-03 to 2015-09-18 |
| Events with a category | 90.7% |
| Categories in use / rows in the tree | 1,148 / 1,669 |
| Events per visitor: median / 90th percentile / maximum | 1 / 3 / 7,757 |
| Events per session: median / 90th percentile | 1 / 2 |
| `events.parquet` | 33.7 MB |

| Split | From | To | Events | Visitors |
|---|---|---|---:|---:|
| Train | 2015-05-03 | 2015-08-17 | 2,199,524 | 1,121,163 |
| Validation | 2015-08-18 | 2015-09-01 | 270,633 | 154,020 |
| Test | 2015-09-02 | 2015-09-18 | 285,484 | 163,769 |

## Things to know before using it

- Most visitors are seen once: the median visitor has one event. Sequential models need a minimum session or
  history length, and the filter that is applied must be reported with every result.
- One visitor has 7,757 events, far outside the rest (90th percentile: 3), which may be automated traffic.
  Nothing is removed here; a cap, if used, belongs to the experiment and must be stated.
- Sessions are derived, not observed. Results are comparable with other work only under the same session rule.
- A purchase does not always have a cart event: 2,365 of the 14,297 derived sessions with a purchase (16.5%)
  have no cart event in the session, and 2,225 of the 21,270 purchased visitor-item pairs (10.5%) have none
  at all.
- 9.3% of events have no category because the item never appears in the property files.
- The licence forbids commercial use and requires derived work to carry the same licence. The data and
  anything trained on it stay out of the repository (`data/` and `artifacts/` are gitignored).

## Not verified

- The publisher's description of the collection process (site, sampling, bot filtering) was taken from the
  dataset card and not checked against any other source.
