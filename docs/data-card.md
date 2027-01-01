# Data card: RecommendStore catalog and interaction log

Written by `reco data audit` from the processed files; edit the generator (`reco/data/datacard.py`), not this file. Every number below is an aggregate.

- Generated: 2027-01-01T13:02:06Z
- Dataset version: `41a308703b3f` (hash of the four Parquet files; built 2026-12-25T07:22:53+00:00)
- Source: Amazon Reviews 2023 (McAuley Lab, UC San Diego; https://amazon-reviews-2023.github.io/). The dataset page states no licence, so nothing derived from it at row level is committed to this repository: no Parquet, no embeddings, no model weights. This card holds aggregate counts only.

## 1. Headline counts

| Quantity | Value |
| --- | ---: |
| Departments | 8 |
| Items | 48,000 |
| Categories (three levels) | 919 |
| Users | 986,359 |
| Interactions (one per user and item) | 9,369,167 |
| Density | 0.0198% |
| First and last interaction | 1999-11-05 to 2023-09-04 |
| Users active in two or more departments | 788,225 (79.9%) |

## 2. How the slice was built

Rules (PLAN.md section 6.2): about 6,000 items per department; 70% taken from the most-reviewed items and 30% sampled from the rest (seed 7); an item needs a title, a positive price, a hi-res photo and a category path; interactions are kept for catalog items only; users need at least 5 of them.

Metadata stream, per department (candidates were over-selected, then filtered by the quality rules):

| Department | Metadata rows scanned | Candidates | Passed | No price | No hi-res photo | No category path | No title | Kept (head) | Kept (tail) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Beauty | 1,028,914 | 30,000 | 20,347 | 8,934 | 717 | 0 | 2 | 4,200 | 1,800 |
| Electronics | 1,610,012 | 30,000 | 16,357 | 12,250 | 932 | 458 | 3 | 4,200 | 1,800 |
| Video Games | 137,269 | 25,612 | 16,079 | 8,479 | 775 | 254 | 25 | 4,200 | 1,800 |
| Home & Kitchen | 3,735,584 | 30,000 | 20,905 | 8,306 | 534 | 251 | 4 | 4,200 | 1,800 |
| Office | 710,503 | 30,000 | 20,611 | 7,823 | 1,305 | 258 | 3 | 4,200 | 1,800 |
| Phones & Accessories | 1,288,490 | 30,000 | 13,830 | 15,657 | 351 | 160 | 2 | 4,200 | 1,800 |
| Sports & Outdoors | 1,587,421 | 30,000 | 20,318 | 8,423 | 1,146 | 107 | 6 | 4,200 | 1,800 |
| Toys & Games | 890,874 | 30,000 | 20,156 | 8,890 | 706 | 247 | 1 | 4,200 | 1,800 |

| Step | Rows |
| --- | ---: |
| 5-core ratings joined to the catalog | 15,621,764 |
| After de-duplicating (user, item), earliest review kept | 15,621,764 |
| After keeping users with at least 5 interactions | 9,369,167 |

Approximations and biases to keep in mind:

- A review stands in for a purchase at the review timestamp. The review date is not the purchase date, and shoppers who never review are invisible.
- A basket is one user's reviews on one UTC day. It approximates a co-purchase; it is not an order.
- Selection bias: within each department about 70% of the items are the most-reviewed ones that passed the quality rules and about 30% are sampled from the rest. Popularity statistics of this slice are therefore not those of Amazon as a whole.
- An item must have a title, a positive price, a hi-res photo and a category path, which removes roughly a third to a half of the candidates, mostly for a missing price.
- Only users with at least five interactions inside the slice are kept. Items are not filtered by interaction count, so the slice keeps a real cold-start tail (including items with no interaction).
- Ratings come from the official 5-core files, so every reviewer had at least five reviews in their department before the slice was cut.

## 3. Schema validation

`reco data validate` ran 171 checks (types, nullability, ranges, uniqueness, foreign keys between the four files, counters against the log, split codes against the cut-offs, basket rule, file hashes): **all passed**.

## 4. Missing values

46 columns were checked across the four files for nulls, empty strings and empty lists. Columns not listed have none.

| File | Column | Nulls | Null share | Empty | Empty share |
| --- | --- | ---: | ---: | ---: | ---: |
| items | `brand` | 0 | 0.00% | 16 | 0.03% |
| items | `features` | 0 | 0.00% | 1,261 | 2.63% |
| items | `description` | 0 | 0.00% | 20,537 | 42.79% |
| items | `first_train_ts` | 5,941 | 12.38% |  |  |
| items | `first_ts` | 76 | 0.16% |  |  |
| categories | `parent_id` | 8 | 0.87% |  |  |

`first_train_ts` and `first_ts` are null exactly for items with no interaction in the training period or at all; `parent_id` is null for the eight department roots. These are by design.

## 5. Duplicates

| Check | Count |
| --- | ---: |
| Duplicate `item_idx` | 0 |
| Duplicate `parent_asin` | 0 |
| Duplicate `user_id` | 0 |
| Duplicate category path | 0 |
| Duplicate (user, item) pairs in interactions | 0 |
| Items sharing a title with another item (case-insensitive) | 173 in 85 groups |
| Items sharing title, brand and price | 30 |
| Items sharing their main photo with another item | 1,145 |

Keys are unique. The shared titles and photos are near-duplicate listings that survive de-duplication by `parent_asin` (different parent IDs for what looks like the same product); they are few enough to leave in, and the diversity re-ranker should treat a shared photo as a duplicate signal.

## 6. Prices

| Department | Min | P1 | P10 | Median | P90 | P99 | Max | High outliers | Extreme high | Low outliers |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Beauty | $1.29 | $3.73 | $6.65 | $14.95 | $39.99 | $124.88 | $479.00 | 75 | 0 | 6 |
| Electronics | $1.50 | $5.29 | $8.99 | $25.99 | $163.24 | $612.36 | $3,699.99 | 55 | 0 | 0 |
| Video Games | $0.99 | $4.99 | $10.12 | $29.99 | $115.99 | $399.90 | $1,000.00 | 142 | 0 | 27 |
| Home & Kitchen | $0.44 | $5.98 | $9.99 | $24.99 | $105.98 | $379.95 | $2,300.00 | 167 | 5 | 6 |
| Office | $0.52 | $3.38 | $6.88 | $16.38 | $68.39 | $549.99 | $3,076.65 | 281 | 23 | 9 |
| Phones & Accessories | $0.99 | $4.99 | $7.85 | $13.99 | $34.99 | $244.95 | $1,049.97 | 214 | 71 | 13 |
| Sports & Outdoors | $0.98 | $5.90 | $9.99 | $24.79 | $98.00 | $385.02 | $2,299.00 | 130 | 3 | 7 |
| Toys & Games | $1.89 | $5.68 | $9.99 | $20.45 | $64.99 | $239.92 | $950.00 | 178 | 4 | 7 |
| All | $0.44 | $4.49 | $8.02 | $19.99 | $83.85 | $395.78 | $3,699.99 | 1,242 | 106 | 75 |

Outliers are Tukey fences on log10(price) inside each department (1.5 x IQR; extreme = 3 x IQR), because prices are close to log-normal. Under $1: 5 items; under $5: 849; over $500: 266; over $1,000: 51; over $5,000: 0; zero, negative or missing: 0. 47.4% of prices end in .99. Prices are a single snapshot from the metadata crawl, not the price at review time.

## 7. Timestamps

| Check | Value |
| --- | ---: |
| First interaction | 1999-11-05 |
| Last interaction | 2023-09-04 |
| Before the release window (May 1996) | 0 |
| After the release window (September 2023) | 0 |
| Before 2000 | 3 |
| Timestamps on a whole second (older reviews have no milliseconds) | 32.4% |
| Same user, identical timestamp (rows) | 236 |
| Users whose whole history falls on one UTC day | 22,803 |
| History span per user in days (P10 / median / P90 / max) | 333 / 1,590 / 3,111 / 8,229 |
| Most interactions by one user on one day | 69 |
| User-days with more than 30 interactions | 106 |

Interactions per year:

| Year | Interactions |
| --- | ---: |
| 1999 | 3 |
| 2000 | 242 |
| 2001 | 990 |
| 2002 | 1,993 |
| 2003 | 2,052 |
| 2004 | 2,202 |
| 2005 | 2,673 |
| 2006 | 2,777 |
| 2007 | 5,188 |
| 2008 | 8,054 |
| 2009 | 12,245 |
| 2010 | 22,484 |
| 2011 | 45,365 |
| 2012 | 86,519 |
| 2013 | 238,832 |
| 2014 | 462,070 |
| 2015 | 753,053 |
| 2016 | 928,648 |
| 2017 | 988,161 |
| 2018 | 1,055,560 |
| 2019 | 1,285,582 |
| 2020 | 1,283,017 |
| 2021 | 1,092,359 |
| 2022 | 853,527 |
| 2023 | 235,571 |

## 8. Category tree

Level 0 is the department; levels 1 and 2 come from the dataset's category path. level 0: 8, level 1: 255, level 2: 656. Items by path depth: depth 2: 701, depth 3: 47,299.

| Department | Level-1 categories | Level-2 categories |
| --- | ---: | ---: |
| Beauty | 18 | 55 |
| Electronics | 47 | 111 |
| Video Games | 33 | 44 |
| Home & Kitchen | 34 | 130 |
| Office | 31 | 39 |
| Phones & Accessories | 17 | 34 |
| Sports & Outdoors | 31 | 62 |
| Toys & Games | 44 | 181 |

Items per leaf category (the category an item is attached to; 837 are in use): min 1, median 8, P90 146, max 1,743. 179 leaves hold a single item and 345 hold fewer than five, so "more from this category" needs a fallback to the parent category. Categories with no item and no child: 0.

## 9. Images

Presence in the data: 48,000 of 48,000 items have a `large` URL and 48,000 have a `hi_res` URL (the build rule requires one); 48,000 use HTTPS for both. Gallery size: mean 4.95 photos (capped at 6); 4,484 items have a single photo. Hosts: m.media-amazon.com (48,000).

Live check (2027-01-01T13:02:16+00:00): 200 items drawn at random (seed 0); HTTP HEAD (ranged GET when HEAD is refused); 200 or 206 counts as available.

| URL kind | Checked | Available | Success rate | 95% CI (Wilson) | Status codes |
| --- | ---: | ---: | ---: | ---: | ---: |
| large | 200 | 200 | 100.0% | 98.1% to 100.0% | 200: 200 |
| hires | 200 | 200 | 100.0% | 98.1% to 100.0% | 200: 200 |

## 10. Interactions per user and per item

|  | Min | P25 | Median | P75 | P90 | P99 | Max | Mean |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Per user | 5 | 6 | 7 | 11 | 16 | 39 | 537 | 9.50 |
| Per item | 0 | 14 | 82 | 224 | 469 | 1,665 | 15,591 | 195.19 |

| Interactions per user | Users |
| --- | ---: |
| 5 | 243,852 |
| 6-7 | 285,346 |
| 8-10 | 207,743 |
| 11-20 | 192,071 |
| 21-50 | 53,104 |
| 51-100 | 3,873 |
| 101+ | 370 |

| Interactions per item | Items | Interactions |
| --- | ---: | ---: |
| 0 | 76 | 0 |
| 1-4 | 4,573 | 14,150 |
| 5-19 | 8,682 | 79,066 |
| 20-99 | 13,333 | 820,934 |
| 100-499 | 16,975 | 3,985,255 |
| 500-1,999 | 4,063 | 3,470,223 |
| 2,000+ | 298 | 999,539 |

Concentration: Gini 0.668; the top 1% of items take 14.2% of interactions and the top 10% take 50.0%.

| Segment | Items | Interactions | Median per item | No training interaction |
| --- | ---: | ---: | ---: | ---: |
| head | 33,600 | 9,240,500 | 146 | 1,187 |
| tail | 14,400 | 128,667 | 6 | 4,754 |

Ratings: 1 stars 6.0%, 2 stars 3.9%, 3 stars 6.6%, 4 stars 12.8%, 5 stars 70.8%; mean 4.38. Ratings are heavily skewed to five stars, so they are used as an implicit signal (an interaction happened), not as a preference score.

## 11. Departments

| Department | Items | Interactions | Share | Users | Median price | Leaf categories | Items with no training interaction | Items with no interaction |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Beauty | 6,000 | 1,316,424 | 14.1% | 326,527 | $14.95 | 70 | 797 | 11 |
| Electronics | 6,000 | 2,228,317 | 23.8% | 545,626 | $25.99 | 140 | 595 | 10 |
| Video Games | 6,000 | 374,510 | 4.0% | 65,223 | $29.99 | 68 | 717 | 1 |
| Home & Kitchen | 6,000 | 2,978,600 | 31.8% | 728,154 | $24.99 | 147 | 643 | 34 |
| Office | 6,000 | 574,419 | 6.1% | 155,911 | $16.38 | 63 | 623 | 1 |
| Phones & Accessories | 6,000 | 588,028 | 6.3% | 194,017 | $13.99 | 48 | 1,488 | 4 |
| Sports & Outdoors | 6,000 | 655,419 | 7.0% | 196,830 | $24.79 | 87 | 480 | 1 |
| Toys & Games | 6,000 | 653,450 | 7.0% | 179,784 | $20.45 | 214 | 598 | 14 |

Department sizes are equal in items by construction and very unequal in interactions.

## 12. Global temporal split

One cut for all users. Train: before 2021-03-23. Validation: 2021-03-23 up to 2022-03-01. Test: 2022-03-01 onward. Cut-offs are UTC day boundaries and are frozen in `split.json`.

| Split | Interactions | Share | Active users | Active items | First day | Last day |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 7,491,445 | 80.0% | 954,056 | 42,059 | 1999-11-05 | 2021-03-22 |
| val | 938,691 | 10.0% | 418,279 | 35,017 | 2021-03-23 | 2022-02-28 |
| test | 939,031 | 10.0% | 380,622 | 36,273 | 2022-03-01 | 2023-09-04 |

## 13. Cold start

| Quantity | Value |
| --- | ---: |
| Items with no training interaction | 5,941 |
| of which with no interaction at all | 76 |
| Items first seen in the validation period | 2,643 |
| Items first seen in the test period | 3,222 |
| Items with fewer than five training interactions | 10,858 |
| Validation interactions on items unseen in training | 33,575 (3.6%) |
| Test interactions on items unseen in training | 127,055 (13.5%) |
| Validation users / with training history | 418,279 / 398,059 |
| Test users / with earlier history | 380,622 / 368,539 |
| Users with no training interaction | 32,303 |

## 14. Users across departments

User IDs are shared across the category files of Amazon Reviews 2023 (resolved; this was an open item of PLAN.md section 6.2): 788,225 users (79.9%) have interactions in two or more departments, so cross-department personalisation is possible.

| Departments touched | Users |
| ---: | ---: |
| 1 | 198,134 |
| 2 | 407,810 |
| 3 | 228,481 |
| 4 | 94,453 |
| 5 | 37,034 |
| 6 | 14,441 |
| 7 | 4,801 |
| 8 | 1,205 |

## 15. Baskets

Rule: one basket = one user's interactions on one UTC day. 6,763,528 baskets; 1,378,787 (20.4%) hold two or more items and they contain 42.5% of all interactions.

| Basket size | Baskets |
| ---: | ---: |
| 1 | 5,384,741 |
| 2 | 839,059 |
| 3 | 272,252 |
| 4 | 117,644 |
| 5 | 63,256 |
| 6 | 32,652 |
| 7 | 18,469 |
| 8 | 11,010 |
| 9 | 7,215 |
| 10+ | 17,230 |

## 16. Sequential structure (open item of PLAN.md section 6.2: resolved)

Order carries signal. Predicting a user's next item from the item just before it gives HitRate@10 1.66%; from a random earlier item of the same user it gives 0.99%, a relative change of -40.0% (95% CI -40.9% to -39.1%), past the -10% line below which Klenitskiy et al. call a dataset weakly sequential. Removing the direction of a transition does not hurt (+14.3%), so the signal is recency (what was reviewed last), not the direction of a transition. Absolute predictability is low: the best arm finds the next item in the top 10 in 1.89% of tasks.

Method: a first-order transition model. Counts of consecutive item pairs are fitted on the training period (6,537,389 transitions, 5,850,892 distinct). Each validation interaction with a predecessor is one task (918,471 tasks from 414,585 users); the test period is not read. Timestamp ties are broken at random. Shuffled arms are averaged over 5 shuffles; intervals are 95% percentile intervals from 1,000 bootstrap resamples of users. The design follows the shuffle test of Klenitskiy et al., RecSys 2024, arXiv:2408.12008, with a transition model in place of SASRec and GRU4Rec.

| Arm | HitRate@10 [95% CI] | Relative change vs true order [95% CI] |
| --- | ---: | ---: |
| True order (query = previous item) | 1.66% [1.63%, 1.68%] |  |
| Shuffled input (query = random earlier item) | 0.99% [0.98%, 1.01%] | -40.0% [-40.9%, -39.1%] |
| Shuffled histories and input | 0.80% [0.79%, 0.81%] | -51.7% [-52.5%, -51.0%] |
| True order, direction removed | 1.89% [1.87%, 1.92%] | +14.3% [+13.0%, +15.6%] |
| Popularity (same list for everyone) | 0.58% [0.56%, 0.59%] |  |

| Tasks | Count | True order | Shuffled input | Shuffled both |
| --- | ---: | ---: | ---: | ---: |
| Previous item on the same UTC day | 191,095 | 3.94% | 1.82% | 1.36% |
| Previous item on an earlier day | 727,376 | 1.06% | 0.77% | 0.65% |

Sequential rules (support >= 5, confidence >= 0.1, training period): 1,013 two-item rules in the true order against 51.8 after shuffling (-94.9%); 276 three-item rules against 15.8 (-94.3%). The absolute number of rules is small for 48,000 items, the same caveat the paper attaches to its Amazon subsets.

Reading: verdict `sequential`. 20.8% of tasks follow an item reviewed the same day; shuffling the input changes their hit rate by -53.7%, against -26.7% for tasks whose previous item is from an earlier day. Sequence models are worth building, with two expectations: recency features should capture much of the gain, and a model that only learns order (not co-occurrence) will be weak. This test is not a SASRec result; the model-based version of the paper's test follows.

### The same test with the trained models

The most recent items of each history were put in random order and the trained models asked again. On the next item a user took, which is the paper's target, a shuffle costs 2 of 7 models more than 10% of HitRate@10 (`gru4rec`, `ease`); `sasrec`, `hstu`, `twotower`, `rp3beta`, `itemknn` lose less than that, or nothing. The largest change is `ease` at -16.2% [-19.4%, -12.7%]. On every item the user took in the validation period, which is how this project scores a model, a shuffle costs 1 of 7 models more than 10% of HitRate@10 (`ease`); `sasrec`, `hstu`, `gru4rec`, `twotower`, `rp3beta`, `itemknn` lose less than that, or nothing. The largest change is `ease` at -12.9% [-15.6%, -10.5%].

Each model was fitted on the training period alone and scored on the validation period (100,000 users with two or more items of history; 19,663 with one item cannot be shuffled and are left out; the test period is not read). A history is shown twice: as it happened, and with its most recent 50 items in random order, so the model sees the same items and only their order differs. The shuffled arm is the mean of 5 shuffles; the interval of the relative change is a paired 95% percentile interval from 300 resamples of users. Both targets are scored from the same ranked lists. The next item is the first item a user took in the validation period (items sharing that first timestamp all count); the paper holds out each test user's last interaction, so this is the target to compare with its numbers. Jaccard@10 compares the ten recommendations from the true order with the ten from a shuffled one (shared items over all items in either list). The paper reads a change above -10% together with a Jaccard score above 0.33 as weak sequential structure; a model is called mixed here when its measures fall on both sides. Other differences from the paper: its models read up to 128 items and these read 50, and these models were trained for the project's leaderboard, not for this test. Measured 2027-01-01 with `reco eval seq-shuffle`.

**The next item (the paper's target)**

| Model | HitRate@10, true order | Shuffled | Change (95% CI) | NDCG@10 change (95% CI) | Jaccard@10 | Reading |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `sasrec` | 2.04% | 1.91% | -6.2% [-8.6%, -3.8%] | -8.1% [-10.3%, -5.9%] | 0.47 | barely uses the order |
| `hstu` | 2.03% | 1.84% | -9.5% [-11.9%, -6.9%] | -11.7% [-14.2%, -9.0%] | 0.45 | mixed: the measures disagree |
| `gru4rec` | 1.79% | 1.59% | -11.2% [-13.4%, -9.1%] | -11.6% [-13.6%, -9.7%] | 0.54 | mixed: the measures disagree |
| `twotower` | 1.54% | 1.46% | -5.7% [-8.0%, -3.3%] | -5.8% [-8.4%, -3.7%] | 0.59 | barely uses the order |
| `ease` | 1.21% | 1.02% | -16.2% [-19.4%, -12.7%] | -17.4% [-20.7%, -14.1%] | 0.36 | mixed: the measures disagree |
| `rp3beta` | 1.32% | 1.21% | -8.3% [-11.0%, -5.9%] | -8.9% [-11.5%, -6.5%] | 0.55 | barely uses the order |
| `itemknn` | 1.12% | 1.12% | +0.1% [-0.2%, +0.4%] | +0.1% [-0.1%, +0.3%] | 0.99 | barely uses the order |

**Every item of the validation period (this project's target)**

| Model | HitRate@10, true order | Shuffled | Change (95% CI) | NDCG@10 change (95% CI) | Reading |
| --- | ---: | ---: | ---: | ---: | ---: |
| `sasrec` | 3.80% | 3.59% | -5.4% [-7.0%, -3.7%] | -7.3% [-9.0%, -5.4%] | barely uses the order |
| `hstu` | 3.82% | 3.54% | -7.3% [-9.3%, -5.3%] | -10.3% [-12.4%, -8.3%] | mixed: the measures disagree |
| `gru4rec` | 3.43% | 3.11% | -9.3% [-11.1%, -7.6%] | -9.7% [-11.3%, -7.9%] | barely uses the order |
| `twotower` | 3.01% | 2.87% | -4.9% [-6.6%, -3.2%] | -5.6% [-7.4%, -4.0%] | barely uses the order |
| `ease` | 2.25% | 1.96% | -12.9% [-15.6%, -10.5%] | -14.3% [-17.1%, -11.5%] | mixed: the measures disagree |
| `rp3beta` | 2.40% | 2.22% | -7.3% [-9.1%, -5.4%] | -7.8% [-9.9%, -5.8%] | barely uses the order |
| `itemknn` | 2.07% | 2.07% | -0.0% [-0.2%, +0.2%] | +0.0% [-0.1%, +0.1%] | barely uses the order |

The neighbour models (`itemknn`, `rp3beta`, `ease`) are not sequence models: each weights a history by position with a tuned recency decay, so a shuffle changes which items count most. Their rows say how much of the order signal is reachable by weighting recent items, without modelling transitions. A model whose row is missing had no fit on the training period alone.

## 17. Overlap with Amazon Reviews 2018 `also_buy` / `also_view`

Measured 2026-12-25T08:46:55+00:00 by `reco data overlap-2018`; all nine 2018 category files were streamed in full. A 2018 `asin` is matched to a 2023 `parent_asin` (the 2023 documentation says the earlier `asin` is the parent ID). The 2018 release has no Beauty_and_Personal_Care file; All_Beauty and Luxury_Beauty were used.

| Quantity | Value |
| --- | --- |
| Catalog items found in the 2018 metadata | 7,176 of 48,000 (14.9%) |
| of the items first reviewed before October 2018 | 7,095 of 31,731 (22.4%) |
| Found items with a non-empty `also_buy` list | 5,380 (75.0% of found) |
| `also_buy` targets listed / inside the catalog | 339,216 / 48,146 (14.2%) |
| Catalog items with at least one in-catalog `also_buy` neighbour | 4,580 (9.5% of the catalog) |
| Found items with a non-empty `also_view` list | 3,790 (52.8% of found) |
| `also_view` targets listed / inside the catalog | 174,663 / 23,830 (13.6%) |
| Catalog items with at least one in-catalog `also_view` neighbour | 3,092 (6.4% of the catalog) |
| Distinct `also_buy` targets present in the 2023 5-core files of the eight departments | 51,299 of 140,141 (36.6%) |

| Department | Items | Found in 2018 | With `also_buy` | With in-catalog `also_buy` | With in-catalog `also_view` |
| --- | ---: | ---: | ---: | ---: | ---: |
| Beauty | 6,000 | 58 | 52 | 39 | 35 |
| Electronics | 6,000 | 968 | 443 | 332 | 374 |
| Video Games | 6,000 | 1,896 | 1,727 | 1,583 | 1,582 |
| Home & Kitchen | 6,000 | 541 | 359 | 234 | 53 |
| Office | 6,000 | 977 | 905 | 762 | 296 |
| Phones & Accessories | 6,000 | 396 | 322 | 253 | 54 |
| Sports & Outdoors | 6,000 | 827 | 779 | 649 | 509 |
| Toys & Games | 6,000 | 1,513 | 793 | 728 | 189 |

| 2018 file | Bytes (compressed) | Lines scanned | Catalog items matched | Complete |
| --- | ---: | ---: | ---: | ---: |
| Home_and_Kitchen | 1,765,708,097 | 1,300,540 | 599 | yes |
| Electronics | 1,203,099,839 | 786,445 | 1,042 | yes |
| Toys_and_Games | 812,021,182 | 633,883 | 1,552 | yes |
| Sports_and_Outdoors | 523,414,200 | 962,300 | 837 | yes |
| Office_Products | 514,243,589 | 315,458 | 1,056 | yes |
| Cell_Phones_and_Accessories | 361,022,849 | 590,071 | 386 | yes |
| Video_Games | 53,279,669 | 84,819 | 2,395 | yes |
| All_Beauty | 10,349,695 | 32,892 | 9 | yes |
| Luxury_Beauty | 7,635,635 | 12,299 | 47 | yes |

Reading: matched by parent ID, `also_buy` gives an in-catalog complement neighbour for 9.5% of the catalog. On its own that is too thin to be the only complement signal; it can validate or supplement basket co-occurrence for the covered items. The lists were crawled in 2018, so items launched later can never be covered, and the lists are Amazon's own recommender output, not ground truth.

Child-ASIN probe (partial; 2018 file Video_Games; measured 2026-12-25T08:47:17+00:00): the 2018 release often keys a product by an ASIN that the 2023 release lists as a child of a different parent ID, so matching by parent ID undercounts. With the child ASINs of 5,519 catalog items known (8,234 extra ASINs, collected from a bounded prefix of one review file), this file alone matches 3,099 catalog items: 1,874 by parent ID and 1,225 only through a child ASIN; 2,787 catalog items get an in-catalog `also_buy` neighbour. The parent-ID figures in the tables above are therefore a lower bound. The full child-ASIN measurement needs `item_asins.parquet` for all eight departments, which the review-text extraction (`notebooks/02_review_text.ipynb`) produces; until then the complete figure is unverified.
