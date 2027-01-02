# RecommendStore: technical report

Written 2026-12-26. This report says what was built, what was measured, what the measurements
mean and what is still missing. It is a summary: every number in it comes from one of the detailed
write-ups linked at the end of each section, and those write-ups say how to reproduce it.

**Three kinds of evidence appear here and they are kept apart.**

| Kind | What it is | What it can support |
| --- | --- | --- |
| Real data, offline | A held-out period of Amazon Reviews 2023 (and two public benchmark datasets) | Which model predicts later interactions better |
| **Simulated** | A shopper simulator fitted on the real catalog and real histories; how shoppers look, click, buy and leave is assumed | Whether a method works when the truth is known. Nothing about real shoppers |
| Engineering | Latency, memory and throughput on one laptop that was usually busy with other jobs | Upper bounds for that machine. Nothing about a host |

The store has not been deployed and has had no real visitors. No result here is a measurement of
people using it.

## 1. Summary

RecommendStore is a department-store storefront (Next.js) on a catalog of 48,000 products with
photos, prices and categories. Every recommendation rail is served by a policy chosen from a set
of switchable recommenders: popularity baselines, item-to-item models, latent-factor models,
sequence models, a two-tower retriever, learned rankers, re-rankers, bandits, and policies trained
with reinforcement learning in a simulator. A Lab view shows why each item was recommended and
holds the analyses. Around it sit an experiments platform, off-policy estimators, a promotion
gate, shadow and canary releases, monitoring, an event stream and a serving image that fits a
512 MiB host.

What the measurements say, in order of how much weight they carry:

1. **The learned ranker is the step that pays.** On real held-out data, merging fourteen
   retrievers does not beat the best single one: NDCG@10 0.0092 against 0.0110 for HSTU served
   alone, with intervals that overlap. A LambdaMART ranker over the merged candidates lifts it
   to 0.0140. On the leaderboard the full
   ranker is 25% above the best single model, with intervals that do not overlap.
2. **A ranker over seven classical retrievers is level with the best neural model.** The compact
   ranker (no neural retriever, no text vectors) scores 0.0134 against 0.0127 for SASRec, and it
   fits a 512 MiB container. That is the pipeline the live profile serves.
3. **Accuracy does not separate the classical models; coverage does.** Time-decayed popularity is
   level with the best item-to-item model on accuracy while recommending about a dozen items to
   everyone.
4. **Only models that read product content reach a new item, and ordering new items well is not
   the same as showing them.** Every interaction-only model sits at the random level on items
   first seen in the test period, including the compact ranker. The generative retriever orders
   new items almost as well as the best content model when asked for new items, and puts one in
   its own top 50 less than once in ten thousand slots.
5. **Importance sampling does not survive the catalog (simulated).** Its error grows 110-fold from
   20 to 48,000 actions. Under the store's own candidate rule no estimator tried is right, so the
   store's logs support off-policy evaluation of policies that re-order the logged pool and
   nothing wider.
6. **Most of what reinforcement learning was expected to buy did not appear (simulated).** One
   result is clear and robust (a Top-K policy gradient for slates). The reward presets did not do
   what their names say, and no preset beat the same model trained with no reward at all. (The
   preset studies were run twice: a trainer fault found on 2027-01-01 had switched dropout off
   in the reward-trained fits and not in the model they are compared with. The numbers here are
   from the corrected trainer; the conclusions did not change.)
7. **An evaluator fitted on the log overstates what a constrained policy delivers (simulated).**
   A policy learned from logs alone to meet two exposure floors missed one of them by about six
   points while the log said both were met. One measured correction closed the gap, and meeting
   both floors then cost about 3% of clicks.
8. **The testing methods behave as their papers say (simulated).** A naive per-impression test
   rejects a true null 11.9% of the time at a nominal 5%; looking 100 times raises it to 38.3%; the
   always-valid test holds it at 1.85% and pays for that in power.
9. **A language model did not improve the ranking.** Asked to re-order the top 20, it scored
   0.231 against 0.239 without it, and 0.188 when the candidates were shuffled first.
10. **The multi-task ranking architecture does not pay off on the two tables it was tried on.**
    Gradient-boosted trees and simpler networks are equal or better.

What is not done, in short: the store is not deployed; tuning budgets are unequal; the
reinforcement-learning studies ran on a 3,000-item restriction on the CPU; nine of fifteen
language-model providers have never been called for real; and only the data build and sixteen
models have been run again on a second machine from a clean clone (the rankers, the embedding
models and the semantic-ID retriever have not). Section 17 has the full list.

## 2. Data

**Source.** Amazon Reviews 2023 (Hou et al., McAuley Lab, UC San Diego). The dataset page states
no redistribution licence, so the repository contains no data, no embeddings and no trained
weights. The pipeline downloads the public files and builds everything locally. A commit guard
refuses data, embedding and weight files, and CI runs it over every tracked file.

**The slice.** Eight departments, 6,000 items each: 70% taken from the most-reviewed items and
30% sampled from the rest, so the catalog keeps a real long tail. An item needs a title, a positive
price, a hi-res photo and a category path; that rule removes a third to a half of the candidates,
mostly for a missing price. Users need at least five interactions with catalog items.

| | |
| --- | --- |
| Items | 48,000 in 919 categories (three levels) |
| Users | 986,359 |
| Interactions | 9,369,167 (one per user and item), density 0.0198% |
| Period | 1999-11-05 to 2023-09-04 |
| Users active in two or more departments | 788,225 (79.9%) |
| Interactions per user | median 7, 90th percentile 16 |
| Interactions per item | median 82; 76 items have none |
| Concentration | the top 10% of items take 50.0% of interactions (Gini 0.668) |

**What the data is not.** A review stands in for a purchase at the review timestamp, so shoppers
who never review are invisible. A "basket" is one user's reviews on one UTC day, which approximates
a co-purchase and is not an order. Pairs of user and item are unique, so repeat purchases cannot
be seen. Prices are one snapshot, not the price at review time. There is no stock information.
Ratings (70.8% are five stars) are used as an implicit signal only.

**The split.** One cut in time for all users: train before 2021-03-23 (7,491,445 interactions),
validation up to 2022-03-01 (938,691), test from 2022-03-01 (939,031). Per-user splits leak the
future into training; this one does not. It also makes the task hard: 13.5% of test interactions
are on items with no training interaction at all.

**Is order informative?** Tested on the validation period before any sequence model was trained:
predicting the next item from the previous one has a hit rate of 1.66%, against 0.99% from a random
earlier item (a relative change of -40.0%, 95% interval -40.9% to -39.1%). Removing direction does
not hurt, so the signal is recency and not the direction of a transition. The test of Klenitskiy
et al. (RecSys 2024) with the trained models says the same (100,000 validation users, the last 50
items shuffled, five shuffles): no model is on the sequential side of the paper's lines. On the
next item, HitRate@10 falls by 6.2% for SASRec, 9.5% for HSTU and 11.2% for GRU4Rec, with a
Jaccard@10 of the two top-10 lists of 0.45 to 0.54; the largest loss, 16.2%, is that of EASE, a
linear model whose only use of order is a tuned recency weight. The table is in the data card.

**Photos.** All 48,000 items have a photo URL (the build rule requires one). In a live check of
400 sampled items, 400 were available. Images are hot-linked, not copied.

Detail: [data-card.md](data-card.md).

## 3. How models are evaluated

- **Task.** For a user with history before the cut, rank the whole catalog (48,000 items, seen
  items excluded) and score against what they interacted with in the later period. No sampled
  negatives.
- **One implementation.** The evaluator calls the same `score()` the store serves. A model never
  sees a user id, only a list of recent item indices, so a dataset persona, a new visitor and an
  offline test user all go through the same code.
- **One procedure.** Tune on the validation period, refit on train plus validation, score the test
  period once, and save that same fitted model for serving. There is no second production fit that
  was never evaluated.
- **Users.** One fixed sample of 50,000 test users, the same for every model (the full test set
  is 368,539 users with history).
- **Uncertainty.** 95% bootstrap intervals over users on every row.
- **Ties.** Equal scores are ordered by a fixed pseudo-random key per item, the same on every
  machine and unrelated to popularity. Without a rule the cut through a tie is whatever the
  sorting routine leaves, which differs between machines, and the catalog's item numbers follow
  popularity, so "lower number first" would hand a popularity prior to any model whose scores tie.
  It matters for one row: `category_affinity` ties thousands of items, scored 0.0031 on the laptop
  and 0.0021 on a Colab machine from the same files before the rule (2027-01-01), and scores
  0.0006 with it. Seventeen other models were compared on validation under both orders and none
  moved by more than 0.00001, so their rows were not scored again; the two rankers, the two
  embedding models and the semantic-ID retriever were not compared.
- **A second implementation.** Recall, precision, NDCG, MRR and hit rate at 10, 20 and 50 were
  recomputed by RecTools 0.19.0 from ItemKNN's exported lists for 10,000 test users and agree to
  within one unit in the last place. One definition needed a switch: RecTools' default NDCG divides by the ideal of k
  relevant items, this report's by the ideal of min(relevant, k), which more than halves the
  number at 10 (0.0026 against 0.0057 on those lists).
- **Beyond accuracy.** Coverage, novelty and diversity at 10 are reported next to NDCG and recall,
  with slices by history length, target popularity and department.

**The numbers are small because the task is strict:** a later period than anything the model saw,
48,000 candidates and a median of seven interactions per user.

**One rule is not met yet.** Tuning budgets differ: the classical models had 10 random-search
trials each, the two-tower model and BPR 4, the other neural models 1, because one trial of a
sequence model takes 30 to 60 minutes on a 4 GB laptop GPU. The neural rows are lower bounds for
tuned models, and the order of close neighbours in the table below is not settled.

## 4. The models

Test period, 50,000 users, sorted by NDCG@10. Coverage@10 is the share of the catalog that appears
in anyone's top 10.

| Model | Kind | NDCG@10 | 95% interval | Recall@10 | Coverage@10 | Trials |
| --- | --- | ---: | --- | ---: | ---: | ---: |
| `ltr` | LambdaMART over 14 retrievers | 0.0159 | 0.0152 to 0.0166 | 0.0262 | 0.235 | 6 |
| `ltr_lite` | LambdaMART over 7 classical retrievers | 0.0134 | 0.0128 to 0.0141 | 0.0216 | 0.211 | 6 |
| `sasrec` | Transformer, full cross-entropy | 0.0127 | 0.0121 to 0.0133 | 0.0207 | 0.176 | 1 |
| `hstu` | HSTU layers in the SASRec harness | 0.0124 | 0.0118 to 0.0131 | 0.0196 | 0.167 | 1 |
| `sasrec_sampled` | Transformer, sampled softmax | 0.0124 | 0.0118 to 0.0130 | 0.0198 | 0.196 | 1 |
| `sasrec_gbce` | Transformer, gBCE loss | 0.0121 | 0.0115 to 0.0127 | 0.0195 | 0.131 | 1 |
| `gru4rec` | GRU, full cross-entropy | 0.0112 | 0.0106 to 0.0118 | 0.0177 | 0.100 | 1 |
| `twotower` | Two-tower retrieval with text features | 0.0104 | 0.0098 to 0.0109 | 0.0170 | 0.131 | 4 |
| `rp3beta` | Random walk with popularity penalty | 0.0081 | 0.0076 to 0.0086 | 0.0130 | 0.687 | 10 |
| `multvae` | Variational autoencoder | 0.0080 | 0.0075 to 0.0085 | 0.0128 | 0.211 | 1 |
| `bpr` | Pairwise matrix factorisation | 0.0078 | 0.0073 to 0.0083 | 0.0126 | 0.141 | 4 |
| `copurchase` | Same-basket lift | 0.0076 | 0.0072 to 0.0081 | 0.0121 | 0.339 | 10 |
| `ease` | Closed-form item-item (16,000 head items) | 0.0075 | 0.0070 to 0.0079 | 0.0119 | 0.242 | 10 |
| `trending` | Time-decayed popularity | 0.0073 | 0.0069 to 0.0078 | 0.0132 | 0.0003 | 10 |
| `lightgcn` | Graph convolution | 0.0072 | 0.0068 to 0.0077 | 0.0116 | 0.021 | 1 |
| `semantic_ids` | Generative retrieval over semantic IDs | 0.0072 | 0.0068 to 0.0077 | 0.0125 | 0.038 | 1 |
| `itemknn` | Item-item cosine | 0.0065 | 0.0061 to 0.0070 | 0.0104 | 0.695 | 10 |
| `als` | Implicit matrix factorisation | 0.0062 | 0.0058 to 0.0066 | 0.0102 | 0.067 | 10 |
| `category_popular` | Popular in the shopper's categories | 0.0055 | 0.0051 to 0.0060 | 0.0085 | 0.002 | 10 |
| `text_emb` | Text-embedding neighbours, no interactions | 0.0043 | 0.0040 to 0.0047 | 0.0070 | 0.682 | 4 |
| `popular` | Most interactions in training | 0.0040 | 0.0036 to 0.0044 | 0.0059 | 0.0003 | 1 |
| `image_emb` | Photo-embedding neighbours (CLIP), no interactions | 0.0036 | 0.0032 to 0.0039 | 0.0056 | 0.638 | 4 |
| `category_affinity` | Category match, ranks new items | 0.0006 | 0.0005 to 0.0008 | 0.0013 | 0.023 | 10 |
| `random` | Floor | 0.0001 | 0.0001 to 0.0001 | 0.0002 | 1.000 | 1 |

What the table supports:

- **Sequence models lead the single models.** SASRec is 57% above RP3beta, the strongest
  classical retriever, and the intervals do not overlap.
- **The three SASRec losses are not separated.** Their intervals overlap and each had one trial.
  The sampled softmax reached 98% of the full-softmax score in a quarter of the training time
  (11 minutes against 43).
- **HSTU's layer is level with SASRec's at this size.** Swapping the Transformer block for the
  HSTU block (Zhai et al., ICML 2024), with the same inputs, loss and training recipe, gives
  0.0124 against 0.0127 with overlapping intervals, from a layer with 37% fewer parameters. The
  paper's gains are reported at a scale this laptop cannot reach, and its action and time inputs
  are not used here ([hstu.md](hstu.md)).
- **Three neural models do not beat a tuned classical one.** Mult-VAE, BPR and LightGCN are at or
  below RP3beta. LightGCN recommends from 2.1% of the catalog and took longest to train. They are
  kept as documented negative results.
- **Popularity is a strong accuracy baseline and a poor recommender.** Trending leads RP3beta on
  validation (0.0086 against 0.0085) and trails it on test, while covering 0.03% of the catalog.
- **The rankers narrow the catalog.** Coverage falls from 0.687 (RP3beta) to 0.235 under the full
  ranker, whose most important feature by gain is recent popularity (22.7%).
- **The product text says more than the photo.** Neighbours of the text embedding score 0.0043
  and neighbours of the CLIP photo embedding 0.0036, with intervals that do not overlap; both use
  no interactions and both are below the weakest collaborative model. The photo model is not a
  source of either ranker. 47,996 of the 48,000 photos could be fetched and embedded.

`gru4rec` is this project's implementation trained with full cross-entropy. It was checked
against the official implementation (`hidasib/GRU4Rec_PyTorch_Official`) on this dataset: the
official code, with the better of two of its published parameter files chosen on validation,
scores 0.0102 [0.0097, 0.0109] on the same 50,000 test users and the same evaluator, against
0.0112 [0.0106, 0.0118]. The two are not separated, and the official model covers twice as much
of the catalog (0.20 against 0.10 at ten). The official settings were tuned on other datasets
and its tuning script was not run here, so this says the row is not a weak reimplementation; it
does not say what a tuned official GRU4Rec would reach.

All neural models are trained in PyTorch, exported to ONNX and scored by ONNX Runtime. Every
training run asserts that the exported model matches PyTorch (relative tolerance 1e-4; the saved
models differ by 5e-7 to 1.1e-5, GRU4Rec by 1.0e-3 on scores above 10).

Detail: [model-cards.md](model-cards.md) has a card per model with settings, validation and test
scores, slices and known limits.

## 5. From models to a served slate

A request passes through the same stages on every surface (there are eighteen: home rails,
product-page rails, cart, checkout, listings, search):

1. **Policy.** An explicit Lab choice, then a running experiment, then a bandit, then a canary,
   then the surface default. Crawlers always get the default.
2. **Retrieve.** Each retriever of the policy returns candidates from the visitor's recent items.
3. **Merge.** Weighted reciprocal-rank fusion, which needs no common score scale.
4. **Rank (optional).** A LightGBM LambdaMART model re-scores the candidates from each
   retriever's rank and score, item statistics and how the item relates to the history.
5. **Re-rank.** Category and brand diversity, MMR, DPP, calibration to the shopper's category mix,
   an exposure cap on the most popular items, merchandising rules.
6. **Explore.** The final order is never served as it is. A slate is sampled without replacement
   (Plackett-Luce on ranks mixed with a uniform floor) and the probability of each shown item at
   its position is computed at that moment.
7. **Log.** One impression row per request with the slate, the propensity of each slot, the
   policy, the seed and a sample of the candidate pool. Outcomes join later by request and
   position.

Exploration works on ranks and not on scores because model scores live on different scales
(counts, cosines, fused ranks); an earlier score temperature gave erratic exploration. It cannot
be switched off.

### What each stage is worth

The whole policy, as the engine serves it, scored on real held-out data (10,000 test users, 95%
bootstrap intervals):

| Policy | NDCG@10 | Interval | Diversity@10 | Coverage@10 |
| --- | ---: | --- | ---: | ---: |
| Best classical retriever (`rp3beta`) | 0.0068 | 0.0058 to 0.0080 | 0.68 | 0.411 |
| Best neural retriever (`hstu`) | 0.0110 | 0.0099 to 0.0125 | 0.63 | 0.100 |
| Fourteen retrievers merged | 0.0092 | 0.0081 to 0.0103 | 0.62 | 0.083 |
| + learned ranker | 0.0140 | 0.0126 to 0.0154 | 0.69 | 0.132 |
| + diversity re-ranker (the served default) | 0.0129 | 0.0115 to 0.0142 | 0.80 | 0.117 |
| As shown, with exploration | 0.0129 | 0.0115 to 0.0143 | 0.80 | 0.119 |
| Compact pipeline (live profile) | 0.0118 | 0.0103 to 0.0131 | 0.84 | 0.108 |
| Classical hybrid, no ranker | 0.0068 | 0.0059 to 0.0079 | | |

- Merging does not beat the best single retriever: the merged list scores below HSTU alone
  (0.0092 against 0.0110; the intervals overlap, so the gap is not established either). The
  ranker's interval lies above the merged one's and above HSTU's.
- The two single-retriever rows are the best of their kind on the validation period, chosen
  when the study runs. Until 2027-01-02 the neural row was fixed to the two-tower model
  (0.0091), which five sequential models beat on the leaderboard; the row and the sentence
  built on it ("nothing measurable over the best single one, 0.0092 against 0.0091") were
  wrong and are corrected here. The two rows were measured again on the same 10,000 users;
  the classical row came out as before.
- The diversity re-ranker raises diversity from 0.69 to 0.80. Its cost in accuracy is not
  separated from zero with 10,000 users and unpaired intervals.
- Exploration as served costs nothing measurable.
- The compact pipeline keeps 84% of the ranked policy's score.

A learned ranker runs only when every retriever it was trained on is loaded. With one missing,
the policy serves its merged order and says so, because a ranker fed a constant column for a
missing source is not the model that was evaluated.

### The similar-items rail

The rail under a product shows substitutes: products of the same type as the one on the page. Its
first policy (`similar`) merged two interaction-based neighbour models, ItemKNN and RP3beta. For
products few shoppers have touched, those models know fewer than twelve neighbours of the right
type, and category best-sellers fill the rest of the rail. The policy `similar_blend` adds
neighbours by description (`text_emb`) and by photo (`image_emb`) to the merge, with weights 1.0,
0.6, 0.4 and 0.2 set by hand.

The test goes through the serving engine. Take a shopper whose interaction in the test period is
with a product of the same type as their previous one. Ask the rail for the earlier product and
see whether the later one is in the list the policy built, before exploration samples from it.
20,000 such pairs, one a shopper; 95% bootstrap intervals. "Short" is the share of requests where
the policy's own candidates did not fill the twelve places (its fallback stepped in, or fewer than
twelve came back), on those pairs and on 4,000 products drawn evenly from the catalog.

| Policy | Hit@12 | Interval | MRR | Short, pairs | Short, catalog |
| --- | ---: | --- | ---: | ---: | ---: |
| `similar` (interactions only) | 0.218 | 0.212 to 0.225 | 0.098 | 30.6% | 56.5% |
| `similar_blend` | 0.237 | 0.231 to 0.243 | 0.101 | 0% | 0% |
| `text_similar` (description only) | 0.193 | 0.188 to 0.199 | 0.080 | 0% | 0% |
| `image_similar` (photo only) | 0.154 | 0.150 to 0.159 | 0.062 | 0% | 0% |
| `random` (same type, any order) | 0.052 | 0.049 to 0.055 | 0.014 | 0% | 0% |

- The blend always fills the rail and its hit rate at twelve lies above the interaction-only
  policy's. At three, and in MRR, the two intervals overlap: the content neighbours help lower in
  the rail, where the interaction models have run out.
- A random order within the product type already scores 0.052, so the restriction to the type does
  part of the work for every row.
- The rule was fixed before the run: the blend becomes the default if it is short less often and
  its hit rate is not lower. It is the default of the product page on a full installation. The
  live profile keeps `similar`, because it does not carry the description and photo vectors.
- Limits. The task is a proxy: the next product of the same type also holds coincidence, and a
  review is not a page view. The weights were not tuned. The four policies were read on the test
  period, with the rule above. The blend takes about 8 ms a request against 2 ms.

Counting the rails found two faults in the engine that no accuracy number showed. Both are fixed,
and the table is from the run after the fix (the hit rates did not move in the third decimal):

- 378 products (0.8%) sit in a category with fewer than twelve other products, 102 of them alone
  in theirs: the source has promotional nodes such as "Bluetooth Buying Guide". Their rail came
  back short or empty under every policy, because the pool never left the category. It now widens
  to the department, closest first.
- Where a product type could fill the rail by count but the interaction models and the category's
  best-sellers reached only part of it (the rest had no interactions), the rail came back with nine
  to eleven products: 0.4% of pages under the interaction-only policy. The untouched products of
  the type are now added.

The same count is now a rule of the promotion check (section 14): the gate had passed `rp3beta` as
the successor of the blend, and alone `rp3beta` is short on 69% of product pages.

Two more rails were served by the interaction-only policy. Each was measured with the request its
own page sends and a pair that fits what it promises, 20,000 pairs each, under the same rule:

| Rail, and what a pair is | Policy | Hit@12 | Interval | Short |
| --- | --- | ---: | --- | ---: |
| Wishlist "Cheaper alternatives": the next product is of the saved one's type and costs at most 90% of it | `similar` | 0.279 | 0.273 to 0.286 | 51.2% |
| | `similar_blend` | 0.299 | 0.293 to 0.307 | 1.3% |
| | `random` | 0.100 | 0.095 to 0.104 | 1.3% |
| Home "Because you viewed": the next product, whatever it is, over the whole catalog | `similar` | 0.0153 | 0.0137 to 0.0169 | 1.9% |
| | `similar_blend` | 0.0166 | 0.0150 to 0.0184 | 0.0% |
| | `rp3beta` alone | 0.0175 | 0.0159 to 0.0194 | 1.9% |
| | `random` | 0.0001 | 0.0000 to 0.0003 | 0.0% |

- On the cheaper rail the blend wins on both counts, as on the product page, and is its default.
  The 1.3% that every content policy is short on are requests with fewer than twelve cheaper
  products of the type in the catalog.
- On the home rail the rule also holds and the blend is the default, but the result is weaker and
  should be read so: the three hit rates are not separated, `rp3beta` alone has the highest, and
  the gain is 1.9 points of fill. Nothing here says the blend recommends better on that rail.
- The wishlist's "More like your saved items" keeps `similar`: both policies fill it on every
  request, so the rule's first condition does not hold.
- The live profile keeps `similar` on all of these rails.

Reproduce with `reco eval similar` (`--surface wishlist_cheaper`, `--surface home_because_viewed`).
The Lab page "Similar rails" shows the three tables and the fill counts of the promotion check.

### Cold start

Measured on the final models (7,540 users who first appear in the test period; 3,298 items with
no interaction before it, ranked among themselves for 20,000 users who picked one).

**New shoppers, NDCG@10 after 1, 2, 3 and 5 events:**

| Model | 1 | 2 | 3 | 5 |
| --- | ---: | ---: | ---: | ---: |
| `ltr` | 0.0204 | 0.0260 | 0.0293 | 0.0401 |
| `ltr_lite` | 0.0174 | 0.0206 | 0.0245 | 0.0320 |
| `sasrec` | 0.0164 | 0.0213 | 0.0239 | 0.0309 |
| `rp3beta` | 0.0121 | 0.0163 | 0.0213 | 0.0327 |
| `copurchase` | 0.0108 | 0.0166 | 0.0215 | 0.0337 |
| `trending` (no history needed) | 0.0073 | 0.0073 | 0.0073 | 0.0073 |

The ranked pipeline is best at every length. After one event the sequence models lead the
item-to-item models; after five the item-to-item models are ahead. With nothing seen, only the
lists that need no history have a value, and the store falls back to trending.

**New items.** Recall@10 when only the new items are ranked (random order gives 0.0030), and how
much of the model's own top 50 over the whole catalog is new items (they are 6.9% of the catalog):

| Model | Recall@10 | In its own top 50 | Why |
| --- | ---: | ---: | --- |
| `twotower` | 0.0776 | 1.4% | its item tower reads the product text |
| `semantic_ids` | 0.0706 | 0.009% | writes content codes; searched among the new items for the first column (section 12) |
| `ltr` | 0.0672 | 0.9% | has the two-tower model among its sources |
| `text_emb` | 0.0528 | 8.1% | text neighbours |
| `image_emb` | 0.0360 | 9.9% | neighbours of the main photo |
| `category_affinity` | 0.0183 | 8.4% | category match |
| `rp3beta`, `ltr_lite`, `popular` and most others | 0.0028 | 0.0% | know an item only by its interactions |

The second column is the one a shopper feels. Two models that read content still show few new
items unasked, because items with sales outrank them; only the three models that use no
interactions at all show new items at about their share of the catalog or above it.

One consequence is a known gap of the live profile: its ranker is one of the models at the random
level, so the only rail that reaches a brand-new item there is "New and noteworthy".

### Latency and memory

Engine only, no HTTP: the full pipeline of the local profile holds 1.3 GB with 19 models and
serves every surface with a p95 of 1 to 52 ms (measured 2027-01-01 while a training job ran on the
same machine; 1 to 40 ms on an idle one with 18 models). The full policy alone measured p50 36 ms,
p95 41 ms.
It does not fit a 512 MB host (Mult-VAE alone is 446 MB resident once it has scored). The compact
pipeline does; section 14 has the container measurements.

Detail: [architecture.md](architecture.md), [model-cards.md](model-cards.md).

## 6. Complements and bundles

"Frequently bought together" needs a different model from "similar items": the answer should be
another product type. The complement model combines same-day co-occurrence, whole-history
co-occurrence and a basket-pair embedding, restricted to other product types.

Measured on 20,000 test baskets with one item removed (hit rate at 10, cases where the removed
item is another product type):

| Model | Hit@10 | Interval |
| --- | ---: | --- |
| Complement model | 0.0232 | 0.0206 to 0.0253 |
| RP3beta | 0.0224 | 0.0201 to 0.0244 |
| Two-tower | 0.0224 | 0.0203 to 0.0246 |
| Co-purchase | 0.0216 | 0.0192 to 0.0237 |
| Trending | 0.0114 | 0.0098 to 0.0130 |

The complement model leads, but its lead over RP3beta is inside the interval: the two are not
separated. What the embedding adds is coverage (95% of carts answered against 83% for
co-purchase), not accuracy.

Bundles are add-ons of distinct product types priced at most 1.5 times the anchor, with a discount
that is labelled as a demonstration. A bundle can be offered for 94% of anchors and contains an
item really bought in that basket in 0.85% of cases. The bundle is a merchandising feature with an
honest hit rate, not a predictive result. A check against hand-labelled bundle sets has not been
run.

## 7. Off-policy evaluation

The store logs propensities so that a new policy can be judged from old traffic. Thirteen
estimators are implemented (replay, IPS, clipped IPS, SNIPS, the direct method, doubly robust,
Switch-DR, MIPS, and five slate estimators). **Everything in this section is simulated** unless it
says otherwise, because checking an estimator needs a known true value.

**Each estimator was first tested against exact truth:** unbiased where theory says so, biased
where theory says so, and with a 95% interval that covers the truth in 90 to 99% of 300 logs.

**Slates.** With slates of 5 from pools of 20 (true value 0.2969, uncorrected log mean 0.2054):

- Independent and position-based IPS recover the truth (0.2973, RMSE 0.0032).
- Whole-slate IPS is unbiased but noisy (RMSE 0.0174).
- The direct method's interval covers the truth 7% of the time.
- When shoppers choose at most one item, the position-based estimators are off by about +9%.
  Without common support, whole-slate IPS is off by -96%.

**Under the store's own exploration settings (12 items from a pool of 60), the effective sample
size of whole-slate IPS is 1 in 20,000.** The decision that follows: rankers are compared with the
position-marginal estimators (stating their independence assumption), with interleaving, or by
randomising between whole policies, never by whole-slate weights.

**At catalog scale.** One item per request from nested action sets of 20 to 48,000 items, after
Saito and Joachims (ICML 2022):

| Estimator, 48,000 actions (true value 0.159) | RMSE | Bias |
| --- | ---: | ---: |
| IPS | 0.297 | 0% |
| SNIPS | 0.180 | -3% |
| Clipped IPS | 0.125 | -78% |
| MIPS by category (255 codes) | 0.034 | -17% |
| MIPS by shelf (837 codes) | 0.047 | -16% |

- IPS stays unbiased and becomes useless: its error grows 110-fold from 20 to 48,000 actions and
  ends at nearly twice the value it estimates.
- Clipping removes the variance and 78% of the value.
- Marginalising over an item embedding (MIPS) cuts the error 8.8-fold and is 17% low, because
  clicks do not depend on the item through its category alone. In a control world where they do,
  MIPS is unbiased and the paper's result is reproduced in direction (the ratio of mean squared
  errors grows from 1.0 at 20 actions to 42.6 at 48,000).
- **Under the store's own rule (each policy shows from its own top 60), no estimator is right.**
  69% of the target policy's probability is on items the logging policy could never show. IPS is
  then 73% low with small weights and a small spread, so its interval would be narrow and wrong.
  The one symptom in the log is the mean weight: 0.31 instead of 1.

The consequence for the store: its logs support off-policy evaluation of policies that re-order
the logged pool (re-rankers, reward presets, exploration settings). A policy that retrieves
different items has to be judged on the temporal split or in an experiment.

**Real data.** On the public sample of the Open Bandit Dataset, IPS and doubly robust intervals
cover the realised value in all three campaigns, but with 38 to 69 clicks per log there are too
few to rank policies. Nothing reads the store's own logs for off-policy estimates yet, because
there is no real traffic.

Detail: [ope-catalog-scale.md](ope-catalog-scale.md).

## 8. Experiments

The platform assigns visitors by a salted hash (one hash for enrolment, an independent one for the
arm), logs exposure once, and analyses with a sample-ratio check, Welch tests, the delta method
for ratio metrics, CUPED, an always-valid sequential test, team-draft interleaving and a
position-bias intervention. **The checks below are simulated**; the live numbers of a store with
no visitors mean nothing and the Lab says so.

| Check | Result |
| --- | --- |
| False positives under A/A, nominal 5% | Welch 4.9%, CUPED 5.2%, delta method 5.2%, naive per-impression test 11.9% |
| Power at 2,000 per arm, +15% lift | Welch 51%, CUPED 60% |
| CUPED variance ratio | 0.77 measured, 0.80 predicted from the correlation |
| 100 looks at the data | naive 38.3% false positives, always-valid 1.85%, one final look 5.1% |
| Cost of the always-valid test | detects a real 10% lift 69% of the time against 91% for one fixed look |
| Sample-ratio check on a 52 / 48 split | caught 69% of the time at 10,000 visitors, always at 50,000 |
| Interleaving against an A/B test | 80% power with about 760 visitors against about 4,470 |

The interleaving factor (5.9 times fewer visitors) depends on the world: with no differences in
engagement between visitors it was 2.3, with strong differences 8.9.

**Position bias.** A swap of adjacent items on about 5% of impressions estimates how attention
falls with position: on 1,000,000 simulated impressions its largest error over eight positions was
0.018, where the naive curve of click rates by position was off by 0.137. A learned alternative
(regression-based EM, Wang et al. 2018) needs no intervention and came within 0.005 to 0.006 of the
true curve under every logging rule tried, but only when the model sees what drives relevance:
with the taste feature withheld it was off by 0.054. It has not been run on a live log.

Three things in this section are the project's own choices and are validated by simulation, not
by a published proof: the general variance form of the sequential test, its mixing variance, and
the stopping rule of the position model. The write-up marks each one.

Detail: [experiments.md](experiments.md).

## 9. Bandits

**Simulated.** Five bandit formulations are implemented: item arms, two linear contextual
variants, policy selection (with a discounted variant for change over time) and a bundle discount
level. In the simulator, a policy-selection bandit over 6 arms and 30,000 requests had regret 220
with Thompson sampling, 258 with Exp3 and 576 with an even split, and sent 74% of traffic to the
best arm (the ceiling is 75% with the 5% floor per arm).

**Live code, no live result.** One bandit runs in the serving path: it owns the home feed with
five arms, Thompson sampling, a 5% floor per arm, a half-life of 2,000 observations, and a click on
the rail within 30 minutes as the reward. It settles rewards inside the serving process with the
arm rows locked. It is tested (16 unit and 7 integration tests) and has served no real visitors.

## 10. Simulator and reinforcement learning

**Everything in this section is simulated** except one benchmark, which is marked.

**The simulator.** Item factors, quality, prices and categories are fitted from the real data and
60,000 real histories become shoppers. How attention falls with position, price sensitivity,
patience and boredom with repeated categories are assumed. Nine variants (steep and flat position
bias, cascade, single choice, redundancy, price sensitivity, noisy taste, drifting appeal, and the
base) serve as checks that a finding does not depend on one assumption. It runs about 41,000
requests per second.

The simulator disagrees with real data in at least one place: it ranks the category baseline
above RP3beta and EASE, the reverse of the order on real held-out data. The cause has not been
investigated. This is why no simulated result is presented as a result about the store.

**Scale.** The studies below ran on the CPU on the simulator restricted to its 3,000 most popular
items, three seeds, with 95% Student-t intervals over seeds (one study, the purchase-to-click
sweep, also has a full-catalog run, named where it is quoted). Each algorithm was written from its
paper; no offline-RL library was used. Nothing trained here is served.

### What worked

- **Top-K policy gradient for slates** (Chen et al., WSDM 2019). Served five slots by rank, it
  earns 0.230 clicks per request against 0.214 for a hand-written category ranker and 0.182 for
  the logging policy, and it is first in all nine simulator variants. This is the one result of
  the stage that is both clear and robust.
- **Offline RL from a log that explores.** With a broad logging policy, conservative Q-learning
  (0.365 clicks per session) and batch-constrained Q-learning (0.360) earn about 24% more than
  the logging policy (0.295) and about 12% more than greedy behaviour cloning (0.323). "CQL or
  BCQ" holds in every variant; the order between them does not.

### What did not

The two entries on reward presets and the purchase reward below were first measured with a fault
in the trainer (found and fixed on 2027-01-01: the SQN and SAC fits ran without dropout, the
supervised model they are compared with ran with it). The numbers below are from the corrected
trainer, run the same day; the faulty ones differed in the second decimal and led to the same
reading ([rl.md](rl.md), "What the corrected trainer changed"). The other entries do not use that
trainer.

- **In one slot, no learned policy beats the hand-written category ranker** (0.095 against
  0.099).
- **The reward presets did not do what their names say.** The revenue preset does not recommend
  higher-priced items (mean price 37.3 against 39.0 for the model with no reward). The discovery
  preset has the lowest coverage of all (0.116 against 0.201). No preset earned measurably more
  clicks, purchases or revenue than the same model trained with no reward, and the reward-weighted
  loss cost next-click accuracy in every case (click NDCG@10 0.106 to 0.133 against 0.149). Across
  the simulator variants the best preset by revenue is a different one than in the base variant
  in 7 of the 8 others: the order is noise.
- **A larger purchase reward buys no purchases and costs clicks.** At a purchase-to-click ratio
  of 20 the click hit rate is 0.139 against 0.212 at a ratio of 1. The same sweep at the full
  catalog (48,000 items, 400,000 simulated sessions a seed, run on Colab, 2027-01-02) reads the
  same with narrower intervals: purchases per session are 0.144 with no purchase reward, at most
  0.151 (ratio 5, inside the interval) and 0.131 at a ratio of 20; the click hit rate falls from
  0.185 at a ratio of 1 to 0.091 at 20. What the reward does move there is the price of the lists,
  down from 35.8 to 26.5, and that did not become more purchases.
- **From a narrow log, offline RL bought nothing.** Nothing beat the logging policy (0.322), and
  uncorrected double DQN became unstable. The gain in the broad log came from the log's
  exploration, not from the algorithm alone.
- **A return to ask for (Decision Transformer, added 2027-01-02).** A return-conditioned sequence
  model (Chen et al., NeurIPS 2021) trained on the same session logs earns what the logging policy
  earns whatever return it is asked for: 0.293 to 0.297 clicks per session for asked returns from
  0 to 6.5, against 0.295 for the logging policy, and the same in the two other simulator
  variants and from the narrow log. The number asked moves at most 2.5% of the model's
  probability over a candidate pool. One session's return has a standard deviation of 0.55
  clicks under a fixed policy, while the best offline policy moves the mean by 0.07: a logged
  session with many clicks is mostly a lucky one, so imitating sessions by their return
  imitates chance. On a toy log where actions decide the return the same code follows the
  return it is asked for (a unit test). Conservative and batch-constrained Q-learning are 0.02
  to 0.13 ahead of it on the same logs.
- **A policy's own value estimate cannot be trusted.** CQL's Q-values claim 0.69, 2.2 and 3.5
  clicks per session as its conservatism weight grows, for policies worth 0.33 to 0.37.
- **Estimates from logs could not have picked the best policy.** Importance sampling kept 8 to 25
  of 5,000 held-out sessions as effective sample; in the narrow log its interval excluded the
  truth in all three seeds. The effective sample size is the number to read first.

**Real data, full scale (2027-01-02).** On RetailRocket under the protocol of Xin et al. (SIGIR
2020), all 195,478 sequences, three seeds, every model tuned on the same grid:

| Model | Purchase HR@10 | Click HR@10 |
|---|---:|---:|
| GRU (supervised, as in the paper) | 0.578 [0.529, 0.626] | 0.328 [0.317, 0.339] |
| GRU-SQN | 0.588 [0.547, 0.630] | 0.332 [0.321, 0.344] |
| GRU-SAC | 0.536 [0.502, 0.571] | 0.301 [0.291, 0.311] |
| This project's GRU4Rec (tied embeddings, full softmax) | 0.756 [0.729, 0.782] | 0.400 [0.385, 0.415] |

The tuned GRU4Rec wins by 0.167 [0.142, 0.192] in purchase hit rate over GRU-SQN, in every seed,
which is the direction Rajapakse and Jannach (SIGIR 2025) report. The self-supervised Q-learning
loss adds 0.011 [0.002, 0.020] to the plain GRU it is built on (0.048 in the paper, against a
weaker baseline); the actor-critic variant is 0.041 behind it in every seed, unlike in the paper,
and its chosen model is in every seed the one from before the actor-critic weighting began. The
GRU4Rec is this project's implementation, not the official one, and the grid has four points. The
two supervised rows differ only in the output layer (separate matrix against tied to the item
embeddings): that choice is worth sixteen times what the Q-head adds.

### Constrained policy learning

The constrained reward preset above did not reach its floor. This study takes the problem on
directly, after Le, Voloshin and Yue (ICML 2019): from a log of 20,000 sessions, learn the policy
with the most clicks per session subject to two floors on what is shown. At least 40% of requests
show a long-tail item and at least 65% show a category new to the session. Both bind (the logging
policy sits at 16% and 52%), and both are illustrative, not a business's.

**Method.** A game. One player holds a price per floor; the other answers each price vector with
the best policy for clicks plus the priced signals, which is an ordinary offline RL problem. Each
answer is evaluated from the log, and the price of a floor rises when the answer breaks it. The
result is a mixture of the answers, one drawn per session, with a bound on how far it is from the
constrained optimum.

**Checked first on problems with a known optimum.** On small tabular problems the game reaches the
optimum of the corresponding linear programme. That check also found an error in the paper's
printed algorithm: with the sign as printed, the price of a broken constraint falls and the gap
never closes. A test reproduces both behaviours.

Three seeds, mean and 95% interval:

| Policy | Clicks per session | Long-tail share (floor 40%) | New-category share (floor 65%) | Floors met |
| --- | --- | --- | --- | --- |
| Logging policy | 0.292 | 16.1% | 52.2% | 0 of 3 |
| Clicks only | 0.353 [0.341, 0.365] | 9.9% | 50.3% | 0 of 3 |
| Learned from the log alone | 0.351 [0.349, 0.354] | 34.3% (the log said 40.9%) | 63.0% (the log said 65.7%) | 0 of 3 |
| Floors corrected once | 0.344 [0.342, 0.346] | 40.2% | 65.0% | 2 of 3 |
| With the simulator as evaluator | 0.343 [0.331, 0.354] | 40.9% | 65.4% | 3 of 3 |

- **The log certifies a policy that misses both floors.** It calls the learned mixture feasible in
  all three seeds; in the simulator the long-tail share is 6 points short in every one.
- **The cause is the evaluation, not the game.** A policy that is paid to show new categories uses
  them up, so its own sessions reach states with less of the signal on offer than the logged
  sessions did, and an evaluator fitted on the log has to extrapolate there. With the simulator as
  the evaluator the same game meets both floors in every seed.
- **One measured correction closes the gap.** Raising each floor by the amount the log overstated
  it and playing again lands on the floors: within measurement error in 2 of 3 seeds, 0.3 points
  short in the third. In a store that measurement would be an online test of the first policy.
- **The floors are cheap.** The first 24 points of long-tail share cost no measurable clicks.
  Meeting both floors costs about 3% of clicks per session.

Nothing from this study is served: the engine does not serve a per-session mixture of policies.

Detail: [rl.md](rl.md).

## 11. Multi-task ranker

One network estimates click, add-to-cart and purchase together: embeddings and dense features,
cross layers (DCN-V2), shared experts with a gate per stage (MMoE), and a chain of towers so that
each stage is a product of conditional probabilities (ESMM, extended here to three stages).

It was trained on two tables: a real one from another shop (REES46 electronics, view to cart to
purchase, no click stage) and a **simulated** one of this store's logs (1,000,000 rows).

| Table | Stage | Multi-task AUC | LightGBM, one model per stage |
| --- | --- | ---: | ---: |
| REES46 (real) | cart | 0.7953 | 0.7963 |
| REES46 (real) | purchase | 0.7953 | 0.7908 |
| Store logs (**simulated**) | click | 0.7722 | 0.7731 |
| Store logs (**simulated**) | cart | 0.8503 | 0.8411 |
| Store logs (**simulated**) | purchase | 0.8647 | 0.8591 |

- **The architecture does not pay off on these tables.** Every difference above is inside the
  intervals, and simpler variants (no cross layers, one expert, one network per stage) are equal
  or better.
- **The chain does not fix sample selection here.** The probability of purchase given cart, on
  all rows and not only the carted ones, is 0.554 in truth; the multi-task tower says 0.749 and a
  conventional conditional model 0.664. The tower's error outside the selected rows is larger,
  not smaller.
- **The served model is miscalibrated.** Mean prediction over observed rate is 0.88, 0.73 and
  0.71 for the three stages. The cause is identified: early stopping picks an epoch whose level
  happens to be right, and the refit on more data repeats the epoch count, not that choice. Until
  that is fixed the head is used for ordering only.

It serves one optional policy, labelled as trained on simulated data in every response, ranking
600 candidates in 1.6 ms.

Detail: [multitask-ranker.md](multitask-ranker.md).

## 12. Generative retrieval with semantic IDs

Every other model here gives each item its own row of parameters. A model with semantic IDs
gives an item a short tuple of codes computed from its text and trains a sequence model to write
the next item's tuple, one code at a time (TIGER, Rajput et al., NeurIPS 2023). Items with similar
text share their first codes and so share parameters, and an item nobody has bought still has a
tuple the model can write.

**What was built.** Residual k-means turns each product's text vector into three codes of 256
values, with a fourth code that separates items sharing a tuple. An encoder-decoder (four layers
each, width 128) reads the codes of up to 20 earlier items and generates the next tuple. Serving
is a beam search restricted to tuples that exist, so every beam is a real item, in NumPy and ONNX
Runtime. It was written from the papers; no code was taken from the published implementations,
one of which is licensed for non-commercial research only.

**The IDs on this catalog.** 37,867 distinct three-code tuples for 48,000 items; 15,622 items
share a tuple with at least one other. Three levels leave 48% of the variance of the text vectors
unexplained.

**Accuracy (real data, test period, 50,000 users).** After one trial of 7 epochs inside a
60-minute budget: NDCG@10 0.0072 (0.0068 to 0.0077) against 0.0127 for SASRec and 0.0081 for
RP3beta on the same users. It is well above nearest neighbours on the same text vectors (0.0043),
so the sequence model adds a good deal to the content codes, and well below SASRec. It is narrow:
the top 10 of all users together cover 3.8% of the catalog. The trial stopped on its time limit
while still improving, so the row is a lower bound for a longer run.

**New items, the reason to build it.** The answer has two halves (20,000 shoppers, 3,298 items
with no interaction before the test period, 6.9% of the catalog):

- Asked for its best items over the whole catalog, the model offers a new one almost never: 0.009%
  of its top 50 are new items. Every tuple it was trained to write belongs to an item with sales.
- Asked to search among the new items only, it reaches a recall@10 of 0.0706 on the new items
  the shoppers picked (random 0.0030). That is second among the store's models, behind the
  two-tower model (0.0776) and ahead of text neighbours (0.0528).

So the ability the approach promises is in the model, and the default search does not use it. The
first measurement missed this: it ranked new items by the scores of the unrestricted search,
which hold almost none of them, and read 0.0056. The evaluation now asks a searching model the
question the table asks. No rail of the store calls the restricted search yet.

**An engineering finding.** The first export gave every beam of a search its own copy of the
encoder's output and projected it again in every layer. Letting the beams of a history share it
made the search 4.7 times faster on the final model (116 ms to 25 ms per history at 100 beams)
with the same items at the same ranks. Through the engine the policy answers with a p50 of 35 ms,
about what the whole default pipeline of fourteen retrievers and a ranker costs.

Detail: [semantic-ids.md](semantic-ids.md).

## 13. Language models

The recommenders never depend on a language model. The layer is optional and has three modes:
`off` (a test asserts zero provider calls across the whole API), `light` (one-sentence
explanations and bundle names, off the request path, batched and cached) and `full` (adds a
shopping assistant and a re-ranker).

- **Providers.** Fifteen are implemented behind one interface with fallback. Three answered live
  calls, three failed for reasons outside the code (a rate limit, a payment requirement, a local
  runtime that was not running), and nine have no key on the development machine and are tested
  against a mocked transport only.
- **The assistant** runs a bounded tool loop over eight read-only tools. There is no tool that
  writes. A model was seen to say it had added a product without calling anything, so the store
  appends what actually happened.
- **Injection.** Catalog text is untrusted. It never enters a system prompt, it is cleaned and
  fenced, and model output is validated (item ids must come from a tool call in the same turn; a
  re-ranking must be a permutation; no links, prices or percentages). A test runs every feature
  over a catalog whose titles are attack text, with a fake model that does what the attack asks.
- **Secrets.** A test drives every adapter into six failure statuses against a provider that
  echoes the credentials back and asserts that no exception or log record contains the key.

**Does a model re-rank better?** On real validation data (95 users whose top 20 contained a
held-out item, 200 calls):

| Ranking of the top 20 | NDCG@10 | Interval |
| --- | ---: | --- |
| Pipeline order, no model | 0.239 | 0.187 to 0.286 |
| Model, given the pipeline order | 0.231 | 0.184 to 0.281 |
| Model, given a shuffled order | 0.188 | 0.147 to 0.236 |

The model did not improve on the pipeline, and it leans on the order it is given. With 95 users
this is a direction, not a significant difference. The dataset is public and may be in the models'
training data, so any lift would have been an upper bound. The re-ranker stays a Lab feature.

Detail: [llm.md](llm.md).

## 14. Operations

Everything here is optional at run time: Kafka, tracing and the registry are off unless their
setting is set, and the store runs without them.

**Promotion gate.** A model is promoted only if it clears six rules: accuracy above a baseline by
a margin (using the lower bound of its interval), coverage within 20% of the champion, offline
latency, serving p95 under 150 ms, at most 200 MB on disk and at most 450 MB resident. "Not
checked" is never a pass. Applied to 16 models with RP3beta as champion: 1 pass, 14 fail, 1
incomplete, eleven of the failures on coverage alone. That says more about the shipped thresholds
and the choice of champion than about the models; both are the owner's to set.

The gate judges models, and a surface serves a policy. On 2027-01-01 it passed `rp3beta` as the
challenger of the product page's similar rail, whose champion fills every rail from its own
candidates; `rp3beta` alone cannot on 69% of product pages. A promotion therefore checks a seventh
thing, for the policy on its surface: how often it is short of a full slate, against the champion
on the same 2,000 requests through the serving engine, with at most five points more allowed.
That promotion is now refused.

**Releases.** A shadow policy computes slates that are never shown. A canary takes a sticky share
of visitors and rolls back automatically on its error rate or p95. The rollback is exercised in
tests with an injected failing policy and an injected slow one; no real rollback has been
observed. A model registry holds one registered model per surface with `champion` and
`challenger` aliases and refuses a version whose configuration has changed or that the deployment
profile cannot serve.

**Monitoring.** Seventeen monitor readings, 32 alert rules, Grafana dashboards, and drift measures
(population stability, Kolmogorov-Smirnov, total variation, embedding distance and a domain
classifier). Between the training and test periods, item popularity and history length shift and
price is stable; two of the shifted features move by construction. There is no alert delivery.

**Events.** Every stored impression and outcome is copied to Kafka after the database commit and
written to a day-partitioned Parquet lake, exactly once in effect. dbt builds 8 models with 22
tests. A Feast feature store is built from the lake and does not feed the recommenders. Two
Dagster jobs run the model refresh and the event loop. On the real dataset the refresh job took 10
minutes and every refreshed model came out byte for byte the file it replaced, because the data
had not changed.

### A recorded closed-loop run

**All traffic in this run was simulated** and labelled so from the gateway to the warehouse. One
API process with the stream, registry, tracing and dashboards on; a shadow policy on one surface;
a 30% canary on another; the laptop also running two CPU jobs.

| Step | Result |
| --- | --- |
| Traffic, 300 s | 139 simulated visitors, 2,966 requests, no error; 2,658 impressions, 397 clicks, 88 add-to-carts |
| Canary | 35 of 112 visitors on the challenger, 1.0% errors, p95 4.3 ms: not tripped |
| Shadow | 399 slates, overlap with the shown slate 70.9%, and 56.9% of them short of a full slate |
| Warehouse | 36,163 lake rows; warehouse and database agree exactly on requests, slot rows and outcomes |
| Promotion | `champion` moved from one policy to another; the same process served the old one before the reload and the new one after |

The run did not cover retraining inside the loop, a real rollback, real visitors or more than one
API process.

### The serving image

The image holds Python, the core dependencies, the library, the gateway and the configuration.
No PyTorch, no data. The models reach it as a separate pack (48 files, 119 MB, 12 models).

- **The first build was killed by the kernel within seconds** under a 512 MiB limit with four
  concurrent visitors. Three causes: models loaded by concurrent first requests with no lock,
  freed memory not returned to the system, and a hundred threads.
- **After the fixes** (a lock per model, preloading at start, trimming, fewer allocator arenas and
  threads) the container started at 340 MiB and peaked at 371 MiB after sustained load, with no
  kernel kill. That leaves about 140 MiB.
- Paced at 10 requests a second: 1,199 requests, no error, p50 53 ms, p95 114 ms. Flat out: 24
  requests a second with one worker, p95 813 ms, on a busy laptop.

Nothing has been measured on a real host.

Detail: [mlops.md](mlops.md), [deploy.md](deploy.md).

## 15. The storefront and the Lab

**Storefront.** Home, department and category listings, search with typo correction, product
page, cart, checkout with a demonstration wallet (no payment details are ever requested), orders,
wishlist, compare and account. The account page lists what has been logged for the visitor.

**Lab.** Policies, personas, a side-by-side comparison, the leaderboard, a simulator playground,
the language-model mode, the assistant, and an inspector that shows for any tile which retriever
found it, at what rank, what the ranker scored, what each re-ranker did and the propensity it was
shown with. Every analysis is a stored JSON document rendered by one generic page, so a new
analysis needs no new front-end code. Documents built from simulated data carry a badge.

**Checks.**

- Browser tests (Playwright) cover the shopping flow from search to order, listings, keyboard
  paths and reduced motion; each asserts that no page scrolls sideways.
- Accessibility: 52 automated scans (13 pages, two themes, desktop and phone) with no violation
  after fixes, and a test of the contrast of every design-token pair.
- What a screen reader is given, tested on the accessibility tree of 15 pages: a title of its own
  per page, one h1, no skipped heading level, named landmarks, the rating and a bundle's price in
  words, and focus entering the cart's dialogs and returning to the button that opened them.
  Writing that test found two places where focus fell to the top of the page and a star chart
  that counted a different set of ratings from the average above it without saying so; all are
  fixed. Nobody has listened to the store with a screen reader.
- Lighthouse on a quiet machine, production build: accessibility 100 on the three pages measured;
  performance 99 to 100 on desktop; on mobile 98 to 99 on the home page, 93 to 94 on the product
  page, and 93 to 94 on a listing in seven runs of eight with 89 in the eighth. The plan's bar is
  90. Before the storefront was changed for it, the listing scored 82 to 84 on mobile.

**Demo mode.** `reco serve demo` runs the same API and storefront over 240 generated products with
ten models fitted at start-up in about two seconds. It needs no dataset, database, Docker or
keys, and the browser tests in CI run against it.

## 16. Failures and bugs worth knowing

The more useful ones, with how each showed itself or what changed:

| What went wrong | How it showed, or what changed |
| --- | --- |
| Concurrent requests that showed the same bundle failed with a duplicate key (HTTP 500) | The recorded run on Postgres. SQLite serialises writers and cannot reproduce it |
| Simulated visitors were logged as people: the schema had the column and nothing set it | The recorded run, which was then repeated from an empty database |
| A `Secure` cookie over plain HTTP made every request a new visitor | Two recorded runs were thrown away before the runner learned to detect it |
| Experiments, bandits and rollouts ignored the deployment profile; under `live` the home bandit would have replaced the compact pipeline with arms that had lost their ranker | Found while writing up the run, not by it. Such definitions are now dropped at load |
| The response was sent before the request's transaction was committed | Integration tests that failed about one run in three once the machine was under load |
| A bandit impression could be lost for good when its timestamp equalled the cursor | The same failing tests, on one tick of the Windows clock |
| The exploration layer undid a merchandising brand cap | Rules are now a filter on the pool, so exploration chooses only among items that satisfy them |
| Two policies that differed only in a re-ranker setting had the same configuration hash | The hash now includes the re-ranker settings |
| An off-policy reward model scaled the click probability of the j-th action by 1/j | A control world whose true value collapsed as actions were added |
| A weighted per-decision estimator read 0.54 for a logging policy whose logged return was 0.30 | Ended sessions now stay in the denominator, and a test holds the estimator to the logged return |
| A container image built on a full disk reported no error and was full of empty files | The container exited at once with no output. The build now checks itself |
| Parallel jobs exhausted memory: the pagefile grew to 26 GB and left 0.2 GB of disk | Heavy jobs now run one next to another at most |

The first three were found by running the whole loop end to end, not by a test.

## 17. What is not done

**Not built or not run**

- Deployment. The image is measured locally; hosting accounts are the owner's to create.
- Real visitors. Every live mechanism (experiments, bandit, canary, monitors) is tested and has
  seen no real traffic.
- Equal tuning budgets. The neural rows are lower bounds.
- Full-catalog reinforcement-learning runs (they need a larger GPU; running on Colab on
  2027-01-02, the purchase-to-click sweep finished). The full RetailRocket benchmark was run.
- HSTU at the scale of its paper: the layer was trained at SASRec's size on the laptop only
  ([hstu.md](hstu.md)).
- Alert delivery, a scheduled refresh job, and more than one API worker.
- A session with a real screen reader, and a real touch device.
- A clean-clone run of the whole pipeline on a second machine. The data build and sixteen models
  were run from a fresh clone in a Colab VM on 2027-01-01: the dataset is the same (version,
  counts), eight of nine classical rows agree to the printed digits (the ninth exposed the tie
  fault of section 3, since fixed), and six of seven neural models land inside the laptop's
  interval (`sasrec_sampled` is a tenth lower; coverage of the neural rows is one draw). One of
  the six is not the same model: the script made the text vectors after the two-tower model, so
  the two-tower model there trained without its text features (one log line said so; found on
  2027-01-02 and fixed in the script). It scored 0.0104 like the laptop's, with wider coverage
  (0.211 against 0.131). Not run there: Mult-VAE, LightGCN, the learned rankers, the embedding
  models, the semantic-ID retriever, and everything after the models.

**Known weaknesses of what exists**

- The simulator orders some policies differently from real data, and the cause is unknown.
- The live profile cannot recommend a brand-new item on its main rails.
- Under the live profile the policy of the "similar items" rail has too few neighbours of its own
  on more than half of the catalog's product pages, and best-sellers of the category fill it. A
  full installation serves a blend with content neighbours that does not need them (section 5).
- The promotion gate's thresholds fail almost every model and need the owner's decision.
- Nine language-model providers are untested against their real services.
- Approximate nearest-neighbour search loses four in ten of the true top 10 for the softmax-trained
  sequence models. The cause is not known. It does not reach the store, which scores exactly.
- Several literature references in the monitoring write-up are cited from memory and marked so.

**Decisions that are the owner's**

The dataset licence posture, hosting, gate thresholds, whether policies trained on simulated logs
may be offered publicly, the exposure floors of the constrained study, and the bandit's arms and
floor. The build log lists all of them under "Needs the user".

## 18. Where to read more

| Topic | Document |
| --- | --- |
| How the parts fit, the rules the code holds to, the main decisions | [architecture.md](architecture.md) |
| The dataset | [data-card.md](data-card.md) |
| Every model | [model-cards.md](model-cards.md) |
| The search per model: trials, default against best | [tuning.md](tuning.md) |
| Experiments and position bias | [experiments.md](experiments.md) |
| Off-policy evaluation at catalog scale | [ope-catalog-scale.md](ope-catalog-scale.md) |
| Reinforcement learning | [rl.md](rl.md) |
| Multi-task ranker | [multitask-ranker.md](multitask-ranker.md) |
| Semantic IDs | [semantic-ids.md](semantic-ids.md) |
| HSTU layers against SASRec | [hstu.md](hstu.md) |
| Language models | [llm.md](llm.md) |
| Operations and the recorded run | [mlops.md](mlops.md) |
| The serving image | [deploy.md](deploy.md) |
| The store on a made-up catalog | [demo.md](demo.md) |
| The dated build log | [../PROGRESS.md](../PROGRESS.md) |
| The plan and the roadmap | [../PLAN.md](../PLAN.md) |
