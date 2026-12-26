# Semantic IDs and generative retrieval

Stage 11, first extra. A retriever that does not score items: it writes the next item's identifier,
one code at a time. This page says what was built, what was checked against the papers, what it
scored against the zoo, and what it is not.

## 1. The idea

Every other model in the zoo gives each of the 48,000 items its own row of parameters. A model
with **semantic IDs** gives an item a short tuple of codes computed from its content, for example
`(87, 3, 201, 0)`, and trains a sequence model to generate the tuple of the next item from the
tuples of the history. Items with similar text share the first codes, so they share parameters,
and an item nobody has bought still has a tuple the model can write.

The method is TIGER (Rajput et al., "Recommender Systems with Generative Retrieval", NeurIPS 2023,
arXiv 2305.05065). What this project takes from the paper and what it changes:

| | TIGER (checked on the paper, 2026-12-26) | Here |
|---|---|---|
| Content vectors | Sentence-T5, 768 dimensions, from title, price, brand and category | The project's sentence embeddings of the product text, 384 dimensions (`reco train embed-text`) |
| Quantiser | RQ-VAE, 3 levels of 256 codes, latent dimension 32 | Residual k-means, 3 levels of 256 codes, on the vectors themselves |
| Collisions | A fourth code, 0 for every item without a collision | The same |
| Sequence model | Encoder-decoder, 4 layers each, 6 heads of 64, input 128, MLP 1024 | Encoder-decoder, 4 layers each, 4 heads, width 128, MLP 512 |
| User | A hashed user-id token in front of the history | None: every model here reads a history, never a user id |
| Inference | Beam search; invalid IDs are filtered | Beam search restricted to tuples that exist, so every beam is an item |

Residual k-means in place of the RQ-VAE, no user token, an encoder-decoder and "every event is a
training example" follow Snap's study of these design choices ("Generative Recommendation with
Semantic IDs: A Practitioner's Handbook", arXiv 2507.22224, CIKM 2025), which reports on Amazon
Beauty: residual k-means at or above RQ-VAE (Recall@5 0.0422 against 0.0404), encoder-decoder above
decoder-only (0.0396 against 0.0300), sliding-window examples far above one example per user
(0.0396 against 0.0279), no gain from a user token, and little difference between restricted and
free beam search. Those are its numbers on its datasets; none of them was reproduced here.

**No code was taken from either project.** Snap's repository (GRID) is licensed for non-commercial
research only and requires its licence text with any redistribution (read on 2026-12-26); nothing
of it is in this repository. The implementation here was written from the two papers' descriptions.

## 2. What is built

| Piece | File | Torch | What it does |
|---|---|---|---|
| Semantic IDs | `reco/models/semantic.py` | no | k-means with k-means++ seeding, residual k-means, the collision code, and `CodeIndex`: the table of valid tuples as sorted keys, so "may this code follow this prefix" is one binary search |
| Search | `reco/models/semantic.py` | no | `beam_search`: one decoder call per code position for all beams of a batch, restricted to valid tuples; `SemanticIDModel`, the served class |
| Model and training | `reco/train/semantic.py` | yes | The encoder-decoder with explicit masks, the training loop, validation through the served search, export to two ONNX graphs, the parity check; `upgrade_decoder` (`reco train upgrade-semantic`) converts a model exported before the decoder took the beams of a history together |
| Protocol | `reco/train/runner.py` | yes | `semantic_ids` is an entry like every neural model: tune on validation, refit on train plus validation, score test once, save that model |
| Notebook | `notebooks/05_train_neural_models.ipynb` | yes | The same code for Colab; `semantic_ids` is in its model list and needs the text vectors of notebook 04 |

**Tokens.** 0 is padding, 1 starts the decoder, then one block of tokens per code position: code
`c` at position `l` is token `2 + offset[l] + c`. A history of up to 20 items is 80 tokens.

**Training.** Every event of every user that has at least one earlier event is an example: the
encoder reads the codes of up to 20 earlier items, the decoder is given the start token and the
first three codes of the target and must predict all four. Each position has a softmax over its own
codebook only. An epoch draws two million examples.

**Serving.** `encoder.onnx` turns the history into a memory; `decoder.onnx` is called four times,
each time for every live beam, and returns the scores of the next code. A beam that leaves the set
of valid tuples is dropped at once. The result is the `beam` most probable items with their
log-probabilities; `score()` gives those items their log-probability and every other item minus
infinity, which is how the learned ranker treats items outside its candidates. With no history the
model returns nothing and the pipeline falls back, like the other sequence models.

**Searching a part of the catalog.** `CodeIndex.restricted_to(items)` keeps the codebooks and
marks only the tuples of `items` as valid; a beam search over it returns those items and nothing
else, with the probabilities the model gives them (not rescaled to the part). The history is still
written with every item's codes. `SemanticIDModel.score_among(batch, items)` is that search. It
exists because of the new-item result in section 4: the plain search almost never reaches a new
item, so its scores cannot say how the model orders them.

**The beams of a history share its memory.** The decoder takes the prefixes of all beams of a
history together (`prefix [B, A, P]`: A beams, the P positions written so far). Self-attention runs
with each prefix as a row; cross-attention runs with the A x P positions of a history as one
sequence of queries, so the memory's keys and values are projected once per history and layer. The
first export gave every beam a row with its own copy of the memory and projected it again for each:
with 100 beams, 80 memory tokens and four layers that projection was about three quarters of the
decoder's arithmetic (counted from the layer sizes), and the search cost 0.11 s per history in
batches on 16 CPU threads. The measured effect of the change is in section 4.

No PyTorch on the serving path: NumPy and ONNX Runtime.

## 3. What was checked

- **The search is exact when the beam is wide.** On a toy index the beam search with a beam as wide
  as the catalog returns the same order and the same log-probabilities as scoring every item one by
  one (`tests/unit/test_semantic_ids.py`). A narrow beam returns distinct real items with their true
  log-probabilities; a beam wider than the catalog is padded, not invented.
- **The search among a part is exact in the same sense.** With a beam as wide as the part it
  returns exactly those items in the order of their true log-probabilities, also where a narrow
  search over everything holds none of them. The new-item evaluation is tested with a stand-in
  model whose list over the whole catalog holds old items only: it is searched among the new items
  for the recall and over everything for the share of its own top 50 (`tests/unit/test_coldstart.py`).
- **The IDs.** k-means recovers planted clusters and leaves no cluster empty; each residual level
  leaves less variance than the one before, and the reported share equals the reconstruction error;
  the same seed gives the same IDs; the collision code makes every tuple unique.
- **End to end on the CPU** (`tests/unit/test_train_models.py`, in CI's training job): IDs from
  content vectors, eight epochs, validation through the served search, both ONNX graphs, PyTorch
  against ONNX within 1e-3, a score above twice the random level, and the save and load round trip.

## 4. Results

First training run on the store's data, 2026-12-26, laptop GPU:
`reco train run --models semantic_ids --trials 1 --max-minutes 60`. One trial at the default
settings; the 60-minute budget stopped it after 7 epochs.

**The IDs it trains on.** 37,867 distinct tuples for 48,000 items after three levels, 15,622 items
sharing a tuple with at least one other, the largest group 31, so the collision code has 31 values
and the vocabulary 801 tokens. Three levels leave 48% of the variance of the text vectors
unexplained. With four levels there would be 44,545 distinct tuples and a largest group of 14.

**Against the zoo** (50,000 users per period, the same users as every other model, the served beam
search with 100 beams; brackets are 95% bootstrap intervals):

| Model | Validation NDCG@10 | Test NDCG@10 | Test Recall@10 | Test Coverage@10 |
|---|---|---|---|---|
| `sasrec` | 0.0131 | 0.0127 [0.0121, 0.0133] | 0.0207 | 0.176 |
| `rp3beta` | 0.0085 | 0.0081 [0.0076, 0.0086] | 0.0130 | 0.687 |
| `semantic_ids` | 0.0077 [0.0072, 0.0082] | 0.0072 [0.0068, 0.0077] | 0.0125 [0.0118, 0.0133] | 0.038 |
| `text_emb` (nearest neighbours on the same text vectors) | 0.0045 | 0.0043 [0.0040, 0.0047] | 0.0070 | 0.682 |
| `popular` | 0.0032 | 0.0040 [0.0036, 0.0044] | 0.0059 | 0.0003 |

- **Well below SASRec.** 0.0072 against 0.0127 on the test period, with intervals far apart. The
  honest comparison the plan asks for comes out against the generative model at this size and
  budget.
- **At the level of the classical retrievers, a little under the best one.** Its interval touches
  RP3beta's; its recall at 10 (0.0125) is within RP3beta's interval.
- **The sequence model adds a good deal to the content codes.** The same text vectors used as
  nearest neighbours score 0.0043.
- **Narrow.** The top 10 of all users together cover 3.8% of the catalog, against 17.6% for SASRec
  and 68% for the item-to-item models. A beam search returns the most probable tuples, and those
  concentrate.
- **A lower bound for a longer run.** The trial stopped on its time limit while still improving
  (on the 15,000 tuning users, NDCG@10 0.0069 after epoch 6 and 0.0073 after epoch 7; an epoch takes
  9 minutes). SASRec's validation score had peaked (at epoch 6 of the 9 it ran). Both had one trial.

**New shoppers** (`reco eval cold-start`; 7,540 users who first appear in the test period, NDCG@10
over the whole catalog after their first 1, 2, 3 and 5 events):

| Model | 1 | 2 | 3 | 5 |
|---|---|---|---|---|
| `sasrec` | 0.0164 | 0.0213 | 0.0239 | 0.0309 |
| `twotower` | 0.0147 | 0.0185 | 0.0228 | 0.0310 |
| `rp3beta` | 0.0121 | 0.0163 | 0.0213 | 0.0327 |
| `semantic_ids` | 0.0110 | 0.0135 | 0.0158 | 0.0189 |
| `text_emb` | 0.0093 | 0.0105 | 0.0109 | 0.0148 |

Every event helps it, by less than it helps the others: after five events it is at 0.019 where
SASRec, the two-tower model and RP3beta are at 0.031 to 0.033.

**New items: two questions with two answers.** 3,298 items, 6.9% of the catalog, have no
interaction before the test period. They have codes like every other item, because the codes are
cut from the text (k-means saw the text vectors of all 48,000 items and no interaction). 20,000
shoppers with a history picked at least one of them in the test period.

*Does the model offer a new item unasked?* No. Of the 50 items it puts first over the whole
catalog, 0.009% are new, where a random list would hold 6.9%.

*Can it order the new items when asked for new items?* Yes. A beam search that may write only the
tuples of the 3,298 new items (`SemanticIDModel.score_among`, 100 beams) reaches a recall@10 of
0.0706 on the new items these shoppers picked:

| Model | Recall@10 among new items | Recall@50 | New items in its own top 50 |
|---|---|---|---|
| `twotower` | 0.0776 | 0.157 | 1.4% |
| `semantic_ids`, searched among the new items | 0.0706 | 0.137 | 0.009% |
| `ltr` (has the two-tower model among its sources) | 0.0672 | 0.080 | 0.9% |
| `text_emb` | 0.0528 | 0.115 | 8.1% |
| `category_affinity` | 0.0183 | 0.068 | 8.4% |
| `sasrec`, `rp3beta` and every other model that knows an item only by its interactions | 0.001 to 0.005 | 0.011 to 0.020 | 0.00% to 0.05% |
| A random order | 0.0030 | 0.0152 | 6.9% |

- **Among new items it is the second best model of the store**, 23 times the random level, ahead
  of nearest neighbours on the same text vectors (0.0706 against 0.0528) and behind the two-tower
  model. The evaluation computes no interval for this table. If every shopper had picked exactly
  one new item the standard error of each figure near 0.07 would be 0.0018, so the gap to
  `text_emb` is clear and the order of the first three rows is not settled.
- **Unasked, it never gets there.** Every tuple the model was trained to write belongs to an item
  that had been bought, so the probability it gives to a new item's last codes is small next to
  any item with sales, and 100 beams over the whole catalog fill up with those. This is the gap
  between "can generate an unseen item", which the approach promises, and "does": the ability is
  in the model and the default search does not use it.
- **The first measurement of this got it wrong, and the reason is worth keeping.** The evaluation
  ranks the new items by the columns of `score()`. For this model `score()` holds the 100 beams and
  minus infinity everywhere else, so the new items were tied and ordered at random: recall@10
  0.0056, which read as "no better than a model that has never seen the text". Asking the model
  the question the table asks (a search among those items) is what `score_among` is for; every
  model that scores all items answers it with the same columns as before.
- **What the store would need to use it.** A rail that asks for new items ("new for you") can call
  the restricted search as it is. Mixing new items into the ordinary list needs a share of the
  beams reserved for them, or a calibration of the last code. Neither is built.

**The search after the decoder change** (section 2), on the final model: 200 validation histories,
100 beams, the laptop's CPU while a training job used the GPU.

| Decoder | Per history, batches of 64 | One history at a time, median | p95 |
|---|---|---|---|
| One row per beam (first export) | 116 ms | 112 ms | 127 ms |
| Beams of a history share its memory | 25 ms | 28 ms | 31 ms |

4.7 times faster. Both return the same 100 items for every history and the same top 10; the item at
a given rank is the same in 99.98% of the 20,000 slots, with scores that differ by at most 1.4e-6
(items with equal scores can swap). The same comparison on the model fitted on the training period,
made earlier with two other jobs on the CPU, gave 162 ms against 36 ms. `reco train
upgrade-semantic` converted the saved model; it refuses to finish unless the new graph reproduces
the old one on real prefixes (largest difference 0.0 here).

**Through the engine.** The policy `semantic_ids` served 100 of 100 slates of 20 itself, with a
p50 of 35 ms and a p95 of 45 ms and 324 MB resident (`reco ops measure-policy`, the laptop busy
with two other jobs). For comparison, the whole default pipeline of fourteen retrievers and the
ranker measured a p50 of 36 ms on a quieter machine: this one retriever costs as much as all of
that.

**What the run cost.** 5 hours 21 minutes in all: 65 minutes of training with a validation pass per
epoch, 93 minutes for the validation row, 60 minutes for the refit and 101 minutes for the test
row. The two evaluations were made with the first decoder; with the converted one they would take
about a fifth of that. The exported graphs differ from PyTorch by 1.2e-5 at most.

## 5. Limits

- One trial, one seed, a one-hour training budget. No design choice of section 1 was varied, so
  nothing here says which of them matters on this catalog.
- Residual k-means on general-purpose text vectors stands in for the paper's RQ-VAE. A third of the
  items share their three codes with another item and are told apart only by the collision code,
  which carries no meaning.
- The search among a part of the catalog is a method of the model and what the new-item
  evaluation calls. No rail of the store calls it, so nothing served today shows a new item
  through this model.
- The model returns 100 items and nothing else. In a merged pipeline it can add candidates; it
  cannot rank a candidate another retriever found. It is not one of the learned ranker's sources.
- It is not in the live profile: a search costs tens of milliseconds of CPU per request.
