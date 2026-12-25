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
| Model and training | `reco/train/semantic.py` | yes | The encoder-decoder with explicit masks, the training loop, validation through the served search, export to two ONNX graphs, the parity check |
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

No PyTorch on the serving path: NumPy and ONNX Runtime.

## 3. What was checked

- **The search is exact when the beam is wide.** On a toy index the beam search with a beam as wide
  as the catalog returns the same order and the same log-probabilities as scoring every item one by
  one (`tests/unit/test_semantic_ids.py`). A narrow beam returns distinct real items with their true
  log-probabilities; a beam wider than the catalog is padded, not invented.
- **The IDs.** k-means recovers planted clusters and leaves no cluster empty; each residual level
  leaves less variance than the one before, and the reported share equals the reconstruction error;
  the same seed gives the same IDs; the collision code makes every tuple unique.
- **End to end on the CPU** (`tests/unit/test_train_models.py`, in CI's training job): IDs from
  content vectors, eight epochs, validation through the served search, both ONNX graphs, PyTorch
  against ONNX within 1e-3, a score above twice the random level, and the save and load round trip.

## 4. Results

**None yet.** The first training run on the store's data was started on 2026-12-26 on the laptop
GPU (`reco train run --models semantic_ids --trials 1 --max-minutes 60`; log in
`artifacts/logs/semantic-ids.log`). The IDs it trains on: 37,867 distinct tuples for 48,000 items
after three levels, 15,622 items sharing a tuple with at least one other, the largest group 31, so
the collision code has 31 values and the vocabulary 801 tokens; three levels leave 48% of the
variance of the text vectors unexplained. With four levels there would be 44,545 distinct tuples
and a largest group of 14. This section is replaced by the validation and test rows, the comparison
with SASRec on the same users, and the new-item recall when the run has finished.
