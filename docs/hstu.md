# HSTU layers against SASRec at equal size

Stage 11 extra. HSTU is the encoder of Meta's generative recommender (Zhai et al., "Actions Speak
Louder than Words: Trillion-Parameter Sequential Transducers for Generative Recommendations",
ICML 2024, arXiv 2402.17152). This page says what of it was built here, what was left out, and
what it scored against SASRec on the store's data.

**What this is not.** The paper's claims are about scale: sequences of thousands of events, action
and item tokens interleaved, trillions of parameters, and an inference algorithm for ranking many
candidates at once. None of that is here. What is here is the layer, at the size of this project's
SASRec, with everything around it held equal. The result says whether the layer helps on this
dataset at this size and nothing about HSTU at industrial size.

## 1. The layer

Read from the paper (arXiv v3, section 3, equations 1 to 3) on 2026-12-26:

```
U, V, Q, K = Split(silu(f1(X)))          (1) pointwise projection
A V        = silu(Q K^T + rab) V         (2) spatial aggregation
Y          = f2(Norm(A V) * U)           (3) pointwise transformation
```

`f1` and `f2` are one linear layer each, `Norm` is layer norm, layers are joined by residual
connections. Three things differ from a Transformer layer:

- **No softmax over the sequence.** The weight of an earlier item is `silu` of its own score,
  whatever the other items score. The paper's reason: the number of related earlier items is a
  signal of how strong a preference is, and a softmax normalises it away.
- **No feed-forward sub-layer.** The gate `U`, computed from the layer's input, multiplies the
  aggregated values and takes its place.
- **A relative attention bias** `rab` with a positional and a temporal part is added to the
  scores.

| | Paper or authors' code | Here | Why |
|---|---|---|---|
| Equations 1 to 3 | As above | The same; a test writes them out with loops and compares (`test_hstu_layer_is_the_three_equations_of_the_paper`) | |
| Input norm, score scale, weight scale | Not in the paper. The authors' code (read on 2026-12-26) applies a layer norm to the layer's input, scales the score by `1 / sqrt(d_qk)` and divides the weights by the padded sequence length | The same, with the maximum history length as the divisor | A divisor that changed with the batch's padding would make training and serving differ |
| Head sizes | `d_qk = d_v = d / heads` in the authors' public configurations | The same | |
| Relative bias, position | After Raffel et al. (2020), shared by the heads | One learned bias per distance between two positions, shared by the heads, no bucketing | Histories here are at most 50 items |
| Relative bias, time | A bucketed function of the time between two events | None | A history in this project is a list of items with no timestamps. The paper itself drops the bias on its dataset without timestamps |
| Input to `f2` | Equation 3. The authors' code appears to concatenate `U` and `X` to it (inferred from tensor shapes, not verified) | Equation 3 | The paper is the source that was verified |
| Output and loss | Cosine similarity with a temperature of 0.05, sampled softmax with 128 negatives (public configurations) | The harness of this project's SASRec: layer norm, dot product with the item table, full cross-entropy | So that the two models differ in the layer only |
| Stochastic length, action tokens, M-FALCON | Described for sequences of thousands of events and for ranking | Not built | Not applicable at 50 items and one event type |

No code was taken from the authors' repository (Apache 2.0). Its README asks for a GPU with 24 GB
for most datasets; the model here is small enough for the laptop's 4 GB.

## 2. What is built

| Piece | File | What it does |
|---|---|---|
| Layer and encoder | `reco/train/sequential.py` (`_HSTUBlock`, `HSTUEncoder`) | The layer above; the encoder has SASRec's item and position embeddings in and SASRec's layer norm out |
| Training | `reco/train/sequential.py` (`fit_sequential("hstu", ...)`) | SASRec's batches, losses, early stopping and export |
| Protocol | `reco/train/runner.py` (`hstu`) | Tune on validation, refit on train plus validation, score test once, save that model |
| Serving | `reco/models/onnx_models.py` (`SequenceEncoderModel`) | The class that serves SASRec: an ONNX encoder and the item table. No PyTorch |
| Policy | `configs/policies.yaml` (`hstu`) | Selectable in the Lab; not in the live profile |
| Notebook | `notebooks/05_train_neural_models.ipynb` | `hstu` is in its model list |

## 3. What was checked

- **The layer is the equations.** For random inputs the layer's output equals a computation with
  explicit loops over heads and positions, including the bias per distance and the residual. The
  same test asserts that a row's weights do not sum to one and that some are negative.
- **Causality and padding.** Changing the last item changes no earlier position; a sequence gives
  the same vectors with and without its padding columns; a padded row produces no NaN.
- **End to end on the CPU** (in CI's training job): training with full cross-entropy and with
  sampled softmax, the ONNX export within 1e-3 of PyTorch, a score above twice the random level,
  and the save and load round trip.

## 4. Results

Run on 2026-12-26 on the laptop GPU: `reco train run --models hstu --trials 1 --max-minutes 60`,
the command and budget SASRec had. Both models: one trial at the same settings (width 96, 2 layers,
2 heads, 50 items, dropout 0.2, learning rate 0.001, full cross-entropy over the catalog), stopped
on the validation period, refitted on train plus validation, scored once on the test period
through the exported ONNX model. 50,000 users per period, the same users for both; brackets are 95%
bootstrap intervals.

| | `hstu` | `sasrec` |
|---|---|---|
| Validation NDCG@10 | 0.0133 [0.0127, 0.0140] | 0.0131 [0.0124, 0.0137] |
| Validation Recall@10 | 0.0208 [0.0199, 0.0218] | 0.0210 [0.0200, 0.0222] |
| Test NDCG@10 | 0.0124 [0.0118, 0.0131] | 0.0127 [0.0121, 0.0133] |
| Test Recall@10 | 0.0196 [0.0186, 0.0207] | 0.0207 [0.0197, 0.0218] |
| Test Recall@50 | 0.0579 [0.0564, 0.0598] | 0.0596 [0.0579, 0.0613] |
| Test Coverage@10 | 0.167 | 0.176 |
| Test Diversity@10 | 0.632 | 0.639 |
| Epochs chosen on validation | 4 (of 7 run) | 6 (of 9 run) |
| Seconds per training epoch, refit | 244 to 249 | 227 to 232 |
| Parameters in one layer | 46,994 | 74,784 |
| Exported model against PyTorch, largest difference | 9.5e-6 | 9.5e-6 |

- **The two are not separated.** HSTU is ahead by 0.0002 on validation and behind by 0.0003 on
  test, and every pair of intervals overlaps almost entirely. At this size, on this dataset, the
  layer makes no measurable difference to accuracy.
- **It gets there with less.** An HSTU layer has 37% fewer parameters than the SASRec layer it
  replaces (no feed-forward sub-layer), and its best validation score came after 4 epochs where
  SASRec's came after 6. On the 15,000 tuning users its validation score was ahead of SASRec's
  after each of the first four epochs (0.0110, 0.0129, 0.0129, 0.0134 against 0.0105, 0.0119,
  0.0124, 0.0128), by amounts that are each inside the noise of 15,000 users. One seed each, so
  the earlier peak is an observation, not a result.
- **It is not faster per epoch here.** 244 to 249 seconds an epoch against 227 to 232. The two were
  trained on different days with different other jobs on the machine, so the 7% is not a
  measurement of the layers; it does say that dropping the feed-forward sub-layer bought no speed
  that shows at this size, where the cross-entropy over 48,000 items dominates a step.
- **Cold start is the same story.** For shoppers who first appear in the test period, NDCG@10
  after 1, 2, 3 and 5 events is 0.0172, 0.0205, 0.0234 and 0.0310, against SASRec's 0.0164, 0.0213,
  0.0239 and 0.0309 (7,540 users). On items first seen in the test period both sit at the random
  level: an item is a row of the embedding table, and a row no purchase has touched says nothing.
- The paper reports HSTU ahead of SASRec at equal configuration on three public datasets (for
  example NDCG@10 0.1720 against 0.1603 on MovieLens-1M, its Table 4). The authors' public
  configuration for that dataset uses histories of up to 200 items, a cosine output with a
  temperature, sampled softmax and about 100 epochs. This run neither contradicts nor reproduces
  that: the setting differs in each of those respects, and the histories here have a median of 7
  items.

## 5. Limits

- One trial and one seed for each model, so "not separated" is the whole finding.
- No time-aware bias. The dataset has timestamps, but a history in this project is a list of
  items; giving every model the times as well is a change to the serving interface that was not
  made for one model.
- The larger configuration of the paper (four times the layers, twice the heads) was not run. It
  fits the notebook (`hstu` with `n_layers` 8 and `n_heads` 4 in
  `notebooks/05_train_neural_models.ipynb`) and has not been timed.
- `hstu` is not one of the learned ranker's sources, so it changes nothing the store serves by
  default. It is a policy of its own in the Lab.
