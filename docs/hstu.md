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

**None yet.** The model has passed its tests on a small synthetic dataset and has not been trained on
the store's data. The run is `reco train run --models hstu --trials 1 --max-minutes 60`, the same
budget SASRec had; this section is replaced by its validation and test rows next to SASRec's when
it has finished.
