# Multi-task ranker (model 19)

One network that estimates every stage of the purchase funnel: click, cart, purchase. It is trained
on two tables and compared with simpler models on each.

| Table | Data | Stages | Served in the store |
|---|---|---|---|
| `rees46_electronics` | REES46 electronics events, **real** | view -> cart -> purchase (no click stage) | No: benchmark only |
| `sim` | Logs of the store's simulator, **SIMULATED** | click -> cart -> purchase | Yes, labelled as simulated |

Every number below comes from one run on 2026-12-25, on a laptop CPU with 2 threads (the GPU was
busy). Both tables are small. Read the results as a working pipeline with honest baselines, not as
evidence that the architecture pays off: on these tables it does not.

## What it is

```
codes, dense features
  -> embeddings + standardised dense features          x_0
  -> 2 cross layers (DCN-V2)                           h
  -> 4 experts, one softmax gate per stage (MMoE)      f^k(h)
  -> one tower per stage                               P(stage k | stage k-1)
  -> running product of the towers (ESMM chain)        P(stage k) per row
```

Code: `reco/train/multitask.py` (PyTorch, training only), `reco/rank/multitask.py` (features and the
ONNX scorer, no torch), `reco/rank/multitask_data.py` and `multitask_sim.py` (tables),
`reco/rank/multitask_metrics.py` and `multitask_report.py` (LightGBM baseline, metrics, Lab document),
`reco/rank/multitask_cli.py` (commands), `reco/rank/multitask_ranker.py` (the model as a pipeline
stage). Settings: `configs/models/multitask.yaml` (fixed defaults,
not tuned).

## Formulas and where they come from

**Cross layer.** `x_{l+1} = x_0 * (W_l x_l + b_l) + x_l`, with `*` the element-wise product and `x_0`
the concatenated embeddings and normalised dense features. Wang et al., "DCN V2", WWW 2021,
arXiv 2008.13535, Eq. 1. Read in the paper (the arXiv PDF, text extracted with `pdftotext`; the
extraction dropped some math glyphs, the structure and equation numbers were read). The full-rank
form is used, in the paper's "stacked" arrangement: the cross network feeds the deep part.

**Shared bottom.** `f^k(h) = sum_i g^k(h)_i f_i(h)`, `g^k(h) = softmax(W_gk h)`, `y_k = t^k(f^k(h))`:
experts `f_i` shared by all stages, one gate `g^k` per stage, one tower `t^k` per stage. Ma et al.,
"Modeling Task Relationships in Multi-task Learning with Multi-gate Mixture-of-Experts", KDD 2018.
**Not verified against the primary source**: the publisher refused the download, and only the
authors and venue were confirmed (Google Research publication page). The formula was read in a
secondary source from the same group, Zhao et al., "Recommending What Video to Watch Next", RecSys
2019, Eq. 1 and Eq. 2, which states "The gating networks are simply linear transformations of the
input with a softmax layer." As in that paper, the gates read a shared hidden layer (here the output
of the cross network), and the gate has no bias.

**Chain and loss.** `pCTCVR = pCTR * pCVR` and
`L = sum_i l(y_i, f_ctr(x_i)) + sum_i l(y_i & z_i, f_ctr(x_i) * f_cvr(x_i))`, both sums over all
impressions, `l` the cross-entropy, no loss on the conversion tower alone. Ma et al., "Entire Space
Multi-Task Model", SIGIR 2018, arXiv 1804.07931, Eq. 1 and Eq. 3. Read in the paper.

The paper has two stages. The third link is this project's extension: tower k estimates
P(stage k | stage k-1), the prediction for stage k is the product of the towers up to k, and every
product gets a cross-entropy term over all rows.

**Why this chain.** The simulator defines `cart = click & ...` and `purchase = cart & ...`, so the
stages are nested by construction and the towers are P(click), P(cart | click), P(purchase | cart).
On REES46 the towers are P(cart | view) and P(purchase | cart); a purchase with no logged cart event
counts as having reached the cart, which keeps the stages nested (1,357 of 24,256 purchases).

## Data

Both tables use one global temporal split. Statistics used as features come from the training period.

**REES46 electronics (real).** 792,943 views, 54,026 cart events and 37,343 purchase events. A row is
the first view of an item in a session: 631,213 rows from 406,743 users.

| | Train | Validation | Test |
|---|---|---|---|
| Period | 2020-09-24 to 2021-01-29 | 2021-01-30 to 2021-02-12 | 2021-02-13 to 2021-02-28 |
| Rows | 506,143 | 61,506 | 63,564 |
| Reached cart | 38,891 | 5,296 | 6,067 |
| Purchased | 18,973 | 2,500 | 2,783 |

REES46 has no impressions, so **the click head cannot be trained on it**. Rules against leakage: a
row belongs to the period of its view; an outcome that falls in a later period is not counted; item
statistics count training-period events strictly before the row's own view; vocabularies and price
bands come from training rows. 6 categorical and 16 dense features. DuckDB reads and filters the
event file; the as-of counting is done in NumPy, because the same counting as DuckDB window
functions took 219 s against 6.7 s.

**Store, SIMULATED.** 200,000 simulated requests on the cached world of the real catalog (48,000
items, world version `41a308703b3f`, loaded, not refitted), 5 slots each from a pool of 20
candidates, served in batches of 1,000 by three stochastic logging policies in turn (uniform,
popularity, category affinity). One row per shown item: 1,000,000 rows.

| | Train | Validation | Test |
|---|---|---|---|
| Rows | 800,000 | 100,000 | 100,000 |
| Clicked | 41,481 | 5,294 | 5,123 |
| Carted | 3,237 | 405 | 406 |
| Purchased | 2,263 | 286 | 284 |

The simulator is stationary and has no clock, so the split is by request order (first 80%, next 10%,
last 10%). It rules out leakage and tests no drift. 5 categorical and 12 dense features, all
computable at serving time from the item table and the visitor's recent history. The simulator's
true probability of every row is stored for evaluation only.

## Protocol and baselines

Fit on train with early stopping on validation (summed loss, patience 3), refit on train plus
validation for the chosen number of epochs, score test once, export the refitted model. Same for
every neural model. Adam, learning rate 0.002, batch 2,048.

Baselines on the same rows: the model without cross layers; the model with one expert; one MLP per
stage on all rows; the conventional chain (each conditional model fitted only on the rows that
reached the previous stage, the setting ESMM argues against); one LightGBM classifier per stage.

Metrics per stage, always over all test rows: AUC, log loss relative to a constant base-rate
prediction, expected calibration error over ten equal-size bins divided by the base rate, mean
prediction divided by observed rate. Intervals are 95% percentile intervals from 300 cluster
bootstrap resamples (users on REES46, requests on the simulated table). "Better" and "worse" mean
the paired log-loss difference from the multi-task model excludes zero.

## Results

Device: CPU, 2 threads, PyTorch 2.14.1. The full tables with intervals, the reliability chart and
table, and the run-to-run tables are in the Lab document `artifacts/lab/multitask.json`.

### REES46 electronics (real), 63,564 test rows, 40,528 users

Neural fits took 176 s in total. ONNX against PyTorch: largest difference 6.6e-07.

Cart, 6,067 positives:

| Model | AUC [95%] | Log loss / base | ECE / base rate | Mean pred. / observed | vs multi-task |
|---|---|---|---|---|---|
| Multi-task | 0.7953 [0.7874, 0.8030] | 0.8276 | 0.049 | 1.01 | reference |
| Without cross layers | 0.7956 [0.7879, 0.8030] | 0.8248 | 0.032 | 0.99 | better |
| One expert | 0.7960 [0.7884, 0.8030] | 0.8313 | 0.139 | 0.86 | worse |
| One MLP per stage | 0.7968 [0.7889, 0.8039] | 0.8245 | 0.083 | 0.93 | better |
| Conventional chain | 0.7968 [0.7889, 0.8039] | 0.8245 | 0.083 | 0.93 | better |
| LightGBM | 0.7963 [0.7882, 0.8039] | 0.8234 | 0.038 | 0.97 | better |

Purchase, 2,783 positives:

| Model | AUC [95%] | Log loss / base | ECE / base rate | Mean pred. / observed | vs multi-task |
|---|---|---|---|---|---|
| Multi-task | 0.7953 [0.7869, 0.8048] | 0.8591 | 0.101 | 1.09 | reference |
| Without cross layers | 0.7958 [0.7871, 0.8055] | 0.8553 | 0.068 | 1.05 | better |
| One expert | 0.7949 [0.7867, 0.8040] | 0.8659 | 0.145 | 0.86 | worse |
| One MLP per stage | 0.7924 [0.7840, 0.8026] | 0.8601 | 0.086 | 1.05 | not separated |
| Conventional chain | 0.7965 [0.7878, 0.8059] | 0.8538 | 0.054 | 0.96 | better |
| LightGBM | 0.7908 [0.7825, 0.8000] | 0.8615 | 0.065 | 1.00 | not separated |

Three seeds per chained variant, log loss / base: multi-task 0.8276 to 0.8342 (cart) and 0.8569 to
0.8638 (purchase); without cross layers 0.8248 to 0.8326 and 0.8553 to 0.8617; one expert 0.8271 to
0.8372 and 0.8564 to 0.8659. The ranges overlap, so the "better" and "worse" above are within what
another seed changes. All AUC intervals overlap.

**Reading.** Every model lands at AUC 0.79 to 0.80 on both stages. The multi-task model does not
beat LightGBM, the single-stage MLPs or the conventional chain on this table.

### Store, SIMULATED, 100,000 test rows, 20,000 requests

Neural fits took 230 s in total (plus 10 minutes for the seed study). ONNX against PyTorch: largest
difference 1.3e-07. "Ceiling" scores the simulator's true probability against the drawn labels.
"Explained" is the share of the variance of the true probability a model accounts for.

Click, 5,123 positives:

| Model | AUC [95%] | Log loss / base | ECE / base rate | Mean pred. / observed | Explained | vs multi-task |
|---|---|---|---|---|---|---|
| Multi-task | 0.7722 [0.7664, 0.7795] | 0.8753 | 0.115 | 0.88 | 0.705 | reference |
| Without cross layers | 0.7735 [0.7679, 0.7807] | 0.8719 | 0.052 | 0.97 | 0.717 | better |
| One expert | 0.7730 [0.7673, 0.7802] | 0.8746 | 0.116 | 0.88 | 0.705 | better |
| One MLP per stage | 0.7733 [0.7673, 0.7805] | 0.8720 | 0.034 | 0.99 | 0.714 | better |
| LightGBM | 0.7731 [0.7678, 0.7806] | 0.8721 | 0.037 | 0.99 | 0.719 | better |
| Ceiling | 0.8209 [0.8151, 0.8266] | 0.8202 | 0.030 | 0.99 | | |

Cart, 406 positives:

| Model | AUC [95%] | Log loss / base | ECE / base rate | Mean pred. / observed | Explained | vs multi-task |
|---|---|---|---|---|---|---|
| Multi-task | 0.8503 [0.8342, 0.8684] | 0.8575 | 0.269 | 0.73 | 0.547 | reference |
| Without cross layers | 0.8483 [0.8306, 0.8681] | 0.8491 | 0.147 | 0.88 | 0.566 | better |
| One expert | 0.8491 [0.8318, 0.8676] | 0.8522 | 0.164 | 0.84 | 0.571 | better |
| One MLP per stage | 0.8447 [0.8269, 0.8650] | 0.8530 | 0.136 | 0.91 | 0.556 | not separated |
| Conventional chain | 0.8458 [0.8303, 0.8666] | 0.8504 | 0.072 | 0.99 | 0.561 | better |
| LightGBM | 0.8411 [0.8229, 0.8616] | 0.8559 | 0.119 | 0.95 | 0.531 | not separated |
| Ceiling | 0.8844 [0.8697, 0.9007] | 0.8005 | 0.101 | 0.96 | | |

Purchase, 284 positives:

| Model | AUC [95%] | Log loss / base | ECE / base rate | Mean pred. / observed | Explained | vs multi-task |
|---|---|---|---|---|---|---|
| Multi-task | 0.8647 [0.8469, 0.8851] | 0.8473 | 0.293 | 0.71 | 0.442 | reference |
| Without cross layers | 0.8652 [0.8485, 0.8866] | 0.8392 | 0.184 | 0.85 | 0.483 | better |
| One expert | 0.8613 [0.8439, 0.8822] | 0.8604 | 0.421 | 0.58 | 0.407 | worse |
| One MLP per stage | 0.8585 [0.8403, 0.8803] | 0.8447 | 0.177 | 1.00 | 0.482 | not separated |
| Conventional chain | 0.8595 [0.8417, 0.8819] | 0.8417 | 0.103 | 1.00 | 0.505 | not separated |
| LightGBM | 0.8591 [0.8409, 0.8792] | 0.8456 | 0.125 | 0.95 | 0.467 | not separated |
| Ceiling | 0.9036 [0.8897, 0.9182] | 0.7810 | 0.132 | 0.95 | | |

Three seeds per chained variant, log loss / base (click, cart, purchase): multi-task 0.8753 to
0.8771, 0.8575 to 0.8674, 0.8423 to 0.8526; without cross layers 0.8719 to 0.8733, 0.8491 to 0.8540,
0.8392 to 0.8442. Here the ranges of the first two stages do not overlap: on this table the cross
layers cost a little, consistently. A possible reason, not tested: the features offered here leave
little cross structure for the layers to find, so they add parameters and noise only.

**Reading.** AUC is the same for all models within the intervals; the purchase head ranks at 0.865
against a ceiling of 0.904. The multi-task model has the highest AUC point estimate on cart and is
second on purchase, but none of that is separated. Its calibration is poor on cart and purchase: it
under-predicts by about 27% and 29%, and only the one-expert variant is further off (on purchase).

### Sample selection

The conventional conditional model is fitted on the rows that reached the previous stage and then
applied everywhere. The simulator's truth lets both be checked outside those rows.

| P(purchase \| cart), simulated test rows | Mean on the 406 carted rows | Mean on all rows | RMSE to truth, carted | RMSE to truth, all rows |
|---|---|---|---|---|
| Simulator's truth | 0.698 | 0.554 | | |
| Multi-task tower | 0.695 | 0.749 | 0.136 | 0.243 |
| Conditional model (carted rows only) | 0.710 | 0.664 | 0.089 | 0.159 |

Both are close on the selected rows and both are too high outside them (0.75 and 0.66 against a true
0.55). The conditional model's bias from selection is visible; the multi-task tower's error outside
the selected rows is larger, not smaller. The ESMM loss constrains only the product, and where
P(click) and P(cart | click) are tiny the product says almost nothing about the last tower. On
REES46 the observed P(purchase | cart) on carted test rows is 0.459; the multi-task tower averages
0.485 there and the conditional model 0.467; nothing is observed outside those rows.

What the chain does deliver is the per-impression probability itself. A conversion model fitted on
clicked rows, read as a per-impression probability, is off by the inverse of the click rate; the
unit test `test_chain_is_calibrated_over_impressions_where_a_clicked_only_model_is_not` shows this
on a planted funnel.

### Why the served model is miscalibrated

On the simulated test rows the multi-task model's mean prediction is 0.88, 0.73 and 0.71 of the
observed rate for click, cart and purchase. A check on validation rows only (training rows for
fitting, test rows not read; `learning rate 0.002`, seed 0, ten epochs) shows the cause:

- At the epoch early stopping selects, the model is calibrated on validation: 1.00, 0.98 and 0.94.
- From one epoch to the next the same ratio for purchase moves between 0.84 and 1.07 (cart: 0.86 to
  1.10), while the validation loss stays within 0.2203 to 0.2216.

Early stopping picks an epoch whose level happens to be right. The refit on train plus validation
repeats the epoch count, not that choice, and lands on an unselected draw. With about 6 to 8
positives per batch in the later stages the level is noisy at this learning rate. The all-rows single-stage MLPs
ran more epochs and came out closer (1.00 on purchase). Remedies not applied here, because they
would need a rerun that the machine could not afford on the day: a lower or decaying learning rate,
averaged weights, or a recalibration step fitted on validation. Ranking is not affected by a shift
of level.

## Serving

`reco.rank.multitask.MultiTaskScorer.load("artifacts/multitask/sim/model")` reads `model.onnx`,
`spec.json` and `items.npz` and never imports torch. `score_candidates(history, candidates,
position)` returns the click, cart and purchase probabilities per candidate; `predict(x)` scores
prepared feature rows. Standardisation is inside the graph. The spec carries `simulated: true`, and
the scorer exposes it as `scorer.simulated`.

**In the store.** `reco rank multitask publish` copies the simulated store model to
`artifacts/models/multitask` behind `reco.rank.multitask_ranker.MultiTaskRanker`, which gives it the
interface the engine expects from a learned ranker (`rank`, `explain`, `bind`), so a policy names it
under `ranker:` like the LightGBM ranker. The command refuses a model whose world was fitted on
another dataset version. One policy uses it, `addons_multitask` ("Add-ons by purchase probability")
in `configs/policies.yaml`:

- Candidates: the complement retrievers' lists, kept short (40 + 40 + 20), because the ranker
  replaces the retrieval order and what it may choose from has to be complements already.
- Order: the purchase head, P(click, cart, purchase) per impression, with every candidate scored at
  slot 0 so the position feature cancels out. The history is the surface's seed (the cart at
  checkout), cut and left-padded to the 20 items the simulated world uses.
- Label: `trained_on: simulated`. The Lab shows the warning badge and every response carries
  `simulated_training_data: true`. It is not the default of any surface; pick it in the Lab.
- After it: the usual re-rankers and the exploration layer, with propensities logged.

Measured on this machine with the published model: 600 candidates ranked in 1.6 ms (after a
one-time 0.1 s session start), 5 ms for a whole request through the API.

**What the inspector shows for it.** The network has no additive decomposition, so the "feature
contributions" of this ranker are an occlusion measure: the change in the log-odds of the purchase
head when one feature of the item is replaced by its mean over the items shown. Positive means the
item's own value ranks it higher than the list's average value would. Unlike the LightGBM
contributions they do not sum to the score. Features that are the same for every candidate (slot,
history length) cannot change the order and are left out; the category codes are not occluded.

Until the calibration issue above is fixed the head is used for ordering only, not as a probability
in an expected-revenue formula.

## Running it

```bash
uv run --no-sync python -m reco rank multitask prepare --source sim --requests 200000
uv run --no-sync python -m reco rank multitask prepare --source rees46
uv run --no-sync python -m reco rank multitask train --source sim --extra-seeds 2
uv run --no-sync python -m reco rank multitask report --source sim --boot 300
uv run --no-sync python -m reco rank multitask publish        # makes the policy available
```

`train` runs PyTorch only; `report` fits LightGBM, computes the metrics and writes the Lab document
in a process that never loads torch. Colab: `notebooks/07_multitask_ranker.ipynb`.

Measured on this machine: on Windows with the cu126 build, a CPU-only torch process started with
`CUDA_VISIBLE_DEVICES=-1` (or `99`, an id that matches no device) died with an access violation
about every 90 seconds (7 of 7 probe processes; a GPU training job was running at the time). With
the variable unset and `--device cpu` passed, none of 5 probes and none of the training runs died.
The cause was not found. Force the CPU with `--device cpu`, not with the environment variable.

## Limits

- Both tables are small and were trained on a CPU. The simulated test period has 284 purchases; its
  intervals are wide.
- Settings are fixed defaults. Nothing was tuned, for the network or for LightGBM.
- The measured runs were made before a seeding fix: the initial weights of a fit depended on what
  the process had run before, not only on the seed. The numbers are one valid draw each but will not
  reproduce to the last digit. The fix is in `tune_then_refit`. CPU threading adds its own small
  run-to-run differences.
- The store model is trained on SIMULATED logs. Its click stage is capped by the simulator's latent
  taste vector, which no feature exposes (ceiling AUC 0.821 against 0.772). The position effect it
  learned is the simulator's examination curve.
- The REES46 model is never served: its items are anonymous. The multi-category month is not on this
  machine; the notebook runs the same code on it.
- The MMoE formula is unverified against its primary source (see above).
- Intervals cover the sampling of test rows only. Only the three chained variants have a seed study.
