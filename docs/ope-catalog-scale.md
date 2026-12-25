# Off-policy evaluation when the action space is the catalog

**Simulated data.** Everything here is measured in the shopper simulator (`reco/sim/`), where the
true value of a policy is known. Nothing is measured on shoppers.

The off-policy benchmark of Stage 6 evaluates policies that choose among 20 candidates. A
recommender chooses from the catalog. This page asks what happens to importance weighting at that
scale, whether an action embedding rescues it, and what the store's own logs can and cannot
support. Code: `reco/ope/catalog_scale.py`; tests: `tests/unit/test_ope_catalog_scale.py`; Lab page
Off-policy evaluation, section "One item from the whole catalog".

## 1. The estimators

Saito and Joachims, "Off-Policy Evaluation for Large Action Spaces via Embeddings", ICML 2022
(<https://arxiv.org/abs/2202.06317>; sections 2 to 4.1 were read from the PDF on 2026-12-26).

| Estimator | Weight of a logged row | Needs |
|---|---|---|
| IPS | `pi(a\|x) / pi_0(a\|x)` | common support over actions (their Assumption 2.1) |
| MIPS | `p(e\|x, pi) / p(e\|x, pi_0)`, with `p(e\|x, pi) = sum_a p(e\|x, a) pi(a\|x)` | common support over embeddings (3.1) and no direct effect: the action affects the reward only through `e` (3.2) |

When 3.2 fails, the bias of MIPS is their Theorem 3.5; its variance is never above that of IPS
(Theorem 3.6); a coarser embedding lowers the variance and raises the bias, so the embedding is
a choice (section 3.2).

Here the embedding is a deterministic code of the item (its category, its shelf, a cluster of its
text vector). `p(e | x, pi)` is then the sum of `pi` over the items that carry the code, and since
both policies are known it is computed, not estimated: this is the paper's "MIPS (true)". The
paper's estimation of `pi_0(a | x, e)` (section 3.3) is not implemented.

## 2. The setup

- One item is shown per request, from `n` catalog items (nested random subsets of 20, 200, 2,000
  and 20,000 items, then all 48,000). The reward is a click with the simulator's attraction
  probability for that shopper and item.
- The two policies of the Stage 6 benchmark. Logging: popularity. Target: popularity inside the
  shopper's categories. Each draws from its own ranking by the store's rule,
  `(1 - epsilon) * softmax(-rank / temperature) + epsilon / n` (logging: temperature 8, epsilon
  0.5; target: 4 and 0.2).
- A fixed population of 2,000 simulated shoppers; a log is 10,000 requests drawn from them.
- Embeddings, coarse to fine: 16 k-means clusters of the product-text vectors; category (255
  codes); shelf, the leaf category (837); pairs of two residual k-means codes of 256 over the text
  vectors (15,218 distinct).
- Because the policies and the click model are known, the mean and variance of IPS, clipped IPS
  (at 10) and MIPS are computed in closed form over the population:
  `E[w r] = mean_x sum_a pi_0 w q` and `E[(w r)^2] = mean_x sum_a pi_0 w^2 q`. Bias and RMSE need
  no sampling. SNIPS is a ratio and comes from 200 sampled logs, which also check the closed forms.

Three designs: **full support** (the exploration pool is the whole action set, so every action has
at least `epsilon / n` under the logging policy); a **control** world in which the click
probability of an item is replaced by the mean over the items on its shelf, so that Assumption 3.2
holds for the shelf by construction; and **the store's rule** (each policy draws only from the top
60 of its own ranking, as the engine does).

## 3. Results

Seed 0, `reco ope catalog-scale`, 539 s on the laptop.

**Full support: RMSE of a log of 10,000 requests.**

| Actions | True value | IPS | SNIPS | Clipped IPS | MIPS, 16 text clusters | MIPS, category | MIPS, shelf | MIPS, text-cluster pairs |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 20 | 0.038 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 | 0.003 |
| 200 | 0.112 | 0.015 | 0.014 | 0.035 | 0.025 | 0.013 | 0.013 | 0.015 |
| 2,000 | 0.150 | 0.056 | 0.049 | 0.097 | 0.047 | 0.026 | 0.032 | 0.052 |
| 20,000 | 0.160 | 0.189 | 0.131 | 0.126 | 0.049 | 0.034 | 0.047 | 0.131 |
| 48,000 | 0.159 | 0.297 | 0.180 | 0.125 | 0.048 | **0.034** | 0.047 | 0.145 |

**The whole catalog, full support.**

| Estimator | Bias, share of the true value | Standard deviation | RMSE | Largest weight |
|---|---:|---:|---:|---:|
| IPS | 0% | 0.297 | 0.297 | 16,988 |
| Clipped IPS (10) | -78% | 0.004 | 0.125 | 10 |
| SNIPS (sampled) | -3% | 0.180 | 0.180 | |
| MIPS, 16 text clusters | -30% | 0.010 | 0.048 | 45 |
| MIPS, category | -17% | 0.020 | 0.034 | 4,222 |
| MIPS, shelf | -16% | 0.040 | 0.047 | 10,304 |
| MIPS, text-cluster pairs | -13% | 0.143 | 0.145 | 16,988 |

**Control: clicks depend on the item through its shelf only.**

| Actions | IPS, RMSE | MIPS by shelf, RMSE | MIPS bias | MSE of IPS / MSE of MIPS |
|---:|---:|---:|---:|---:|
| 20 | 0.003 | 0.003 | 0 | 1.0 |
| 200 | 0.014 | 0.013 | 0 | 1.3 |
| 2,000 | 0.051 | 0.027 | 0 | 3.5 |
| 20,000 | 0.163 | 0.038 | 0 | 18.3 |
| 48,000 | 0.257 | 0.039 | 0 | 42.6 |

**The store's rule: each policy draws from the top 60 of its ranking, whole catalog.** 69% of the
target's probability is on items the logging policy could never show for that shopper. True value
0.189.

| Estimator | Bias, share of the true value | Standard deviation | RMSE | Largest weight |
|---|---:|---:|---:|---:|
| IPS | -73% | 0.006 | 0.139 | 21 |
| Clipped IPS (10) | -75% | 0.005 | 0.143 | 10 |
| SNIPS (sampled) | -15% | 0.018 | 0.033 | |
| MIPS, 16 text clusters | -36% | 0.012 | 0.069 | 119 |
| MIPS, category | -36% | 0.015 | 0.070 | 118 |
| MIPS, shelf | -47% | 0.015 | 0.090 | 118 |
| MIPS, text-cluster pairs | -71% | 0.006 | 0.135 | 38 |

## 4. Reading

- **IPS does not survive the catalog.** Unbiased throughout, its error grows 110-fold from 20 to
  48,000 actions and ends at nearly twice the value it estimates. The largest weight is 16,988.
- **An embedding buys back most of it, at a price.** By category the error is 8.8 times lower
  than IPS at the whole catalog, and the estimate is 17% low, because in this world an item
  matters beyond its category (the simulator's attraction reads the item's own factors and
  quality). Finer codes are less biased and noisier; the 16 text clusters are the most biased.
  Category has the lowest error at every size from 200 up. No embedding tried here is both
  unbiased and useful.
- **Clipping is not a fix at this scale.** It removes the variance and 78% of the value.
- **The paper's result reproduces when its assumption holds.** In the control world the bias of
  MIPS by shelf is zero to twelve decimals (a unit test) and the MSE ratio to IPS grows from 1.0
  at 20 actions to 42.6 at 48,000. The paper reports 1.38 at 10 actions and 12.38 at 5,000 in its
  own synthetic world, with estimated weights (section 4.1.2); the worlds differ, the direction
  and the growth are the same. A coarser code than the true one (category) is 4% biased there and
  still has the lower error, 0.020 against 0.039: the trade of their section 3.2.
- **Under the store's own rule no estimator is right.** The engine lets a policy show only the top
  60 of its ranking, so a target policy that ranks differently puts most of its probability where
  the log has none. IPS is then 73% low with small weights and a small spread: its interval would
  be narrow and wrong. The one symptom in the log is the mean weight, 0.31 instead of 1, which is
  the share of the target's probability the log can speak for. SNIPS divides by that sum and is the
  least wrong (-15%). MIPS needs support over embeddings, which the coarse codes come closer to
  (-36%) than the fine ones (-71%).
- **What follows for the store.** Its logs support off-policy evaluation of policies that
  re-order the logged pool: re-rankers, reward presets, exploration settings. That is what Stage 6
  and Stage 7 evaluate. A policy that retrieves different items is judged on the temporal split
  (offline) or in an experiment, not by reweighting these logs. A mean weight far below 1 is the
  check that tells the two cases apart, and the estimators report it.

## 5. What was checked

- The closed forms against `reco.ope.estimators.mips` on sampled data, and against 200 sampled
  logs per design (bias within 5 standard errors).
- The closed-form bias of MIPS against the formula of Theorem 3.5, term by term, on a small case
  (equal to twelve decimals).
- Limits that must hold exactly: IPS unbiased under full support; the item itself as the embedding
  is IPS; one code for everything is the mean of the log; zero bias in the control world for the
  mediating code and every finer one.
- The reward model, after a mistake: the first version passed the action set to a helper that
  reads columns as slate positions and scaled the click probability of the j-th action by 1/j. The
  control world exposed it (its true value collapsed as actions were added). A test now pins the
  value under uniform policies to the mean attraction, in any order of the actions.

## 6. Limits

- One simulated world, two policies, one seed, one log size. The size of the direct effect, and
  so the bias of each embedding, is a property of this simulator.
- The embedding is a known function of the item. The harder case of the paper, estimating the
  marginal weights from data, is not built.
- No doubly robust estimator at this scale (a reward model over 48,000 actions was not fitted).
- The sampled spread of IPS at 48,000 actions is itself unstable (heavy tails); the closed form is
  what the tables report.

## 7. Reproduce

```bash
uv run reco ope catalog-scale        # writes artifacts/ope/catalog_scale.json, updates the Lab page
```
