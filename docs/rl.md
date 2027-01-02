# Reinforcement learning and reward presets (Stage 7)

**Everything in this document that is not marked "real data" was trained and measured in the simulator
(`reco/sim`). It describes modelled shoppers, not people.** The world is fitted on the real catalog and real
purchase histories; how shoppers examine, click, buy and leave is assumed. The Lab documents built from
these results (`presets`, `rl`) carry the "Simulated data" badge, the result files carry `simulated: true`,
and models trained on simulated logs say so in their metadata.

**Scale.** The numbers below are laptop-scale CPU runs made on 2026-12-25 while the GPU was busy: the fitted
world restricted to its 3,000 most popular items (of 48,000), three seeds. Intervals are 95% Student-t
intervals over the three seeds, so they are wide and say so. The studies that were first cut for memory
(R3 in the remaining simulator variants, the presets in all nine, the ratio sweep, SQN against SAC, and a
reduced RetailRocket run) were finished on 2026-12-26; their results are under "Finished on 2026-12-26".
The full RetailRocket benchmark (real data, all sequences, three seeds) ran on the laptop's GPU and ended on
2027-01-02; it has its own section. The full-catalog runs need a larger GPU; the commands are at the end. Of
them the ratio sweep is finished (2027-01-02, under "Finished on 2026-12-26"); the presets and SQN against
SAC were still running when this was written. Constrained policy learning (Stage 11) was added on 2026-12-26 at the same scale
and has its own section. The Decision Transformer (R4) was added on 2027-01-02 at the same scale.

## What was built

| Piece | Module | Needs torch | What it is |
|---|---|---|---|
| R1 | `reco/rl/policy_gradient.py` | no | Softmax policy over the candidate pool, linear in nine observable features. Gradients: IPS, self-normalised IPS, doubly robust, and the Top-K correction of Chen et al. (2019) |
| Presets | `reco/rl/rewards.py` | no | The six reward presets as functions of a logged interaction; the ratio sweep; the balanced mix |
| R2 | `reco/rl/sqn.py`, `sqn_job.py`, `jobs.py` | training only | GRU or SASRec encoder with a supervised head and a Q-head; supervised, SQN and SAC losses of Xin et al. (2020); a Lagrange multiplier for the constrained preset; export to the served form (ONNX encoder plus head) with a parity check |
| R2 metrics | `reco/rl/preset_eval.py`, `sessions.py` | no | Hit rate and NDCG split by click and purchase, coverage, intra-list diversity, popularity rank, price; session outcomes in the simulator |
| R2 benchmark | `reco/rl/benchmark.py` | training only | RetailRocket (real data) under the protocol of Xin et al.: GRU, GRU-SQN, GRU-SAC and a tuned GRU4Rec |
| R3 | `reco/rl/offline.py`, `qmodels.py` | no | Behaviour cloning, double DQN, discrete CQL, discrete BCQ and fitted Q evaluation on a small MLP with hand-written gradients |
| R3 estimators | `reco/rl/seq_ope.py` | no | Per-decision importance sampling, its weighted form, the sequential doubly robust estimator, with effective sample size per step |
| R4 | `reco/rl/dt.py` | yes | Decision Transformer over sessions of candidate pools: return-to-go, request and shown-candidate tokens, a causal Transformer, the policy that is asked for a return and counts it down; the same model without the return token; behaviour cloning on the best sessions |
| Constrained | `reco/rl/constrained.py` | no | Policy learning under constraints from a log: the game of Le, Voloshin and Yue (2019) between a price per constraint and a best-response learner, its duality gap, the mixture policy, and a check of how well the log evaluates a constrained signal (added 2026-12-26, see "Constrained policy learning") |
| Runs | `reco/rl/experiments.py`, `worlds.py` | no | One cell per simulator variant and seed; intervals over seeds; the check for rankings that flip between variants; resumable |
| Lab | `reco/rl/report.py` | no | The Lab documents `presets` and `rl` |
| CLI | `reco/rl/cli.py` | no | `reco rl r1 / presets / ratio / modes / r3 / r4 / constrained / constrained-check / merge / benchmark / report / export-presets` |
| Notebook | `scripts/build_rl_notebooks.py`, `notebooks/06_rl_reward_presets.ipynb` | yes | The GPU jobs (presets at full catalog, RetailRocket benchmark), self-contained |

No library for offline RL, off-policy evaluation or simulation was used (no d3rlpy, Open Bandit Pipeline,
SCOPE-RL or RecSim). Each algorithm was written from its paper and is tested against a case with a known
answer (see "What the tests prove").

## Rules that were kept

- **A policy is never valued by the model that trained it** (PLAN.md section 8.4). The value of a policy is
  its Monte Carlo return in the simulator. Estimates from logs come from separately fitted models on logs the
  policy was not trained on, and are shown next to the truth. A Q-function's opinion of its own policy is
  shown in one column, labelled, so it can be compared with the truth.
- **Several seeds and several simulators.** Each simulator variant in `reco/sim/variants.py` changes one
  assumption about shoppers. In every cell the log is generated, the policies are trained and the truth is
  measured inside that variant. A ranking that changes between variants is reported as a finding.
- **No deterministic policy.** Every learned policy acts through the exploration layer or keeps a uniform
  floor (5% for the offline-RL policies), and its propensities are exact.
- **The serving path does not import torch.** Only `reco.rl.sqn` and `reco.rl.sqn_job` import it; a test
  imports everything else in a fresh process and checks that torch was not loaded.

## R1: off-policy policy gradient

**Setting.** One request: a pool of 20 candidates, the policy picks. The logging policy is the category
ranker behind a wide exploration layer (rank temperature 3, uniform floor 0.2), so every candidate has a
real chance and the propensities are exact. 40,000 logged requests per cell for training, a second 40,000
for off-policy estimates, 60,000 simulated requests for each true value.

**Policy.** pi(a | s) = softmax over the pool of w . x(s, a), with x the eight pool features the rule-based
rankers also see plus log price. Linear on purpose: the point of R1 is the gradient estimator, and a linear
policy can be checked by finite differences.

**Gradients** (the formulas were checked against the papers on 2026-12-25):

- IPS: mean of (pi / p_log) r grad log pi, weights capped at e^3 (the cap of Chen et al.).
- Self-normalised: the same divided by the mean weight.
- Doubly robust: a cross-fitted reward model q as a control variate, sum_a pi(a) q(a) grad log pi(a) plus the
  importance-weighted residual.
- Top-K (Chen et al., WSDM 2019, arXiv 1812.02353): the IPS term multiplied by
  lambda_K = K (1 - pi)^(K-1), which is the derivative of the probability 1 - (1 - pi)^K that the item
  appears among K independent draws. Its assumptions are the paper's: at most one item of the slate is
  interacted with, and the reward of an item does not depend on the others.

**Measured (simulated, base variant, 3,000 items, 3 seeds; clicks per request).**

| Policy | 1 slot, true value | 5 slots drawn from the softmax | 5 slots by rank through the exploration layer |
|---|---|---|---|
| Logging policy | 0.0821 [0.0811, 0.0830] | | 0.1823 [0.1822, 0.1824] |
| Uniform random | 0.0525 [0.0521, 0.0529] | | 0.1198 [0.1194, 0.1202] |
| Popularity ranker | 0.0577 [0.0572, 0.0583] | | 0.1301 [0.1297, 0.1306] |
| Category ranker (hand-written) | 0.0988 [0.0976, 0.1000] | | 0.2135 [0.2132, 0.2138] |
| IPS gradient | 0.0953 [0.0933, 0.0973] | 0.2040 [0.2006, 0.2074] | 0.2184 [0.2142, 0.2227] |
| Self-normalised | 0.0953 [0.0942, 0.0964] | 0.2040 [0.2020, 0.2060] | 0.2183 [0.2100, 0.2265] |
| Doubly robust | 0.0953 [0.0940, 0.0967] | 0.2042 [0.2022, 0.2063] | 0.2192 [0.2143, 0.2241] |
| Top-K corrected (K = 5) | 0.0901 [0.0885, 0.0917] | 0.1984 [0.1954, 0.2013] | 0.2297 [0.2272, 0.2322] |

What this says:

- All four gradients learn a policy that beats the logging policy that produced their data (0.095 against
  0.082 in one slot).
- In one slot none of them beats the hand-written category ranker served through the store's default
  exploration layer (0.099). The learned policy is a softmax that keeps its own randomness (its largest
  probability averages 0.33); the category ranker behind the default layer is closer to greedy.
- IPS, self-normalised and doubly robust are indistinguishable here. With exact propensities, a wide logging
  policy and 40,000 rows, variance reduction has nothing left to fix.
- The Top-K correction does what its formula says, and helps where it was not derived to help. It gives up
  one-slot value (0.090 against 0.095) by spreading probability (largest probability 0.18 against 0.33).
  When five items are drawn from the softmax itself, which is the setting the correction is derived for, it
  is still slightly behind (0.198 against 0.204). When the five slots are filled by rank through the
  exploration layer it is clearly ahead (0.230 against 0.218, and against 0.214 for the category ranker).
  The simulator's slate does not satisfy the paper's assumptions (positions are examined with decaying
  probability and several items can be clicked), so this is a measurement in this simulator, not a
  confirmation of the paper's claim.

**Robustness.** With one slot, the variants that change how a slate is examined (steep and flat position
bias, cascade, single choice, redundancy) are the same world as the base, and the price-sensitivity variant
changes carts and purchases only, so the baselines have identical values there. The independent checks are
noisy taste and drifting appeal for one slot, and every variant except price sensitivity for five slots.

- One slot: the order is stable everywhere except under drifting appeal, where IPS, self-normalised and
  doubly robust (0.121) overtake the category ranker (0.115) with non-overlapping intervals. A ranking flip:
  whether a learned policy beats the hand-written ranker depends on an assumption about shoppers.
- Five slots by rank: the Top-K policy is first in all nine variants. The order behind it moves (the category
  ranker is second under cascade and noisy taste, fifth in the base) but no pair swaps with non-overlapping
  intervals.

**What the logs say about the learned policies** (held-out log, 108 policy-seed-variant cells):

| Estimator | Interval covers truth | Mean absolute error | Effective sample share (mean, worst) |
|---|---|---|---|
| IPS, one slot | 100% | 0.0016 | 48%, 19% |
| SNIPS, one slot | 100% | 0.0015 | 48%, 19% |
| Doubly robust, one slot | 98% | 0.0014 | 48%, 19% |
| Whole-slate IPS, 5 slots | 83% | 0.066 | 0.2%, 0.0% |
| Independent IPS, 5 slots | 91% | 0.0037 | 24%, 9% |
| Position-based IPS, 5 slots | 71% | 0.0051 | 32%, 16% |
| Reward-interaction IPS, 5 slots | 91% | 0.025 | 0.2%, 0.0% |
| Cascade-DR, 5 slots | 91% | 0.025 | 0.2%, 0.0% |

One slot is easy: half the log is effective sample and the intervals cover. Five slots are not: the
whole-slate weight leaves 0.2% of the log, so those estimates are intervals that cover almost anything (in
the worst cell a slate value of 0.61 was estimated for a truth of 0.21, from an effective sample of 0.03%
of the log). The position-marginal estimators keep a
usable sample but cover less often than 95%, because their independence assumption is wrong in several
variants. The effective sample size is the number to read first.

## Reward presets and R2: a sequence model with a Q-head

> **Numbers of 2027-01-01.** Every SQN and SAC number in this section and under "Finished on 2026-12-26"
> was measured again on 2027-01-01 with a corrected trainer. The fault (found that day by the full
> RetailRocket run on the GPU): after the first batch of an epoch that updated the second copy of the
> network, both copies were trained with dropout off, because `sqn_losses` left the copy that evaluates the
> target in evaluation mode. The supervised reference next to them was trained with dropout. Fixed in
> `reco/rl/sqn.py`, with a test; `jobs.TRAINER_REVISION = 2` is part of every cell's settings, so results of
> the old trainer are not read back. What the correction changed is at the end of this section: the numbers
> moved a little and no conclusion did. R1, R3 and constrained policy learning do not use this trainer.

**The presets** (`reco/rl/rewards.py`). A logged interaction is a click that may be followed by an
add-to-cart and a purchase. A preset turns it into one number. The names are those of the rule-based presets
the storefront already switches between; these are their trained counterpart.

| Preset | Reward of a logged click | Effect PLAN.md expects |
|---|---|---|
| engagement | 1 per click | Popular, eye-catching items; low diversity |
| conversion | 1 per click + 3 per add-to-cart + 5 per purchase (ratio swept in `reco rl ratio`) | Shifts toward items that close |
| revenue | price / reference price per purchase | Shifts toward higher-priced items |
| discovery | the conversion reward + 2 x novelty of the item | Wider coverage, lower popularity |
| balanced | 0.25 x each of the four above | In between |
| constrained | the revenue reward + lambda x category switch; lambda is raised while the intra-list diversity of the model's own lists is below a floor of 0.6 | Revenue-leaning but not collapsed |

The reference price is the median price of purchased items in the training log. Novelty is 0 for the most
popular item and 1 for the least, linear in log popularity. The floor of 0.6 was set after measuring the
unconstrained revenue preset at 0.48, so that the constraint binds; it is a business choice.

**The model** (`reco/rl/sqn.py`, after Xin et al., SIGIR 2020, arXiv 2006.05779). A GRU over the last ten
clicked items with two heads: a supervised next-item head, which produces the lists, and a Q-head. SQN
minimises the cross-entropy plus a one-step double-Q error (two copies of the network, a coin flip per batch
decides which is updated; the updated copy selects the next action and the other evaluates it; discount
0.5). SAC multiplies the cross-entropy of each example by the detached Q-value of the logged item, after a
warm-up as SQN. The preset runs use SAC, because under SQN the reward reaches the lists only through the
shared encoder.

**The run.** 60,000 simulated sessions of the logging policy per seed (about 29,500 clicks and 1,480
purchases), split by session 80/10/10. Every preset trains for 12 passes, last pass kept, nothing stopped
early. The supervised reference trains for 6 passes, which is the same number of gradient steps on the
served network, since the two Q-learning copies take turns. Each model is then measured on the held-out
sessions (full-catalog ranking) and by 10,000 simulated sessions in which it ranks a pool of 20 candidates
into 5 slots through the store's exploration layer. Every exported model matched PyTorch within 1e-5.

**Measured (simulated, base variant, 3,000 items, 3 seeds; 95% intervals over seeds).**

| Model | Purchase HR@10 | Purchase NDCG@10 | Click NDCG@10 | Coverage@10 | Intra-list diversity | Mean popularity rank | Mean price |
|---|---|---|---|---|---|---|---|
| engagement | 0.268 [0.117, 0.419] | 0.166 [0.066, 0.266] | 0.125 [0.107, 0.143] | 0.215 [0.177, 0.253] | 0.367 [0.332, 0.401] | 371 [314, 428] | 38.8 [35.3, 42.3] |
| conversion | 0.305 [0.167, 0.443] | 0.172 [0.078, 0.266] | 0.133 [0.113, 0.152] | 0.141 [0.109, 0.174] | 0.424 [0.371, 0.477] | 327 [251, 402] | 34.0 [33.2, 34.9] |
| revenue | 0.269 [0.172, 0.366] | 0.157 [0.067, 0.248] | 0.117 [0.071, 0.162] | 0.145 [0.093, 0.197] | 0.420 [0.372, 0.468] | 401 [294, 507] | 37.3 [30.8, 43.8] |
| discovery | 0.300 [0.170, 0.431] | 0.178 [0.072, 0.284] | 0.129 [0.117, 0.141] | 0.116 [0.099, 0.132] | 0.420 [0.369, 0.471] | 311 [266, 356] | 33.9 [24.1, 43.7] |
| balanced | 0.288 [0.124, 0.451] | 0.162 [0.066, 0.259] | 0.122 [0.096, 0.148] | 0.209 [0.155, 0.263] | 0.373 [0.345, 0.401] | 399 [298, 501] | 35.1 [33.9, 36.2] |
| constrained | 0.280 [0.204, 0.357] | 0.147 [0.074, 0.219] | 0.106 [0.077, 0.136] | 0.177 [0.132, 0.222] | 0.535 [0.508, 0.563] | 346 [249, 442] | 39.8 [37.4, 42.2] |
| supervised, no reward | 0.331 [0.166, 0.497] | 0.196 [0.092, 0.300] | 0.149 [0.140, 0.157] | 0.201 [0.171, 0.230] | 0.371 [0.296, 0.446] | 341 [261, 421] | 39.0 [37.1, 40.9] |

Popularity rank 1 is the most popular of the 3,000 items. A test split holds about 150 purchases, which is
why the purchase columns are so wide.

| Policy in the simulator | Clicks per session | Purchases per session | Revenue per session | Diversity of the slates shown |
|---|---|---|---|---|
| engagement | 0.532 [0.508, 0.556] | 0.0290 [0.0258, 0.0321] | 0.488 [0.445, 0.532] | 0.592 [0.569, 0.614] |
| conversion | 0.518 [0.510, 0.526] | 0.0290 [0.0233, 0.0347] | 0.454 [0.350, 0.558] | 0.616 [0.610, 0.622] |
| revenue | 0.521 [0.515, 0.528] | 0.0295 [0.0242, 0.0348] | 0.468 [0.380, 0.557] | 0.608 [0.591, 0.625] |
| discovery | 0.517 [0.508, 0.526] | 0.0300 [0.0289, 0.0312] | 0.495 [0.369, 0.622] | 0.620 [0.605, 0.634] |
| balanced | 0.528 [0.510, 0.546] | 0.0276 [0.0261, 0.0291] | 0.438 [0.346, 0.530] | 0.592 [0.580, 0.605] |
| constrained | 0.520 [0.501, 0.539] | 0.0283 [0.0247, 0.0319] | 0.455 [0.372, 0.537] | 0.651 [0.640, 0.662] |
| supervised, no reward | 0.537 [0.504, 0.570] | 0.0290 [0.0261, 0.0319] | 0.474 [0.342, 0.607] | 0.597 [0.578, 0.616] |
| category ranker (rule) | 0.525 [0.516, 0.535] | 0.0279 [0.0240, 0.0317] | 0.471 [0.354, 0.589] | 0.466 [0.450, 0.482] |
| popularity ranker (rule) | 0.424 [0.408, 0.441] | 0.0213 [0.0174, 0.0251] | 0.361 [0.230, 0.491] | 0.798 [0.794, 0.801] |
| logging policy | 0.492 [0.469, 0.516] | 0.0253 [0.0229, 0.0277] | 0.421 [0.376, 0.466] | 0.615 [0.601, 0.629] |

What this says, plainly:

- **The reward changes the lists.** A preset shares 41% to 49% of its top 10 with the supervised model
  trained on the same log. (There is no control here for how much two supervised models with different
  random seeds would share, so not all of that difference is the reward.)
- **The expected effects did not appear, with one exception.** The revenue preset does not recommend
  higher-priced items (37.3 against 39.0 for the supervised model, with a wide interval). The discovery
  preset does not widen coverage; its coverage is the lowest of all (0.116 [0.099, 0.132] against 0.201
  [0.171, 0.230], intervals apart) and its lists are no less popular than the supervised model's (rank 311
  against 341, intervals overlapping). The engagement preset is not more popular or less diverse than the
  others. The exception is the constrained preset: its lists are the most diverse (0.535 against 0.420 for
  the revenue preset it is built on and 0.371 for the supervised model), and the slates it shows in the
  simulator are measurably more diverse (0.651 [0.640, 0.662] against 0.597 [0.578, 0.616]).
- **The constraint was not met.** After 12 passes the multiplier was still rising (3.3 to 3.9 in the three
  seeds) and diversity stood at 0.53 to 0.55, below the floor of 0.6. The Lagrangian moved the model toward
  the floor and did not reach it in this budget. Its price was the lowest click accuracy of all models
  (click NDCG 0.106 against 0.149).
- **No preset is distinguishable from the supervised model, or from the hand-written category ranker, in
  what it earns.** Clicks, purchases and revenue per session all overlap. Revenue rests on about 290
  purchases per 10,000 sessions, and its intervals are a tenth to a quarter of its value. All of them beat
  the popularity ranker on clicks.
- **The supervised model predicts the next click best** (click NDCG 0.149 [0.140, 0.157]); every preset is
  lower (0.106 to 0.133; the conversion and balanced presets overlap with it). Weighting the loss by a
  Q-value costs next-item accuracy, as it must when the weights are not uniform, and nothing was bought
  with it that these measurements can see.
- **Ranking by the Q-head would be a different recommender.** Lists ranked by the Q-head share 7% to 11% of
  their items with the lists of the supervised head of the same model. The Q-head is not what is served.

**Unintended consequences and guardrails.** A reward is a proxy, and a model trained to collect one number
gives up what nobody asked it to keep. Here the measured side effects are: every reward costs next-click
accuracy; the discovery reward narrows coverage instead of widening it (0.116 [0.099, 0.132] against 0.201
[0.171, 0.230]; the intervals are apart); the diversity constraint buys diversity with accuracy. None of the presets should be judged by its own reward. The Lab
view shows each preset's guardrail metrics (coverage, diversity, share of the list taken by the most popular
tenth of the catalog, popularity rank, price) as a change from the supervised model. The guardrails a real
launch needs and the simulator cannot stand in for are return and refund rate, repeat visits and the share
of exposure going to new sellers.

**Run later.** The same study in the misspecified simulators, the sweep of the purchase to click ratio
(`reco rl ratio`) and the comparison of the SQN and SAC training rules (`reco rl modes`) were cut for memory
in the first pass and run on 2026-12-26, and again with the corrected trainer on 2027-01-01. Their results
are under "Finished on 2026-12-26": the order of the presets does not survive a change of assumption about
shoppers, and the one stable row is the model trained with no reward.

**What the corrected trainer changed** (the same cells, seeds and logs, trained with and without the
fault; the supervised row is identical in both, as it must be). With dropout on, the reward-trained models
sit a little closer to the supervised one: the share of the top 10 they have in common with it is 41% to
49% (38% to 47% before), click NDCG@10 rose for every preset (for example revenue 0.101 to 0.117,
constrained 0.097 to 0.106) and coverage fell for every preset (engagement 0.248 to 0.215, discovery 0.147
to 0.116). The discovery preset's coverage is now separated from the supervised model's; before, the
intervals touched. Everything else reads as before: no preset earns measurably more, the constraint is not
met, and the order of the presets changes from one simulator to the next. The results of the old trainer
are kept next to the new ones as `artifacts/rl/r2_{presets,ratio,modes}.rev1.json`.

## RetailRocket benchmark (real data)

**Run in full on 2027-01-01 and 2027-01-02** (`reco rl benchmark --epochs 20 --seeds 0,1,2 --device cuda`,
22:03 to 09:34 on the laptop's GPU, 3 h 45 min to 4 h a seed; code `reco/rl/benchmark.py`, also notebook 06).
All 195,478 sequences, three seeds, the corrected trainer. A seed fixes both the random 8:1:1 split of the
sequences and the initial weights, so the intervals below (95% Student-t over three seeds) carry both.

The preprocessing on the real file: 2,733,184 view and cart events, and after the filters of Xin et al.
195,478 sequences, 70,837 items, 1,176,557 clicks and 56,869 purchases, against 195,523, 70,852, 1,176,680
and 57,269 in their Table 1 (close, not equal; see "Unverified").

What it compares, each with the same four-point grid tuned on the validation split (early stopping, at most
20 epochs) and the chosen model scored on the test split once: the supervised GRU of the paper, GRU-SQN,
GRU-SAC, and this project's GRU4Rec (tied item embeddings, full softmax). A test split has about 5,900
purchases and 121,000 clicks; every event is ranked against all 70,837 items.

| Model | Purchase HR@10 | Purchase NDCG@10 | Click HR@10 | Click NDCG@10 |
|---|---:|---:|---:|---:|
| GRU (supervised, as in the paper) | 0.578 [0.529, 0.626] | 0.445 [0.403, 0.486] | 0.328 [0.317, 0.339] | 0.230 [0.219, 0.241] |
| GRU-SQN | 0.588 [0.547, 0.630] | 0.460 [0.430, 0.490] | 0.332 [0.321, 0.344] | 0.235 [0.224, 0.246] |
| GRU-SAC | 0.536 [0.502, 0.571] | 0.419 [0.387, 0.451] | 0.301 [0.291, 0.311] | 0.211 [0.202, 0.220] |
| This project's GRU4Rec (tied embeddings, full softmax) | 0.756 [0.729, 0.782] | 0.638 [0.622, 0.655] | 0.400 [0.385, 0.415] | 0.296 [0.281, 0.310] |
| Xin et al., Table 3: GRU | 0.5107 | 0.3995 | 0.2673 | 0.1878 |
| Xin et al., Table 3: GRU-SQN | 0.5589 | 0.4289 | 0.2967 | 0.2094 |
| Xin et al., Table 3: GRU-SAC | 0.5464 | 0.4341 | 0.2930 | 0.2074 |

The three seeds use three different test splits, so the fair comparison of two models is the difference
inside each seed (mean of the three differences, 95% interval over seeds):

| Difference | Purchase HR@10 | Click HR@10 | In each of the three seeds |
|---|---:|---:|---|
| GRU-SQN minus GRU | +0.011 [+0.002, +0.020] | +0.004 [-0.001, +0.009] | ahead every time: +0.015, +0.009, +0.009 on purchases |
| GRU-SAC minus GRU | -0.041 [-0.062, -0.021] | -0.027 [-0.031, -0.023] | behind every time |
| GRU4Rec minus GRU-SQN | +0.167 [+0.142, +0.192] | +0.068 [+0.062, +0.074] | ahead every time |

Read plainly:

- **The tuned GRU4Rec wins, by a wide margin, on purchases and on clicks.** 0.756 against 0.588 in purchase
  hit rate at 10 and 0.400 against 0.332 in click hit rate, in every seed. PLAN.md expected it to win or
  tie. This is the direction Rajapakse and Jannach (SIGIR 2025) report. The size differs from theirs: at 20
  they report 0.480 against 0.271 for clicks and 0.824 against 0.331 for purchases, with the official
  GRU4Rec; here it is 0.453 against 0.382 and 0.789 against 0.637. So this project's GRU4Rec is a little
  below their tuned official one, and this project's GRU-SQN is far above the GRU-SQN they measured. Why
  theirs is so low was not looked into; their figures are quoted as read (see "Unverified").
- **SQN is ahead of the plain GRU, by a fifth of what the paper reports.** +0.011 in purchase hit rate
  (+0.048 in the paper), positive in all three seeds, and not separated from zero on click hit rate. The
  plain GRU here is much stronger than the paper's (0.578 against 0.511 on purchases, 0.328 against 0.267
  on clicks): it was tuned on the same grid as the others and stopped early. Against a baseline tuned like
  this, most of the paper's gain is gone.
- **SAC is behind the plain GRU in every seed** (-0.041 on purchases, -0.027 on clicks), unlike in the paper
  (+0.036), **and the actor-critic step itself never helped.** The loss is SQN's for a warm-up of four
  epochs and Q-weighted from the fifth. In all three seeds the chosen model is the smallest of the grid (64
  units, learning rate 0.005) at epoch 4, the last epoch of the warm-up: validation fell as soon as the
  weighting began, and early stopping kept the model from before it. So the GRU-SAC row is a small SQN model
  trained for four epochs, and the paper's gain from SAC is not reproduced here. The weights are the raw
  Q-values, as in the released code; whether the fault is in the method at this tuning or in this
  implementation of it (warm-up length, weight scale) was not separated.
- **The grid is small and three of the four models sit at its edge**: GRU, GRU-SQN and GRU4Rec chose the
  largest point (128-dimensional embeddings, 256 hidden units, dropout 0.3) in every seed. A wider grid
  could move all three. The GRU4Rec's best epoch was the fourth and its four grid fits took 28 minutes a
  seed; GRU-SQN's best epoch was 11 to 13 and its four fits took about two hours.
- Every exported model matched PyTorch within 1.4e-5 on the check that stopped the second start.

The two supervised rows run through the same trainer, grid and data and differ in the output layer only:
the "GRU" of the paper has a separate output matrix, the GRU4Rec scores with the item embeddings
(`head: dense` against `head: tied` in `reco/rl/benchmark.py`). On this dataset that one choice is worth
+0.178 in purchase hit rate at 10, sixteen times what the Q-head adds.

**The reduced run of 2026-12-26** (15,000 of the sequences, one seed, twelve epochs, CPU, old trainer) is
kept as `artifacts/rl/retailrocket.reduced.json`. It pointed the same way (GRU4Rec 0.422, GRU-SQN 0.267,
GRU 0.241, GRU-SAC 0.217 in purchase hit rate at 10) and is not comparable in level.

## R3: offline RL on sessions that can end

**Setting.** One recommendation slot per request, whole sessions of up to ten requests from a pool of 20
candidates. A simulated shopper has a patience budget, repeated categories bore them, a click buys patience
back, and they leave when it runs out, so a policy that only maximises the next click can shorten the
session. The state is what a policy may observe: the pool features of R1 plus how often each candidate's
category has been shown in this session, the step, and the clicks so far. The reward is a click and the
return is undiscounted.

**Policies** (`reco/rl/offline.py`, NumPy, a 64-64 MLP over the features of one state-candidate pair):
behaviour cloning (sampled and greedy), double DQN with no correction, discrete CQL(H) (Kumar et al., eq. 4)
at alpha 0.1, 1 and 4, and discrete BCQ (Fujimoto et al., threshold 0.3). Every learned policy keeps 5%
uniform exploration. Each is trained on 10,000 logged sessions (about 46,000 requests).

**How each is valued.** The truth is 10,000 Monte Carlo sessions in the simulator. Next to it: what the
policy's own Q-function claims (shown, never trusted); fitted Q evaluation (Le et al., 2019); per-decision
importance sampling and its weighted form; and the sequential doubly robust estimator (Jiang and Li, 2016).
The estimators use a second log of 10,000 sessions the policies never saw, split in two: the Q-model is
fitted on one half and the estimates are computed on the other.

**Measured (simulated, broad log, base variant, 3,000 items, 3 seeds; clicks per session).** The broad
logging policy is the category ranker with rank temperature 3 and a uniform floor of 0.2.

| Policy | True return | Its own Q says | Fitted Q evaluation | Weighted per-decision IS | Sequential DR | Effective sample | Probability on rarely logged actions |
|---|---|---|---|---|---|---|---|
| Logging policy | 0.295 [0.276, 0.314] | | 0.311 [0.284, 0.339] | 0.292 [0.268, 0.316] | 0.292 [0.270, 0.313] | 100% | 15% |
| Uniform random | 0.236 [0.227, 0.245] | | 0.227 [0.179, 0.274] | 0.257 [0.074, 0.440] | 0.274 [0.051, 0.498] | 2.1% | 55% |
| Behaviour cloning, sampled | 0.295 [0.284, 0.306] | | 0.308 [0.281, 0.336] | 0.290 [0.254, 0.326] | 0.290 [0.257, 0.323] | 47% | 19% |
| Behaviour cloning, greedy | 0.323 [0.300, 0.346] | | 0.356 [0.345, 0.366] | 0.322 [0.032, 0.612] | 0.312 [-0.037, 0.661] | 0.49% | 3% |
| Double DQN | 0.334 [0.295, 0.372] | 0.509 [0.458, 0.560] | 0.389 [0.352, 0.426] | 0.266 [-0.046, 0.578] | 0.375 [0.127, 0.623] | 0.16% | 42% |
| CQL, alpha 0.1 | 0.365 [0.353, 0.377] | 0.693 [0.619, 0.766] | 0.403 [0.384, 0.421] | 0.304 [0.214, 0.393] | 0.304 [0.031, 0.578] | 0.15% | 3% |
| CQL, alpha 1 | 0.336 [0.307, 0.366] | 2.177 [2.042, 2.312] | 0.373 [0.360, 0.386] | 0.291 [0.207, 0.375] | 0.313 [0.178, 0.448] | 0.36% | 3% |
| CQL, alpha 4 | 0.330 [0.316, 0.345] | 3.465 [3.432, 3.497] | 0.363 [0.353, 0.372] | 0.297 [0.146, 0.448] | 0.299 [0.064, 0.534] | 0.34% | 3% |
| BCQ | 0.360 [0.338, 0.382] | 0.441 [0.386, 0.496] | 0.398 [0.385, 0.411] | 0.277 [0.205, 0.348] | 0.300 [0.091, 0.510] | 0.15% | 4% |

Intervals are over the three seeds' point values. "Rarely logged" means the logging policy chose the action
with probability below 1 in 40.

What this says:

- **Offline RL beat its logging policy and beat behaviour cloning.** CQL at alpha 0.1 (0.365) and BCQ (0.360)
  earn about 24% more clicks per session than the logging policy (0.295) and about 12% more than greedy
  behaviour cloning (0.323). CQL's interval is clear of both; BCQ's is clear of the logging policy and
  overlaps greedy cloning's. Plain double DQN (0.334) is not distinguishable from greedy cloning.
- **A Q-function's opinion of its own policy is not an estimate.** Double DQN claims 0.51 for a policy worth
  0.33. BCQ claims 0.44 for 0.36. CQL claims 0.69, 2.2 and 3.5 as alpha grows, for policies worth 0.33 to
  0.37 in a problem where a session cannot earn more than 10. This is the opposite of what "conservative"
  suggests, and it is a failure case in its own right: the CQL(H) penalty is the cross-entropy of a
  behaviour-cloning classifier on the Q-values, which fixes the gaps between actions and leaves the level
  free; with rewards of at most one click per step the Bellman error is too small to hold the level. That
  explanation fits the measured rise with alpha but was not tested separately. CQL here is conservative
  about which action to take (3% of its probability on rarely logged actions, against 42% for DQN), not
  about what it says the action is worth.
- **Importance sampling has almost nothing to work with.** Any policy that is greedy with 5% exploration
  keeps 0.15% to 0.5% of the held-out sessions as effective sample: 8 to 25 sessions out of 5,000. Its
  estimates for the learned policies are low by 0.03 to 0.04 on average and off by 0.06 to 0.07 in absolute
  terms, and the intervals over seeds are wider than the differences between policies. The estimator is unbiased; it is
  uninformative at this sample size. Sampled behaviour cloning, which stays near the log, keeps 47%.
- **Fitted Q evaluation is the closest estimate and is biased upward.** Over the learned policies in both
  variants its mean error is +0.025 with a mean absolute error of 0.026, a third of the importance-sampling
  error. It orders the policies almost as the truth does, but it flatters the policy furthest from the data
  most (double DQN: +0.055), so it shows DQN close behind BCQ (0.389 against 0.398) where the truth has it
  0.026 lower. Its naive
  interval (the spread over start states) covered the truth in 1 of 36 cells: it measures the spread of the
  model's opinion, not the model's error.
- **Sequential doubly robust inherits the weights' variance.** Its intervals covered the truth most often
  (32 of 36), because they are wide.

**Robustness.** Under noisy taste (clicks are less tied to taste; all values roughly halve) the order is the
same: CQL at alpha 0.1 0.162 [0.147, 0.176] and BCQ 0.160 [0.144, 0.176] first, double DQN 0.153 and greedy
cloning 0.152 behind, logging 0.138 [0.127, 0.149]. The gaps are smaller and the intervals of the top four
overlap. Drifting appeal, the other variant that differs from the base for a one-slot click policy, was run
on 2026-12-26 (see "Finished on 2026-12-26"): there BCQ is first and CQL second, intervals overlapping.

**The failure case: a narrow log** (simulated, base variant, 3 seeds). The same ranker logged almost
greedily (rank temperature 0.5, uniform floor 0.02), so most candidates are almost never shown.

| Policy | True return | Its own Q says | Fitted Q evaluation | Weighted per-decision IS | Sequential DR | Effective sample | Probability on rarely logged actions |
|---|---|---|---|---|---|---|---|
| Logging policy | 0.322 [0.291, 0.353] | | 0.324 [0.280, 0.368] | 0.326 [0.322, 0.330] | 0.326 [0.321, 0.332] | 100% | 4% |
| Uniform random | 0.236 [0.227, 0.245] | | 0.175 [0.086, 0.264] | 0.335 [-0.247, 0.917] | 0.274 [0.084, 0.464] | 0.06% | 90% |
| Behaviour cloning, sampled | 0.319 [0.309, 0.329] | | 0.318 [0.281, 0.355] | 0.316 [0.260, 0.372] | 0.320 [0.276, 0.364] | 10% | 17% |
| Behaviour cloning, greedy | 0.323 [0.297, 0.350] | | 0.322 [0.276, 0.369] | 0.328 [0.306, 0.349] | 0.326 [0.311, 0.341] | 21% | 5% |
| Double DQN | 0.296 [0.206, 0.386] | 0.585 [0.356, 0.814] | 0.327 [0.106, 0.547] | 0.170 [-0.028, 0.367] | 0.301 [0.140, 0.461] | 0.14% | 82% |
| CQL, alpha 0.1 | 0.334 [0.313, 0.354] | 0.466 [0.422, 0.510] | 0.335 [0.293, 0.378] | 0.358 [0.207, 0.509] | 0.368 [0.222, 0.514] | 2.7% | 11% |
| CQL, alpha 1 | 0.326 [0.305, 0.347] | 0.875 [0.843, 0.908] | 0.320 [0.269, 0.370] | 0.318 [0.290, 0.346] | 0.318 [0.288, 0.349] | 8.6% | 7% |
| CQL, alpha 4 | 0.325 [0.312, 0.338] | 1.200 [1.102, 1.299] | 0.319 [0.270, 0.367] | 0.319 [0.297, 0.340] | 0.315 [0.289, 0.341] | 13% | 6% |
| BCQ | 0.335 [0.319, 0.351] | 0.340 [0.277, 0.403] | 0.338 [0.296, 0.379] | 0.331 [0.225, 0.437] | 0.336 [0.245, 0.426] | 3.9% | 9% |

- **From a narrow log nothing beats the logging policy.** CQL and BCQ sit at 0.325 to 0.335 against 0.322,
  inside the intervals. The gain of offline RL in the broad log came from the log's exploration, not from
  the algorithm alone.
- **Uncorrected Q-learning goes where the data is not.** Double DQN puts 82% of its probability on actions
  the log almost never took. Its true return is lower on average (0.296) and three times as variable across
  seeds as any other policy's; its interval includes the logging policy's value, so this is instability, not
  a proven loss. Its own Q-function claims 0.585. The corrections do what they are for: CQL and BCQ keep 6%
  to 11% of their probability on rare actions and their mean return is not below the logging policy's.
- **Importance sampling was confidently wrong about it.** Per-decision importance sampling estimated the DQN
  policy 0.21 too low on average and its 95% interval excluded the truth in all three seeds; the weighted
  form was 0.13 too low and covered once. With 0.14% effective sample (7 sessions of 5,000) the interval is
  computed from the few sessions that happen to carry weight and is not an interval in any useful sense. For
  the policies that stay near the log (effective sample 3% to 21%) every estimator has a mean absolute error
  of 0.01 to 0.05.
- **The one honest signal available without a simulator** is the pair of diagnostics in the last two
  columns. A policy with a fraction of a percent of effective sample and most of its probability on rarely
  logged actions has not been evaluated by the log, whatever number an estimator prints for it.

## R4: Decision Transformer

Built on 2027-01-01 (`reco/rl/dt.py`, `reco rl r4`, tests in `tests/unit/test_rl_dt.py`). Simulated data.

**What it is.** Chen et al. (NeurIPS 2021, arXiv 2106.01345; sections 1 to 5.4 and Algorithm 1 were read, the
appendix with the paper's settings was not) treat offline RL as sequence modelling. A session is the token
sequence (return still to come, state, action) per step; the return-to-go is the undiscounted sum of the
rewards from that step on; each kind of token has a linear embedding followed by layer normalisation, and
one learned embedding per step is added to its three tokens; a causally masked Transformer reads the
sequence and the output at the state token predicts the action, with cross-entropy. At test time the model
is told which return to obtain and every reward it receives is subtracted from that number.

**What had to be adapted.** The paper has a fixed set of actions. Here every request has its own pool of 20
candidates described by features (the R3 features). So one small network encodes a candidate; the state
token is built from the mean and the maximum of the pool's encodings; the action token is the encoding of
the candidate that was shown; and a candidate's logit is the inner product of its encoding with the
Transformer's output at the state token, plus a per-candidate bias. Sizes: width 64, 2 layers, 2 heads,
dropout 0.1, AdamW, 2,000 steps of 128 sessions. These are this project's choices, not the paper's.

**What it is compared with,** on the same logs and seeds as R3: behaviour cloning on all sessions (the R3
model), behaviour cloning on the best sessions only (the paper's "%BC": the sessions with the highest
returns that hold 10% or 25% of the steps), and the same Transformer with the return token blanked, which
shows what the history adds without the return. The truth is a simulator rollout. The importance-sampling
estimators apply (the probability of each logged action is computed along the logged session); fitted Q
evaluation does not, because it assumes a policy that reads only the current request.

**What the tests establish** on a toy log where the return is decided by the actions alone (three requests,
one candidate pays 1, a uniform log): asked for 3 the model picks the paying candidate with probability
above 0.95, asked for 0 below 0.05, asked for 1 about a third of the time at the first request, and after
the one click it was asked for has arrived it stops choosing it. So the conditioning works when returns
carry information about actions. A step's output does not change when later steps are altered, and the
policy played in the simulator has exactly the probabilities that replaying its own log gives.

**Results** (run on 2027-01-01 and 2027-01-02; 3,000 items, 10,000 logged sessions and 10,000 simulator
sessions per policy, three seeds, CPU, about nine minutes a cell; intervals over seeds). Base variant, broad
log, the same log as R3's:

| Policy | Return asked for | True return | Weighted per-decision IS | Effective sample share |
|---|---:|---:|---:|---:|
| Logging policy |  | 0.295 [0.276, 0.314] | 0.292 | 100.0% |
| Behaviour cloning (all sessions) |  | 0.295 [0.284, 0.306] | 0.290 | 47.4% |
| Behaviour cloning, best 10% of steps |  | 0.303 [0.284, 0.322] | 0.302 | 37.4% |
| Behaviour cloning, best 25% of steps |  | 0.304 [0.292, 0.315] | 0.299 | 43.1% |
| Transformer without the return token |  | 0.288 [0.277, 0.299] | 0.289 | 71.7% |
| Decision Transformer, asked 0 x best | 0.00 | 0.296 [0.288, 0.303] | 0.290 | 71.2% |
| Decision Transformer, asked 0.2 x best | 0.87 | 0.293 [0.275, 0.311] | 0.290 | 71.4% |
| Decision Transformer, asked 0.4 x best | 1.73 | 0.296 [0.281, 0.311] | 0.290 | 71.6% |
| Decision Transformer, asked 0.6 x best | 2.60 | 0.293 [0.282, 0.305] | 0.291 | 71.7% |
| Decision Transformer, asked 1 x best | 4.33 | 0.297 [0.282, 0.313] | 0.291 | 71.8% |
| Decision Transformer, asked 1.5 x best | 6.50 | 0.297 [0.270, 0.323] | 0.292 | 71.7% |
| Decision Transformer, asked 0 x best, greedy | 0.00 | 0.328 [0.312, 0.345] | 0.279 | 0.3% |
| Decision Transformer, asked 1 x best, greedy | 4.33 | 0.323 [0.302, 0.344] | 0.297 | 0.3% |

The return asked for is a multiple of the best return in the log (4.33 clicks on average over the seeds;
one to three sessions in 10,000 reach it). The logged sessions earn 0.29 clicks on average, half of them
none and nine in ten at most one.

The three variants:

| Variant | Logging policy | Decision Transformer, lowest to highest over the asked returns | Most the asked return moves it | Cloning the best 10% of steps | Decision Transformer, greedy | Best of R3 | Spread of one session's return |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base | 0.295 [0.276, 0.314] | 0.293 to 0.297 | 1.8% | 0.303 [0.284, 0.322] | 0.323 [0.302, 0.344] | 0.365 [0.353, 0.377] (Discrete CQL (alpha 0.1)) | 0.55 |
| Noisier taste | 0.138 [0.127, 0.149] | 0.134 to 0.141 | 1.4% | 0.141 [0.135, 0.147] | 0.152 [0.147, 0.157] | 0.162 [0.147, 0.176] (Discrete CQL (alpha 0.1)) | 0.38 |
| Drifting appeal | 0.341 [0.330, 0.351] | 0.338 to 0.345 | 2.5% | 0.361 [0.346, 0.376] | 0.379 [0.375, 0.382] | 0.468 [0.460, 0.476] (Discrete BCQ (tau 0.3)) | 0.59 |

What this says:

- **The return is not a dial here.** Asked for nothing or for one and a half times the best session ever
  logged, the model earns the same, and the same as the logging policy, in every variant. It is not that the
  token is ignored by construction: the toy test above shows the model following it. Here the number asked
  moves at most 1.4% to 2.5% of the model's probability over a pool (total variation from the same model
  asked for nothing).
- **It is a good behaviour cloner and nothing more.** With or without the return token the Transformer
  reproduces the logging policy (effective sample share 71% to 73% over the variants, against 42% to 55% for
  the cloning network of R3), and earns what the logging policy earns.
- **Decoding greedily earns more, and the return has no part in it.** Taking the most likely candidate
  instead of a draw gives 0.32 to 0.33 in the base variant whether 0 or the best return is asked for, which
  is what greedy behaviour cloning gave in R3 (0.323). It also leaves the log's support: 0.3% effective
  sample share, and the importance-sampling estimates of the greedy policies are off by 0.06 on average and
  cover the truth in 5 of 9 cells.
- **Cloning only the best sessions helps a little where anything does.** In the base and the noisy variant
  it is not separated from the logging policy; under drifting appeal it is 0.021 above it, with intervals
  that just overlap.
- **The value-based methods of R3 are ahead on the same logs:** 0.070, 0.024 and 0.128 clicks above the
  logging policy in the three variants, against nothing for the Decision Transformer.
- **The estimators were right about these policies**, because they stay close to the log: for the sampled
  Decision Transformer policies the weighted estimator is within 0.007 to 0.010 of the truth on average and
  its interval covers the truth in 7 to 9 of 9 cells.

**Why.** Return conditioning learns "what did sessions with this return show". That is informative when the
return is decided by what was shown. Here one session's return under a fixed policy has a standard deviation
of 0.38 to 0.59 clicks, while the best policy found on these logs moves the mean by 0.02 to 0.13: a session
with two clicks is mostly a lucky session, and its actions look like everybody's. This is the known failure
of return-conditioned models where outcomes are random (Paster, McIlraith and Ba, 2022, arXiv 2205.15967;
only its abstract was read). Their remedy, conditioning on the average return of a cluster of similar
sessions instead of the session's own, was not built. A log that mixes policies of clearly different
quality would be the other thing to try, and was not tried.

**From the narrow log** (base variant, three seeds; the logging policy explores little, as in R3):

| Policy | Return asked for | True return | Weighted per-decision IS | Effective sample share |
|---|---:|---:|---:|---:|
| Logging policy |  | 0.322 [0.291, 0.353] | 0.326 | 100.0% |
| Behaviour cloning (all sessions) |  | 0.319 [0.309, 0.329] | 0.316 | 10.4% |
| Behaviour cloning, best 10% of steps |  | 0.326 [0.309, 0.343] | 0.317 | 9.1% |
| Behaviour cloning, best 25% of steps |  | 0.323 [0.302, 0.344] | 0.314 | 9.2% |
| Transformer without the return token |  | 0.322 [0.300, 0.343] | 0.317 | 16.8% |
| Decision Transformer, asked 0 x best | 0.00 | 0.320 [0.311, 0.329] | 0.317 | 17.6% |
| Decision Transformer, asked 0.2 x best | 0.80 | 0.321 [0.300, 0.342] | 0.317 | 17.8% |
| Decision Transformer, asked 0.4 x best | 1.60 | 0.323 [0.301, 0.346] | 0.317 | 17.9% |
| Decision Transformer, asked 0.6 x best | 2.40 | 0.319 [0.304, 0.333] | 0.317 | 18.0% |
| Decision Transformer, asked 1 x best | 4.00 | 0.316 [0.300, 0.332] | 0.317 | 18.2% |
| Decision Transformer, asked 1.5 x best | 6.00 | 0.319 [0.304, 0.334] | 0.317 | 18.4% |
| Decision Transformer, asked 0 x best, greedy | 0.00 | 0.327 [0.298, 0.355] | 0.327 | 25.2% |
| Decision Transformer, asked 1 x best, greedy | 4.00 | 0.326 [0.308, 0.344] | 0.327 | 24.8% |

The same picture with less room. The model earns 0.316 to 0.323 whatever it is asked for, the logging policy
0.322, and the number asked moves at most 0.7% of its probability over a pool. Greedy decoding adds nothing
here (0.326), because this logging policy is already close to greedy: the greedy policies keep a quarter of
the effective sample. R3's best policy on this log (BCQ, 0.335 [0.319, 0.351]) was not separated from the
logging policy either.

**Reading.** In this simulator the Decision Transformer is an expensive way to clone the log. That is a
statement about logs whose returns are mostly chance, which is what a store's click logs are likely to be,
and not about the method where outcomes follow from actions. Nothing from it is served.

## Finished on 2026-12-26

The studies that the first pass left out, at the same scale (3,000 items, three seeds, CPU). Tables with
every number are in the Lab documents `rl` and `presets`. The three preset studies below carry the numbers
of 2027-01-01 (corrected trainer); R3 does not use that trainer and is unchanged.

**R3 in the remaining variants.** The best policy changes with the simulated world, and the two candidates
for best are the same everywhere:

| Log | Base | Noisier taste | Drifting appeal |
|---|---|---|---|
| Broad | CQL (alpha 0.1), then BCQ | CQL (alpha 0.1), then BCQ | BCQ, then CQL (alpha 0.1) |
| Narrow | BCQ, then CQL (alpha 0.1) | BCQ, then CQL (alpha 0.1) | CQL (alpha 0.1), then BCQ |

No pair of policies swaps with intervals that do not overlap, so "CQL or BCQ" is the finding and the order
between them is not. From the narrow log the picture of the base variant holds in all three: uncorrected
double DQN is below the logging policy and second to last every time, and the best learned policy (BCQ,
0.335 [0.319, 0.351] clicks per session in the base) is not separated from the logging policy (0.322
[0.291, 0.353]).

**The presets in all nine variants.** The preset with the most revenue per session is a different one
than in the base variant in 7 of the 8 other variants, and so is the one with the most purchases; no pair
of presets swaps with intervals that do not overlap in any of them, for clicks, purchases, revenue, price
or coverage. The order of the presets is noise. The one stable row: the model trained with no reward at all
has the most clicks per session in 7 of 9 variants, and in the other two (cascade and redundancy) the
leading preset is ahead by 0.001 and 0.002 clicks inside overlapping intervals. This confirms the base
result in every world that was tried: the rewards did not do what their names say.

**The purchase-to-click ratio** (the conversion preset with the purchase reward at 1, 2, 5, 10 and 20 times
the click reward):

| Ratio | Purchase HR@10 | Click HR@10 | Purchases per session | Clicks per session | Mean price of the top 10 |
|---:|---:|---:|---:|---:|---:|
| 1 | 0.268 [0.106, 0.430] | 0.212 [0.189, 0.235] | 0.0280 | 0.525 | 36.7 |
| 2 | 0.285 [0.187, 0.383] | 0.213 [0.170, 0.256] | 0.0286 | 0.524 | 35.0 |
| 5 | 0.305 [0.167, 0.443] | 0.223 [0.186, 0.259] | 0.0288 | 0.518 | 34.0 |
| 10 | 0.240 [0.183, 0.297] | 0.178 [0.131, 0.225] | 0.0271 | 0.477 | 34.2 |
| 20 | 0.205 [0.124, 0.286] | 0.139 [0.122, 0.156] | 0.0281 | 0.440 | 33.1 |

A larger purchase reward buys no purchases: accuracy on purchases peaks at 5 inside intervals that all
overlap, and purchases per session in the simulator do not move (0.027 to 0.029). What a large ratio does
is cost clicks: at 20 the click hit rate is 0.139 against 0.212 at 1, with intervals that do not overlap,
and the shopper clicks 0.44 times a session instead of 0.53.

**The same sweep at the full catalog (simulated data; run on Colab, ended 2027-01-02, 01:51).** The whole
fitted world of 48,000 items, 400,000 logged sessions a seed (about 380,000 clicks and 52,000 purchases,
against 29,500 and 1,500 at 3,000 items), 20,000 evaluation sessions, three seeds, the same trainer and the
same twelve passes. The two tables are different worlds, so the levels do not compare across them (a session
has 1.0 clicks here and 0.5 there); what compares is the shape. "Click reward only" is the reference model
of the sweep (the engagement preset under the same training rule).

| Ratio | Purchase HR@10 | Click HR@10 | Purchases per session | Clicks per session | Mean price of the top 10 | Top 10 shared with "click reward only" |
|---:|---:|---:|---:|---:|---:|---:|
| click reward only | 0.229 [0.211, 0.247] | 0.188 [0.178, 0.198] | 0.144 [0.134, 0.155] | 1.043 [1.027, 1.060] | 35.8 [35.4, 36.2] | |
| 1 | 0.237 [0.225, 0.249] | 0.185 [0.179, 0.191] | 0.144 [0.137, 0.150] | 1.049 [1.034, 1.063] | 31.5 [30.1, 32.8] | 51% |
| 2 | 0.237 [0.228, 0.245] | 0.182 [0.178, 0.186] | 0.149 [0.144, 0.154] | 1.048 [1.029, 1.068] | 29.5 [27.8, 31.2] | 47% |
| 5 | 0.236 [0.218, 0.253] | 0.170 [0.165, 0.176] | 0.151 [0.138, 0.164] | 1.042 [1.024, 1.059] | 26.5 [25.0, 28.0] | 40% |
| 10 | 0.205 [0.194, 0.216] | 0.136 [0.131, 0.142] | 0.147 [0.139, 0.155] | 0.997 [0.979, 1.015] | 25.2 [24.0, 26.4] | 32% |
| 20 | 0.136 [0.120, 0.152] | 0.091 [0.087, 0.095] | 0.131 [0.126, 0.137] | 0.850 [0.834, 0.867] | 27.3 [25.8, 28.8] | 21% |

The logging policy of the same sessions: 0.129 [0.124, 0.134] purchases and 0.954 [0.941, 0.967] clicks.

With 35 times the purchases in the log the intervals of the hit rates are much narrower (purchase HR@10 at a
ratio of 1: plus or minus 0.012, against 0.162 in the small run), and the reading of the small run holds and
gets sharper:

- **A larger purchase reward still buys no purchases.** The most purchases per session are at a ratio of 5
  (0.151), inside the intervals of 1 and 2 and of the model with no purchase reward at all (0.144). Accuracy
  on purchases is flat from 1 to 5 (0.237, 0.237, 0.236) and not separated from the reference (0.229).
- **It costs clicks, and from a ratio of 5 already.** Click HR@10 falls at every step; at 5 it is apart from
  1 (0.170 [0.165, 0.176] against 0.185 [0.179, 0.191]), which the small run could not show. At 10 the
  shopper clicks less (0.997 against 1.049, intervals apart).
- **At 20 it costs purchases too**, which the small run did not show: 0.131 a session, below every smaller
  ratio with intervals that do not overlap (against a ratio of 1 by a hair: 0.1368 against 0.1373), and not
  separated from the logging policy. Purchase HR@10 is 0.136 against 0.237.
- **The reward does move the lists, toward cheaper products.** The mean price of the top 10 falls from 35.8
  with no purchase reward to 31.5 at a ratio of 1 and 26.5 at 5, every ratio apart from the reference.
  In this simulator the chance of a cart and of a purchase falls with a product's price above the shopper's
  reference (`reco/sim/behavior.py`), so cheaper products are where the purchase reward was collected in the
  log. The share of the catalog the lists reach falls as well (3.3% at 1, 1.7% at 20, intervals apart).
  Cheaper lists did not turn into more purchases per session.

The result file is `artifacts/colab/20270102-0236/artifacts/rl/r2_ratio.json` on the laptop (not in git; the
laptop's own `artifacts/rl/r2_ratio.json` is the 3,000-item run and is what the Lab page shows until the
other full-catalog studies have ended).

**SQN against SAC** (the same four presets under both rules). Under SQN the lists stay close to the
supervised model's (overlap 0.49 to 0.51 for every preset); under SAC, which re-weights the supervised
loss by the Q-value, they move further for the revenue preset (0.42 [0.36, 0.48]) and its click accuracy
drops (NDCG@10 0.117 against 0.134 under SQN, intervals overlapping). Neither rule raises the mean price
of the lists for the revenue preset (37.6 under SQN, 37.3 under SAC, engagement 39.2 and 38.8). So the
stronger rule changes the lists more and not in the direction of the reward.

## Constrained policy learning (Stage 11, 2026-12-26)

**Simulated data.** One-slot sessions in the simulator, the 3,000 most popular items, three seeds, CPU.
Code: `reco/rl/constrained.py`; tests: `tests/unit/test_rl_constrained.py`; Lab page Reinforcement
learning, section "Constrained policy learning: clicks subject to floors".

**Why.** The constrained preset of R2 did not reach its floor (above: diversity 0.53 against a floor of
0.6 after 12 passes). Its multiplier only shaped the reward of a Q-head that regularises a supervised
model, so it had a weak grip on the lists. This section takes the problem on directly: a policy chosen
for its value under constraints, learned from a log, with a statement of how far it is from the optimum,
and a check in the simulator of whether the constraints hold.

**The problem.** Maximise clicks per session subject to two floors:

- at least 40% of a session's requests show a long-tail item (outside the most popular 20% of the catalog);
- at least 65% of a session's requests show a category that is new to the session.

A floor on a share is linear in the policy: with g = 1[the request has the property] - floor, the
constraint is E[sum of g over the session] >= 0. The two floors are illustrative ("Needs the user" item
20). Both bind: the logging policy sits at 16% and 52%, and the policy learned for clicks alone at 10%
and 50% (table below).

**The method** is Algorithm 2 of Le, Voloshin and Yue, "Batch Policy Learning under Constraints" (ICML
2019), read from the paper on 2026-12-26 (the arXiv and the proceedings PDF). It is a game. One player
holds a price for each floor. The other answers a price vector with the best policy for clicks plus the
priced signals, which is an ordinary offline RL problem. Each answer is evaluated from the log, for clicks
and for each signal, and the price of a floor rises when the answer breaks it (exponentiated gradient,
prices bounded by B in total). The result is the uniform mixture of the answers: every session is served
by one of them, drawn when the session starts. The game keeps two numbers: the value of the best answer
to the mean prices, which is an upper bound on the constrained optimum when both steps are exact, and the
mixture's value less B times its worst violation. When they are within omega, the mixture is within omega
of the optimum.

A mixture is needed because the best policy under constraints is in general not deterministic: no single
answer sits exactly on a floor; a mixture of one that overshoots and one that undershoots does.

**Checked against a known optimum first.** A finite-horizon constrained MDP is a linear programme over
occupancy measures. On random tabular problems with exact steps (backward induction and exact evaluation)
the game's mixture meets both floors and is within 0.02 of the programme's optimum; its upper bound never
falls below the optimum; no single answer does as well without breaking a floor; and with the step size
and number of rounds of the paper's Theorem 4.1 the gap is below the omega the theorem promises. With a
price bound below the true multipliers a violation remains, within the size the paper's Lemma C.2 gives,
and doubling the bound cuts it to under a quarter.

**Where the implementation departs from the paper.**

| | Paper | Here | Why |
|---|---|---|---|
| Sign of the price update | Algorithm 2 (line 17 in the proceedings, 16 on arXiv) prints `exp(-eta z)` with `z = G - tau` for costs that must stay below `tau` | The opposite sign: the price of a broken constraint rises | Section 3.1 has the price player maximise, and the proof of Theorem 4.1 uses a maximiser's regret bound. With the sign as printed, on the tabular problem the price of the broken floor falls below 1e-6, the floor stays broken by more than 0.1 and the gap stays above 1; with the other sign the gap closes below 0.05 (a test) |
| Best response | Fitted Q iteration | Discrete CQL on double DQN, alpha 0.1, served epsilon-greedy with 5% uniform | The learner that worked from this kind of log in R3; nothing here serves a deterministic policy |
| Evaluation | One fitted-Q-evaluation run per signal | One network with an output per signal (clicks, each constraint, session length), each with its own Bellman target, signals scaled to unit variance | A third of the cost. Tested against the exact Q-functions of two signals on a small MDP |
| Gap | Every round | Every 5 rounds | It costs a second best response and evaluation; the answers are unchanged |
| Step size and rounds | `omega / (4 G^2 B)`, about `16 B^2 G^2 log(m+1) / omega^2` rounds | Step 1.0 and B = 0.5 chosen by hand, 20 rounds | The theorem's values need thousands of rounds at these sizes and a round is two network fits. So the theorem's guarantee is not claimed for the study below; the measured gap is reported instead |
| What the networks see | Not specified | Each candidate's features plus the state of the pool (next paragraph) | Measured: it cuts the evaluation error of the new-category share to about a third and that of the long-tail share by about a third |

**How well the log evaluates a constrained signal.** The game certifies a floor only as well as fitted Q
evaluation can estimate the signal for a policy that is not the logging policy. That was measured before
the study (`reco rl constrained-check`: one log of 20,000 sessions, seed 0; each policy is the best
response for clicks plus a payment per request with each property; truth from 20,000 simulated sessions).
Error is the estimated share minus the true share, in percentage points.

| Policy | Long-tail share, true | Error, candidate features | Error, plus pool state | New-category share, true | Error, candidate features | Error, plus pool state |
|---|---|---|---|---|---|---|
| Logging policy | 16.4% | +0.2 | -0.1 | 52.3% | +0.5 | +0.3 |
| Paid 0 | 9.3% | -0.1 | +0.4 | 49.7% | +3.0 | +1.2 |
| Paid 0.05 clicks per request | 20.5% | +5.4 | +3.8 | 54.2% | +5.3 | +1.6 |
| Paid 0.1 | 33.8% | +9.9 | +6.3 | 57.8% | +7.5 | +2.6 |
| Paid 0.167 | 46.4% | +12.8 | +8.7 | 64.4% | +7.2 | +2.1 |

(The true shares are those of the policies learned with the pool-state features; the policies learned
with candidate features alone differ by up to 3 points.)

The estimate is right for the logging policy and too high for every policy that is paid for a signal,
more so the more it is paid. The reason shows by request number. For the policy paid 0.1, the true
share of new categories falls from 100% at the first request to 41% at the fourth and 24% at the tenth;
the same policy applied to the states the logging policy reached would show 54% at the fourth and 30% at
the tenth. A policy that is paid for new categories uses them up: after it has shown them there are fewer
left, so its own sessions reach states with less of the signal on offer than the logged sessions did. The
long-tail share shows the same gap (22% at the tenth request against 31% on logged states); its mechanism
was not isolated. Evaluation from a log has to extrapolate to those states from transitions the logging
policy rarely made. Features that describe each candidate cannot express it at all; adding the state of
the pool (the share of candidates with each property, how many categories the session has seen) lets the
network represent it and removes part of the error. What is left is a property of the log, not of the
features: the study below works with it instead of hiding it.

**The study.** Three seeds; per seed a log of 20,000 sessions of the broad logging policy (about 92,000
requests), 20 candidates per request, sessions of up to 10 requests. Three versions of the game:

- **from the log** (Algorithm 2 as described above): best responses and evaluation both from the log;
- **floors corrected once**: the same game played again with each floor raised by the amount the log
  overstated that share for the first mixture (estimated minus true share, measured once in the
  simulator). This stands in for what a store would do: run the first policy, measure the shares, and
  tighten the floors by the shortfall;
- **simulator as evaluator**: the evaluation step replaced by 2,000 simulated sessions per policy. A store
  does not have this; it shows what the game does when its evaluation is right.

True values: 4,000 simulated sessions per round policy (a mixture is the mean over its policies, 20,000 to
80,000 sessions) and 20,000 for a policy reported on its own. A floor counts as met when the measured
slack is not below zero by more than two of its standard errors (about 0.2 points of share for a mixture).

**Measured (simulated, 3 seeds; mean and 95% Student-t interval over seeds).** "The log said" is the fitted
Q evaluation of the same policy from the log it was learned from. The largest shortfall is the most any
true share is under its floor in any seed, in points of share.

| Policy | Clicks per session | Long-tail share (floor 40%) | The log said | New-category share (floor 65%) | The log said | Largest shortfall | Floors met |
|---|---|---|---|---|---|---|---|
| Logging policy | 0.292 [0.285, 0.298] | 16.1% [15.6%, 16.6%] | | 52.2% [52.2%, 52.3%] | | 24.1 | 0 of 3 |
| Clicks only, no constraints | 0.353 [0.341, 0.365] | 9.9% [8.0%, 11.9%] | 11.4% | 50.3% [49.5%, 51.2%] | 51.1% | 30.7 | 0 of 3 |
| From the log: the mixture | 0.351 [0.349, 0.354] | 34.3% [32.2%, 36.5%] | 40.9% | 63.0% [62.3%, 63.8%] | 65.7% | 6.4 | 0 of 3 |
| From the log: one policy at the mean prices | 0.352 [0.343, 0.360] | 34.6% [32.1%, 37.1%] | 41.2% | 62.9% [62.6%, 63.2%] | 65.7% | 6.0 | 0 of 3 |
| From the log: the single round policy the log ranks best | 0.346 [0.322, 0.371] | 38.0% [19.4%, 56.5%] | 45.2% | 63.1% [60.3%, 65.9%] | 65.5% | 7.2 | 0 of 3 |
| Floors corrected once: the mixture | 0.344 [0.342, 0.346] | 40.2% [39.8%, 40.7%] | 46.6% | 65.0% [64.3%, 65.7%] | 68.1% | 0.3 | 2 of 3 |
| Simulator as evaluator: the mixture | 0.343 [0.331, 0.354] | 40.9% [39.2%, 42.7%] | 40.7% | 65.4% [64.6%, 66.2%] | 65.3% | 0.0 | 3 of 3 |

The game from the log had not closed its gap after 20 rounds in any seed (0.013, 0.011 and 0.010 against
an omega of 0.005), nor had the corrected game (0.008, 0.009, 0.009). With the simulator as evaluator it
closed in all three (after 15, 5 and 20 rounds). A seed takes 43 minutes on the CPU and 104 to 122 network
fits.

**Reading.**

- **The log certifies a policy that misses both floors.** The game returned a mixture that the log calls
  feasible in all three seeds (estimated shares 40.9% and 65.7%). Played in the simulator it shows a
  long-tail item in 34.3% of requests and a new category in 63.0%: 5.7 and 2.0 points under the floors on
  average, in every seed. This is the evaluation error measured before the study (here +6.5 and +2.7
  points for the mixture) and not a failure of the game: with the simulator as its evaluator the same game
  meets both floors in 3 of 3 seeds.
- **The direction is right and most of the distance is free.** Against the policy learned for clicks
  alone, the mixture moves the long-tail share from 9.9% to 34.3% and the new-category share from 50.3% to
  63.0% at no measurable cost in clicks (0.351 against 0.353 per session; by seed the difference is
  +0.002, -0.002 and -0.006).
- **One measured correction closes the rest.** Raising each floor by the amount the log overstated it for
  the first mixture (to about 46.5% and 67.7%) and playing again gives 40.2% and 65.0%. Both floors hold
  within the error of their measurement in 2 of 3 seeds; in the third the new-category share is 64.7%,
  0.3 points short. One correction is enough because the log's error on the second mixture is the size it
  was on the first (+6.4 and +3.1 points): it is stable across nearby policies, so it can be measured once
  and subtracted.
- **What the floors cost.** Meeting both costs about 0.010 clicks per session, 3% (0.344 against 0.353;
  by seed -0.005, -0.010 and -0.014, a paired interval of -0.020 to +0.001 with three seeds). The first
  24 points of long-tail share cost nothing measurable; the last 6 cost the 3%.
- **The mixture is not what matters here; picking one round by the log is what fails.** The single best
  response to the mean prices does as well as the mixture (0.352 clicks, 34.6% and 62.9%). The single
  round policy that the log ranks best does not: its long-tail share is 46.5% in one seed and 32.8% in
  another.
- **Against the constrained preset of R2.** That multiplier moved diversity from 0.42 (the revenue preset it is
  built on) to 0.53 against a floor of 0.6 and was still rising after 12 passes. Here the constrained shares move by 24 and 13 points
  in 20 rounds and sit on their floors after one correction. The difference is what the multiplier acts
  on: there, the reward of a head that only regularises a supervised model; here, the objective the policy
  is chosen by.

**Limits.** One simulated world and one logging policy; floors chosen to bind, not taken from a business.
The step size and the price bound were set by hand after a pilot, and the gap had not closed to omega
after 20 rounds in the runs from the log, so the result is a measured one, not the theorem's. The
correction uses a measurement in the simulator where a store would need an online test of the first
policy. The store's engine does not serve a per-session mixture of policies today, so nothing here is on
the serving path. RCPO (Tessler et al., 2019), the usual online alternative, was read and not built: it
needs to interact with the environment while it learns.

## What RL did and did not buy us

All of this is in the simulator, at 3,000 items, over three seeds. It is evidence about the methods on
modelled shoppers, not about the store.

**What it bought.**

- A learned slate policy that beats the hand-written ranker. The Top-K corrected policy gradient serves
  0.230 clicks per request against 0.214 for the category ranker and 0.182 for the logging policy, and it is
  first in all nine simulator variants. This is the one result of the stage that is both clear and robust.
- An offline policy better than its logging policy and better than cloning it, when the log explores. From a
  broad log CQL (alpha 0.1) and BCQ earn about 24% more clicks per session than the logging policy and about
  12% more than greedy behaviour cloning, and the order holds under noisy taste.
- A working diversity constraint in direction. The Lagrangian preset is the only preset whose intended
  effect showed up in the lists.
- A policy that holds two exposure floors, learned from a log (added 2026-12-26, "Constrained policy
  learning"). It moves the long-tail share of what is shown from 10% to 40% and the share of new
  categories from 50% to 65% for about 3% of the clicks, after one measured correction of the floors.
- A measured answer to "can we trust the number": no, unless it comes with its effective sample size. That
  is worth more to the store than any of the policies.

**What it did not buy.**

- In one slot, the policy gradient does not beat the hand-written category ranker in the base simulator, and
  whether it does depends on an assumption about shoppers (it wins under drifting appeal). IPS,
  self-normalised and doubly robust gradients are indistinguishable.
- The reward presets did not do what their names say. A revenue reward did not raise the price of what is
  recommended, a discovery reward did not widen coverage, and no preset earned measurably more clicks,
  purchases or revenue than the same model trained with no reward at all, or than the category ranker. The
  Q-weighted loss cost next-click accuracy in every case. This points the same way as Labarca Silva et al.
  (ICML 2024), who argue that the Q-loss of these models works as an auxiliary loss and not as policy
  learning, and as Rajapakse and Jannach (SIGIR 2025), who find a tuned GRU4Rec ahead of them. It does not
  test their claims, which are about real datasets.
- From a narrow log, offline RL bought nothing over the logging policy, and uncorrected Q-learning became
  unstable.
- A return to ask for (R4, 2027-01-02). The Decision Transformer earns what the logging policy earns
  whatever return it is asked for, in all three variants; the value-based methods of R3 are 0.02 to 0.13
  clicks per session ahead of it on the same logs. A session's clicks in this simulator are mostly chance,
  and a model that imitates sessions by their return imitates chance.
- None of the estimators that work from logs alone could have told us which policy was best. Importance
  sampling had a fraction of a percent of effective sample for every policy worth deploying and was
  confidently wrong in the narrow log. Fitted Q evaluation was closest and was biased toward the policy
  furthest from the data. A Q-function's opinion of its own policy was off by 0.07 to 3.2 clicks per session.
- A constraint that can be certified from the log. The policy that the log called feasible missed its
  long-tail floor by 6 points in the simulator in every seed. The floors held only after the shares had
  been measured once outside the log.
- On real data the RL losses did not beat a tuned supervised model. On the full RetailRocket benchmark
  (three seeds, 2027-01-02) the tuned GRU4Rec has a purchase hit rate at 10 of 0.756 against 0.588 for
  GRU-SQN and 0.536 for GRU-SAC; SQN adds 0.011 to the plain GRU it is built on, SAC takes 0.041 away.
- Nothing here is served.

**What follows for the store.** Keep the rule-based presets as the thing the storefront switches between;
the trained ones have not earned their place. If one learned policy is taken further, it is the Top-K
policy gradient as a slate ranker, and the next step for it is the full catalog. Any policy learned from
logs ships only through an online experiment, with exploration wide enough in the logging policy that the
log can say something about it. A floor on what is shown (long-tail items, new categories) can be
learned from logs, but it has to be checked on live traffic and tightened by the measured shortfall
before it is relied on; the floors themselves are the owner's to set ("Needs the user" item 20).

## What the tests prove

`tests/unit/test_rl_*.py`. Tests that need PyTorch are marked `train`; the rest run without it.

- **R1** (`test_rl_pg.py`): each of the four gradients equals the finite-difference gradient of its
  objective; the IPS, doubly robust (with a deliberately wrong reward model) and Top-K gradients are unbiased
  for the exact gradient within four standard errors; capping weights biases the gradient, as it must;
  lambda_K matches its closed form and the inclusion probability matches a Monte Carlo count; the Top-K
  optimum spreads probability over several good actions where the plain optimum puts it on one; training
  finds the best action of a known problem; Plackett-Luce propensities sum correctly; end to end in the
  simulator the learned policy beats its logging policy and the held-out IPS interval covers the truth.
- **R3** (`test_rl_offline.py`): on a small MDP whose Q-functions are computed exactly by backward induction,
  fitted Q evaluation recovers Q of a given policy, double DQN recovers the optimal Q, behaviour cloning
  recovers the logging policy, CQL pushes the Q-value of an action the log never took below every logged
  action, the BCQ rule never selects an action below the threshold while plain DQN does. Per-decision
  importance sampling is unbiased and its effective sample size shrinks step by step. The sequential doubly
  robust estimator is exact when given the true Q in a deterministic MDP and unbiased with a wrong Q. In the
  simulator, with sessions of different lengths: both importance-sampling estimators applied to the logging
  policy return the logged return exactly, both land on the true value of another policy, and fitted Q
  evaluation of the logging policy is within 0.03 of its return.
- **R4** (`test_rl_dt.py`, needs PyTorch): sessions are laid out one row each with the return still to come
  at every step; the best-sessions subset holds the asked share of steps and whole sessions only; on a log
  where the return is decided by the actions the model follows the return it is asked for (above 0.95 for
  the paying candidate when asked for all three clicks, below 0.05 when asked for none, a third and two
  thirds in between) and stops once the asked return has arrived; the model without the return token equals
  the log's action frequencies; a step's output does not depend on later steps; the exploration floor holds
  and a policy asked twice without an outcome in between refuses; the probabilities played in the simulator
  equal those of replaying the session from its log. In `test_rl_report.py` a small R4 study uses the same
  log as the R3 cell of the same seed (identical logging and cloning returns) and fills its Lab sections.
- **Presets and R2** (`test_rl_presets.py`, `test_rl_sqn.py`): the preset names equal the names of the
  rule-based presets; reward values for hand-computed interactions; next-item and list metrics on rankings
  with known answers; the SQN loss equals a hand computation including the double-Q selection and the
  terminal case; the SAC loss sends no gradient through the Q-weight; all three training modes learn a
  planted next-item rule and the exported ONNX model matches PyTorch within 1e-4 and loads through the model
  registry; a reward steers the SAC model and leaves the supervised one unchanged; the Lagrange multiplier
  rises by exactly the expected amounts while the constraint is violated and stays at zero when it is met;
  the worker process returns the same kind of result as an in-process fit.
- **Constrained policy learning** (`test_rl_constrained.py`): on random tabular problems whose constrained
  optimum is computed by a linear programme, the game with exact steps reaches that optimum, its upper
  bound never falls below it and no single round policy does as well without breaking a floor; with the
  step size and number of rounds of Theorem 4.1 the gap is below the promised omega; a price bound below
  the true multipliers leaves a violation of the size the paper's Lemma C.2 gives; the update with the
  sign as printed in Algorithm 2 lowers the price of a broken constraint and never closes the gap; a floor
  on a share equals a linear constraint on session totals; the rollout records every request; the mixture
  keeps one policy for a whole session; a best response paid for a signal moves toward it; a floor counts
  as missed only beyond the error of its measurement; a toy study runs, saves, resumes and builds its Lab
  section. The evaluation network with one output per signal is held to the exact Q-functions of two
  signals in `test_rl_offline.py`.
- **Studies and documents** (`test_rl_report.py`, `test_rl_notebook.py`): the interval over seeds matches the
  textbook value; a ranking flip is reported only when intervals do not overlap and never from one seed;
  small studies run end to end and the Lab documents built from them carry the "Simulated data" badge, have
  the required sections and contain no non-finite number; nothing is written when there are no results; the
  RL package imports without torch; the notebook on disk is what the generator builds today and carries
  every module it imports.

One bug these tests did not catch at first and now do: the weighted per-decision estimator normalised each
step over the sessions still alive at that step. With sessions that end at different times this estimates
the reward of the survivors, and it read 0.54 for a logging policy whose logged return was 0.30. Ended
sessions now stay in the denominator, and a test holds the estimator to the logged return exactly.

## Deviations from the plan

- **Scale.** PLAN.md asks for the store's catalog; the simulator runs use its 3,000 most popular items, on a
  CPU (the ratio sweep also at the full catalog, on Colab). The RetailRocket benchmark ran in full on the
  laptop's GPU.
- **R1 is a linear softmax over pool features in NumPy**, trained on one-slot logs. Chen et al. train a
  neural policy over a catalog of millions; the estimator is the same, the policy class is not.
- **R3 is one slot per request**, in NumPy, on a two-layer MLP. CQL is built on double DQN with a squared
  (Huber) Bellman error, not on QR-DQN as in the paper's Atari experiments. BCQ uses a separately fitted
  behaviour-cloning network for the threshold rule instead of a second head of the Q-network, and has no
  penalty on the logits. Both are stated in the module docstrings.
- **R4 is a Decision Transformer over candidate pools, not over a fixed action set.** The paper embeds an
  action from a fixed set and a state vector; here a request is a pool of candidates, so candidates are
  encoded by a shared network, the state token is a summary of the pool, and the output scores the pool's
  candidates. Width, depth, steps and learning rate are this project's, chosen for a laptop CPU. One slot
  per request, as R3.
- **Robustness.** PLAN.md asks for every headline result over several seeds and the misspecified
  simulators. R1 has all nine variants and three seeds. R3 has three seeds in the three variants that differ
  from the base for a one-slot click policy (base, noisy taste, drifting appeal), for both logs. The presets
  (R2) have three seeds in all nine variants; the ratio sweep and SQN against SAC have three seeds in the
  base variant only (the ratio sweep also at the full catalog, 2027-01-02). The first runs were cut when the laptop ran out of memory (see "Three failures worth
  knowing about") and were finished on 2026-12-26 from the saved cells.
- **SAC weights are clipped at zero and divided by their batch mean** in the preset runs, so the size of the
  reward does not act as a learning rate. The released code of Xin et al. uses the raw Q-value. The
  RetailRocket benchmark uses the raw value, as the code does.
- **Novelty and diversity rewards are computed on the logged item**, not on the model's prediction as in
  SMORL (Stamenkovic et al., WSDM 2022); novelty is continuous in log popularity and diversity is a category
  switch, because a policy may not read the simulator's latent factors.
- **The tuned GRU4Rec of the benchmark is this project's implementation** (`reco/train/sequential.py`), not
  the official one that Rajapakse and Jannach used.
- **No refit on train plus validation in the benchmark.** The protocol of Xin et al. has none, and the
  benchmark follows their protocol.
- `reco/rl/seq_ope.py` imports the private helper `_summarise` from `reco/ope/estimators.py` (read only;
  nothing in `reco/ope`, `reco/sim` or `reco/bandits` was changed).
- **Nothing from this stage is served yet.** The preset models that would be served must be trained on the
  full catalog (`reco rl export-presets`, GPU). The R1 and R3 policies act on the simulator's candidate pool
  and have no serving class.

## Unverified

- Rajapakse and Jannach (SIGIR 2025): the hit-rate figures quoted here were read from the authors' online
  material; the number of the table in the paper and whether it appeared in the reproducibility track were
  not confirmed.
- The RetailRocket preprocessing gives 195,478 sequences, 70,837 items, 1,176,557 clicks and 56,869
  purchases; Table 1 of Xin et al. gives 195,523, 70,852, 1,176,680 and 57,269. The loader drops 460 exact
  duplicate rows, which may be the difference; this was not proven.
- The reward values 0.2 per click and 1.0 per purchase and the discount 0.5 are the defaults of the released
  code (a Google Drive archive linked from the paper's repository); the paper itself states only the ratio 5.
- Chen et al. (Decision Transformer): sections 1 to 5.4 and Algorithm 1 were read; the appendix with the
  paper's hyperparameters and section 7 were not, so nothing here is claimed to match the paper's settings.
  Paster, McIlraith and Ba (2022): only the abstract was read; the arXiv page names no venue.
- Colab runtimes and compute units for notebook 06 are estimates; it has only been run locally in its
  self-test mode.
- Why `CUDA_VISIBLE_DEVICES=-1` crashes PyTorch on the development laptop (see below).

## Three failures worth knowing about

**`CUDA_VISIBLE_DEVICES=-1` crashes PyTorch on the development laptop.** With that variable set (Windows,
torch 2.14.1+cu126), `backward()` dies with an access violation: 28 of 28 runs of a short training loop, for
linear, GRU, LSTM and attention layers alike, while the same loops ran 14 of 14 times with the variable
unset or empty, the two settings interleaved. Forward passes under `no_grad` are not affected. Early in the
day the crash was intermittent and looked random. To keep a run off the GPU, pass `device="cpu"`
(`--device cpu`) and leave the variable alone. Note that with the variable empty
`torch.cuda.is_available()` still returned true with zero devices, so an empty value is not a way to hide
the GPU either.

**Parallel runs exhausted memory.** Running six experiment processes and three training workers at once,
next to the GPU training job, used up the commit limit of the 15 GB machine: NumPy failed to allocate 1.25
MiB, the pagefile grew to 26 GB and drive C: was left with 0.2 GB free. All parallel runs were stopped and
the rest ran as one process at a time. Run the commands below one after another, never side by side. A
fitted-world process holds about 1.1 GB and a process with PyTorch loaded commits about 1.5 GB more.

Both are why every study saves each finished cell (`artifacts/rl/cells/`) and continues from there, and why
the R2 trainer can run in a worker process (`reco/rl/sqn_job.py`) that saves each model as it finishes.

**The Q-learning fits trained without dropout for a week, and only the GPU noticed.** `sqn_losses` puts
both copies of the network in evaluation mode to compute the target and then has to put them back. It put
back only the copy being updated. From the first batch that updated the second copy, both copies trained
with dropout off for the rest of the epoch, while the supervised reference trained with it. On the CPU
nothing failed and every test passed: a GRU runs in either mode. On the GPU the cuDNN GRU refuses a
backward pass in evaluation mode, and the first full RetailRocket run stopped with that error on
2027-01-01, a week after the studies were written up. The fix restores the mode of both copies, a test
checks it, and `jobs.TRAINER_REVISION` is now part of each saved cell's settings, so a result is never read
back across a change of the trainer. All three preset studies were run again; the comparison is under
"What the corrected trainer changed". The lesson kept: a comparison between two training rules needs a
test that both were trained under the same regularisation, not only that each one learns.

## Reproduce

Laptop scale, CPU. What was run for this document, one command at a time:

```bash
uv run --no-sync python -m reco rl r1                                           # 9 variants x 3 seeds, about 55 min
uv run --no-sync python -m reco rl r3 --logging broad --variants base,noisy_taste
uv run --no-sync python -m reco rl r3 --logging narrow --variants base          # about 5 min per cell
uv run --no-sync python -m reco rl presets --variants base --eval-sessions 10000 --device cpu --in-process
uv run --no-sync python -m reco rl report
```

The studies finished on 2026-12-26 (each continues from the saved cells when run again):

```bash
uv run --no-sync python -m reco rl r3 --logging broad                           # adds drifting appeal
uv run --no-sync python -m reco rl r3 --logging narrow
uv run --no-sync python -m reco rl presets --variants all --eval-sessions 10000 --device cpu --in-process
uv run --no-sync python -m reco rl ratio --device cpu
uv run --no-sync python -m reco rl modes --device cpu
uv run --no-sync python -m reco rl benchmark --max-sequences 15000 --epochs 12 --device cpu   # reduced, real data
```

Every study command saves each finished cell under `artifacts/rl/cells/` and continues from there when run
again with the same settings. The benchmark keeps each finished seed the same way (one file for the data,
the epoch cap and the seed; it is reused only when the grid, the models and the data counts are the same).

Constrained policy learning (CPU; the study saves after every seed and continues when run again):

```bash
uv run --no-sync python -m reco rl constrained-check                            # one log, about 9 min
uv run --no-sync python -m reco rl constrained --seeds 0,1,2                    # about 43 min per seed
uv run --no-sync python -m reco rl report
```

The Decision Transformer (CPU with PyTorch, about nine minutes a cell, twelve cells):

```bash
uv run --no-sync python -m reco rl r4                                           # broad log, 3 variants x 3 seeds
uv run --no-sync python -m reco rl r4 --logging narrow --variants base
uv run --no-sync python -m reco rl report
```

Full scale, GPU (also notebook `06_rl_reward_presets.ipynb`; the ratio sweep was run on Colab and ended on
2027-01-02, the others were still running then):

```bash
uv run --no-sync python -m reco rl presets --items 0 --sessions 400000 --eval-sessions 50000 --device cuda
uv run --no-sync python -m reco rl ratio --items 0 --sessions 400000 --device cuda
uv run --no-sync python -m reco rl modes --items 0 --sessions 400000 --device cuda
uv run --no-sync python -m reco rl export-presets --device cuda
uv run --no-sync python -m reco rl benchmark --epochs 20 --seeds 0,1,2,3,4 --device cuda
uv run --no-sync python -m reco rl report
```

## References

Identifiers and the formulas taken from each paper were checked against the sources on 2026-12-25.

- Chen et al. Top-K Off-Policy Correction for a REINFORCE Recommender
  System. WSDM 2019. arXiv 1812.02353.
- Xin et al. Self-Supervised Reinforcement Learning for Recommender Systems. SIGIR
  2020. arXiv 2006.05779.
- Kumar et al. Conservative Q-Learning for Offline Reinforcement Learning. NeurIPS 2020.
  arXiv 2006.04779.
- Fujimoto et al. Benchmarking Batch Deep Reinforcement Learning Algorithms. 2019.
  arXiv 1910.01708 (discrete BCQ).
- Le, Voloshin, Yue. Batch Policy Learning under Constraints. ICML 2019, PMLR 97:3703-3712. arXiv
  1903.08738 (fitted Q evaluation; Algorithm 2 and Theorem 4.1 for the constrained game, read on
  2026-12-26).
- Tessler, Mankowitz, Mannor. Reward Constrained Policy Optimization. ICLR 2019. arXiv 1805.11074 (read on
  2026-12-26, not built).
- Precup, Sutton, Singh. Eligibility Traces for Off-Policy Policy Evaluation. ICML 2000 (per-decision
  importance sampling).
- Jiang, Li. Doubly Robust Off-policy Value Evaluation for Reinforcement Learning. ICML 2016. arXiv
  1511.03722.
- Stamenkovic et al. Choosing the Best of Both Worlds: Diverse and Novel
  Recommendations through Multi-Objective Reinforcement Learning. WSDM 2022. arXiv 2110.15097.
- Labarca Silva, Parra, Toro Icarte. On the Unexpected Effectiveness of Reinforcement Learning for
  Sequential Recommendation. ICML 2024, PMLR 235:45432-45450.
- Rajapakse, Jannach. Reassessing the Effectiveness of Reinforcement Learning based Recommender Systems for
  Sequential Recommendation. SIGIR 2025, pages 3306-3314. doi 10.1145/3726302.3730322.
- Chen et al. Decision Transformer: Reinforcement
  Learning via Sequence Modeling. NeurIPS 2021. arXiv 2106.01345 (sections 1 to 5.4 and Algorithm 1 read
  on 2027-01-01).
- Paster, McIlraith, Ba. You Can't Count on Luck: Why Decision Transformers and RvS Fail in Stochastic
  Environments. 2022. arXiv 2205.15967 (abstract read on 2027-01-01).
