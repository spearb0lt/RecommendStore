# Experiments

How RecommendStore decides who sees which policy, what it logs, and how the results are read.
The code is `reco/experiments/` (statistics, no database), `apps/api/recoapi/services/experiments.py`
(request path and event-log queries) and `configs/experiments.yaml` (the definitions).

Two things must be said first.

- **The demonstrations are simulated.** The Lab document `experiments` is produced by a traffic
  simulator with a known truth (`reco experiments demo`). It carries a "Simulated data" badge and
  the writer refuses to save a document without it.
- **The live results are illustrative only.** A portfolio store has a handful of real visitors.
  The live tables show that assignment, exposure logging and the analysis work end to end; they are
  not evidence about any policy. The API says so in every response (`caveat`).

## 1. Defining an experiment

`configs/experiments.yaml`:

```yaml
experiments:
  hybrid_vs_mmr_home:
    name: Hybrid against hybrid + MMR on the home feed
    surfaces: [home_for_you]
    status: draft            # draft | running | stopped; only `running` assigns anyone
    salt: mmr-2026-12        # part of the hash; change it to re-randomise a restarted experiment
    variants:                # policies from configs/policies.yaml; the FIRST is the control
      - {name: control, policy: for_you, weight: 1}
      - {name: mmr, policy: for_you_mmr, weight: 1}
    holdout: 0.10            # share kept out: served the surface default, logged as "holdout"
    primary_metric: ctr
    guardrails: [latency_ms, fallback_rate, conversion]
    planned_units: 20000     # planned visitors; tunes the sequential test and nothing else
```

`interleave: true` turns the experiment into a team-draft interleaving of exactly two policies.

Rules enforced at load (`reco experiments validate` checks the file strictly; the server loads it
tolerantly, drops a broken definition, logs why and lists it under `problems` in the Lab API):

- a surface has at most one running experiment;
- a variant must name an existing policy; names `holdout` and `interleaved` are reserved;
- interleaving and the position swap are refused on surfaces whose order is fixed (bundles, and the
  listing and search surfaces, whose order must stay stable across pages).

An experiment never changes a surface's default policy. A visitor outside every experiment gets the
default. A change to the file takes effect when the API process restarts.

Shipped definitions: `aa_home_trending` is **running**, an A/A test whose two arms both serve the
default policy of `home_trending`, so no shopper sees anything different; `hybrid_vs_mmr_home` and
`similar_interleave_pdp` are drafts.

Precedence on a surface: an explicit policy choice in the Lab, then a running experiment, then the
policy-selection bandit (`configs/bandits.yaml`, which owns `home_for_you`), then the surface
default. A draft experiment on the bandit's surface takes it over for as long as it runs.

## 2. Assignment and exposure

`bucket = blake2b(salt | experiment_id | purpose | visitor_id) mod 10,000`
(`reco/experiments/assignment.py`). Two independent hashes are drawn per visitor: `enrol` decides
holdout (the first `holdout * 10,000` buckets), `variant` picks the arm by cumulative weight. The
result is a pure function of the three inputs, so it needs no storage to be reproducible, and the
experiment id in the hash makes assignments in different experiments independent (tested: uniform
buckets, independence across experiments and across the two purposes).

Request path (`services/experiments.enrol`, called from `services/recs.serve` and `serve_listing`):

1. The surface has a running experiment and the visitor is neither a crawler nor an internal request.
2. An explicit policy always wins: a Lab override or a named policy (`/v1/lab/compare`) skips the
   experiment entirely. No exposure is logged and the impression carries no experiment.
3. The first time, a row is inserted into `assignments` (`INSERT ... ON CONFLICT DO NOTHING`, so
   two racing first requests cannot double-count). This row is the **exposure log**. After that the
   row decides, so a visitor keeps their variant even if the weights are edited mid-flight.
4. The impression is logged with `experiment_id` and `variant`. Held-out visitors are logged with
   variant `holdout`, interleaved ones with `interleaved`.

Exposure is logged when the surface is requested, in every arm alike. A trigger that depended on
what the variant shows would itself unbalance the arms.

No schema change was needed. The `experiments` table mirrors each definition (id, first surface,
kind, variants, status, salt, primary metric, start and stop time) once per process; the YAML file
remains the record of the full definition (all surfaces, holdout, guardrails).

## 3. Reading an A/B experiment

The visitor is randomised, so the visitor is the unit of analysis. The service collapses the event
log to one row per exposed visitor (`unit_table`), and `reco/experiments/analysis.py` turns the rows
into the exposure table, the sample-ratio check and a metric table. Each variant after the first is
compared with the control.

### 3.1 Sample-ratio mismatch (read this first)

Pearson chi-square goodness of fit of the exposure counts against the configured shares
(holdout included): `chi2 = sum (observed - expected)^2 / expected`, `df = groups - 1`. A mismatch is
flagged when `p < 0.0005`; the check is not run while an expected count is below 5. When it fires,
the metric table must not be read until the cause is found.

Sources: Fabijan et al., "Diagnosing Sample Ratio Mismatch in Online Controlled Experiments",
KDD 2019, section 2.3.1 (chi-square test)
<https://exp-platform.com/Documents/2019_KDDFabijanGupchupFuptaOmhoverVermeerDmitriev.pdf>; the
threshold 0.0005 is the one stated in Microsoft's "Diagnosing Sample Ratio Mismatch in A/B Testing"
<https://www.microsoft.com/en-us/research/articles/diagnosing-sample-ratio-mismatch-in-a-b-testing/>.
Other texts use 0.001; that figure was **not verified** against its source here.

### 3.2 Metrics

| Metric | Definition | Variance |
|---|---|---|
| `ctr` | clicks / impressions inside the experiment | ratio of means, delta method |
| `atc_rate` | adds to cart / impressions | ratio of means, delta method |
| `clicks_per_user` | clicks per visitor | Welch |
| `clickers` | share of visitors with a click | Welch |
| `conversion` | share of visitors with a purchase | Welch |
| `revenue_per_user` | attributed revenue per visitor | Welch |
| `latency_ms` (guardrail) | latency per request | ratio of means, delta method |
| `fallback_rate` (guardrail) | requests whose slate the policy could not fill from its own candidates, so the fallback policy filled in | ratio of means, delta method |

Only outcomes attributed to an impression of the experiment count. A tile clicked twice in one
impression is one click.

**Two-sample test (Welch).** `d = mean_t - mean_c`, `se^2 = s_t^2/n_t + s_c^2/n_c`, with the
Welch-Satterthwaite degrees of freedom. Tested against `scipy.stats.ttest_ind(equal_var=False)`.

**Ratio metrics (delta method).** A click-through rate is a ratio of two per-visitor sums, and a
visitor's impressions are not independent, so treating each impression as a coin flip understates
the variance. With per-visitor numerator `N_i` and denominator `D_i`, `R = mean(N) / mean(D)` and

`Var(R) ~ Var(N_i - R * D_i) / (n * mean(D)^2)`

which is equation 6 of Deng, Knoblich and Lu, "Applying the Delta Method in Metric Analytics",
KDD 2018 <https://arxiv.org/pdf/1803.06336>, written as the variance of a linearised per-visitor
value. In the simulated A/A test the naive per-impression test rejects 11.9% of the time at a
nominal 5%; the delta method rejects 5.2%.

**CUPED.** For a per-visitor mean `Y` and a covariate `X` measured before exposure,
`Y_cv = Y - theta * (X - mean X)` with `theta = cov(Y, X) / var(X)` estimated on both arms pooled.
The variance falls by the factor `1 - rho^2`. Deng, Xu, Kohavi and Walker, "Improving the
Sensitivity of Online Controlled Experiments by Utilizing Pre-Experiment Data", WSDM 2013,
equations 3 to 7
<https://www.exp-platform.com/Documents/2013-02-CUPED-ImprovingSensitivityOfControlledExperiments.pdf>.
The covariate must not be affected by the treatment; here it is the visitor's clicks before their
first exposure. The live analysis applies CUPED to `clicks_per_user` only. A CUPED adjustment of a
ratio metric needs the delta method as well and is **not implemented**.

### 3.3 Why there are two p-values

Each metric row carries a fixed-horizon interval and p-value (`ci_*`, `p_value`) and an always-valid
pair (`av_*`). The first is valid only if the experiment is read once, at a sample size fixed in
advance. A dashboard is opened whenever someone is curious; in the simulation, stopping at the first
"significant" look out of 100 turns a 5% false-positive rate into 38%. The always-valid reading holds
at every look.

It is the mixture sequential probability ratio test of Johari, Koomen, Pekelis and Walsh, "Peeking
at A/B Tests: Why It Matters, and What to Do About It", KDD 2017, with a normal mixing distribution
`N(0, tau^2)` over the effect (section 4.2 and equation 11; long version
<https://arxiv.org/abs/1512.04922>). Written in terms of the effect estimate `d` and the variance
`V` of that estimate:

- `log Lambda = 0.5 * log(V / (V + tau^2)) + tau^2 * d^2 / (2 * V * (V + tau^2))`
- always-valid p-value: `p_n = min(p_{n-1}, 1 / Lambda_n)` (their equation 9)
- always-valid interval: `d +/- sqrt( 2 V (V + tau^2) / tau^2 * ( log(1/alpha) + 0.5 * log((V + tau^2) / V) ) )`,
  the set of null values the test does not reject (their proposition 3.4)

With two equal streams of `n` observations and per-observation variance `sigma^2`, `V = 2 sigma^2 / n`
and the first line is the paper's equation 11 exactly (a unit test checks the identity).

What is ours rather than the paper's, each validated by simulation and not by a published proof:

- **General `V`.** The paper states the two-stream test for equal allocation and mentions unequal
  allocation only in passing. We plug in the estimated variance of the difference for whatever the
  arm sizes are (and the delta-method variance for ratio metrics). For Bernoulli data the paper's
  own plug-in version (equation 12) is approximate too.
- **Choice of `tau^2`.** `tau^2 = r * V_plan`, where `V_plan` is the variance the estimate is
  expected to have at `planned_units` and `r` solves `r = 2 log(1/alpha) + log(1 + r)` (about 8.2 at
  alpha 0.05). This makes the always-valid interval narrowest at the planned end. The paper's long
  version derives an optimal mixing variance for a different criterion; it is not implemented.
- **The printed inequality.** The KDD paper's equation 10 prints the interval with ">="; that
  contradicts its own proposition 3.4, so the "< 1/alpha" form is used. Reading the print as a typo
  is our inference.
- **The live p-value is one look.** The API does not store past looks, so it reports
  `min(1, 1 / Lambda_n)` for the current data instead of the running minimum. That is never smaller
  than the paper's p-value, so it is valid and slightly conservative.

Measured on simulated traffic (4,000 experiments, 100 looks): false-positive rate 1.85% (74 of 4,000) against the
naive 38.3%, interval coverage 98.2%. The price is power: at the planned size the sequential test
detected a real 10% lift 69% of the time against 91% for a single fixed-horizon look, and its
interval was about 1.4 times as wide. In exchange it may stop early (median 10,600 visitors per arm
of 20,000 when it rejected).

`needed_per_arm` is the fixed-horizon sample size for a 10% relative change at 80% power, from the
variance observed so far. It is there to show how far a portfolio store is from an answer.

## 4. Interleaving

Team-draft interleaving, algorithm 2 of Radlinski, Kurup and Joachims, "How Does Clickthrough Data
Reflect Retrieval Quality?", CIKM 2008
<https://www.cs.cornell.edu/people/tj/publications/radlinski_etal_08b.pdf>. In each round a coin
decides which ranker picks first; each ranker adds its best item that is not in the list yet, and
the item remembers its team. A click is credited to the team of the clicked tile. Per visitor, the
ranker with more credited clicks wins; the test is the two-sided exact binomial (sign) test on the
visitors with a winner. The preference statistic `Delta_AB` and the bootstrap interval follow
Chapelle, Joachims, Radlinski and Yue, "Large-Scale Validation and Analysis of Interleaved Search
Evaluation", ACM TOIS 2012, equation 4
<https://www.cs.cornell.edu/people/tj/publications/chapelle_etal_12a.pdf>.

Additions that are not in the paper: the list stops at the rail length `k`, and if one ranking runs
out first the rail is filled from the other with team `-`, which earns no credit. Dropping tied
visitors from the sign test is common practice; the papers do not state it (**unverified in the
text**).

In the request path (`interleaved_slate`) each policy draws its own stochastic slate through the
engine, and the two are drafted with coins from a separate random stream. The impression stores the
team of every position and both source slates with their propensities in `interleave_teams`. The
interleaved list is not a draw from either policy, so its positions are logged with `sampled: false`
and no propensity, and off-policy estimators must skip these impressions. Every visitor of an
interleaving experiment sees the interleaved list (variant `interleaved`), so there is no split to
check; the exposure count is still reported.

Interleaving answers "which ranker do visitors prefer", not "by how much does a business metric
move". In the simulation it reached 80% power with about 760 visitors where the A/B test on
click-through needed about 4,470 (5.9 times fewer). That factor depends on the world: with no
differences in engagement between visitors it was 2.3, with strong differences 8.9. The gain comes
from removing between-visitor variance, so it is large exactly when visitors differ a lot.

## 5. Position-bias randomisation

Clicks depend on where a tile is shown. Under the position-based model
`P(click on item at position k) = examination_k * relevance(item)` (Joachims, Swaminathan and
Schnabel, "Unbiased Learning-to-Rank with Biased Feedback", WSDM 2017, section 5.1,
<https://arxiv.org/pdf/1608.04468>), and a click logged at position `k` should be weighted by
`1 / examination_k` (their equation 5).

**The intervention.** On the configured rails a share `rate` of impressions is designated; one
adjacent pair `(k, k+1)` among the first `top_k` positions is drawn uniformly; a coin with
probability `swap_prob` decides whether the two items trade places. Swapping adjacent pairs is the
"RandPair" scheme of Wang, Golbandi, Bendersky, Metzler and Najork, "Position Bias Estimation for
Unbiased Learning to Rank in Personal Search", WSDM 2018, section 4.2.2
<https://static.googleusercontent.com/media/research.google.com/en//pubs/archive/46485.pdf>; the
chained estimate over adjacent pairs is restated in Agarwal et al., "Estimating Position Bias
without Intrusive Interventions", WSDM 2019, section 4.1 <https://arxiv.org/pdf/1812.05161>.
Joachims et al. 2017 swap a fixed landmark rank with rank `k` instead (their section 5.3), so the
plan's attribution of the adjacent swap to that paper is not exact. An earlier origin of the idea is
often cited; it was **not checked** here.

**The estimator** (`examination_curve`). Among the impressions designated for pair `k`, the coin is
independent of everything else, so the two items of the pair are, in expectation, the same
population at both positions. Therefore

`examination_{k+1} / examination_k = (clicks at k+1, both arms) / (clicks at k, both arms)`

with each arm's click count divided by its own number of impressions, which makes the estimate
correct for any `swap_prob`, not only a fair coin. The curve is the running product from position 1.
Intervals come from the delta method on the log scale; a pair with fewer than 5 clicks ends the
curve there. A power law `k^(-eta)` is fitted as a summary. Tested against a simulated click model
with a known curve (a power law, a non-power-law curve, an unfair coin, and interval coverage).
On 1,000,000 simulated impressions with 10% designated the largest error over 8 positions was 0.018;
the naive curve of click rates by position was off by 0.137, because better items sit higher.

**Keeping the log honest.** The swap is a separate randomised step after the slate is drawn, from
its own random stream. Each item keeps the propensity it was drawn with. The impression stores

- `position_randomized`: the impression was designated (whether or not the coin swapped);
- `context_snapshot.position_swap`: `{designated, rate, log_prob}` and, when designated,
  `{pair, swapped, n_pairs, swap_prob}`; `log_prob` is the log-probability of the swap decision,
  so `sum(log propensity) + log_prob` is the exact log-probability of what was shown;
- `drawn_position` on the two rows that traded places.

To recompute the slate's probability from the log, put the two items back (`drawn_position`) and
apply the usual formula; a test does exactly this for every logged impression. **Consumers of the
log that assume display order equals draw order must either undo the swap or drop impressions with
`swapped: true`** (about `rate * swap_prob`, 5% with the shipped settings).

The layer is off for bundles, listings and search (refused at load), for interleaved slates, when
the Lab inspector is on (the trace explains the draw as it was made) and whenever a policy was chosen
explicitly. `reco experiments position-bias` estimates the curve from the live log and saves it to
`artifacts/experiments/`; `ExaminationCurve.weights(positions, clip=20)` gives the inverse-examination
weights.

### 5.1 The same curve learned from ordinary clicks

The swap costs a little relevance on the impressions it touches. Wang et al. 2018 (the paper above,
section 4.3, read on 2026-12-26) fit the same click model to untouched impressions by
expectation-maximisation, and `reco/experiments/position_model.py` implements both of their
algorithms. With hidden variables E (examined) and R (relevant), `theta_k = P(E=1 | k)` and
`gamma = P(R=1)`:

- expectation step (their equation 1): after a click both are 1; after no click
  `P(E=1) = theta_k (1 - gamma) / (1 - theta_k gamma)` and
  `P(R=1) = (1 - theta_k) gamma / (1 - theta_k gamma)`;
- maximisation step (their equation 2): `theta_k` is the mean of `P(E=1)` over the impressions at
  position `k`;
- `em_identifiers`, the standard EM: `gamma` is one number per key (per item here), the mean of
  `P(R=1)` over that key's impressions. It runs on a table of impressions and clicks per
  (key, position), which is its sufficient statistic;
- `regression_em`, their Algorithm 1: `gamma = sigmoid(F(x))` for a feature vector `x`. Each round
  draws a binary label from `P(R=1)` for every impression and adds boosted trees to `F` on those
  labels, starting from the current `F` (LightGBM; depth 3 and shrinkage 0.2 as in the paper; 10
  trees a round, which the paper does not state).

Two choices here are not from the paper. `theta_1` is fixed at 1: only the product
`theta * gamma` is identified, and with a free scale the fit drifted along that ridge and a
relevance that should have exceeded 1 saturated. And the stopping rule (the curve moved by less
than 0.0002 for three rounds in a row, at most 100 rounds), because the paper says only "until
convergence". Convergence is slow, since the trees follow a target that moves with them: on 2.2
million rows, 3 trees a round needed about 300 rounds to come within 0.002 of the true curve and 10
trees a round about 100; stopped after 20 rounds the tail of the curve was still 0.02 too low.

**When it is right.** The model separates position from relevance only if the two are independent
given what `gamma` may depend on. The paper states the weak form: the standard EM "requires that a
document for a query appears in multiple positions", regression only that "similar feature vectors
appear in different positions". For a recommender the sharper statement is this project's reading,
checked below and not taken from the paper: one `gamma` per item is wrong whenever the ranker
personalises (it shows an item higher to the shoppers who like it more), and a `gamma` over features
is right when the features are what the slate was ordered by, since position then depends on the
item through nothing else.

**The check** (simulated; `demo_position_model`, in the Lab document). A catalog of 2,000 items;
relevance is `sigmoid(-1.5 + quality[item] + taste[shopper, item])`; the ranker knows the quality
and sees the taste with noise, and its score is their sum; 24 candidates a request, a slate of 8,
true curve `1 / position`, 200,000 impressions for each way of filling the slate, of which a tenth
are designated for the swap and left out of the three learned columns. Largest gap to the true
curve over the eight positions:

| How the slate is filled | Click rate by position | EM, one relevance per item | Regression-based EM | Swap (the designated tenth) |
|---|---|---|---|---|
| Top of the ranking, no exploration (never served) | 0.087 | 0.072 | 0.006 | 0.038 |
| The store's exploration rule (temperature 1.2, floor 0.02) | 0.065 | 0.054 | 0.005 | 0.014 |
| Uniformly shuffled | 0.004 | 0.003 | 0.006 | 0.062 |

- Per item the curve is too steep by almost as much as the raw click rates, wherever the order
  carries information; it is right only when the order is shuffled, where nothing needs
  correcting.
- With the ranker's two features the regression-based fit is within 0.006 everywhere, on nine
  times the impressions the swap gets. The swap is unbiased, but at 20,000 designated impressions
  its largest error was three to ten times larger (0.014 to 0.062; with 100,000 designated it was
  0.018, section 6).
- The condition is the features, not the exploration: with the taste column withheld the same
  regression under the store's rule is off by 0.054, like the per-item fit. With both features it
  is right even without exploration, because the other candidates of a request move an item up
  and down the list.
- The learned relevance is calibrated to within 0.012 (impressions cut into tenths by learned
  relevance; largest difference between the mean learned and the mean true relevance of a tenth).

**What this means for the store.** Every impression is logged with the pool its slate was drawn
from and each candidate's score (`impressions.candidates`), and the exploration layer orders by
nothing else, so those qualify as features. **It has not been run on the live log**: there are too
few impressions for either method. The swap stays the reference, because its answer does not
depend on having the right features; the learned model is the way to get a curve on rails where the
swap is off (bundles, listings, search), which is untested.

## 6. The demonstrations

`uv run reco experiments demo` writes `artifacts/lab/experiments.json` (164 seconds on the laptop
while a model was training, most of it the learned position model; seed 20261225, every
demonstration on its own child seed, so the document is reproducible). All of it
is simulated. Headline numbers of the shipped seed:

| Demonstration | Result |
|---|---|
| A/A, 4,000 experiments of 2,000 visitors per arm | false-positive rate: Welch 4.9%, CUPED 5.2%, delta method 5.2%, naive per-impression test 11.9% |
| Power at 2,000 per arm, +15% lift | Welch 51%, CUPED 60%, delta-method CTR 59% |
| CUPED | measured variance ratio tracks `1 - rho^2` (0.77 measured, 0.80 predicted at rho 0.45) |
| Peeking, 100 looks | naive 38.3% false positives, mixture SPRT 1.85%, one final look 5.1% |
| Interleaving against A/B | 80% power at about 760 against 4,470 visitors (5.9 times) |
| Sample-ratio alarm | false alarms 0.02% to 0.08% on a fair split; a 52/48 split is caught 69% of the time at 10,000 visitors and always at 50,000 |
| Position bias | examination curve recovered within 0.018; naive curve off by 0.137 |
| Position bias, learned without swaps | under the store's exploration rule: regression-based EM within 0.005, one relevance per item off by 0.054, click rates off by 0.065 |
| Sample size, 3.0% to 3.6% conversion | 13,911 visitors per arm |

## 7. Commands and endpoints

```bash
uv run reco experiments validate              # check configs/experiments.yaml
uv run reco experiments assign <id> --visitor <visitor id>   # or --n 100000 for the split
uv run reco experiments demo                  # the simulated Lab document
uv run reco experiments analyze <id>          # the live analysis, from the event log
uv run reco experiments position-bias         # the examination curve from live swaps
```

`GET /v1/lab/experiments` and `GET /v1/lab/experiments/{id}` are read-only (see
`docs/api-contract.md`). `GET /v1/lab/docs/experiments` serves the simulated document and appends a
section "Live experiments (real visitors, illustrative only)" built from the event log.

## 8. Limits

- **Deployment profiles.** The definitions are written for the full model set. Under a profile that
  publishes fewer models (`live`), an experiment with an arm whose policy needs a withheld model is
  dropped when the gateway loads the file, and the log says why; it does not appear in the Lab
  there. With the shipped file that is the draft MMR experiment on the home feed.

- Starting, stopping and editing an experiment is a file change and a restart. There is no admin
  API, on purpose: the Lab is public.
- One running experiment per surface; no layers, no mutual-exclusion groups.
- The database row of an experiment holds only its first surface, and not the holdout or the
  guardrails. The YAML file is the full definition.
- CUPED is applied to one per-visitor mean. Ratio metrics are not CUPED-adjusted.
- The always-valid p-value of a ratio metric rests on a normal approximation with a plugged-in
  variance; it is approximate at small samples, where the API returns nulls instead of numbers
  until both arms have at least two visitors and a positive variance.
- No correction for multiple metrics or multiple treatments. Read the primary metric; treat the
  rest as descriptive.
- Bundle and listing surfaces can run A/B experiments but not interleaving or the position swap.
- The swap assumes the position-based model. It estimates examination relative to position 1 for
  the first `top_k` positions only.
- The learned position model (5.1) assumes the same click model and, on top, that its features
  hold everything the slate was ordered by. It has been checked on one simulated world only, has
  no interval, and has not been fitted to the live log. Its curve is not used anywhere yet: no
  training or evaluation step reads it.
- Traffic: none of the live numbers mean anything at this store's scale.
