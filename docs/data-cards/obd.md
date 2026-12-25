# Data card: Open Bandit Dataset (benchmark for off-policy evaluation)

Checked on 2026-12-25 against the publisher's data page, the `st-tech/zr-obp` repository on GitHub, the arXiv
record of the paper and the files themselves. Numbers under "Measured" come from
`data/benchmarks/obd/manifest.json`, written by the loader on this machine. Only the official small sample is
used. The full dataset has not been downloaded.

## What it is and why it is here

Logged bandit feedback from ZOZOTOWN, a fashion e-commerce site: for each impression, the item shown in one
of three positions of a recommendation slot, whether it was clicked, and the probability with which the
logging policy showed that item in that position. Two policies ran side by side in the same week, a uniformly
random one and Bernoulli Thompson sampling, on three campaigns (all, men, women).

PLAN.md sections 6.3 and 9.2 use it as the one public dataset with real logged propensities. It lets the
off-policy estimators be checked on real logs in a way the store's own data cannot: estimate one policy's
click rate from the other policy's log and compare with the click rate that policy actually obtained. Item and
user features are hashed, so nothing trained here is served in the store.

## Source

| | |
|---|---|
| Data page | https://research.zozo.com/data.html |
| Full dataset | `https://research.zozo.com/data_release/open_bandit_dataset.zip`, 412,931,917 bytes by HTTP `Content-Length`. Not downloaded |
| Small sample | The `obd/` directory of https://github.com/st-tech/zr-obp (branch `master`), fetched file by file from `https://raw.githubusercontent.com/st-tech/zr-obp/master/obd/`. No login |
| Paper | Saito, Aihara, Matsutani, Narita, "Open Bandit Dataset and Pipeline: Towards Realistic and Reproducible Off-Policy Evaluation", https://arxiv.org/abs/2008.07146. The arXiv record (version 5) says it was accepted at the NeurIPS 2021 Datasets and Benchmarks track |
| Size of the full data | "about 26M rows" according to the sample's own README. Not checked here |

Licence. The repository `st-tech/zr-obp` is licensed Apache-2.0 (GitHub's licence field for the repository), and
the sample files are part of that repository. The data page showed no licence statement for the dataset
itself when it was fetched on 2026-12-25 (no occurrence of "license", "licence" or "CC BY" in the page text).
The dataset's own licence is therefore **unverified**. Consequences in this project: the files stay under
`data/` (gitignored), nothing derived from them is committed, and the paper is cited wherever results are
shown. The sample's README asks users to cite the paper.

The repository was last pushed on 2024-06-03 and is not archived (GitHub API, 2026-12-25). The `obp` Python
package that the repository publishes is not a dependency of this project; the loader reads the CSV files
directly.

## Files and schema

Twelve files, one pair per behaviour policy (`random`, `bts`) and campaign (`all`, `men`, `women`):
`<policy>/<campaign>/<campaign>.csv` and `<policy>/<campaign>/item_context.csv`.

`<campaign>.csv`, one row per item shown:

| Column in the file | Meaning | In `ObdLog` |
|---|---|---|
| (unnamed first column) | Row index | dropped |
| `timestamp` | Impression time with time zone, for example `2019-11-24 00:00:17.004101+00:00` | `timestamp`, milliseconds since the epoch, UTC |
| `item_id` | The item shown (the action), 0-based | `action` |
| `position` | 1, 2 or 3: left, centre, right | `position`, 0-based |
| `click` | 1 if clicked | `reward` |
| `propensity_score` | Probability that the logging policy showed this item in this position | `pscore` |
| `user_feature_0` to `user_feature_3` | Hashed categorical user features | `user_features`, integer codes |
| `user-item_affinity_<item>` | One column per item: number of past clicks of this user on that item | `affinity` |

`item_context.csv`, one row per item: an unnamed index, `item_id`, `item_feature_0` (numeric) and
`item_feature_1` to `item_feature_3` (hashed categorical).

Differences from the upstream README, found by reading the files:

- The README names the columns `action_prob`, `user_features` and `user_item_affinity`. The files have
  `propensity_score`, `user_feature_0..3` and `user-item_affinity_<item>`. The loader follows the files and
  fails with a clear error if a column is missing.
- The README gives the item index range of `item_context.csv` as 0-80 and 0-46 for the "all" and "women"
  campaigns. The files hold 80, 34 and 46 items (ids 0-79, 0-33, 0-45), which matches the README's ranges for
  the event files.
- Every row is one (item, position) pair. The sample has no identifier that groups the three positions of one
  impression, so slate estimators cannot be run on it; only the one-action estimators are.

## Measured on the sample

| Behaviour policy | Campaign | Rows | Items | Clicks | Click rate | Propensity range | First and last event (UTC) |
|---|---|---:|---:|---:|---:|---|---|
| random | all | 10,000 | 80 | 38 | 0.38% | 0.0125 (constant, 1/80) | 2019-11-24 to 2019-11-30 |
| random | men | 10,000 | 34 | 46 | 0.46% | 0.0294 (constant, 1/34) | 2019-11-24 to 2019-11-30 |
| random | women | 10,000 | 46 | 46 | 0.46% | 0.0217 (constant, 1/46) | 2019-11-24 to 2019-11-30 |
| bts | all | 10,000 | 80 | 42 | 0.42% | 0.000045 to 0.954 | 2019-11-24 to 2019-11-30 |
| bts | men | 10,000 | 34 | 69 | 0.69% | 0.000165 to 0.725 | 2019-11-24 to 2019-11-30 |
| bts | women | 10,000 | 46 | 46 | 0.46% | 0.000001 to 0.963 | 2019-11-24 to 2019-11-30 |

- The twelve files total 24,281,858 bytes. `download_sample()` refuses to proceed if the announced total
  exceeds 200 MB.
- Positions are close to evenly used (between 3,262 and 3,412 rows each).
- User features have 3, 5, 8 or 9, and 7 to 9 distinct values. The affinity columns are almost empty: between
  0.06% and 0.17% of their entries are non-zero.
- The Thompson policy was updated during the week: the logged propensity of one item in one position varies
  over orders of magnitude between rows. The files do not contain the policy's parameters over time.

SHA-256 of every file is in `data/benchmarks/obd/manifest.json`.

## How it is used

Code: `reco/data/benchmarks/obd.py` (loader, `download_sample`, `describe`, `write_manifest`) and
`reco/ope/obd_experiment.py` (the experiment). Commands:

```bash
uv run --no-sync python -c "from reco.data.benchmarks import obd; obd.download_sample()"
uv run --no-sync python -c "from reco.ope.cli import app; app()" obd
uv run --no-sync python -m reco.sim.report --only ope     # the Lab page, with the OBD section
```

The second line calls the typer app in `reco/ope/cli.py` directly; it becomes `reco ope obd` once that app is
mounted in `reco/cli.py`.

Per campaign the experiment estimates

1. the Thompson policy's click rate from the random log (replay, IPS, SNIPS, clipped IPS, direct method,
   doubly robust, Switch-DR, MIPS) and compares it with the click rate of the Thompson log. Because the
   policy changed during the week and its parameters are not in the files, the target is the week's average
   policy: the share of each item per position in the Thompson log;
2. the random policy's click rate from the Thompson log, with the logged propensities (IPS, SNIPS, clipped
   IPS, doubly robust), compared with the click rate of the random log;
3. policies of this project on the random log, where no ground truth exists: epsilon-greedy and softmax over
   a click-rate ranker and an epsilon-greedy linear policy, fitted on the first half of the week and evaluated
   on the second half, and Bernoulli Thompson sampling learned online by replay.

Results are written into the Lab's off-policy evaluation page (`artifacts/lab/ope.json`, section "Real logs:
Open Bandit Dataset") and are marked there as real logs, not simulated data.

## Limits

- Each log has 10,000 rows and 38 to 69 clicks. Every interval is wide; no ranking of policies should be read
  from the sample.
- In the "women" campaign the Thompson log contains a propensity of 0.000001, which gives the random policy an
  importance weight of about 21,700 and an effective sample size of 2 rows for IPS. That is the dataset
  showing why a floor on propensities matters, not a defect of the loader.
- The "truth" for the Thompson policy is its click rate on its own 10,000-row sample, which has its own
  sampling error of about 0.07 percentage points.

## Unverified

- The dataset's own licence (see above).
- The size of the full dataset once unpacked, and its row count. Only the zip's `Content-Length` was read.
- Whether the sample's rows are a random subset or a time-ordered prefix of the full data. The sample spans
  the whole week, which is consistent with a random subset but does not prove it.
