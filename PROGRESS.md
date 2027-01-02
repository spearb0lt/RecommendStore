# Build log

The task checklist lives in `PLAN.md` section 16. This file records what was actually built,
what was measured, where the build deviated from the plan, and what is still open.

## Resume here

Kept current so that a new session can continue without re-reading everything. Last update:
2027-01-02, 21:17 local. **`PICKUP.md` in the project root is the detailed handover** (work in
flight, uncommitted files, exact commands); this section is the summary.

**State at 21:17 on 2027-01-02. This paragraph comes first: where the paragraphs below disagree
with it, it and `PICKUP.md` hold (they are the history of how the state came about).**
Running: the ten-trial search of `lightgcn` on the laptop's GPU (since 21:04; log
`artifacts/logs/tune-laptop.log`, about eleven hours) and, in the third Colab GPU VM (since 20:58),
the five missing full-catalog RL cells followed by the rl stage, the text and image vectors, the
clean-clone fit of Mult-VAE and the ten-trial search of `semantic_ids`. Not running: every API
and web server, Docker Desktop (stopped since 09:47). Eight of the nine models of the same-budget
tuning are ready for adoption (`sasrec`, `hstu`, `gru4rec`, `sasrec_gbce`, `sasrec_sampled`,
`twotower`, `bpr`, `multvae`); nothing of it is in the repository's `configs/models/` yet, the
nine come in together. Open roadmap lines that are not the owner's: 974 (tuning), 1005 and 1007
(full-catalog RL, 31 of 36 cells on the laptop), 1094 (the rest of the clean-clone run, after the
adoption; `reco train refit` makes it two fits a model). `PICKUP.md` section 6 has the steps in
order.

Both Stage 11 training runs finished on 2026-12-26: the semantic-ID retriever at 08:08
(`artifacts/logs/semantic-ids.log`, exit 0) and HSTU at 08:25 (`artifacts/logs/hstu.log`, exit 0).
Both models are saved under `artifacts/models/` and serve as Lab policies (checked in a browser on
`/lab/compare` at 08:41).

HSTU is finished, written up (`docs/hstu.md`, note under Stage 11) and ticked.

Semantic IDs are finished, written up (`docs/semantic-ids.md`, note under Stage 11) and ticked.
The technical report (`docs/report.md`) has both models and is ticked. No job is running.

The owner stopped the session on 2026-12-26 at about 10:00 and started it again on 2027-01-01 at
12:14. Since then: all test suites pass on the synced environment (step 3 below), and the
Lighthouse gate was measured on a quiet machine, missed on mobile, worked on and ticked (note of
2027-01-01 at the end of Stage 12, with one caveat). **The official GRU4Rec check finished at
16:55** (not separated from this project's model; note under Stage 5, ticked). **The shuffle
test with the trained models finished at 17:48** (no model is on the sequential side; note under
Stage 1). **A fault in the R2 trainer was found at 17:46 and fixed** (SQN and SAC fits had run
without dropout; note under Stage 7); **the laptop-scale preset studies were run again by 21:38
and written up** (no conclusion changed; ticked). **The full RetailRocket benchmark runs on the
GPU since 22:03, its third start** (`artifacts/logs/rl-benchmark-full.log`; the second stopped
after four hours at an export check that this card's TF32 arithmetic tripped; fixed, and finished
fits are now kept in `artifacts/rl/jobs/`; about four hours a seed, three seeds). **Colab:** notebook 01 ran and matches the local build
(ticked). **The clean-clone pipeline finished there at 22:30** (same dataset version, 14 of 16
model rows reproduced; note at the end of Stage 12, sub-item ticked). **It exposed undefined
tie-breaking in the evaluator's top-k, fixed the same evening** (note at the end of Stage 2;
`category_affinity` scored again: 0.0006, not 0.0031). **Same-budget tuning (ten trials a neural
model) runs in the Colab VM since 22:32**; the full-catalog RL studies there (simulated data,
five cells finished) are paused since 22:47 so that the tuning has the GPU. Drive was not mounted
(no click within ten minutes), so results come back as zip downloads; `PICKUP.md` section 4 has
the commands.
**R4, the Decision Transformer, is built, measured and written up (2027-01-02, 00:52; note
under Stage 7, ticked):** the return it is asked for changes nothing in this simulator, a negative
result reported as one. **Colab since then:** the zip download works (first one at 23:33, unpacked
in `artifacts/colab/20270101-2333/`); the tuning has cores 0-3 and the RL studies cores 4-7 with two
GPU workers awake, kept so by a watchdog (`/content/gov.sh`); eight full-catalog RL cells were
finished at 00:36. SASRec had four of its ten trials done at 00:36 (about 25 minutes a trial), so the nine models need
more than this VM's 24 hours (it ends at 17:43 on 2027-01-02 at the latest): download after every
finished model. **The full-catalog ratio sweep ended at 01:51 on 2027-01-02, came to the laptop at
02:36 (`artifacts/colab/20270102-0236/`) and is written up** (last note of Stage 7; simulated
data); eleven full-catalog RL cells were finished then. **Seed 0 of the RetailRocket benchmark
ended at 02:05 and passed the export check**; seeds 1 and 2 follow, about four hours each. **The first
tuned model is back from Colab: SASRec, ten trials, ended 03:46** (test NDCG@10 0.0132 [0.0125,
0.0139] against 0.0127 [0.0121, 0.0133] with one trial; files in `artifacts/colab/20270102-0350/`,
not yet adopted: the nine tuned models come into the repository together, `PICKUP.md` has the
steps). **HSTU, ten trials, ended 08:14** (test NDCG@10 0.0128 [0.0122, 0.0135] against 0.0124
[0.0118, 0.0131] with one trial; `artifacts/colab/20270102-0820/`). GRU4Rec is being tuned since
08:14. **The full RetailRocket benchmark ended at 09:34 (exit 0), is written up and ticked** (note
at the end of Stage 7: the tuned GRU4Rec wins by a wide margin). 23 of 33 full-catalog RL cells
were done at 09:34.
**The Colab GPU VM ended without notice at 09:44 on 2027-01-02, after 16 hours** (cause unknown;
it fell in the two minutes in which Docker Desktop was started on the laptop). Lost: two of ten
GRU4Rec tuning trials, two RL cells, the VM's files. Kept on the laptop: tuned SASRec and HSTU, 21
of 36 RL cells, the ratio study, the logs to 08:19. **A second VM runs since 10:05** (same tab):
the 21 cells were put back and are read, the tuning there does `gru4rec`, `sasrec_gbce`,
`sasrec_sampled`, and the RL studies continue (13 preset cells and 2 mode cells left). **The
laptop cannot take a GPU job until it is restarted** (two tries, both ended with C: under 1.1 GB
free; cause measured, see the note), so `twotower`, `bpr`, `multvae` and `lightgcn` are queued in
the VM behind the first three. The VM's helper scripts are now in the repository
(`scripts/colab/`). Rule: no Docker Desktop on the laptop while a Colab VM holds results that are
not downloaded. Note of 2027-01-02 at the end of Stage 12.
**The laptop's memory fault is found and gone without a restart (13:15 on 2027-01-02):** the 15 GB
(20 GB by 13:15) of committed memory that belonged to no process was held by Chrome's process for
the Colab tab that had been connected since 17:35 the day before. The VM was moved to a fresh tab
(nothing in the VM was interrupted; the old tab now shows the project's GitHub page) and committed
memory fell from 31.9 to 16.5 GB. Every connected Colab tab grows like this (0.8 GB an hour), so
the VM gets a fresh page about every eight hours; steps in `notebooks/README.md`, the tool is
`scripts/local/section_census.ps1`. The laptop's GPU can be used again when the commit check of
`CLAUDE.md` allows it. At 13:03 the VM had eight of GRU4Rec's ten trials (best validation NDCG@10
0.0123) and 24 of 36 RL cells (the modes study is complete; 12 preset cells left). Second note of
2027-01-02 at the end of Stage 12.
**GRU4Rec's tuning ended at 13:30 and is on the laptop** (`artifacts/colab/20270102-1333/`: test
NDCG@10 0.0119 against 0.0112 with one trial; 25 RL cells). **The laptop tunes `bpr`, `twotower`
and `multvae` since 13:19** (`artifacts/logs/tune-laptop.log`, results in
`artifacts/tuning-stage/`; `bpr` done 14:01, `twotower` done 14:39, `multvae` running); `sasrec_gbce` is done in the VM and on the laptop (17:44, `artifacts/colab/20270102-1746/`): six of nine; the VM does `sasrec_gbce` (since 13:30), `sasrec_sampled`, `lightgcn`
and the SASRec/HSTU refit. Third note of 2027-01-02 at the end of Stage 12.
**Image-embedding neighbours are
done** (13:24 to 14:00 on the CPU; note under Stage 4, ticked). **The review text of all eight
departments is extracted (finished 18:23), validated and loaded into Postgres** (921,359 reviews
for all 48,000 items; note under Stage 1, ticked; character references in 5% of the texts were
found in the browser check and fixed, second note there). Also finished on 2027-01-01 and committed: the RecTools cross-check on real data (Stage
2), the recorded tour and the screen-reader structure test (Stage 12), and the similar-items rail
with description and photo neighbours (Stage 4, commit `9d06e84`), and a rail-fill rule for
promotions with two engine fixes for the similar rail (Stage 4, commit `91bd74f`), and the same
study for two more rails with a Lab page, "Similar rails" (Stage 4, last note). `PICKUP.md` section 6 has the
order of what comes next.

Constrained policy learning (Stage 11) is finished, written up and ticked (note under Stage 11).

The evaluation queue finished at 02:03 (`EVAL_QUEUE_DONE`): ablation, FAISS and top-K exports,
tracking sync, leaderboard, cards and gate report exited 0. **Its cold-start step failed after 77
minutes** with "bad allocation" in ONNX Runtime, at 01:56, when the disk was full and the pagefile
could not grow; nothing had been written. Two faults of the step itself came out with it and are
fixed: it scored the multi-task ranker, which is trained on simulated logs and takes hours over
the full catalog, and it kept every result in memory until the end. It now leaves out simulated
models and precomputed neighbour tables (named on the Lab page), saves after each model and has
`--resume`.

Not running: every API and every web server. Docker Desktop is running with the `core` profile
(`recommendstore-postgres-1`, `recommendstore-valkey-1`); databases `reco`, `reco_test`,
`reco_loop` and `reco_container` are readable (the last two are disposable: the recorded Stage 8
run and the container measurements). The serving image `recommendstore-api:local` is the rebuilt,
checked one (`docs/deploy.md`, section 3). The run's settings are in the gitignored
`artifacts/loop/`. No agent is running.

**What happened to Docker on 2026-12-26.** At about 01:50 two builds of the serving image grew
Docker's disk file to 43.96 GB, C: reached 0 MB free and `containerd` crashed with a bus error.
The second of those builds produced an image whose files were empty without reporting an error.
On the owner's instruction everything of the Bermudes project was then removed from Docker (8
containers, 9 images, 5 volumes including its development database, object store and localstack
data, 1 network; the project's folders on disk were not touched), the broken image and this
project's build cache were removed, and the disk file was compacted twice with DiskPart
(`attach vdisk readonly`, `compact vdisk`, after `fstrim`, `docker desktop stop` and
`wsl --shutdown`; the owner approves the Windows prompt): 43.99 GB, then 39.3 GB, then 30.0 GB.
C: had 18 GB free afterwards and 13.6 GB after two clean builds of the image (34.4 GB disk file).
Other projects' images, containers, volumes and the shared build cache were left alone. Never
press "Reset to factory defaults".

**Deleted on 2026-12-26 to free the disk, all regenerable:** `data/raw/amazon2023/5core/*.csv.gz`
(1 GB, the public 5-core rating files; `reco data` downloads them again, about 4 minutes; nothing
that runs today reads them, the processed and interim files are intact) and `apps/web/.next`
(`npm run build`). `artifacts/pack/live` was deleted too and has been rebuilt.

Machine: the GPU is free. **Free disk on C: follows the Windows pagefile, which grows with
committed memory, and Docker's disk file, which only ever grows.** A Docker image build costs 1 to
2.5 GB of C: that does not come back when the image is removed. Check `(Get-PSDrive C).Free`
before any build, and do not build with less than 5 GB free. A build that runs out of disk can
finish without an error and leave empty files; the image now checks itself while it is built. Run at most one heavy job next to
another and start one Compose profile at a time. A torch CUDA process commits about 4 GB. Never
set `CUDA_VISIBLE_DEVICES=-1` for a CPU run of torch on this machine (it crashes); pass
`--device cpu`.

**The environment is half way through a dependency change.** `pyproject.toml` and `uv.lock` have
the group `mlops`. Its new packages are installed, but the four downgrades the lock asks for are
not (pandas 3.1.2 to 2.3.3, prometheus-client, protobuf, python-dateutil), because a sync cannot
replace files a running Python holds. CI runs on the locked versions and is green there. When no
`reco` or `python` job is running:
`export TMP="$(pwd -W)/.uvtmp" TEMP="$(pwd -W)/.uvtmp"; uv sync --group train --group mlops`,
then `uv run --no-sync pytest tests/unit/test_feature_store.py` (its point-in-time test fails
locally under pandas 3, as Feast's own pin predicts) and the whole suite.

Next steps, in order:

1. Done 2026-12-26: ablation and cold-start tables in the Stage 5 note, `docs/model-cards.md`,
   README results; all 18 surfaces served by their own default on the real models
   (`reco ops measure-profile --profile local`: no fallback, p95 1 to 40 ms, 1.2 GB resident;
   1.3 GB with 19 models on 2027-01-01). The ranker's contributions were seen in the Lab
   inspector in a browser with the real ranker on 2026-12-26 at 03:06 (note under Stage 5) and
   that roadmap line is ticked.
2. Done 2026-12-26: `reco pipeline run refresh` on the real dataset (`docs/mlops.md`, section 10).
3. Done 2027-01-01: the dependency sync (`uv sync --group train --group mlops`, 2026-12-26) and
   then every test suite on the synced environment: 1,073 passed and 2 skipped without torch
   (`-m "not train"`, SQLite), 65 passed with torch (`-m train`), 113 passed and 1 skipped for the
   integration tests on Postgres (`TEST_DATABASE_URL`; the skip is the Kafka test, no broker was
   running). `tests/unit/test_feature_store.py` is among the first.
4. RL: the laptop-scale studies are finished and written up (`docs/rl.md`, "Finished on
   2026-12-26"). Left, on the GPU: the full-catalog runs, `reco rl export-presets` ("Needs the user"
   item 20 decides whether they are served) and the full RetailRocket benchmark.
5. Done 2027-01-01, 16:55: the official GRU4Rec check
   (`uv run --no-sync python -m reco train check-gru4rec --repo artifacts/external/GRU4Rec_PyTorch_Official`,
   3.6 hours; the clone is in the gitignored `artifacts/external/`). Note under Stage 5.
6. Serving image: built, checked and measured locally (`docs/deploy.md`). What is left needs the
   owner's accounts ("Needs the user" item 21).
7. Stage 11 (done: learned position-bias model, off-policy evaluation at catalog scale,
   constrained policy learning, HSTU, the semantic-ID retriever, the technical report), Stage 12,
   and the leftovers listed as "Open" under each stage (RecTools cross-check on the real data,
   deployment, the scheduled refresh job, which needs a live deployment). The
   Lighthouse gate was measured on a quiet machine and ticked on 2027-01-01.

## Needs the user

| # | Item | Why it cannot be done for you | Needed by |
|---|---|---|---|
| 1 | Accounts for the live demo (Vercel, Neon, and one API host) | Creating accounts and entering credentials is yours to do | Deployment |
| 2 | Free disk space: about 60 GB for Stage 8, and some of it now | Measured 2026-12-25 18:25: 6.8 GB free on C:; at 18:52 only 3.4 GB, because the pagefile grew from 20 GB to 23.4 GB while the Mult-VAE refit held 7.5 GB of committed memory (measured per process). At 19:20 it was 0.2 GB free with the pagefile at 26.3 GB (16 Python processes at once: training, the API and the agents' experiments); I deleted the web build cache (`apps/web/.next`, 0.74 GB, rebuilt on demand) to get to 1.2 GB and limited the agents to one process at a time. **A reboot gives the pagefile space back (about 20 GB); nothing else I am allowed to delete does.** If space runs out again the next things to go are re-downloadable project inputs: `data/raw/amazon2023/5core` (1.0 GB). The project's own files are small (`artifacts/` 0.8 GB, `data/` 1.6 GB). The space went to the Windows pagefile, which grew to 20 GB because training plus test runs hold about 31 GB of committed memory; it shrinks again after a reboot. If the disk fills, training crashes. The large things on the disk are not this project's and I did not touch them: Docker images and build cache of other projects (about 25 GB reclaimable by `docker system df`), the uv package cache (36 GB, shared with your other projects), the Hugging Face cache (19 GB), old session scratch folders under `%LOCALAPPDATA%\Temp\claude` (5.7 GB). A container of another project, `bermudes-s3`, is restarting in a loop | Now, and before Stage 8 |
| 3 | Purpose of the empty `Semantic Models` folder | Unknown; left untouched | Any time |
| 4 | Accent colour: keep cobalt `#2b5cff`? | A design choice that is yours; cobalt is in use until you say otherwise | Any time |
| 5 | Takedown contact address for the data-attribution page | It must be an address you want published; the page has a placeholder (`apps/web/src/app/data-attribution/page.tsx`) | Before the public launch |
| 6 | Dataset licence posture (PLAN 2.3 item 1) | Amazon Reviews 2023 states no licence. Working default: non-commercial research demo, nothing derived from the data in git, attribution page, takedown route | Before the public launch |
| 7 | `.wslconfig` memory limits | It is a system file in your profile and applying it restarts WSL and every container | Stage 8 |
| 8 | Branch protection on `main` | A setting on your GitHub account; I push directly to `main`, so the only rule that fits is "no force-push, no deletion" | Any time |
| 9 | Your keys file has non-assignment text from about line 26 on | It looks like a pasted code snippet. The project ignores it safely, other tools may not | Any time |
| 10 | Amazon Reviews 2018 access form | The 2018 files sit behind a Google form on the dataset page; the overlap figure (9.5%) was measured from the openly reachable files and is a lower bound | Only if `also_buy` is wanted as a complement signal |
| 11 | Licence posture for RetailRocket, REES46 and the Open Bandit Dataset | The first two are Kaggle datasets with their own terms; the loaders download nothing until you run them with your Kaggle account. The Open Bandit Dataset names no licence for the data on its page or in its repository (checked 2027-01-01; the code is Apache 2.0); the experiments here use the 10,000-row samples that ship in that repository, and the full file (413 MB) was not fetched | Stage 7 benchmarks |
| 12 | Run `notebooks/03_benchmarks.ipynb` in Colab with your Kaggle account | The full REES46 month is a Kaggle download and needs your account (item 11). The review text half of this item is done: all eight departments were streamed on the laptop on 2027-01-01 and loaded (note under Stage 1), so `02_review_text.ipynb` is only a second route now | Any time |
| 13 | LLM choices: default Anthropic model, provider order, OpenRouter model, daily budget, default mode | They decide what your keys are spent on. Current defaults are in `configs/llm.yaml`: mode `off`, 600 requests a day, free tiers first | Any time |
| 14 | Key variable names for the nine providers without a key | The names I chose are listed in `docs/llm.md`; a key under a different name will not be found | When you add a key |
| 15 | 76 catalog items have no interaction at all | They can only be reached by content models; keep them or drop them at the next data build | Any time |
| 16 | Live experiment defaults in `configs/experiments.yaml` | It ships a running A/A test on the trending rail (both arms serve the same policy, so no shopper sees a difference) and a position-bias intervention that swaps two adjacent items on 10% of rail impressions. Both are what PLAN 9.3 asks for; set `status: draft` or `enabled: false` if you do not want them on the public site | Before the public launch |
| 17 | Simulator and bandit choices | Whether the simulated world should leave out the test period; which shop the funnel rates are calibrated on (now a REES46 sample); the live policy-selection bandit's surface (now the home feed), arms (now including plain popularity, which at the 5% floor serves a weaker feed to one visit in twenty), floor and half-life, all in `configs/bandits.yaml`; set `status: off` to switch it off | Before the public launch |
| 18 | Rollout and monitoring choices | Yours to set: the promotion-gate thresholds and what counts as the champion (with `rp3beta` as champion and a 20% coverage allowance, coverage alone fails 11 of 16 models); whether a per-model gate suits merged pipelines; which surface shadows which policy (shipped: `pdp_similar` shadows `rp3beta`, which the promotion check refuses since 2027-01-01 for leaving the rail short; a canary on `home_because_viewed` is defined but off); the rail-fill allowance of a promotion (`fill.max_short_increase`, shipped as five points, a first default); the monitor thresholds in `configs/monitors.yaml` | Any time |
| 19 | Multi-task ranker: recalibrate before its probabilities are used as numbers? | The served model under-predicts cart by 27% and purchase by 29% on the simulator's test rows (ranking is unaffected). A fix is a retrain with a decaying learning rate or a recalibration step, about 20 minutes of CPU; it changes the published numbers, so it is your call. Also yours: whether a policy trained on simulated logs (`addons_multitask`) may be offered in the Lab of the public demo at all | Before the public launch |
| 20 | RL choices | The diversity floor of the constrained preset (lowered from 0.9 to 0.6 after measuring 0.48 for the unconstrained revenue preset; 0.6 was still not reached), the balanced preset's weights and the novelty weight 2.0, and whether preset models trained on simulated data are served in the store once they are trained on the full catalog. Also yours: the two exposure floors of the constrained-learning study (40% long-tail items, with the head defined as the most popular 20% of the catalog, and 65% categories new to the session). They were chosen to bind, not taken from a business; and serving such a policy would need the engine to keep one policy per session, which it does not do today. RetailRocket is CC BY-NC-SA 4.0 (see item 11) | Stage 7 full-scale runs |
| 21 | How the serving pack reaches the live host | The API container was measured under a 512 MiB limit: peak 371 MiB, no error, after the fixes of 2026-12-26 (`docs/deploy.md`); before them it was killed for memory. So a 512 MB host fits. What is yours to decide is where the pack (catalog and models, 119 MB, derived from the dataset) lives: a private image in a private registry, or a private bucket the host pulls from. A public Hugging Face repository, as the plan first named, would publish files derived from a dataset without a stated licence | Deployment |
| 22 | Experiments and bandit arms under the `live` profile | `configs/experiments.yaml` and `configs/bandits.yaml` are written for the full model set. Under the `live` profile the gateway now drops every definition that would send traffic to a policy whose models the profile withholds, and logs why. With the shipped files that removes the home-feed bandit (its arms are the full pipelines) and the draft MMR experiment; the A/A test, the position-bias swaps and the `pdp_similar` shadow stay. If you want a bandit or an experiment on the live site, it needs arms from the published models (for example `for_you_compact`, `rp3beta`, `popular`): which ones is your choice | Before the public launch |
| 23 | The rails of similar products | Settled on a full installation (2027-01-01, Stage 4 notes): the product page, the wishlist's "Cheaper alternatives" and the home page's "Because you viewed" default to `similar_blend` (interaction, description and photo neighbours). Yours to confirm or undo, one line each in `configs/policies.yaml`: (a) the home rail's switch is weak evidence (hit rates not separated, 1.9 points of fill, about 6 ms a request) and a stricter reading would keep `similar`; (b) the live profile keeps `similar` on all three (short on 56.5% of product pages) unless the description vectors (74 MB) are published to it, which the 512 MB host may not carry; (c) the blend's weights (1.0, 0.6, 0.4, 0.2) are hand-set | Any time |
| 24 | Disk held by Docker | Settled for now on 2026-12-26: on your instruction everything of Bermudes was removed from Docker and the disk file was compacted (43.99 GB to 30.0 GB; 34.4 GB after this project's image was rebuilt). What remains in it belongs to other projects (`repo-coder`, `jekyll`, `al-folio`, `icd-api`, `twiggy-pg`, 12.9 GB of shared build cache) and is yours to prune; a compaction after that needs your click on the Windows prompt again. I do not build images with less than 5 GB free | When C: runs short again |
| 26 | Publish the demo video, and choose its catalog | `npm run tour` writes `artifacts/tour/tour.mp4` (98 s, 8 MB, captions drawn in, plus `tour.vtt`); nothing is uploaded. Uploading it through GitHub's editor or to a video host is an action on your account. GitHub's documentation (read 2027-01-01) takes `.mp4`, `.mov` and `.webm` uploads up to 10 MB on a free plan and recommends H.264, which this file is; whether a video committed to the repository would play inside the README is not stated there and was not tried. The recording in the README is the made-up demo catalog. A recording of the real catalog exists locally (`artifacts/tour-real/`, 106 s, 14 MB, so above that limit as it is) and looks better, but it shows Amazon product photos and names, so publishing it goes with item 6 (licence posture) | Before the public launch |
| 27 | Listen to the store with a screen reader | The structure a reader is given is tested (`apps/web/e2e/reading.spec.ts`), but what NVDA or Narrator actually says, and whether it is pleasant to use, can only be judged by someone listening; I cannot hear. Ten minutes on the demo store: home, a product, add to cart, checkout | Before the public launch |
| 28 | ~~Restart the laptop when it suits you~~ | **Not needed any more (2027-01-02, 13:15).** The 15 GB of committed memory that belonged to no process was held by Chrome's process for the Colab tab that had been connected to a VM since 17:35 the day before (7,937 shared-memory blocks of 2 MB, eight more every minute). The VM was moved to a fresh tab and the old tab sent to the project's GitHub page (it is still open, nothing was closed): committed memory fell from 31.9 to 16.5 GB and C: went from 17.5 to 20.5 GB free. Every connected Colab tab does this, so I move the VM to a fresh page about every eight hours (`notebooks/README.md`). Nothing for you to do | Closed |
| 25 | Publish the portfolio entry | A draft page in the format of your other project pages, with CV lines, is in `docs/portfolio-entry.md`. Putting it on your site is a change to your portfolio repository: it needs a picture (`assets/img/project/recommendstore.jpg`), a category (`recommender-systems` is new there) and your reading of the text | When you want it public |
| 28 | How results leave Colab | **Answered 2027-01-01:** through Google Drive (`MyDrive/RecommendStore/`); you click Google's permission window yourself, and when it is not clicked within 10 minutes that job switches to a zip download. Still open: Drive for desktop is not installed on this laptop, so files on Drive reach it only by a browser download from Drive (which I ask about first) or if you install it. Colab showed 198.12 compute units at 18:39 (about 2.25 an hour on the T4 with high RAM; your earlier screenshot showed 724.98, so say if the lower figure is unexpected). The account accepted one GPU session at a time. **22:36 on 2027-01-01:** the GPU notebook (first Colab tab) asked for Drive; the window was not clicked within 10 minutes and the mount failed, so that VM's results will come as zip files into your Downloads folder (tuning results first, when the first models finish). If you would rather have Drive, say so and I run the mount cell again for you to click. | When the first results are on Drive |

## Decisions log

| Date | Decision | Source |
|---|---|---|
| 2026-12-25 | Multi-category store; $0 live demo; 3+ month scope; LLM layer with off / light / full modes | User |
| 2026-12-25 | Store name RecommendStore; product photos mandatory; Colab via Google AI Pro (724.98 units shown) | User |
| 2026-12-25 | Public GitHub repo, push after each stage | User |
| 2026-12-25 | Train locally on the RTX 3050 with `torch 2.14.1+cu126`; every GPU job also ships as a Colab notebook | Claude (driver 566.07 does not support the cu132 builds) |
| 2026-12-25 | Review text (26 GB raw) is extracted by a Colab notebook, not locally | Claude (20 GB free disk) |
| 2026-12-25 | The catalog and product search are served from memory (NumPy arrays and a BM25 index built at start-up); Postgres holds long item text, mutable state and the event log | Claude. Deviation from the plan's Postgres full-text search: 48,000 items fit in about 300 MB, queries take 1 to 4 ms, and the free database tier is not on the request path |
| 2026-12-25 | Exploration is Plackett-Luce on ranks with a uniform floor, not a softmax on scores | Claude. Model scores are on different scales (counts, cosines, fused ranks); a score temperature gave erratic exploration. Ranks give the same behaviour for every policy and exact per-position propensities |
| 2026-12-25 | Final offline scores use one fixed-seed sample of 50,000 users per split, the same users for every model | Claude. Full test set is 368,539 users with history; 50,000 keeps a 10-model run in minutes and the bootstrap intervals are reported. `--max-users 0` scores everyone |
| 2026-12-25 | The model that is served is the model that was scored on the test period (tune on validation, refit on train+validation, score test once, save that object) | Claude. There is no second "production" fit that was never evaluated |
| 2026-12-25 | EASE is fitted on the 16,000 most-interacted items | Claude. The dense Gram matrix for 48,000 items needs about 9 GB; the machine has 15 GB |
| 2027-01-01 | The product page's "Similar items" default is `similar_blend` (interaction, description and photo neighbours merged); the live profile keeps `similar` | Claude. `PLAN.md` 4.2 row 6 asks for this blend; measured with `reco eval similar` under a rule set before the run: short on 0% of catalog pages against 57% (56.5% after the engine fixes of the same day), hit@12 0.237 against 0.218. Weights hand-set. One line in `configs/policies.yaml` reverts it |
| 2027-01-01 | A promotion also compares how often the challenger policy and the champion policy fill the surface from their own candidates (at most five points more often short) | Claude. The model-level gate passed `rp3beta` as the successor of a policy that fills every similar rail; alone it is short on 69.3% of product pages. The allowance is a first default and the owner's to set (item 18) |
| 2027-01-01 | A similar rail whose category cannot fill it takes its pool from the department, closest first; products of the type with no interactions are added to a pool that is too small | Claude. 0.8% of products had a short or empty rail under every policy, and 0.4% of pages came back with nine to eleven products under the interaction-only policy |
| 2027-01-01 | "Cheaper alternatives" and "Because you viewed" default to `similar_blend` as well; "More like your saved items" keeps `similar`; the live profile keeps `similar` everywhere | Claude, by the rule written before the run (short less often and hit@12 not lower; `reco eval similar --surface ...`). Clear on the cheaper rail (0.299 against 0.279, fill 98.7% against 48.8%); weak on the home rail (0.0166 against 0.0153, not separated; fill 100% against 98.1%), recorded as such under item 23 |

## Measured facts

| Date | Fact |
|---|---|
| 2026-12-25 | Raw sizes for the eight departments: metadata 7.8 GB, reviews 26.0 GB, 5-core ratings 1.0 GB, 0-core ratings 4.5 GB (HTTP `Content-Length`) |
| 2026-12-25 | 5-core rating CSV columns: `user_id, parent_asin, rating, timestamp` (milliseconds) |
| 2026-12-25 | Metadata `price` is a float or null; `bought_together` is null |
| 2026-12-25 | Download speed from the dataset server: about 4.3 MB/s |

## Stage notes

Dates are when the work was verified. "Verified" means the command was run and the output read.

### Stage 0: Foundations (2026-12-25)

Built: git repository (public, `spearb0lt/RecommendStore`), licence, README, `.gitattributes`,
uv project pinned to Python 3.12, Ruff, pytest, Next.js toolchain with ESLint and TypeScript strict
mode, Compose `core` profile (Postgres 18.7 with `pg_trgm` and `unaccent`, Valkey 9), CI.

Verified: `uv run pytest -q` and `uv run ruff check .` pass locally; CI is green on `main` for
all three jobs (web lint/typecheck/build, Python lint/unit/integration, CPU-torch training tests);
`docker compose --profile core up -d` starts both services healthy.

Open: pre-commit hooks; branch protection and `.wslconfig` (both listed under "Needs the user");
accent colour confirmation.

Added later (2026-12-25): `.pre-commit-config.yaml` with three local hooks (they use the versions in
`uv.lock` and need no network): ruff check, ruff format, and `scripts/check_staged.py`, a guard
that refuses data, embedding and weight files, anything under `data/` or `artifacts/`, secrets
files, strings shaped like provider keys (the value is never printed) and any file that names the
location of a keys file. CI runs the same guard over every tracked file. Verified: 7 tests, the
hooks pass on the tree, and the git hook is installed in this clone (`uv run pre-commit install`
is needed once after cloning). Still open in Stage 0: branch protection, `.wslconfig` and the
accent colour, all three the owner's.

Added later (2027-01-01): **the lint configuration left `reco/data` unchecked.** Ruff's
`extend-exclude` named `data` to keep the git-ignored data folder out, and a bare name matches a
folder of that name anywhere, so the 18 Python files of `reco/data` were never seen by
`ruff check .` or `ruff format --check .`, locally or in CI (343 files checked before, 361 with
the folder). Found when formatting one of those files by path changed three others. The pattern
is now `./data` and `./artifacts` (tried on this machine: the root folders stay excluded with
`--no-respect-gitignore`, `reco/data` is checked). The folder had no lint finding; three files
(`amazon.py`, `store.py`, `synthetic.py`) were not in the formatter's layout and are now, with no
change of logic.

### Stage 1: Data (2026-12-25, partly open)

Built: `reco/data` streams the eight department files over HTTP, filters them and writes
`data/processed/{items,categories,users,interactions}.parquet` with `stats.json`, `split.json` and
a manifest (dataset version `41a308703b3f`). Nothing is stored raw.

Measured:

| Quantity | Value |
|---|---|
| Items | 48,000 (6,000 per department, 30% reserved for the tail) |
| Categories | 919 |
| Users (5 or more interactions) | 986,359 |
| Interactions | 9,369,167 (density 0.000198) |
| Time range | 1999-11-05 to 2023-09-04 |
| Split cut-offs | validation from 2021-03-23, test from 2022-03-01 |
| Interactions per split | train 7,491,445 / validation 938,691 / test 939,031 |
| Users active in more than one department | 788,225 (user IDs are shared across departments: confirmed) |
| Items with no training interaction | 5,941 (the cold-item slice) |
| Baskets with two or more items | 1,378,787 |
| Median interactions per user | 7 |

Added later the same day (`reco data validate | audit | overlap-2018 | reviews | bench-*`):

- **Schemas.** Pandera schemas for every table; `reco data validate` passes 171 of 171 checks on
  the processed files.
- **Audit and data card.** `docs/data-card.md` (aggregate counts only) and the Lab document
  `data_card`: nulls, duplicates, price outliers by Tukey fences on log price, timestamp
  anomalies, category depth, image availability.
- **Sequential-structure test.** Verdict "sequential": predicting the next item from the previous
  one gives HitRate@10 1.66%; from a random earlier item 0.99% (-40.0%, 95% CI -40.9% to -39.1%).
  The signal is recency, not direction. This is a transition-model version of the shuffle test;
  the version with the trained models is the note of 2027-01-01 below.
- **2018 `also_buy` overlap.** 4,580 catalog items (9.5%) get an in-catalog neighbour when matched
  by parent ID. A child-ASIN probe on one department shows this is a lower bound.
- **Benchmarks.** Loaders and data cards for RetailRocket (full build) and REES46 (only a prefix
  was read locally). The Open Bandit Dataset loader belongs to the simulator stage.
- **Notebooks.** `01_build_dataset`, `02_review_text`, `03_benchmarks`, generated from the library
  source by `scripts/build_data_notebooks.py`; a test fails if they drift from the library.

Open: the full REES46 month; the Open Bandit Dataset. (Review text: done for all departments
and loaded, note of 2027-01-01 below.) (Reconciled since: `config.BENCH` and the loaders both use
`data/benchmarks`; checked 2027-01-01. The model-based sequential test is the next note.)

**2027-01-01: the shuffle test with the trained models** (`reco eval seq-shuffle`,
`reco/eval/seqshuffle.py`; the open item of this stage). The test of Klenitskiy et al. (RecSys
2024, arXiv:2408.12008; protocol read from the paper on 2027-01-01): score a model on histories in
their true order and on the same histories with the order shuffled, and compare. Their lines: a
relative change of the accuracy metrics above -10% together with a Jaccard@10 of the two top-10
lists above 1/3 means weak sequential structure. Here: the models fitted on the training period
only (`artifacts/models_train/`), 100,000 of the 378,396 validation users with two or more
history items (fixed seed), the last 50 items shuffled (every neural model reads at most 50), five
shuffles, paired bootstrap over users. Two targets from the same ranked lists: the next item only
(the paper's target) and every item of the validation period (this project's). Ran 17:16 to 17:48
on the CPU, exit 0, `artifacts/eval/seqshuffle.json`.

| Model | Next item: HitRate@10, true -> shuffled | Change (95% CI) | Every item: HitRate@10 | Change (95% CI) | Jaccard@10 | Verdict (next / every) |
|---|---|---|---|---|---|---|
| `sasrec` | 0.0204 -> 0.0191 | -6.2% (-8.6 to -3.8) | 0.0380 -> 0.0359 | -5.4% (-7.0 to -3.7) | 0.47 | weak / weak |
| `hstu` | 0.0203 -> 0.0184 | -9.5% (-11.9 to -6.9) | 0.0382 -> 0.0354 | -7.3% (-9.3 to -5.3) | 0.45 | mixed / mixed |
| `gru4rec` | 0.0179 -> 0.0159 | -11.2% (-13.4 to -9.1) | 0.0343 -> 0.0311 | -9.3% (-11.1 to -7.6) | 0.54 | mixed / weak |
| `twotower` | 0.0155 -> 0.0146 | -5.7% (-8.0 to -3.3) | 0.0301 -> 0.0287 | -4.9% (-6.6 to -3.2) | 0.59 | weak / weak |
| `ease` | 0.0121 -> 0.0102 | -16.2% (-19.4 to -12.8) | 0.0225 -> 0.0196 | -12.9% (-15.6 to -10.5) | 0.36 | mixed / mixed |
| `rp3beta` | 0.0132 -> 0.0121 | -8.3% (-11.0 to -5.9) | 0.0240 -> 0.0222 | -7.3% (-9.1 to -5.4) | 0.55 | weak / weak |
| `itemknn` | 0.0112 -> 0.0112 | +0.1% (-0.2 to +0.4) | 0.0207 -> 0.0207 | -0.0% (-0.2 to +0.2) | 0.99 | weak / weak |

Reading. No model is on the sequential side of all three lines, on either target. Where the
verdict is "mixed" it is the NDCG@10 change that crosses -10% (`hstu` -11.7% on the next item and
-10.3% on every item, `gru4rec` -11.6% and -11.2% HitRate on the next item) or, for `ease`, both
accuracy changes, while the lists still overlap by more than a third. The largest loss is not a
sequence model's: it is EASE, whose only use of order is the tuned recency weight (0.6164 per
step); item-kNN, tuned to a weight of 0.9989, loses nothing. So on this dataset the neural
sequence models use the order of a history less than a recency-weighted linear model does, which
agrees with the transition test above (recency, not direction). Differences from the paper, also
stated in the data card: 50 items shuffled and not 128, models trained for the leaderboard and not
for this test, and the next-item target here is the first item of the validation period (ties in
the timestamp all count), not the last item of a user's sequence. 19,663 users with a single
history item are left out (nothing to shuffle). The data card and its Lab page take the result at
the next `reco data audit` (after the review job); the test has 11 unit tests
(`tests/unit/test_seqshuffle.py`), and the evaluator gained `EvalConfig.history_transform` for it.

**2027-01-01: notebook 01 run in Colab.** `notebooks/01_data_stream_filter.ipynb`, opened from the
public repository at commit `8f40d82`, runtime T4 GPU with high RAM (the notebook needs neither;
the runtime was chosen for later jobs), with two edits made in Colab so that nothing leaves the
machine: `SAVE_TO_DRIVE = False` and the zip download replaced by a print. The build cell took 6
minutes (ratings 12:14:19 UTC, catalog written 12:20:05 UTC) and the check cell printed
`matches the reference build: True {'items': 48000, 'users': 986359, 'interactions': 9369167}`,
split 2021-03-23 / 2022-03-01 with 7,491,445 / 938,691 / 939,031 interactions: the same counts as
the local build. The PLAN item is ticked. Not exercised: the Drive copy and the zip download
(both need the owner's click).

**2027-01-01: review text for all eight departments.** `reco data reviews` streamed the eight
review files from the dataset's server (26.3 GB compressed in total; nothing raw is stored, each
file is read once and filtered as it arrives) between 14:15 and 18:23 on the laptop, so notebook
02 was not needed for it. Rules as before: at most 20 reviews an item, 20 to 2,000 characters.

| Department | Reviews kept | Items with reviews | Source file |
|---|---|---|---|
| electronics | 114,822 | 6,000 | 6,474 MB |
| phones | 117,983 | 6,000 | 2,533 MB |
| home | 113,994 | 6,000 | 8,308 MB |
| beauty | 115,092 | 6,000 | 2,960 MB |
| sports | 115,406 | 6,000 | 2,635 MB |
| toys | 115,667 | 6,000 | 1,949 MB |
| games | 111,372 | 6,000 | 814 MB |
| office | 117,023 | 6,000 | 1,617 MB |

`data/processed/reviews.parquet`: 921,359 reviews, every one of the 48,000 items has at least
one, 221.8 MB, manifest `complete: true` with the byte count read for each source. The table is
validated when it is written (`reviews_schema`: unique review id built from item and rank, rating
1 to 5, timestamp range, unique item / user / time, and every item index and parent ID present in
the item table); the file's SHA-256 equals the manifest's (checked 19:33). `reco serve
load-reviews` loaded 921,359 rows for 48,000 items into Postgres, none skipped; a count by
department in the database gives the table above. `reco data validate`: 171 of 171 checks. The
PLAN item on validated tables is ticked. Not done: a product page of a department other than
games has not been opened in a browser since the load (memory on the laptop was taken by the
training jobs); the page reads the same table for every department.

**2027-01-01: character references in the review text.** The browser check that was still open
found a fault: a product page of the home department (item 12009, 20 reviews, four pages) showed
`&#34;` where the reviewer wrote a quotation mark. The source files carry HTML character
references, and `clean_text` did not decode them: 48,094 of 921,359 texts (5.2%) and 339 titles
had at least one (`&#34;` in 43,297, then `&quot;`, `&lt;`, `&amp;`). Fixed in
`reco/data/reviews.py`: `normalise_text` decodes references until the text stops changing (a
few are escaped two to four times), before the length rules. The saved parts were brought to the
new rule without a second download (`reco data reviews --reclean`, 27 seconds; recorded in the
manifest under `recleaned`): no row added or dropped, 2 texts are now under the 20-character
minimum and stay (a fresh extraction would have passed them over for the next review of the item,
so a fresh file could differ in those two items). Validated, SHA-256 equal to the manifest,
loaded again (921,359 rows), no `&#34;` or `&amp;` left in the database; the 3 remaining
matches of the pattern are text ("AT&T;"). Seen in a browser afterwards: the same page shows
the quotation marks; the Lab data card's new section "Do the trained models use the order?"
draws its chart with negative bars, zero line, intervals and legend, and both tables. Tests: 12
of 12 in `test_reviews.py` (decoding, double escapes, the re-clean path). A copy of the files
as they were is in `artifacts/backup/reviews-before-reclean` (426 MB, can be deleted).

### Stage 2: Evaluation harness and baselines (2026-12-25; cross-check 2027-01-01)

Built: `reco/eval` (metrics with bootstrap intervals, slices by history length, target popularity,
cold items and department; the tuner; the runner; the leaderboard files in `artifacts/lab/`).
Metrics are unit-tested on hand-computed examples. The evaluator calls the serving `score()`.

Protocol: full-catalog ranking, seen items excluded, no sampled negatives, 10 random-search trials
per model on 15,000 validation users, then the rule in the decisions log.

Test-period results (50,000 users, fitted on train+validation):

| Model | NDCG@10 | Recall@10 | Coverage@10 |
|---|---|---|---|
| SASRec (full softmax) | 0.0127 | 0.0207 | 0.176 |
| GRU4Rec | 0.0112 | 0.0177 | 0.100 |
| Two-tower (in-batch softmax, logQ correction, text features) | 0.0104 | 0.0170 | 0.131 |
| RP3beta | 0.0081 | 0.0130 | 0.687 |
| BPR | 0.0078 | 0.0126 | 0.141 |
| Co-purchase | 0.0076 | 0.0121 | 0.339 |
| EASE (16,000 most-interacted items) | 0.0075 | 0.0119 | 0.242 |
| Trending (time-decayed popularity) | 0.0073 | 0.0132 | 0.000 |
| ItemKNN | 0.0065 | 0.0104 | 0.695 |
| Implicit ALS | 0.0062 | 0.0102 | 0.067 |
| Category popularity | 0.0055 | 0.0085 | 0.002 |
| Text-embedding neighbours (content only) | 0.0043 | 0.0070 | 0.682 |
| Most popular | 0.0040 | 0.0059 | 0.000 |
| Category affinity (content only; scored again 2027-01-01 under the tie rule, note at the end of this stage: 0.0031, 0.0051 and 0.563 before) | 0.0006 | 0.0013 | 0.023 |
| Random | 0.0001 | 0.0002 | 1.000 |

The table is regenerated from `artifacts/eval/test/*.json`; the Lab leaderboard shows the same
rows with intervals and slices.

Findings worth keeping:

- Time-decayed popularity is level with the best personalised model on accuracy (it leads on
  validation, 0.0086 against 0.0085, and trails on test). It recommends about a dozen items to
  everyone, so coverage, not accuracy, is what separates the models here. This is stated in the
  Lab rather than hidden.
- Absolute numbers are small because the task is hard: 48,000 candidates, a strict temporal split
  and a median of 7 interactions per user.

Tracking: MLflow 3.19 is wired in (`reco/eval/tracking.py`). Every evaluation and training run
logs its parameters, metrics and result file; `reco eval sync-tracking` mirrors earlier result
files and is idempotent (11 runs recorded, 0 on the second call). Deviation: MLflow 3.19 refuses
the plain `./mlruns` file store, so the local store is SQLite (`artifacts/mlflow.db`) with
artifacts under `artifacts/mlartifacts`. Tests run with tracking off.

Deviations from "same budget for every model": ALS had 8 trials (each takes minutes), the neural
models 1 to 4 trials inside a wall-clock limit. The tuning files record the trials actually run.

**Metric cross-check against RecTools (2027-01-01, 14:12).** The metric code is checked
against a second implementation, in two steps so that RecTools never enters this project's
environment (it would bring its own pins):

1. `reco eval export-crosscheck` scores the saved `itemknn` through the evaluator's own user
   selection (`evaluation_users`, 10,000 test users, seen items excluded) and writes the top 50 of
   every user (`reco.csv`), the relevant items (`interactions.csv`, 23,201 pairs) and this
   project's values (`ours.json`) to `artifacts/eval/checks/rectools/`.
2. `uv run scripts/rectools_crosscheck.py` reads only those files, in an environment uv builds
   from the script's own header (`rectools==0.19.0`), and fails on any difference above 1e-9.

| Metric | @10, ours | @10, RecTools | Largest difference over @10, @20, @50 |
|---|---:|---:|---:|
| Recall | 0.008681291 | 0.008681291 | 1.7e-18 |
| Precision | 0.002320000 | 0.002320000 | 0 |
| NDCG | 0.005706084 | 0.005706084 | 1.7e-18 |
| MRR | 0.007864563 | 0.007864563 | 1.7e-18 |
| Hit rate | 0.021400000 | 0.021400000 | 0 |

All 15 values are equal or differ by one unit in the last place of a 64-bit float.

- **One definition differs between the libraries, as the plan warned.** RecTools' NDCG divides by
  the ideal DCG of k relevant items unless `divide_by_achievable=True` is set; this project
  divides by the ideal over min(relevant, k). With RecTools' default the same lists score 0.00256
  at 10 instead of 0.00571, and the value falls as k grows (0.00146 at 50). The comparison above
  uses `divide_by_achievable=True`. Numbers from a library on its defaults are therefore not
  comparable with this leaderboard's NDCG.
- The 0.0057 here is not the leaderboard's 0.0065 for `itemknn`: this is 10,000 users, the
  leaderboard row 50,000.
- What this checks: the metric arithmetic on real lists. It does not check the split, the user
  selection or the exclusion of seen items; both sides are given the same lists and the same
  relevant items. RecTools' own ItemKNN was not fitted.
- Unit test on a toy export (`tests/unit/test_crosscheck.py`); the RecTools step is not in CI,
  which has no second environment.

**2027-01-01: equal scores at the top-k cut (a result that depended on the machine).**

- Found by the clean-clone run in Colab (Stage 12 note of the same day): `category_affinity`
  scored test NDCG@10 0.0021 there and 0.0031 on the laptop, from the same catalog version
  (`41a308703b3f`), the same code and the same settings. Every other classical row agreed to the
  printed digits.
- Cause: `reco/eval/evaluator.py::top_k` took the k best with `np.argpartition` and then ordered
  them by score and item number. When the k-th score is shared with items left out, which of them
  `argpartition` returns is not defined; it differs with the NumPy build and the CPU. This model
  scores every item of a category the same, so thousands tie at the cut. The rule "lower item
  number first" inside the cut made it worse than arbitrary: item numbers inside a department
  follow popularity (Spearman -0.954 between number and training interactions), so a model that
  claims to ignore popularity was handed a popularity prior by the evaluator.
- Fix: `top_k` orders equal scores by `tie_keys`, a fixed key per item (SplitMix64 of the item
  number: the same on every machine, all keys distinct, unrelated to popularity), and rows with a
  tie through the cut are completed from all tied items. Checked against a full sort on random
  matrices with and without ties, and with a patched `argpartition` that returns a different valid
  set (`tests/unit/test_classical_models.py`, three tests). Cost: 0.14 s for a 512 x 48,000 batch
  without ties, 1.7 s when every score ties.
- Effect, validation period, 15,000 users, train-only models, old order against new
  (`artifacts/logs/tie-study.log`): `category_affinity` NDCG@10 0.00381 to 0.00051, recall@10
  0.00596 to 0.00099, coverage@10 0.363 to 0.021. The 17 other models compared (popular, trending,
  category_popular, copurchase, itemknn, rp3beta, ease, als, bpr, twotower, multvae, lightgcn,
  sasrec, gru4rec, sasrec_sampled, sasrec_gbce, hstu) moved by at most 0.00001 in NDCG@10 and
  0.0003 in coverage. Not compared: `ltr`, `ltr_lite`, `text_emb`, `image_emb`, `semantic_ids`.
- `category_affinity` was tuned and scored again under the rule (10 trials; the best validation
  NDCG@10 is 0.0006, every trial between 0.0005 and 0.0006, so its two settings do not matter to
  this metric): test NDCG@10 0.0006 [0.0005, 0.0008], recall@10 0.0013, coverage@10 0.023. The
  earlier row (0.0031, 0.0051, 0.563) is kept in `artifacts/backup/category_affinity-before-tie-rule`.
  The low coverage is the fixed key choosing the same tied items for everyone, not a property of
  the model; the store samples among its candidates. The test period was read a second time for
  this one model because the first reading was a measurement fault. The other rows were computed
  under the old order and stand.
- The same undefined cut was in three serving-side places, where the documented rule is "lower
  item number first" and stays so: the candidate cut of a retriever (`reco/rank/candidates.py`,
  `top_n` and `top_n_rows`), the default `similar_items`, and the neighbour tables
  (`topk_sparse`). All now go through `best_k` (`reco/models/base.py`), which collects every item
  at or above the cut before ordering. A table or a candidate list built from the same scores is
  now the same on every machine; saved models were not rebuilt (the Colab run reproduced the
  neighbour models' rows to the printed digits, so the effect on them is below that).
  `reco/eval/coldstart.py` and `reco/serving/export.py` already handled the cut.
- Full suite without the torch tests: exit 0. The notebooks that carry the evaluator were rebuilt.

### Stage 3: Storefront, API, event logging (2026-12-25, deployment open)

Built: database schema with one Alembic migration (15 tables); FastAPI gateway (session, catalog,
search, cart, wishlist, checkout, orders, recommendations, events, Lab); the serving engine
(retrievers, weighted reciprocal-rank fusion, re-rankers, exploration, fallback chain, traces);
bundles with demo pricing; 28 dataset personas; the Next.js storefront and Lab.

Verified:

- 26 integration tests pass on SQLite and on Postgres (`TEST_DATABASE_URL`); `alembic check`
  reports no drift; the catalog loads into Postgres (48,000 items, 919 categories).
- In the browser against the live API: home, department listing, search with typo correction
  ("blutooth speeker" returns Bluetooth speakers), product page, add to cart with the complement
  panel, cart with the free-shipping rail and a bundle, bundle discount applied per line, checkout
  with the demo wallet, order confirmation with a next-purchase rail, Lab overview, policies,
  leaderboard, side by side, personas.
- 49 impressions were logged during that session, each with the candidate set and scores, the
  exploration settings, the random seed and a propensity per position; outcomes (seen, click,
  add to cart, purchase, dwell) join on `request_id`.
- Engine latency is 1 to 7 ms per slate; search takes 1 to 4 ms.

Defects found by the walk-through and fixed: a popularity fallback could be presented as a
"bought together" bundle (bundles now need an item-to-item model); the Lab's policy pickers only
offered a surface's default policy; a persona button overflowed its card; a hydration warning from
browser-injected attributes on the search box.

Added on 2026-12-25 (evening), after an audit of PLAN.md section 4.1 against the code:

- Account page: "Your history" now lists what is logged for the visitor (counts by event type, the
  latest actions with the rail each came from, the latest recommendation lists and the policy that
  chose them), from the new `GET /v1/session/history`. One integration test.
- Wishlist: a second rail, "Cheaper alternatives" (surface `wishlist_cheaper`, a seventeenth
  surface): the same product type as a saved item and at least 10% below its price. Hidden when
  there is none. One unit test, one API check.
- A store icon replaces the framework's default favicon.
- End-to-end browser tests (`apps/web/e2e`, Playwright with the installed Chrome): search with a
  typo, product page, save, add to cart, cart, wishlist, checkout with the demo wallet, order,
  account history; a department listing sorted, filtered and paged; the 404 page. Each test also
  asserts that no page scrolls sideways. 6 of 6 pass (desktop and phone size). They need the API
  with a loaded catalog, so they run locally (`npm run e2e`), not in CI.
- About, Privacy and Data attribution were read through in the browser.

Deviation from section 4.1: there is no availability filter, because the dataset has no stock
information.

- Home page: "Bundle deals" (surface `home_bundles`, an eighteenth surface). The dataset has no
  list prices, so the only honest deal is the bundle discount: up to three priced bundles anchored
  on the last three products the shopper looked at, or on the six most popular products for a
  first-time visitor. The co-purchase evidence rule of the other bundle blocks applies. One unit
  test, one API test (the bundle can be added to the cart from the home page). Seen in the
  browser: Nintendo Switch with a memory card and a game at 8% off; a first-time visitor gets, for
  example, a pressure cooker with its silicone lid.
- Keyboard and motion tests (`apps/web/e2e/keyboard.spec.ts`): the skip link is the first stop and
  visible; search, results and a product page are reached with Tab and Enter; every stop on the
  way shows the focus ring; reduced motion leaves no transition or animation longer than 1 ms.
  The test found a defect, now fixed: closing the "Added to cart" sheet with Escape lost the
  keyboard focus (the button is disabled while the request runs); the sheet now hands the focus
  back to the button that opened it.
- The new bundle rail made the home page scroll sideways by 13 px (a visually hidden label inside
  a tile escaping the rail's scroll box); every scroll box is now a containing block. The browser
  tests assert no sideways scroll on each page they visit, at both sizes.

Browser tests now: 8 pass (5 at desktop size, 3 at phone size; the 2 keyboard tests do not apply
to a phone).

With this, every page of section 4.1 exists with the contents listed there, except the
availability filter (deviation above). Not verified: a screen reader pass, colour contrast
measured by a tool, a real touch device.

Open: Lighthouse and contrast gates; deployment (needs your accounts).

### Stage 4: Classical zoo and the policy pipeline (2026-12-25, partly open)

Built: co-purchase, ItemKNN, RP3beta, EASE, implicit ALS with a fold-in that matches the library's
own solver (unit-tested against `recalculate_user`), category affinity for cold items; the policy
registry (`configs/policies.yaml`) and 16 surfaces; tuned parameters in `configs/models/`.

Added later the same day:

- **Text-embedding neighbours.** 48,000 x 384 vectors from a sentence-transformers model in 98 s
  on the laptop GPU (`reco train embed-text`); served as `text_emb`, a history-pooled cosine
  retriever with a recency decay. Test NDCG@10 0.0043, coverage 0.682.
- **Exporters.** `reco serve export-topk` writes item-to-item top-K tables (served as
  `<name>_i2i`); `reco serve export-faiss` writes a flat and an HNSW index per embedding model and
  measures HNSW recall against exact search and the time per query. Unit-tested. Run on the final
  models on 2026-12-26 (48,000 items; 96 dimensions, 384 for `text_emb`):

  | Model | Exact, NumPy | Exact, FAISS flat | HNSW | HNSW recall@10 |
  |---|---|---|---|---|
  | als | 0.36 ms | 0.05 ms | 0.005 ms | 0.897 |
  | bpr | 0.31 ms | 0.05 ms | 0.007 ms | 0.979 |
  | lightgcn | 0.31 ms | 0.06 ms | 0.005 ms | 0.941 |
  | gru4rec | 0.25 ms | 0.05 ms | 0.008 ms | 0.600 |
  | sasrec | 0.38 ms | 0.08 ms | 0.012 ms | 0.583 |
  | sasrec_sampled | 0.34 ms | 0.07 ms | 0.009 ms | 0.608 |
  | sasrec_gbce | 0.37 ms | 0.07 ms | 0.017 ms | 0.968 |
  | twotower | 0.70 ms | 0.12 ms | 0.047 ms | 1.000 |
  | text_emb | 0.71 ms | 0.15 ms | 0.081 ms | 0.999 |

  Per query, measured while other jobs ran. **HNSW loses four in ten of the true top 10 for the
  softmax-trained sequence models** (GRU4Rec, SASRec full and sampled softmax) and almost nothing
  for the others. Not investigated; the usual cause with inner-product search is item vectors of
  very different lengths, which is what a softmax over items produces, and that is unverified
  here. It does not reach the store: serving scores exactly (a matrix product in NumPy), the
  indexes are an export for a larger catalog. At 48,000 items exact search costs under 1 ms, so
  there is nothing to gain from an approximate index at this size. The top-K tables: `sasrec_i2i`
  and `twotower_i2i` 26 MB each, `rp3beta_i2i` 13 MB, 100 neighbours per item.
- **Model cards.** `reco eval cards` builds one card per model (what it is, how it was tuned, its
  rows, what it is bad at, how it is served) as the Lab document `model_cards`. Checked in the
  browser.

BPR, Mult-VAE and LightGCN final rows are in the Stage 5 table below.

**Image-embedding neighbours (2027-01-01, 13:24 to 14:00).** `reco train embed-images --device cpu
--batch-size 64` with `OMP_NUM_THREADS=6`, next to the GRU4Rec check on the GPU: OpenCLIP ViT-B-32
(`laion2b_s34b_b79k`, 512 dimensions) over the main photo of every product. The photos are asked
for at 320 pixels (`_SL320_`, the size rule of `reco/data/photos.py`; the stored address is the
second try), held in memory and dropped. **47,996 of 48,000 embedded in 2,025 s** (24 photos a
second; whether the download or the CPU was the limit was not separated); the four without a
photo keep a zero vector, which scores 0 against every history. Saved as `image_emb`
(`artifacts/models/image_emb`, 98 MB), the same history-pooled cosine retriever as `text_emb`.

| | Validation | Test |
|---|---:|---:|
| NDCG@10 | 0.0032 [0.0029, 0.0035] | 0.0036 [0.0032, 0.0039] |
| Recall@10 | 0.0052 | 0.0056 |
| Coverage@10 | 0.661 | 0.638 |

- Recency decay 0.6 was the best of four values (1.0, 0.9, 0.8, 0.6: 0.0027 to 0.0030 on the
  tuning sample) and the lowest one tried, so the optimum may lie below it; `text_emb` has the
  same grid.
- **Below the text model** (0.0043 [0.0040, 0.0047]; the intervals do not overlap) and below every
  collaborative model. By history length: 0.0045 for 1 to 4 items, 0.0026 for 20 or more.
- **Cold start** (`reco eval cold-start --models image_emb --resume`): new users 0.0070 after one
  event and 0.0108 after five (`text_emb` 0.0093 and 0.0148); recall@10 among new items 0.0360
  against 0.0528 for text and 0.0030 for a random order; new items are 9.9% of its own top 50
  (they are 6.9% of the catalog), the highest share of any model.
- **Indexes** (`reco serve export-faiss --models image_emb`): exact NumPy 0.40 ms a query, FAISS
  flat 0.14 ms, HNSW 0.06 ms with recall@10 0.983.
- **Served** as the Lab policy `image_similar` ("Similar by look"). Checked through the local API
  (`/v1/lab/compare`, surface `pdp_similar`, against `text_similar`, four products): sheet sets
  for a sheet set, Bluetooth speakers for a shower speaker, globes for a plush globe; 4 ms; 1 to 3
  of 8 shared with the text list where the product type has more than eight items. Not looked at
  in a browser.
- It is in the model cards (24 models), the README table and the report (sections 4 and the
  cold-start tables). The live profile does not publish it (98 MB).

Neither ranker has the photo model among its sources.

**The similar-items rail: interaction, description and photo neighbours merged (2027-01-01,
15:01 to 15:23).** `PLAN.md` section 4.2, row 6 asks for text and image neighbours blended with
co-view weights; until now the rail's default (`similar`) merged `itemknn` and `rp3beta` only, and
item 23 of "Needs the user" recorded that it ran short of neighbours.

- **New policy `similar_blend`**: `itemknn` 1.0, `rp3beta` 0.6, `text_emb` 0.4, `image_emb` 0.2,
  merged by weighted reciprocal-rank fusion, fallback `category_popular`. The weights are set by
  hand and were not tuned.
- **New command `reco eval similar`** (`reco/eval/similar.py`, three unit tests). It goes through
  the serving engine with the product page's own request. Task: a shopper's interaction in the test
  period whose previous interaction is a different product of the same leaf type; 60,844 shoppers
  have such a pair, 20,000 are drawn (seed 0), one pair a shopper. Hit and MRR are read from the
  list the policy built before exploration samples from it. "Short" is `fallback_used`: the
  policy's own candidates did not fill the twelve places. It is also counted on 4,000 products
  drawn evenly from the catalog. Result in `artifacts/eval/similar.json`:

  | Policy | Hit@12 | Hit@3 | MRR | Short, pairs | Short, catalog |
  |---|---|---|---|---|---|
  | `similar` | 0.2183 [0.2125, 0.2251] | 0.1122 [0.1077, 0.1179] | 0.0982 [0.0947, 0.1024] | 30.6% | 57.0% |
  | `similar_blend` | 0.2367 [0.2308, 0.2428] | 0.1185 [0.1144, 0.1240] | 0.1011 [0.0979, 0.1048] | 0% | 0% |
  | `text_similar` | 0.1933 [0.1883, 0.1994] | 0.0919 [0.0883, 0.0966] | 0.0795 [0.0766, 0.0827] | 0% | 0% |
  | `image_similar` | 0.1542 [0.1503, 0.1590] | 0.0697 [0.0667, 0.0737] | 0.0616 [0.0593, 0.0644] | 0% | 0% |
  | `random` | 0.0522 [0.0494, 0.0555] | 0.0138 [0.0119, 0.0153] | 0.0140 [0.0128, 0.0153] | 0% | 0% |

- **Decision rule, written before the run:** the blend becomes the default if it is short less
  often and its hit@12 is not lower. Both hold (the hit@12 intervals do not overlap; at 3 and in
  MRR they do). Applied: `surfaces.pdp_similar: similar_blend`; the live profile sets
  `pdp_similar: similar` because it does not publish the description and photo vectors. Display
  names: `similar_blend` is "Similar items", `similar` is "Similar items (interactions only)".
- **Run twice.** The first run had no `random` row (kept as `artifacts/eval/similar.first.json`);
  the second added it and gave the same numbers for the other four.
- **Checked after the change.** `reco ops promote --surface pdp_similar`: champion
  `similar_blend`, challenger `rp3beta`, gate pass, exit 0 (coverage is still compared with
  `itemknn`, the champion's first retriever). `reco ops measure-profile --profile local`: every
  surface served by its own default, `pdp_similar` p50 7.9 ms, p95 8.7 ms (2.2 ms for `similar` on
  the home rail); 1,305.6 MB resident with 19 models (1.2 GB with 18 before `image_emb`); measured
  while the GRU4Rec check ran on the same machine.
- **Limits.** The task is a proxy (the next product of the same type also holds coincidence, and
  a review is not a page view). Four policies and one reference were read on the test period; there
  was no validation round because nothing was tuned. The demo store has no content models, so its
  rail serves the blend's two interaction sources, which the profile rule allows for a surface's
  own default.

**What counting the rails found, and a rule for promotions (2027-01-01, after 15:37, to 16:05).**
The table above is from before these changes. Three things followed from it, and the study was
run a third time after them (`artifacts/eval/similar.json`; the second run is kept as
`similar.before-wider-pool.json`): hit rates and MRR are the same to the third decimal, `similar`
is short on 30.6% of pairs and **56.5%** of catalog pages, the other rows on 0%, and no policy
returns fewer than twelve products on any of the 4,000 pages.

- **The gate would have undone the change.** `reco ops promote --surface pdp_similar` passed
  `rp3beta`, the rail's shadow, as the successor of `similar_blend`: every rule judges a model
  from its test row, and none sees that `rp3beta` alone cannot fill the rail. New: `reco/ops/fill.py`
  and `reco ops measure-fill --surface S`, which serve a surface with its champion and its
  challenger through the serving engine (2,000 requests, the same for both; products drawn evenly
  from the catalog for a surface seeded by the page, sampled shopper histories otherwise) and
  store how often each was short of a full slate. `reco ops promote`, `registry challenge` and
  `registry promote` add the rule "at most `fill.max_short_increase` (0.05, `configs/gate.yaml`)
  more often short than the champion"; unmeasured is `not checked`, and a stored count is used
  only for the policy configuration, profile and dataset version it was measured with. Measured:
  `similar_blend` 0.0%, `similar` 56.1%, `rp3beta` 69.3%. The promotion now ends with
  `rp3beta on pdp_similar: FAIL`, no edit, exit 1. Eight unit tests (`tests/unit/test_ops_fill.py`).
- **Products in a tiny category had a short or empty rail under every policy.** The first
  `measure-fill` counted 0.9% of pages short for the blend, where the study had said 0%: it also
  counts rails that come back with fewer than twelve products, and the study counted only the
  fallback. Cause: 378 products (0.79%) are in a top-level category with fewer than thirteen
  products, 102 of them alone in theirs (the source's promotional nodes: "Bluetooth Buying Guide",
  "Brands", "Back to School Tech Accessories"). The rail's pool never left that category. Fixed
  in `Engine._eligible`: a category too small to fill the rail gives way to the department, and
  `_same_type_first` orders type, then category, then department. The study's "short" now counts
  fewer-than-twelve too, and reports it separately (`fewer`).
- **Products of the type that nobody interacted with could not reach the rail.** After that fix
  `similar` and `rp3beta` still returned nine to eleven products on 0.4% of pages: types of 13 to
  18 products, enough to be the whole pool by count, of which interaction models and the category
  best-sellers reach only those with interactions. `_same_type_first` did add the rest and then
  cut the pool back to its old size. It now lets a pool smaller than the request wants grow. Two
  regression tests in `tests/unit/test_serving.py`; both fail on the engine as it was.
- **The other rails that default to `similar`**, measured the same way (2,000 sampled histories):
  home "because you viewed" short on 0.1%, wishlist "more like" 0.0%, wishlist "cheaper
  alternatives" 23.2% (0.2% for the blend). At that point nothing measured accuracy on those
  rails, so their defaults were left alone; the next note measures it and changes two of them.
- **Checked.** Full suite without torch passes; the browser suite on the demo store: 79 passed,
  3 skipped, visual baselines unchanged. Correction to the first note: "the blend always fills
  the rail" was true of the fallback flag only, and is true of the count since the two fixes.

**The two other rails, and a Lab page (2027-01-01, 16:08 to 16:36).** `reco eval similar` takes
`--surface`. Each rail is asked the way its page asks and has a pair that fits its promise:
`wishlist_cheaper` with `wishlist=[a]`, where the next product `b` is of `a`'s type and costs at
most 90% of it (30,419 shoppers have such a pair); `home_because_viewed` with `viewed=[a]`, where
`b` is the next product whatever it is (380,622 shoppers). 20,000 pairs each, one a shopper, test
period. The rule was written into the log before the run (`artifacts/logs/similar-rails.log`): the
same as for the product page.

| Rail | Policy | Hit@12 | Hit@3 | MRR | Short, pairs |
|---|---|---|---|---|---|
| Cheaper alternatives | `similar` | 0.2786 [0.2730, 0.2858] | 0.1456 [0.1409, 0.1503] | 0.1256 [0.1224, 0.1292] | 51.2% |
| | `similar_blend` | 0.2994 [0.2933, 0.3070] | 0.1514 [0.1468, 0.1567] | 0.1294 [0.1257, 0.1334] | 1.3% |
| | `text_similar` | 0.2547 [0.2480, 0.2610] | 0.1198 [0.1152, 0.1240] | 0.1041 [0.1003, 0.1073] | 1.3% |
| | `image_similar` | 0.2098 [0.2041, 0.2152] | 0.0913 [0.0871, 0.0952] | 0.0825 [0.0789, 0.0857] | 1.3% |
| | `random` | 0.0998 [0.0953, 0.1035] | 0.0310 [0.0285, 0.0332] | 0.0290 [0.0275, 0.0304] | 1.3% |
| Because you viewed | `similar` | 0.0153 [0.0137, 0.0169] | 0.0076 [0.0065, 0.0088] | 0.0064 [0.0055, 0.0073] | 1.9% |
| | `similar_blend` | 0.0166 [0.0150, 0.0184] | 0.0080 [0.0069, 0.0092] | 0.0067 [0.0059, 0.0077] | 0.0% |
| | `itemknn` | 0.0129 [0.0114, 0.0144] | 0.0067 [0.0057, 0.0079] | 0.0057 [0.0049, 0.0066] | 1.9% |
| | `rp3beta` | 0.0175 [0.0159, 0.0194] | 0.0083 [0.0073, 0.0096] | 0.0072 [0.0063, 0.0082] | 1.9% |
| | `text_similar` | 0.0138 [0.0122, 0.0155] | 0.0066 [0.0054, 0.0078] | 0.0058 [0.0049, 0.0067] | 0.0% |
| | `image_similar` | 0.0092 [0.0080, 0.0105] | 0.0043 [0.0034, 0.0053] | 0.0038 [0.0032, 0.0045] | 0.0% |
| | `random` | 0.0001 [0.0000, 0.0003] | 0.0000 | 0.0000 | 0.0% |

- **Cheaper alternatives: the blend is the default** (`surfaces.wishlist_cheaper: similar_blend`).
  Both conditions hold clearly: the hit@12 intervals do not overlap and the fill goes from 48.8% of
  requests to 98.7%. The 1.3% left are requests with fewer than twelve cheaper products of the type.
- **Because you viewed: the blend is the default by the letter of the rule, and weakly.** It is
  short less often (0.0% against 1.9%) and its hit rate is not lower, but the hit rates of
  `similar`, `similar_blend` and `rp3beta` are not separated, and `rp3beta` alone has the highest.
  The change buys 1.9 points of fill for about 6 ms a request. Reverting is one line. The rule was
  lenient ("not lower" on a point estimate); a stricter rule would have left this rail alone.
- **More like your saved items keeps `similar`:** both policies fill it on all 2,000 sampled
  requests (`reco ops measure-fill --surface wishlist_more`), so the first condition fails. It has
  no accuracy task of its own; its request has the shape of the home rail's.
- **Live profile:** `home_because_viewed`, `pdp_similar` and `wishlist_cheaper` are pinned to
  `similar` there. `reco ops measure-profile --profile live`: every surface served by its own
  default, 448.2 MB resident for the engine process with 11 models (444 MB on 2026-12-25; the
  container measurement in `docs/deploy.md` is the one that counts). `--profile local`: the three
  blended rails at p95 9.5 to 11.2 ms, 1,304.0 MB with 19 models.
- **Promotion check on the home rail** against the new champion: `rp3beta` 0.1% short,
  `similar_blend` 0.0%, rule passes, gate pass, exit 0.
- **Lab page "Similar rails"** (`/lab/docs/rails`, kind `rails`, written by `reco eval similar`
  from the stored results and the stored fill counts): one section a rail with a bar chart with
  intervals and a table, the fill counts of the promotion check, and the limits. Seen in a browser
  on the real catalog at 1440 and 390 pixels (16:32); the first version's seven-column table did
  not fit and its retriever column moved into the caption. On the demo store the page says "not
  generated yet", like the other analyses.
- **Checked.** Full suite without torch; `npm run lint`, `typecheck`, `build`, `npm test` (21);
  the browser suite on the demo store, 79 passed and 3 skipped, visual baselines unchanged on
  Windows (the Lab overview gained one link and stays inside the 1% tolerance).

### Stage 5: Neural models, ranker, re-rankers (2026-12-25, partly open)

Built:

- **Training code** (`reco/train/`, torch imported lazily; serving never imports it): SASRec with
  three losses (full softmax, sampled softmax, gBCE), GRU4Rec, two-tower with logQ correction,
  BPR, LightGCN, Mult-VAE. Every model is exported to ONNX or NumPy arrays and the exported model
  is the one that is scored. Parity between torch and the exported model is unit-tested
  (at most 1e-6 difference in the notebook self-test).
- **Two-tower** is trained and scored: test NDCG@10 0.0104, Recall@10 0.0170, the best single
  model so far.
- **Learned ranker** (`reco/rank/`): LightGBM lambdarank over the union of the retrievers'
  candidates. Leak-free by construction: retrievers fitted on the training period only
  (`artifacts/models_train/`), item statistics cut at the end of training, labels from the
  validation period; the test period uses the train+validation retrievers with statistics cut at
  the end of validation. Per-item feature contributions are shown in the Lab inspector. A test
  asserts that the engine's ranked pool equals the offline `score()`.
  Smoke run on 20,000 users with the classical retrievers only: NDCG@10 0.0144 on 3,000 held-out
  users, against 0.0095 for the best single source on the same users. Those users are disjoint
  from the fitting users but not later in time, so this number is not comparable with the
  leaderboard. The full run waits for the neural retrievers.
- **Re-rankers**: MMR, DPP, calibration, an exposure cap and business rules, each a policy in
  `configs/policies.yaml`. Checked live for three personas: MMR and DPP raise the number of
  categories and brands in the slate.
- **Cold-start evaluation** (`reco eval cold-start`): new users with 0, 1, 2, 3 and 5 interactions
  against fixed targets, and new items ranked among cold items only. Unit-tested; the full run
  waits for the neural models.
- **Whole-policy evaluation** (`reco eval ablation`): scores what the engine actually serves
  (retrievers, fusion, ranker, re-rankers, with and without exploration) on the same harness.
  Unit-tested; the full run waits for the ranker.
- **Notebooks** `04_content_embeddings` and `05_train_neural_models`: the library modules are
  written into the notebook as files, so the Colab run and the local run execute the same code.
  Both pass their self-test locally (10 s and 11 s). Not yet run in Colab.

Defect found and fixed: the brand cap of the business-rules policy was undone by the exploration
layer, which samples from the whole candidate pool. Business rules are now a filter on the pool,
so exploration can only choose among items that satisfy them (12 brands in 12 items when checked
live).

- **Sequence models, first results.** SASRec with full softmax is the best single model so far
  (test NDCG@10 0.0127, Recall@10 0.0207), then GRU4Rec (0.0112) and the two-tower (0.0104). Each
  had one trial inside a 90-minute limit, so these are lower bounds for tuned models.
- **Complement model** (`reco/models/complement.py`, `reco eval complements`). Three signals,
  other product types only: same-day PMI, whole-history PMI, and a basket-pair embedding (SVD of
  the shifted positive PMI matrix, the closed form of item2vec). Tuned on validation baskets,
  refitted on train+validation, test baskets scored once.
  Task: a shopper's last basket in the period with one item removed; the model sees the rest.
  20,000 test baskets; in 80.7% the removed item is another product type than the rest.

  | Model (complement cases, other product types only) | Hit@10 | 95% interval |
  |---|---|---|
  | Complement | 0.0232 | 0.0206 to 0.0253 |
  | RP3beta | 0.0224 | 0.0201 to 0.0244 |
  | Two-tower | 0.0224 | 0.0203 to 0.0246 |
  | Co-purchase | 0.0216 | 0.0192 to 0.0237 |
  | Trending | 0.0114 | 0.0098 to 0.0130 |
  | Most popular | 0.0063 | 0.0051 to 0.0075 |

  The complement model leads on validation and on test, but its lead over RP3beta is inside the
  interval: the two are not separated. Two findings are stated in the Lab page. Same-day baskets
  alone were not enough (the first version, without whole histories, scored 0.0208 on validation
  against 0.0237 for co-purchase); and the tuned setting puts 99% of the weight on attested pairs,
  so the embedding adds coverage (95% of carts answered against 83% for co-purchase), not accuracy.
- **Bundles.** Add-ons are distinct product types and together cost at most 1.5 times the anchor
  (`pick_addons`, shared by the store and the evaluation). "Bought together" evidence always comes
  from the co-purchase model. Measured on the same test baskets: a bundle can be offered for 94%
  of anchors and contains an item really bought in that basket in 0.85% of cases (1.18% without
  the price ceiling: the ceiling is a merchandising rule and costs hits).
- **Substitutes.** "Similar items" now puts the anchor's own product type first (surface scope
  `substitute`). Found in the browser: a console's similar rail was filled with its accessories,
  because the neighbours of an item are mostly bought with it, not instead of it.

Checked in the browser after restarting the API: the complements Lab page; a product page (bundle
of console, game and memory card; six other consoles lead the similar rail); the cart (bundle
card and "Complete your cart"); no console errors (a duplicate React key on the product page was
found and fixed).

Limits: (user, item) pairs are unique in the data, so repeat purchases cannot be seen and the
buy-it-again baseline of PLAN 7.5 cannot be measured. "Product type" is the dataset's leaf
category, which is noisy (a grip case filed under another console family counts as another type).
The external check against hand-labelled bundle sets (Sun et al.) has not been run.

**Neural models, final rows (queue finished 2026-12-25 22:17).** All eight are trained on the
laptop GPU, exported, scored once on the test period (50,000 users) by the serving
implementation, and saved for serving. Each is also a policy in `configs/policies.yaml`.

| Model | Test NDCG@10 | 95% interval | Recall@10 | Coverage@10 | Tuning trials | Training time of the chosen trial |
|---|---|---|---|---|---|---|
| SASRec, full cross-entropy | 0.0127 | 0.0121 to 0.0133 | 0.0207 | 0.176 | 1 | 43 min |
| SASRec, sampled softmax | 0.0124 | 0.0118 to 0.0130 | 0.0198 | 0.196 | 1 | 11 min |
| SASRec, gBCE | 0.0121 | 0.0115 to 0.0127 | 0.0195 | 0.131 | 1 | 36 min |
| GRU4Rec | 0.0112 | 0.0106 to 0.0118 | 0.0177 | 0.100 | 1 | 32 min |
| Two-tower | 0.0104 | 0.0098 to 0.0109 | 0.0170 | 0.131 | 4 | 4 min |
| Mult-VAE | 0.0080 | 0.0075 to 0.0085 | 0.0128 | 0.211 | 1 | 50 min |
| BPR | 0.0078 | 0.0073 to 0.0083 | 0.0126 | 0.141 | 4 | 4 min |
| LightGCN | 0.0072 | 0.0068 to 0.0077 | 0.0116 | 0.021 | 1 | 57 min |
| RP3beta (best classical, for reference) | 0.0081 | 0.0076 to 0.0086 | 0.0130 | 0.687 | 10 | seconds |

What the table supports and what it does not:

- The sequence models lead. SASRec with full cross-entropy is 57% above RP3beta on NDCG@10 and
  the intervals do not overlap.
- The three SASRec losses are **not separated**: their intervals overlap, and each had one trial.
  The sampled softmax reached 98% of the full-softmax score in a quarter of the training time,
  which is the practical finding. gBCE did not beat either here; with one trial at its default
  `t = 0.75` that is not evidence against the method.
- Mult-VAE, BPR and LightGCN do not beat RP3beta. LightGCN recommends from 2.1% of the catalog,
  the narrowest of all models: without user vectors it is a smoothed popularity-weighted
  neighbour model, and it took the longest to train. It is kept as a documented negative result.
- **The tuning budget was not equal.** Classical models had 10 trials each, the two-tower and BPR
  4, the others 1, because one trial of a sequence model takes 30 to 60 minutes on this GPU and
  each model had a 90-minute limit. The neural rows are lower bounds for tuned models, and the
  plan's "same-budget tuning for every model" stays unticked.

**Learned ranker over all fourteen retrievers, and the full pipeline as the default
(2026-12-25, 23:05).** `reco rank prepare` fitted the training-period copies the ranker's features
need; `reco rank train --threads 6` collected candidates for 120,000 validation-period users
(36% have a retrieved positive; the candidate lists hold 21.9% of the label-period interactions;
717 candidates per user on average), ran 6 tuning trials, refitted on all label users and scored
the test period once (50,000 users) through the serving `score()`.

| Model | Test NDCG@10 | 95% interval | Recall@10 | Coverage@10 | Sources |
|---|---|---|---|---|---|
| `ltr`: LambdaMART over 14 retrievers | 0.0159 | 0.0152 to 0.0166 | 0.0262 | 0.235 | rp3beta, ease, itemknn, copurchase, als, sasrec, gru4rec, twotower, multvae, bpr, lightgcn, text_emb, trending, popular |
| `ltr_lite`: LambdaMART over 7 classical retrievers, no text vectors | 0.0134 | 0.0128 to 0.0141 | 0.0216 | 0.211 | rp3beta, ease, itemknn, copurchase, als, trending, popular |
| SASRec (best single model, for reference) | 0.0127 | 0.0121 to 0.0133 | 0.0207 | 0.176 | |
| RP3beta (best classical, for reference) | 0.0081 | 0.0076 to 0.0086 | 0.0130 | 0.687 | |

- The full ranker is 25% above the best single model on NDCG@10 and the intervals do not overlap.
  The compact ranker, with no neural model at all, is level with SASRec (its interval overlaps
  SASRec's, so the two are not separated) and 66% above RP3beta, the best of its own sources.
- Top features of the full ranker by gain: recent popularity 22.7%, rank in SASRec 9.5%, score in
  SASRec 9.3%, history in the same department 7.0%, popularity 5.2%, merged retrieval score 5.1%,
  text similarity to a recent item 4.4%, days in the catalog 4.2%. Of the compact one: recent
  popularity 24.2%, history in the same department 12.5%, merged retrieval score 10.4%.
- Coverage falls from 0.687 (RP3beta) to 0.235: the ranker leans on popularity. That is the
  accuracy-for-coverage trade the re-rankers and the ablation table are there to show.

What changed in `configs/policies.yaml`:

- `for_you` is now the full pipeline (14 retrievers, `ranker: ltr`, diversity), which is the
  Stage 5 exit. `for_you_plain` (merged, no ranker), `for_you_ranked` (ranker, no re-ranking) and
  `for_you_mmr / dpp / calibrated / exposure / rules` (ranker plus one re-ranker) share its
  candidates, so the ablation table reads one stage per row. `for_you_llm` follows `for_you`.
- `for_you_lite` is the previous default (five classical retrievers, hand-set weights, no ranker)
  and the fallback of every ranked policy. `for_you_compact` is seven classical retrievers with
  `ltr_lite`. `next_item` now leads with SASRec and GRU4Rec.
- The retriever weights matter only where no ranker runs (the ranker's own merged-score feature
  is unweighted). They are set by hand from the single-model results, not tuned.
- **Deployment profiles.** `profiles.live` lists the models the live host publishes (no neural
  retriever, no text vectors, `ltr_lite`) and makes `for_you_compact` the default of the four
  surfaces that `for_you` serves locally. `RECO_PROFILE` picks the profile; a model that is not
  listed is absent for that process whatever is on the disk.

Measured against PLAN 10.5 (engine time for one slate, no HTTP, no database; resident memory of
one process after every surface was served by its default policy; `reco ops measure-profile`):

| Profile | Resident memory | Slowest surface p95 | `for_you` surfaces p95 | Models loaded |
|---|---|---|---|---|
| `local` (full pipeline) | 1,213 MB | 110 ms | 92 to 110 ms | 18 |
| `live` (compact pipeline) | 444 MB | 45 ms | 32 to 45 ms | 11 |
| budget | 450 MB | 150 ms | | |

- Both runs shared the CPU with a ranker training job and an RL job, so the latencies are upper
  bounds: `for_you` alone, on a quieter machine, measured p50 36 ms, p95 41 ms, p99 49 ms
  (`reco ops measure-policy --policy for_you`, 300 slates of 20).
- The full pipeline does not fit a 512 MB host: Mult-VAE alone is 446 MB resident once it has
  scored, the catalog is 200 MB, the text vectors 70 MB. Hence the live profile. **The 444 MB is
  the engine process, not an API process**; FastAPI and SQLAlchemy add to it, so the live budget
  is not yet shown to hold for the real server. That measurement is step 3 of "Resume here".
- Two engine changes came out of this. A learned ranker now runs only when every retriever it
  was trained on is loaded (and its text vectors, if it was trained with them); with one missing
  the policy serves its merged order and says so in its notes, because the ranker would otherwise
  score inputs it never saw in training. And the item vectors (70 MB) are loaded only for a
  policy whose re-rankers compare items (MMR, DPP), not on every request.
- A policy's configuration hash now includes the re-ranker settings (`params`); before, two
  policies that differed only in, say, the MMR weight had the same hash. Hashes of all policies
  change once, so the `policies` table gets one new row per policy at the next API start.

Tests added: the ranker is skipped when a source is missing (pool equals the unranked policy's);
profiles override defaults and are all validated; a profile's model list hides saved artifacts;
item vectors are read only for MMR and DPP; `measure-profile` serves every surface with its
default.

**Ablation with the ranker, recomputed 2026-12-26** (`reco eval ablation`, 10,000 test
users, dataset `41a308703b3f`, full-catalog ranking, 95% bootstrap intervals; what the
engine serves, stage by stage):

| Row | Policy | NDCG@10 | Interval | Recall@10 | Diversity@10 | Coverage@10 |
|---|---|---|---|---|---|---|
| Best classical retriever | `rp3beta` | 0.0068 | 0.0058 to 0.0080 | 0.0105 | 0.68 | 0.411 |
| Best neural retriever | `twotower` | 0.0091 | 0.0081 to 0.0104 | 0.0152 | 0.58 | 0.083 |
| Merged retrievers | `for_you_plain` | 0.0092 | 0.0081 to 0.0103 | 0.0156 | 0.62 | 0.083 |
| + learned ranker | `for_you_ranked` | 0.0140 | 0.0126 to 0.0154 | 0.0238 | 0.69 | 0.132 |
| + diversity (served default) | `for_you` | 0.0129 | 0.0115 to 0.0142 | 0.0213 | 0.80 | 0.117 |
| as shown, with exploration (sampled slate) | `for_you` | 0.0129 | 0.0115 to 0.0143 | 0.0213 | 0.80 | 0.119 |
| Ranker + MMR | `for_you_mmr` | 0.0138 | 0.0123 to 0.0152 | 0.0231 | 0.72 | 0.128 |
| Ranker + DPP | `for_you_dpp` | 0.0134 | 0.0120 to 0.0148 | 0.0223 | 0.77 | 0.121 |
| Ranker + calibration | `for_you_calibrated` | 0.0129 | 0.0113 to 0.0143 | 0.0223 | 0.66 | 0.166 |
| Ranker + exposure cap | `for_you_exposure` | 0.0135 | 0.0120 to 0.0150 | 0.0225 | 0.71 | 0.167 |
| Ranker + brand rule | `for_you_rules` | 0.0123 | 0.0109 to 0.0135 | 0.0202 | 0.71 | 0.121 |
| Compact pipeline (live profile) | `for_you_compact` | 0.0118 | 0.0103 to 0.0131 | 0.0188 | 0.84 | 0.108 |
| Classical hybrid, no ranker | `for_you_lite` | 0.0068 | 0.0059 to 0.0079 | 0.0106 | 0.74 | 0.171 |

Read: merging the retrievers adds nothing measurable over the best single one (0.0092 against
0.0091, intervals overlap); the learned ranker is the step that pays (0.0140, its interval lies
above the merged one's); every re-ranker gives some of that back for what it is there for
(diversity 0.69 to 0.80 for the served default, coverage 0.13 to 0.17 for calibration and the
exposure cap). The point estimates of the brand rule (0.0123) and the compact pipeline (0.0118)
fall below the ranker's interval, but every re-ranked row's own interval overlaps the ranker's, so
with 10,000 users and unpaired intervals no re-ranker's cost is separated from zero. Exploration as served costs nothing measurable (0.0129 both ways). The compact
pipeline of the live profile keeps 0.0118, 84% of the ranked policy, with classical retrievers
only.

**Cold start with the final models, 2026-12-26** (`reco eval cold-start`; 7,540 users who
first appear in the test period and have more than five events in it; 3,298 items with no
interaction before it, ranked among themselves for 20,000 existing users who picked one;
random order gives recall@10 of 0.0030 and recall@50 of 0.0152):

| Model | Family | NDCG@10 after 1 event | 2 | 3 | 5 | New items: recall@10 | recall@50 |
|---|---|---:|---:|---:|---:|---:|---:|
| `ltr` | ranker | 0.0204 | 0.0260 | 0.0293 | 0.0401 | 0.0672 | 0.0805 |
| `copurchase` | item-item | 0.0108 | 0.0166 | 0.0215 | 0.0337 | 0.0028 | 0.0112 |
| `rp3beta` | item-item | 0.0121 | 0.0163 | 0.0213 | 0.0327 | 0.0028 | 0.0112 |
| `itemknn` | item-item | 0.0096 | 0.0146 | 0.0206 | 0.0322 | 0.0028 | 0.0112 |
| `ltr_lite` | ranker | 0.0174 | 0.0206 | 0.0245 | 0.0320 | 0.0028 | 0.0112 |
| `twotower` | two-tower | 0.0147 | 0.0185 | 0.0228 | 0.0310 | 0.0776 | 0.1570 |
| `sasrec` | sequential | 0.0164 | 0.0213 | 0.0239 | 0.0309 | 0.0021 | 0.0125 |
| `sasrec_sampled` | sequential | 0.0159 | 0.0197 | 0.0232 | 0.0299 | 0.0019 | 0.0124 |
| `gru4rec` | sequential | 0.0156 | 0.0204 | 0.0238 | 0.0296 | 0.0033 | 0.0159 |
| `sasrec_gbce` | sequential | 0.0159 | 0.0196 | 0.0230 | 0.0289 | 0.0042 | 0.0171 |
| `multvae` | latent | 0.0141 | 0.0167 | 0.0207 | 0.0284 | 0.0028 | 0.0148 |
| `ease` | item-item | 0.0076 | 0.0129 | 0.0175 | 0.0272 | 0.0028 | 0.0112 |
| `bpr` | latent | 0.0116 | 0.0169 | 0.0202 | 0.0262 | 0.0013 | 0.0109 |
| `als` | latent | 0.0123 | 0.0143 | 0.0160 | 0.0210 | 0.0028 | 0.0112 |
| `lightgcn` | graph | 0.0142 | 0.0145 | 0.0149 | 0.0162 | 0.0049 | 0.0204 |
| `complement` | item-item | 0.0058 | 0.0089 | 0.0110 | 0.0154 | 0.0028 | 0.0112 |
| `text_emb` | content | 0.0093 | 0.0105 | 0.0109 | 0.0148 | 0.0528 | 0.1146 |
| `category_popular` | baseline | 0.0092 | 0.0094 | 0.0095 | 0.0101 | 0.0028 | 0.0112 |
| `trending` | baseline | 0.0073 | 0.0073 | 0.0073 | 0.0073 | 0.0028 | 0.0112 |
| `category_affinity` | content | 0.0023 | 0.0034 | 0.0042 | 0.0044 | 0.0183 | 0.0676 |
| `popular` | baseline | 0.0043 | 0.0043 | 0.0043 | 0.0043 | 0.0028 | 0.0112 |
| `random` | baseline | 0.0003 | 0.0002 | 0.0001 | 0.0001 | 0.0024 | 0.0147 |

Added later the same day (Stage 11 notes): rows for `hstu` and `semantic_ids`, and for every model
the share of its own top 50 that is new items. The figures above did not change when all models
were scored again; the current table is the Lab's cold-start page (`artifacts/lab/cold_start.json`).

Read:

- **New shoppers.** The ranked pipeline is best at every length, 0.0204 after one event and 0.0401
  after five. Among single models the order turns over with the length of the history: after one
  event the sequence models lead (SASRec 0.0164, GRU4Rec 0.0156, against 0.0096 to 0.0121 for the
  item-to-item models); after five the item-to-item models are ahead (co-purchase 0.0337, RP3beta
  0.0327, ItemKNN 0.0322, against 0.0289 to 0.0310). With nothing seen, only the two lists that
  need no history have a value (trending 0.0073, popular 0.0043); the store falls back to trending.
- **New items.** Four models find them: the two-tower model (0.078, 26 times random; its item
  tower reads the product text), the ranker that has it among its sources (0.067), text
  neighbours (0.053) and category affinity (0.018). Every model that knows an item only by its
  interactions sits at the random level, as it must. `ltr_lite`, the live profile's ranker, is one
  of them: under the live profile the only recommendation rail that reaches a brand-new item is
  "New and noteworthy" (category affinity); listings and search show new items as any others.
- Left out by rule and named on the Lab page: the multi-task ranker (trained on simulated logs)
  and the three precomputed neighbour tables. The first run of this step scored the multi-task
  ranker over the whole catalog for 49 minutes and then died with everything unsaved.

**The inspector with the real ranker, in a browser (2026-12-26, 03:06).** API under the local
profile on the real catalog, web dev server, Lab mode and the inspector on, shopping as the first
dataset persona. The home rail "Picked for you" reads "Ranked by Ranker + calibration · v1". The
"why?" panel of its first tile (a 512 GB memory card) shows every stage with the item's own
numbers: retrieval `sasrec` 6.090 at rank 88, weighted RRF rank 421 ("candidate order before the
ranker"), `ltr` 0.679 at rank 31, calibration to rank 2, exploration (Plackett-Luce with the
uniform floor) propensity 0.241 at position 1 ("would be #2 without exploration; pool of 60"), and
under "Top feature contributions": recent popularity +0.922, popularity +0.280, history in the
same department +0.155, score in `sasrec` +0.105, days in the catalog +0.094, history in the same
sub-category +0.086. No console errors. This was the check the ranker's roadmap item waited for;
it is ticked. The first request for the rail took 996 ms because the models load on first use
under the local profile (the live profile preloads).

**GRU4Rec checked against the official implementation (2027-01-01, 13:16 to 16:55 on the GPU).**
`reco train check-gru4rec` trained the official code (`hidasib/GRU4Rec_PyTorch_Official`, cloned
into the git-ignored `artifacts/external/`, nothing of it copied) on this dataset, one session per
user history, and scored it with this project's evaluator on the same 50,000 users as the served
`gru4rec`, items already bought excluded. Two of the official parameter files were trained on the
training period and scored on validation; the better one was refitted on training + validation
and scored once on the test period (`artifacts/eval/checks/gru4rec_official.json`).

| | Validation NDCG@10 | Test NDCG@10 | Test Recall@10 | Test coverage@10 | Training |
|---|---:|---:|---:|---:|---|
| Official, `retailrocket_bprmax_shared_best` (BPR-max, 224 units, 10 epochs) | 0.0107 | 0.0102 [0.0097, 0.0109] | 0.0161 [0.0152, 0.0172] | 0.1995 | 5,210 s, refit 6,183 s |
| Official, `rees46_xe_shared_best` (cross-entropy, 512 units, 10 epochs) | 0.0097 | not scored | | | 1,495 s |
| This project's `gru4rec` (full cross-entropy, 192 units, 4 epochs) | 0.0114 | 0.0112 [0.0106, 0.0118] | 0.0177 [0.0168, 0.0186] | 0.0995 | |

Reading: the two are not separated. This project's model is 9% higher in NDCG@10 and the
intervals overlap (0.0106 to 0.0118 against 0.0097 to 0.0109); the official one recommends twice
as much of the catalog (coverage 0.20 against 0.10). So the `gru4rec` row of the leaderboard is
not an artefact of a weak reimplementation: the official code with its published settings lands
in the same place on this data. What the check does not say: the official parameter files were
tuned on RetailRocket and REES46 (200 Optuna runs a dataset, by the repository's README), and
the official tuning script (`paropt.py`) was not run on this data, so a tuned official GRU4Rec
could be better than both rows.
This project's model had one tuning trial. The comparison is in the model card
(`docs/model-cards.md`, `gru4rec`, and the Lab page), and the roadmap item is ticked.

Open: equal tuning budgets for the neural models (Colab, notebook 05).

### Stage 6: Simulator, off-policy evaluation, bandits (2026-12-25, partly open)

Everything in this stage is measured on simulated shoppers unless it says otherwise, and is
labelled so in code and in the Lab.

Built:

- **Simulator** (`reco/sim/`). Item factors, quality, prices and categories are fitted from the
  real data; 60,000 real histories become shoppers. Assumed, and listed as assumptions in the Lab
  document: how attention falls with position (position-based, cascade and single-choice
  variants), price sensitivity, patience, boredom with repeated categories. Nine variants serve
  as misspecification checks. About 41,000 requests per second. Events are written in the
  production schema with `is_simulated = true`.
- **Off-policy estimators** (`reco/ope/`): replay, IPS, clipped IPS, SNIPS, direct method, doubly
  robust, Switch-DR, MIPS, slate IPS, independent IPS, position-based IPS, reward-interaction IPS,
  Cascade-DR. Each is tested against exact truth in the simulator: unbiased where theory says so,
  biased where theory says so, and the 95% interval covers the truth in 90 to 99% of 300 logs.
- **Bandits** (`reco/bandits/`): B1 item arms, B2 and B3 linear contextual, B4 policy selection
  (with a discounted variant for regime change), B5 bundle discount level.
- **Open Bandit Dataset** (real data): loader, data card, and the replay experiment on the public
  10,000-row sample of each campaign.
- `reco sim`, `reco ope`, `reco bandits` commands; Lab documents `simulator`, `ope`, `bandits`.
- **Simulator playground** (`/lab/simulator`, `reco/sim/playground.py`,
  `POST /v1/lab/simulator/run`). Pick up to four policies (three built-in baselines and every
  retriever model the store serves), a behaviour variant, a request count and a seed. All
  policies see the same shoppers, pools and random numbers. The page draws cumulative expected
  clicks and cumulative regret against a ranking by the simulator's true attraction (a reference
  no real policy can reach), and a table with intervals. The world is loaded from the cached file;
  a request never fits one. One run at a time (429 otherwise).

Measured (simulated; from the Lab documents):

- Slates of 5 from pools of 20, true value 0.2969, uncorrected log mean 0.2054. Independent and
  position-based IPS recover it (0.2973, RMSE 0.0032); whole-slate IPS is unbiased but noisy
  (RMSE 0.0174); the direct method's interval covers the truth 7% of the time.
- When the assumption breaks the estimators fail as expected: under single-choice behaviour the
  position-based estimators are off by about +9%; without common support whole-slate IPS is off
  by -96%.
- **Under the store's own exploration settings (12 items from a pool of 60) the effective sample
  size of whole-slate IPS is 1 in 20,000.** Comparing two different rankers from serving logs by
  whole-slate weighting is not possible. Decision: rankers are compared with the position-marginal
  estimators (stating their independence assumption), with interleaving, and by randomising
  between whole policies (bandit B4), never by whole-slate weights.
- Policy-selection bandit, 6 arms, 30,000 requests: Thompson sampling regret 220, Exp3 258, an
  even split 576; 74% of traffic reaches the best arm (ceiling 75% with the 5% floor).
- Open Bandit Dataset (real): 38 to 69 clicks per sample log. IPS and DR intervals cover the
  realised value in all three campaigns. Too few clicks to rank policies; said so in the Lab.

Verified: 96 unit tests pass (run again after the hand-over), lint clean, the core modules import
neither torch nor gymnasium.

Deviations and limits:

- The simulator samples slates with a vectorised copy of the exploration sampler, because the
  sampler handles one request at a time. A test holds the copy equal to the sampler to 1e-12.
- The world is fitted on all periods (as PLAN 8.4 says), and the ALS policy is a factor model like
  the simulator itself, so its simulated value flatters it.
- The funnel rates come from the REES46 prefix read locally (another shop); the bundle demand curve
  in B5 is invented, so its dollar figures say nothing about real shoppers.
- The full Open Bandit Dataset (413 MB by `Content-Length`) was not downloaded. Its licence is not
  stated: checked again on 2027-01-01 on the data page (`research.zozo.com/data.html`), the
  repository README (`st-tech/zr-obp`) and `obd/README.md`; all three ask for a citation and
  give contacts, and the only licence named is Apache 2.0 for the repository. The paper was not
  read for this. Whether to fetch the full file is with the owner ("Needs the user", item 11).

Checked in the browser: the three Lab documents (charts, tables, "Simulated data" badges, no
console errors) and a playground run (popular, category, EASE, RP3beta; 3,000 requests; base
variant). In that run the category baseline earned 0.374 expected clicks per slate of 5, RP3beta
0.293, EASE 0.292, popular 0.215, the reference 0.488. The category baseline beats the two
item-item models here, the reverse of the order on real held-out data (Stage 2 and Stage 4).
The cause has not been investigated; the simulator's assumed taste model is the likely one, so
this says something about the simulator and nothing about the models.

**The policy-selection bandit is live** (`configs/bandits.yaml`, `reco/bandits/config.py`,
`apps/api/recoapi/services/bandit.py`). The shipped selector owns the home feed with five arms
(hybrid, hybrid + MMR, hybrid + calibration, RP3beta alone, most popular as the weak arm),
Thompson sampling, a 5% floor per arm, a half-life of 2,000 observations, and a click on the rail
within 30 minutes as the reward. Precedence on a surface: an explicit Lab choice, then a running
experiment, then the bandit, then the default; crawlers and internal requests get no draw. The
arm and the probability it was drawn with go into the impression. There is no separate job: a
serving process counts the impressions whose window has closed at most every 30 seconds, in its
own transaction with the arm rows locked, so nothing is counted twice. The shipped A/A test moved
from the home feed to the trending rail to make room.

Verified: 16 unit and 7 integration tests (the draw and its logged probability; rewards counted
once and moving the probabilities to 95% / 5% when only one arm is ever clicked; the attribution
window; forgetting; precedence; a failed settlement does not fail the request; the live Lab
section), also against the local Postgres. On the running API fourteen requests with a browser
user agent were served by all five arms, the draws and propensities are in `events_impression`,
and `bandit_state` holds five rows. Those fourteen requests were mine, not visitors', and will be
counted as unclicked impressions in the local database.

Limits: the state is learned per request, not per visitor, so one visitor can see different
policies on two visits; with several serving processes each re-reads the state every 30 seconds,
so a new observation reaches the others with that delay; the reward of an impression is fixed
when its window closes, a later purchase is not added. Whether the home feed, these arms, the
floor and the half-life are the right choices is listed under "Needs the user".

**Multi-task ranker (model 19), added later the same day.** One network for click, cart and
purchase: embeddings and standardised dense features, two DCN-V2 cross layers, an MMoE bottom with
four experts, one tower per stage, ESMM-style chain so every head is a probability per impression.
Training in `reco/train/multitask.py` (torch), everything else torch-free in
`reco/rank/multitask*.py`; settings in `configs/models/multitask.yaml` (fixed defaults, not tuned);
`reco rank multitask prepare / train / report / score / publish`; notebook
`07_multitask_ranker.ipynb`; Lab page `/lab/docs/multitask`; full write-up with every table in
`docs/multitask-ranker.md`.

Measured (one run, laptop CPU with 2 threads, intervals from 300 cluster bootstrap resamples):

| Table | Stage | Multi-task AUC [95%] | Best baseline AUC | Log loss against the multi-task model |
|---|---|---|---|---|
| REES46 electronics, real, 63,564 test rows | cart | 0.7953 [0.7874, 0.8030] | 0.7968 (one MLP per stage) | LightGBM, no-cross and per-stage MLP better |
| REES46 electronics, real | purchase | 0.7953 [0.7869, 0.8048] | 0.7965 (conventional chain) | chain and no-cross better |
| Store, SIMULATED, 100,000 test rows | click | 0.7722 [0.7664, 0.7795] | 0.7735 (no cross layers) | every baseline better |
| Store, SIMULATED | cart | 0.8503 [0.8342, 0.8684] | 0.8491 (one expert) | no-cross, one expert, chain better |
| Store, SIMULATED | purchase | 0.8647 [0.8469, 0.8851] | 0.8652 (no cross layers) | no-cross better |

Honest reading: the architecture does not pay off on these tables. All AUC intervals overlap, and
on log loss the simpler variants are equal or better; across three seeds the cross layers cost a
little on the simulated table, consistently. The served model is miscalibrated on the simulated
test rows (mean prediction 0.88, 0.73 and 0.71 of the observed click, cart and purchase rates):
early stopping picked a well-calibrated epoch and the refit on train plus validation, which repeats
the epoch count and not the choice, landed elsewhere. Ranking is unaffected. ONNX against PyTorch:
largest difference 6.6e-07 and 1.3e-07. I checked the document's tables against
`artifacts/multitask/*/results.json`; they agree.

In the store: `reco rank multitask publish` puts the simulated model behind the engine's ranker
interface (`reco/rank/multitask_ranker.py`, class `MultiTaskRanker`, loaded by class name like the
LightGBM ranker). One policy uses it, `addons_multitask` ("Add-ons by purchase probability"):
complement candidates (40 + 40 + 20) re-ordered by the purchase head, `trained_on: simulated`, not
the default of any surface, selectable in the Lab. The inspector shows an occlusion measure for it
(change in log-odds when a feature is replaced by its mean over the items shown), not additive
contributions. Measured: 600 candidates ranked in 1.6 ms, 5 ms per request through the API; on the
running API a compare of `complements` against `addons_multitask` for a games console returned
screen protectors, games, a memory card and grips, with `simulated_training_data: true`.

Verified: 17 serving-side and 13 training tests of the model, 5 + 1 tests of the ranker adapter
(order by the objective stage, history padding to the simulated world's 20 items, the occlusion
explanation's signs on a known function, `score` equal to `rank`, the engine serving a policy with
it and falling back to retrieval order without the artifact, round trip through a real ONNX file);
the Lab page and the policy card read in the browser.

Deviations and limits: REES46 is the electronics file, not the multi-category month (not on this
machine; the notebook runs the same code on it). REES46 has no impressions, so its funnel has no
click stage. Nothing was tuned. The MMoE formula was read in a secondary source from the same group
(Zhao et al., RecSys 2019); the KDD 2018 paper could not be downloaded, so it is marked unverified
in the document. The plan's "price ceiling" for add-ons is the surface's existing eligibility rule,
not a new one. Found on the way: a CPU-only torch process started with `CUDA_VISIBLE_DEVICES=-1`
dies with an access violation on this machine (two agents measured it independently: 7 of 7 and 28
of 28 runs); keep the variable unset and pass `--device cpu`.

Open: recalibration (item 19 under "Needs the user"); the multi-category month on Colab.

### Stage 7: Reinforcement learning and reward presets (2026-12-25, partly open)

**Everything here is SIMULATED** and at laptop scale: the fitted world cut to its 3,000 most
popular items (of 48,000), three seeds, 95% t-intervals over seeds, CPU only (the GPU was busy with
the neural queue). The write-up, with every table and a section "What RL did and did not buy us",
is `docs/rl.md`; the Lab pages are `/lab/docs/rl` and `/lab/docs/presets`, both with the
"Simulated data" badge.

Built (`reco/rl/`, only `sqn.py` and `sqn_job.py` import torch): R1 off-policy policy gradient
(IPS, self-normalised, doubly robust, Top-K correction) in NumPy; the six reward presets; R2 a GRU
or SASRec encoder with a Q-head under the supervised, SQN and SAC losses, with a Lagrange
multiplier for the constrained preset and ONNX export; R3 behaviour cloning, double DQN, discrete
CQL, discrete BCQ, fitted Q evaluation and sequential off-policy estimators; resumable studies with
one saved cell per variant and seed; `reco rl r1 / presets / ratio / modes / r3 / merge /
benchmark / report / export-presets`; notebook `06_rl_reward_presets.ipynb`.

Measured (simulated; clicks per request for R1, clicks per session for R3):

| Result | Value |
|---|---|
| R1, five slots by rank: Top-K policy gradient | 0.2297 [0.2272, 0.2322] |
| R1, five slots: hand-written category ranker | 0.2135 [0.2132, 0.2138] |
| R1, five slots: logging policy | 0.1823 |
| R1, one slot: IPS, SNIPS and DR gradients | 0.0953 each; category ranker 0.0988 |
| R1 robustness | Top-K first in all nine simulator variants; one flip in one slot (drift) |
| Presets: click NDCG@10, supervised | 0.149; every preset 0.097 to 0.125 |
| Presets: simulator revenue per session | 0.435 to 0.477, all intervals overlapping; supervised 0.474 |
| Constrained preset: intra-list diversity | 0.535 against 0.430 for revenue (floor 0.6 not reached) |
| R3 broad log: CQL (alpha 0.1), BCQ, logging | 0.365, 0.360, 0.295 |
| R3 narrow log: DQN claims 0.585 for itself | delivers 0.296; CQL and BCQ stay at the logging policy |
| Slate IPS over 108 cells | covers the truth 83% of the time with 0.2% effective sample |

Honest reading: one result is clear and robust (the Top-K policy gradient as a slate ranker). The
reward presets did not do what their names say, and no preset beat the same model trained with no
reward, which points the same way as the published criticism of these models. No estimator that
works from logs alone could have picked the best policy; the effective sample size is the number
to read first.

Verified by me: 41 torch-free and 10 training tests pass; no test imports torch at collection;
the tables in `docs/rl.md` agree with `artifacts/rl/*.json` where I compared them (R1 base, R3
broad base, the preset metrics); both Lab pages render. A bug the agent found and fixed on the
way: the weighted per-decision estimator dropped ended sessions from its denominator.

Deviations: 3,000 items, not the catalog; R1 is a linear softmax, not a neural policy; R3 is one
slot per request on a small MLP; SAC weights are normalised in the preset runs; the benchmark's
GRU4Rec is this project's, not the official one.

Open (unticked in PLAN.md): the full-catalog runs on the GPU and preset models exported for
serving; the ratio sweep and the SQN-against-SAC comparison; R2 and most of R3 in the misspecified
simulators; the RetailRocket benchmark (preprocessing ran on the real file: 195,478 sequences
against the paper's 195,523, cause of the gap unproven; no model trained); R4 (not built).
Nothing from this stage is served. Unverified: the table number of the Rajapakse and Jannach
figures; the SQN reward values come from the authors' code, not the paper text.

**Defects found while verifying these two stages (all fixed, with tests).** The integration tests
began to fail about one run in three once the machine was under load. Four causes, none of them
new:

1. *A bandit impression could be lost for good.* The settle run counted impressions with
   `ts > cursor`. A request that settled and then logged its own impression within one tick of the
   Windows clock produced `ts == cursor`, which no later run counts. Runs now cover half-open
   intervals `[cursor, cutoff)`, and no cutoff comes closer to the present than 2 seconds, so a row
   stamped just before a cutoff and committed just after the read cannot be skipped either.
2. *The response was sent before the request's transaction was committed.* FastAPI runs the exit
   code of a `yield` dependency after the response by default (read in the installed 0.168.4
   source). A client acting on a response at once (a click for the impression it was just shown,
   a cart read after a cart write) could reach the database first. The session dependency now has
   function scope: commit, then respond; a failed commit is now an error response.
3. *The experiments CLI crashed on a tiny arm.* With one visitor in an arm a difference exists but
   its interval and p-value do not; `reco experiments analyze` formatted `None` and died. It prints
   `n/a` now. A Lab test that depended on the random split of ten random visitor ids (about one run
   in fifty leaves an arm with one visitor) now uses fixed ids.
4. *SQLite test database shared one connection between threads.* The shadow worker and a request
   could undo each other's uncommitted writes. The integration tests now use a SQLite file (one
   connection per session, WAL); Postgres, which CI uses, never had the problem. A new visitor row
   is committed at once, so side transactions in the request path never wait behind it.

After the fixes: `tests/integration` passed 4 of 4 runs on SQLite and once on Postgres (85 tests).


**2026-12-26: the owed laptop-scale studies, finished.** The queue that had been cut for memory ran
to the end over six hours on the CPU, every step with exit code 0 (`artifacts/logs/rl-owed.log`):
R3 in drifting appeal (broad log) and in noisy taste and drifting appeal (narrow log); the presets
in all nine simulator variants; the purchase-to-click ratio sweep; SQN against SAC; a reduced
RetailRocket run. What they say, in `docs/rl.md` under "Finished on 2026-12-26":

- R3: the best offline policy is CQL (alpha 0.1) or BCQ in every variant and both logs, and which
  of the two changes with the world; no swap has intervals that do not overlap. From the narrow
  log the best learned policy is still not separated from the logging policy.
- Presets: the best preset by revenue changes in 7 of 9 variants and by purchases in 6 of 9, with
  no separated pair anywhere. The supervised model with no reward has the most clicks in 8 of 9.
- Ratio: a purchase reward of 20 times the click reward buys no purchases and costs clicks (click
  hit rate 0.135 against 0.208, intervals apart).
- SQN against SAC: SAC moves the lists further from the supervised model's and not toward the
  reward.
- RetailRocket, real data, 15,000 of 195,478 sequences, one seed: purchase HR@10 GRU 0.241,
  GRU-SQN 0.267, GRU-SAC 0.217, this project's GRU4Rec 0.422. A pipeline check, not a
  reproduction.

Ticked: the ratio sweep and SQN-against-SAC sub-item, the robustness item, the reduced
RetailRocket sub-item. Still open: everything at the full catalog, preset models for serving, the
full RetailRocket run, R4.

**2027-01-01: a fault in the R2 trainer, found by the full RetailRocket run.** The full benchmark
(started 17:00 on the GPU) stopped at 17:46 with exit 1 at the first GRU-SQN fit: "cudnn RNN
backward can only be called in training mode" (`artifacts/logs/rl-benchmark-full.failed-1701.log`).
The cause is in `sqn_losses` (`reco/rl/sqn.py`): to compute the target it puts both copies of the
network in evaluation mode and put only the updated copy back. The other copy stayed in evaluation
mode, and it is the one updated in a later batch, so from the first batch of an epoch that updated
the second copy on, both copies were trained with dropout off. On a CPU, or with the SASRec
encoder, nothing reports this; cuDNN's GRU refuses the backward pass, which is how it showed.

What it touches: **every SQN and SAC fit made before this date was a fit without dropout, whatever
`dropout` said** (0.1 by default), while the supervised reference next to it was trained with
dropout. That is every R2 number recorded above and in `docs/rl.md`: the six presets in nine
simulator variants, the ratio sweep, SQN against SAC, and the GRU-SQN and GRU-SAC rows of the
reduced RetailRocket run (all run with `--device cpu`). Not touched: supervised fits (GRU, GRU4Rec,
the supervised reference), R1, R3 and constrained policy learning (none of them calls this
trainer), and no preset model was ever exported for serving. How large the effect is has not been
measured; the studies have to be run again before any of their readings is repeated.

Fixed: both copies go back to the mode they came in, with a test that fails on the old code
(`test_the_target_leaves_both_copies_in_the_mode_they_came_in`, 10 of 10 in `test_rl_sqn.py`).
`jobs.TRAINER_REVISION = 2` is now part of the settings a saved result is compared on (R2 cells
and benchmark seeds), so the 2026-12-25/26 cells under `artifacts/rl/cells/` are not read back:
the same commands run again. The full benchmark was started again at 17:50 with the corrected
trainer (the four supervised GRU fits of the stopped run were lost with its job folder). Owed:
the laptop-scale studies again (`reco rl presets --variants all --eval-sessions 10000 --device cpu
--in-process`, `reco rl ratio --device cpu`, `reco rl modes --device cpu`, then `reco rl report`)
and a rewrite of the R2 sections of `docs/rl.md` and of the report from the new numbers; until
then both carry a dated warning.

**2027-01-01: the preset studies again with the corrected trainer** (laptop scale, CPU, 18:25 to
21:38, `artifacts/logs/rl-rerun.log`, every step exit 0). The same commands, cells, seeds and logs
as on 2026-12-25/26: presets in nine simulator variants (27 cells, 6 to 7 minutes each), the ratio
sweep (3 cells), SQN against SAC (6 cells), then `reco rl report`. The results of the old trainer
are kept as `artifacts/rl/r2_{presets,ratio,modes}.rev1.json` for the comparison.

| Base variant, 3 seeds | Old trainer (no dropout) | Corrected |
|---|---|---|
| Top-10 overlap of a preset with the supervised model | 0.38 to 0.47 | 0.41 to 0.49 |
| Click NDCG@10 of the presets (supervised: 0.149 in both) | 0.097 to 0.125 | 0.106 to 0.133 |
| Coverage@10, discovery preset (supervised: 0.201 [0.171, 0.230]) | 0.147 [0.116, 0.178] | 0.116 [0.099, 0.132] |
| Intra-list diversity, constrained preset (floor 0.6) | 0.535 [0.489, 0.582] | 0.535 [0.508, 0.563] |
| Multiplier after 12 passes, constrained preset | 3.9 to 4.1 | 3.3 to 3.9 |
| Mean price, revenue preset (supervised: 39.0) | 38.0 | 37.3 |
| Click HR@10 at purchase-to-click ratio 20 against 1 | 0.135 against 0.208 | 0.139 against 0.212 |
| Overlap with supervised, revenue preset, SQN / SAC | 0.48 / 0.38 | 0.51 / 0.42 |
| Variants (of 9) where the model with no reward has most clicks | 8 | 7 |

Reading: with dropout on, the reward-trained models sit a little closer to the supervised one and
cover less of the catalog. The discovery preset's lower coverage is now separated from the
supervised model's (the intervals touched before). No conclusion changed: the rewards do not do
what their names say, no preset earns measurably more than the model trained with no reward, the
constraint moves diversity and does not reach its floor, a larger purchase reward costs clicks and
buys no purchases, and the order of the presets changes from one simulator to the next with no
pair swapping outside its intervals. `docs/rl.md` (preset sections, "Finished on 2026-12-26", a
new paragraph "What the corrected trainer changed", and the fault as a third entry under "Three
failures worth knowing about") and `docs/report.md` (finding 6, "What did not") carry the new
numbers; the dated warnings are gone. The Lab pages `presets` and `rl` were regenerated and
looked at in a browser at about 22:00 (new numbers, "Simulated data" label). The PLAN sub-item is ticked.

**2027-01-01: the full RetailRocket run stopped a second time, at the export check.** The run
started at 17:50 trained the sixteen fits of seed 0 on the laptop GPU (about four hours) and then
stopped while loading them: "GRU__0: exported model differs from PyTorch by 0.00367 (scale 18.2)",
twice the allowed 1e-4 of the score scale. The export was not at fault. Measured on this card
(RTX 3050, torch 2.14.1+cu126): PyTorch lets cuDNN run a GRU in TF32 by default
(`torch.backends.cudnn.allow_tf32` is true), and a GRU's scores then differ from the CPU's by
4.5e-4 of their scale; with the flag off, by 3.5e-6. The reference scores the check compares
against were computed on the training device, so on a card with TF32 the check compared the exact
exported network with a reduced-precision run of it. Colab's T4 has no TF32, which is why the same
check passes there. The sixteen fits were lost with the temporary job folder.

Changed: (1) `export` computes the reference on the CPU, so the check is about the export on
every machine; (2) `fit_sqn` switches TF32 off in cuDNN, so a fit on this card is the same
computation as on a CPU or a T4 up to rounding (no saved result comes from a TF32 run, so
`TRAINER_REVISION` stays 2); (3) `jobs.fit_models(keep_dir=...)`: the benchmark's job folder
is `artifacts/rl/jobs/<cell>`, it stays until every model is loaded and checked, and a later run
with the same fits and data trains only what is missing; (4) the benchmark result records
`trainer_revision`, and the Lab page says so when it shows a result from the old trainer (the
reduced run of 2026-12-26). Tests: a kept folder outlives a failure and its fit is read back, a
folder of another job is not reused, and on a GPU the export difference is under 2e-5 of the scale
with TF32 off (16 of 16 in `test_rl_sqn.py` and `test_rl_benchmark.py`, GPU test included).
The benchmark was started a third time at 22:03 (`artifacts/logs/rl-benchmark-full.log`).

**2027-01-02: R4, the return-conditioned Decision Transformer (built 2027-01-01, study ended
00:52).** Simulated data. The last model of the plan that was not built. `reco/rl/dt.py`: sessions
as (return still to come, request, shown candidate) tokens, a causal Transformer (width 64, 2
layers, 2 heads, 122,689 parameters), trained to predict what the log showed; the policy is asked
for a return and counts it down with every click. A request here is a pool of candidates and not a
fixed action set, so candidates are encoded by one small network, the request token is a summary
of its pool and the output scores the pool's candidates (this project's adaptation; the paper's
sections 1 to 5.4 and Algorithm 1 were read, its appendix was not). Next to it: the same model
without the return token, and behaviour cloning on the best sessions (the paper's %BC). `rollout`
now reports each outcome to a policy that keeps a memory of its session. Command `reco rl r4`, Lab
sections `r4`, `r4_tracking` and `r4_narrow`, notebook 06 carries the module.

Tests (`tests/unit/test_rl_dt.py`, 8, and one in `test_rl_report.py`): on a toy log where the
actions decide the return the model follows the return it is asked for (above 0.95 for the paying
candidate when asked for all three clicks, below 0.05 when asked for none) and stops when it has
arrived; without the return token it equals the log's frequencies; no step reads a later one; the
probabilities played in the simulator equal those of replaying the session from its log; a study
cell uses the same log as the R3 cell of the same seed.

Study: the logs, logging policies and seeds of R3 (3,000 items, 10,000 logged sessions, 10,000
simulator sessions per policy), broad log in three variants and narrow log in the base variant,
three seeds, on the CPU from 23:09 to 00:52 (about 520 s a cell, twelve cells).

| Broad log | Logging policy | Decision Transformer over asked returns 0 to 1.5 x best | Most the asked return moves it | Cloning the best 10% of steps | Best of R3 |
|---|---:|---:|---:|---:|---:|
| Base | 0.295 [0.276, 0.314] | 0.293 to 0.297 | 1.8% | 0.303 [0.284, 0.322] | 0.365 (CQL) |
| Noisier taste | 0.138 [0.127, 0.149] | 0.134 to 0.141 | 1.4% | 0.141 [0.135, 0.147] | 0.162 (CQL) |
| Drifting appeal | 0.341 [0.330, 0.351] | 0.338 to 0.345 | 2.5% | 0.361 [0.346, 0.376] | 0.468 (BCQ) |

Narrow log, base: 0.316 to 0.323 against 0.322 [0.291, 0.353] for the logging policy; the asked
return moves the model by at most 0.7%.

**A negative result, reported as one:** the return is not a dial in this simulator. The model
earns what the logging policy earns whatever it is asked for; decoding greedily earns what greedy
cloning earned in R3 (0.323 to 0.328 in the base variant) with the return playing no part; CQL and
BCQ are 0.02 to 0.13 clicks ahead on the same logs. Measured reason: one session's return has a
standard deviation of 0.38 to 0.59 clicks under a fixed policy, and the best policy moves the mean
by 0.02 to 0.13, so a logged session with many clicks is mostly a lucky one. This is the failure
described by Paster, McIlraith and Ba (2022, arXiv 2205.15967; abstract read). Their remedy and a
log that mixes policies of different quality were not tried. Importance sampling was accurate for
the sampled policies (they stay near the log, 72% effective sample) and not for the greedy ones
(0.3%). Written up in `docs/rl.md` ("R4: Decision Transformer", and the lists of tests,
deviations, unverified items, commands and references) and `docs/report.md` ("What did not").
Nothing from it is served. The PLAN sub-item is ticked. The Lab page `/lab/docs/rl` was looked at in a
browser at 01:18 (the three R4 sections, both tables, the chart with three flat lines and the
logging policy's reference line, the "Simulated data" badge); the R4 tables scroll sideways by 200
pixels, as the other wide tables of the Lab do.

**2027-01-02: the purchase-to-click ratio sweep at the full catalog (SIMULATED DATA, first of the
full-catalog studies to end).** Run in the Colab VM (`reco rl ratio --items 0 --sessions 400000
--device cuda`; log `/content/rl_ratio.log`: seeds ended 15:32, 17:06 and 20:21 UTC, the last one
01:51 local), brought to the laptop as `small2.zip` at 02:36 and unpacked in
`artifacts/colab/20270102-0236/` (not merged into `artifacts/rl/`: the file names are those of the
3,000-item run). 48,000 items, 400,000 sessions a seed (about 380,000 clicks, 52,000 purchases),
20,000 evaluation sessions, three seeds.

| Ratio | Purchase HR@10 | Click HR@10 | Purchases per session | Clicks per session | Mean price of the top 10 |
|---:|---:|---:|---:|---:|---:|
| click reward only | 0.229 [0.211, 0.247] | 0.188 [0.178, 0.198] | 0.144 [0.134, 0.155] | 1.043 | 35.8 |
| 1 | 0.237 [0.225, 0.249] | 0.185 [0.179, 0.191] | 0.144 [0.137, 0.150] | 1.049 | 31.5 |
| 2 | 0.237 [0.228, 0.245] | 0.182 [0.178, 0.186] | 0.149 [0.144, 0.154] | 1.048 | 29.5 |
| 5 | 0.236 [0.218, 0.253] | 0.170 [0.165, 0.176] | 0.151 [0.138, 0.164] | 1.042 | 26.5 |
| 10 | 0.205 [0.194, 0.216] | 0.136 [0.131, 0.142] | 0.147 [0.139, 0.155] | 0.997 | 25.2 |
| 20 | 0.136 [0.120, 0.152] | 0.091 [0.087, 0.095] | 0.131 [0.126, 0.137] | 0.850 | 27.3 |

The reading of the 3,000-item run holds and is sharper: a larger purchase reward buys no purchases
(the most, 0.151 at a ratio of 5, is inside the interval of the model with no purchase reward); it
costs click accuracy from a ratio of 5 on (intervals apart from 1) and clicks per session from 10;
at 20 it costs purchases as well (0.131, below every smaller ratio, level with the logging policy's
0.129). New at this scale: the reward does move the lists, toward cheaper products (35.8 to 26.5,
intervals apart), which is where the simulator's shoppers buy more readily, and that did not become
more purchases per session. Written into `docs/rl.md` under "Finished on 2026-12-26", next to the
small table. **Still open for the plan item "The same at the full 48,000-item catalog":** the
presets in nine variants (27 cells; 7 finished at 02:36), SQN against SAC (1 of 3), the preset
models for serving (`reco rl export-presets`) and the Lab page built from the full-catalog files.

**2027-01-02: the full RetailRocket benchmark (REAL DATA).** `reco rl benchmark --epochs 20 --seeds
0,1,2 --device cuda` on the laptop's GPU, third start, 2027-01-01 22:03 to 2027-01-02 09:34, exit 0
(`artifacts/logs/rl-benchmark-full.log`; seeds ended 02:05, 05:50 and 09:34). All 195,478
sequences, the protocol of Xin et al. (random 8:1:1 split by sequence, state of 10 items, every
event ranked against all 70,837 items), four models on the same four-point grid, sixteen fits a
seed. A seed fixes the split and the initial weights. Every exported model matched PyTorch within
1.4e-5.

| Model | Purchase HR@10 | Purchase NDCG@10 | Click HR@10 | Click NDCG@10 |
|---|---:|---:|---:|---:|
| GRU (supervised, as in the paper) | 0.578 [0.529, 0.626] | 0.445 [0.403, 0.486] | 0.328 [0.317, 0.339] | 0.230 [0.219, 0.241] |
| GRU-SQN | 0.588 [0.547, 0.630] | 0.460 [0.430, 0.490] | 0.332 [0.321, 0.344] | 0.235 [0.224, 0.246] |
| GRU-SAC | 0.536 [0.502, 0.571] | 0.419 [0.387, 0.451] | 0.301 [0.291, 0.311] | 0.211 [0.202, 0.220] |
| This project's GRU4Rec (tied embeddings) | 0.756 [0.729, 0.782] | 0.638 [0.622, 0.655] | 0.400 [0.385, 0.415] | 0.296 [0.281, 0.310] |

Differences inside each seed (the seeds have different test splits): GRU4Rec minus GRU-SQN +0.167
[+0.142, +0.192] in purchase HR@10 and +0.068 [+0.062, +0.074] in click HR@10; GRU-SQN minus GRU
+0.011 [+0.002, +0.020] and +0.004 [-0.001, +0.009]; GRU-SAC minus GRU -0.041 [-0.062, -0.021] and
-0.027 [-0.031, -0.023]. Each sign is the same in all three seeds.

What it says: (1) the tuned GRU4Rec wins by a wide margin, as the plan expected and as Rajapakse
and Jannach report; at 20 it has 0.453 (clicks) and 0.789 (purchases) against their 0.480 and
0.824 with the official implementation, while this project's GRU-SQN (0.382, 0.637) is far above
the GRU-SQN they measured (0.271, 0.331), which was not looked into. (2) SQN adds a fifth of the
paper's gain (+0.011 against +0.048) to a plain GRU that is much stronger here than in the paper
(0.578 against 0.511). (3) SAC is behind the plain GRU in every seed, unlike in the paper, and in
every seed the model validation chose is from epoch 4, the last epoch of the SQN warm-up: the
Q-weighted phase never produced the chosen model. Whether that is the method at this tuning or
this implementation was not separated. (4) The two supervised rows differ only in the output
layer (`head: dense` against `head: tied`), and that is worth sixteen times what the Q-head adds.
(5) Three of the four models chose the largest grid point in every seed, so the grid is small.

Written up in `docs/rl.md` ("RetailRocket benchmark (real data)", with the paper's rows, and in
"What RL did and did not buy us" and the deviations) and `docs/report.md`. The Lab section
(`presets` document, section `benchmark`) now also has a table of the differences inside each
seed and says when GRU-SAC's chosen model is from before its weighting began
(`_benchmark_pairs`, `_benchmark_sac_sentence` in `reco/rl/report.py`; test
`test_benchmark_section_compares_models_inside_each_seed`). The result file now records the
warm-up length. The page `/lab/docs/presets` was looked at in a browser at 09:46 (Docker, the API
and the built web app started at 09:45 and stopped at 09:47): the benchmark table with the
paper's rows as plain values, the difference table without sideways scrolling, both badges.
Full suite without torch: exit 0 (`artifacts/logs/tests-unit.log`). Plan item and sub-item ticked. The reduced run of 2026-12-26 is kept as
`artifacts/rl/retailrocket.reduced.json`. Not done: the official GRU4Rec on this dataset, a wider
grid, five seeds as in the paper.

### Stage 8: MLOps (2026-12-25 and 2026-12-26, partly open)

Built by an agent, then run and checked by me: `reco/ops/` (promotion gate, rollout rules,
monitors, drift, load-test runner), `configs/gate.yaml`, `configs/rollout.yaml`,
`configs/monitors.yaml`, the gateway services `rollout.py` and `monitors.py`, one migration (the
table `events_shadow`), `infra/observability/` (Prometheus config, 29 alert rules, a Grafana
dashboard), `loadtest/`, and `docs/mlops.md`. Commands: `reco ops gate | gate-report | promote |
drift | loadtest`. Lab pages: Recommender monitors, Promotion gate, Drift, Load test.

Request-path precedence is now: explicit policy, running experiment, bandit, canary, surface
default. A shadow copies only requests served by the plain default and is never shown to anyone.

Verified by me (2026-12-25 evening):

- 96 tests of this stage pass (79 unit, 17 integration); the whole suite without the two unfinished
  agents' files: 840 passed; all 81 integration tests pass on Postgres as well.
- The migration is applied to the dev database; after an API restart a product-page request wrote
  a shadow row (challenger `rp3beta` against `similar`, overlap at k 0.78 over the first 5 rows).
- `/metrics` carries the monitor series from the first scrape (I added `monitors.attach` to the API
  start-up and the shadow worker's shutdown to its exit).
- The four Lab pages render in the browser with no console errors.

Measured by the agent, not repeated by me:

| What | Result |
|---|---|
| Gate over the 16 models with a test row | 1 pass (`rp3beta`), 14 fail, 1 incomplete. Eleven fail on coverage alone, which says more about the shipped thresholds than about the models (owner decision 18) |
| `rp3beta` measured for serving | p95 8.0 ms, p50 4.1 ms over 300 slates of 20; 366 MB resident with the catalog |
| Drift, train against test | Item popularity PSI 0.41, history length PSI 0.74, department TV 0.14, top category TV 0.17: all "shift", as a temporal split must show; price stable (PSI 0.01); text embeddings moderate (domain-classifier AUC 0.65) |
| Drift detector on simulated samples | No shift: 0 alarms in 200 pairs. Planted shift 0.6: 50 of 50 detected; 0.2: 6 of 50; 0.1: none |
| Load test, 8 requests per second for 30 s, while a model was training | 238 requests, 0 errors, p50 14.6 ms, p95 42.2 ms, p99 193 ms. Measured against the API as it was before this stage's code was loaded |

Deviations and limits: canary and shadow state lives in one process (a restart forgets a rollback);
the rollout file is read at start, there are no registry aliases; canary rollback was tested only
with injected failing and slow policies; two monitors were missing at first (added below);
`process_resident_memory_bytes` does not exist on Windows, so the memory alert cannot fire
there; literature references in `docs/mlops.md` are cited from memory and marked so.

Unverified: Prometheus and Grafana were never started (no disk space for the images), so nothing
confirms the rules load or the dashboard opens; the Locust file has never been run.

**The two missing monitors, added later the same day.** Section 12.3 is now complete as seventeen
readings.

- *Memory per policy.* A process has one resident size, so there are two readings:
  `process_resident_mb` (measured; alarm above `max_resident_mb`, 450) and `policy_model_mb` per
  policy (the arrays of its models that are in memory, `reco/ops/memory.py`; a lower bound, and a
  shared model counts in every policy that uses it). Measured on the running API after one home
  page request: the process at 438 MB; `complements` 41.8 MB, `for_you` 17.3 MB with 2 of its 5
  models loaded, `rp3beta` 17.2 MB. The process sits just under the budget with only part of the
  zoo loaded, which is what the deployment profile (fewer policies) is for.
- *Dead image links.* `reco ops check-images` asks the image host for the headers of a seeded
  sample of product photos (no image is downloaded) and writes `artifacts/lab/image_links.json`;
  the monitor `dead_image_share` reads it. Measured 2026-12-25: 400 sampled, 400 alive, 0 dead. A
  check that cannot reach the host reads "no data", never an alarm. It is run by hand; a schedule
  belongs to the live deployment.

Both have alert rules in `infra/observability/alerts.yml` and rows on the Lab page. Tests: 5 unit
tests (array sizing with views and shared arrays, the verdict of a link, the seeded sample, the
report without any URL in it, the readings' states) and one integration test on the API.

**Stage 8, second part: the stream, the lake, dbt, Feast, the registry, Dagster and tracing
(2026-12-25, late evening).** The first part of this stage stopped at "needs a new container or
a new dependency". This part adds both, kept to what the laptop can hold: one new dependency
group, `mlops` (versions read from PyPI on 2026-12-25: confluent-kafka 2.16.2, dbt-core 1.12.8,
dbt-duckdb 1.12.0, feast 0.69.0, dagster 1.13.35, locust 2.48.0, opentelemetry-sdk 1.46.2), and
two small containers (`apache/kafka-native:4.4.0`, 58 MB, single node in KRaft mode;
`jaegertracing/jaeger:2.23.0`, 57 MB). Nothing of it is imported by the serving path unless its
setting is on, and the live demo runs without any of it.

| Piece | What was built | How it was verified | Not verified |
|---|---|---|---|
| Event stream | After a database commit the API hands the stored row to a Kafka producer (`RECO_KAFKA_BOOTSTRAP`); a rollback sends nothing; `reco stream backfill` re-sends from the database with the same event ids | 16 unit tests; 4 API tests (events reach the sink only after commit, with the stored values); one test against the real broker: 150 events consumed exactly once across two workers, per-visitor order kept, lag 0 | A run with the real API and real traffic (step 3 of "Resume here") |
| Lake | `reco stream worker` writes Parquet by day; a file name carries partition and offset range and a rewritten batch replaces its files, so a crash between write and commit leaves no duplicates | In the tests above | Size and speed at volume |
| dbt | `pipelines/dbt`: 2 staging models, 6 marts, 4 tests of its own plus column tests; `reco stream models` runs `dbt build` in-process into one DuckDB file | 7 tests on a lake with hand-counted numbers, including an empty lake and repeated events | The real lake |
| Feature store | `reco/features`: two Feast views over the dbt feature tables; each row is stamped with the end of its day; time-to-live two days; SQLite or Valkey online store | The export test passes | **The point-in-time test fails under pandas 3**, as Feast's pin (`pandas<3`) predicts; it waits for the dependency sync. Valkey as the online store is unverified |
| Registry | `reco/ops/registry.py`: one registered MLflow model per surface, a version per policy configuration hash, aliases `champion` and `challenger`; the gateway resolves them at start and on `POST /v1/ops/registry/reload` (`RECO_REGISTRY_URI`); `reco ops registry seed / status / challenge / promote / clear / reload` | 7 unit tests (one against a real MLflow SQLite store: register, alias, promote, idempotence) and 4 API tests (reload applies, a removed alias stops applying, an unreachable or stale registry changes nothing, the endpoint needs the operator token) | The CLI against the project's own store, and a reload of the real API |
| Pipelines | `reco/pipeline`: the steps as plain functions and as Dagster assets in two jobs, `model_refresh_job` (validate dataset, retrain cheap models, leaderboard and cards, gate, export, register) and `event_loop_job` (drain stream, dbt, features); the gate is a blocking asset check | 6 tests, two of them whole Dagster runs on the synthetic dataset: one green, one where a failing champion stops export and registry | A run on the real dataset; the Dagster UI; the schedules (defined, stopped) |
| Tracing | Optional OpenTelemetry spans in the engine (`reco.recommend` with `retrieve`, `rank`, `rerank`, `explore`) and `reco.log_impression`; FastAPI instrumentation in the gateway when `OTEL_EXPORTER_OTLP_ENDPOINT` is set | 7 tests with an in-memory exporter (one trace per request, stages nested, no visitor id or cookie in any attribute, probes not traced, a traced engine decides the same slate); and a real run: the demo API sent traces to Jaeger 2.23.0, read back through its query API (3 requests, 3 traces, service `recommendstore-api`) | Under load. Span times on Windows are coarse (about half a millisecond), so the span carries the engine's own `reco.latency_ms` |
| Lab pages | `registry` (live, from the gateway) and `pipeline` (`reco stream report`) | The document builders are covered by the tests above | In the browser |

Design decisions worth knowing:

- **The database stays the system of record.** The stream is a copy made after the commit, built
  from the stored row, so a consumer can never see an event the database does not have, and a
  re-send is byte-identical. The cost is that a broker outage loses the copy, not the event;
  `reco stream backfill` closes the gap.
- **The registry names who, the files say what and how.** A policy is defined in
  `configs/policies.yaml`; a registry version is its id and configuration hash. An alias is
  applied only when the running code has that policy with that hash; anything else is refused and
  the file default serves. A challenger the rollout file does not mention runs as a shadow.
- **Promotion is still a decision.** `reco ops registry promote` checks the gate and moves the
  alias; the pipeline's publish step registers versions and seeds missing champions and never
  moves an alias.
- **Feast does not feed the recommenders.** Every model here scores from a history. The feature
  store is built to show the point-in-time join done correctly, and is described that way.

Deviations: the plan names OpenTelemetry Collector 0.167.0; Jaeger v2 is a Collector build with
storage and a UI in one container, which is what a laptop can afford. Feast's DuckDB offline
store needs `duckdb<2` and the project runs 2.0.1, so Feast uses its default file offline store.
The `mlops` group pins pandas below 3 (Feast), which downgrades pandas for the whole
environment; the full test suite has to pass again after that sync before this stage is closed.

Open: the dependency sync and the Feast point-in-time test; the live session that runs the whole
loop once with real traffic (Locust, Prometheus and Grafana started for the first time, the real
API reloading the registry) and records it as the stage's exit; the rewrite of `docs/mlops.md`;
the scheduled refresh job (needs a live deployment). No Stage 8 line in `PLAN.md` is ticked for
this part until that session has run.

**Stage 8, third part: the recorded run of the whole loop (2026-12-26, 00:00 to 01:00).** The
exit of the stage. One API process under the local profile, on a database of its own
(`reco_loop`), with Kafka, the registry, tracing, Prometheus and Grafana on, a rollout file of its
own and simulated visitors. The full record, step by step, is `docs/mlops.md` section 12; the
numbers that matter:

| Step | Result |
|---|---|
| Registry: seed, challenge, reload | 18 champions; gate pass for `rp3beta` on `home_because_viewed` (NDCG@10 lower bound 0.00756 against a bar of 0.00442; coverage 0.6868 against 0.5564; p95 8.0 ms; 366 MB); the gateway applied it without a restart |
| Simulated traffic, 300 s | 139 visitors, 2,966 requests, 0 errors; 2,658 impressions; 397 clicks, all attributed; 88 adds to cart. Every visitor and event labelled simulated |
| Canary (30%) | 35 of 112 visitors on the challenger; 105 challenger requests, 1.0% errors, p95 4.3 ms; healthy |
| Shadow on `pdp_similar` | 399 slates, 0% errors, overlap 70.9%, p95 8.8 ms |
| Stream, lake, dbt (through the Dagster event job, 58 s) | 36,163 lake rows; 8 models, 22 tests pass; warehouse equals database exactly: 2,658 requests, 29,436 slot rows, 6,727 outcomes |
| Prometheus 3.17.0, Grafana 13.4.1 | First start. Target up; 3 groups, 32 rules healthy; dashboard loaded, 36 of 39 panel queries had data, the other three fixed |
| Jaeger 2.23.0 | 200 traces, 1,103 spans in 20 minutes, stages nested as designed |
| Promotion | Gate pass; `champion` from `similar` (v1) to `rp3beta` (v2); the same process served the old one before the reload and the new one after; reload without the token answers 403 |
| Second traffic run, 150 s | 72 visitors, 1,499 requests, 0 errors; `rp3beta` as champion, the file's canary challenger `itemknn` applied again |
| Locust 2.48.0, first run | 20 users, 90 s: 2,913 requests, 0 failures, 32.7 a second, p50 63, p95 380, p99 630 ms, next to two CPU jobs |
| Real API under the `live` profile | Working set 404 MB after 60 s of load, peak 662 MB, 11 models. The 450 MB budget is not met at peak on Windows ("Needs the user" item 21) |

What the run found and what was changed because of it (all with tests):

- **A real bug.** Two concurrent requests that showed the same bundle both inserted its
  content-addressed row and one failed with HTTP 500. Now `INSERT ... ON CONFLICT DO NOTHING`
  (`recoapi.db.insert_ignore`), also for cart lines. The regression test fails on Postgres with the
  old code; SQLite cannot show it.
- **Two runs were thrown away.** Under the `live` profile the cookie is `Secure`, so over plain
  HTTP every request was a new visitor. The runner now detects visitors that never send a cookie
  back and fails the run.
- **Simulated visitors were logged as people** (the column existed, nothing set it). The gateway
  now labels a visitor created by a request with the operator's token in `X-Reco-Simulated`; the
  label follows every event into the lake and the marts; `reco ops traffic` refuses to run without
  the token. The run was repeated from an empty database.
- **Registry commands ignored the deployment profile.** They now read `RECO_PROFILE` and
  `RECO_ROLLOUT_FILE` as the gateway does, and an alias may not bring in a policy whose models the
  profile withholds.
- **`fallback_used` meant nothing** (true whenever the exploration pool was topped up). It is now
  true only when the policy's own candidates were fewer than the slate.
- **Empty slates have a reason**; rails hidden by design no longer raise the alert.
- **Experiments, bandits and rollouts ignored the deployment profile too.** Found while writing
  this note, not by the run: under `live` the home-feed bandit would have replaced the compact
  pipeline with arms that had lost their ranker. A definition that sends traffic to a policy whose
  models the profile withholds is now dropped at load and logged (`PolicyBook.not_routable`); a
  surface's own default under the profile is always allowed ("Needs the user" item 22).
- The integration tests now start each test with an empty rate-limit window: the limiter is one
  object per process, and the demo app's default limit (600 a minute) was reached once the tests
  before it had become fast enough.
- New settings: `RECO_ROLLOUT_FILE`, `RECO_MONITOR_TRAFFIC`. New commands: `reco ops traffic`,
  `reco ops locust-report`. The Feast online store is verified on Valkey 9.

Findings left as they are: the `similar` rail is short of same-category neighbours on a third to
a half of product pages ("Needs the user" item 23); the live profile's memory (item 21).

Deviations from the plan's exit line: the traffic was simulated visitors driven over HTTP, not the
behaviour simulator of Stage 6; the run was on the local profile and a separate database; after a
promotion the rollout file's own challenger applies again, because the registry names who and the
file says how; and **retraining was not part of the run**: the model refresh job has run only on
the synthetic dataset, and on the real one it waits for the Stage 5 evaluation queue.

CI: the commit before this one was green in four jobs, among them the new job that runs the
stream, warehouse, feature-store, pipeline, registry and tracing tests on the locked versions with
a real Kafka broker (56 tests). The browser job's 72 tests passed and its clean-up step timed out
on a cache lock held by the demo store; the job now stops the store first.

Open after this part: the model refresh job on the real dataset; the local dependency sync and the
full suites after it; the container measurement of the live profile; the scheduled refresh job
(needs a live deployment).

**Stage 8 follow-up and the first step of deployment: the serving image (2026-12-26, 01:20 to
02:00).** Finding 8 of the recorded run asked for the measurement that decides: the API in a Linux
container with a 512 MiB limit. Built for it: `infra/docker/api.Dockerfile` (core dependencies
only, no data), `.dockerignore` as an allow-list, `reco serve pack` (exactly the files a
profile's API reads, with a manifest of sizes and hashes; 48 files and 119 MB for `live`), and
`docs/deploy.md`.

| Measurement, `live` profile, `--memory=512m` | Result |
|---|---|
| First build, four concurrent visitors | Started healthy at 247 MiB, **killed by the kernel for memory within seconds** (`OOMKilled=true`) |
| Engine alone, step by step, same image | imports 175 MB, catalog +142 MB (30 MB of it kept data), 12 models +97 MB: 417 MB resident, 100 threads |
| After the fixes, started | 340 MiB in the container, 420 MB resident, 24 threads |
| After 120 s at 10 requests a second, 4 visitors with histories | 1,199 requests, 0 errors, p95 114 ms; container peak 362 MiB |
| After the Lab pages, `/metrics` and 60 s flat out with 8 threads | 1,448 requests, 0 errors; container peak 371 MiB; the limit was never reached |

The fixes: a model is loaded once however many requests ask for it (a lock per model; before,
every request that arrived during a load read the archive again); under `live` all published
models are loaded at start (`RECO_PRELOAD_MODELS`); the freed heap is handed back after start-up
loading (`reco/serving/heap.py`); the image caps heap arenas and thread pools. The 450 MB budget
of PLAN 10.5 is met, by little, and the container has about 140 MiB of room under a 512 MiB limit.
`docs/deploy.md` lists four further reductions that were not needed.

Also: `reco ops loadtest --behind-tls` returns a `Secure` cookie over plain HTTP, as a browser
behind a host's TLS proxy does, so a live-profile container can be driven with visitors that have
a history. 18 new tests (the pack, the image definition, single loading, preload, the cookie).

**Follow-up, the same night.** The second build had filled the disk and crashed Docker Desktop,
and the image it left behind was empty: all 263 source files and 1,453 files of the environment
were 0 bytes, with no build error; the container exited with code 0 and no output. Found when the
measurement of the final image was started. The image and its build cache were removed and the
image was rebuilt from nothing with 18 GB free; its runtime stage now ends with a step that checks
the entry script and imports the gateway and the three native libraries, so an empty build fails.

The final image, as built, under `--memory=512m`, two runs: healthy 16.6 s and 21.4 s after
`docker run` (migration check, catalog, 12 models; one and two CPU jobs on the laptop); 899
requests in 90 s at 10 a second with no error both times, p95 86 ms and 111 ms; container memory
at most 364 MiB; `oom_kill 0`. The same picture as with the mounted code.

One CI failure came from this stage's new test of the cookie: the load runner counted a visitor
whose pass began as the run ended and who sent nothing. A visitor is now counted when it has sent
a request.

Not verified: anything on a real host (CPU share, pull time, its memory accounting).


**2026-12-26: the refresh job on the real dataset.** `uv run --no-sync python -m reco pipeline run
refresh` (default 50,000 users per row, the leaderboard's sample), next to a GPU training run: six
Dagster steps and the asset check, run succeeded in 10 minutes (retrain and score 7 min 41 s,
exports 1 min 51 s, registry 4 s). The champion passed the gate; no alias moved. The six
refreshed models (`popular`, `trending`, `category_popular`, `copurchase`, `itemknn`, `rp3beta`)
are byte for byte the files they replaced and their test rows are equal to the last digit,
checked by hashing before and after; the previous files and rows are in the gitignored
`artifacts/backup/before-refresh/`. So the ranker still runs on exactly the retrievers it was
trained with. New: the export step wrote `itemknn_i2i`. Not shown by this run: a refresh that
changes a model, which needs new interactions. The command in the docs said `--max-users 0`; that
would have rewritten six leaderboard rows on a different user sample than the other models, so
the default was used and the docs corrected.

### Stage 9: Experimentation platform (2026-12-25)

Built (`reco/experiments/`, `configs/experiments.yaml`, `docs/experiments.md`, API service and
router, `reco experiments` commands):

- **Assignment and exposure.** A visitor is hashed into a variant (salted, so a restart can
  re-randomise); the exposure is logged the first time the visitor is actually served. An explicit
  policy choice in the Lab always wins over an experiment, a holdout share can be kept out, and
  one experiment runs per surface.
- **Analysis.** Two-sample test on per-visitor metrics, delta-method variance for ratio metrics,
  CUPED, a sample-ratio check, and an always-valid (mixture sequential) p-value and interval.
- **Team-draft interleaving** of two policies into one list, with click credit and a sign test.
- **Position-bias intervention.** On a share of rail impressions two adjacent items trade places;
  the examination curve is estimated from those swaps. The scheme is the pair swap of Wang et al.
  (WSDM 2018); PLAN.md names Joachims et al. (2017), which swaps against a landmark rank. The
  document says which one is implemented.
- Lab document `experiments` (four demonstrations on simulated traffic plus a live section) and
  two read-only endpoints, `GET /v1/lab/experiments` and `/v1/lab/experiments/{id}`.

Measured (simulated traffic with known truth, seed 20261225):

| Demonstration | Result |
|---|---|
| A/A, 4,000 experiments of 2,000 visitors per arm | False-positive rate 4.9% (two-sample), 5.2% (CUPED), 5.2% (delta-method CTR); 11.9% when impressions are wrongly treated as independent |
| Power at 2,000 per arm, 20% lift | 0.73 two-sample, 0.83 CUPED |
| CUPED variance ratio at correlation 0.45 | 0.772 measured, 0.797 predicted (1 - rho squared) |
| Peeking, 100 looks | Naive stop-at-first-significant 38.3% false positives; always-valid 1.85% (74 of 4,000; the Lab card shows 1.8%); one final look 5.1% |
| Price of the always-valid test under a real effect | Power 69% against 91% for the fixed-horizon test at the same size |
| Interleaving against A/B, true lift 14.2% | 80% power at 758 visitors against 4,471 (5.9 times fewer; 2.3 to 8.9 across simulated worlds) |
| Sample-ratio check | A 52 / 48 split is flagged 98.7% of the time at 20,000 visitors; false alarms under 0.1% |
| Examination curve from swaps, 1,000,000 impressions | Largest error 0.018 (0.137 if read from raw click rates) |

Verified: 77 tests of the stage and the full suite (`-m "not train"`) pass, also the integration
tests against the local Postgres; the Lab page renders (tiles, charts, tables, "Simulated data"
badge, live section, no console errors); the live endpoint counted the first exposure after the
API restart.

What consumers of the impression log must know: a swapped impression keeps each item's propensity
from the position it was drawn at (`drawn_position`), and an interleaved impression carries no
propensities. Off-policy code reading real logs must undo the swap or drop those rows (about 5%).
Nothing reads real logs for off-policy estimates yet.

Deviations and limits: the database row of an experiment mirrors the main fields only, the YAML
is the full definition (no migration was added); the live always-valid p-value is a single look,
since past looks are not stored (valid, conservative); CUPED for ratio metrics is not implemented;
the general-variance form of the sequential test and its mixing-scale rule were validated by
simulation only. Unverified: the sample-ratio threshold (0.0005, from one article), and dropping
ties in the sign test (common practice, not stated in the papers read).

### Stage 10: LLM layer (2026-12-25, partly open)

Built (`reco/llm/`, `configs/llm.yaml`, `docs/llm.md`): one provider interface with 15 providers,
every one named in the keys file. A provider without a key reports "not configured". Three modes:
`off` (no call is ever made), `light` (explanations and bundle names, off the request path, cached,
with a template fallback) and `full` (adds a shopping assistant with a bounded tool loop and an
LLM re-ranker). Per-day and per-request budgets, a persistent cache, and defences against
instructions hidden in product text (answers are validated; a re-ranking must be a permutation of
the candidates it was given).

Verified: 307 unit tests, including the injection cases. Live calls succeeded for three providers;
one returned a rate limit, one a payment error, one local runtime was not running, nine have no
key. Keys are read at run time only and never logged; a test asserts that no key value appears in
logs, errors or API responses.

Measured: the LLM re-ranker did not beat the pipeline. On 95 validation users whose top 20 held a
target, NDCG@10 was 0.239 without it, 0.231 with it, and 0.188 when the candidates were shuffled
first, so the model mostly follows the order it is shown. It stays a Lab feature, off by default.

Checked in the browser: the mode switch in the Lab (server default, off, light, full); in full
mode the shopping assistant answered a request with five real products through one
`search_products` tool call; the inspector shows the explanation of a recommended item above its
pipeline trace. No console errors.

Fixed after the browser check: the assistant's replies now render bullet lists, numbered lists
and bold (as React text nodes, never as HTML). A hydration error on the assistant page led to a
general fix in `apps/web/src/lib/api/hooks.ts`: the page shell could answer a shared query
(session, cart, Lab state) before a later page segment hydrated, so that segment rendered
something other than the server's skeleton. Every query now reads as pending during the
hydrating render. Checked by hard-loading the assistant, account, Lab, home, product and cart
pages: no hydration error.

Open: the optional persona simulator (not built); the owner decisions in "Needs the user"
items 13 and 14.

### Stage 11: Research extras (started 2026-12-26, open-ended)

**Semantic IDs and generative retrieval (2026-12-26, real data).** A TIGER-style retriever
(Rajput et al., NeurIPS 2023): residual k-means turns each product's text vector into three codes
of 256 values plus a collision code, an encoder-decoder (four layers each, width 128) writes the
next item's codes, and serving is a beam search restricted to tuples that exist, in NumPy and ONNX
Runtime. `reco/models/semantic.py`, `reco/train/semantic.py`, model and policy `semantic_ids`
(local profile), notebook 05, `docs/semantic-ids.md`. Written from the two papers; Snap's GRID
repository is licensed for non-commercial research only (read 2026-12-26) and nothing of it is in
the repository, which settles the plan line's open licence question.

- Run: `reco train run --models semantic_ids --trials 1 --max-minutes 60`, 5 h 21 min on the
  laptop (65 min of training, 7 epochs, stopped by the budget while still improving; 60 min refit;
  93 and 101 min for the two evaluations with the first decoder).
- Against the zoo, test period, 50,000 users: NDCG@10 0.0072 [0.0068, 0.0077], Recall@10 0.0125,
  Coverage@10 0.038. SASRec 0.0127, RP3beta 0.0081, text neighbours on the same vectors 0.0043.
  Well below SASRec, level with the classical retrievers, far above its own content vectors.
- New shoppers, NDCG@10 after 1, 2, 3, 5 events: 0.0110, 0.0135, 0.0158, 0.0189 (SASRec 0.0164 to
  0.0309).
- **New items.** The first evaluation put the model at the random level (recall@10 0.0056) and was
  wrong: it ranked the new items by `score()`, which for this model holds 100 beams and minus
  infinity elsewhere, and new items are 0.009% of its top 50. `Recommender.score_among(batch,
  items)` now exists (default: columns of `score`); the semantic-ID model overrides it with a beam
  search that may write only those items' tuples (`CodeIndex.restricted_to`), and
  `new_item_recall` calls it. Searched among the 3,298 new items, 20,000 users: recall@10 0.0706,
  recall@50 0.137, second to the two-tower model (0.0776, 0.157) and ahead of `ltr` (0.0672) and
  `text_emb` (0.0528). No interval is computed for that table; the first three are not separated.
- The cold-start table has a new column for every model, the share of its own top 50 that is new
  items (only items scored above the row's median count, so the filler of a sparse model's list is
  not counted). All models were scored again for it.
- Decoder: the beams of a history now share the encoder's output. 4.7 times faster on the final
  model (116 ms to 25 ms a history at 100 beams), same items at the same ranks in 99.98% of slots.
  `reco train upgrade-semantic` converts a model exported before the change and refuses to finish
  unless the new graph reproduces the old one.
- Through the engine: p50 35 ms, p95 45 ms, 324 MB resident, 100 of 100 slates served by the policy.
  Seen in a browser on `/lab/compare` next to `hstu` (08:41).
- Deviations: residual k-means in place of the paper's RQ-VAE; the project's 384-dimension text
  vectors in place of Sentence-T5; no user token; one trial, one seed, a one-hour budget.
- Open: no rail calls the search among new items, so the store shows no new item through this
  model; a longer run; four code levels (44,545 distinct tuples against 37,867); the model is not a
  source of the learned ranker and not in the live profile.

**HSTU layers in the sequence-model harness (2026-12-26, real data).** `reco/train/sequential.py`
has the HSTU block of Zhai et al. (ICML 2024, arXiv 2402.17152 v3, equations 1 to 3, read from the
PDF that day): pointwise SiLU attention with a learned bias per relative distance, no softmax, no
feed-forward sub-layer, the output gated by the input. Written from the equations and a
plain-words description of the authors' code (Apache 2.0); nothing was copied. It takes SASRec's
inputs, loss and export path, so the comparison isolates the layer. Model `hstu`, policy `hstu` in
the Lab (local profile), notebook 05, `docs/hstu.md`.

- Tests: the layer against the three equations written as explicit loops (weights that do not sum
  to one, some negative); causal and blind to padding; training, export and reload for both losses.
- Run: `reco train run --models hstu --trials 1 --max-minutes 60`, 52 minutes on the laptop GPU.
  The trial stopped early after 7 epochs (best after 4), refit of 4 epochs at 244 to 249 s each.

  | | `hstu` | `sasrec` |
  |---|---|---|
  | Validation NDCG@10 | 0.0133 [0.0127, 0.0140] | 0.0131 [0.0124, 0.0137] |
  | Test NDCG@10 | 0.0124 [0.0118, 0.0131] | 0.0127 [0.0121, 0.0133] |
  | Test Recall@10 | 0.0196 | 0.0207 |
  | Test Coverage@10 | 0.167 | 0.176 |
  | Parameters in one layer | 46,994 | 74,784 |

  Not separated: every pair of intervals overlaps. The layer has 37% fewer parameters and peaked
  two epochs earlier (one seed each). The exported model differs from PyTorch by 9.5e-6.
- New shoppers (NDCG@10 after 1, 2, 3, 5 events): 0.0172, 0.0205, 0.0234, 0.0310, level with
  SASRec's 0.0164, 0.0213, 0.0239, 0.0309. New items: at the random level, like every model that
  knows an item only by its interactions.
- Deviations from the plan line ("on Colab; the repository asks for a 24 GB GPU"): the layer was
  trained at SASRec's size on the laptop, not at the paper's scale on Colab. No time-aware bias and
  no action tokens: a history here is a list of items. The larger configuration fits notebook 05
  and has not been run. Ticked with that scope written into the line.
- Open: one trial and one seed; `hstu` is not a source of the learned ranker.

**A learned position-bias model (2026-12-26, simulated data).** The swap intervention of Stage 9
measures the examination curve by moving tiles. This fits the same click model to the impressions
nothing touched: `reco/experiments/position_model.py` has the standard EM (one relevance per item)
and the regression-based EM of Wang et al., WSDM 2018 (relevance a boosted-tree function of
features), both written from the paper's equations 1 and 2 and Algorithm 1, which were read from
the PDF on that day. `simulate_personal_log` is the world it is checked on: a ranker that
personalises, slates drawn by the store's own exploration rule (`draw_orders`, tested against
`slate_log_prob`), the swap on a tenth of the impressions.

Measured, 200,000 impressions per way of filling the slate, true curve 1 / position, largest gap
over eight positions (`reco experiments demo`, seed 20261225):

| How the slate is filled | Click rate | EM per item | Regression-based EM | Swap (20,000 designated) |
|---|---|---|---|---|
| Top of the ranking (never served) | 0.087 | 0.072 | 0.006 | 0.038 |
| The store's exploration rule | 0.065 | 0.054 | 0.005 | 0.014 |
| Uniformly shuffled | 0.004 | 0.003 | 0.006 | 0.062 |

- Per item the fit is wrong under a personalised ranker, by almost as much as raw click rates:
  an item sits higher for the shoppers who like it more. With the ranker's features it is right.
  With one of the two features withheld it is off by 0.054 again. So the condition is that the
  features hold what the slate was ordered by; the store logs exactly that
  (`impressions.candidates`).
- Two things had to be found out. With a free scale the regression drifted along the
  `theta * gamma` ridge and was biased by 0.011 even on shuffled slates; fixing `theta_1 = 1`
  removed it. And it converges slowly: the first version stopped after 20 rounds with the tail of
  the curve 0.02 too low; 10 trees a round and up to 100 rounds reach 0.001 to 0.006.
- Deviations from the paper, both stated in `docs/experiments.md` 5.1: `theta_1` fixed at 1, and
  an explicit stopping rule. 10 trees a round is this project's choice (the paper gives depth 3
  and shrinkage 0.2 only).
- Tests: `tests/unit/test_position_model.py` (7) and one more in `test_experiments_demo.py`. The
  Lab's Experiments page has the new section and an overview tile; the document takes 164 s to
  build instead of about 40.
- Open: not fitted to the live log (too few impressions); no interval; nothing reads the learned
  curve yet (no debiased training or evaluation step). Ticked as a sub-item. (Marginalised IPS with
  the whole catalog as the action space and constrained RL followed on the same day; see below.)

**Off-policy evaluation with the catalog as the action space (2026-12-26, simulated data).**
`reco/ope/catalog_scale.py`, `reco ope catalog-scale` (539 s), `docs/ope-catalog-scale.md`, a new
section on the Lab's Off-policy evaluation page, 8 tests. One item per request from 20 up to all
48,000 items, the Stage 6 benchmark's two policies, logs of 10,000 requests; IPS, clipped IPS and
marginalised IPS (Saito and Joachims, ICML 2022; sections 2 to 4.1 read from the PDF) in closed
form, SNIPS from 200 sampled logs.

| Design, whole catalog | IPS | Clipped IPS | SNIPS | MIPS by category |
|---|---|---|---|---|
| Full support: RMSE (true value 0.159) | 0.297 | 0.125 | 0.180 | 0.034 |
| Full support: bias | 0% | -78% | -3% | -17% |
| The store's pool of 60: bias (true value 0.189) | -73% | -75% | -15% | -36% |

- IPS error grows 110-fold from 20 to 48,000 actions. MIPS by category is 8.8 times better and
  17% low: an item matters beyond its category in this world. Category beats shelf, 16 text
  clusters and text-cluster pairs at every size from 200 up.
- Control world (clicks through the shelf only): MIPS bias is zero and the MSE ratio to IPS grows
  from 1.0 to 42.6, the paper's result (1.38 to 12.38 in its own world).
- Under the engine's pool rule 69% of the target's probability has no logging support and every
  estimator is biased; IPS looks precise (largest weight 21) and is 73% low. The symptom is the
  mean weight, 0.31. Consequence, now written down: the store's logs support off-policy evaluation
  of policies that re-order the logged pool, not of policies that retrieve other items.
- A mistake found on the way: the first version scaled the click probability of the j-th action
  by 1/j (a helper that reads columns as slate positions). The control world exposed it; all
  numbers above are from the corrected run, and a test pins the reward model.
- Open: marginal weights estimated from data (the paper's section 3.3), a doubly robust estimator
  at this scale, more than one seed. Ticked as a sub-item.

**Constrained policy learning from a log (2026-12-26, simulated data).** The third sub-item.
The constrained preset of Stage 7 did not reach its floor, so this takes the problem on directly:
the most clicks per session subject to two floors on what is shown (at least 40% long-tail items,
at least 65% categories new to the session), learned from 20,000 logged sessions.

- Built: `reco/rl/constrained.py` (Algorithm 2 of Le, Voloshin and Yue, ICML 2019, read from the
  paper: a game between a price per floor and a best-response learner, the duality gap, the
  mixture policy; CQL best responses; one evaluation network with an output per signal), the
  commands `reco rl constrained` and `reco rl constrained-check`, a section on the Lab's
  Reinforcement learning page, the section "Constrained policy learning" in `docs/rl.md`, and
  section 10 of `docs/report.md`.
- Checked against a known optimum: on random tabular problems the game with exact steps reaches
  the optimum of the linear programme, and with the step size of Theorem 4.1 the gap is below the
  omega the theorem promises (`tests/unit/test_rl_constrained.py`, 14 tests).
- **A sign error in the paper's printed algorithm.** The update as printed lowers the price of a
  broken constraint: on the tabular problem that price falls below 1e-6 and the gap stays above 1.
  The paper's own text and proof have the price player maximise, which is the other sign. The
  implementation uses the other sign; `as_printed=True` reproduces the printed one in a test.
- **How well the log evaluates a constrained signal** (`reco rl constrained-check`, about 9
  minutes): right for the logging policy, too high for every policy that is paid for a signal
  (up to +8.7 points on the long-tail share and +2.6 on the new-category share with the features
  used; +12.8 and +7.5 with candidate features alone). A policy paid to show new categories uses
  them up, so its own sessions reach states the logged sessions rarely did.
- Measured, three seeds (mean, 95% Student-t interval; true values from the simulator):

  | Policy | Clicks per session | Long-tail share | New-category share | Floors met |
  |---|---|---|---|---|
  | Logging policy | 0.292 | 16.1% | 52.2% | 0 of 3 |
  | Clicks only | 0.353 [0.341, 0.365] | 9.9% | 50.3% | 0 of 3 |
  | Mixture learned from the log | 0.351 [0.349, 0.354] | 34.3% (the log said 40.9%) | 63.0% (65.7%) | 0 of 3 |
  | Floors corrected once | 0.344 [0.342, 0.346] | 40.2% | 65.0% | 2 of 3 |
  | Simulator as evaluator | 0.343 [0.331, 0.354] | 40.9% | 65.4% | 3 of 3 |

  The log calls the first mixture feasible in all three seeds and it misses the long-tail floor
  by 5 to 6 points in every one. One correction of the floors by the measured overstatement lands
  on them (within measurement error in 2 of 3 seeds, 0.3 points short in the third). The first 24
  points of long-tail share cost no measurable clicks; meeting both floors costs about 3%.
- A floor counts as met when its measured slack is not more than two standard errors below zero
  (`FLOOR_Z`); the strict count is kept in the result file.
- Deviations: step size 1.0 and price bound 0.5 set by hand and 20 rounds, not the theorem's
  values (thousands of rounds), so the gap had not closed to omega in the runs from the log
  (0.010 to 0.013 against 0.005) and the theorem's guarantee is not claimed; CQL in place of
  fitted Q iteration; the gap is computed every 5 rounds. RCPO (Tessler et al., ICLR 2019) was
  read and not built: it learns online.
- Cost: 43 minutes a seed on the CPU, 104 to 122 network fits each.
- Open: one simulated world and one logging policy; the correction uses the simulator where a
  store would need an online test; the engine does not serve a per-session mixture, so nothing
  here is served. The floors are illustrative ("Needs the user" item 20).

### Stage 12: Polish and launch (started 2026-12-25)

Written so far: `docs/architecture.md` (the shape of the system, a request step by step, a
component map of the library, the API and the web app, the rules the code holds to and where each
is enforced, the main decisions with their reasons, what runs where, what is not built). Checked
against the code when written: module and route lists, table names, exploration settings, ranker
features, re-ranker and preset names, what the API actually uses (Valkey is started but unused).
Not re-verified line by line: the one-sentence summaries of each package. The parts still in
progress are marked. Open: the README in its final form (it needs the final result tables), model cards as
documents, the demo video, the accessibility and performance pass, the clean-clone run.

Phone-width pass (2026-12-25 evening). Method: each page loaded in a same-origin frame 390 px
wide inside the running site (Chrome would not resize its window), measuring the document's
scroll width against its visible width; 28 pages at 390 px, then nine at 340 px (a 320 px
viewport, the smallest phones). Found and fixed, all verified at zero sideways scroll afterwards:

| Page | Sideways scroll before | Cause | Fix |
|---|---|---|---|
| Product page | 80 px | A grid with no column below `lg` grows to its content | One explicit `minmax(0, 1fr)` column, `min-w-0` on both halves |
| `/lab/llm` | 409 px | Same grid cause in the Lab layout, plus a visually hidden header label escaping the table's scroll box | Explicit column in the Lab layout; table scroll boxes are now the containing block (also leaderboard, compare, document tables, chart data tables) |
| `/lab/assistant` | 38 px | Starter prompts could not wrap | They wrap now |
| `/lab` | 48 px | The heading's longest word was wider than the screen | Smaller heading on phones, long words may break |
| Every page at 320 px | 17 px | Header icon row too wide | The Lab switch shows its icon only below 360 px (it keeps its accessible name) |

Also checked by hand in the browser the same evening: search, a department listing, wishlist,
compare, checkout with the demo wallet through to the order page, and the light theme on the home
page, a product page and a Lab document. Not done: a real phone or a touch device, Lighthouse, an
automated visual-regression run, a screen reader pass.

Contrast and automated accessibility rules (2026-12-25, about 21:00). Two checks were added and
both pass:

- `tests/unit/test_design_contrast.py` (14 tests, in CI): WCAG contrast of every design-token pair
  the components may combine, both themes, plus scans of the components for combinations the
  tokens cannot guarantee.
- `apps/web/e2e/a11y.spec.ts`: axe-core 4.14.1, WCAG 2.x A and AA rules, 13 pages x 2 themes x
  desktop and phone = 52 scans, all without a violation after the fixes below. The whole
  end-to-end suite (shopping flow, keyboard, accessibility) ran afterwards: 59 passed, 2 skipped
  (the keyboard test on the phone project), 1 timeout that was the scan's own unbounded idle wait
  (now bounded; the 52 scans then passed in a separate run).

What the checks found, all fixed:

| Finding | Measured | Fix |
|---|---|---|
| Green, red and amber badges on a card (light theme) | 4.12:1, 4.12:1 and 4.28:1 at worst; the fill was the status colour at 12% over whatever was underneath | Opaque wash tokens per status; 4.68:1 or better on every surface |
| Tertiary text on `surface-2` (light) | 4.42:1 | `--ink-3` `#6b6c76` to `#686973` (4.62:1) |
| Success text on `surface-2` (light) | 4.497:1 | `--success` `#0f7b4f` to `#0e794e` (4.62:1) |
| Accent button on hover (light) | label 4.37:1, because the hover made the fill lighter | An opaque, darker hover colour (6.11:1) |
| "Photo unavailable" glyph | a grey written into the component, 2.6:1 | A token at 3:1 or better on the image well in both themes |
| Product tile link on phones | the link's box ran 21 px below its tile over the pagination buttons (the two-line clamp was on the heading, not the link); axe reported the buttons as partly covered | The clamp is on the link |

Limits, stated plainly: accent text on `surface-2` is 4.37:1 in the light theme and stays so (the
accent is the owner's colour); a test forbids that combination in the components instead. Four
light-theme chart colours are below 3:1 on white; the palette validator calls that a warning that
needs a legend and a table view, and every chart has both. An automated scan does not cover hover
and focus states, open menus and dialogs, or a screen reader. Still not done for the Stage 12
"accessibility and performance pass" line, which therefore stays unticked: Lighthouse, a
visual-regression baseline, a screen-reader pass.

Demo mode and browser tests in CI (2026-12-25, about 21:30). A clean clone has no catalog (the
dataset is not committed), so until now the store could not be started from the repository alone
and the browser tests could not run in CI. `reco serve demo` runs the whole API over a made-up
catalog; `docs/demo.md` describes it and says what it is not (a result).

- Built: `reco/data/synthetic.py` (the generator moved out of `tests/conftest.py`, plus the demo
  dressing: names that follow the category, ten drawn placeholder pictures as `data:` addresses,
  generated reviews), `apps/api/recoapi/demo.py` (assembles the app: 240 products, 600 generated
  shoppers, ten classical models fitted at start-up, a throwaway SQLite file, six demo shoppers),
  the `reco serve demo` command, a notice on every storefront page while the API reports
  `dataset_version: "synthetic"`, `apps/web/e2e/store.ts` (the three values the browser tests need
  to know about the catalog), and an `e2e` job in CI.
- Measured: building the dataset 2.0 s and fitting the ten models 1.8 s on this machine. Browser
  suite against the demo store on a production build of the storefront: 60 passed, 2 skipped (the
  keyboard test on the phone project). The same suite against the real catalog: 60 passed, 2
  skipped. Python: 8 unit and 6 integration tests for the demo; the full `-m "not train"` suite
  passes.
- Found on the way, and what was done: (1) the generated dataset has a pair on one shelf while the
  catalog puts its halves on sibling shelves, so the complement model, which never pairs two items
  of one product type, discarded every planted pair (0 of 240 recovered): the demo fits its models
  on the catalog's shelves. (2) With exactly one companion per product, a bundle vanished whenever
  exploration left that item out: `make_dataset(extras=0.5)` adds a third item to half the baskets
  (the default, 0, leaves the test dataset exactly as it was; a test pins that). (3) The
  generator's prices (5 to 53) made cheap products unable to anchor a bundle under the 1.5x add-on
  ceiling: the demo's prices sit in a band of 19.99 to 43.99. After these, 117 of 120 product
  pages tried had a bundle offer and a new visitor gets home-page bundle deals. (4) A probe of 720
  requests from one visitor hit the per-visitor rate limit (600 a minute) and looked like missing
  bundles; nothing was wrong with the store.
- CI: the first run of the `e2e` job passed 59 of 60; the keyboard test read a focus style in the
  same frame as the key press and saw the start of a 0.01 ms transition (never seen locally). The
  test now waits two painted frames before reading. The next run (`21e6fe6`) is green on all four
  jobs. Demo mode was also run from a fresh clone in a scratch folder with no `data/` and no
  `artifacts/` (same virtual environment): it served home rails, bundles, search and a cart, and
  wrote nothing into the clone.
- Open: a clean-clone run on a second machine is still the Stage 12 item and stays unticked.

Lighthouse (2026-12-25, about 22:00; Lighthouse 13.9.1, production build of the storefront against
the real catalog). The machine was training on the GPU and running the RL studies on about half
its CPU threads throughout, and the mobile profile throttles the CPU four times on top, so the
performance scores are pessimistic and vary between runs; they are to be measured again on a quiet
machine. Accessibility and best practices do not depend on load.

| Page | Profile | Performance | Accessibility | Best practices | LCP | TBT | CLS |
|---|---|---|---|---|---|---|---|
| Home | mobile | 87 to 89 (2 runs) | 100 | 100 | 0.8 s | 460 to 510 ms | 0 |
| Listing | mobile | 61 to 71 (3 runs) | 100 | 100 | 3.0 to 3.9 s | 640 to 1,660 ms | 0.006 |
| Product | mobile | 85 and 87 (2 runs, after the fixes) | 100 | 100 | 3.3 s | 240 to 330 ms | 0 |
| Home | desktop | 100 | 100 | 100 | 0.2 s | 20 ms | 0 |
| Listing | desktop | 100 | 100 | 100 | 0.8 s | 10 ms | 0.001 |
| Product | desktop | 97 to 99 | 100 | 100 | 1.0 s | 0 to 100 ms | 0 |

The plan's gate is 90 or more for performance and accessibility on these three pages.
Accessibility meets it everywhere; performance meets it on desktop and not yet on mobile, so the
Stage 12 line stays unticked. What the runs found and what was done:

| Finding | Before | Fix | After |
|---|---|---|---|
| Listing: heading levels skipped from the page title to the tiles | accessibility 98 | a level-2 heading for the grid (also on the wishlist) | 100 |
| Product: the footer moved when the product arrived | CLS 0.088 (desktop) | the loading state is a screen tall, so the footer starts below the fold | 0 |
| Product: the main photo was requested only after scripts, session and product had loaded | mobile LCP 4.1 to 4.2 s, performance 64 to 79 | a visitor-free `GET /v1/items/{id}/summary`; the web server puts a `<link rel="preload">` for the photo in the HTML, and the product's name in the page title | LCP 3.3 s, performance 85 to 87 |
| Listing: first-row photos were lazy | load delay about 0.9 s | the first four tiles of a grid load at once | not separable from the load noise yet |
| Photo host needs a fresh connection | | optional `NEXT_PUBLIC_IMAGE_ORIGIN` adds a preconnect | |

Visual regression (2026-12-25, about 22:10). `apps/web/e2e/visual.spec.ts` compares the first
screen of six pages (home, a listing sorted by price, a product, cart and checkout with one
product, the Lab; plus the home page in the dark theme) with committed baselines, at desktop and
phone size: 14 pictures per operating system. The baselines are of the demo catalog, the only one
whose pictures may be committed; recommendation rails are masked because they are sampled.
Measured: the Windows set was compared three times after its creation, once across a restart of
the demo server (a new database and new samples), with no difference above the 1% threshold. The
Linux set was made by a manual run of the CI workflow (`update_visual`), which also compared it in
the same run; it was downloaded, looked at and committed. CI compares against it from the next
push on. Not covered: any page below its first screen, hover and open-menu states, the real
catalog.

The first baseline showed a defect that is also in the real store: the product breadcrumb named
the department twice ("Home > Video Games > Video Games > Nintendo Switch > Consoles"), because a
category path starts with its department (384 of 384 products sampled across the eight
departments). The breadcrumb now starts below the department. Verified on the real store.

Left as they are, with reasons: SEO scores 63 because the site sends `noindex, nofollow` on
purpose (a research demo over a dataset-derived catalog should not be indexed); the product page
shows 91 only because its metadata now streams into the body, where the audit does not look, and
the tag is still sent. Photos are about 500 px wide for tiles shown at 170 to 260 px: the image
host has no documented resizing interface, so no smaller variant is requested (changed on
2027-01-01, see below: the host does answer sized addresses, and they are now used). Mobile blocking
time on the listing page (24 tiles and the filter bar hydrating) is the main remaining cost and
has not been profiled on a quiet machine.

Lighthouse on a quiet machine (2027-01-01, 12:24 to 13:05; Lighthouse 13.9.1 through `npx`,
headless Chrome, its default simulated throttling; production build served by `next start`
against the local API on the real catalog; nothing else running). Pages: `/`, `/c/10`
(Computers & Accessories), `/p/12007`. Three mobile and two desktop runs per page and step; the
reports and the script are in `artifacts/ops/lighthouse/2027-01-01` (before) to `2027-01-01-e`
(the committed code). Performance score:

| Page | Profile | Before (code of `2bd70ef`) | After |
|---|---|---|---|
| Home | mobile | 99, 99, 99 | 98, 99, 99 |
| Listing | mobile | 82, 83, 84 | 93, 94, 89, 94, 94, 94, 93, 94 (eight runs, median 94) |
| Product | mobile | 84, 92, 91 | 94, 93, 94 |
| Home | desktop | 100, 100 | 100, 100 |
| Listing | desktop | 100, 100 | 100, 100 |
| Product | desktop | 100, 100 | 99, 100 |

Accessibility and best practices are 100 in every run, before and after. The machine alone was
worth a lot: the listing measured 61 to 71 on 2026-12-25 while the machine was training (table
above) and 82 to 84 today before any change.

The listing on mobile, step by step (each step keeps the ones before it):

| Step | Performance | LCP | TBT | CLS |
|---|---|---|---|---|
| Before | 82, 83, 84 | 3.6 to 4.2 s | 180 to 260 ms | 0.087 in two runs of three |
| Sized photos, a preconnect to the photo host, the listing's name from the web server | 84, 79, 87 | 3.6 to 4.2 s | 210 to 330 ms | 0.002 to 0.006 |
| No preloaded monospace font, no animation library, the session asked for from the document, the grid drawn from a deferred copy, the first two photos at high priority | 90, 90, 88 | 3.4 to 3.7 s | 80 to 140 ms | 0.006 |
| The first page of products and its first two photos asked for from the document | 94, 95, 94; then the committed build as in the table above | 2.9 s (3.3 s in the run that scored 89) | 90 to 170 ms | 0 to 0.006 |

What each change is, and what it measured:

- **Sized photos.** The photo host answers `..._SL320_.jpg` with the photo at most 320 pixels
  wide and never enlarges (checked with HEAD requests: one photo is 87.6 kB at 1,500 pixels,
  37.5 kB at 800, 10.1 kB at 320). `lib/photo.ts` writes a `srcset` from 96 to 1,500 pixels for
  the address shapes the catalog has; tiles, thumbnails and the main product photo pass `sizes`.
  Photo bytes on the listing went from 370 kB to 217 kB and a tile photo is 5 to 20 kB. The rule
  is read off the host's answers, not off documentation, so the stored address stays in `src` and
  a sized address that fails is tried once more at the plain one. The product page's preload uses
  the same `srcset` (product mobile LCP 3.1 to 3.3 s became 2.8 to 2.9 s).
- **The listing's name comes from the web server.** The title and breadcrumb used to change when
  the browser's copy of the catalog tree arrived and pushed the grid down (CLS 0.087). The web
  server now reads them from the API (no visitor involved) and the tab shows the category's name.
  A side effect: the listing's SEO score reads 91 instead of 63, for the reason given above for the
  product page (the tag is still sent).
- **Fewer bytes ahead of the products.** Geist Mono was preloaded on every page and the shop pages
  show no monospaced text (70 kB). The Motion library drove one animation, the rail's fade and
  8 px rise; that is now CSS started by an IntersectionObserver (`useRevealed`), and the package
  is removed (scripts on the listing 311 kB to 271 kB, 21 files to 19). **Deviation from the
  plan's stack table**, noted there.
- **The session request starts from the document.** Every request waits for `GET /v1/session`.
  A one-line script in the head starts it before the page's scripts arrive
  (`lib/session-start.ts`); the first session query takes its answer. In the reports it now
  starts at 30 to 90 ms instead of after the scripts (214 ms on this machine, seconds on a phone).
- **The grid is drawn from a deferred copy** (`useDeferredValue`), so React builds the 24 tiles in
  slices. The longest task on the listing was 185 ms (simulated) and is gone.
- **A plain listing's products are asked for from the document.** On a department or category
  page without filters, sort or page in its address, a second script (`lib/listing-start.ts`)
  waits for the session, asks for the first page of products and then for the photos of the first
  two tiles. The listing's first request takes that answer only if it is exactly the same
  request (both are built by `lib/listing-request.ts`), within a minute, and once; anything else
  fetches as before. Checked in a browser on both catalogs: one products request per page load,
  24 tiles, and no early request on a listing with `?sort=`. So the request is logged once, as
  before.

Read with care:

- **One of the eight final mobile runs of the listing scored 89** (and one of three at the step
  before scored 88). In both, Lighthouse's simulated first paint was about 2.0 s where the other
  runs have 0.9 s, while the paint the browser itself recorded was no later than in the other
  runs (0.49 s against 0.40 to 0.59 s). My reading, not checked against Lighthouse's source: the
  score is simulated from an unthrottled trace of a local server, in which the scripts have
  already run before the first frame, and in some runs the simulation counts their download as
  holding that frame back. The gate is read on the median here (94); a reader who wants every run
  at 90 should count it as not met on that page.
- The scores are simulated for a slow phone from a trace on this machine over HTTP/1.1
  (`next start`). A deployment differs (HTTP/2, a real network between the web server and the
  API), and nothing here measures it.
- The early products request helps a first visit to a plain listing. A listing opened with a
  filter, and any later page in the same visit, work as before.

Also done: `npm test` (Node's test runner, 15 tests of `lib/photo`, `lib/session-start` and
`lib/listing-start`, which run the inline scripts against stand-ins for the browser) and a CI
step for it. Checks after the changes: lint, typecheck, build; Playwright on the production build
against the demo catalog, 72 passed and 2 skipped (the keyboard tests on the phone profile, as
before), which includes the visual baselines and the axe rules; a rail's entry animation checked
in a browser (transparent until scrolled to, then shown).

**The recorded tour (2027-01-01, 14:20 to 14:43).** `apps/web/tour/record.mjs` (`npm run tour`)
drives the installed Chrome through the running site and records it: home rails, a misspelt
search, a product page, cart, simulated checkout, Lab mode, a stored shopper, the inspector, a
policy switched for one surface, side by side, the dark theme; on the real catalog also the test
leaderboard. Thirteen captions (fourteen on the real catalog) are drawn into the picture by a bar
that exists only in the recorder's browser, and written as a WebVTT track.

| Run | Length | `tour.mp4` (1920 x 1080, 25 fps, H.264) | `preview.gif` (five scenes, 2x, 760 px) |
|---|---:|---:|---:|
| Demo catalog | 98 s | 8.4 MB | 24 s, 1.88 MB |
| Real catalog (stays local) | 106 s | 14.2 MB | 2.84 MB |

- **Committed:** the recorder, its tests, and the demo-catalog preview as `docs/media/preview.gif`
  at the top of the README. **Not committed:** both videos and everything of the real catalog
  (`artifacts/tour/`, `artifacts/tour-real/`). Publishing a video is "Needs the user" item 26.
- **No new download.** Playwright's video recorder asked for its own ffmpeg build, so the frames
  are taken from Chrome's screencast and encoded by the ffmpeg already on this machine (9.0).
- **A timing fault found by measuring.** A frame list with a duration per picture gave a video of
  102.0 s for a recording of 97.8 s once a frame-rate filter was applied, so the captions ran up
  to 4 s ahead of the picture at the end; without the filter it was 97.9 s. The list now names
  one picture per 1/25 s and carries no durations: 97.84 s for 97.8 s, measured with `ffprobe`
  (`tour/captions.mjs`; six unit tests, in `npm test` and so in CI).
- The first preview was the whole walk (49 s, 3.2 MB), above the 2 MB limit the repository's
  commit check puts on any file. The limit was kept and the preview became a cut of five scenes.
- Looked at: contact sheets of frames from both videos and from the preview (every scene, the
  caption readable in both themes after a border was added, "Ranked by Most popular" after the
  switch, the leaderboard on its Test tab with 0.0159 for `ltr`). Not done: nobody has watched a
  video from start to end at speed, and no sound or narration exists.

**What a screen reader is given (2027-01-01, 14:44 to 14:57).** The open sub-item was "a
screen-reader pass". What can be done without ears was done: each page was read from the
accessibility tree (titles, headings, landmarks, alt texts, live regions, axe's structural rules,
and the product page's controls with a keyboard), the faults were fixed, and the reading became a
browser test, `apps/web/e2e/reading.spec.ts` (4 tests; 15 pages).

Already right when read: one h1 and no skipped heading level on every page, a title per page, a
skip link as the first stop, named navigations (Departments, Breadcrumb, Pagination, Lab, three
in the footer), rails as regions named by their heading, the stars backed by a sentence ("Rated
4.5 out of 5 from 173 ratings"), a bundle's three prices labelled, the rating chart a table with
a caption, decorative tile photos with empty alt and the product's own photo with its name.

Found and fixed:

| Fault | Where | Fix |
|---|---|---|
| Closing the cart drawer left focus on `<body>` when it was opened from the add-to-cart sheet (its opener no longer exists) | `cart-drawer.tsx` | the sheet hands over the button that added the item |
| The same when the drawer was opened from the header's cart button: the drawer is opened from a store, not by a trigger, and the dialog library returns focus only to a trigger. Found by the new test, not by reading | `lib/store/ui.ts` | the store remembers the control that had focus; the header's cart button is the fallback |
| The star chart counts the ratings in this store's data (median 117 an item), the average and count above it are the source's figures over all ratings (median 1,950); they agree for 31 of 48,000 items and the chart's own mean differs from the printed average by 0.24 on average | `app/p/[id]/reviews.tsx` | a line under the chart says which is which, whenever the two counts differ |
| "1 ratings" in the chart's read-out | same | singular |
| The demo catalog's star counts were drawn independently of the average (3.0 printed over a chart of five-star ratings) | `reco/data/synthetic.py` | `demo_histogram`: counts whose mean is the average to within 0.5 / count; unit-tested |
| The demo notice was outside every landmark (axe's `region` rule) | `shell-extras.tsx` | it is an `aside` named "Demo catalog" |

Checks: lint, typecheck, build; the whole Playwright suite on the production build against the
demo catalog: 77 passed, 3 skipped (the two keyboard tests and the new focus test on the phone
profile) and 2 failed, both the visual test of the home page looking for the notice under its old
role; after that one line was changed the visual file passed (12 of 12, baselines unchanged).
`reading.spec.ts` on the real catalog, 4 passed; the line
under the chart seen on a real product page (14,603 against 248,127). **Not done, and not
claimed:** a session with a screen reader ("Needs the user" item 27).

**2027-01-01: the pipeline from a clean clone, on a second machine (Colab).** One script,
`scripts/clean_clone_run.sh`, run in a fresh Colab VM (T4, 8 virtual CPUs, 50 GB of memory, Linux)
on a fresh `git clone` of commit `7613e78`; nothing was copied from the laptop. Log times are UTC
(local time is 5 h 30 min later).

| Stage | Started | Took |
| --- | --- | --- |
| install (`uv sync --frozen --group train`; torch 2.14.1 from the CUDA 12.6 index replaced the CPU build) | 12:31:39 | 42 s |
| `reco data all` (ratings, candidates, metadata stream, build) | 12:32:21 | 11 min 55 s |
| `reco data validate` | 12:44:16 | 6 s |
| classical models, `reco eval run` (tuned settings from `configs/models/`) | 12:44:22 | 19 min |
| neural, one trial: sasrec, gru4rec, sasrec_sampled, sasrec_gbce, hstu | 13:03:24 | 2 h 43 min |
| neural, four trials: twotower, bpr | 15:46:42 | 1 h 14 min |
| summary | 17:00:28 | |

The neural stages shared the GPU with up to six workers of the full-catalog RL studies, so their
durations are not timings of the models.

- **Data: the same.** Dataset version `41a308703b3f` on both machines; 48,000 items, 919
  categories, 986,359 users, 9,369,167 interactions on both. The catalog was rebuilt from the
  source files, not copied.
- **Evaluation: the same users.** The `random` row is identical to six digits (0.000102, 0.000183,
  0.999958), so the user sample, the split and the exclusion of seen items agree.
- **Classical models** (test NDCG@10, recall@10, coverage@10; laptop in brackets where it differs):

| Model | Colab | Against the laptop |
| --- | --- | --- |
| `popular` | 0.004014, 0.005918, 0.000313 | identical to six digits |
| `trending` | 0.007341, 0.013232, 0.000271 | identical |
| `category_popular` | 0.005536, 0.008484, 0.002188 | identical |
| `als` | 0.006162, 0.010187, 0.067437 | identical |
| `itemknn` | 0.006471, 0.010392, 0.695562 | accuracy identical; coverage 0.695458 |
| `rp3beta` | 0.008150, 0.013003, 0.686833 | accuracy identical; coverage 0.686792 |
| `copurchase` | 0.007627, 0.012120, 0.339021 | 0.007635, 0.012132, 0.338750 |
| `ease` | 0.007462, 0.011874, 0.241958 | 0.007470, 0.011879, 0.241583 |
| `category_affinity` | 0.002092, 0.003522, 0.571271 | 0.003064, 0.005069, 0.563042 |

  Eight rows agree to the four digits the documents print. The differences in the last four are
  equal scores at the top-k cut, which the evaluator resolved by whatever `argpartition` returned
  on each machine. `category_affinity`, where thousands of items tie, differed by a third. That was
  a fault in the evaluator, found by this run and fixed the same day (note at the end of Stage 2);
  the Colab clone ran the code from before the fix.
- **Neural models** (one fit each on a different GPU; the laptop's 95% interval on NDCG@10 in
  brackets):

| Model | Colab NDCG@10, recall@10, coverage@10 | Laptop | Inside the interval |
| --- | --- | --- | --- |
| `sasrec` | 0.0127, 0.0202, 0.125 | 0.0127 [0.0121, 0.0133], 0.0207, 0.176 | yes |
| `hstu` | 0.0124, 0.0201, 0.163 | 0.0124 [0.0118, 0.0131], 0.0196, 0.167 | yes |
| `sasrec_gbce` | 0.0120, 0.0196, 0.118 | 0.0121 [0.0115, 0.0127], 0.0195, 0.131 | yes |
| `gru4rec` | 0.0114, 0.0178, 0.154 | 0.0112 [0.0106, 0.0118], 0.0177, 0.100 | yes |
| `sasrec_sampled` | 0.0111, 0.0175, 0.080 | 0.0124 [0.0118, 0.0130], 0.0198, 0.196 | **no, below** |
| `twotower` | 0.0104, 0.0169, 0.211 | 0.0104 [0.0098, 0.0109], 0.0170, 0.131 | yes |
| `bpr` | 0.0078, 0.0128, 0.140 | 0.0078 [0.0073, 0.0083], 0.0126, 0.141 | yes |

  Six of seven are inside the laptop's interval. Training on a GPU is not bit-reproducible across
  cards, and early stopping then picks a different epoch: the Colab log has the best validation
  epoch of `sasrec_sampled` at 4 and of `gru4rec` at 7, the laptop's result files record 10 and 4
  epochs. Accuracy is stable to
  that for six models; coverage is not (0.100 against 0.154 for GRU4Rec, 0.131 against 0.211 for
  the two-tower model), and the sampled-softmax SASRec loses a tenth of its NDCG. What this says
  about the report: with one fit a model, the order of sasrec_sampled, sasrec_gbce and hstu is not
  settled (the report says so already), and the coverage column of the neural rows is one draw.
- **Not in the run:** Mult-VAE, LightGCN, the two learned rankers, the text and image embedding
  models, the semantic-ID retriever, the complement model and everything of Stages 6 to 11. The
  plan item is ticked for what ran; a sub-item stays open for the rest.
- The Colab files are still in the VM (`/content/rs`, log `/content/cc.log`; a copy of the
  evaluation files as they were at the end of this run in `/content/cc_eval`). The same VM now
  tunes the neural models with ten trials each (Stage 4 item "same-budget tuning").

**2027-01-02: the Colab VM was lost after 16 hours; what that cost and what changed.** At 09:44
local (04:14 UTC) the terminal of the GPU VM showed "[disconnected]"; reconnecting attached a new,
empty VM (6 minutes old at 04:22 UTC). Colab gave no reason. The VM had run since 17:43 on
2027-01-01, inside the 24 hours a Colab Pro VM may live. The disconnect fell in the two minutes in
which Docker Desktop was started on the laptop for a browser check and C: dropped from 11.0 to
1.3 GB; whether the two are connected is not known.

- Lost: the GRU4Rec tuning (two of ten trials done), two full-catalog RL cells that finished
  after the last download (08:19) and the hours the running cells had done, the clone with its
  data build and logs, and the three helper scripts that existed only in the VM.
- Not lost, because a zip had been downloaded after every finished model: tuned SASRec, tuned
  HSTU, 21 RL cells, the finished ratio study, every log up to 08:19.
- Changed: the helper scripts are in the repository (`scripts/colab/`: tuning loop, watchdog,
  status, pack); a small file can be put into a VM from the laptop through the page (the 21 cells
  went back this way and the studies read them instead of computing them again, which saves about
  a day of one GPU worker); the tuning is split between the VM (`gru4rec`, `sasrec_gbce`,
  `sasrec_sampled`) and the laptop's GPU (`bpr`, `twotower`, `multvae`, into
  `artifacts/tuning-stage/`), which is the same search on either machine because the random
  search is seeded and no fit comes near the 90-minute limit. **The laptop half was given up the
  same hour** (next bullet); all seven models are tuned in the VM.
- **Why the laptop's disk empties under load, measured at last.** Two starts of the laptop tuning
  took C: from 10 GB to about 1 GB free. A guard script (`scripts/local/disk_guard.ps1`: free
  space, size of `pagefile.sys`, committed memory, every ten seconds; stops the job under 2 GB)
  recorded the second one: committed memory crossed the commit limit (35.4 of 35.7 GB) when a
  torch unit test started next to the tuning, and `pagefile.sys` grew from 19.46 to 28.97 GB
  between two readings. So Windows extends the pagefile in one step of 9.5 GB, not by what is
  needed. The figure Windows reports through WMI lagged (20.4 GB), which for half an hour made
  it look as if the pagefile was not the cause; that wrong sentence was in `CLAUDE.md` and
  `PICKUP.md` for one commit and is corrected. The deeper cause is 15 GB of committed memory that
  no process owns (28 GB committed with 11.8 GB of private bytes and 1.6 GB of kernel pools,
  nothing running), present since a day of CUDA jobs; its owner was not identified. A restart
  clears it ("Needs the user" item 28).
- Correction to earlier notes: the full-catalog studies have 36 cells, not 33 (the mode study has
  six: SQN and SAC, three seeds each).
- **Found while planning the split: the clean-clone run of 2027-01-01 trained the two-tower model
  without its text features.** The script made the text vectors in a later stage, and the trainer
  falls back silently apart from one log line ("text features off"). Its row in the note above
  (0.0104, recall 0.0169, coverage 0.211) is therefore a different model from the laptop's
  (0.0104, 0.0170, 0.131): the same accuracy to four digits with four trials each and the same
  seed, and a wider coverage without the text. That comparison was not planned and is one run per
  side; it says only that on this split the text features did not show in NDCG@10. The script now
  makes the vectors before the two-tower model (`35e8ba0`); the sub-item "the rest in the same
  way" stays open and will include the two-tower model trained as the repository's was.

**2027-01-02: the memory that belonged to no process was Chrome's, for the connected Colab tab.**
The logger started at 11:55 (`scripts/local/commit_watch.ps1`) showed the unowned part of the
commit total growing steadily with the laptop idle: 18.21 GB at 11:55, 19.36 at 12:50, 20.03 at
13:15, against a limit of 35.18 GB, so a second pagefile step of 9.5 GB was about three hours
away. What was ruled out first: GPU memory (the adapter's counters showed 0.9 GB), WSL (no
distribution running), kernel pools (flat at 1.5 GB), Chrome's main process. What pointed at the
cause: one Chrome renderer process (started 17:35:45 on 2027-01-01) had 8,536 handles where the
other Colab tabs' processes had under 700, and the number rose by eight every 45 seconds. The
page of the GPU tab reported its own start as 17:35:48, so the process is that tab's.

A new script, `scripts/local/section_census.ps1`, reads every process's handle table and adds up
the sections that are backed by the pagefile (sizes only, no contents; reserved sections left
out). Result at 13:07: that process held 7,957 sections, 15,819 MB, almost all of 2 MB; two
minutes later 7,974 sections and 15,846 MB (eight or nine a minute, 0.8 GB an hour, which over
the 19.5 hours since the tab was opened is the 15.8 GB). All other processes together held under
1.2 GB. In the same two and a half minutes the page made 26 requests to the VM: 13 for its
resources and 13 for a settings file, each pair every eleven seconds. That the blocks are the
buffers of these requests is an inference from the rate (10.7 requests against 8.4 blocks a
minute), not something measured; what is measured is which process holds them and that they go
when the tab leaves Colab.

What was done, in this order, with the VM's jobs running throughout (they are started with
`nohup` and the terminal is a tmux session of the VM: checked, every job ignores the hangup
signal and has the tmux shell or init as parent): the same notebook address was opened in a new
tab; it stayed at "Connecting / Resuming execution" while the keep-alive cell of the old tab ran
and attached by itself within a minute of that cell ending (`touch /content/stop`); its Terminal
panel showed the same tmux session; a keep-alive cell and a download cell were added there and
the keep-alive started (Colab asked again whether to run a notebook loaded from GitHub); the old
tab's notebook was downloaded (`artifacts/colab/notebooks/01_data_stream_filter__gpu-vm2__20270102-1315.ipynb`)
and the old tab was sent to the repository's GitHub page. No tab was closed. Twenty seconds later
the old process was gone, committed memory was 16.52 GB instead of 31.90, the unowned part 4.39
GB instead of 19.6, the pagefile 15.25 GB instead of 19.93, and C: had 20.48 GB free instead of
17.48.

Corrections this makes to earlier notes: the note of 2027-01-02 above called the unowned memory
"present since a day of CUDA jobs; its owner was not identified" and offered a restart as the
remedy, and `CLAUDE.md` said "it appeared during a day of CUDA jobs and only a reboot clears it".
The link to the CUDA jobs and the reboot were never measured, and both are wrong: the CUDA jobs
only used up what the tab had left. The two laptop tuning
starts of 10:03 and 10:16 failed because of it, and the request to restart the laptop ("Needs the
user" item 28) is withdrawn. Whether the loss of the first VM at 09:44 has to do with it is not
known: at that moment Docker's start pushed the commit over the limit, and a browser process that
cannot get memory may lose its page; that is a guess and stays one.

Standing consequences: every connected Colab tab grows at this rate, so the VM is moved to a
fresh page before the unowned part passes 8 GB (`CLAUDE.md`, machine constraints; steps in
`notebooks/README.md`, "A page that has been connected for hours"). The laptop's GPU is usable
again under the commit check.

**2027-01-02, 13:33: the tuned GRU4Rec is on the laptop, the third of nine; and a fault in the
adoption check.** The VM's loop finished GRU4Rec at 08:00:03 UTC: ten trials (validation NDCG@10
of the trials on 15,000 users: 0.0113, 0.0117, 0.0121, 0.0118, 0.0123, 0.0118, 0.0116, 0.0119,
0.0112, 0.0121), trial 4 chosen (hidden 256, dropout 0.263, learning rate 0.00267, 4 epochs),
then the refit on training plus validation and the one test reading: NDCG@10 0.0119, recall@10
0.0188, coverage@10 0.135. The one-trial model in the checkout has 0.0112, 0.0177 and 0.100. The
zip (`m3.zip`, 70,646,208 bytes, same size in the VM and in Downloads) is unpacked in
`artifacts/colab/20270102-1333/`: the served model, the training-period model (`pack.sh ...
models` carries it now), every evaluation file and 25 of the 36 full-catalog RL cells. Nothing
is adopted into the checkout yet (all nine together, see the note above on why).

This first complete zip showed that `scripts/adopt_tuned.py` refused a correct training-period
model. The tuning run saves its best trial as that model: a fit stopped early under the search's
limit, so its recorded settings say `epochs: 30` while the settings file says the chosen 4. The
check compared all settings literally, and its tests used a made-up layout in which they agreed.
It now accepts the two ways such a model is made and tells them from anything else: the run's
own best trial (same settings apart from `epochs`, weights of the chosen epoch, and the recorded
validation score equal to the settings file's) or a refit by `reco train refit-train` (exactly
the chosen epochs). Three refusals are tested in addition (weights of another epoch, the best
epoch of another run, a validation row of another fit); 13 tests pass, and on the real folders
the script says GRU4Rec is ready and SASRec and HSTU wait for their refit, which is queued in the
VM. All nine saved training-period models in the checkout record the history the check reads.

**The laptop tunes again since 13:19** (`bpr`, `twotower`, `multvae` into
`artifacts/tuning-stage/`, under the disk guard): with the tab's memory gone, commit is 22.9 of
30.5 GB with the job running and C: has 20.3 GB free. BPR's trials repeat the morning's first
numbers exactly. The VM keeps `sasrec_gbce`, `sasrec_sampled` and `lightgcn`; its second loop
will be shortened before it reaches the models the laptop has done.

**2027-01-02, 13:49: the ablation's "best neural retriever" was not the best one; corrected, and
what has to be built again after the tuning is a script.** A trace of everything that reads the
nine neural retrievers (done to script the rebuild) showed that the ablation study had its second
row fixed to the two-tower policy under the label "Best neural retriever". On the leaderboard
five sequential models score above it (SASRec 0.0127 against 0.0104). The report's first finding
was built on that row: "merging fourteen retrievers adds nothing measurable over the best single
one (0.0092 against 0.0091)".

- `reco/eval/policy_eval.py`: the two single-retriever rows are now chosen when the study runs,
  as the policy with the highest NDCG@10 among the saved validation rows of its kind that the
  engine can serve (fallbacks as before when no row is saved). `reco eval ablation --rows
  "<label>,..."` measures the named rows again and keeps the others from the saved study, which
  must be of the same dataset, user sample and seed; the study file records both now.
- Measured at 13:45 on the same 10,000 test users: the classical row is RP3beta as before and
  came out identical (0.0068, coverage 0.411), which confirms the user sample; the neural row is
  HSTU (the best on validation, 0.0133): NDCG@10 0.0110, interval 0.0099 to 0.0125, diversity
  0.63, coverage 0.100. The merged retrievers have 0.0092 (0.0081 to 0.0103).
- So the finding changes from "merging adds nothing" to "merging does not beat the best single
  retriever; its point estimate is lower, with overlapping intervals". The ranker's row (0.0140,
  0.0126 to 0.0154) stays above both. `docs/report.md` (summary point 1, the table and its
  bullets, with a sentence naming the correction) and `docs/portfolio-entry.md` are corrected;
  the Lab page is rebuilt from the study file. The study before the change is kept as
  `artifacts/eval/ablation.before-best-neural.json`.
- Tests: the choice by validation among servable policies, the kept and the re-measured rows, a
  refusal for another seed and for an unknown label (7 tests in `tests/unit/test_policy_eval.py`).
- `scripts/rebuild_after_tuning.sh` (new): stages `check backup ranker complements exports
  shuffle studies measure pages pack`, and `gru4rec-check` when named. What it found that the
  handover's list had wrong: the ranker `ltr` is the only saved model fitted on the nine (six of
  them) and must be trained again before any study of `for_you`; `reco eval complements` has
  three of the nine in its table (and the stored table lacks the SASRec row); the similar-rail
  studies read none of the nine; `ltr_lite`, the multi-task ranker, the content vectors, semantic
  IDs, the simulator, bandits, OPE and RL are not affected. The script backs up what it replaces
  (git does not hold it) and removes the stored cold-start file first, because that study's
  `--resume` would keep rows of the old models. Its guard stage was tried (it refuses before the
  adoption); the other stages have not run and will first run after the adoption.

**2027-01-02, 13:56: the GRU4Rec check follows the model without training the official one
again.** The official side of `reco train check-gru4rec` does not depend on this project's model,
and this project's side is the evaluator's test score of the served model on the leaderboard's
users, which the model's saved test row already holds (in the saved check the two are equal to
the last digit). `reco train check-gru4rec --ours-only` copies that row in when it belongs (same
dataset, the served model's settings, the same number of users), reads the verdict again and
adds a sentence that the two sides did not have the same tuning budget; the model card shows it.
Tried on a copy of the real check: with the model now in the checkout the result is identical to
the saved one; with the tuned model from the zip the verdict becomes "this project's GRU4Rec is
ahead (1.16 of the official score; the intervals do not overlap)", 0.0119 (0.0113 to 0.0126)
against 0.0102 (0.0097 to 0.0109). That is ten trials against two untuned parameter files, and
the card will say so. The real check file is untouched until the adoption; the rebuild script's
`pages` stage runs the refresh. Tests: 5 for the refresh, one more assertion for the card.

**2027-01-02, 14:14: BPR tuned on the laptop, the fourth of nine; the VM's queue shortened.** Ten
trials in 40 minutes (validation NDCG@10 of the trials: 0.0078, 0.0077, 0.0078, 0.0080, 0.0080,
0.0079, 0.0080, 0.0079, 0.0077, 0.0080; trial 9 chosen: 96 dimensions, 11 epochs). Test: NDCG@10
0.0078 (0.0073 to 0.0083), recall@10 0.0126, coverage@10 0.119. The four-trial model in the
checkout has the same 0.0078 and 0.0126 with coverage 0.141: six more trials bought nothing for
this model, which is a result too. The files are under `artifacts/tuning-stage/` and the adoption
check accepts them. The two-tower model is being tuned there now, with its text features. In the
VM, `sasrec_gbce` had its first trial at 0.0124 (24 minutes a trial), 26 of 36 RL cells were
saved at 14:14, and the second loop was cut to `lightgcn`, the one model the laptop is not doing.

**2027-01-02, 14:39: the new Colab tab does not grow; the old one's growth was that page's.** The
census of the tab that took the VM over at 13:13 (process 23444): 76 MB at 13:16, 139 MB at
13:41, 159 MB at 14:34, then with Colab's Resources panel opened on purpose 188 MB at 14:34:28
and 177 MB at 14:38:28. No growth of the kind the old tab showed (27 MB every two minutes), and
the Resources panel, which I had suspected, is not the cause. The machine's unowned commit stayed
between 4.4 and 4.5 GB from 13:20 to 14:30. What set the old page off is not known; it was 19.5
hours old, had been connected to two VMs, and had a find panel and three side-panel tabs open.
The notes written at 13:16 said every connected tab grows by 0.8 GB an hour and asked for a fresh
page every eight hours; that was one page generalised. `CLAUDE.md`, `notebooks/README.md` and
`PICKUP.md` now say what was measured: watch the log, and when it climbs, run the census.
Colab's panel also showed the account's balance: 155.3 compute units, used at about 2.17 an hour
by this VM (read 14:34). The work left in the VM is about ten hours by my estimate.

**2027-01-02, 14:42: the two-tower model tuned on the laptop, the fifth of nine.** Ten trials in
38 minutes (14:01:55 to 14:39:40), with the text features. Validation NDCG@10 of the trials:
0.0096, 0.0096, 0.0096, 0.0095, 0.0086, 0.0095, 0.0095, 0.0095, 0.0095, 0.0101; trial 9 chosen
(learning rate 0.0030, temperature 0.096, ID dropout 0.15, 10 epochs). Test: NDCG@10 0.0102
(0.0097 to 0.0108), recall@10 0.0168, coverage@10 0.114. The four-trial model in the checkout:
0.0104 (0.0098 to 0.0109), 0.0170, 0.131. The two intervals cover each other, so the search
did not move this model either; the lower coverage is the one visible change. The adoption check
accepts the files (`artifacts/tuning-stage`). Mult-VAE runs on the laptop since 14:39.

**2027-01-02, 14:48: the model cards no longer carry a typed-in ranking.** Looking for sentences
that the tuning could make false, I found three that were false already. The BPR card said
"weaker than the item-to-item models on this data" (its test NDCG@10 is 0.0078; `itemknn` has
0.0065, `copurchase` 0.0076, `rp3beta` 0.0081). The ALS card said "lowest coverage of the
personalised models" (0.067; `lightgcn` has 0.021 and `semantic_ids` 0.038). The LightGCN card
spoke of a small gain over simpler embeddings (0.0072 against BPR's 0.0078, intervals
overlapping: no gain measured). Two more were forecasts ("expect it below the full-softmax
model", "it trails full cross-entropy"), and the semantic-IDs card quoted two numbers of the
cold-start study by hand. Now the fixed notes (`NOTES` in `reco/eval/cards.py`) say what a model
is and where it fails by construction, and two lines are written from the saved files each time
the cards are built: `against_peers` (test NDCG@10 against the models the card is read against,
`PEERS`, with "ahead", "behind" or "the intervals overlap" read from the two 95% intervals; a
peer scored on another number of users is left out) and `on_new_items` (the model's row of
`artifacts/eval/coldstart.json` with its place among the models, for the five models whose notes
speak of new items). A test refuses a decimal number or a ranking word in the fixed notes
(`tests/unit/test_model_card_comparisons.py`, 6 tests). `docs/model-cards.md` and the Lab page
are regenerated from the checkout's current rows; they will be written again after the adoption
by the rebuild script, and these lines then follow the tuned rows without an edit.

**2027-01-02, 14:53: a list of stale numbers for the hand-written documents.** The generated
pages follow the result files; the README, the report and the single-model pages quote numbers
typed by hand, and after the adoption of the tuned models those would stay behind without any
error. `scripts/stale_numbers.py` compares the result files of the backup that the adoption and
the rebuild write (`artifacts/backup/before-tuning`, also under `derived/`) with the ones in the
checkout, as the documents print them (four and three decimals), and lists each line of a
hand-written document that still shows a replaced value: "named" when the line names the model
or the study row (exit code 1), "named?" when the model's file still has the same digits for
another value, "near" when the name is within two lines in prose, "unnamed" for a four-decimal
value that no result file has any more. Rows of a study are matched by their label, so a study
whose rows changed places compares the right rows. Settings and timings are not compared, slice
rows only on request. Tried on a scratch copy of the documents with the three models tuned so
far put in (GRU4Rec, two-tower, BPR): 386 printed values changed, 20 named lines, all of them
the rows of the three models in the README's and the report's tables; 2 unnamed lines, both in
`docs/rl.md` and both coincidences (numbers of the RL study). It is a work list, not a proof: a
number a document derives itself is not found. The rebuild script runs it as its last stage
(`docs`). 5 tests (`tests/unit/test_stale_numbers.py`).

**2027-01-02, 15:16: why a Colab tab eats the laptop's memory, found and fixed in the page.** At
14:57 the census showed the tab that took the VM over at 13:13 growing after all: 177 MB at
14:38, 582 MB at 14:57, then 20 MB a minute (622 MB at 14:59:49, 698 MB at 15:02:58), the old
tab's signature. The note of 14:39 ("the new tab does not grow") was true for its first 80
minutes only. Ruled out by trying: the terminal's focus (blurred at 15:00, no change) and the
Resources panel (opened again at 15:05, no change; its closing at 14:38 coincides with the start,
which proves nothing). A collection forced by allocation in the page freed nothing. Then a log of
the page's requests: every 11 seconds four fetches go to the VM, `/api/colab/resources` and
`/api/contents/content/.config/configurations/config_default` (200, bodies read) and
`/api/contents/root/.gemini/antigravity-cli/settings.json` and
`.../antigravity-cli/cache/onboarding.*` (**404, bodies never read**, also not after 30 s). Two
unread responses a cycle, 10.8 a minute, against 10.7 new 2 MB sections a minute in the census:
each unread response keeps its transfer buffer. The files belong to a Gemini command-line tool
that is not installed in the VM; the page asks for them all the same. **Fix:** a wrapper around
the page's `fetch` that cancels the body of a failed response five seconds after it arrived when
nobody has read it (`scripts/colab/page_fix.js`). Installed at 15:11:09: 880 MB at 15:11:11,
878, 878, 874, 886 MB at 15:15:43 (490 to 497 sections), with the requests still going and 46
bodies discarded. What starts the polling is not known (it was off, or harmless, from 13:13 to
14:38). Not tried: creating the two files in the VM, which should make the page read its
responses, because what the page does with such a file is unknown. `CLAUDE.md`,
`notebooks/README.md` and `PICKUP.md` now carry the cause and the rule: the fix goes into every
Colab page after every load, and the watch log stays the check.

**2027-01-02, 17:47: gBCE SASRec tuned in the VM, the sixth of nine; the classical models from the
clean clone agree with the laptop.** Two things came down in one zip (`m4.zip`, 93,266,055
bytes in the VM and in Downloads, 112 entries, unpacked to `artifacts/colab/20270102-1746/`).

*`sasrec_gbce`, ten trials* (08:00 to 12:08 UTC; 234 minutes of trials). Validation NDCG@10 of
the trials: 0.0124, 0.0118, 0.0117, 0.0118, 0.0123, 0.0124, 0.0124, 0.0120, 0.0124, 0.0124;
trial 9 chosen by the fifth decimal (128 dimensions, 128 negatives, t 0.64, 8 epochs). Test:
NDCG@10 0.0118 (0.0112 to 0.0125), recall@10 0.0189, coverage@10 0.131. The one-trial model in
the checkout: 0.0121 (0.0115 to 0.0127), 0.0195, 0.131. Six of ten settings land within 0.0001
of each other on validation and the test intervals cover each other: for this model, too, the
search found a plateau and not a better model. The adoption check accepts the files.

*The classical models from a clean clone, second run.* The VM's clone (commit `db00247`, which
has the evaluator's tie rule) had no classical models, and its CPU was mostly idle, so `reco
eval run` ran there at 11:40 UTC with three BLAS threads (28 minutes for the ten models).
`scripts/compare_rows.py artifacts/eval/test artifacts/colab/20270102-1746/artifacts/eval/test`,
test NDCG@10 and recall@10 on the same 50,000 users:

| Model | Laptop NDCG@10 | VM NDCG@10 | Agree to | Recall@10 agrees to |
|---|---|---|---|---|
| `random` | 0.000102 | 0.000102 | 6 places | 6 |
| `popular` | 0.004014 | 0.004014 | 6 places | 6 |
| `trending` | 0.007341 | 0.007341 | 6 places | 6 |
| `category_affinity` | 0.000634 | 0.000634 | 6 places | 6 |
| `itemknn` | 0.006471 | 0.006471 | 6 places | 6 |
| `rp3beta` | 0.008150 | 0.008150 | 6 places | 6 |
| `als` | 0.006162 | 0.006162 | 6 places | 6 |
| `category_popular` | 0.005536 | 0.005538 | 5 places | 4 |
| `copurchase` | 0.007635 | 0.007627 | 5 places | 4 |
| `ease` | 0.007470 | 0.007462 | 4 places | 4 |

Every value lies inside the laptop's interval. Seven of ten are the same to six decimal places,
among them `category_affinity`, the row that differed in the first clean-clone run and led to
the tie rule: the rule does on a second machine what it was written for. Three differ in the
fifth or sixth decimal; I have not looked for the reason (scores that differ in their last bits
between the two machines' linear algebra would do it; not verified). Coverage@10 agrees to
between two and six places (`itemknn` 0.695458 against 0.695937).

Also from the same job, still running: `reco rank prepare` and the compact ranker `ltr_lite`
from the clean clone (log `/content/rest_lite.log` in the VM). **While the 93 MB download ran,
the Terminal panel stopped taking keys** (its clock stood at 12:15 UTC for about a minute); the
kernel was fine. So the keep-alive cell now removes the stop file itself when it starts (`rm -f
/content/stop; while ...`), and no terminal is needed to start it again after a download.


**2027-01-02, 18:05: the two model tables of the hand-written documents are now rewritten by a
script.** `scripts/results_tables.py` reads `artifacts/eval/test/<model>.json` and the trial
count in `configs/models/<model>.yaml` and rewrites the number cells of the README's "Results so
far" table and of the table in section 4 of `docs/report.md`; the text cells (family, kind) stay,
the rows are sorted by the unrounded NDCG@10 again, and a row without a saved result stops the
run. Without `--write` it prints the difference and exits 1. Checked on the current checkout: it
reproduces the README table exactly and the report's table except for one thing, which was a
mistake in the hand-written table: `hstu` (0.012436) was printed below `sasrec_sampled`
(0.012374), both shown as 0.0124. That order is corrected. The `docs` stage of
`scripts/rebuild_after_tuning.sh` runs it before it lists the prose lines with replaced numbers,
so after the tuning only sentences are rewritten by hand. Seven tests
(`tests/unit/test_results_tables.py`); which models a table shows is still decided by hand.

**2027-01-02, 18:25: a Tuning page in the Lab.** The plan item says "same-budget tuning for every
model; results on the leaderboard", and until now nothing showed the searches themselves.
`reco/eval/tuning.py` reads the search record every trained model already writes
(`artifacts/eval/tuning/<model>.json`) and the saved test rows, fits and scores nothing, and
writes `artifacts/lab/tuning.json` (`reco eval tuning-report`; Lab route `/lab/docs/tuning`,
`docs/tuning.md` by `reco eval export-markdown tuning`). Per model: trials run against trials
allowed, validation NDCG@10 of the default settings, the lowest and the best trial, the gain of
the best over the default, which trial was chosen, and the search time. A note names every model
that did not get the usual budget, the ones with nothing to search and the ones without a trial
record. The learned rankers have a table of their own (their trial scores are within candidate
lists, another scale). When the rows from before a tuning round were kept
(`artifacts/backup/before-tuning`, written by `scripts/adopt_tuned.py --apply`), a second section
puts the test row before next to the row now and says whether the intervals overlap; those rows
are copied into `artifacts/eval/tuning_report.json`, so the page survives the backup. The `pages`
stage of `scripts/rebuild_after_tuning.sh` builds both files.

State of the budgets as the page reads them today, before the adoption: 7 of 20 searched models
had ten trials (the classical ones); `als` had 8 of 8; the neural models 1 or 4; `popular` and
`random` have nothing to search; `text_emb` and `image_emb` are a grid of four decay values
without a trial record. Tried on a scratch copy with the three tuned models that are on the
laptop: all three in the second section with "intervals overlap" (`sasrec_gbce` 0.0121 to
0.0118, `twotower` 0.0104 to 0.0102, `bpr` 0.0078 to 0.0078). Six tests
(`tests/unit/test_tuning_report.py`); web type check, lint and tests pass; the Lab API tests pass.

*Two budgets the page made visible, and what is done about them.* `als` was searched with eight
trials in December, not ten: the same seeded search with ten trials was started in the Colab VM
(CPU, log `/content/als10.log`); if trial 8 or 9 wins, `als` changes and with it the two rankers
and the pack. `semantic_ids` had one 60-minute trial: ten trials are about eleven hours on the
laptop GPU and are queued there after Mult-VAE and the SASRec/HSTU refit (decided 18:25; the
laptop GPU would otherwise idle until LightGCN comes back from the VM).

**2027-01-02, 19:27: sampled-softmax SASRec tuned (seven of nine); `ltr_lite` from the clean clone;
ALS has ten trials; LightGCN moved to the laptop.** `m5.zip` (69,694,604 bytes in the VM and in
Downloads, 123 entries, unpacked to `artifacts/colab/20270102-1925/`).

*`sasrec_sampled`, ten trials* (VM, 12:08 to 13:40 UTC). Validation NDCG@10 of the trials:
0.0113, 0.0118, 0.0106, 0.0120, 0.0123, 0.0123, 0.0108, 0.0113, 0.0111, 0.0116; trial 5 chosen
(96 dimensions, dropout 0.11, learning rate 0.0018, 4,096 negatives, 6 epochs; validation
0.012345 against 0.012336 for trial 4). Test: NDCG@10 0.0113 (0.0106 to 0.0119), recall@10
0.0182, coverage@10 0.173. The one-trial model in the checkout: 0.0124 (0.0118 to 0.0130),
0.0198, 0.196. **The tuned model is lower on the test period, and the two intervals only just
touch.** It is adopted all the same: settings are chosen on validation (there the tuned model
has 0.0123 on 50,000 users, the one-trial model 0.0122), never on the test period. What the
records show besides: the default settings gave 0.0120 on the laptop in December (best epoch 10
of 13) and 0.0113 in the VM today (best epoch 4 of 7), same seed, same code path; seven of the
VM's ten trials had their best epoch at 4. So this model's validation curve is noisy enough for the
early-stopping rule (three epochs without a gain) to end a run early on one machine and not on
the other, and the clean-clone run of 2027-01-01 had the same picture (0.0111 on test, below
the laptop's interval). Not investigated further; the Tuning page will show the row as it is.

*`ltr_lite` from the clean clone* (VM, ended 12:44 UTC; six ranker trials, 104 rounds chosen).
`scripts/compare_rows.py artifacts/eval/test artifacts/colab/20270102-1925/artifacts/eval/test
--models ltr_lite`: NDCG@10 0.013549 against the laptop's 0.013425 (0.0128 to 0.0141), recall@10
0.021798 against 0.021588 (0.0207 to 0.0227), coverage@10 0.222 against 0.211. Inside the
interval; not the same digits, which is expected of a ranker trained on retrievers that
themselves differ in the fifth decimal (note of 17:47) and of LightGBM with another thread count.
That is the second of the learned rankers' reproductions; `ltr` with fourteen sources needs the
neural models and comes after the tuning.

*ALS: ten trials instead of eight.* The same seeded search with ten trials ran on the VM's
CPU (12:48 to 13:22 UTC). Trials 0 to 7 there: 0.00579, 0.004535, 0.005954, 0.005581, 0.004246,
0.006118, 0.005659, 0.004355; on the laptop in December: 0.00579, 0.00454, 0.005954, 0.005581,
0.004246, 0.006114, 0.005659, 0.004355. The two new trials: 0.005889 and 0.006034. Trial 5 stays
the best, so the settings and the served model do not change; `configs/models/als.yaml` now
says `trials: 10` (and the VM's validation score, 0.006118) and `artifacts/eval/tuning/als.json`
is the VM's record. The files from before are in `artifacts/backup/als-before-ten-trials/`.
Leaderboard, model cards, `docs/tuning.md` and the report's table (Trials 8 to 10) rebuilt.

*LightGCN moved to the laptop.* In the VM it took 317 s an epoch (laptop: 141 s): `nvidia-smi`
showed the T4 at 100% with three processes, the tuning and two RL workers. The watchdog's rule
(tuning on four cores, RL on the other four) was measured with SASRec, whose epoch is bound by
the CPU; LightGCN propagates over the whole graph on the GPU at every step and is bound by the
GPU. At 317 s the 90-minute limit ends a trial after about 17 epochs, and the one-trial model
needed 21, so the search would have compared cut-off fits. Stopped in the VM at 13:54 UTC in
trial 0; it runs on the laptop after Mult-VAE. The VM started the SASRec/HSTU training-period
refit at once (its waiting shell saw the loop end), and its two RL processes have the GPU for
the last five cells (31 of 36 done).

**2027-01-02, 19:32: the clean-clone install left torchvision on the wrong CUDA build; fixed.**
`scripts/clean_clone_run.sh install` replaces the CPU torch of the lock file by the CUDA 12.6
build on a GPU machine, and left torchvision as the lock has it for Linux (0.29.2 from PyPI,
built for CUDA 13.2). With a CUDA torch next to it torchvision refuses to import ("PyTorch and
torchvision were compiled with different CUDA major versions"), and sentence-transformers and
open_clip import it. Nothing had noticed: the first clean-clone run trained the two-tower model
without text vectors, and CI has a CPU torch, with which the check does not fire. Found when
`reco train embed-text` failed in the VM at 13:40 UTC. The install stage now takes torchvision
from the same index in the same step (the resolver chose 0.29.1+cu126 for torch 2.14.1+cu126 in
the VM; `import torch, torchvision, sentence_transformers, open_clip` works there) and its last
line imports torchvision, so a mismatch stops the stage. The laptop is not affected (its
torchvision is the CPU build of the Windows wheel, 0.29.2+cpu, read today).

With that the VM can make the content vectors: a queue there (log `/content/queue.log`) makes
the text and image vectors after the refit, which gives the clean-clone rows of `text_emb` and
`image_emb`, and runs the ten-trial search of `semantic_ids` (60 minutes a fit, as in its first
run) once RL has ended and the GPU is free.

**2027-01-02, 20:14: the training-period models of the tuned SASRec and HSTU are made; seven of
nine pass the adoption check.** `reco train refit-train --models sasrec,hstu` ran in the VM from
13:54 to 14:41 UTC, next to the two RL workers (SASRec 220 s an epoch there). SASRec: 12 epochs,
validation NDCG@10 0.0137 (the tuning trial had 0.0135); HSTU: 4 epochs, 0.0135 (0.0137). The
refit repeats the chosen trial's settings and epoch count and is not bit-identical to the trial,
hence the fourth-decimal differences. `m6.zip` (70,229,794 bytes, 126 entries, unpacked to
`artifacts/colab/20270102-2014/`). `scripts/adopt_tuned.py` (dry run) now says ok for `sasrec`,
`hstu`, `gru4rec`, `sasrec_gbce`, `sasrec_sampled`, `twotower` and `bpr`. Left: `multvae` (its
last trial runs on the laptop) and `lightgcn` (on the laptop after it).

**2027-01-02, 21:05: Mult-VAE searched with ten trials (eight of nine ready); the second GPU VM
ended by my own click; a third one computes the five missing RL cells; LightGCN runs on the
laptop.**

- **Mult-VAE** (laptop, 09:09 to 15:33 UTC, 5.7 hours of search): validation NDCG@10 of trials
  0 to 9: 0.0080, 0.0071, 0.0077, 0.0074, 0.0074, 0.0076, 0.0077, 0.0071, 0.0079, 0.0076. Trial 0,
  the defaults, stays the best, so the settings are the ones the one-trial model had, and the
  test row is the same to the sixth decimal (NDCG@10 0.008031, 0.0075 to 0.0085; recall@10
  0.0128; coverage@10 0.211): the fit repeats on this machine. `scripts/adopt_tuned.py --models
  multvae artifacts/tuning-stage` says ok. Eight of nine models of the same-budget search are
  ready; **LightGCN started on the laptop at 21:04** (`scripts/colab/tune_loop.sh lightgcn`, same
  staging folder and guard).
- **The second GPU VM is gone, and I ended it.** At about 20:45 its page showed `[disconnected]`.
  "Reconnect" attached an empty CPU runtime (the notebook's runtime type had fallen back to CPU),
  and a new tab opened on the GPU session stayed at "Resuming execution" for more than four
  minutes. I set the runtime type back to T4, saw "Resuming execution" again, took the session
  for hung and ended it under "Manage sessions" at about 20:56. In the minute before that took
  effect the terminal attached again: the VM was up 11 hours 11 minutes, every job was alive,
  two more RL cells had finished (`redundancy` seed 2 at 15:06 UTC, `flat_examination` seed 2 at
  15:24 UTC; 33 of 36) and the `image_emb` row had been written. The session ended before a zip
  could be made. **The VM had not failed; only the page's connection had.** Lost: those two
  cells, the cascade cells in flight, the content vectors and the queue behind them (the
  `semantic_ids` search had not started). Not lost: everything tuned (`m6.zip` of 20:14) and 31
  RL cells. The rule is now in `notebooks/README.md` ("A page that has lost its VM is not a lost
  VM"): a listed session is working until shown otherwise, and a zip is taken after every
  finished piece of work.
- **Clean-clone rows of the two content models, read from that VM's log before it ended** (the
  row files are gone, so these are four-decimal log values): `text_emb` validation NDCG@10
  0.0045, test 0.0043, coverage@10 0.682 (laptop: test 0.0043, interval 0.0040 to 0.0047,
  coverage 0.682); `image_emb` validation 0.0032, test 0.0036, coverage 0.636 (laptop: 0.0036,
  0.0032 to 0.0039, coverage 0.639). Both inside the laptop's intervals. They will be made again
  with their files in the third VM.
- **The third GPU VM** (T4, high RAM; booted about 15:28 UTC): clean clone, install and data
  stages, the 31 saved cells put back, then `scripts/colab/rl_cells.sh flat_examination:2
  redundancy:2 cascade:0 cascade:1,2` (new script): the five missing cells in four processes
  side by side, then the rl stage of `clean_clone_run.sh` (summaries, preset models, report).
  Simulated data throughout.
