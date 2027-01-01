# Pick up here

Written for a new session (any model) that has none of the previous conversation. Read this file
top to bottom, then `CLAUDE.md` (rules, commands, machine limits), then the "Resume here" section
of `PROGRESS.md`. `PLAN.md` section 16 is the checklist. Last update: 2027-01-01, 19:12 local. The owner stopped the session on 2026-12-26 at 10:00 ("stop
now store everything") and started it again on 2027-01-01 ("continue ... keep the auto resume
script and everything from the past session and run").

This file is rewritten whenever the state changes. If it disagrees with the working tree, trust
`git status`, the logs it names and the files on disk, and correct this file.

## 1. What the owner asked for, in their words

- Build the whole project of `PLAN.md` stage by stage, "nothing missed", "clarify for any doubts do
  not hallucinate", tick `PLAN.md` items as they are implemented and verified, keep notes.
- "dont stop keep doing what you are, the moment next 5 hour session starts i want you to
  automatically resume". Do not wind down near a usage limit; keep the repository recoverable.
- This file: "the next new model ... can directly pick up the work from where this session is going
  to end ... lossless, seamless and continuous". Keep it current until the project is finished.

## 2. Rules that are easy to break

All of `CLAUDE.md` applies. The ones a new session trips over first:

- Commits and pull requests carry no `Co-Authored-By` line and no AI attribution of any kind.
- The keys file is outside the repository. Read variable names only, never values; never print,
  log, copy or commit a key or the path of that file (the repository is public). The path is in the
  gitignored `.env.local` as `RECO_SECRETS_FILE`.
- `data/` and `artifacts/` never go into git (the dataset has no stated licence). No Parquet, no
  embeddings, no model weights, no serving pack.
- In the browser (Colab or the local store): open new tabs and **never close any tab, including
  the ones this work opened** (the owner, 2027-01-01: "make sure not to close any tabs in the
  chrome in case you open it coz it messes my history"). Never type a key or password into a page.
- Do not delete anything that is not this project's (other Docker images, caches, folders) without
  the owner's explicit instruction. Never use Docker's "Reset to factory defaults".
- Long-running commands: `uv run --no-sync python -m reco ...`. `uv sync` only with
  `--group train --group mlops`, only when no `reco` process runs, and with the project-local temp
  directory (`CLAUDE.md`, "Gotchas").
- At most one heavy job next to another. Check committed memory before starting a GPU job:
  `powershell -NoProfile -Command "$o=Get-CimInstance Win32_OperatingSystem; ($o.TotalVirtualMemorySize-$o.FreeVirtualMemory)/1MB"`
  (GB committed; the limit was 30.5 GB at 09:00 and grows with the pagefile, which eats C:).
- Decisions that are the owner's go under "Needs the user" in `PROGRESS.md` (items 1 to 24); do not
  stop for them, keep building.
- Verify before writing a number into a document: every figure comes from a file under
  `artifacts/eval/`, `artifacts/lab/` or a log, not from memory.

## 3. The automatic resume job

The session keeps a recurring job that re-issues the resume prompt. It lives only in the session
that created it. A new session creates it again (tool `CronCreate`, loaded through `ToolSearch`):

- cron `7,27,47 * * * *`, recurring
- prompt: `Automatic resume of the RecommendStore build (scheduled by Claude at the owner's request: "the moment next 5 hour session starts i want you to automatically resume"). If work is already in progress in this session, just carry on with it. Otherwise: read PICKUP.md, then the "Resume here" section at the top of PROGRESS.md, check the background jobs and logs they name (restart any that died, as uv run --no-sync python -m reco ...), then continue with the next unfinished item of PLAN.md section 16. Follow CLAUDE.md. Do not stop to ask non-blocking questions; record owner decisions under "Needs the user" in PROGRESS.md and keep building. Commit and push finished, verified work with no AI attribution.`

## 4. State of the repository

- Public repository `spearb0lt/RecommendStore`, branch `main`. The last commit holds everything
  described below; run `git status --short` and `git log --oneline -5` to confirm that the tree is
  clean and `gh run list --limit 3` for CI.
- Servers: none running. Docker Desktop was **not running** on 2027-01-01 at 12:14; it is needed
  only for the integration tests on Postgres (`docker desktop start`, then
  `docker compose -f infra/compose/docker-compose.yml --profile core up -d`).
- The resume job of section 3 exists again in the session of 2027-01-01 (it dies with that
  session; a later session creates it again).
- **Committed and pushed at 17:59 on 2027-01-01 (`7b94e95`, then `7613e78` and `be9daeb` for the
  clean-clone script):** the official GRU4Rec check (finished 16:55; not separated from this
  project's model; Stage 5 note, ticked), the shuffle test with the trained models (finished 17:48,
  `artifacts/eval/seqshuffle.json`; Stage 1 note of 2027-01-01 with the table; no model is on the
  sequential side), the lint exclusion fix, the per-seed saving of the benchmark, and the trainer
  fix below. The full suite ran on that tree: exit 0, 1,130 passed and 1 skipped without torch
  (`artifacts/logs/tests-unit.log`); `tests/unit/test_rl_sqn.py` 10 of 10 with torch.
- **A fault in the R2 trainer, found at 17:46 and fixed** (`PROGRESS.md` Stage 7, note of
  2027-01-01): `sqn_losses` left the second copy of the network in evaluation mode, so every SQN
  and SAC fit before this date was trained without dropout. `jobs.TRAINER_REVISION = 2` is part of
  the saved settings, so old cells are not read back. **The laptop-scale studies were run again**
  (18:25 to 21:38, `artifacts/logs/rl-rerun.log`, exit 0), `docs/rl.md` and `docs/report.md` carry
  the new numbers (no conclusion changed; second Stage 7 note of 2027-01-01 has the comparison
  table), the Lab pages `presets` and `rl` were regenerated and looked at, and the `PLAN.md`
  sub-item is ticked. Nothing is owed here. The old results are kept as
  `artifacts/rl/r2_{presets,ratio,modes}.rev1.json`; `.uvtmp/rl_tables.py` (untracked scratch)
  prints the document's tables from a result file.
- **Running since 22:03 on 2027-01-01 on the laptop GPU: the full RetailRocket benchmark, third
  start.** The second start (17:50) trained all sixteen fits of seed 0 in about four hours and
  then stopped at the export check: this card runs cuDNN GRUs in TF32 by default, the reference
  scores were computed on the GPU, and they differed from the exact exported model by more than
  the check allows (third Stage 7 note of 2027-01-01; logs
  `artifacts/logs/rl-benchmark-full.failed-1701.log` and `.failed-1750.log`). Fixed: the
  reference is computed on the CPU, TF32 is off in the trainer, and the benchmark's job folder
  `artifacts/rl/jobs/retailrocket__all__e20__s<seed>` now outlives a failure (a rerun trains only
  the missing fits). Command:
  `uv run --no-sync python -m reco rl benchmark --epochs 20 --seeds 0,1,2 --device cuda`, log
  `artifacts/logs/rl-benchmark-full.log` (nothing is printed while a seed trains; four lines a
  seed, then the summary and `EXIT <code>`; `ls artifacts/rl/jobs/*/models | grep -c report`
  counts finished fits of the seed in work, 16 a seed; about four hours a seed on this GPU, so
  about twelve hours). Every finished seed is kept in
  `artifacts/rl/cells/retailrocket__all__e20__s<seed>.json`. If it stopped, run the same command
  again. The reduced result of 2026-12-26 (old trainer) is `artifacts/rl/retailrocket.reduced.json`
  and is what `artifacts/rl/retailrocket.json` holds until the full run ends; the Lab page says
  that its SQN and SAC rows come from the old trainer. When it ends:
  `uv run --no-sync python -m reco rl report`, then `docs/rl.md` ("RetailRocket benchmark"),
  `PROGRESS.md` Stage 7, `docs/report.md` ("Not built or not run"), and the `PLAN.md` sub-item
  "The full run (all sequences, several seeds ...)".
- **Review text: finished, cleaned and checked in a browser** (921,359 reviews for 48,000 items,
  loaded into Postgres; Stage 1 notes of 2027-01-01). The browser check found HTML character
  references (`&#34;`) in 5% of the texts; `reco/data/reviews.py` now decodes them and the saved
  files were brought to the new rule with `reco data reviews --reclean`, then loaded again. A
  copy of the files before that is in `artifacts/backup/reviews-before-reclean` (426 MB,
  deletable). The Lab data-card section with the shuffle test of the trained models was seen too.
  Nothing is owed here.
- **Servers started at about 21:40 for those checks and still up unless stopped:** the API on port
  8000 (`uv run --no-sync python -m uvicorn recoapi.main:app --host 127.0.0.1 --port 8000`, log
  `artifacts/logs/api-check.log`) and the built web app on port 3010 (`npx next start --port
  3010` in `apps/web`). Stop both when memory is needed (python and node processes).
- **Colab** (the owner, 2027-01-01: "run whatver you want in notebook, keep session awake", "run
  as many as you want", "close a session when req and start a new one when the time is perffect";
  results come back through **Google Drive**, which the owner allowed and clicks themselves, and
  "if i dont click drive allow in 10 minutes you should download it instead"). Three Colab tabs
  are open in the extension's tab group; never close any of them.
  - **The account runs one GPU session at a time** (a second GPU notebook answers "Too many
    sessions"; a CPU session next to it was accepted). So everything on the GPU shares one VM.
  - **Tab 1, notebook 01, T4 with high RAM, the one GPU VM** (started 17:43). Its notebook ran to
    the end in 6 minutes ("matches the reference build: True", ticked). Since 18:01 an added cell
    runs the clean-clone pipeline (`/content/rs`, `bash scripts/clean_clone_run.sh`, log
    `/content/cc.log`); that cell stays "executing" until the script ends, so **the kernel is
    busy and Drive cannot be mounted in this VM until then**. Read logs in the Terminal panel
    (button bottom left; click inside the terminal before typing, and do not click the x next to
    the word Terminal): `tail -n 12 /content/cc.log | cut -c1-100`. At 18:39 the classical stage
    was done and agreed with the laptop to the printed digits (popular 0.0040 / 0.0059, item-kNN
    0.0065 / 0.0104, RP3beta 0.0081 / 0.0130, EASE 0.0075 / 0.0119, ALS 0.0062 / 0.0102 for test
    NDCG@10 / recall@10) and SASRec was training at about 88 s an epoch (261 s on the laptop).
    When the summary is printed, compare every model with `artifacts/eval/test/<model>.json`
    here and the dataset version with `41a308703b3f`, write a note under Stage 12 and tick
    "The full pipeline ... from a clean clone".
  - **In the same VM since 18:49 (13:19 UTC): the full-catalog RL studies** (SIMULATED DATA),
    started from the terminal: `cd /content/rs && nohup bash scripts/clean_clone_run.sh rl >
    /content/rl.log 2>&1 &` (world, presets in nine variants, ratio, modes, preset models for
    serving, report; hours). Its files are in `/content/rs/artifacts/{rl,lab,models,sim}`.
    The fits there are bound by one CPU core each (the VM has eight), so at 19:11 (13:41 UTC)
    five more processes were started next to it from the terminal, each with the same settings
    (`--items 0 --sessions 400000 --device cuda`): `presets --eval-sessions 50000 --variants
    drift,price_sensitive` (`/content/rl_h1.log`), `--variants noisy_taste,redundancy`
    (`rl_h2.log`), `--variants single_choice,cascade` (`rl_h3.log`), `ratio` (`rl_ratio.log`)
    and `modes` (`rl_modes.log`). Every finished cell is a file under
    `/content/rs/artifacts/rl/cells/`, so the main run reads the helpers' cells back when it
    reaches those variants and writes the complete `r2_presets.json`; if a helper's summary was
    written last, run `reco rl presets --items 0 --sessions 400000 --eval-sessions 50000 --device
    cuda` once more at the end (it only reads cells then). `grep -a "done in" /content/rl*.log`
    shows progress.
    **The five helpers are paused since 19:36 (14:06:48 UTC)**: with seven processes on one T4
    the GRU4Rec refit of the clean-clone run took 682 s an epoch instead of about 147 s (the GPU
    is shared by time slices), so the helper workers were stopped with `SIGSTOP` (`ps -eo
    stat,args | grep sqn_job` shows them in state `T`; the main run's worker, job folder
    `/tmp/tmppu_9kk76`, runs on). They keep their state. Wake them with `pkill -CONT -f sqn_job`
    when the clean-clone run has printed its summary, a few at a time if tuning runs too: the
    one GPU is the limit, not the eight cores. Two helper scripts exist in the VM:
    `bash /content/st.sh` (one screen of status) and `/content/sync.sh` (copies results to
    `MyDrive/RecommendStore/colab/` every five minutes until `/content/stop` exists).
  - **Next in that VM, as soon as the clean-clone cell has ended:** add a cell
    `from google.colab import drive; drive.mount('/content/drive')`, tell the owner that the
    permission window is waiting (10 minutes, then zip download), then run `!bash
    /content/sync.sh` as a cell: it keeps copying results to Drive and, being a running cell,
    keeps the session from idling out while the jobs run from the terminal.
    Then same-budget tuning in the terminal, one command per model group so that a failure costs
    one group: `cd /content/rs && nohup uv run --no-sync python -m reco train run --models
    sasrec,gru4rec,hstu --trials 10 --max-minutes 90 > /content/tune1.log 2>&1 &`, then
    `sasrec_gbce,sasrec_sampled,twotower,bpr`, then `multvae,lightgcn` (`PLAN.md` Stage 4,
    "Same-budget tuning for every model"; classical models had 10 trials).
  - Tab 2 (a second notebook 01, CPU): ran with the Drive mount at 18:32 to 18:42, saved the
    dataset to `MyDrive/RecommendStore/processed/` (7 files, "matches the reference build: True")
    and the fitted world to `MyDrive/RecommendStore/artifacts/sim/world_41a308703b3f_seed0.npz`;
    its runtime was deleted at 18:48 to free a session. Nothing is owed there.
  - Tab 3 (notebook 05 at commit `e6890d8`, edited in Colab to `TRIALS = 10` and
    `MODELS = ["sasrec", "gru4rec", "hstu"]`): not started, "Too many sessions". It can start
    only when tab 1's VM is gone; the terminal route above replaces it until then. Notebooks 05
    and 06 now keep results on Drive as they go (`keep()` after each model; RL results written
    to Drive directly).
  - Drive for desktop is not installed on this laptop: files on Drive reach it only by a browser
    download (ask the owner first) or if the owner installs it.
  - Colab's Resources panel at 18:39: 198.12 compute units, about 2.25 an hour.
- Finished 2027-01-01, 16:05 (commit `91bd74f`; note "What counting the rails found, and a rule
  for promotions" under Stage 4 in `PROGRESS.md`; `docs/mlops.md` section 1): a promotion now
  also compares how often the challenger policy and the champion fill the surface
  (`reco ops measure-fill`, stored under `artifacts/ops/gate/fill/`, which is git-ignored: a
  clean machine measures again, and until then the rule is "not checked"). Two engine fixes for
  the similar rail came out of it (tiny categories widen to the department; untouched products of
  the type reach a short pool). The local serving image `recommendstore-api:local` was built
  before these engine changes; rebuild it before measuring or deploying it (5 GB free needed).
- Finished 2027-01-01, 15:36 (commit `9d06e84`; note "The similar-items rail" under Stage 4 in
  `PROGRESS.md`; report section 5): the product page's "Similar items" default is now
  `similar_blend` (interaction, description and photo neighbours merged), measured with the new
  `reco eval similar` (`artifacts/eval/similar.json`); the live profile keeps `similar`. "Needs
  the user" item 23 says what is still the owner's. Nothing is uncommitted.
- Finished 2027-01-01, 14:57 (commits `4734f7a`, `5ff2efa`; notes at the end of Stage 12 in
  `PROGRESS.md`): the recorded tour (`npm run tour` in `apps/web`, `docs/demo.md`; the demo
  preview is `docs/media/preview.gif` in the README; the videos stay in the git-ignored
  `artifacts/tour/` and `artifacts/tour-real/`) and the screen-reader structure test
  (`apps/web/e2e/reading.spec.ts`) with the faults it found fixed. New owner items 26 (publish
  the video) and 27 (listen with a screen reader). A commit hook now stops a commit when the
  notebooks are stale (`notebooks-current`).
- Finished 2027-01-01, 14:00: the image embeddings and the model `image_emb` (note under Stage 4
  in `PROGRESS.md`, ticked, commit `67844af`). Finished 14:12: the RecTools cross-check on the
  real test period (note under Stage 2, ticked, commit `694d9e3`).
  Docker Desktop runs the `core` profile (Postgres, Valkey); stop it with
  `docker compose -f infra/compose/docker-compose.yml --profile core down` when memory is needed.

## 5. What was just finished (2026-12-26, committed in `faa9d3b` and `54b5c64`)

Two Stage 11 items, both ticked in `PLAN.md` with their real scope and noted under Stage 11 in
`PROGRESS.md`:

- **HSTU layers in the SASRec harness** (`docs/hstu.md`): test NDCG@10 0.0124 [0.0118, 0.0131]
  against SASRec's 0.0127 [0.0121, 0.0133], not separated, with 37% fewer parameters in a layer.
- **Semantic IDs, a TIGER-style generative retriever** (`docs/semantic-ids.md`): test NDCG@10
  0.0072, well below SASRec. On items first seen in the test period it is second among the store's
  models when searched among them (recall@10 0.0706 against the two-tower model's 0.0776) and
  offers almost none unasked (0.009% of its own top 50). That second fact was found because the
  first evaluation ranked new items by `score()`, which for a searching model holds only its
  beams; `Recommender.score_among` and the "new items in its own top 50" column of the cold-start
  evaluation come from it. All 24 models were scored again (`artifacts/eval/coldstart.json`,
  complete; earlier passes are kept next to it as `coldstart.before-top-share.json` and
  `coldstart.pass2.json` and can be deleted).

Also ticked: the technical report (`docs/report.md`) and, in Stage 12, the README and the
architecture, decision-log, model-card and data-card documents.

Checked in a browser on 2026-12-26: the three-seed constrained section of `/lab/docs/rl` and the
policies `hstu` and `semantic_ids` on `/lab/compare` (08:41); the cold-start page with the new
column and the paragraph naming `semantic_ids` as a searching model (09:45). The share of 0.009%
shows there as "0.0%" (the table has one decimal). Nothing is owed for this work.

Finished on 2027-01-01 (the commit after `2bd70ef`): the Lighthouse gate, see section 6 step 1a
and the note of that date at the end of Stage 12 in `PROGRESS.md`. New in `apps/web`:
`lib/photo.ts` (sized photo addresses), `lib/session-start.ts` and `lib/listing-start.ts` (the two
inline scripts of the document head and their hand-over), `lib/listing-request.ts` (the one
builder of a listing's request), `lib/use-revealed.ts` (the rail's entry animation without the
Motion package), `components/layout/photo-host-hint.tsx`, and `npm test`.

## 6. What comes next, in this order

1. Done 2027-01-01: every test suite passes on the synced environment (1,073 passed and 2
   skipped without torch, 65 with torch, 113 passed and 1 skipped on Postgres; logs
   `artifacts/logs/tests-*.log`).
1a. Done 2027-01-01, 13:05: **Lighthouse on a quiet machine** (Stage 12, the gate of 90). The
   first measurement missed the gate on mobile (listing 82 to 84, product 84 to 92), so the
   storefront was changed (sized photos, the listing's name from the web server, no preloaded
   monospace font, the Motion package removed, the session and a plain listing's first page asked
   for from the document, the grid drawn from a deferred copy). Final build: mobile 98 to 99 on
   home, 93 to 94 on the product page, 93 to 94 on the listing in seven runs of eight and 89 in
   one; desktop 99 to 100. The sub-item is ticked on the median, with that caveat written into
   the tick and into `PROGRESS.md` Stage 12 (tables, what each change is, what to read with
   care). To measure again: `bash artifacts/ops/lighthouse/2027-01-01-e/run.sh` with the API on
   port 8000 and `npx next start --port 3010` after `npm run build` in `apps/web`, and nothing
   else using the CPU. `apps/web` now has unit tests: `npm test`.
2. Done 2027-01-01, 16:55: the official GRU4Rec check (section 4). To repeat it:
   `uv run --no-sync python -m reco train check-gru4rec --repo artifacts/external/GRU4Rec_PyTorch_Official`
   (3.6 hours on the GPU; the clone stays in the gitignored `artifacts/external/`).
3. Stage 7 on the GPU, one after the other: the full RetailRocket benchmark (**running**, section
   4); the laptop-scale preset studies again on the CPU (section 4, the trainer fault); then the
   full-catalog RL runs and `reco rl export-presets` (in Colab through `scripts/clean_clone_run.sh rl`,
   or here: commands at the end of `docs/rl.md`, "Full scale, GPU").
4. Same-budget tuning (`PLAN.md` Stage 5, "Equal tuning budgets"): not started. It can run in the
   Colab VM of section 4 after the clean-clone run (`uv run --no-sync python -m reco train run
   --models <name> --trials N` in `/content/rs`); the chosen settings are small text
   (`configs/models/<name>.yaml`) and can be read from the terminal, the refit then runs here.
4a. **Running** (started 14:15 on 2027-01-01): the review text of all departments, see section 4.
4b. Done 2027-01-01, 16:37: the promotion check sees a rail's fill; `reco eval similar --surface`
   measures the wishlist's "Cheaper alternatives" and the home page's "Because you viewed", and
   both now default to `similar_blend` on a full installation (the home rail on weak evidence,
   owner item 23); the Lab has a page "Similar rails" (`artifacts/lab/rails.json`, rebuilt by
   `reco eval similar`). The Linux visual baseline of the Lab overview was not regenerated; if
   CI's visual test fails on `lab-*-linux.png`, run the CI workflow by hand with `update_visual`
   (its comment in `.github/workflows/ci.yml` says how), look at the images and commit them.
5. Stage 12, what is left: the clean-clone run of the full pipeline (**running in Colab**,
   section 4). The recorder and preview exist (publishing the video is the owner's, item 26); the
   accessibility tree is tested (a session with a screen reader is the owner's, item 27); the
   portfolio entry is drafted (`docs/portfolio-entry.md`, item 25).
6. Waiting for the owner ("Needs the user" in `PROGRESS.md`): deployment accounts, gate thresholds,
   whether simulated-data policies are offered publicly, the exposure floors, the dataset licence
   posture.

## 7. Where things are

| What | Where |
|---|---|
| Plan and checklist | `PLAN.md` (section 16) |
| Build log, owner decisions, measured facts | `PROGRESS.md` |
| Technical report | `docs/report.md` |
| Per-topic write-ups | `docs/` (`rl.md`, `semantic-ids.md`, `hstu.md`, `mlops.md`, `deploy.md`, ...) |
| Logs of long jobs | `artifacts/logs/` |
| Evaluation results | `artifacts/eval/` (`val/`, `test/`, `coldstart.json`), Lab documents in `artifacts/lab/` |
| Saved models | `artifacts/models/<name>/`; training checkpoints in `artifacts/models_train/` |
| Scratch of the previous session (may be gone) | the session's temp scratchpad: `sem_newitems.py` (the 100-user diagnostic), `sem_bench.py` (decoder benchmark). Neither is needed to finish. |
