# Pick up here

Written for a new session (any model) that has none of the previous conversation. Read this file
top to bottom, then `CLAUDE.md` (rules, commands, machine limits), then the "Resume here" section
of `PROGRESS.md`. `PLAN.md` section 16 is the checklist. Last update: 2027-01-03, 00:18 local. The owner stopped the session on 2026-12-26 at 10:00 ("stop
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
- Servers: none running. Docker Desktop is **stopped since 09:47 on 2027-01-02** (it ran from 09:45
  for the browser check of the benchmark's Lab section; before that it was stopped since 01:20) (`docker desktop
  stop`, after `docker compose ... --profile core stop`; the Postgres and Valkey containers had
  been up for 13 hours; their data is kept). It is needed only for the integration tests on
  Postgres and for the store (`docker desktop start`, then
  `docker compose -f infra/compose/docker-compose.yml --profile core up -d`).
- **C: was at 0.76 GB free at 01:03 on 2027-01-02 and at 0.68 GB a few minutes later** (10.75 GB
  at 23:17), with 30.4 of 34.9 GB of memory committed. **The cause was Docker Desktop left running** (13 hours, only Postgres and
  Valkey up): within two minutes of `docker desktop stop` (at 01:14) C: had 9.8 GB free again. Measured around
  the stop: Docker's disk file 39.3 GB before and 36.6 GB after, the pagefile 21.2 GB and 19.2 GB;
  the remaining 4 GB were not identified (WSL's swap file is the likely one). Also freed, the
  project's own: `artifacts/backup/reviews-before-reclean` (426 MB) and `apps/web/.next/dev`
  (211 MB). At 01:16: 9.8 GB free, 28.3 of 34.5 GB committed; at 01:20: 9.1 GB and 28.0 of 35.1, the RetailRocket benchmark running
  on the GPU. **Stop Docker Desktop whenever its containers are not in use** (`CLAUDE.md`).
  **At 02:46 on 2027-01-02, with Docker stopped and only the benchmark running:** 30.5 GB
  committed of 33.6, C: 6.9 GB free (14.4 GB two minutes earlier: the pagefile grew by the
  difference while one torch test file ran). All processes together account for 20 GB (python
  7.8, Chrome 3.3, VS Code 3.3); the other 10 GB belong to no process that can be listed. Start
  nothing heavy on the laptop until the benchmark has ended. At 04:14: 31.9 GB committed of
  33.6, C: 6.3 GB free; 11.5 GB of the commit is in no process's private memory and not on the
  GPU (1.6 GB dedicated, 0.1 GB shared), and the total rises by about 1 GB an hour. **Rule for
  the wait: measure at every check; if C: falls under 2.5 GB free while the benchmark runs, stop
  the benchmark and start the same command again** (finished fits and seeds are kept in
  `artifacts/rl/jobs/` and `artifacts/rl/cells/`, so it loses the fit in work) and read whether
  the commit came back. **After the benchmark ended (09:34): 27.3 GB committed of 34.2, C: 10.6 GB free**
  with no job running, so the 14 to 15 GB outside any process's private memory are not the
  benchmark's; they were not identified. Docker Desktop, started at 09:45 for a browser check,
  took C: from 11.0 to 1.3 GB free within two minutes; one minute after the stop it was 10.6 GB
  (rule added to `CLAUDE.md`: not under 12 GB free).
  The Lab page `/lab/docs/rl` with the R4 sections was looked at in a browser at 01:18
  (Docker, the API and the built web app were started for it at 01:16 and stopped at 01:20).
  What the owner could free for good (shown, not touched): the uv cache
  (`AppData/Local/uv`, 38 GB; `uv cache prune` removes what no environment uses), Docker's build
  cache (12 GB reclaimable, and the disk file then needs the compaction of `CLAUDE.md`), Claude's
  old session scratch folders under `%TEMP%/claude` (6.8 GB), `%TEMP%/fastembed_cache` (2.1 GB),
  the hibernation file (6.1 GB).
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
- **The full RetailRocket benchmark is finished (2027-01-02, 09:34, exit 0), written up and
  ticked** (`docs/rl.md` "RetailRocket benchmark (real data)", `docs/report.md`, the note at the
  end of Stage 7 in `PROGRESS.md`; the Lab section has a new table of differences inside each
  seed). Nothing is owed for it and nothing runs on the laptop. The rest of this entry is the
  history of the run. It ran since 22:03 on 2027-01-01 on the laptop GPU, third
  start. The second start (17:50) trained all sixteen fits of seed 0 in about four hours and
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
  about twelve hours). **Seed 0 ended at 02:05 on 2027-01-02 and passed the export check**
  (purchase HR@10 / click HR@10: GRU 0.5580 / 0.3232, GRU-SQN 0.5728 / 0.3274, GRU-SAC 0.5202 /
  0.2965, tuned GRU4Rec 0.7517 / 0.3932); seed 1 started then and **ended at 05:50** (3 h 45 min;
  GRU 0.5970 / 0.3300, GRU-SQN 0.6059 / 0.3365, GRU-SAC 0.5460 / 0.3045, tuned GRU4Rec 0.7676 /
  0.4031); seed 2 started then, so the run ends at about 09:40. Every finished seed is kept in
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
- Servers: the API (port 8000) and the built web app (port 3010) ran from about 21:40 for those
  checks and were stopped at 22:10. To start them again:
  `uv run --no-sync python -m uvicorn recoapi.main:app --host 127.0.0.1 --port 8000` and, in
  `apps/web`, `npm run build` then `npx next start --port 3010`.
- **R4, the Decision Transformer: finished on 2027-01-02 at about 01:00** (built 2027-01-01, study
  23:09 to 00:52, exit 0). `reco/rl/dt.py`, `reco rl r4`, Lab sections `r4`, `r4_tracking`,
  `r4_narrow`, tests `tests/unit/test_rl_dt.py`. Results `artifacts/rl/r4_broad.json` and
  `r4_narrow.json` (log `artifacts/logs/rl-r4.log`). A negative result (the asked return changes
  nothing; the model clones the log; CQL and BCQ stay ahead), written up in `docs/rl.md` ("R4:
  Decision Transformer"), `docs/report.md` ("What did not"), `PROGRESS.md` (end of the Stage 7
  notes); the PLAN sub-item is ticked. Nothing is owed for it. Scratch helpers that made the
  tables of the document: `.uvtmp/r4_md.py`, `.uvtmp/r4_docs_tables.py` (not in git).
- **Equal scores at a top-k cut: fixed and written up on 2027-01-01 (about 22:20 to 22:50).** The
  Colab clean-clone run scored `category_affinity` 0.0021 where the laptop had 0.0031: the
  evaluator's `top_k` cut ties with a bare `np.argpartition`, which differs between machines.
  `reco/eval/evaluator.py` now orders ties by `tie_keys` (a fixed neutral key per item); the
  serving-side cuts (`reco/rank/candidates.py`, `similar_items`, `topk_sparse`) go through
  `best_k` in `reco/models/base.py` (lower item number first, also through the cut).
  `category_affinity` was tuned and scored again (test NDCG@10 0.0006; the old files are in
  `artifacts/backup/category_affinity-before-tie-rule`), `docs/report.md`, `docs/model-cards.md`
  and `CLAUDE.md` are updated, the note is at the end of Stage 2 in `PROGRESS.md`. Full suite
  without torch: exit 0 (`artifacts/logs/tests-unit.log`, started 22:37). Nothing is owed here;
  the other leaderboard rows were computed under the old order and stand (they moved by at most
  0.00001 on validation).
- **Colab** (the owner, 2027-01-01: "run whatver you want in notebook, keep session awake", "run
  as many as you want", "close a session when req and start a new one when the time is perffect";
  results come back through **Google Drive**, which the owner allowed and clicks themselves, and
  "if i dont click drive allow in 10 minutes you should download it instead"). Three Colab tabs
  are open in the extension's tab group; never close any of them.
  - **The account runs one GPU session at a time** (a second GPU notebook answers "Too many
    sessions"; a CPU session next to it was accepted). So everything on the GPU shares one VM.
  - **THE FIRST GPU VM IS GONE (2027-01-02, 09:44 local = 04:14 UTC, after 16 hours).** The
    terminal in tab 1 showed "[disconnected]" with its clock stopped at 04:14 UTC; "Reconnect"
    attached a new, empty VM (`uptime` 6 minutes at 04:22 UTC, `/content` holds only
    `sample_data`). The cause is not known: Colab gave no message. It fell in the same two minutes
    in which Docker Desktop was started on the laptop for a browser check and C: dropped to
    1.3 GB, which may be chance. **Lost:** the GRU4Rec tuning (two of ten trials), two full-catalog
    RL cells finished after 08:19 and the partial work of the running ones, the VM's clone, data
    build, helper scripts and logs after 08:19. **Safe on the laptop:** tuned SASRec
    (`artifacts/colab/20270102-0350/`), tuned HSTU, 21 of the 33 full-catalog RL cells and the
    logs up to 08:19 (`artifacts/colab/20270102-0820/`), the finished ratio study
    (`artifacts/colab/20270102-0236/`). **Everything below about "this VM" up to the next bold
    heading "The second GPU VM" is the record of the first VM**, kept for the method (terminal,
    download cell, keep-alive cell, pinning), not as state.
    **Rules taken from it:** (1) do not start Docker Desktop, or anything else that takes the
    laptop's memory to its limit, while a Colab VM holds results that are not downloaded; (2) take
    a zip after every finished model and at least every three hours for the RL cells; (3) the VM's
    helper scripts now live in the repository (`scripts/colab/`: `tune_loop.sh`, `governor.sh`,
    `status.sh`, `pack.sh`), so a new VM has them after the clone.
  - **Tab 1, notebook 01, T4 with high RAM, the first GPU VM** (started 17:43 local on
    2027-01-01, gone 09:44 on 2027-01-02). Read and type in the Terminal panel (tab "Terminal" in the right
    panel; click inside the terminal before typing; never click the x next to the word Terminal).
    **Look before typing that the right panel shows "Terminal" and not "Resources"** (its tab label
    is at about x 859, y 112 in a 1,000-wide screenshot): at about 02:30 on 2027-01-02 the panel
    had switched to Resources, the keys of a command went to the page and nothing ran (the
    notebook was checked afterwards: unchanged, 12 code cells). One click on the tab brings the
    terminal back with its history.
    **Do not type into notebook cells with the keyboard**: this Colab has single-key shortcuts and
    stray keys created cells and opened the Gemini panel. Put text into a cell through the page's
    Monaco editor instead (`window.monaco.editor.getEditors()`, pick the editor inside a `.cell`,
    `executeEdits`), then click the cell's run button.
  - **The clean-clone pipeline finished at 22:30 local (17:00:28 UTC), every stage.** Written up
    at the end of Stage 12 in `PROGRESS.md`, plan sub-item ticked, a new sub-item open for the
    models the script does not run. Log `/content/cc.log`; a copy of its evaluation files and
    model settings is in `/content/cc_eval` and `/content/cc_configs`.
  - **Drive was not mounted.** The mount cell ran at 22:36 and showed Google's permission window;
    nobody clicked it within ten minutes, the cell failed by itself ("mount failed"), and the
    stale window was closed with "No thanks". By the owner's rule the results of this VM come back
    as **zip downloads through the browser** (the owner approved that fallback; the file lands in
    the owner's Downloads folder). Do it at milestones: in the terminal
    `cd /content/rs && zip -qr /content/results.zip artifacts/eval artifacts/lab artifacts/rl/cells artifacts/rl/*.json artifacts/models artifacts/models_train configs/models /content/*.log`
    (`artifacts/models_train` holds the training-period copies the rankers need; leave both model
    folders out if only numbers are needed), `touch /content/stop` to end the
    keep-alive cell, then a cell `from google.colab import files; files.download('/content/results.zip')`,
    then `rm /content/stop` and run the keep-alive cell again. **Done once, at 23:33 on
    2027-01-01, and it works:** `/content/small.zip` (evaluation files, model settings, the six
    finished full-catalog RL cells, every log; no models; 307,494 bytes) arrived in Downloads and
    is unpacked in `artifacts/colab/20270101-2333/` (not merged into `artifacts/`: the RL cell
    files there have the names of the laptop's 3,000-item cells). How it was done without typing
    into a cell: the download cell is the former mount cell, `cell-uiTkCxdHNHz1`; its text is set
    with `window.monaco.editor.getEditors()` (the editor whose `.closest('.cell').id` is that id,
    `executeEdits` over `getModel().getFullModelRange()`), then one click into its code and
    `ctrl+Enter`; the keep-alive cell is `cell-66_M3SFeNOQM`, started again the same way (click
    into its code, `ctrl+Enter`; `scrollIntoView` first and read the place from a screenshot).
    **Second one at 02:36 on 2027-01-02:** `/content/small2.zip` (254,609 bytes; evaluation files,
    Lab files, eleven finished full-catalog RL cells, `artifacts/rl/r2_ratio.json`, settings, every
    log; no models), unpacked in `artifacts/colab/20270102-0236/`. The download cell's text is now
    `files.download('/content/small2.zip')`: set it to the new zip's name each time.
    **Third one at 03:50: `/content/m1.zip`** (104,766,999 bytes: the same plus
    `artifacts/models/sasrec*`, that is the tuned SASRec and the one-trial `sasrec_gbce` and
    `sasrec_sampled`), unpacked in `artifacts/colab/20270102-0350/`. After the download the first
    command typed into the terminal did not arrive (the page had the focus); a second click into
    the terminal and the same command worked. **Take a screenshot after every typed command and
    read that it ran.**
    The saved models are 291 MB (`du -sh artifacts/models`), so a zip with them is fine too.
    **The VM started at 17:43 local on 2027-01-01 and Colab ends it after 24 hours at the latest:
    take a zip with `artifacts/models` after every model the tuning finishes, and the last one
    before 16:30 on 2027-01-02.** Ten trials of SASRec take about four hours (20 to 28 minutes a
    trial), so the nine models do not fit into this VM; what is left goes to a new VM (script
    stages `install data`, then the loop for the remaining models). If the owner is at the machine,
    running the mount cell again and having them click is still the better route
    (`/content/sync.sh` then copies everything to `MyDrive/RecommendStore/colab/` every five
    minutes; do not run it before the mount, it would create the folder locally).
  - **The executed notebooks are saved** (the owner asked on 2027-01-02): File > Download >
    Download .ipynb in each tab that ran cells, then a copy from Downloads into
    `artifacts/colab/notebooks/` (not in git). There at 02:07 on 2027-01-02: notebook 01 from this
    GPU VM (12 code cells, 9 with output) and notebook 01 from the CPU run with the Drive mount
    (9 code cells, 6 with output; "matches the reference build: True"). Notebook 05 in the third
    tab was never run and has no output. **Everything else in Colab ran from the Terminal panel
    and is not in any notebook:** its record is the logs (`/content/*.log`) and the result files,
    which come back in the zip. Download a tab's notebook again when its cells have new output.
  - **A keep-alive cell runs since 22:47** (`!... while [ ! -f /content/stop ]; do sleep 60; done`):
    a running cell keeps the session from idling out while the jobs run from the terminal. Still
    act in the page every 10 to 20 minutes (a status command in the terminal is enough).
  - **Same-budget tuning runs in the terminal since 22:32 local (17:02:18 UTC)**, log
    `/content/tune.log`. **SASRec is done (03:46 local, 22:16:22 UTC; 5 h 14 min for ten trials,
    the refit and the test score):** best trial 4 (d 96, 3 layers, dropout 0.34, learning rate
    0.0005, 12 epochs), validation NDCG@10 0.0135 while tuning (0.0137 by the evaluator), **test NDCG@10 0.0132
    [0.0125, 0.0139]**, recall@10 0.0211, coverage@10 0.172; the laptop's one-trial model has
    0.0127 [0.0121, 0.0133], so ten trials bought 0.0005 inside overlapping intervals. Its files
    are on the laptop in `artifacts/colab/20270102-0350/` (not yet put into `artifacts/` or
    `configs/`: all nine come in together, see below). **HSTU started at 03:46** (929,074 training
    sequences) **and is done (08:14 local, 02:44:10 UTC; 4 h 28 min):** best trial 5 (d 96, 4
    layers, dropout 0.11, learning rate 0.0018, 4 epochs), validation NDCG@10 0.0137 while tuning,
    **test NDCG@10 0.0128 [0.0122, 0.0135]**, recall@10 0.0207, coverage@10 0.200; the laptop's
    one-trial model has 0.0124 [0.0118, 0.0131]. Its files came with `/content/m2.zip` (35,169,055
    bytes, 08:20) and are in `artifacts/colab/20270102-0820/` (also 21 full-catalog RL cells and
    the logs), not yet adopted. **GRU4Rec started at 08:14** (02:44:16 UTC).
    **(Obsolete: the VM ended at 09:44, during GRU4Rec.) Plan for the rest of this VM (it ends at 17:43 at the latest):** GRU4Rec follows HSTU and
    should end at about 13:30. The fourth model (`sasrec_gbce`) cannot finish before the VM ends,
    so when GRU4Rec is done and downloaded, stop the loop (find it with `pgrep -af 'train run'`
    and the shell around it with `ps -ef --forest | grep -B2 'train run'`; kill the shell first,
    then the `sasrec_gbce` run) and write `ALLDONE` into `/content/tune.log` by hand
    (`echo ALLDONE >> /content/tune.log`): the watchdog then wakes every RL worker and gives them
    all eight cores, which is the only way the 33 full-catalog cells (17 done at 06:14, 21 at
    08:19, about 1.3 to 2 an hour next to the tuning) are finished in this VM. The six models left are tuned in the
    second VM. The loop: one model after another, ten trials each, in this order: sasrec, hstu,
    gru4rec, sasrec_gbce, sasrec_sampled, twotower, bpr, multvae, lightgcn
    (`reco train run --models <m> --trials 10 --max-minutes 90`; a failed model prints
    `FAILED <m>` and the loop goes on; `ALLDONE` at the end). **How the tuned models come into
    the repository (decided 2027-01-02, not started):** all at once, not one by one, because the
    two learned rankers and every derived table are built on these retrievers and a ranker may
    only serve with the retrievers it was trained on. (1) When the loop has ended (or the VM's time
    runs out: then the rest of the loop in a new VM after `install data` and unpacking the zip),
    in the VM: `cd /content/rs && git pull` (brings the tie rule and the `rest` stage; only when no
    tuning runs) and `bash scripts/clean_clone_run.sh rest` with `NEURAL`-style care: its first
    step retrains Mult-VAE and LightGCN with one trial, so comment that step out if the loop has
    tuned them, or run the later steps by hand (`reco train embed-text`, `reco rank prepare`,
    `reco rank train --sources ...`, `... --name ltr_lite ...`, `reco train embed-images`,
    `reco train run --models semantic_ids --trials 1 --max-minutes 60`). This also closes the plan
    sub-item "The rest in the same way" of the clean-clone run. (2) Zip-download with both model
    folders. (3) On the laptop, with the benchmark finished: copy `configs/models`,
    `artifacts/eval/{val,test,tuning,training}`, `artifacts/models`, `artifacts/models_train` to
    `artifacts/backup/before-tuning/`, then put the Colab files in (both are
    `scripts/adopt_tuned.py --apply` now). (4) Build everything that is derived from the models
    again: **`bash scripts/rebuild_after_tuning.sh >> artifacts/logs/rebuild-after-tuning.log
    2>&1`** (written 2027-01-02 from a trace of the code; its header says what each stage does
    and what is not affected; stages can be named one at a time). It trains the ranker `ltr` on
    the laptop (45 minutes, CPU), so that step is NOT done in the VM; it also runs `reco eval
    complements --trials 10`, which the list written here before had left out, and it leaves the
    similar-rail studies alone (they read none of the nine). Hours in all, memory-heavy in the
    cold-start stage: no tuning next to it. The official GRU4Rec check is a stage of its own
    (`gru4rec-check`, GPU, 3.6 hours): the model card quotes our side of it, so run it or say on
    the card that the check was made with the one-trial model. Its last stage, `docs`, first rewrites
    the two model tables (README "Results so far", report section 4) from the saved test rows
    (`scripts/results_tables.py --write`; numbers, trial counts and row order, text cells kept)
    and then lists the other lines of the hand-written documents that still show a replaced
    number (`scripts/stale_numbers.py`). Then by hand those lines and the sentences around
    them, in `README.md` (headline, "Results so far"), `docs/report.md` (sections 1 to 6, 12, 14,
    17), `docs/hstu.md` (4, 5), `docs/semantic-ids.md` (4), `docs/portfolio-entry.md`,
    `docs/mlops.md` ("Measured"), and `bash scripts/rebuild_after_tuning.sh docs` again until it
    lists no named line; a restart of any running API; full tests. (5) Tick "Same-budget
    tuning" and the clean-clone sub-item, with a dated note under Stage 4. Each finished model rewrites its
    `configs/models/<m>.yaml`, `artifacts/eval/{val,test}/<m>.json` and `artifacts/models/<m>` in
    the VM. Progress: `grep -a 'trial\|===\|FAILED\|test:' /content/tune.log | tail`. The clone
    is at commit `7613e78` (the evaluator before the tie rule; for these models the two orders
    agree to 0.00001). When a model is done and downloaded: copy its three things into the
    laptop's tree, run `reco eval leaderboard` and `reco eval cards`, update `docs/report.md`
    (table and the "One rule is not met yet" paragraph) and `docs/model-cards.md`, and tick
    `PLAN.md` "Same-budget tuning for every model" when all nine are in.
  - **The full-catalog RL studies (SIMULATED DATA) are paused since 22:47 local (17:17:31 UTC).**
    Six `reco rl` processes were started from the terminal at 18:49 and 19:11 local: the main run
    (`bash scripts/clean_clone_run.sh rl`, log `/content/rl.log`: world, presets in nine variants,
    ratio, modes, preset models for serving, report) and five helpers with the same settings
    (`--items 0 --sessions 400000 --device cuda`): `presets --eval-sessions 50000 --variants
    drift,price_sensitive` (`/content/rl_h1.log`), `--variants noisy_taste,redundancy`
    (`rl_h2.log`), `--variants single_choice,cascade` (`rl_h3.log`), `ratio` (`rl_ratio.log`) and
    `modes` (`rl_modes.log`). Five cells were finished at 22:47 (main 1, h2 2, ratio 2; `bash
    /content/st.sh` counts them; every finished cell is a file under
    `/content/rs/artifacts/rl/cells/`). A cell is about one hour of fits and fifty minutes of
    evaluation on the CPU. With five RL workers on the GPU a SASRec tuning epoch took 510 s
    instead of 88 s, so the five workers (`sqn_job`) were stopped with `pkill -STOP -f sqn_job`;
    they keep their state and the parents wait. Measured afterwards (SASRec epochs of one trial):
    the cost was the CPU, not the GPU (load 18 on 8 cores while the RL parents evaluated; GPU at
    37%). Since 23:47 local the tuning is pinned to cores 0-3 and everything of `reco rl` to cores
    4-7 (`taskset -acp`); with that, two RL workers awake cost the tuning nothing (148 to 162 s an
    epoch, as with none) and a third costs a quarter (200 s, GPU at 99%). **A watchdog keeps it
    so since 00:05 on 2027-01-02:** `/content/gov.sh 2` (started with `nohup`, log
    `/content/gov.log`) pins new RL processes every minute, keeps exactly two `sqn_job` awake
    (wakes a sleeping one when one ends, stops the newest when a third appears), and when
    `ALLDONE` appears in `/content/tune.log` wakes all and gives them every core. Nothing to do by
    hand; if it is gone (`pgrep -af gov.sh`), start it again or use `kill -STOP` / `kill -CONT`
    on the pids of `ps -eo pid,stat,etime,args | grep '[s]qn_job'` (state `T` = asleep). Seven
    cells were finished at 00:04 (`ls /content/rs/artifacts/rl/cells`) and eleven at 02:36
    (presets: base 2, drift 1, noisy_taste 3, single_choice 1; modes: base 1; ratio: base 3). Twelve
    at 02:46, thirteen at 03:47.
    **The ratio sweep is complete** (its summary `r2_ratio.json` was saved at 01:51 local) **and
    written up** (`docs/rl.md` under "Finished on 2026-12-26", `PROGRESS.md` end of Stage 7, both
    dated 2027-01-02); the plan item stays open for the presets (27 cells), the modes (3), the
    preset models for serving and the Lab page from full-catalog files. If the VM ends first, the finished cells are what the zip carries; a new VM
    reads them back from `artifacts/rl/cells/` if they are put there before the commands are
    started again. If a helper's summary was written last, run `reco rl presets --items 0
    --sessions 400000 --eval-sessions 50000 --device cuda` once more at the end (it only reads
    cells then).
  - **The second GPU VM (tab 1, the same notebook; T4 with high RAM, 8 cores, 50 GB; booted
    04:16 UTC = 09:46 local on 2027-01-02).** Set up from the terminal: clone at `main` into
    `/content/rs`, `bash scripts/clean_clone_run.sh install data` (log `/content/cc.log`; done
    04:34:29 UTC, 171 of 171 checks). **The 21 saved full-catalog RL cells were put back** into
    `/content/rs/artifacts/rl/cells/` before any RL command ran, and the studies read them
    ("read from ... cells" in the logs). How a small file gets from the laptop into the VM (no
    Drive, no typing): zip it under the project folder (`.uvtmp/rl_cells.zip`, 109,787 bytes),
    add an `<input type=file id=rs-upload>` to the Colab page with `javascript_tool`, give it the
    file with the extension's `file_upload` tool (10 MB a call), read it in the page as base64
    and write a cell's text through Monaco (`import base64, io, zipfile` ...
    `zipfile.ZipFile(io.BytesIO(base64.b64decode("..."))).extractall("/content/rs")`), stop the
    keep-alive cell (`touch /content/stop`), run that cell, start keep-alive again, and set the
    cell's text back to the short download text.
    **Running there since 04:35:06 UTC (10:05 local):**
    (a) the tuning loop `scripts/colab/tune_loop.sh gru4rec sasrec_gbce sasrec_sampled`
    (log `/content/tune.log`; ten trials each; `ALLDONE` at the end);
    (b) `bash scripts/clean_clone_run.sh rl` (log `/content/rl.log`: world, presets in nine
    variants, ratio, modes, preset models for serving, report; SIMULATED DATA);
    (c) two helpers started 04:36 UTC: `reco rl modes --items 0 --sessions 400000 --device cuda`
    (`/content/rl_modes.log`; two cells left, SAC seeds 1 and 2) and `reco rl presets --items 0
    --sessions 400000 --eval-sessions 50000 --device cuda --variants
    drift,price_sensitive,redundancy,cascade` (`/content/rl_h1.log`);
    (d) the watchdog `scripts/colab/governor.sh 2` (log `/content/gov.log`: tuning on cores 0-3,
    `reco rl` on 4-7, two training workers awake; at `ALLDONE` it wakes all and ends);
    (e) the keep-alive cell.
    **STATE AT 21:04 ON 2027-01-02. THE SECOND GPU VM IS GONE, A THIRD ONE RUNS. THIS BLOCK COMES
    FIRST; what the blocks below say about jobs in "the VM" (the queue pid 175044, the RL
    workers, the watchdog) is history.**
    What happened, in order (times from the laptop clock and the VM's logs):
    at about 20:45 local the terminal of tab 2082526309 showed `[disconnected]` (its clock line
    had stopped at 15:08 UTC) and the page offered "Reconnect". Reconnect attached an empty
    **CPU** runtime (the notebook's runtime type had fallen back to CPU). "Manage sessions"
    listed that one and the GPU session; opening the GPU session in a new tab (2082526358)
    stayed at "Resuming execution" for more than four minutes. I set the runtime type of tab
    2082526309 back to T4 with high RAM (that deletes the CPU runtime), the tab then also stayed
    at "Resuming execution", and **at about 20:56 I ended the GPU session in "Manage sessions"
    (its own bin icon), taking it for hung. That was wrong: the VM was working.** For about one
    minute after the click the terminal was attached to it again (15:26 to 15:27 UTC: up 11 h
    11 min, every job alive, `flat_examination` seed 2 done at 15:24:13, `redundancy` seed 2 at
    15:06:16, 33 cell files, the `image_emb` row written at 15:06:01, the queue "waiting for
    rl"), then the termination took effect, before a zip could be made. **Only the page's
    connection had been lost, not the VM.** Lost with it: two finished RL cells (2.3 and 1.7
    hours of shared GPU), the cascade cells in flight, the image and text vectors and their two
    row files (the numbers are in the log lines I read: `text_emb` validation NDCG@10 0.0045,
    test 0.0043, coverage 0.682; `image_emb` 0.0032, 0.0036, 0.636; the laptop's rows: 0.0043
    [0.0040, 0.0047] and 0.0036 [0.0032, 0.0039], coverage 0.682 and 0.639), and the queue with
    the `semantic_ids` search. Nothing tuned is lost: `m6.zip` (20:14) has all of it.
    **Rule from this (also in `notebooks/README.md`): a session that "Manage sessions" still
    lists is to be treated as working. When Reconnect gives a CPU runtime, set the runtime type
    back to the one the jobs run on and wait for the page to attach (ten minutes at least, in
    the same tab); never end a listed session whose results are not downloaded.**
    **The third GPU VM** (tab 2082526309, the same notebook; T4 15 GB, high RAM 50 GB, 8 cores;
    host name 434ec149bf6d; booted about 15:28 UTC = 20:58 local): clone at `main` in
    `/content/rs` (pulled to `1c41c06`), `bash scripts/clean_clone_run.sh install data` started
    15:29 UTC (log `/content/cc.log`, pid 983). **The 31 saved full-catalog RL cells are back in
    `/content/rs/artifacts/rl/cells/`** (zip `.uvtmp/rl_cells31.zip`, 169,254 bytes, through the
    upload route below; the cell printed "31 files put into /content/rs"). A waiting shell (pid
    2337) starts, when the install and data stages have ended, **`bash
    scripts/colab/rl_cells.sh flat_examination:2 redundancy:2 cascade:0 cascade:1,2`** (new
    script, commit `1c41c06`; log `/content/rl.log`): it fits the world, computes the five
    missing preset cells in four processes side by side (logs
    `/content/rl_<variant>_<seeds>.log`), then runs `clean_clone_run.sh rl`, which reads all 36
    cells and goes on to the ratio sweep and SQN against SAC (cached), the preset models for
    serving and the report, and prints **`RLDONE`**. The keep-alive cell runs. Page fix
    installed (`window.__recoFetchFix`).
    **When `/content/rl.log` says "cells ended ... 36 cell files": take a zip at once** (`cd
    /content/rs && rm -f /content/m7.zip && zip -qr /content/m7.zip artifacts/rl artifacts/lab
    artifacts/eval /content/*.log; ls -l /content/m7.zip; touch /content/stop`, then the download
    cell, whose text already names `m7.zip`; rerun the keep-alive cell). **At `RLDONE`: a second
    one with `artifacts/rl artifacts/models/rl_* artifacts/lab artifacts/eval /content/*.log`**,
    then on the laptop the steps of PLAN 1005/1007 (section 6 below).
    **Checked at 15:40 UTC:** install and data done at 15:36:13 (171 of 171 checks, dataset
    `41a308703b3f`), world fitted, the four cell processes started 15:36:28 to 15:37:28, GPU at
    99%, 31 cell files.
    **23:16: 32 of 36 RL cells are on the laptop** (`redundancy` seed 2 ended in the VM at about
    17:43 UTC; `m7.zip`, 201,363 bytes, unpacked in `artifacts/colab/20270102-2315/`; the other
    three processes were in their evaluation phase then).
    **2027-01-03, 00:18: 35 of 36 RL cells are on the laptop** (`m8.zip`, 219,474 bytes,
    taken at 18:44 UTC, unpacked in `artifacts/colab/20270103-0018/`; it holds no refit rows,
    the queue had not started). Only `cascade` seed 2 still ran then, alone on the GPU. The
    next zip is `m9.zip` (set the download cell's text). **Unpack the zips that hold refit rows into
    `artifacts/colab-refit/<stamp>/`, not under `artifacts/colab/`:** the adoption command reads
    `artifacts/colab/2027*` as sources, and a refit's models must not be taken for a search's.
    **The queue behind the RL work was replaced at 16:04 UTC (21:34 local; the first one, pid
    3337, was stopped while it was still waiting).** The VM's clone was pulled to `efa8201`
    (it has `reco train refit`) and **the eight tuned settings files were put into its
    `configs/models/`** (zip `.uvtmp/tuned_configs8.zip` through the upload route; the cell
    printed the same first twelve hash digits as `artifacts/colab/tuned_configs8.sha256.json`
    on the laptop, which holds the sha256 of each file with LF line ends). So the VM does the
    clean-clone check of the tuned models before they are adopted: the files are the ones the
    adoption will copy, and that is to be checked by hash when it is written up. The waiting
    shell (log `/content/queue.log`, lines `=== <UTC time> <step>`) runs, after `rl_cells.sh`
    has ended: `embed-text` (`reco train embed-text`; the `text_emb` row), `refit-laptop-tuned`
    (`reco train refit --models twotower,bpr,multvae`), `embed-images` (the `image_emb` row),
    `refit-vm-tuned` (`reco train refit --models sasrec,hstu,gru4rec,sasrec_gbce,sasrec_sampled`),
    `semantic_ids` (`TRIALS=10 MAX_MINUTES=60 bash scripts/colab/tune_loop.sh semantic_ids`,
    log `/content/tune.log`, about eleven hours), `QUEUE_DONE`. Take a zip after every step
    (`cd /content/rs && rm -f /content/mN.zip && zip -qr /content/mN.zip configs/models
    artifacts/eval artifacts/lab artifacts/rl /content/*.log`) and one with
    `artifacts/models/semantic_ids artifacts/models_train/semantic_ids` at the end. On the
    laptop the refit rows are compared with the tuned rows (`scripts/compare_rows.py`); still
    owed for PLAN 1094 after that: `lightgcn` (its settings come with the laptop's search),
    the ranker over fourteen retrievers and the semantic-ID retriever from recorded settings.
    `/content/rs2` in that VM is a second clone (branch `refit-settings`, used once to run the
    new command's tests on the VM's CPU: 32 passed); nothing runs from it.
    **New at 21:12: `reco train refit --models X`** (commits `531f279`, `a43562f`): fits a tuned
    model's two copies from `configs/models/X.yaml` without a search and refuses where a test
    row of the model exists. `scripts/clean_clone_run.sh` uses it now in `neural` and `rest`
    (every neural model from its recorded settings, text vectors first). **This is what makes
    the last open part of PLAN 1094 affordable:** once the tuning is adopted and pushed, a VM
    at that commit runs `bash scripts/clean_clone_run.sh install data classical neural rest
    summary` (in a VM that already has test rows of some neural models, e.g. this third one
    after its queue, remove those rows first or run the stages' commands by hand: `refit`
    refuses them and the script stops at the first failure), and the rows are compared with
    `scripts/compare_rows.py` as for the first clean-clone run.
    **The laptop:** `multvae` is DONE (15:33:57 UTC; ten trials, the defaults win with 0.0080,
    test row equal to the one-trial model's to the sixth decimal; `adopt_tuned.py --models
    multvae artifacts/tuning-stage` says ok): **eight of nine ready.** **LightGCN runs on the
    laptop since 21:04** (background task `b41u0dfks`: `tune_loop.sh lightgcn` with the command
    of the next block, log `artifacts/logs/tune-laptop.log`; guard task `bstsj6e0p`, log
    `artifacts/logs/tune-laptop-guard.log`; the first loop's `ALLDONE` line in the log was
    rewritten to "first loop done, lightgcn follows", because the guard ends at `ALLDONE`).
    It ends with `DONE lightgcn` and `ALLDONE`, about twelve hours from the start (my estimate).
    A stop: `touch artifacts/logs/tune-laptop.stop` (finished trials are kept; the same command
    continues). Then the adoption of all nine (section 6).
    One remark further down is wrong: `reco eval seq-shuffle` does not list `semantic_ids`
    (`reco.eval.seqshuffle.MODELS`), so there is nothing to rerun there for it.
    **STATE AT 19:27 ON 2027-01-02. THIS BLOCK REPLACES THE PLANS BELOW WHERE THEY DIFFER.**
    Seven of nine are tuned and on the laptop: `sasrec`, `hstu` (training-period refit running,
    see below), `gru4rec`, `sasrec_gbce`, `sasrec_sampled` (DONE in the VM 13:40:34 UTC;
    `m5.zip`, 69,694,604 bytes, unpacked in `artifacts/colab/20270102-1925/`; adoption check
    ok; test NDCG@10 0.0113 [0.0106, 0.0119], the one-trial model on the laptop had 0.0124
    [0.0118, 0.0130]), `bpr`, `twotower`. `multvae` is in trial 8 of 0-9 on the laptop.
    **`lightgcn` MOVED TO THE LAPTOP.** In the VM it ran 317 s an epoch (laptop: 141 s),
    because the T4 was at 100% with the two RL workers, so the 90-minute limit would have cut
    every trial at about 17 epochs where the one-trial model needed 21. I stopped the VM's
    loop in trial 0 at 13:54 UTC (`tune_after.sh` pid 80323, `tune_loop.sh` pid 168519, the
    `reco train run` process; a line in `/content/tune.log` says so). **When the laptop's log
    prints ALLDONE (after `multvae`), start on the laptop, in the same staging folder and under
    the same guard:** `cd "/c/Users/Shubhro Dev/Desktop/RecoApp" && export
    RECO_ROOT="$(pwd -W)/artifacts/tuning-stage" RECO_DATA_DIR="$(pwd -W)/data"
    STOP_FILE="artifacts/logs/tune-laptop.stop" && bash scripts/colab/tune_loop.sh lightgcn >>
    artifacts/logs/tune-laptop.log 2>&1` (as a background task; the guard
    `scripts/local/disk_guard.ps1` must be running; about 57 minutes a trial and two hours of
    final fits, so about twelve hours: my estimate from the one-trial run).
    **THE REFIT IS DONE AND ON THE LAPTOP (20:14):** `REFITDONE` in the VM at 14:41 UTC (`sasrec`
    12 epochs, validation 0.0137 against 0.0135 in the tuning; `hstu` 4 epochs, 0.0135 against
    0.0137); `m6.zip` (70,229,794 bytes) is unpacked in `artifacts/colab/20270102-2014/`, and
    `adopt_tuned.py --models sasrec,hstu,gru4rec,sasrec_gbce,sasrec_sampled,twotower,bpr
    artifacts/colab/2027* artifacts/tuning-stage` says ok for all seven. The fallback refit on
    the laptop is not needed any more. The history of it:
    **The SASRec/HSTU training-period refit runs IN THE VM since 13:54:55 UTC** (the waiting
    shell pid 13851 started it when the tuning loop was gone; log `/content/refit.log`;
    process `reco train refit-train --models sasrec,hstu`). So the laptop does NOT do the
    refit (the commands for it further down are the fallback if the VM is lost). When the log
    ends: `cd /content/rs && rm -f /content/m6.zip && zip -qr /content/m6.zip configs/models
    artifacts/eval artifacts/lab artifacts/rl/cells artifacts/models_train/sasrec
    artifacts/models_train/hstu $(ls artifacts/rl/*.json 2>/dev/null) /content/*.log; ls -l
    /content/m6.zip; touch /content/stop`, download as before, unpack, and `adopt_tuned.py
    --models sasrec,hstu artifacts/colab/2027*` must say ok for both.
    **RL in the VM: 31 of 36 cells** (two processes; with the tuning gone they have the GPU to
    themselves; the watchdog `governor.sh` pid 168329 still pins them to cores 4-7, which does
    no harm; to give them all cores: `echo ALLDONE >> /content/tune.log`, but only after the
    refit has ended, because the watchdog then exits).
    **`semantic_ids` (ten trials) IS QUEUED IN THE VM (changed at 19:32).** `reco train embed-text`
    had failed there at 13:40:46 UTC because torchvision (the lock's Linux wheel, built for CUDA
    13.2) refused to import next to torch 2.14.1+cu126; fixed in the VM by hand (`uv pip install
    --python .venv/bin/python --reinstall-package torchvision torchvision 'torch==2.14.1+cu126'
    --index-url https://download.pytorch.org/whl/cu126` gave torchvision 0.29.1+cu126; imports
    work) and in `scripts/clean_clone_run.sh` (install stage). **A queue runs in the VM since
    14:01 UTC (pid 175044, log `/content/queue.log`):** it waits for the refit to end, stops the
    watchdog and gives RL all cores, makes the text vectors and the image vectors (each with
    its neighbour model and test row: the clean-clone rows of `text_emb` and `image_emb`),
    waits until the RL script and every `reco rl` process have ended (the script
    `clean_clone_run.sh rl` goes on by itself to the ratio sweep, SQN against SAC, the preset
    models and the report), builds the presets summary from all cells and the RL report once
    more, and then runs `TRIALS=10 MAX_MINUTES=60 bash scripts/colab/tune_loop.sh semantic_ids`
    with the GPU to itself (about eleven hours; the VM was 9.6 hours old at 13:53 UTC, so it
    may not live that long: if it ends, `semantic_ids` stays at one trial or runs on the
    laptop after `lightgcn`). It ends with `QUEUE_DONE`. Zips to take: `m6.zip` when the refit
    is done (command above), one with `artifacts/rl` and `artifacts/models/rl_*` when RL is
    done (PLAN 1005/1007), one with `artifacts/models/semantic_ids`,
    `artifacts/models_train/semantic_ids`, `configs/models`, `artifacts/eval` at the end.
    **`als` has ten trials now** (files copied from `m5.zip` at 19:27; the old ones are in
    `artifacts/backup/als-before-ten-trials/`): same settings, same model.
    What follows is older:
    **STATE AT 17:47 ON 2027-01-02.** `sasrec_gbce` is DONE in the VM (12:08:09 UTC) and on the
    laptop: `m4.zip` (93,266,055 bytes) is unpacked in `artifacts/colab/20270102-1746/` and
    `adopt_tuned.py` says ok for it (test NDCG@10 0.0118). The VM tunes `sasrec_sampled` since
    12:08 UTC; its zip will be `m5.zip`. **Do not use `pack.sh ... models` in this VM any more:**
    its `artifacts/models` now also holds the classical models. Zip by hand, with the model
    that finished: `cd /content/rs && rm -f /content/m5.zip && zip -qr /content/m5.zip
    configs/models artifacts/eval artifacts/lab artifacts/rl/cells
    artifacts/models/sasrec_sampled artifacts/models_train/sasrec_sampled $(ls
    artifacts/rl/*.json 2>/dev/null) /content/*.log; ls -l /content/m5.zip; touch /content/stop`.
    Then: wait until the keep-alive cell shows "stopped" (up to a minute), set the download
    cell's text to the zip's name through Monaco, click into its code, `ctrl+Enter`, wait for
    the file in Downloads with the size `ls -l` showed, then click into the keep-alive cell's
    code and `ctrl+Enter` (**its text is now `rm -f /content/stop; while [ ! -f /content/stop ];
    do sleep 60; done; echo stopped`, so it needs no terminal to start again**; the Terminal
    panel stopped taking keys for about a minute during the download: if it stays dead, close
    its tab in the side panel and click "Terminal" at the bottom left, the same tmux session
    comes back). Unpack with `uv run --no-sync python -I scripts/local/unzip_checked.py
    "C:/Users/Shubhro Dev/Downloads/m5.zip" artifacts/colab/<date>-<time>` (a new folder; the
    script checks the archive and the paths). The ten classical rows of the clean clone are in
    `m4.zip` and compared (note of 17:47 in `PROGRESS.md`);
    **`ltr_lite` from the clean clone is DONE in the VM (RESTLITE_DONE 12:44:40 UTC; read at 18:15
    local from the VM's file, not yet on the laptop):** test NDCG@10 0.013549, recall@10
    0.021798, coverage@10 0.222458 on 50,000 users; the laptop's row is 0.013425, 0.021588,
    0.211458 with the interval 0.0128 to 0.0141, so it is inside. Its six ranker trials chose
    104 rounds. The files come with `m5.zip` (its `artifacts/eval` holds them); then run
    `scripts/compare_rows.py artifacts/eval/test <unpacked>/artifacts/eval/test --models
    ltr_lite` and add the row to the build log. The job below has therefore ended.
    **ALSO RUNNING IN THE VM SINCE 11:40:01 UTC (17:10 local), CPU only: a part of the
    clean-clone "rest" stage** (plan sub-item "The rest in the same way"). This VM's clone is at
    commit `db00247` and held only the models it tuned (no classical ones), and its CPU was
    mostly idle (load 3 on 8 cores). One background job, three BLAS threads, log
    `/content/rest_lite.log`: `reco eval run` (the nine classical models, with the tie rule this
    time: the first clean-clone run had eight of nine agree to four digits), `reco rank prepare
    --sources rp3beta,ease,itemknn,copurchase,als,trending,popular`, `reco rank train --name
    ltr_lite --text-model "" --threads 3 --sources rp3beta:150,ease:150,itemknn:100,
    copurchase:100,als:100,trending:50,popular:50`; it ends with the line `RESTLITE_DONE`.
    When it has ended: compare `artifacts/eval/test/{nine classical, ltr_lite}.json` of the
    next zip with the laptop's rows (laptop `ltr_lite`: NDCG@10 0.0134) and write the result
    under the clean-clone note in `PROGRESS.md`. Still owed for that sub-item after this: `ltr`
    (needs all fourteen sources in the VM), Mult-VAE and LightGCN with one trial, the text and
    image vectors, the semantic-ID retriever: GPU work, after the tuning.
    **THE VM IS ATTACHED TO A NEW TAB SINCE 13:13 ON 2027-01-02** (the newest tab titled
    "01_data_stream_filter.ipynb - Colab"; the tab that had it before now shows the
    repository's GitHub page and is still open). Why: Chrome's process for the old tab gained
    0.8 GB of committed memory an hour that no process list shows and held 15.8 GB after 19.5
    hours (measured with `scripts/local/section_census.ps1`; second note of 2027-01-02 at the
    end of Stage 12 in `PROGRESS.md`). The new tab was flat for 80 minutes (0.16 GB)
    and then began to grow the same way at 14:38 (0.88 GB at 15:11). **THE CAUSE IS FOUND AND
    THE PAGE IS PATCHED SINCE 15:11:** every 11 seconds the page fetches two files that do not
    exist in the VM (`/api/contents/root/.gemini/antigravity-cli/settings.json` and
    `.../cache/onboarding.*`), gets 404 and never reads the bodies; each unread body keeps a
    2 MB buffer. `scripts/colab/page_fix.js` wraps `fetch` and cancels unread bodies of failed
    requests; after it the tab stayed at 0.87 to 0.89 GB (census 15:11 to 15:15, 46 bodies
    discarded). **Run that file's text in every Colab page after every load** (the
    `javascript_tool`; it answers "installed" or "already installed"; `window.__recoFetchFix`
    shows the count). In the working tab the patch was put in by hand in the same form
    (`window.__recoFetchFix.discarded` counts). The 0.88 GB leaked before stays until the page
    is replaced; that is not needed now. **Replace the page as below only when
    `artifacts/logs/commit-watch.log` shows `unowned` above 8** (it was 4.5 at 14:30) **and the
    census names the Colab tab's process:** (1) File >
    Download > Download .ipynb in the connected tab, copy it to `artifacts/colab/notebooks/`;
    (2) `touch /content/stop` in the terminal and wait until the keep-alive cell has ended (a
    fresh page stays at "Connecting / Resuming execution" while a cell runs); (3) open a new
    tab with `https://colab.research.google.com/github/spearb0lt/RecommendStore/blob/main/notebooks/01_data_stream_filter.ipynb`:
    it attaches by itself (RAM and disk indicator, "T4 High-RAM" at the bottom right; never
    click Connect or change the runtime type); (4) click "Terminal" at the bottom left: the same
    tmux session appears; `rm -f /content/stop`; (5) "+ Code" twice, set the two empty cells'
    texts through Monaco (keep-alive: `%%bash` and `while [ ! -f /content/stop ]; do sleep 60;
    done; echo stopped`; download: `from google.colab import files` and
    `files.download('/content/m3.zip')`), click into the keep-alive code, `ctrl+Enter`, and
    answer Colab's "This notebook was not authored by Google" question with "Run anyway" (it is
    the project's own notebook from the owner's repository); (6) send the old tab to
    `https://github.com/spearb0lt/RecommendStore` with the navigate tool (`force: true` after
    its "Leave site?" refusal: the unsaved cells are the ones added by hand and are in the
    download of step 1). Check afterwards: the old renderer process is gone and
    `\Memory\Committed Bytes` has fallen. The jobs are not touched by any of this (started with
    `nohup`; the terminal is tmux inside the VM). In the new tab the cells are
    `cell-XacNPh4hWwSs` (keep-alive) and `cell-bvRtz-hgW0ta` (download); the `rs-upload` file
    input does not exist there until it is added again. Without the find panel on the left the
    terminal is at about x 1010 to 1540: click (1270,400), zoom `[1005,100,1550,300]`; the
    page is drawn at two thirds, so a position from page JavaScript is 1.5 times the
    screenshot's.
    **Take a screenshot before the first click of every visit and read where the terminal is.**
    At 11:10 on 2027-01-02 the owner had made the window wider (1568 px instead of 958); the
    click at the old place landed in the first code cell and the status command was typed into
    it. It was taken out again through Monaco (the cell is back at 1,318 characters, 20 cells, 12
    code cells, nothing ran). In the wide window the terminal is at about x 1090 to 1540.
    One screen of state: `bash scripts/colab/status.sh`. A zip for download:
    `bash scripts/colab/pack.sh /content/r1.zip` (numbers, settings, RL cells, logs) or
    `... /content/m3.zip models` (plus the saved models); the download cell's text is
    `files.download('/content/r1.zip')`, set it to the zip's name each time.
    **36 cells in all** (presets 27, ratio 3, modes 6: SQN and SAC with three seeds each; the "33"
    written earlier counted modes as three). 21 were done at the start: presets 14 (base 3, steep
    1, single_choice 3, redundancy 2, noisy_taste 3, drift 2), ratio 3, modes 4. Left: 13 preset
    cells and 2 mode cells.
    **Where the full-catalog results go on the laptop (prepared 2027-01-02, not done):** rename
    the laptop's `artifacts/rl/r2_presets.json`, `r2_modes.json`, `r2_ratio.json` (3,000 items) to
    `r2_presets.small.json` and so on, copy the VM's three summaries to the plain names, copy the
    VM's `artifacts/rl/cells/*` into a folder of their own (`artifacts/rl/cells-full/`; the
    laptop's cells have the same file names), then `reco rl report`. The presets page then
    describes the 48,000-item run and gains a section "The same study on a smaller catalog" (built
    from `r2_presets.small.json`: order of the presets at both sizes, pairs that swap clearly;
    tested on made-up tables and tried on two real files). Then the text of `docs/rl.md` and
    `docs/report.md`, the preset models under `artifacts/models/rl_*` from the zip, and the plan
    items 1005 and 1007.
    **When the studies have ended:** if `rl_h1.log` ended after `rl.log` reached "ratio sweep",
    the summary `r2_presets.json` is the helper's (four variants): run the presets command once
    more without `--variants` (it only reads cells), then `reco rl export-presets --device cuda`
    and `reco rl report` if the script did not get there.
    **All tuning is in the VM. The laptop's GPU can be used again since 13:15 on 2027-01-02**
    (the memory fault described next was the old Colab tab's; committed memory is 16.5 GB of a
    30.5 GB limit). Before a torch job: the commit check of `CLAUDE.md`, the stop file
    `artifacts/logs/tune-laptop.stop` removed, the guard running.
    **RUNNING ON THE LAPTOP SINCE 13:19 ON 2027-01-02: ten-trial tuning of `bpr`, `twotower`,
    `multvae`, in that order** (background shell of this session; log
    `artifacts/logs/tune-laptop.log`, lines `DONE <m>` / `FAILED <m>` / `ALLDONE`; the guard's
    log `artifacts/logs/tune-laptop-guard.log`). Started from Git Bash in the project folder
    as: `export RECO_ROOT="$(pwd -W)/artifacts/tuning-stage" RECO_DATA_DIR="$(pwd -W)/data"
    STOP_FILE=artifacts/logs/tune-laptop.stop; bash scripts/colab/tune_loop.sh bpr twotower
    multvae >> artifacts/logs/tune-laptop.log 2>&1`, and next to it `powershell -File
    scripts/local/disk_guard.ps1 -Log <logs>\tune-laptop-guard.log -StopFile
    <logs>\tune-laptop.stop` (full paths). Everything it writes goes under
    `artifacts/tuning-stage/` (its own `configs/models`, `artifacts/eval`, `artifacts/models`,
    `artifacts/models_train`), never into the checkout: it is one more source for
    `scripts/adopt_tuned.py` (give `artifacts/tuning-stage` after the `artifacts/colab/2027*`
    folders). BPR's first epochs repeat the morning's numbers exactly (loss 0.4171, validation
    0.0043). If the session ended while it ran: the loop died with it; look for `DONE` lines,
    and start it again with the models that have none (a finished model is complete in the
    staging folder). **`bpr` is DONE on the laptop (14:01; test NDCG@10 0.0078, `adopt_tuned.py`
    says ok with `artifacts/tuning-stage` as a source). `twotower` is DONE there too (14:39;
    test NDCG@10 0.0102, adoption check ok). `multvae` runs since 14:39.** **The VM's second loop was cut to `lightgcn` at 08:44:48 UTC (14:14 local):**
    a new `tune_after.sh lightgcn` (pid 80323) was started and the old one (pid 13141) killed,
    in that order, because the waiting refit shell (pid 13851) starts when no process matching
    `colab/tune_[al]` is left. So the VM does `sasrec_gbce`, `sasrec_sampled`, `lightgcn`, then
    the SASRec/HSTU refit; the laptop does `bpr`, `twotower`, `multvae`. **Plan changed at 14:55: do NOT start `lightgcn` on the laptop.**
    Mult-VAE takes 159 s an epoch here and its one-trial run took 19 epochs (50 minutes), so ten
    trials and the refit are about nine hours: the laptop's loop ends around midnight (my
    estimate), and the VM reaches `lightgcn` hours before that (after `sasrec_sampled`, about
    21:00 local). **When the laptop's loop has printed ALLDONE, run the SASRec/HSTU
    training-period refit on the laptop instead** (about an hour and a half: 12 epochs of a
    three-layer SASRec, 4 of a four-layer HSTU), into a folder of its own:
    `mkdir -p artifacts/refit-stage && cp -r configs artifacts/refit-stage/ && cp
    artifacts/colab/20270102-0820/configs/models/{sasrec,hstu}.yaml
    artifacts/refit-stage/configs/models/`, then with `RECO_ROOT="$(pwd -W)/artifacts/refit-stage"
    RECO_DATA_DIR="$(pwd -W)/data"`: `uv run --no-sync python -m reco train refit-train --models
    sasrec,hstu >> artifacts/logs/refit-laptop.log 2>&1` (under the disk guard, with a log name
    of its own). When `scripts/adopt_tuned.py --models sasrec,hstu artifacts/colab/2027*
    artifacts/refit-stage` says ok for both, kill the VM's waiting refit shell (pid 13851; find
    it with `pgrep -af refit`), so that the refit is not done twice. Until then the VM's waiter
    stays: it is the fallback if this session ends.
    **ADDED AT 18:26 ON 2027-01-02: TWO MORE SEARCHES, so that "same budget for every model" has
    no exception left but models with nothing to search.** (a) `semantic_ids` had one 60-minute
    trial. After the SASRec/HSTU refit, start on the laptop (same staging folder, same guard):
    `export RECO_ROOT="$(pwd -W)/artifacts/tuning-stage" RECO_DATA_DIR="$(pwd -W)/data"
    STOP_FILE="artifacts/logs/tune-laptop.stop" MAX_MINUTES=60 && bash
    scripts/colab/tune_loop.sh semantic_ids >> artifacts/logs/tune-laptop.log 2>&1` (60 minutes
    a fit as in its first run; about eleven hours, my estimate from that run: 65 minutes a
    trial). The staging folder has the text vectors it reads
    (`artifacts/tuning-stage/artifacts/embeddings`). It is adopted with the nine
    (`--models ...,semantic_ids`); the rebuild does not read it, so after the rebuild also run
    `reco eval cold-start --models semantic_ids --resume`, `reco eval seq-shuffle` if that study
    lists it, the `pages` stage again, and rewrite `docs/semantic-ids.md` section 4. If
    LightGCN is back long before it ends, do not wait: adopt and rebuild the nine first and
    bring `semantic_ids` in afterwards as a second, small round (stop the laptop search for
    the rebuild only if memory demands it; the rebuild is CPU work). (b) `als` had eight
    trials: `reco eval tune --models als --trials 10` runs in the VM since 12:48 UTC (log
    `/content/als10.log`, ends with `ALS10_DONE`; the settings before are in
    `/content/als.yaml.before`). Trial 0 there equals the laptop's (0.0058). If the best trial
    is still trial 5 with the same settings, copy the VM's `artifacts/eval/tuning/als.json`
    and set `trials: 10` in `configs/models/als.yaml` (nothing else changes). If trial 8 or 9
    wins, `als` has new settings: then `reco eval run --models als` on the laptop, both
    rankers again (`ltr` is in the rebuild; `ltr_lite` by the command in
    `scripts/clean_clone_run.sh` stage `rest`), the pack, and the `ltr_lite` numbers in the
    documents. **RESULT, read in the VM at 18:53 local (ALS10_DONE 13:22 UTC): the best is
    still trial 5 with the same settings** (factors 96, regularization 0.00364631, alpha
    34.729, 25 iterations; validation 0.006118 there, 0.006114 on the laptop). The ten trials:
    0.00579, 0.004535, 0.005954, 0.005581, 0.004246, 0.006118, 0.005659, 0.004355, 0.005889,
    0.006034; the laptop's eight: 0.00579, 0.00454, 0.005954, 0.005581, 0.004246, 0.006114,
    0.005659, 0.004355. So `als` does not change. TO DO when `m5.zip` is unpacked: copy its
    `artifacts/eval/tuning/als.json` and `configs/models/als.yaml` into the checkout (the yaml
    differs only in `validation_score` and `trials: 10`; check that with `diff` first), run
    `reco eval tuning-report` and `reco eval leaderboard`, export `docs/model-cards.md` and
    `docs/tuning.md`, note it in the build log. (c) New since 18:30: the Lab page "Tuning" (`reco eval tuning-report`,
    `docs/tuning.md`); the rebuild's `pages` stage builds it with the rows from before.
    What follows is the record of the morning:
    Two starts of `bpr`, `twotower`, `multvae` on the laptop (10:03 and 10:16, into a folder of
    their own, `artifacts/tuning-stage/`, through `RECO_ROOT`) both ended with C: under 1.1 GB
    free: the first stopped by hand at 10:10, the second by the guard at 10:25
    (`scripts/local/disk_guard.ps1`, log `artifacts/logs/tune-laptop-guard.log`). The guard's log
    shows the cause: `pagefile.sys` went from 19.46 to 28.97 GB in one step when committed memory
    crossed the limit (35.4 of 35.7 GB), which happened when a second Python process (a torch
    unit test) ran next to the tuning. The laptop holds about 15 GB of committed memory that
    belongs to no process (28 GB committed, 11.8 GB private bytes in all processes, 1.6 GB kernel
    pools, nothing running; up since 2027-01-01 12:14), so a single torch job leaves under 1 GB of
    room. (It was the old Colab tab's renderer process; no restart is needed, item 28 of "Needs
    the user" is closed.) Nothing of the laptop runs
    was kept (`artifacts/tuning-stage/` holds only a copy of `configs/` and the text vectors).
    **The unowned commit grows** (16.4 GB at 10:26, 18.2 GB at 11:54 with the laptop idle apart
    from the Colab checks; not GPU memory: the adapter's counters show 0.9 GB). Since 11:55 a
    background shell logs it every five minutes (`scripts/local/commit_watch.ps1`, log
    `artifacts/logs/commit-watch.log`: commit, limit, private bytes, the rest, pagefile, free
    disk). Read its last lines at every visit: `unowned` was 20.03 at 13:15:18 and 4.39 after
    the old tab left Colab; above 8, give the VM a fresh page (steps above). When commit crosses
    the limit the pagefile takes another 9.5 GB of C: in one step.
    **State of the VM's tuning at 13:31 on 2027-01-02:** `gru4rec` DONE at 08:00:03 UTC (test
    NDCG@10 0.0119) and downloaded (`m3.zip`, unpacked in `artifacts/colab/20270102-1333/` with
    both model folders and 25 RL cells; `adopt_tuned.py` says ok for it); `sasrec_gbce` runs
    since 08:00:03 UTC (about 3.5 hours a model). Next zip: `m4.zip` when `DONE sasrec_gbce`
    is in `/content/tune.log` (set the download cell's text to the new name).
    **The VM's queue:** `gru4rec`, `sasrec_gbce`, `sasrec_sampled` (first loop), then
    `scripts/colab/tune_after.sh twotower bpr multvae lightgcn` (it waits for the first loop,
    makes the text vectors, keeps the watchdog alive; its own messages in
    `/content/tune_after.log`, the tuning in `/content/tune.log`).
    **Bringing the tuned models in is a script now:** `uv run --no-sync python
    scripts/adopt_tuned.py --models sasrec,hstu,gru4rec,sasrec_gbce,sasrec_sampled,twotower,bpr,multvae,lightgcn artifacts/colab/2027*`
    prints, for every model, which unpacked zip holds its newest complete tuning and which holds
    the training-period model fitted with the same settings, and checks that the pieces belong
    together (dataset, settings in every file, ten trials, the served model's recorded test score
    against the test row). With `--apply` it first copies what the checkout holds to
    `artifacts/backup/before-tuning/` and then puts the seven pieces of each model in; if one
    model is not ready it copies nothing. Tested (`tests/unit/test_adopt_tuned.py`); on the zips
    of 2027-01-02 it says SASRec and HSTU wait for their training-period models and the rest is
    not tuned yet. After `--apply`: the rebuild list of step (4) above.
    **Owed for SASRec and HSTU: their training-period models.** The zips of 03:50 and 08:20 held
    `artifacts/models` but not `artifacts/models_train`, and the rankers and the validation
    studies read the training-period copy. `reco train refit-train --models sasrec,hstu` (new,
    tested) fits it again from the tuned settings (no test read; it rewrites the validation row
    with its own score). It needs the tuned `configs/models/sasrec.yaml` and `hstu.yaml` (in
    `artifacts/colab/20270102-0350/configs/models/` and `.../20270102-0820/configs/models/`) at
    the place where it runs. **Queued in the VM (05:00 UTC on 2027-01-02):** the two files are in
    `/content/tuned_configs/` (put there through the upload route above), and a waiting shell
    (`pgrep -af 'tune_\[al\]'` shows it) copies them into `configs/models/` and runs the command
    when both tuning loops have ended; log `/content/refit.log`, last line `REFITDONE`. Take
    `artifacts/models_train` in the zip afterwards (`pack.sh ... models` includes it). The clone
    in the VM then has two changed tracked files (`git status`), which is intended.
    **The two-tower model must be tuned where the text vectors are** (`artifacts/embeddings/
    text.npy`): without the file it trains with "text features off" and says so only in the log.
    The clean-clone run of 2027-01-01 did exactly that (the script made the vectors in a later
    stage; fixed in `35e8ba0`).
  - Tab 2 (a second notebook 01, CPU): ran with the Drive mount at 18:32 to 18:42, saved the
    dataset to `MyDrive/RecommendStore/processed/` (7 files, "matches the reference build: True")
    and the fitted world to `MyDrive/RecommendStore/artifacts/sim/world_41a308703b3f_seed0.npz`;
    its runtime was deleted at 18:48 to free a session. Nothing is owed there.
  - Tab 3 (notebook 05 at commit `e6890d8`, edited in Colab to `TRIALS = 10` and
    `MODELS = ["sasrec", "gru4rec", "hstu"]`): not started, "Too many sessions". The terminal
    route above replaces it.
  - Drive for desktop is not installed on this laptop: files on Drive reach it only by a browser
    download or if the owner installs it.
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

Rewritten at 21:13 on 2027-01-02. The state behind each step is in section 4, in the block that
begins "STATE AT 21:04"; the list that stood here before is kept below as history.

1. **Same-budget tuning (`PLAN.md` line 974).** Eight of nine models are ready (`sasrec`, `hstu`,
   `gru4rec`, `sasrec_gbce`, `sasrec_sampled` in `artifacts/colab/2027*`; `twotower`, `bpr`,
   `multvae` in `artifacts/tuning-stage`). `lightgcn` runs on the laptop (log
   `artifacts/logs/tune-laptop.log`, ends with `DONE lightgcn` and `ALLDONE`). Then, with no
   training job running:
   `uv run --no-sync python scripts/adopt_tuned.py --models sasrec,hstu,gru4rec,sasrec_gbce,sasrec_sampled,twotower,bpr,multvae,lightgcn artifacts/colab/2027* artifacts/tuning-stage`
   (dry run; every line must say ok), the same with `--apply` (backup under
   `artifacts/backup/before-tuning/`), `bash scripts/rebuild_after_tuning.sh >>
   artifacts/logs/rebuild-after-tuning.log 2>&1` (ranker, complements, exports, shuffle study,
   studies, measurements, Lab pages, pack, documents; hours), then the hand-written lines its
   `docs` stage lists (README headline and bullets with "Not yet equal"; `docs/report.md`
   sections 1 to 6, 12, 14, 17; `docs/hstu.md` 4 and 5; `docs/semantic-ids.md` 4;
   `docs/portfolio-entry.md`; `docs/mlops.md` "Measured"), the full test suites, a dated note in
   `PROGRESS.md`, the tick, commit and push.
2. **Full-catalog RL (`PLAN.md` lines 1005 and 1007; simulated data).** The third GPU VM
   computes the five missing cells and then the rl stage (`/content/rl.log`, `RLDONE`). Zips as
   the state block says. On the laptop: the steps under "Where the full-catalog results go on
   the laptop" in section 4 (rename the three 3,000-item summaries to `*.small.json`, put the
   VM's summaries and cells in, `reco rl report`), the preset models `artifacts/models/rl_*`
   from the zip, the text of `docs/rl.md` and `docs/report.md`, a dated note, the two ticks.
3. **`semantic_ids` with ten trials** (my addition, so that "same budget for every model" has
   no exception among the trained models): last in the third VM's queue. If it comes back:
   adopt it like the others (`adopt_tuned.py --models semantic_ids <its folder>`), then `reco
   eval cold-start --models semantic_ids --resume`, the `pages` stage of the rebuild script and
   `docs/semantic-ids.md` section 4. If the VM ends first it stays at one trial, which the
   Lab's Tuning page says.
4. **Clean-clone run, the rest (`PLAN.md` line 1094),** after step 1 is pushed: in a VM at that
   commit, `bash scripts/clean_clone_run.sh install data classical neural rest summary` (the
   neural models are fitted from their recorded settings with `reco train refit`, two fits a
   model), a zip of `artifacts/eval`, and `scripts/compare_rows.py` against the laptop's rows.
   Rows already in hand from VMs: the classical models, `ltr_lite`, `text_emb` and `image_emb`
   (log values), and the tuned models that were searched in a VM.
5. **Waiting for the owner** ("Needs the user" in `PROGRESS.md`): deployment accounts, gate
   thresholds, whether simulated-data policies are offered publicly, the exposure floors, the
   dataset licence posture, the video upload, a screen-reader session, the portfolio entry.

### The list of 2027-01-01 (history)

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
