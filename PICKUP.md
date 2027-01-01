# Pick up here

Written for a new session (any model) that has none of the previous conversation. Read this file
top to bottom, then `CLAUDE.md` (rules, commands, machine limits), then the "Resume here" section
of `PROGRESS.md`. `PLAN.md` section 16 is the checklist. Last update: 2027-01-01, 16:37 local. The owner stopped the session on 2026-12-26 at 10:00 ("stop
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
- **Running since 13:17 on 2027-01-01: the official GRU4Rec check on the GPU** (section 6, step
  2; log `artifacts/logs/gru4rec-official.log`, which ends with `EXIT <code>`). Expect 6 to 7
  hours: the first parameter file took 858 s an epoch in the earlier attempt and has 10 epochs,
  then a second file, then a refit. Nothing else heavy next to it, and no `uv sync`.
  No server is running (ports 8000, 3000 and 3010 are free).
- **Running since 14:15 on 2027-01-01, on the CPU and the network: the review text of all eight
  departments** (Stage 1's open item): `uv run --no-sync python -m reco data reviews`, log
  `artifacts/logs/reviews.log` (one line per finished department, then `EXIT <code>`). It streams
  27.3 GB (1.65 MB a second measured at 14:16, so about 4.5 hours) and keeps up to 20 reviews per
  catalog item; nothing raw is stored. It can be restarted with the same command: a finished
  department is kept in `data/interim/reviews/<dept>.parquet` with `<dept>.stats.json`, and a
  department cut short by an earlier `--max-bytes` run (`games` was) is now read again. When it
  ends with `EXIT 0`: `data/processed/reviews.manifest.json` must say `"complete": true`; then
  `uv run --no-sync python -m reco serve load-reviews` (Postgres of the `core` profile), look at a
  product page of a department other than games, update `docs/data-card.md` (`reco data card` if
  it has the review counts), "Needs the user" item 12 in `PROGRESS.md` (the review half is then
  no longer owed), the Stage 1 note and the `PLAN.md` Stage 1 line about review text.
- At 16:05 the review job had finished games, office, toys, phones, sports and beauty (12.5 GB
  of 27.3 GB in 110 minutes; two departments to go). The GRU4Rec check had scored both parameter
  files on validation (`retailrocket_bprmax_shared_best` NDCG@10 0.0107, recall@10 0.0169;
  `rees46_xe_shared_best` 0.0097 and 0.0156, finished 15:10:53), chosen the first, and was
  refitting it on training + validation: 5 of 10 epochs done, 546 to 786 s each. Then the
  test period and the comparison, into `artifacts/eval/checks/gru4rec_official.json`.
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
2. **Running** (started 13:17 on 2027-01-01): the official GRU4Rec check, alone on the GPU:
   `uv run --no-sync python -m reco train check-gru4rec --repo artifacts/external/GRU4Rec_PyTorch_Official >> artifacts/logs/gru4rec-official.log 2>&1`.
   If it was stopped, start the same command again: the validation result of each finished
   parameter file is kept in `artifacts/eval/checks/gru4rec_official.partial.json` and reused
   (same dataset, same users, same parameters); the final file is
   `artifacts/eval/checks/gru4rec_official.json`.
   The clone stays in the gitignored `artifacts/external/`; nothing of it is vendored. An earlier
   attempt was stopped for memory: check committed memory first and run nothing else heavy.
   Result goes into `PROGRESS.md` Stage 5, `docs/model-cards.md` notes and `docs/report.md`
   section 4 (which says the row "should not be quoted as GRU4Rec" until this exists).
3. Stage 7 leftovers on the GPU: full-catalog RL runs, `reco rl export-presets`, the full
   RetailRocket benchmark.
4. Same-budget tuning (Colab, notebook 05; Colab has not been run yet, and mounting Drive there
   needs the owner's click). Done 2027-01-01: Stage 4 image-embedding neighbours and the Stage 2
   RecTools cross-check.
4a. **Running** (started 14:15 on 2027-01-01): the review text of all departments, see section 4.
4b. Done 2027-01-01, 16:37: the promotion check sees a rail's fill; `reco eval similar --surface`
   measures the wishlist's "Cheaper alternatives" and the home page's "Because you viewed", and
   both now default to `similar_blend` on a full installation (the home rail on weak evidence,
   owner item 23); the Lab has a page "Similar rails" (`artifacts/lab/rails.json`, rebuilt by
   `reco eval similar`). The Linux visual baseline of the Lab overview was not regenerated; if
   CI's visual test fails on `lab-*-linux.png`, run the CI workflow by hand with `update_visual`
   (its comment in `.github/workflows/ci.yml` says how), look at the images and commit them.
5. Stage 12, what is left: the clean-clone run of the full pipeline on a second machine or
   Colab. The recorder and preview exist (publishing the video is the owner's, item 26); the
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
