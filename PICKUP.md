# Pick up here

Written for a new session (any model) that has none of the previous conversation. Read this file
top to bottom, then `CLAUDE.md` (rules, commands, machine limits), then the "Resume here" section
of `PROGRESS.md`. `PLAN.md` section 16 is the checklist. Last update: 2027-01-01, 12:25 local. The owner stopped the session on 2026-12-26 at 10:00 ("stop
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
- **Running since 13:24 on 2027-01-01, on the CPU: the image embeddings** (Stage 4's open item):
  `OMP_NUM_THREADS=6 uv run --no-sync python -m reco train embed-images --device cpu --batch-size 64`,
  log `artifacts/logs/embed-images.log` (ends with `EXIT <code>`; about 35 minutes, 23 photos a
  second in a trial). It fetches each photo at 320 pixels (`reco/data/photos.py`), writes
  `artifacts/embeddings/image.npy` and then builds, scores and saves the model `image_emb`
  (`artifacts/models/image_emb`, `configs/models/image_emb.yaml`, leaderboard rows). It has no
  resume: if it was stopped, start it again. Afterwards: a Lab policy for it in
  `configs/policies.yaml` (as `text_emb` has), `reco eval cold-start --models image_emb --resume`,
  `reco eval cards`, `reco eval export-markdown model_cards --out docs/model-cards.md`, the
  leaderboard document, notebook 04 rebuilt (`scripts/build_train_notebooks.py`), a note under
  Stage 4 in `PROGRESS.md`, and the Stage 4 tick in `PLAN.md` (line "text and image embedding
  neighbours").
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
4. Stage 4 image-embedding neighbours and same-budget tuning (Colab, notebook 05); Stage 2 RecTools
   cross-check (`uv add --no-sync`, then the sync as in `CLAUDE.md`).
5. Stage 12: demo video and preview GIF, screen-reader pass, the clean-clone run, portfolio
   entry.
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
