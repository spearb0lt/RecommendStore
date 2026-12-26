# Pick up here

Written for a new session (any model) that has none of the previous conversation. Read this file
top to bottom, then `CLAUDE.md` (rules, commands, machine limits), then the "Resume here" section
of `PROGRESS.md`. `PLAN.md` section 16 is the checklist. Last update: 2026-12-26, 09:30 local.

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
- In the browser (Colab or the local store): open new tabs, never close the owner's tabs. Never
  type a key or password into a page.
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

- Public repository `spearb0lt/RecommendStore`, branch `main`. Last pushed commits: `54b5c64`
  (HSTU results and write-up, the search among a part of the catalog, the new-item evaluation
  change, README rows, model cards, notebooks, both model configs, the HSTU plan tick) and
  `f42bb98` (this file). CI on `54b5c64` had not been checked when this was written
  (`gh run list --limit 3`); `1d2f088` before them was green.
- **Uncommitted in the working tree:** `docs/semantic-ids.md`, `docs/report.md`,
  `reco/eval/cards.py`, `PROGRESS.md` (section 5 says what each still needs). `git status --short` shows it.
- Servers: none running (API and web dev server were stopped at 08:42). Docker Desktop runs the
  `core` profile only (Postgres, Valkey).
- Background job at 09:30: `reco eval cold-start --resume` (section 5, step 1).

## 5. The task in flight: finishing two Stage 11 items

Both models are trained, evaluated and saved. What is left is one evaluation rerun, the write-ups
and the commit.

### What is already done (committed in `54b5c64` unless marked)

| File | What changed |
|---|---|
| `reco/models/base.py` | `Recommender.score_among(batch, items)`: scores when only `items` may be recommended; default is columns of `score` |
| `reco/models/semantic.py` | `CodeIndex.restricted_to(items)`; `generate(..., search=)`; `SemanticIDModel.generate(among=)` and `score_among` (a beam search among the given items only) |
| `reco/eval/coldstart.py` | `new_item_recall` uses `score_among` for a model that overrides it; new fields `share_of_top@50` (share of the model's own top 50 over the whole catalog that is new items; only items scored above the row median count), `share_of_catalog`, `searched_among_new_items`; the Lab document has the new column and text |
| `reco/eval/cards.py` | card notes for `semantic_ids`, serving note for family `generative` |
| `tests/unit/test_semantic_ids.py`, `tests/unit/test_coldstart.py` | tests for all of the above (26 pass: `uv run --no-sync pytest -q tests/unit/test_semantic_ids.py tests/unit/test_coldstart.py`) |
| `docs/hstu.md` | sections 4 (results) and 5 (limits), final |
| `docs/semantic-ids.md` (**uncommitted**) | complete: test rows, the new-item block, the search among a part of the catalog, limits |
| `docs/report.md` (**uncommitted**) | rows for `hstu` and `semantic_ids` in section 4, summary point 4, the cold-start table of section 5, section 12 rewritten, section 17 line |
| `README.md` | two rows in the results table, "All 23 models" |
| `docs/model-cards.md` | regenerated, 23 models |
| `docs/architecture.md` | link to the report, HSTU in the models row |
| `notebooks/README.md`, notebooks 04, 05, 06 | measured times; notebooks rebuilt because they embed the changed library files |
| `PROGRESS.md`, `PLAN.md` | HSTU note under Stage 11 (final), "Resume here" rewritten, HSTU ticked with its real scope |
| `configs/models/hstu.yaml`, `configs/models/semantic_ids.yaml` | new, to be committed |

Ruff was clean on `reco` and `tests` after these edits.

### Numbers measured in this session (sources in brackets)

HSTU against SASRec, one trial each, 50,000 users (`artifacts/eval/{val,test}/hstu.json`,
`artifacts/logs/hstu.log`): validation NDCG@10 0.0133 [0.0127, 0.0140] against 0.0131; test 0.0124
[0.0118, 0.0131] against 0.0127 [0.0121, 0.0133]; Recall@10 0.0196 against 0.0207; coverage 0.167
against 0.176; best epoch 4 of 7 against 6 of 9; one layer 46,994 parameters against 74,784. Not
separated. Cold start: new users 0.0172, 0.0205, 0.0234, 0.0310 after 1, 2, 3, 5 events (SASRec
0.0164, 0.0213, 0.0239, 0.0309); new items at the random level.

Semantic IDs (`artifacts/eval/{val,test}/semantic_ids.json`, `artifacts/logs/semantic-ids.log`):
validation NDCG@10 0.0077 [0.0072, 0.0082]; test 0.0072 [0.0068, 0.0077], Recall@10 0.0125,
Recall@50 0.0358, coverage 0.038. Run cost 5 h 21 min with the first decoder. After
`reco train upgrade-semantic` the search is 4.7 times faster (116 ms to 25 ms a history at 100
beams, same items). Through the engine: p50 35 ms, p95 45 ms, 324 MB. New users, NDCG@10 after 1,
2, 3, 5 events: 0.0110, 0.0135, 0.0158, 0.0189.

**The new-item finding, which is why the evaluator was changed.** Under the first evaluation
(`score()` columns of the new items) the semantic-ID model sat at the random level: recall@10
0.0056. Its 100 beams over the whole catalog hold almost no new item, so `score()` gave nearly
every new item minus infinity. Searched among the new items only it is the second best model of
the store on them (numbers below). Both facts are in the write-ups.

### Steps left, in order (state at 09:30)

Done since the first version of this file: the cold-start rerun finished at 09:24 with the
semantic-ID model searched among the new items (**recall@10 0.0706, recall@50 0.137, NDCG@10
0.0419 on 20,000 users; 0.0089% of its own top 50 are new items**; saved copy
`artifacts/eval/coldstart.pass2.json`). `docs/semantic-ids.md` (new-item block, sections 2, 3, 5),
`docs/report.md` (summary point 4, section 5 cold-start table, section 12), the card note in
`reco/eval/cards.py` and the Stage 11 note in `PROGRESS.md` are written with those numbers and are
**uncommitted**.

1. **Recomputation of every model except `semantic_ids`** under the median rule of
   `share_of_top@50`. Started 09:25:
   `uv run --no-sync python -m reco eval cold-start --resume > artifacts/logs/coldstart-all-3.log 2>&1`
   (about 25 minutes; `ltr` takes 13). Finished when the log's last model line is `twotower` and
   `artifacts/eval/coldstart.json` has `"complete": true` and 25 models. If it died, run the same
   command again; it keeps what is finished.
2. **Check three sentences against the recomputed file** (they were written from the pass before
   the rule change): in `docs/report.md` section 5 and `docs/semantic-ids.md` section 4 the column
   "in its own top 50" says `twotower` 1.4%, `ltr` 0.9%, `text_emb` 8.1%, `category_affinity` 8.4%,
   interaction-only models 0.00% to 0.05%, `random` 6.9%; and the report says "only the two models
   that use no interactions at all show new items at about their share of the catalog". Read the
   values with:

   ```bash
   uv run --no-sync python -c "
   import json; d=json.load(open('artifacts/eval/coldstart.json'))
   for n,m in d['models'].items(): i=m['new_items']; print(n, round(i['recall@10'],4), round(i['recall@50'],4), f\"{i['share_of_top@50']:.3%}\")"
   ```

   Correct the documents where they differ.
3. Regenerate the cards: `uv run --no-sync python -m reco eval cards`, then
   `uv run --no-sync python -m reco eval export-markdown model_cards --out docs/model-cards.md`.
4. `PROGRESS.md`: under the Stage 5 cold-start table add one line pointing to the Stage 11 note
   (two models and one column were added later that day). Rewrite "Resume here" once the semantic
   item is committed.
5. **`PLAN.md` section 16**: tick "Semantic IDs and generative retrieval (TIGER)" (its `[U]`
   licence note is resolved: GRID is licensed for non-commercial research only, nothing copied),
   "A technical report or blog series" (`docs/report.md`), and in Stage 12 "README in your
   established style ..." and "Architecture document, component map, decision log, model and data
   cards" (all exist: README sections, `docs/architecture.md` sections 3 and 5,
   `docs/model-cards.md`, `docs/data-card.md`). "HSTU" is already ticked.
6. **Checks, commit, push**: `uv run --no-sync ruff check . && uv run --no-sync ruff format --check .`;
   `uv run --no-sync pytest -q -m "not train" tests/unit -k "notebook or card or coldstart or semantic"`;
   commit `docs/semantic-ids.md`, `docs/report.md`, `docs/model-cards.md`, `reco/eval/cards.py`,
   `PROGRESS.md`, `PLAN.md`, `PICKUP.md`; push; check CI with `gh run list --limit 3`.
7. **Browser check of the Lab's cold-start page** (`/lab/docs/cold_start`): start
   `uv run --no-sync python -m reco serve api --port 8000` and `npm run dev -- --port 3000` in
   `apps/web`, look at the new column and the paragraph about searching models, stop both and make
   sure nothing listens on 3000 or 8000. Already checked in a browser at 08:41: the three-seed
   constrained section of `/lab/docs/rl`, and the policies `hstu` and `semantic_ids` on
   `/lab/compare` (both serve a full list).

## 6. After that, in this order

1. Dependency sync with no Python job running
   (`export TMP="$(pwd -W)/.uvtmp" TEMP="$(pwd -W)/.uvtmp"; uv sync --group train --group mlops`),
   then the full suites: `-m "not train"`, `-m train`, and the integration tests on Postgres with
   `TEST_DATABASE_URL`; rerun `tests/unit/test_feature_store.py`.
2. The official GRU4Rec check, alone on the GPU (hours):
   `uv run --no-sync python -m reco train check-gru4rec --repo artifacts/external/GRU4Rec_PyTorch_Official`.
   The clone stays in the gitignored `artifacts/external/`; nothing of it is vendored.
3. Stage 7 leftovers on the GPU: full-catalog RL runs, `reco rl export-presets`, the full
   RetailRocket benchmark.
4. Stage 4 image-embedding neighbours and same-budget tuning (Colab, notebook 05); Stage 2 RecTools
   cross-check (`uv add --no-sync`, then the sync of step 1).
5. Stage 12: demo video and preview GIF, Lighthouse on a quiet machine, screen-reader pass, the
   clean-clone run, portfolio entry.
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
