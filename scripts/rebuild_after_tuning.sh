#!/usr/bin/env bash
# Everything that is computed from the nine neural retrievers, built again after their tuned
# versions have been put into the checkout (`scripts/adopt_tuned.py --apply`).
#
#   bash scripts/rebuild_after_tuning.sh                  # every stage below, in order
#   bash scripts/rebuild_after_tuning.sh ranker exports   # only the stages named
#   ... >> artifacts/logs/rebuild-after-tuning.log 2>&1   # hours: keep the log
#
# What depends on sasrec, hstu, gru4rec, sasrec_gbce, sasrec_sampled, twotower, bpr, multvae and
# lightgcn was traced through the code on 2027-01-02 (note of that day in PROGRESS.md). Stages:
#   check        the adoption happened: its backup exists and every one of the nine has ten trials.
#   backup       copies what the stages below replace to artifacts/backup/before-tuning/derived/
#                (git cannot bring it back: artifacts/ is ignored). Then removes the stored
#                cold-start file and unfinished study files, so that no row of an old model stays.
#                Refuses to run twice.
#   ranker       `reco rank train`: the learned ranker `ltr` draws from six of the nine (training
#                period copies for its features, served copies for its test score). About 45
#                minutes on six threads. `ltr_lite` has classical sources only and is not touched.
#   complements  `reco eval complements`: bpr, twotower and sasrec are rows of its table. It also
#                tunes the complement model again from baskets (same seed and trials as before).
#   exports      item-to-item tables of sasrec and twotower, FAISS indexes of every model with
#                item vectors.
#   shuffle      `reco eval seq-shuffle` on the training-period models (half an hour), then
#                `reco data audit`, whose data card quotes it (asks the image host for headers).
#   studies      `reco eval ablation` (an hour) and `reco eval cold-start` (more; memory-heavy,
#                run nothing else next to it; a second call of this stage continues it).
#   measure      latency and memory of `for_you` and of the local profile. Quiet machine only.
#   pages        this project's side of the official-GRU4Rec check from its new test row (the
#                official side is kept: it does not depend on this project's model), leaderboard,
#                model cards (and docs/model-cards.md), the tuning page (and docs/tuning.md),
#                gate report.
#   pack         the files of the live profile, and its check.
#   docs         rewrites the model tables of README.md and docs/report.md from the saved test
#                rows (`scripts/results_tables.py`), then lists the other lines of the
#                hand-written documents that still show a number the stages above replaced
#                (`scripts/stale_numbers.py`, against the backup). It edits no prose; rewrite the
#                lines, then name this stage again until it lists none.
# Only when named:
#   gru4rec-check  trains the official GRU4Rec again and compares (GPU, 3.6 hours last time). Not
#                  needed for the cards: `pages` brings the saved check up to date.
#
# Not rebuilt because it does not read the nine: ltr_lite, the multi-task ranker, text and image
# vectors, semantic IDs, the similar-rail studies, the simulator, bandits, OPE, RL, experiments.
# Afterwards by hand: the numbers in README.md and docs/ (the `docs` stage lists the lines; the
# sentences around them are read by a person), a restart of any running API (models are cached in
# the process), the tests.
set -euo pipefail
cd "$(dirname "$0")/.."

NINE="sasrec hstu gru4rec sasrec_gbce sasrec_sampled twotower bpr multvae lightgcn"
BACKUP="artifacts/backup/before-tuning"
THREADS="${THREADS:-6}"
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(check backup ranker complements exports shuffle studies measure pages pack docs)

step() { echo "=== $(date '+%Y-%m-%d %H:%M:%S') | $*"; }
reco() { uv run --no-sync python -m reco "$@"; }

# what the stages replace; a path that does not exist is skipped
DERIVED=(
  configs/models/ltr.yaml
  configs/models/complement.yaml
  artifacts/models/ltr
  artifacts/models/complement
  artifacts/models_train/complement
  artifacts/models/sasrec_i2i
  artifacts/models/twotower_i2i
  artifacts/indexes
  artifacts/eval/val/ltr.json
  artifacts/eval/test/ltr.json
  artifacts/eval/tuning/ltr.json
  artifacts/eval/val/complement.json
  artifacts/eval/test/complement.json
  artifacts/eval/complements.json
  artifacts/eval/seqshuffle.json
  artifacts/eval/ablation.json
  artifacts/eval/coldstart.json
  artifacts/eval/checks/gru4rec_official.json
  artifacts/ops/gate/policy_for_you.json
  artifacts/ops/gate/profile_local.json
  artifacts/lab
  docs/model-cards.md
  docs/data-card.md
  docs/tuning.md
  artifacts/eval/tuning_report.json
)

for stage in "${STAGES[@]}"; do
  case "$stage" in
    check)
      step "check: the adoption"
      [ -d "${BACKUP}/configs/models" ] || { echo "no ${BACKUP}/configs/models: run scripts/adopt_tuned.py --apply first" >&2; exit 1; }
      for model in ${NINE}; do
        grep -q '^trials: 10$' "configs/models/${model}.yaml" || { echo "configs/models/${model}.yaml is not a ten-trial tuning" >&2; exit 1; }
        for dir in models models_train; do
          [ -f "artifacts/${dir}/${model}/model.json" ] || { echo "artifacts/${dir}/${model}/model.json is missing" >&2; exit 1; }
        done
      done
      echo "nine tuned models in place"
      ;;
    backup)
      step "backup: what the stages replace -> ${BACKUP}/derived"
      [ -e "${BACKUP}/derived" ] && { echo "${BACKUP}/derived exists: the backup was made already" >&2; exit 1; }
      for path in "${DERIVED[@]}"; do
        [ -e "${path}" ] || continue
        mkdir -p "${BACKUP}/derived/$(dirname "${path}")"
        cp -r "${path}" "${BACKUP}/derived/${path}"
      done
      # rows of the old models must not be read back by a study that continues a stored file
      rm -f artifacts/eval/coldstart.json artifacts/eval/seqshuffle.partial.json
      du -sh "${BACKUP}/derived" | cut -f1
      ;;
    ranker)
      step "ranker: reco rank train --threads ${THREADS}"
      reco rank train --threads "${THREADS}"
      uv run --no-sync python - <<'PY'
import yaml

cfg = yaml.safe_load(open("configs/models/ltr.yaml", encoding="utf-8"))
names = [s["model"] for s in cfg["params"]["sources"]]
assert len(names) == 14, f"ltr was trained on {len(names)} sources, not 14: {names}"
print("ltr sources:", ", ".join(names), "| validation", round(cfg["validation_score"], 4))
PY
      ;;
    complements)
      step "complements: reco eval complements --trials 10"
      reco eval complements --trials 10
      git diff --stat -- configs/models/complement.yaml
      ;;
    exports)
      step "exports: item-to-item tables of sasrec and twotower"
      reco serve export-topk --models sasrec,twotower
      step "exports: FAISS indexes"
      reco serve export-faiss
      ;;
    shuffle)
      step "shuffle: reco eval seq-shuffle --max-users 100000"
      reco eval seq-shuffle --max-users 100000
      step "shuffle: reco data audit (the data card quotes the study)"
      reco data audit
      ;;
    studies)
      step "studies: reco eval ablation"
      reco eval ablation
      step "studies: reco eval cold-start --resume (the stored file was removed by the backup stage)"
      reco eval cold-start --resume
      ;;
    measure)
      step "measure: for_you"
      reco ops measure-policy --policy for_you
      step "measure: the local profile"
      reco ops measure-profile --profile local
      ;;
    pages)
      step "pages: the GRU4Rec check, this project's side"
      reco train check-gru4rec --ours-only
      step "pages: leaderboard and cards"
      reco eval leaderboard
      reco eval export-markdown model_cards --out docs/model-cards.md
      step "pages: the tuning page (trials per model; test rows before and after, from the backup)"
      reco eval tuning-report --before "${BACKUP}"
      reco eval export-markdown tuning --out docs/tuning.md
      step "pages: gate report"
      reco ops gate-report
      ;;
    pack)
      step "pack: live profile"
      reco serve pack --profile live
      reco serve pack --profile live --check
      ;;
    docs)
      step "docs: the model tables of README.md and docs/report.md from the saved rows"
      uv run --no-sync python scripts/results_tables.py --write
      step "docs: hand-written lines that still show a replaced number"
      code=0
      uv run --no-sync python scripts/stale_numbers.py --backup "${BACKUP}" || code=$?
      if [ "${code}" -eq 1 ]; then
        echo "rewrite the named lines above by hand, then: bash scripts/rebuild_after_tuning.sh docs"
      elif [ "${code}" -ne 0 ]; then
        exit "${code}"
      fi
      ;;
    gru4rec-check)
      step "gru4rec-check: the official implementation against the tuned model (GPU, hours)"
      reco train check-gru4rec --repo artifacts/external/GRU4Rec_PyTorch_Official
      ;;
    *)
      echo "unknown stage: ${stage}" >&2
      exit 2
      ;;
  esac
done
step "done: ${STAGES[*]}"
