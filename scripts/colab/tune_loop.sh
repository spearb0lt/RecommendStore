#!/usr/bin/env bash
# Same-budget tuning on a Colab VM, one model after another: ten trials each, 90 minutes at most
# for one fit. A model that fails prints FAILED and the loop goes on; ALLDONE marks the end (the
# watchdog in governor.sh waits for that line).
#
#   nohup bash scripts/colab/tune_loop.sh gru4rec sasrec_gbce sasrec_sampled >> /content/tune.log 2>&1 &
#
# Each finished model rewrites configs/models/<m>.yaml, artifacts/eval/{val,test}/<m>.json and
# artifacts/models/<m>. Take a zip (pack.sh) after every model: a Colab VM can end without notice.
set -uo pipefail
cd "$(dirname "$0")/../.."
TRIALS="${TRIALS:-10}"
MAX_MINUTES="${MAX_MINUTES:-90}"
for model in "$@"; do
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | tune ${model}: ${TRIALS} trials"
  if uv run --no-sync python -m reco train run --models "${model}" --trials "${TRIALS}" --max-minutes "${MAX_MINUTES}"; then
    echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | DONE ${model}"
  else
    echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | FAILED ${model}"
  fi
done
echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | ALLDONE"
