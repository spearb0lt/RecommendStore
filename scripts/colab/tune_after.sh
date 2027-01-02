#!/usr/bin/env bash
# Queue more models behind a tune_loop.sh that is already running, without stopping it.
#
#   nohup bash scripts/colab/tune_after.sh twotower bpr multvae lightgcn > /content/tune_after.log 2>&1 &
#
# Waits for the running loop to end, takes its ALLDONE line out of the log (the watchdog would
# otherwise wake every RL worker while tuning goes on), starts the watchdog again if it has
# already ended, makes the text vectors if they are missing (the two-tower model reads them) and
# runs a second loop into the same log.
set -uo pipefail
cd "$(dirname "$0")/../.."
LOG="${TUNE_LOG:-/content/tune.log}"
while pgrep -f 'colab/tune_loop.sh' >/dev/null; do sleep 15; done
sed -i 's/| ALLDONE$/| first loop done, more models follow/' "${LOG}"
sleep 2
pgrep -f 'colab/governor.sh' >/dev/null || (nohup bash scripts/colab/governor.sh "${AWAKE:-2}" >> /content/gov.log 2>&1 &)
if [ ! -f artifacts/embeddings/text.npy ]; then
  echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | text vectors" >> "${LOG}"
  uv run --no-sync python -m reco train embed-text >> "${LOG}" 2>&1
fi
bash scripts/colab/tune_loop.sh "$@" >> "${LOG}" 2>&1
