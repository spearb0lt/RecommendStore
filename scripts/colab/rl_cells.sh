#!/usr/bin/env bash
# Compute named full-catalog reward-preset cells side by side (SIMULATED DATA), then run the rl
# stage of the clean-clone run, which reads every cell and writes the summaries.
#
#   nohup bash scripts/colab/rl_cells.sh flat_examination:2 redundancy:2 cascade:0 cascade:1,2 \
#     > /content/rl.log 2>&1 < /dev/null &
#
# Each argument is variant:seeds and gets a process of its own (log
# /content/rl_<variant>_<seeds>.log). A cell is one training run, a (variant, seed) pair, and is
# saved when it ends (artifacts/rl/cells/r2_presets__<variant>__s<seed>.json). A cell that is
# already there is read, not computed: put the cells saved from an earlier VM into that folder
# before this starts, and name here only the missing ones. Without arguments only the rl stage
# runs. The world is fitted first because every cell reads it.
#
# A VM can end without notice: take a zip whenever "cell files" in the log has grown.
set -uo pipefail
cd "$(dirname "$0")/../.."
stamp() { date -u '+%Y-%m-%d %H:%M:%S'; }

echo "=== $(stamp) UTC | world (SIMULATED DATA)"
uv run --no-sync python -m reco sim fit-world || exit 1

pids=()
for cell in "$@"; do
  variant="${cell%%:*}"
  seeds="${cell#*:}"
  log="/content/rl_${variant}_${seeds//,/-}.log"
  echo "=== $(stamp) UTC | cells ${variant}, seeds ${seeds} -> ${log}"
  uv run --no-sync python -m reco rl presets --items 0 --sessions 400000 --eval-sessions 50000 --device cuda --variants "${variant}" --seeds "${seeds}" > "${log}" 2>&1 &
  pids+=("$!")
  sleep 20
done

failed=0
for pid in "${pids[@]:-}"; do
  [ -n "${pid}" ] || continue
  wait "${pid}" || failed=1
done
echo "=== $(stamp) UTC | cells ended (failed=${failed}): $(find artifacts/rl/cells -name '*.json' | wc -l) cell files"
if [ "${failed}" != 0 ]; then
  echo "CELLSFAILED"
  exit 1
fi

bash scripts/clean_clone_run.sh rl && echo "RLDONE"
