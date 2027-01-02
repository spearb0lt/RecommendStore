#!/usr/bin/env bash
# Watchdog for a Colab VM where the tuning and the full-catalog RL studies share one GPU and eight
# cores. Measured on a T4 VM (2027-01-01): five RL workers next to a SASRec tuning made its epoch
# 510 s instead of 88 s, and the cost was the CPU; with the tuning on cores 0-3, everything of
# `reco rl` on cores 4-7 and two RL workers awake, the tuning lost nothing.
#
#   nohup bash scripts/colab/governor.sh 2 >> /content/gov.log 2>&1 &
#
# Every minute: pin the processes, keep exactly N training workers (`reco.rl.sqn_job`) awake (the
# oldest ones; the rest sleep under SIGSTOP and keep their state). When the tuning log says
# ALLDONE, or when no tuning runs and the log is missing, wake every worker, give all cores back
# and end.
set -u
AWAKE="${1:-2}"
TUNE_LOG="${TUNE_LOG:-/content/tune.log}"
CORES="$(nproc)"
HALF=$((CORES / 2))
pin() { taskset -acp "$1" "$2" >/dev/null 2>&1 || true; }
stamp() { date -u '+%H:%M:%S'; }
while true; do
  if grep -aq 'ALLDONE' "${TUNE_LOG}" 2>/dev/null || { [ ! -f "${TUNE_LOG}" ] && ! pgrep -f 'reco train run' >/dev/null; }; then
    for pid in $(pgrep -f 'reco rl |reco\.rl\.sqn_job' || true); do
      pin "0-$((CORES - 1))" "${pid}"
      kill -CONT "${pid}" 2>/dev/null || true
    done
    echo "$(stamp) tuning ended: every worker awake on all cores"
    exit 0
  fi
  for pid in $(pgrep -f 'reco train run' || true); do pin "0-$((HALF - 1))" "${pid}"; done
  for pid in $(pgrep -f 'reco rl |reco\.rl\.sqn_job' || true); do pin "${HALF}-$((CORES - 1))" "${pid}"; done
  # workers, oldest first: the first N stay awake, the others sleep
  n=0
  for pid in $(ps -eo pid,etimes,args --sort=-etimes | awk '/reco\.rl\.sqn_job/ && !/awk/ {print $1}'); do
    n=$((n + 1))
    state="$(ps -o stat= -p "${pid}" 2>/dev/null | cut -c1)"
    if [ "${n}" -le "${AWAKE}" ]; then
      if [ "${state}" = "T" ]; then kill -CONT "${pid}" && echo "$(stamp) woke ${pid}"; fi
    else
      if [ -n "${state}" ] && [ "${state}" != "T" ]; then kill -STOP "${pid}" && echo "$(stamp) stopped ${pid}"; fi
    fi
  done
  sleep 60
done
