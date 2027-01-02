#!/usr/bin/env bash
# One screen of state for a Colab VM: clock, uptime, GPU, tuning progress, RL cells, workers.
cd "$(dirname "$0")/../.."
date -u '+%Y-%m-%d %H:%M:%S UTC'; uptime
nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader 2>/dev/null
echo "--- tuning"; grep -a 'trial\|===\|FAILED\|test:' /content/tune.log 2>/dev/null | tail -n "${1:-6}" | cut -c1-150
echo "--- RL cells: $(ls artifacts/rl/cells 2>/dev/null | wc -l)"
ls artifacts/rl/cells 2>/dev/null | sed 's/__s[0-9]*\.json//' | sort | uniq -c
echo "--- processes (T = asleep)"
ps -eo pid,stat,etime,args | grep -a '[r]eco train run\|[r]eco rl \|[s]qn_job\|[g]overnor\|[c]lean_clone' | cut -c1-130
df -h /content | tail -1
