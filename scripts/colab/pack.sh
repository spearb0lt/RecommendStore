#!/usr/bin/env bash
# Zip what a Colab VM has produced, for a browser download (results never go into git).
#   bash scripts/colab/pack.sh /content/r1.zip            numbers, settings, RL cells, logs
#   bash scripts/colab/pack.sh /content/m1.zip models     the same plus the saved models
set -euo pipefail
cd "$(dirname "$0")/../.."
out="${1:?zip path}"
paths=(configs/models)
for p in artifacts/eval artifacts/lab artifacts/rl/cells artifacts/rl/presets; do [ -e "$p" ] && paths+=("$p"); done
if [ "${2:-}" = "models" ]; then
  for p in artifacts/models artifacts/models_train artifacts/rank; do [ -e "$p" ] && paths+=("$p"); done
fi
rm -f "${out}"
zip -qr "${out}" "${paths[@]}" $(ls artifacts/rl/*.json 2>/dev/null) $(ls /content/*.log 2>/dev/null)
ls -l "${out}"
