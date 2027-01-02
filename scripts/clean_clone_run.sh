#!/usr/bin/env bash
# The pipeline from a clean clone on a Linux machine: install, build the catalog, evaluate the
# classical models, fit and evaluate the neural ones, print the test scores. Every model is
# fitted with the settings configs/models/ records, so this checks the models, not the searches
# that chose the settings (a search is repeated with `reco train run --models M --trials 10
# --max-minutes 90`, or for several models by scripts/colab/tune_loop.sh).
#
#   git clone https://github.com/spearb0lt/RecommendStore.git && cd RecommendStore
#   bash scripts/clean_clone_run.sh                    # every stage below, in order
#   bash scripts/clean_clone_run.sh install data       # only the stages named
#
# Stages: install, data, classical, neural, summary, and (only when named) rest and rl.
#   install    uv sync from the lock file. The lock takes torch from the CPU index on Linux (CI has
#              no GPU); on a machine with an NVIDIA GPU the CUDA build of the same version replaces it,
#              and torchvision is taken from the same index so that the two match.
#   data       `reco data all` (downloads about 1 GB, streams about 8 GB, stores neither) and
#              `reco data validate`.
#   classical  `reco eval run` with the tuned settings of configs/models/.
#   neural     the text vectors (the two-tower model reads them), then `reco train refit` for
#              NEURAL: each model's two copies from its recorded settings and number of epochs.
#   summary    dataset version and the test scores of every model that was evaluated.
#   rest       the models the five stages leave out: Mult-VAE and LightGCN (recorded settings),
#              the text vectors if `neural` did not make them, the two learned rankers (six
#              trials; they read the retrievers of the stages before), the image vectors (asks
#              for every product photo once, keeps none) and the semantic-ID retriever (recorded
#              settings).
#   rl         SIMULATED DATA: the reward-preset studies at the whole catalog and the preset models
#              for serving (needs the GPU; hours).
#
# Written for a Colab VM with a T4 (docs in notebooks/README.md). Nothing is uploaded anywhere: the
# results stay under artifacts/, which git ignores. The dataset states no licence; keep them private.
set -euo pipefail
cd "$(dirname "$0")/.."

NEURAL="${NEURAL:-sasrec,gru4rec,sasrec_sampled,sasrec_gbce,hstu,twotower,bpr}"
# the sources of configs/models/ltr.yaml and ltr_lite.yaml, with their list lengths
LTR_LITE_SOURCES="${LTR_LITE_SOURCES:-rp3beta:150,ease:150,itemknn:100,copurchase:100,als:100,trending:50,popular:50}"
LTR_SOURCES="${LTR_SOURCES:-rp3beta:150,ease:150,itemknn:100,copurchase:100,als:100,sasrec:150,gru4rec:100,twotower:150,multvae:100,bpr:100,lightgcn:100,text_emb:100,trending:50,popular:50}"
STAGES=("$@")
[ ${#STAGES[@]} -eq 0 ] && STAGES=(install data classical neural summary)

step() { echo "=== $(date -u '+%Y-%m-%d %H:%M:%S') UTC | $*"; }
reco() { uv run --no-sync python -m reco "$@"; }

for stage in "${STAGES[@]}"; do
  case "$stage" in
    install)
      step "install (commit $(git rev-parse --short HEAD))"
      command -v uv >/dev/null 2>&1 || pip install -q uv
      uv sync --frozen --group train
      if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi >/dev/null 2>&1; then
        version="$(uv run --no-sync python -c 'import torch; print(torch.__version__.split("+")[0])')"
        step "GPU found: torch ${version} from the CUDA 12.6 index replaces the CPU build"
        # --python: on Colab uv installs into the system Python unless told otherwise. The local
        # version is named in full: a bare version is satisfied by the CPU build already there.
        # torchvision comes from the same index in the same step: the lock's Linux wheel is built
        # for another CUDA version and refuses to import next to this torch ("compiled with
        # different CUDA major versions"), which takes sentence-transformers and open_clip with
        # it (found 2027-01-02, when the text vectors failed in a VM). The resolver picks the
        # torchvision release that names this torch.
        uv pip install -q --python .venv/bin/python --reinstall-package torch --reinstall-package torchvision \
          "torch==${version}+cu126" torchvision --index-url https://download.pytorch.org/whl/cu126
      fi
      uv run --no-sync python -c 'import torch, torchvision; print("torch", torch.__version__, "| torchvision", torchvision.__version__, "| CUDA:", torch.cuda.is_available())'
      ;;
    data)
      step "data: reco data all"
      reco data all
      step "data: reco data validate"
      reco data validate
      ;;
    classical)
      step "classical: reco eval run"
      reco eval run
      ;;
    neural)
      # The two-tower model reads the text vectors and trains without them if the file is missing
      # (it says "text features off"), which is what the run of 2027-01-01 did.
      if [ ! -f artifacts/embeddings/text.npy ]; then
        step "neural: text vectors (the two-tower model reads them)"
        reco train embed-text
      fi
      step "neural, recorded settings: ${NEURAL}"
      reco train refit --models "${NEURAL}"
      ;;
    summary)
      step "summary"
      uv run --no-sync python - <<'PY'
import json
from pathlib import Path

manifest = json.loads(Path("data/processed/manifest.json").read_text())
stats = json.loads(Path("data/processed/stats.json").read_text())
counts = {k: stats[k] for k in ("items", "categories", "users", "interactions") if k in stats}
print("dataset_version", manifest.get("dataset_version"), "|", json.dumps(counts))
print(f"{'model':16s} {'ndcg@10':>9s} {'recall@10':>10s} {'coverage@10':>12s} {'users':>7s}")
for path in sorted(Path("artifacts/eval/test").glob("*.json")):
    row = json.loads(path.read_text())
    m = row["metrics"]
    print(
        f"{row['model']:16s} {m['ndcg@10']['value']:9.6f} {m['recall@10']['value']:10.6f}"
        f" {m['coverage@10']['value']:12.6f} {row['n_users']:7d}"
    )
PY
      ;;
    rest)
      step "rest: Mult-VAE and LightGCN, recorded settings"
      reco train refit --models multvae,lightgcn
      if [ ! -f artifacts/embeddings/text.npy ]; then
        step "rest: text vectors and their neighbour model"
        reco train embed-text
      fi
      step "rest: training-period copies of the classical retrievers"
      reco rank prepare
      step "rest: ranker over fourteen retrievers (ltr)"
      reco rank train --sources "${LTR_SOURCES}"
      step "rest: ranker over seven classical retrievers, no text vectors (ltr_lite)"
      reco rank train --name ltr_lite --text-model "" --sources "${LTR_LITE_SOURCES}"
      step "rest: image vectors and their neighbour model"
      reco train embed-images
      step "rest: semantic-ID retriever"
      reco train refit --models semantic_ids
      ;;
    rl)
      step "rl (SIMULATED DATA): fit the world"
      reco sim fit-world
      step "rl: presets at the whole catalog"
      reco rl presets --items 0 --sessions 400000 --eval-sessions 50000 --device cuda
      step "rl: ratio sweep"
      reco rl ratio --items 0 --sessions 400000 --device cuda
      step "rl: SQN against SAC"
      reco rl modes --items 0 --sessions 400000 --device cuda
      step "rl: preset models for serving"
      reco rl export-presets --device cuda
      reco rl report
      ;;
    *)
      echo "unknown stage: ${stage}" >&2
      exit 2
      ;;
  esac
done
step "done: ${STAGES[*]}"
