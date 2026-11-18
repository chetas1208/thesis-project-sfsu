#!/usr/bin/env bash
# N2 (L15/L16): run a python script on one physical GPU from THIS checkout (worktree-safe; gpu_run.sh hard-codes the old root).
#   bash scripts/evals/gpu_n2_run.sh <gpu_index> <script.py> [args...]
# Launch detached through guardrails, e.g.
#   setsid nohup /home/923873155/server-guardrails/bin/guardrails run --ram 16 gpu0 -- bash <ROOT>/scripts/evals/gpu_n2_run.sh 0 \
#     scripts/evals/gpu_anchor_infer.py --job l15_anchor --input inputs/evals/research/L15_metamorphic/transformed_docs.jsonl \
#     --shard 0 --num-shards 2 > <ROOT>/logs/evals_gpu/l15_anchor_s0.log 2>&1 &
set -euo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
GPU="$1"; shift
PYTHON_BIN="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
export PYTHONPATH="${REPO_ROOT}/src"
export TOKENIZERS_PARALLELISM=false
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES="${GPU}"
export WANDB_DISABLED=true
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "start $(date -u +%FT%TZ) gpu=${GPU} args=$*"
"${PYTHON_BIN}" "$@"
echo "end $(date -u +%FT%TZ)"
