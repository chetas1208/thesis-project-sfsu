#!/usr/bin/env bash
# Run one T2 GPU command through server-guardrails on GPU0 (one job per GPU; ROOT = repo root).
#   setsid nohup scripts/improve/t2_run.sh gen --set dev=... --out-dir ... > logs/improve/<job>.log 2>&1 &
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
GPU="${T2_GPU:-gpu0}"
PY="${T2_PYTHON:-/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python}"
exec /home/923873155/server-guardrails/bin/guardrails run --ram 16 "$GPU" -- /usr/bin/env \
  PYTHONPATH="$ROOT/src" CUDA_DEVICE_ORDER=PCI_BUS_ID WANDB_DISABLED=true PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  TOKENIZERS_PARALLELISM=false "$PY" "$ROOT/scripts/improve/${T2_SCRIPT:-t2_gpu.py}" "$@"
