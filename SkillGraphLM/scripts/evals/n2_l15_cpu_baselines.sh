#!/usr/bin/env bash
# N2: CPU baselines (fair JobBERT, token-lookup, GLiNER zero-shot) on the L15 metamorphic inputs.
#   setsid nohup /home/923873155/server-guardrails/bin/guardrails run --ram 8 cpu -- bash <ROOT>/scripts/evals/n2_l15_cpu_baselines.sh > <ROOT>/logs/evals_gpu/l15_cpu_baselines.log 2>&1 &
set -uo pipefail
REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${REPO_ROOT}"
PY="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
export CUDA_VISIBLE_DEVICES="" HF_HOME=/usr/data/models/skillllm-v2-stage2/hf_cache_a3 TOKENIZERS_PARALLELISM=false PYTHONPATH="${REPO_ROOT}/src" OMP_NUM_THREADS=4
"${PY}" scripts/evals/gpu_baselines_infer.py --job l15 --input inputs/evals/research/L15_metamorphic/transformed_docs.jsonl --systems token_lookup bert_fair gliner_zeroshot --device cpu
echo "done $(date -u +%FT%TZ)"
