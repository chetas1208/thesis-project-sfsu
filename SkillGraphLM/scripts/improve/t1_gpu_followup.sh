#!/usr/bin/env bash
# T1 GPU follow-up (runs ALONE on gpu1 after t1_baseline_gpu.sh): GLiNER dev-tuned A2b (+ its isolated cost) and
# isolated inference-cost re-measurement of the final A0/A1 seed checkpoints. Resumable. Marker: logs/improve/t1_followup_DONE.json
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src" CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME=/usr/data/models/skillllm-v2-stage2/hf_cache_a3
PY="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
rc=0
[ -f reports/skillgraphlm/improvements/A_baseline_fairness/gliner_tuned/DONE.json ] || \
  "$PY" -m skillgraphlm.improve.gliner_tuning > logs/improve/t1_gliner_full.log 2>&1 || rc=1
for m in bert-base-cased jjzha/jobbert-base-cased; do
  HF_HUB_OFFLINE=1 "$PY" -m skillgraphlm.improve.baseline_tuning measure --model "$m" >> logs/improve/t1_measure.log 2>&1 || rc=1
done
printf '{"status":"%s","utc":"%s"}\n' "$([ $rc -eq 0 ] && echo complete || echo failed)" "$(date -u +%FT%TZ)" > logs/improve/t1_followup_DONE.json
