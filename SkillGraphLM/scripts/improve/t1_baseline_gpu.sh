#!/usr/bin/env bash
# T1 phase A GPU job: dev tuning (seed 42) then final seeds, for A0 (bert-base-cased) and A1 (JobBERT), one worker process
# per model inside ONE guardrails slot. Launch:
#   setsid nohup /home/923873155/server-guardrails/bin/guardrails run --ram 16 gpu1 -- bash $ROOT/scripts/improve/t1_baseline_gpu.sh \
#       > logs/improve/t1_baseline_gpu.log 2>&1 &
# Resumable (per-run DONE.json). Writes logs/improve/t1_baseline_DONE.json when both workers finish.
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src" CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME=/usr/data/models/skillllm-v2-stage2/hf_cache_a3 HF_HUB_OFFLINE=1
PY="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
SEEDS="${T1_SEEDS:-42 43 44 45 46}"
worker() {
  local model="$1" tag="$2"
  "$PY" -m skillgraphlm.improve.baseline_tuning tune --model "$model" > "logs/improve/t1_${tag}_tune.log" 2>&1 || return 1
  "$PY" -m skillgraphlm.improve.baseline_tuning final --model "$model" --seeds $SEEDS > "logs/improve/t1_${tag}_final.log" 2>&1
}
worker "bert-base-cased" A0 & p0=$!
worker "jjzha/jobbert-base-cased" A1 & p1=$!
wait $p0; r0=$?; wait $p1; r1=$?
printf '{"status":"%s","rc_A0":%d,"rc_A1":%d,"utc":"%s"}\n' "$([ $r0 -eq 0 ] && [ $r1 -eq 0 ] && echo complete || echo failed)" $r0 $r1 "$(date -u +%FT%TZ)" > logs/improve/t1_baseline_DONE.json
