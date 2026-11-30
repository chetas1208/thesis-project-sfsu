#!/usr/bin/env bash
# T1 CPU finalisation: baseline matrix (phase A), SkillSpan-U (phase B), data audit incl. MiniLM embeddings (GPU venv python,
# CPU only). Launch: guardrails run cpu -- bash scripts/improve/t1_finalize_cpu.sh. Marker: logs/improve/t1_finalize_DONE.json
set -uo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
export PYTHONPATH="$ROOT/src" CUDA_VISIBLE_DEVICES= HF_HOME=/usr/data/models/skillllm-v2-stage2/hf_cache_a3 PYTHONHASHSEED=0
PY="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
rc=0
"$PY" -m skillgraphlm.improve.baseline_matrix > logs/improve/t1_matrix.log 2>&1 || rc=1
"$PY" -m skillgraphlm.improve.generalization_dataset > logs/improve/t1_skillspan_u.log 2>&1 || rc=1
HF_HOME=$HOME/.cache/huggingface "$PY" -m skillgraphlm.improve.data_audit > logs/improve/t1_audit.log 2>&1 || rc=1
printf '{"status":"%s","utc":"%s"}\n' "$([ $rc -eq 0 ] && echo complete || echo failed)" "$(date -u +%FT%TZ)" > logs/improve/t1_finalize_DONE.json
