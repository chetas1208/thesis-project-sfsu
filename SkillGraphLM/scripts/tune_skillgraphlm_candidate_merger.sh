#!/usr/bin/env bash
# tune_skillgraphlm_candidate_merger.sh
#
# Dev-set grid search over the "add-only" policy in
# skillgraphlm.extract.candidate_merger.CandidateMerger (see
# src/skillgraphlm/train/tune_candidate_merger.py). The merger never removes a
# candidate whose metadata.sources includes "mistral"; this tuning only
# decides how permissive the merger is about ADDING brand-new
# GLiNER/dictionary-only spans on top of the cached Raw Mistral LoRA dev
# predictions. Falls back to a no-op (mistral-only passthrough) config if
# nothing beats that baseline on Exact Span F1 within the Soft Skill F1
# guardrail.
#
# Requires artifacts/skillgraphlm/mistral_lora/predictions_dev.jsonl, produced
# by scripts/generate_skillgraphlm_dev_predictions.sh.
#
# CPU-only (runs GLiNER + dictionary extractors to build a dev candidate
# cache); no Mistral inference or retraining.
#
# Writes:
#   artifacts/skillgraphlm/candidate_merger/dev_candidates_cache.jsonl
#   artifacts/skillgraphlm/candidate_merger/tuned_config.yaml
#   artifacts/skillgraphlm/candidate_merger/dev_tuning_results.csv
#   reports/skillgraphlm/candidate_merger_tuning.md
#
# Usage:
#   bash scripts/tune_skillgraphlm_candidate_merger.sh

set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

export PYTHONPATH=src
export TOKENIZERS_PARALLELISM=false
export WANDB_DISABLED=true

PYTHON_BIN="${PYTHON_BIN:-/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python}"
if [ ! -x "${PYTHON_BIN}" ]; then
    PYTHON_BIN="$(command -v python)"
fi

DEV_PREDICTIONS="artifacts/skillgraphlm/mistral_lora/predictions_dev.jsonl"
if [ ! -f "${DEV_PREDICTIONS}" ]; then
    echo "FATAL: ${DEV_PREDICTIONS} missing."
    echo "       Run scripts/generate_skillgraphlm_dev_predictions.sh first."
    exit 1
fi

echo "============================================================"
echo "SkillGraphLM: candidate merger dev-set tuning"
echo "Started : $(date)"
echo "============================================================"

"${PYTHON_BIN}" -m skillgraphlm.train.tune_candidate_merger "$@"

echo "============================================================"
echo "Done: $(date)"
echo "Tuned config: artifacts/skillgraphlm/candidate_merger/tuned_config.yaml"
echo "Report      : reports/skillgraphlm/candidate_merger_tuning.md"
echo "============================================================"
