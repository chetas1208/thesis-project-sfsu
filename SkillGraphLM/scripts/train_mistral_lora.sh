#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m skillgraphlm.pipeline.pipeline_runner --stage train_or_verify_mistral_lora --config configs/skillgraphlm_training.yaml --mode full "$@"
