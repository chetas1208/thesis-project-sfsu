#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m skillgraphlm.pipeline.pipeline_runner --stage eval_gliner_baseline --config configs/skillgraphlm_training.yaml --mode full "$@"
