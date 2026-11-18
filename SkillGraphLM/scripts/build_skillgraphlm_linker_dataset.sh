#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m skillgraphlm.pipeline.pipeline_runner --stage build_linker_dataset --config configs/skillgraphlm_training.yaml --mode full "$@"
