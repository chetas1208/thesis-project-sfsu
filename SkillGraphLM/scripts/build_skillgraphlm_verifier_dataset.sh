#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m skillgraphlm.train.build_verifier_dataset \
  --dataset-path data/source/skillspan_hf \
  --output-dir data/skillgraphlm \
  "${@}"
echo "Verifier dataset: data/skillgraphlm/verifier_train.jsonl and data/skillgraphlm/verifier_dev.jsonl"
