#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
PYTHONPATH=src python -m skillgraphlm.train.train_span_verifier \
  --data-dir data/skillgraphlm \
  --output-dir artifacts/skillgraphlm/span_verifier
echo "Verifier artifact: artifacts/skillgraphlm/span_verifier/verifier_config.json"
