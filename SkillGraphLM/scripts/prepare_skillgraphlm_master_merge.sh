#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if find configs scripts src/skillgraphlm -type f \( -iname '*qwen*' -o -iname '*gemma*' -o -iname '*llama*' -o -iname '*retry*' -o -iname '*skillspan_benchmark*' \) | grep -q .; then
  echo "Active legacy model benchmark files remain:" >&2
  find configs scripts src/skillgraphlm -type f \( -iname '*qwen*' -o -iname '*gemma*' -o -iname '*llama*' -o -iname '*retry*' -o -iname '*skillspan_benchmark*' \) >&2
  exit 1
fi

test -f docs/SKILLLM_V2_STAGE2_PLAN.md
test -f docs/SKILLLM_V2_ARCHITECTURE.md
test -f docs/legacy_benchmark_summary.md
test -f docs/removed_artifacts_manifest.md
test -f reports/skillgraphlm/money_table.csv
test -f reports/skillgraphlm/money_table.md
test -f artifacts/skillgraphlm/bert_baseline/metrics.json
test -f artifacts/skillgraphlm/gliner_baseline/metrics.json
test -f artifacts/skillgraphlm/mistral_lora/metrics.json
test -f artifacts/skillgraphlm/mistral_boundary/metrics.json
test -f artifacts/skillgraphlm/mistral_gliner_taxonomy/metrics.json
test -f artifacts/skillgraphlm/full_cag_graph/metrics.json

PYTHONPATH=src pytest tests/skillgraphlm

echo "Merge readiness checks passed."
