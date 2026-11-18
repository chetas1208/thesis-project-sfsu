#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

mkdir -p artifacts/skillgraphlm data/skillgraphlm reports/skillgraphlm logs

test -d src/skillgraphlm
test -f configs/skillgraphlm.yaml
test -f configs/skillgraphlm_smoke.yaml
test -f configs/skillgraphlm_training.yaml
test -f data/source/skillspan_hf/train.json
test -f data/source/skillspan_hf/dev.json
test -f data/source/skillspan_hf/test.json

if find configs scripts src/skillgraphlm -type f \( -iname '*qwen*' -o -iname '*gemma*' -o -iname '*llama*' -o -iname '*skillspan_benchmark*' \) | grep -q .; then
  echo "Old active multi-model configs/scripts are still present." >&2
  find configs scripts src/skillgraphlm -type f \( -iname '*qwen*' -o -iname '*gemma*' -o -iname '*llama*' -o -iname '*skillspan_benchmark*' \) >&2
  exit 1
fi

PYTHONPATH=src python - <<'PY'
import importlib
for name in ["skillgraphlm", "yaml"]:
    importlib.import_module(name)
print("Python imports OK")
PY

ADAPTER_PATH="${SKILLGRAPHLM_MISTRAL_ADAPTER:-${SKILLLM_V2_MISTRAL_ADAPTER:-artifacts/mistral-small-3.1-24b-skillspan-lora}}"  # SKILLLM_V2_* = deprecated pre-rename name
if [[ ! -e "$ADAPTER_PATH" ]]; then
  echo "Warning: Mistral adapter not found at $ADAPTER_PATH. Smoke mode will use deterministic fallback extraction." >&2
fi

echo "Stage-2 setup validation passed."
