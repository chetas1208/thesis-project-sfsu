#!/usr/bin/env bash
# T3 GPU chain, run under `guardrails run --ram 16 gpu1 -- bash scripts/improve/t3_chain.sh` (one slot, sequential, resumable).
set -u
ROOT=/usr/data/models/skillgraphlm_improve/SkillGraphLM
PY="/home/923873155/Sem 4 Research/SkillLLM_v2/.venv/bin/python"
export PYTHONPATH=$ROOT/src CUDA_DEVICE_ORDER=PCI_BUS_ID HF_HOME=/usr/data/models/skillgraphlm_improve/hf_cache
cd $ROOT
"$PY" -m skillgraphlm.train.train_boundary_corrector --out $ROOT/artifacts/skillgraphlm/improve/boundary_v2 --synth-train 3000 --epochs 2 --pos-weight 4 >> logs/improve/t3_boundary_v2.log 2>&1
"$PY" -m skillgraphlm.improve.linker.pipeline --tag _bge --ce-base BAAI/bge-reranker-base --max-rows 40000 >> logs/improve/t3_linker_bge.log 2>&1
echo done > logs/improve/t3_chain_DONE
