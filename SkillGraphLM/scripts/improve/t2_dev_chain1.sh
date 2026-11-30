#!/usr/bin/env bash
# T2 dev-grid chain (lr 1.5e-5 recipes + NLL mining) on ONE assigned GPU slot (default gpu0). Resumable: every step skips finished output.
# Each step first waits until the GPU has >= NEED_GB free (another tenant may hold it); it never starts on top of a foreign job.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
I=artifacts/skillgraphlm/improve; S=$I/robust_set; RUN=scripts/improve/t2_run.sh
GPU_IDX="${T2_GPU_INDEX:-0}"; NEED_GB="${T2_NEED_GB:-20}"
wait_free() {
  until [ "$(nvidia-smi -i "$GPU_IDX" --query-gpu=memory.free --format=csv,noheader,nounits)" -ge $((NEED_GB * 1024)) ]; do sleep 60; done
}
step() { wait_free; "$RUN" "$@"; }
dev_cfg() {  # name mixture lr
  step train --train-file $I/mix/$2.jsonl --out-adapter $I/$1/adapter --seed 1 --lr $3
  step gen --adapter $I/$1/adapter --set dev_clean=$S/dev_clean.jsonl --set dev_probe=$S/dev_probe.jsonl --out-dir $I/$1/eval
}
dev_cfg dev_e2_h00_lr15_s1 e2_h00_s1 1.5e-5
step nll --batch-size 2 --set pool=$S/scored_pool.jsonl --set devprobe=$S/dev_probe.jsonl --out-dir $I/anchor_stage1/nll
dev_cfg dev_e2_t25_lr15_s1 e2_t25_h00_s1 1.5e-5
