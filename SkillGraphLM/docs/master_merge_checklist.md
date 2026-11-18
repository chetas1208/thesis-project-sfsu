# Master Merge Checklist

- [ ] Original Stage-1 `SkillLLM_v2` master repo remains untouched during Stage-2 implementation.
- [ ] Stage-2 work is on `feature/skillllm-v2-cag-wrapper` (historical branch name).
- [ ] No active Qwen/Gemma/Llama experiment configs remain in `configs/`, `scripts/`, or `src/skillgraphlm/`.
- [ ] No old retry scripts remain active.
- [ ] `docs/legacy_benchmark_summary.md` documents benchmark evidence.
- [ ] `docs/removed_artifacts_manifest.md` documents removed or excluded artifacts.
- [ ] `bash scripts/setup_skillgraphlm.sh` passes.
- [ ] `bash scripts/run_skillgraphlm_smoke.sh 5` passes.
- [ ] `PYTHONPATH=src pytest tests/` passes.
- [ ] `bash scripts/run_skillgraphlm_extraction_ablation.sh 5` passes.
- [ ] `bash scripts/run_skillgraphlm_pipeline.sh --config configs/skillgraphlm_smoke.yaml --mode smoke` passes.
- [ ] Money table exists with six required rows.
- [ ] Reports exist under `reports/skillgraphlm/`.
- [ ] Final diff is reviewed before copying changes back to master.
