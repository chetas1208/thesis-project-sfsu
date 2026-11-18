# SkillGraphLM Artifact Index

## Status and logs

- `artifacts/skillgraphlm/status/*.success.json` - present
- `artifacts/skillgraphlm/status/*.failed.json` - missing
- `logs/latest_stage2_80epoch_2gpu.log` - present
- `logs/latest_stage2_80epoch_2gpu.pid` - present
- `reports/skillgraphlm/gpu_component_availability.json` - present
- `reports/skillgraphlm/gpu_component_availability.md` - present

## BERT baseline

- `artifacts/skillgraphlm/bert_baseline/model/model.json` - present
- `artifacts/skillgraphlm/bert_baseline/predictions.jsonl` - present
- `artifacts/skillgraphlm/bert_baseline/metrics.json` - present
- `reports/skillgraphlm/bert_baseline_metrics.json` - present

## GLiNER

- `artifacts/skillgraphlm/gliner_baseline/model/config.json` - present
- `artifacts/skillgraphlm/gliner_baseline/predictions.jsonl` - present
- `artifacts/skillgraphlm/gliner_baseline/metrics.json` - present
- `reports/skillgraphlm/gliner_baseline_metrics.json` - present

## Raw Mistral LoRA

- `artifacts/skillgraphlm/mistral_lora/model/` - present
- `artifacts/skillgraphlm/mistral_lora/model/training_summary.json` - present
- `artifacts/skillgraphlm/mistral_lora/model/adapter_status.json` - present
- `artifacts/skillgraphlm/mistral_lora/raw_outputs.jsonl` - present
- `artifacts/skillgraphlm/mistral_lora/predictions.jsonl` - present
- `artifacts/skillgraphlm/mistral_lora/metrics.json` - present
- `reports/skillgraphlm/raw_mistral_lora_metrics.json` - present

## Mistral + Boundary Refiner

- `artifacts/skillgraphlm/mistral_boundary/predictions.jsonl` - present
- `artifacts/skillgraphlm/mistral_boundary/metrics.json` - present
- `reports/skillgraphlm/mistral_boundary_metrics.json` - present

## Mistral + GLiNER + Taxonomy

- `artifacts/skillgraphlm/mistral_gliner_taxonomy/predictions.jsonl` - present
- `artifacts/skillgraphlm/mistral_gliner_taxonomy/linked_skills.jsonl` - present
- `artifacts/skillgraphlm/mistral_gliner_taxonomy/metrics.json` - present
- `reports/skillgraphlm/mistral_gliner_taxonomy_metrics.json` - present

## SkillGraphLM Full CAG/Graph

- `artifacts/skillgraphlm/full_cag_graph/predictions.jsonl` - present
- `artifacts/skillgraphlm/full_cag_graph/linked_skills.jsonl` - present
- `artifacts/skillgraphlm/full_cag_graph/job_matches.jsonl` - present
- `artifacts/skillgraphlm/full_cag_graph/course_recommendations.jsonl` - present
- `artifacts/skillgraphlm/full_cag_graph/metrics.json` - present
- `reports/skillgraphlm/full_cag_graph_metrics.json` - present

## Verifier and linker

- `data/skillgraphlm/verifier_train.jsonl` - present
- `data/skillgraphlm/verifier_dev.jsonl` - present
- `artifacts/skillgraphlm/span_verifier/model/` - present
- `artifacts/skillgraphlm/span_verifier/metrics.json` - present
- `data/skillgraphlm/linker_train.jsonl` - present
- `data/skillgraphlm/linker_dev.jsonl` - present
- `artifacts/skillgraphlm/taxonomy_reranker/metrics.json` - present

## Final reports

- `reports/skillgraphlm/money_table.csv` - present
- `reports/skillgraphlm/money_table.md` - present
- `reports/skillgraphlm/extraction_ablation.csv` - present
- `reports/skillgraphlm/extraction_ablation.md` - present
- `reports/skillgraphlm/matching_eval.csv` - present
- `reports/skillgraphlm/course_recommendation_eval.csv` - present
- `reports/skillgraphlm/thesis_results_summary.md` - present
- `reports/skillgraphlm/error_analysis.md` - present
