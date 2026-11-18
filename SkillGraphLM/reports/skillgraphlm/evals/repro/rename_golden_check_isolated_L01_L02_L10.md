# Rename golden check (SkillLLM_v2 -> SkillGraphLM)

Old = committed `main:SkillLLM_v2_stage2/reports/skillllm_v2/evals/<layer>/results.json`; new = this worktree after a full run of `scripts/evals/run_research_evals.sh`.
Records are matched by identity key; value, ci_low, ci_high, n_units, status compared at |d| < 1e-09.

**3173 records compared: 3172 identical, 1 different** (record-count mismatches: 0 only in old, 0 only in new). Numeric/text leaves inside `details`: 40743 compared, 40738 identical.

| layer | old | new | identical | different | only new | only old | detail diffs | provenance sha diffs |
|---|---|---|---|---|---|---|---|---|
| L01_extraction | 1370 | 1370 | 1369 | 1 | 0 | 0 | 5 | 5 |
| L02_generalization | 747 | 747 | 747 | 0 | 0 | 0 | 0 | 2 |
| L10_significance | 1056 | 1056 | 1056 | 0 | 0 | 0 | 0 | 316 |

## Differing records

- L01_extraction [1369] all / claims_reconciliation_mismatch_count: [('n_units', 651, 634)]

## Provenance sha256 differences (10 unique paths)

- `.` in L10_significance
- `reports/skillgraphlm/evals/L01_extraction/claims_reconciliation.csv` in L01_extraction
- `reports/skillgraphlm/evals/L08_graph_retrieval/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/evals/L09_course_rec/per_unit_scores.jsonl` in L10_significance
- `reports/skillgraphlm/qlora_loop_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v2_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v3_test_metrics.json` in L01_extraction
- `reports/skillgraphlm/qlora_loop_v4_test_metrics.json` in L01_extraction
- `scripts/build_offline_aliases.py` in L02_generalization
- `src/skillgraphlm/normalize/skill_alias_builder.py` in L02_generalization
