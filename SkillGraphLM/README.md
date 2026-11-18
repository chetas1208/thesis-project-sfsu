# SkillGraphLM

*SkillGraphLM: Non-Regressive Skill Extraction and Graph-Augmented Learning-Path Intelligence.*

SkillGraphLM is Stage 2 of the project; it was named `SkillLLM_v2` (Stage-2 directory `SkillLLM_v2_stage2`) until 2026-11-18. Stage 1 (`../SkillLLM_v2/`) keeps its name. The name was adopted with a caveat from the naming audit (exact name unused, but the stem "SkillGraph" is crowded and a trademark search is still open); see [`docs/NAMING.md`](docs/NAMING.md) for the meaning of the name, the old-to-new migration table and what intentionally did not change. SkillGraphLM builds on, and is unrelated to the name of, the prior work Skill-LLM (Herandi et al., 2024).

This directory contains the primary, audited SkillGraphLM implementation. It is a provenance-aware research vertical slice for skill extraction and downstream career-intelligence data flow.

The system is intentionally conservative: the Mistral extractor is the source-of-truth anchor, auxiliary candidates are admitted only through explicit policies, and the safe wrapper falls back to the untouched anchor when configured non-regression floors are not met.

## Capabilities

- Mistral Small 3.1 24B Instruct extraction with exact source-span alignment.
- Optional GLiNER and dictionary candidates with source-aware merging.
- Boundary preservation, span validation, and confidence calibration.
- Attach-only canonical linking through local aliases and taxonomy interfaces.
- Evidence-preserving profile summaries and deterministic context packets.
- In-memory NetworkX graph construction and path explanations.
- Deterministic job matching, skill-gap detection, and course recommendation.
- Pipeline stage gates, artifact tracking, GPU preflight, and non-regression evaluation.

## Use as a Python library

The final model ships as an installable, typed package (`pip install .`; extras `[model]`, `[eval]`, `[recommend]`, `[test]`). The core install and the model-free offline mode need only the standard library.

```python
from skillgraphlm import SkillGraphLM
SkillGraphLM.offline().extract("Python, SQL and communication skills")            # no model, flagged offline
SkillGraphLM.from_pretrained(base_dir, adapters=[a, b, c], min_votes=2).extract(text)  # 3-adapter majority vote (3x generation cost)
```

CLI: `skillgraphlm extract --offline --text "..."`, `skillgraphlm doctor`, `skillgraphlm version`. Install, result schema, the `min_votes` precision/recall dial (held-out P 0.80/R 0.51 at 3 votes, P 0.72/R 0.66/F1 0.690 at 2 votes versus anchor F1 0.670), the honest performance table with caveats and the compute table are in [`docs/LIBRARY.md`](docs/LIBRARY.md); the adapter card template is [`MODEL_CARD.md`](MODEL_CARD.md).

## Layout

```text
src/skillgraphlm/
├── extract/       Mistral, GLiNER, dictionary, and candidate merging
├── verify/        boundary, span, and confidence controls
├── normalize/     alias-backed canonical attachment
├── context/       profile evidence and cache compaction
├── graph/         in-memory graph and explanations
├── match/         job, gap, and course flows
├── eval/          metrics, provenance, wrapper gate, and reports
├── pipeline/      stage registry, smoke gates, and orchestration
└── train/         SkillSpan data builders and training adapters
configs/           smoke, ablation, guardrail, and training YAML files
scripts/           reproducible shell entry points
tests/             focused unit and integration tests
data/source/       checked-in SkillSpan train/dev/test export
inputs/demo/       small demo jobs and course records
reports/           checked-in report snapshots; runtime outputs are ignored
```

## Setup

Use Python 3.12 or 3.13 and install the repository requirements in an isolated environment:

```bash
cd SkillGraphLM
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

The checked-in SkillSpan export is sufficient for tests and smoke execution. The large Mistral weights and adapters are not stored in Git; set their local paths in the selected config before a model-backed run.

## Tests and smoke execution

```bash
PYTHONPATH=src python -m pytest -q \
  tests/skillgraphlm tests/test_skillgraphlm.py

PYTHONPATH=src python -m skillgraphlm.pipeline.pipeline_runner \
  --config configs/skillgraphlm_smoke.yaml --mode smoke

bash scripts/run_skillgraphlm_end_to_end_demo.sh
```

The focused suite covers schemas, extraction data builders, merging and refinement, calibration, linking, context, graph/matching/course flows, pipeline gates, and safe-wrapper selection. Smoke stages update the checked-in `reports/skillgraphlm/` snapshots; the standalone demo JSON is ignored as generated runtime state.

## Reproducible stages

Useful entry points include:

```bash
# Dataset builders
bash scripts/build_mistral_sft_data.sh
bash scripts/build_skillspan_bio_dataset.sh
bash scripts/build_skillgraphlm_verifier_dataset.sh

# Cached-anchor evaluation and guarded wrapper
bash scripts/eval_raw_mistral_lora.sh
bash scripts/run_skillgraphlm_safe_wrapper.sh
bash scripts/generate_skillgraphlm_money_table.sh
```

The safe-wrapper command consumes cached Mistral predictions and does not retrain Mistral. It is the correct path for evaluating boundary, GLiNER/taxonomy, and full CAG/graph variants against the persisted anchor.

For the complete 80-epoch, two-GPU workflow:

```bash
bash scripts/run_skillgraphlm_80epoch_2gpu_pipeline.sh
```

That launcher runs GPU preflight, tests, smoke gates, training, evaluation, report generation, and failed-status-marker checks. It expects two visible GPUs and a compatible local PyTorch environment. Use a lease-aware or otherwise durable session for a long run.

## Evaluation

The research evaluation (layers L01-L12, pre-registered hypotheses H1-H7, central significance testing, human-evaluation packets and an evaluation card) is summarised in [`reports/skillgraphlm/evals/LEADERBOARD.md`](reports/skillgraphlm/evals/LEADERBOARD.md); the thesis chapter, the pre-registrations and the threats to validity are in [`docs/thesis/evaluation/`](docs/thesis/evaluation/). Negative results are reported as results.

Honest headline (copied from the leaderboard; single training run per system, one SkillSpan test split, CIs reflect document sampling only):

- **Not supported**: **H1** (the anchor beats a fairly trained JobBERT by only +0.037 exact-span F1, [0.017, 0.058], against a pre-registered bar of +0.10; the earlier BERT baseline at 0.059 was a straw man), **H2** (the safe wrapper preserves anchor spans (anchor-preservation rate 0.9987, exact-span F1 0.672 vs 0.670) but not better than the legacy post-processing artefacts, whose rate is identical, so its advantage is not demonstrated), **H7** (profile compaction misses the pre-registered bar: the 0.5-budget arm cuts only about 9% of tokens against a 50% target and loses job-ranking quality, and the shipped no-budget default cuts no tokens).
- **Supported, with caveats**: **H3** (unseen-skill F1 0.587, 0.206 below seen skills), **H4** (selective prediction: precision at 80% coverage +0.059, but the ECE gain over a constant base rate is not evidence of calibration skill), **H5** (graph-augmented retrieval nDCG@10 +0.086 over hybrid, but the gain comes from the structured skill signal, not graph structure per se), **H6** (prerequisite violations -0.183, supported on v1 labels only; nDCG non-inferiority fails under alternative labels, and the best graph-free baseline is not significantly beaten).
- Extraction anchor: exact-span F1 0.670 [0.647, 0.694], token F1 0.788 (974 test sentences with at least one gold span). Linking accuracy and human-evaluation metrics are `pending_human`; the 0.890 linking "coverage" is not accuracy.

<!-- BEGIN AUTO:sge_results -->
_Generated 2026-11-18T09:20:54+00:00 by `python -m skillgraphlm.evals.research.leaderboard --readme`; numbers are copied from `reports/skillgraphlm/evals/*/results.json`._

| Hypothesis | Verdict (as emitted by the layer) | Effect [95% CI] |
|---|---|---|
| H8a (L13) | NOT YET REPORTED | no H8a_verdict record in L13_decision_fidelity/results.json yet |
| H8b (L13) | NOT YET REPORTED | no H8b_verdict record in L13_decision_fidelity/results.json yet |
| H8c (L13) | NOT YET REPORTED | no H8c_verdict record in L13_decision_fidelity/results.json yet |
| H9 (L14) | NOT YET REPORTED | no H9_verdict record in L14_counterfactual_learning/results.json yet |
| H10a (L15) | NOT YET REPORTED | no H10a_verdict record in L15_metamorphic/results.json yet |
| H10b (L15) | NOT YET REPORTED | no H10b_verdict record in L15_metamorphic/results.json yet |
| H11 (L16) | NOT YET REPORTED | no H11_verdict record in L16_contamination/results.json yet |
| H12 (exploratory) [confidence_review] (L17) | NOT SUPPORTED | 0.3443 [0.3154, 0.3724] |

Read these as what they are: L13 and L14 use a testbed in which profiles are derived from job-posting text and recommendations are scored by a simulation built from the same authored scenario data the recommender reads; L15 and L16 need GPU runs and show `pending_gpu` until those finish; L17 is exploratory and uses an oracle reviewer. Negative and inconclusive verdicts are reported as plainly as positive ones. Methods and limits: `docs/thesis/evaluation/chapter_evaluation.md` (SGE section) and `hypotheses_preregistration_sge.md`.
<!-- END AUTO:sge_results -->

## Evidence boundary

The current report snapshot records raw Mistral exact-span F1 `0.670069` and full-wrapper exact-span F1 `0.671102`. The wrapper is accepted as non-regressive under configured floors; the small difference is not a general improvement claim. Linking values are coverage-style signals, not supervised entity-linking accuracy. Job-ranking nDCG@10 and course-ranking P@5 are unavailable because labelled relevance data is not persisted.

Read [`../docs/thesis/codebase_audit.md`](../docs/thesis/codebase_audit.md) for the full code-to-artifact mapping and claim rules.

## Data and secrets

Do not commit credentials, private resume data, model weights, checkpoints, logs, or generated output trees. Use local environment variables and the root `.gitignore`. The SkillSpan export includes its own CC BY 4.0 notice; model and dataset licenses remain separate from this repository.
