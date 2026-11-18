# SkillGraphLM improvement sprint — pre-registration (claims C1–C6)

Registered 2026-11-19, before any improvement experiment has produced a number. Source: the research-improvement master prompt supplied by the project owner, which targets the weaknesses found by the L01–L17 evaluation (modest extraction gain, graph benefit not demonstrated, small synthetic recommender evaluation, failing profile compaction, weak linker, weak calibration/abstention, poor alias robustness, no human evaluation).

Principle: improve the weak parts, rerun controlled experiments, and keep every claim unsupported until the experiments support it. Negative results are recorded as results. Nothing here changes the frozen L01–L17 results or the earlier pre-registrations.

## Data and test discipline (binding on every track)

- SkillSpan train is for training; dev is for tuning, model selection, calibration, thresholds and error mining; test is for final reporting only. No test text, label or test-derived threshold is used for training, augmentation, selection or calibration.
- Each track appends to `reports/skillgraphlm/improvements/test_access_log.jsonl` one line each time test labels are read for a final report: `{utc, track, config_id, purpose}`. A configuration family is evaluated on test once; reruns after seeing test numbers are logged as such and may not be used to select among configurations.
- Final extraction configurations are trained with at least 3 independent seeds (5 if budget allows) and reported as mean, standard deviation and 95% CI; no single checkpoint is reported as final.
- Extraction comparisons resample postings (65 test postings), not sentences. Linking comparisons resample postings. Recommendation comparisons resample scenarios. 10,000 resamples, seed 42, paired where the units are shared. Holm correction within the major-comparison family: improved Mistral vs fair JobBERT; improved Mistral vs old Mistral; new linker vs MiniLM; graph vs flat skill overlap; graph vs hybrid retrieval; full recommender vs best graph-free recommender.
- Graph and downstream stages never modify extraction predictions.
- Aliases used for augmentation come only from ESCO, O*NET, the existing course/job taxonomy, or verified training-set aliases; none is invented.
- Human annotation and LLM-judge: an LLM judge is never the sole substitute for humans; human metrics stay `pending_human` until annotators have run.

## Claims and acceptance rules

**C1 Robust curriculum training.** Stage 2 training on a mixture of clean and hard/robust examples (starting 60/40, tuned on dev) improves robustness without materially hurting clean accuracy. SUPPORTED iff, versus the old anchor on the test split with 3+ seeds: (a) clean exact F1 change ≥ −0.010 (point estimate of the seed-mean), (b) alias-substitution degradation is reduced by ≥ 0.05 absolute with the paired posting-level CI excluding 0, and (c) unseen-skill exact F1 does not decrease (Δ ≥ 0). Latency is unchanged by design and is checked.

**C2 Learned boundary corrector.** A small encoder trained on dev-derived prediction errors improves exact F1 more reliably than heuristic boundary rules. SUPPORTED iff the corrector's Δ exact F1 over raw Mistral is ≥ +0.005 with the posting-level CI excluding 0 AND exceeds the heuristic refiner's Δ (paired difference CI excluding 0). Corrections are accepted only above a dev-tuned confidence threshold; raw Mistral is the fallback.

**C3 Two-stage ESCO linker.** Bi-encoder retrieval plus a cross-encoder reranker beats MiniLM retrieval. SUPPORTED iff top-1 accuracy on the Decorte TECH+HOUSE test mentions exceeds MiniLM's with Holm-adjusted p < 0.05. If not, MiniLM stays the production linker and the outcome is reported.

**C4 Structured evidence-preserving profile memory.** Query-specific packets built from a structured store retain decision quality while shrinking context. Information-retention gates must pass BEFORE compression is optimized: skill recall ≥ 0.95, target-role recall = 1.00, active-gap recall ≥ 0.95. SUPPORTED iff the gates pass AND token reduction ≥ 50% AND job and course nDCG@10 are non-inferior to full history (lower 95% CI bound of the difference ≥ −0.02) AND gap Jaccard ≥ 0.90.

**C5 Prerequisite-aware graph reasoning.** On graph-necessary scenarios (multi-hop prerequisites, alternative prerequisites, unlocking, redundancy, minimum valid sequence; ≥ 100 scenarios; real SFSU/public catalogue wherever feasible; labels not derived from the recommender's own rules), the graph system beats the strongest graph-free system. SUPPORTED iff the paired scenario-level nDCG@10 difference has Holm-adjusted p < 0.05 and CI excluding 0, and weighted gap coverage and prerequisite validity are not worse (lower bound ≥ −0.02). If not, "graph benefit is unsupported" is stated in the thesis.

**C6 Where graph helps.** The graph gain is concentrated on multi-hop/prerequisite scenarios. SUPPORTED iff the nDCG@10 gain on the multi-hop stratum exceeds the gain on the single-hop stratum with the difference-of-differences CI excluding 0.

**Extractor acceptance (cross-cutting).** The improved extractor is accepted iff it shows a statistically supported improvement over either the old Mistral or the fairly tuned JobBERT (≥ 3 seeds, dev-tuned), reported with an explicit accuracy-versus-cost trade-off (latency p50/p95, VRAM, parameters, throughput).

**Reliability (descriptive plus one rule).** A learned correctness estimator (dev-trained; features: log-probability, span length, label, model agreement, link confidence, alias flag, density, seen/unseen) is compared with the constant base-rate calibration baseline (kept in every table). It is called an improvement iff test AUROC exceeds the old calibrated score's AUROC with CI excluding 0. Conformal prediction is run span-level with a held-out calibration subset of train/dev; formal coverage guarantees are claimed only if the assumptions hold and the measured marginal coverage is within ±0.02 of the nominal level.

## Ablation matrices (required)

Extractor: E0 JobBERT · E1 old Mistral · E2 + robust augmentation · E3 + hard mining · E4 + learned boundary correction · E5 final. Linking: L0 exact alias · L1 MiniLM · L2 bi-encoder · L3 + hard negatives · L4 + cross-encoder. Profile: P0 full history · P1 old compactor · P2 structured memory · P3 structured + query retrieval. Recommendation: R0 BM25 · R1 dense · R2 skill overlap · R3 skill-gap ranking · R4 + prerequisite filtering · R5 graph reasoning · R6 hybrid graph + dense · R7 full learning-path planner.

## Verdicts

SUPPORTED / NOT SUPPORTED / INCONCLUSIVE / NOT TESTABLE, emitted as `C#_verdict` records by the owning track, listed in `reports/skillgraphlm/improvements/supported_claims.md` and `unsupported_claims.md`.
