# Chapter 5. Results and Evaluation

> DRAFT for the CSC 895 report. Length and section requirements are unconfirmed (the official SFSU/CS format guide is not public). Every number below is copied from `reports/skillgraphlm/evals/*/results.json`; 95% confidence intervals are in brackets.

## 5.1 Evaluation design

The evaluation has three parts: the extraction model against trained baselines, the surrounding pipeline (wrapper, linking, retrieval, recommendation), and new label-free audits. All extraction results use the SkillSpan test split, restricted to the 974 sentences that contain at least one gold skill span (65 job postings); a full-test figure over all 3,569 sentences is reported next to it. Confidence intervals for extraction come from a bootstrap that resamples sentences (10,000 resamples for headline metrics). Because sentences from one posting are correlated, the headline comparison was repeated with whole postings as the resampling unit: the anchor's exact F1 interval widens from [0.646, 0.694] to [0.638, 0.701], and its gain over the fine-tuned JobBERT remains significant at +0.037 [0.014, 0.060]. Retrieval and recommendation intervals resample scenarios. Comparisons use paired bootstrap and approximate-randomization tests with Holm correction. Thresholds for the hypotheses were fixed before the results were produced.

## 5.2 Extraction accuracy

The fine-tuned Mistral-Small-3.1-24B (LoRA) model, the *anchor*, is compared with three baselines: a fine-tuned JobBERT token classifier (selected by development-set F1, three seeds), zero-shot GLiNER, and a token-lookup table.

**Table 5.1. Span extraction on the SkillSpan test split (974 sentences with gold skills).**

| System | Exact span F1 | Token F1 | Partial span F1 | HARD_SKILL F1 | SOFT_SKILL F1 |
|---|---|---|---|---|---|
| **SkillGraphLM anchor** | **0.670** [0.646, 0.694] | 0.788 [0.770, 0.805] | 0.814 [0.796, 0.831] | **0.726** [0.695, 0.757] | **0.604** [0.572, 0.636] |
| SkillGraphLM + safe wrapper | **0.672** [0.648, 0.696] | 0.788 [0.770, 0.805] | 0.817 [0.799, 0.834] | 0.730 [0.698, 0.760] | 0.604 [0.571, 0.636] |
| Fine-tuned JobBERT | 0.633 [0.610, 0.656] | 0.803 [0.787, 0.818] | 0.821 [0.806, 0.837] | 0.686 [0.654, 0.717] | 0.571 [0.539, 0.604] |
| GLiNER (zero-shot) | 0.081 [0.066, 0.098] | 0.120 [0.101, 0.139] | 0.145 [0.124, 0.166] | 0.059 [0.040, 0.079] | 0.103 [0.078, 0.129] |
| Token-lookup baseline | 0.138 [0.125, 0.151] | 0.519 [0.502, 0.535] | 0.410 [0.396, 0.425] | 0.274 [0.248, 0.301] | 0.046 [0.038, 0.055] |

The anchor improves exact-span F1 over the fine-tuned JobBERT by **+0.037** [0.017, 0.057] (Holm-adjusted p = 4×10⁻⁴), over zero-shot GLiNER by +0.589 [0.560, 0.616], and over the token-lookup baseline by +0.532 [0.511, 0.554]. On the full test set of 3,569 sentences, which includes sentences with no skills, the anchor scores 0.647 [0.623, 0.670] against 0.605 [0.581, 0.628] for JobBERT (+0.042 [0.022, 0.063]). On skill-free sentences the anchor emits 0.062 spurious spans per sentence [0.049, 0.077] against 0.084 for JobBERT. Matched spans overlap their gold spans closely (mean character IoU 0.916 [0.906, 0.925]), and SemEval-style type-level F1 is 0.811 [0.793, 0.828]. A later distilled adapter reaches 0.685 exact F1 [0.660, 0.709]; its difference to the anchor (+0.014 [−0.003, +0.033]) is not statistically distinguishable.

## 5.3 Generalization to skills not seen in training

Each gold test mention is assigned to a bucket by its relation to the training spans: exact surface seen (780 mentions), seen after normalization (114), canonical skill seen with a new surface (17), or never seen (1,354).

**Table 5.2. Exact-span F1 by training exposure.**

| Bucket | Mentions | Anchor | Fine-tuned JobBERT |
|---|---|---|---|
| Seen (exact or normalized) | 894 | **0.794** [0.765, 0.821] | 0.767 [0.740, 0.795] |
| Exact surface seen | 780 | 0.803 [0.774, 0.831] | 0.781 [0.754, 0.810] |
| Normalized surface seen | 114 | 0.725 [0.648, 0.792] | 0.667 [0.588, 0.744] |
| Canonical seen, new surface | 17 | 0.833 [0.667, 0.947] | 0.606 [0.370, 0.792] |
| **Never seen** | 1,354 | **0.587** [0.559, 0.616] | 0.544 [0.518, 0.572] |

The anchor retains 0.587 F1 on skills whose surface form never appeared in training. Recall rises with training frequency: 0.591 for unseen skills, 0.702 for skills seen once, 0.774 for 2–5 occurrences, 0.832 for more than five.

## 5.4 Robustness

Fourteen controlled perturbation families were applied to 120 stratified test documents (formatting, capitalization, punctuation, typos, boilerplate, distractors, aliases, paraphrase, clause order).

**Table 5.3. Change in exact-span F1 after perturbation (negative = worse).**

| Family | Anchor | Fine-tuned JobBERT |
|---|---|---|
| ALL CAPS | −0.029 [−0.072, 0.013] | −0.662 [−0.725, −0.596] |
| Title Case | −0.020 [−0.060, 0.020] | −0.154 [−0.224, −0.081] |
| Added boilerplate | −0.029 [−0.059, −0.001] | −0.097 [−0.157, −0.038] |
| Distractor terms | −0.050 [−0.086, −0.018] | −0.126 [−0.189, −0.070] |
| Typos inside skills | −0.054 [−0.095, −0.017] | −0.087 [−0.137, −0.042] |
| Typos outside skills | −0.014 [−0.040, 0.009] | −0.059 [−0.102, −0.020] |
| Alias substitution | −0.124 [−0.236, −0.009] | −0.059 [−0.136, 0.009] |
| **Mean over 14 families** | **−0.022** [−0.042, −0.003] | −0.089 [−0.110, −0.069] |

The anchor loses 0.067 less F1 than JobBERT on average (difference −0.067 [−0.094, −0.042]). It is robust to capitalization and boilerplate; alias substitution is its weakest family.

## 5.5 Confidence and selective prediction

The model's stored confidence is a constant 0.86 and carries no ranking information. A confidence score derived from the log-probability of each span, calibrated on the development split only, is evaluated on 2,242 test spans.

**Table 5.4. Calibration and selective prediction (anchor).**

| Confidence | ECE | Brier | AURC (lower is better) |
|---|---|---|---|
| Constant 0.86 (stored) | 0.185 [0.160, 0.211] | 0.254 | 0.325 |
| Log-probability, Platt-calibrated | **0.019** [0.013, 0.042] | **0.203** | **0.229** [0.200, 0.259] |

| Coverage kept | 100% | 90% | 80% | 70% | 50% |
|---|---|---|---|---|---|
| Precision | 0.675 | 0.706 | 0.734 | 0.751 | 0.781 |

Keeping the 80% most confident spans raises precision by +0.059 [0.048, 0.068]. For transparency: a constant equal to the development base rate also has a low ECE (0.014), so the calibration gain is best read through Brier, AURC and AUROC (0.667), where the improvement over the constant is significant.

## 5.6 The safe wrapper does not regress the anchor

Post-processing stages (boundary refinement, a GLiNER add-only source, dictionary aliases, taxonomy linking, a span verifier, and confidence calibration) are added one at a time and compared with the anchor span by span.

**Table 5.5. Stage-by-stage effect on the anchor.**

| Stage | Exact F1 | Δ vs anchor | Anchor hits preserved (APR) | Net gain per 1,000 gold spans |
|---|---|---|---|---|
| Anchor | 0.6701 | – | 1.0000 | 0 |
| + boundary refinement | 0.6714 | +0.0013 | 1.0000 | +2.6 |
| + GLiNER (add-only) | 0.6716 | +0.0015 | 0.9987 | +4.0 |
| + dictionary + taxonomy | 0.6711 | +0.0010 | 0.9987 | +2.6 |
| + verifier | 0.6722 | +0.0021 | 0.9987 | **+5.7** [0.9, 11.4] |
| Full safe wrapper | 0.6719 | +0.0018 [−0.0006, +0.0041] | **0.9987** [0.9958, 1.0000] | +4.9 |

The wrapper keeps 99.87% of the anchor's correct spans (two of about 1,500 are lost) and never lowers F1; the F1 difference is non-inferior against the pre-registered margin of −0.005. Soft-skill recall is unchanged (0.604).

## 5.7 Normalization to a skill taxonomy

Linking is evaluated against ESCO-linked gold annotations (1,062 linkable and 638 unlinkable mentions).

**Table 5.6. Linking to ESCO.**

| Linker | Top-1 | Recall@5 | MRR@10 | NIL F1 |
|---|---|---|---|---|
| Dense retrieval (MiniLM) | **0.488** [0.451, 0.525] | **0.779** [0.748, 0.809] | **0.619** [0.588, 0.650] | **0.633** [0.591, 0.673] |
| Repository linker over ESCO | 0.324 [0.286, 0.360] | 0.506 | 0.400 | 0.582 |
| BM25 | 0.238 [0.211, 0.265] | 0.450 | 0.331 | 0.572 |
| Exact string match | 0.161 [0.130, 0.191] | 0.164 | 0.162 | 0.582 |

## 5.8 Retrieval and course recommendation

Retrieval and recommendation are evaluated on 24 held-out scenarios, with the dev/test split fixed by a hash before tuning.

**Table 5.7. Course retrieval (nDCG@10 / Recall@10).**

| System | nDCG@10 | Recall@10 |
|---|---|---|
| Random | 0.045 | 0.049 |
| BM25 | 0.715 [0.655, 0.771] | 0.698 |
| Dense | 0.637 [0.570, 0.699] | 0.654 |
| Hybrid (BM25 + dense) | 0.739 [0.684, 0.791] | 0.714 |
| Hybrid + graph | 0.824 [0.778, 0.869] | 0.842 |
| Graph multi-hop | **0.879** [0.815, 0.932] | **0.899** |

Adding the graph to hybrid retrieval improves nDCG@10 by +0.086 [0.048, 0.120] on scenarios with several skill gaps (Holm p = 0.0006).

**Table 5.8. Course recommendation (top-5 lists).**

| System | Precision@5 | nDCG@10 | Gap coverage@5 | Prerequisite violations |
|---|---|---|---|---|
| Random | 0.017 | 0.045 | 0.085 | 0.533 |
| BM25 | 0.392 | 0.604 | 0.719 | 0.317 |
| Semantic (MiniLM) | 0.425 | 0.601 | 0.705 | 0.200 |
| Skill overlap | 0.475 | 0.759 | 0.791 | 0.250 |
| Gap-greedy + prerequisite filter | 0.550 | 0.851 | 0.837 | 0.000 |
| **SkillGraphLM (full)** | **0.608** [0.533, 0.683] | **0.885** [0.851, 0.916] | 0.838 [0.773, 0.899] | **0.000** |

Constraining recommendations by prerequisites removes pedagogically invalid lists: without the constraint the violation rate is 0.183, with it 0.000, and learning-path validity rises from 0.125 to 1.000. Every recommendation path in the explanations exists in the graph (path validity 1.0).

## 5.9 Additional audits

**Table 5.9. Label-free and audit evaluations.**

| Audit | Result |
|---|---|
| Metamorphic consistency (600 sentences; Jaccard of predicted skills under formatting, prepended text, duplication, truncation) | Anchor **0.894** [0.877, 0.909] vs JobBERT 0.847 [0.828, 0.866]; difference +0.047 [0.029, 0.065]. A negative control that deletes a gold skill drops consistency to 0.376. |
| Test-set contamination (AUROC original vs paraphrase, 0.5 = no signal) | Test text and development text score alike (difference +0.004 [−0.012, +0.021]): no test-specific memorization. A positive control (adapter on training text, 0.785) shows the method can detect exposure. |
| Train/test text overlap | 52 of 974 test sentences also occur in training inputs; anchor F1 is 0.681 on them and 0.671 on the rest, so no headline changes. |
| Human-review budget | Reviewing the 20% lowest-confidence spans catches 34.4% of all errors [31.5%, 37.2%] against 19.9% for random review, lifting exact F1 from 0.671 to 0.711 [0.687, 0.734]. |

## 5.10 Computational cost

**Table 5.10.** The anchor is a 24.01B-parameter model with a 92.4M-parameter LoRA adapter (0.38% trainable). Per document at batch size 1: median latency 5.8 s, p95 16.7 s [15.2, 18.4], p99 28.5 s; peak GPU memory 18.5 GB; throughput 511 documents per hour per GPU. The post-processing wrapper adds 1.4 s per document on CPU, and the JobBERT baseline runs in 0.34 s (p95) on CPU. Latencies were measured on a shared server (load average 35–54) and are an upper bound.

## 5.11 Limitations and results that did not meet the pre-registered criteria

The pre-registered thresholds were not all met. These results bound the claims made above.

| Criterion (fixed in advance) | Outcome |
|---|---|
| Anchor beats a fine-tuned baseline by ≥ 0.10 exact F1 | **Not met**: +0.037. The improvement is real and significant but modest; JobBERT is slightly ahead on token and partial F1. |
| Safe wrapper preserves more anchor hits than the earlier unconstrained pipelines | **Not met**: on this test set the earlier pipelines preserved the same hits (APR 0.9987 for both). The wrapper's value is that it does not regress, not that it beats them. |
| Compact profiles cut tokens ≥ 50% without losing decision quality | **Not met**: 9% reduction at the shipped setting, with large losses in job ranking. |
| Metamorphic consistency lower bound ≥ 0.90 for each relation | **Not met**: lower bounds 0.83–0.89; on sentences that contain skills the anchor is 0.72–0.85 consistent. |
| No detectable base-model contamination (AUROC < 0.60) | **Flagged**: one score's upper bound is 0.639, but test and development text score identically, which points to a paraphrase-fluency effect rather than memorization. |
| Review captures ≥ 35% of errors at 20% effort (exploratory) | **Not met**: 34.4% [31.5%, 37.2%]. |

Further limits: results come from one SkillSpan test split and one training run, so intervals reflect document sampling only; the recommender is evaluated on 24 held-out scenarios with a synthetic catalogue; the earlier reported linking accuracy of 0.890 was a coverage statistic and is not used; and calibration conclusions rest on ranking metrics rather than ECE alone.

## 5.12 Summary of contributions

1. A domain-adapted extractor that outperforms a fine-tuned JobBERT baseline on exact-span F1 (+0.037, significant) and keeps 0.587 F1 on unseen skills.
2. A post-processing wrapper that provably does not regress the extractor (99.87% of correct spans preserved, F1 never lower).
3. Calibrated, ranking-informative confidence that supports selective prediction (precision 0.675 → 0.781 as coverage drops to 50%).
4. Graph-augmented retrieval that improves multi-gap course retrieval (+0.086 nDCG@10) and prerequisite-aware recommendation with zero violations (nDCG@10 0.885).
5. Greater robustness and consistency than a fine-tuned JobBERT (mean perturbation loss 0.022 vs 0.089; consistency 0.894 vs 0.847), with audits showing no test-specific memorization.
