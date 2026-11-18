# L15 Metamorphic consistency (label-free)

Question: does the extractor give the same skill-surface set when the input is changed in ways that should not matter? No gold label enters any metric (gold spans only decide which tokens may be edited). Pre-registered H10a/H10b (`docs/thesis/evaluation/hypotheses_preregistration_sge.md`); thresholds were fixed before any number existed.

Inputs: 300 gold-bearing + 300 skill-free SkillSpan test sentences (seed 42); `transformed_docs.jsonl` sha256 `ed40da24b8688a06...`. Rows per (stratum/kind): free/MR1 300, free/MR2 300, free/MR3 300, free/MR4 236, free/orig 300, gold/MR1 300, gold/MR2 300, gold/MR3 300, gold/MR4 115, gold/NC 278, gold/orig 300. MR4 not applicable (no removable trailing word) for 249 sentences (consistency for MR4 is over the applicable sentences only).

## Verdicts

**H10a (anchor consistency lower CI bound >= 0.90 for every MR): NOT SUPPORTED.** Lower bounds / means: MR1 0.871 / 0.894; MR2 0.877 / 0.900; MR3 0.885 / 0.907; MR4 0.832 / 0.865.

**H10b (anchor >= fair JobBERT, paired, p < 0.05): SUPPORTED** (superiority shown). Anchor 0.894 vs fair JobBERT 0.847, delta +0.0465 [+0.0287, +0.0647], p 0.0002, n 600.

## Consistency (pooled 600 sentences unless stated; 95% sentence bootstrap CI)

| system | relation | n | consistency | 95% CI | violation rate |
|---|---|---|---|---|---|
| anchor | MR1 | 600 | 0.8944 | [0.871, 0.916] | 0.1483 |
| anchor | MR2 | 600 | 0.8997 | [0.877, 0.921] | 0.1400 |
| anchor | MR3 | 600 | 0.9066 | [0.885, 0.927] | 0.1317 |
| anchor | MR4 | 351 | 0.8650 | [0.832, 0.897] | 0.1795 |
| anchor | mean MR1-4 | 600 | 0.8935 | [0.877, 0.909] | - |
| bert_fair | MR1 | 600 | 0.9125 | [0.892, 0.932] | 0.1283 |
| bert_fair | MR2 | 600 | 0.7766 | [0.745, 0.807] | 0.2817 |
| bert_fair | MR3 | 600 | 0.8540 | [0.831, 0.877] | 0.2533 |
| bert_fair | MR4 | 351 | 0.8743 | [0.842, 0.904] | 0.1880 |
| bert_fair | mean MR1-4 | 600 | 0.8471 | [0.828, 0.866] | - |
| gliner_zeroshot | MR1 | 600 | 0.9294 | [0.909, 0.948] | 0.0833 |
| gliner_zeroshot | MR2 | 600 | 0.8508 | [0.823, 0.878] | 0.1667 |
| gliner_zeroshot | MR3 | 600 | 0.8054 | [0.774, 0.835] | 0.2150 |
| gliner_zeroshot | MR4 | 351 | 0.9012 | [0.871, 0.930] | 0.1197 |
| gliner_zeroshot | mean MR1-4 | 600 | 0.8649 | [0.847, 0.882] | - |
| token_lookup | MR1 | 600 | 0.6528 | [0.635, 0.670] | 0.9950 |
| token_lookup | MR2 | 600 | 0.4933 | [0.477, 0.510] | 1.0000 |
| token_lookup | MR3 | 600 | 0.9766 | [0.968, 0.984] | 0.0883 |
| token_lookup | MR4 | 351 | 0.6328 | [0.611, 0.654] | 0.9801 |
| token_lookup | mean MR1-4 | 600 | 0.6903 | [0.679, 0.701] | - |

Stratified (gold-bearing vs skill-free) and non-empty-original rows: `consistency_by_relation.csv`. The pooled number is flattered by skill-free sentences on which a system predicts nothing both times (Jaccard of two empty sets = 1); the gold-bearing and non-empty strata are the stricter reading:

| relation | stratum | n | consistency | 95% CI | violation rate |
|---|---|---|---|---|---|
| MR1 | gold | 300 | 0.8105 | [0.769, 0.850] | 0.2733 |
| MR1 | nonempty_orig | 295 | 0.8225 | [0.782, 0.861] | 0.2644 |
| MR2 | gold | 300 | 0.8261 | [0.787, 0.863] | 0.2533 |
| MR2 | nonempty_orig | 295 | 0.8096 | [0.768, 0.849] | 0.2712 |
| MR3 | gold | 300 | 0.8466 | [0.813, 0.883] | 0.2300 |
| MR3 | nonempty_orig | 295 | 0.8271 | [0.788, 0.865] | 0.2508 |
| MR4 | gold | 115 | 0.7185 | [0.650, 0.785] | 0.4174 |
| MR4 | nonempty_orig | 122 | 0.6691 | [0.592, 0.741] | 0.4590 |

## Negative control (deleting a gold skill must change the answer)

| system | n | mean consistency | change rate | n detected | target surface gone |
|---|---|---|---|---|---|
| anchor | 278 | 0.3761 | 0.9173 | 195 | 0.9949 |
| bert_fair | 278 | 0.3810 | 0.9173 | 180 | 1.0000 |
| gliner_zeroshot | 278 | 0.7686 | 0.2518 | 24 | 1.0000 |
| token_lookup | 278 | 0.6196 | 0.9496 | 71 | 1.0000 |

The metric is not trivially 1.0: deleting a skill drives consistency well below the invariance relations' values. 'target surface gone' = among sentences where the system predicted exactly the deleted gold surface, the share where it is no longer predicted (a system that ignores its input could not score here).

## Anatomy of violations (sentences with Jaccard < 1)

| relation | n | violating | rate | boundary only | lost only | new only | mixed | spans shifted | spans lost | spans new |
|---|---|---|---|---|---|---|---|---|---|---|
| MR1 | 600 | 89 | 0.1483 | 25 | 26 | 24 | 14 | 43 | 53 | 52 |
| MR2 | 600 | 84 | 0.1400 | 15 | 47 | 10 | 12 | 28 | 90 | 31 |
| MR3 | 600 | 79 | 0.1317 | 29 | 23 | 10 | 17 | 53 | 50 | 32 |
| MR4 | 351 | 63 | 0.1795 | 23 | 26 | 8 | 6 | 34 | 45 | 20 |
| NC | 278 | 255 | 0.9173 | 18 | 199 | 0 | 38 | 46 | 286 | 19 |

Boundary shift = a lost and a new surface that share a word; lost = in the original prediction only; new = in the transformed prediction only. Other systems: `anchor_violation_breakdown.csv` (all systems). MR2 'new' spans whose text lies in the inserted sentence and MR4 'lost' spans lying in the deleted words are attributable to the edit itself; the registered statistic keeps them, the `_excused` records exclude them as a sensitivity.

## Reproducibility

Anchor outputs on the 600 original sentences vs the stored J1/J3 runs: identical predicted surface sets on 600/600 sentences.

## Caveats

- The skill-free stratum means sentences with NO gold span; an unannotated skill mention can still occur there (annotation recall < 1), so some 'new spurious' spans may be true skills.
- Token-based systems (fair JobBERT, token-lookup) receive the tokenised sentence: whitespace re-layout (MR1) leaves their token sequence unchanged except for bullet markers, so MR1 is nearly trivial for them; GLiNER and the anchor read raw text.
- MR2 uses synthetic neutral sentences (L03's BOILERPLATE list, written for the evaluation, no real postings). MR3's second copy is on its own line.
- The registered unit is the sentence; sentences from the same posting are correlated. The posting-cluster CI of the headline is in `details.posting_cluster_ci`.
- Anchor decoding is greedy, batch size 1, identical to J1 (`gpu_anchor_infer.py`); seed 42, n_boot 2000 (10,000 for verdict/headline statistics).

Repro: `python -m skillgraphlm.evals.research.metamorphic --build-inputs` then GPU/CPU jobs (see Progress.md) then `python -m skillgraphlm.evals.research.metamorphic --seed 42 --n-boot 2000`.
