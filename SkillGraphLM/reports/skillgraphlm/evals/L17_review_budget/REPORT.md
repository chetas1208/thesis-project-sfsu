# L17 Human-review budget (EXPLORATORY, H12)

Anchor predicted spans on SkillSpan test: 2242 spans in 974 documents, 729 wrong (precision 0.6748); gold spans G = 2265; exact F1 before review 0.6714. Confidence = L04 dev-selected `sum_lp` score with the L04 dev-fit Platt calibrator (a = 0.1423, b = -0.4025, read from L04, not refitted). Oracle reviewer removes every wrong span it reads. Document-cluster bootstrap, B = 10000, seed 42.

**H12 (exploratory, not confirmatory): NOT SUPPORTED.** error_capture@20 = 0.3443 [0.3154, 0.3724]; registered bar: lower bound >= 0.35. L04 results were known before this expectation was registered; treat as descriptive.

## Review curve

| b% | reviewed | capture (conf) | capture (random) | capture (oracle bound) | F1 (conf) | F1 (random) | F1 gain / 100 reviewed | F1 gain/100 (random) |
|---|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.000 [0.000, 0.000] | 0.000 | 0.000 | 0.6714 [0.6479, 0.6947] | 0.6714 | - | - |
| 5 | 113 | 0.089 [0.073, 0.105] | 0.050 | 0.155 | 0.6812 [0.6574, 0.7049] | 0.6768 | 0.0087 | 0.0049 |
| 10 | 225 | 0.185 [0.164, 0.206] | 0.099 | 0.309 | 0.6921 [0.6682, 0.7156] | 0.6823 | 0.0092 | 0.0049 |
| 20 | 449 | 0.344 [0.315, 0.372] | 0.199 | 0.616 | 0.7110 [0.6872, 0.7341] | 0.6937 | 0.0088 | 0.0050 |
| 30 | 673 | 0.464 [0.432, 0.494] | 0.298 | 0.923 | 0.7258 [0.7028, 0.7483] | 0.7055 | 0.0081 | 0.0051 |
| 40 | 897 | 0.565 [0.533, 0.597] | 0.398 | 1.000 | 0.7389 [0.7162, 0.7608] | 0.7176 | 0.0075 | 0.0052 |
| 50 | 1121 | 0.663 [0.632, 0.697] | 0.499 | 1.000 | 0.7520 [0.7296, 0.7741] | 0.7303 | 0.0072 | 0.0053 |
| 70 | 1570 | 0.813 [0.788, 0.840] | 0.699 | 1.000 | 0.7731 [0.7523, 0.7933] | 0.7570 | 0.0065 | 0.0055 |
| 100 | 2242 | 1.000 [1.000, 1.000] | 1.000 | 1.000 | 0.8010 [0.7819, 0.8192] | 0.8010 | 0.0058 | 0.0058 |

Random review: mean of 200 seeded permutations (point); bootstrap uses the exact expectation k*FP/N. Constant-confidence review equals random review (all ties). Optimistic variant (`f1_corrected_upper` in `review_curve.csv`): each reviewed error corrected into a missed gold span.

![review budget](review_budget.png)

## By label (review within each label's own ranking)

| label | metric | b% | value | ci_low | ci_high | spans | error_rate |
|---|---|---|---|---|---|---|---|
| HARD_SKILL | error_capture | 10 | 0.2129 | 0.1847 | 0.2446 | 1257 | 0.2951 |
| HARD_SKILL | error_capture | 20 | 0.4016 | 0.3604 | 0.4462 | 1257 | 0.2951 |
| HARD_SKILL | error_capture | 30 | 0.4987 | 0.4511 | 0.5477 | 1257 | 0.2951 |
| HARD_SKILL | error_capture | 50 | 0.6846 | 0.6455 | 0.7311 | 1257 | 0.2951 |
| HARD_SKILL | f1_after_review | 10 | 0.7534 | 0.7224 | 0.7826 | 1257 | 0.2951 |
| HARD_SKILL | f1_after_review | 20 | 0.7765 | 0.7470 | 0.8041 | 1257 | 0.2951 |
| HARD_SKILL | f1_after_review | 30 | 0.7890 | 0.7604 | 0.8152 | 1257 | 0.2951 |
| HARD_SKILL | f1_after_review | 50 | 0.8140 | 0.7873 | 0.8391 | 1257 | 0.2951 |
| SOFT_SKILL | error_capture | 10 | 0.1536 | 0.1281 | 0.1823 | 985 | 0.3635 |
| SOFT_SKILL | error_capture | 20 | 0.2877 | 0.2521 | 0.3214 | 985 | 0.3635 |
| SOFT_SKILL | error_capture | 30 | 0.3994 | 0.3565 | 0.4390 | 985 | 0.3635 |
| SOFT_SKILL | error_capture | 50 | 0.6117 | 0.5682 | 0.6492 | 985 | 0.3635 |
| SOFT_SKILL | f1_after_review | 10 | 0.6205 | 0.5880 | 0.6521 | 985 | 0.3635 |
| SOFT_SKILL | f1_after_review | 20 | 0.6356 | 0.6030 | 0.6667 | 985 | 0.3635 |
| SOFT_SKILL | f1_after_review | 30 | 0.6487 | 0.6162 | 0.6795 | 985 | 0.3635 |
| SOFT_SKILL | f1_after_review | 50 | 0.6753 | 0.6427 | 0.7055 | 985 | 0.3635 |

Pooled ranking: SOFT_SKILL = 0.552 of the reviewed 20% vs 0.439 of all spans; error rate SOFT 0.363 vs HARD 0.295.

## By span source

The anchor log-prob run has a single span source (mistral): all spans carry source=mistral, so a by-source review simulation is degenerate and is not run on it. Source breakdown below is DESCRIPTIVE, on the deployed safe-wrapper output whose confidences take only a handful of distinct values.

| source | n_spans | n_errors | error_rate | share_of_errors |
|---|---|---|---|---|
| mistral | 2112 | 710 | 0.3362 | 0.9834 |
| dictionary+mistral | 106 | 2 | 0.0189 | 0.0028 |
| dictionary+gliner+mistral | 10 | 5 | 0.5000 | 0.0069 |
| dictionary+gliner | 5 | 5 | 1.0000 | 0.0069 |

## Limits

- Oracle reviewer: no reviewer error, no cost model; the F1 gain is an upper bound for a human.
- Review removes false positives only; it cannot recover spans the model never proposed.
- H12 is exploratory (registered after L04 data was known).
- The anchor re-run's span set can differ slightly from the stored anchor predictions (see L04).
