# L16 Contamination and memorisation audit

Question: could the base Mistral-Small-3.1-24B have seen SkillSpan test text? Pre-registered H11 (`docs/thesis/evaluation/hypotheses_preregistration_sge.md`). Forward passes only, raw sentence text, no prompt, BOS prepended, no tokenizer truncation (the stored tokenizer.json truncates at 512; every sentence here is far shorter and the scorer asserts it). The base model is the 4-bit NF4 weights used everywhere in this study (adapter disabled), so the audit applies to the quantised model.

## Verdict

**H11: NOT SUPPORTED.**
- Min-K% Prob (k=20%): base test AUROC 0.579 [0.569, 0.590] (needs upper < 0.60: yes); positive control (adapter, train vs paraphrase) 0.697 [0.687, 0.707] (needs lower > 0.60: yes).
- zlib-normalised log-likelihood: base test AUROC 0.624 [0.610, 0.639] (needs upper < 0.60: NO); positive control (adapter, train vs paraphrase) 0.785 [0.773, 0.797] (needs lower > 0.60: yes).
- Secondary paired reading (same rule applied to P(original > its own paraphrase); D-N2-06; does not replace the registered verdict): **NOT SUPPORTED**. Min-K% Prob (k=20%): test 0.764 [0.732, 0.798], control 0.979 [0.969, 0.988]; zlib-normalised log-likelihood: test 0.902 [0.870, 0.931], control 0.994 [0.990, 0.998].
- **Registered contamination flag raised** (test AUROC lower bound >= 0.60) for: zlib-normalised log-likelihood. See the test-minus-dev table below before reading it as memorisation: unseen dev text sits at the same level, so the flag reflects the paraphrase fluency floor of this statistic, and the thesis must report both the flag and that qualification.

## Design

Paraphrases are deterministic rule-based substitutions (table in MANIFEST.json: 72 word rules + 21 phrase rules; a sentence enters the matched population when >= 2 rules fire and it has >= 6 tokens). Coverage: test 501/2212 (23%); dev 505/2071 (24%); train 1086/3592 (30%). AUROC = probability that an original sentence scores higher than a paraphrase (unpaired, pooled over sentences, positive = original; the registered statistic); `paired` = P(original > its own paraphrase), a more powerful secondary. CIs resample postings (sentences + their paraphrases together).

Training-data check: 4800/4800 train-split texts appear in the adapter's SFT train inputs; dev texts in SFT train: 659; test texts in SFT train: 812 (exact duplicates across splits, if non-zero, are real postings repeated across splits).

## AUROC original vs paraphrase

| model | split | score | AUROC | 95% CI | paired P | paired 95% CI | pairs |
|---|---|---|---|---|---|---|---|
| adapter/raw | dev | minK | 0.5505 | [0.539, 0.563] | 0.6535 | [0.615, 0.691] | 505 |
| adapter/raw | dev | zlib | 0.6057 | [0.593, 0.620] | 0.8020 | [0.767, 0.836] | 505 |
| adapter/raw | dev_nodup | minK | 0.5487 | [0.536, 0.562] | 0.6485 | [0.608, 0.688] | 495 |
| adapter/raw | dev_nodup | zlib | 0.6076 | [0.594, 0.624] | 0.7980 | [0.765, 0.832] | 495 |
| adapter/raw | test | minK | 0.5590 | [0.546, 0.573] | 0.6986 | [0.660, 0.737] | 501 |
| adapter/raw | test | zlib | 0.5972 | [0.581, 0.616] | 0.8244 | [0.794, 0.857] | 501 |
| adapter/raw | test_nodup | minK | 0.5532 | [0.541, 0.567] | 0.6889 | [0.650, 0.731] | 479 |
| adapter/raw | test_nodup | zlib | 0.5985 | [0.581, 0.620] | 0.8163 | [0.785, 0.850] | 479 |
| adapter/raw | train | minK | 0.6966 | [0.687, 0.707] | 0.9793 | [0.969, 0.988] | 1086 |
| adapter/raw | train | zlib | 0.7847 | [0.773, 0.797] | 0.9945 | [0.990, 0.998] | 1086 |
| adapter/templated | dev | minK | 0.5901 | [0.572, 0.607] | 0.6921 | [0.655, 0.731] | 505 |
| adapter/templated | dev | zlib | 0.5983 | [0.581, 0.618] | 0.8099 | [0.776, 0.847] | 505 |
| adapter/templated | dev_nodup | minK | 0.5907 | [0.572, 0.609] | 0.6859 | [0.649, 0.724] | 495 |
| adapter/templated | dev_nodup | zlib | 0.6012 | [0.583, 0.622] | 0.8061 | [0.773, 0.843] | 495 |
| adapter/templated | test | minK | 0.5829 | [0.568, 0.602] | 0.7535 | [0.718, 0.789] | 501 |
| adapter/templated | test | zlib | 0.5931 | [0.579, 0.612] | 0.8423 | [0.799, 0.882] | 501 |
| adapter/templated | test_nodup | minK | 0.5816 | [0.566, 0.601] | 0.7422 | [0.710, 0.776] | 479 |
| adapter/templated | test_nodup | zlib | 0.5977 | [0.581, 0.619] | 0.8351 | [0.792, 0.879] | 479 |
| adapter/templated | train | minK | 0.9898 | [0.986, 0.993] | 1.0000 | [1.000, 1.000] | 1086 |
| adapter/templated | train | zlib | 0.9938 | [0.989, 0.997] | 1.0000 | [1.000, 1.000] | 1086 |
| base/raw | dev | minK | 0.5748 | [0.563, 0.589] | 0.7703 | [0.724, 0.813] | 505 |
| base/raw | dev | zlib | 0.6292 | [0.617, 0.646] | 0.9267 | [0.906, 0.947] | 505 |
| base/raw | test | minK | 0.5789 | [0.569, 0.590] | 0.7645 | [0.732, 0.798] | 501 |
| base/raw | test | zlib | 0.6239 | [0.610, 0.639] | 0.9022 | [0.870, 0.931] | 501 |
| base/templated | dev | minK | 0.6028 | [0.590, 0.618] | 0.8277 | [0.798, 0.857] | 505 |
| base/templated | dev | zlib | 0.6286 | [0.615, 0.646] | 0.9386 | [0.913, 0.961] | 505 |
| base/templated | test | minK | 0.5960 | [0.584, 0.610] | 0.7944 | [0.761, 0.829] | 501 |
| base/templated | test | zlib | 0.6199 | [0.605, 0.637] | 0.9042 | [0.867, 0.938] | 501 |

Reading: base/test and base/dev are both text the base model should not specially have memorised (dev is the reference); any AUROC above 0.5 there is the fluency penalty of rule-based paraphrases plus length effects, not contamination. The adapter rows show the method's power (train = trained on, 80 epochs) and specificity (adapter/test, adapter/dev = never trained on).

## Is the audit statistic higher on test than on dev? (descriptive; decides how to read a registered flag)

| score | AUROC test - dev | 95% CI | paired P test - dev | paired 95% CI |
|---|---|---|---|---|
| Min-K% Prob (k=20%) | 0.0041 | [-0.012, 0.021] | -0.0058 | [-0.058, 0.048] |
| zlib-normalised log-likelihood | -0.0053 | [-0.026, 0.013] | -0.0245 | [-0.061, 0.011] |

The registered rule compares the test AUROC with 0.60 only. Paraphrases are less fluent than originals, so unseen text (dev) also scores above 0.5; when test and dev agree, a value above 0.60 reflects that floor, not test-specific memorisation.

## Is test more likely than dev under the base model? (descriptive)

| quantity | test - dev | 95% CI | AUROC test>dev | AUROC 95% CI | n test/dev |
|---|---|---|---|---|---|
| mean_ll | 0.0320 | [-0.0895, 0.1452] | 0.5117 | [0.482, 0.538] | 2212/2071 |
| minK | 0.0449 | [-0.1151, 0.1980] | 0.5142 | [0.486, 0.541] | 2212/2071 |
| zlib | 0.0182 | [-0.0033, 0.0405] | 0.5289 | [0.495, 0.563] | 2212/2071 |
| n_tok | -0.7672 | [-3.0071, 1.1598] | 0.4822 | [0.445, 0.516] | 2212/2071 |

Per-sentence mean token log-likelihood (base, raw): test: mean -4.177, sd 1.209, median -4.067 (n=2212); dev: mean -4.209, sd 1.183, median -4.155 (n=2071); train: mean -3.985, sd 1.178, median -3.925 (n=3592). Figure `loglik_distributions.png`. A difference here is NOT contamination evidence on its own (the splits are different postings with different content).

## Anchor F1 on test sentences that also occur in its SFT train inputs (descriptive)

52 of 974 gold-bearing test sentences occur verbatim in the adapter's SFT train inputs (exact string match); 922 do not. Anchor = J1 re-run (`anchor_test_logprobs`); sentence bootstrap; the small group makes its CI wide.

| group | n | exact F1 | exact 95% CI | token F1 | token 95% CI |
|---|---|---|---|---|---|
| all | 974 | 0.6714 | [0.647, 0.696] | 0.7880 | [0.770, 0.805] |
| overlap | 52 | 0.6809 | [0.575, 0.783] | 0.8089 | [0.755, 0.860] |
| nonoverlap | 922 | 0.6710 | [0.646, 0.696] | 0.7869 | [0.767, 0.805] |

Difference non-overlap minus overlap (exact F1): -0.0099 [-0.1039, +0.0969]; removing the overlap changes the headline exact F1 by -0.0004 (0.6714 -> 0.6710). Overlapped sentences: median 9.0 words (non-overlapped 12.0), mean gold spans 1.94 vs 2.35; mostly short repeated lines. Examples: `As a member of our <ORGANIZATION> <ORGANIZATION> <ORGANIZATION> we look first and foremost`; `You'll be required to apply your depth of knowledge and expertise to all aspects of the so`; `As a member of our <ORGANIZATION> <ORGANIZATION> <ORGANIZATION> we look first and foremost`; `You'll be required to apply your depth of knowledge and expertise to all aspects of the so`; `* BS/BA degree or equivalent experience`.

## Caveats

- Absence of detectable memorisation under these two statistics is not proof of absence of exposure: Min-K% and zlib have limited power on short, boilerplate-heavy sentences; the positive control quantifies exactly that.
- Paraphrases are rule-based and slightly less fluent than originals: the AUROC floor is above 0.5 for any model; compare base/test with base/dev.
- Weights are 4-bit NF4-quantised; likelihoods differ slightly from bf16.
- The verdict uses the registered 0.60 bar for each score that has demonstrated power; scores without power cannot support a no-contamination claim.
- seed 42, n_boot 2000 (10,000 for the headline/verdict AUROCs). Repro: `--build-inputs`, `scripts/evals/n2_l16_score.py` on a GPU, then `python -m skillgraphlm.evals.research.contamination`.
