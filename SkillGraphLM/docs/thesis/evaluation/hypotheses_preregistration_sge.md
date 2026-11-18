# SkillGraphLM Evaluation (SGE) — second pre-registration (H8–H12)

Registered 2026-11-18, before any SGE layer has produced a number. The twelve original layers (L01–L12) and hypotheses H1–H7
(`hypotheses_preregistration.md`) are frozen and are not modified by this family. SGE adds five layers that evaluate things the
original twelve cannot: whether extraction errors change downstream decisions, whether recommendations help in a simulation
that does not use hand-written relevance labels, whether the extractor is consistent without any labels, whether the base model
has seen the test set, and what human review of low-confidence spans buys.

Rules that apply to every SGE layer: results come from code that was run, with provenance (sha256) on every input; thresholds
below are fixed now and may not be changed after seeing data (a deviation needs a new superseding decision in `Decisions.md`);
nothing is tuned on test labels; smoke runs are never results; negative results are reported as plainly as positive ones;
the unit of resampling is the independent unit named for each layer; 95% percentile bootstrap, seed 42, 10,000 resamples for
headline metrics, Holm correction within the family named for each hypothesis.

## L13 Decision fidelity (extraction error → recommendation change)

Question: when the extractor makes mistakes, how much do downstream decisions change? Unit = posting (65 test postings),
cluster bootstrap by posting. For each posting, build a skill profile from (a) gold spans and (b) each system's predicted spans,
map both through the same canonical linker (so linker error cancels in the comparison), and run the unchanged recommender on the
same target-job scenarios. Fidelity = overlap@5 of the top-5 recommended courses (gold-derived vs predicted-derived profile),
plus skill-gap Jaccard and job-ranking Kendall τ.

- **H8a** anchor fidelity: lower 95% CI bound of mean overlap@5 ≥ 0.70.
- **H8b** anchor fidelity > fair JobBERT, GLiNER zero-shot and token-lookup fidelity (paired by posting, Holm over the three,
  p < 0.05).
- **H8c** (descriptive, no verdict): error asymmetry — mean change in overlap@5 per injected false negative vs per injected
  false positive, via controlled error injection on gold profiles.

## L14 Counterfactual learning outcome (label-free recommender evaluation)

Question: do the recommended courses help, measured by a simulation rather than by relevance labels written by the same people
who wrote the recommender? Unit = scenario (48; held-out half of 24 is primary, split fixed by the existing sha256 rule).
Simulate the student taking the top-5 courses in order: a course contributes its taught skills only if its prerequisites are
satisfied by the student's skills plus earlier courses; outcome = gain in tier-weighted coverage of the job's required skills,
and gain per course. Sensitivity (reported next to the primary): unweighted coverage, and a variant that credits adjacent
skills at half weight. Systems: random, BM25, dense, skill overlap, gap-overlap greedy, greedy + prerequisite filter, Full.

- **H9** On the 24 held-out scenarios, Full's mean simulated gain@5 exceeds each of random, BM25, dense and skill overlap
  (paired scenario bootstrap, Holm over the four, p < 0.05). Full vs the strongest graph-free baseline (greedy + prerequisite
  filter) is reported with its CI as a stated directional expectation (Full > baseline) but carries no verdict. If the primary
  and both sensitivity variants disagree in sign on any H9 comparison the verdict is INCONCLUSIVE.
- Known limitation, declared now: the tier weights come from the same authored scenario data the gap engine reads, so the
  outcome is not fully independent of the recommender; the sensitivity variants exist to bound that.

## L15 Metamorphic consistency (label-free)

Question: is the extractor stable under changes that should not change its answer, measured without gold labels? Unit =
sentence (seeded sample of 300 test sentences that contain gold spans, plus 300 skill-free sentences; metrics use no labels).
Relations: MR1 whitespace and bullet/prose reformatting (predicted skill surfaces must not change); MR2 prepending a neutral
non-skill sentence (original surfaces unchanged, no new skill from the added text); MR3 duplicating the sentence (same set);
MR4 truncating trailing non-skill words (same set). Consistency = Jaccard of predicted skill-surface sets (normalised) between
original and transformed input, and the violation rate (Jaccard < 1). Systems: anchor (GPU), fair JobBERT, GLiNER zero-shot.

- **H10a** anchor: lower 95% CI bound of mean consistency ≥ 0.90 for each of MR1–MR4.
- **H10b** anchor mean consistency ≥ fair JobBERT's (paired by sentence, p < 0.05 for superiority; otherwise "no detectable
  difference" is reported and the verdict is NOT SUPPORTED).

## L16 Contamination and memorisation audit (GPU)

Question: could the base model have seen SkillSpan test text, which would inflate the unseen-skill result? Method: Min-K% Prob
(k = 20) and zlib-normalised log-likelihood on the raw sentence text, no prompt, no adapter, computed on (i) test sentences,
(ii) dev sentences, (iii) matched rule-based paraphrases of the same sentences, and — as a positive control that the method has
power — (iv) train sentences scored with the fine-tuned adapter against their paraphrases. Statistic: AUROC separating original
from paraphrase, document-cluster bootstrap by posting.

- **H11** no detectable base-model contamination: upper 95% CI bound of AUROC(test vs paraphrase) < 0.60 for the base model,
  AND the positive control shows the method has power (lower CI bound of AUROC(train vs paraphrase) under the adapter > 0.60).
  If the positive control fails, the verdict is INCONCLUSIVE regardless of the test result. If the test AUROC lower bound is
  ≥ 0.60, contamination is flagged and the thesis must say so.

## L17 Human-review budget (exploratory, derived from existing L04 data)

Question: what does reviewing the lowest-confidence spans buy? Using the dev-selected confidence score and calibrator from L04
(no refitting), simulate an oracle reviewer correcting the lowest-confidence b% of predicted spans (b = 0…100): resulting exact
F1, share of all errors captured, and F1 gained per 100 reviewed spans, against random review and constant-confidence review.
**H12 is exploratory**: the L04 results were known before this registration, so no confirmatory claim is made. Stated
expectation, fixed now: reviewing the lowest-confidence 20% of spans captures at least 35% of all errors (lower 95% CI bound,
document-cluster bootstrap). Reported as descriptive evidence only.

## What each verdict can be

SUPPORTED / NOT SUPPORTED / INCONCLUSIVE / NOT TESTABLE (with the reason), emitted by the owning layer as `H#_verdict` records in
the standard schema, so the leaderboard, significance layer and evaluation card pick them up with no special cases.
