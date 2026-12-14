# SkillGraphLM CSC 895 — Final Committee Documentation Revision (Change Log)

**Baseline for this pass:** 92-page `SkillGraphLM_CSC895_Report_Revised.pdf` / `baseline_92page/`  
**Immutable original submission:** `SkillGraphLM_CSC895_Report_ORIGINAL.pdf` (88 PDF pages; git `3da4210`)  
**Final page count:** **102** physical PDF pages (preferred band 100–103; hard max 105)

## Deliverables

1. `SkillGraphLM_CSC895_Report_Submission_Final.pdf` — clean final typography  
2. `SkillGraphLM_CSC895_Report_Submission_CHANGES_IN_RED.pdf` — identical content; **new/replaced revision text only** in red  
3. `latex_source/` — minimally modified LaTeX for the clean final  
4. `latex_source_submission_red/` — same source with `{\color{red}...}` around new subsections  

## What changed (authorized only)

### Navigation
- Kept Introduction in TOC with working hyperlink.
- Added memoir `\setsecnumdepth{subsection}` and `\settocdepth{subsection}` so the seventeen new subsections appear numbered in the hyperlinked TOC.

### Replaced short paragraphs with numbered subsections

| Location | New subsections |
|---|---|
| Ch.3 §3.3 (`chap2.tex`) | 3.3.1 Architecture; 3.3.2 Motivation; 3.3.3 Integration & fusion |
| Ch.4 §4.2 (`chap3.tex`) | 4.2.1–4.2.5 LaYa placement, candidate confidence, AUROC, AURC, ECE/Brier |
| Ch.5 §5.4 (`chap4.tex`) | 5.4.1 Interpretation; 5.4.2 LaYa influence (+ worked fusion examples) |
| Ch.5 §5.8 (`chap4.tex`) | 5.8.1–5.8.3 End-to-end runtime; warm-up/cool-down; bottlenecks |
| Ch.6 §6.2 (`chap5.tex`) | 6.2.1–6.2.4 Hardware; inference; distillation; instrumentation |

Prior compact `\paragraph{...}` inserts from the 92-page pass were **removed and replaced** (not duplicated).

### Citations
- New sources via footnotes only (LaYa checkpoint README, ModernBERT, Fawcett, Geifman, Zhou, Kwon/vLLM, Hinton, NVIDIA A100/H100).
- Reused existing bibliography keys: `guo2017calibration` [20], `brier1950verification` [7], `platt1999probabilistic` [43].
- Existing 61 bibliography entries unchanged (no renumbering).

### Verified implementation anchors (read-only)
- LaYa English checkpoint: ModernBERT-based decision model, ~421M parameters, 512-token budget (handover / local config).
- Fusion coefficient $\alpha=0.20$; `build_decision_state` / `build_decision_question`; neural vs `decision_heuristic` fallback.
- Defense runtime ranges retained: resume **10–20** min; job posting **5–10** min.
- Combined traces retained: `291c3f17d13f` (~235s), `5c4610519f57` (~266s), `7452fcda888a` (~432s).

## Explicit non-changes

- No edits to title/abstract/acknowledgments/Introduction body/Ch.1/Ch.2-data/Appendix A/B/`references.bib` entries/figure assets.
- No new tables or figures; all original tables/figures/captions unchanged.
- No application/evaluation code changes; no experiments or GPU runs.
- All original measured results preserved (including ECE 0.185→0.019, AURC 0.325→0.229, AUROC 0.667→0.792, exact F1 0.670, Table 5.6 systems costs).
- Illustrative fusion values 0.5664 / 0.5813 are **not** experimental results.

## Compression note

Full supplied prose at double-spacing exceeded 105 pages (~122). Only newly introduced subsection prose was shortened while retaining required technical explanations, equations, footnotes, and subsection titles/numbering. Existing report content was not removed and formatting (fonts/margins/spacing) was not reduced.

## Pre-existing differences (not reconciled)

Differences between the original 87/88-page submission and the 92-page foundation (e.g., aspects of abstract/evaluation discussion/Table 5.7 noted by the author) were **left untouched** pending separate authorization.

## Red twin policy (standing)

Red PDFs are built **against the original submitted report** (`original_untouched/csc895` / `SkillGraphLM_CSC895_Report_ORIGINAL.pdf`), not against intermediate session drafts. See `RED_TWIN_POLICY.md` and `build_red_twin.py`.
