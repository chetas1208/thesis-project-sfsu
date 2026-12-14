# SkillGraphLM CSC 895 — Strictly Scoped Post-Defense Change Log

**Authoritative baseline:** `SkillGraphLM_CSC895_Report.pdf` (88 PDF pages; SHA-256 prefix `d16d444af8a7326e`; git checkpoint `3da4210`)  
**Deliverable:** `SkillGraphLM_CSC895_Report_Revised.pdf` (92 PDF pages)  
**Source tree:** `Final_Edited/latex_source/` (pristine copy also in `original_untouched/csc895/`)

## Committee requirement 1 — LaYa explanation

| Location | Change |
|---|---|
| `chap2.tex` (Ch. 3, after §3.3 wrapper) | **Added** paragraph *LaYa: Contextual Confidence and Decision Support* (what LaYa is, why selected, how applied, fusion $\alpha=0.20$, heuristic fallback). Footnote URLs only (no bibliography renumbering). |
| `chap3.tex` (Ch. 4, after L01–L17 discussion) | **Added** paragraph *Placement of LaYa Within the Evaluation Framework* (primary L04 placement; supporting L05/L17/L12 relationships; no new layers). |
| `chap4.tex` (Ch. 5 §5.4) | **Added** paragraph *Relationship Between LaYa and Confidence-Based Decisions* (AURC/AUROC meaning; fused confidence; preserves ECE/AURC/AUROC attributions). |

## Committee requirement 2 — Introduction in TOC + hyperlinks

| Location | Change |
|---|---|
| `introduction.tex` | **Added** `\phantomsection` + `\addcontentsline{toc}{chapter}{\introductionname}` only. Introduction text unchanged. |
| `thesis.tex` | **Added** `\usepackage[hidelinks,hypertexnames=false,linktoc=all]{hyperref}` for clickable TOC/LoF/LoT without colored link boxes. |

## Committee requirement 3 — Document-level runtime profiling + future runtime

| Location | Change |
|---|---|
| `chap4.tex` (after Table `tab:cost`) | **Added** paragraph *Operational Runtime Profiling for Resumes and Job Postings* (defense 10–20 min resume / 5–10 min job; isolated vs document-level; traces `291c3f17d13f` / `5c4610519f57` / `7452fcda888a`; warm-up/cool-down gap; bottlenecks). |
| `chap5.tex` (after five future-work items, before Reflection) | **Added** paragraph *Future Runtime Optimization* (hardware/software/training/profiling recommendations; vLLM footnote). |

## Explicit non-changes (verified)

- No edits to `abstract.tex`, `acknowledgments.tex`, title page fields, `chap1.tex`, `chapdata.tex`, `appendix.tex`, `references.bib`, or `sfsuthesis.cls`.
- All original numerical results retained (spot-checked F1 `0.670`, ECE `0.185→0.019`, AURC `0.325→0.229`, AUROC `0.667→0.792`, systems table values, etc.).
- All original `tabular` environments and `\includegraphics` assets unchanged (figure file bytes identical).
- No new tables or figures.
- No application/evaluation code modified; no experiments or GPU inference run.
- Diffs on edited `.tex` files are additive insertions only (`+` lines; no deletions of original prose).
- Page budget: 92 pages (authorized ceiling).

## Format check summary

- Introduction appears in TOC on page vi as unnumbered entry linking to printed page 1.
- SFSU template, double spacing, margins, and chapter styles preserved.
- Visual spot-check of TOC, Introduction, LaYa insert, runtime insert, and future-runtime insert pages completed.
- Remaining underfull/overfull box warnings are pre-existing template/table tightness; no new tables/figures introduced.
