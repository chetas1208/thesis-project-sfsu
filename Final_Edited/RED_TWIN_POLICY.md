# Standing Policy: Red Twin PDFs

**Baseline for red highlighting is always the original submitted report**, not an intermediate session revision.

## Authoritative original

- PDF: `SkillGraphLM_CSC895_Report_ORIGINAL.pdf` (or `SkillGraphLM_CSC895_Report.pdf` as submitted)
- LaTeX: `Final_Edited/original_untouched/csc895/` (git checkpoint matching that PDF)

## Rule

For every report deliverable that includes a `*_CHANGES_IN_RED.pdf` twin:

1. The **clean** PDF is the current revision content.
2. The **red** PDF must contain **identical** academic content, numbering, pagination, tables, figures, and equations as the clean PDF.
3. Only text/structure that **differs from the original submitted report** is marked in red.
4. Do **not** mark red relative to a prior in-session draft, a 92-page intermediate, or “what we just edited this turn.”
5. Navigation-only additions that appear in the PDF (e.g., Introduction in the TOC) are marked red when they are new versus the original.
6. Invisible preamble changes (packages, counters) need no red markup unless they produce visible PDF text.

## Build procedure

1. Diff `latex_source/` against `original_untouched/csc895/`.
2. Wrap contiguous **added** regions in `{\color{red}% ... }` (or equivalent).
3. Compile the red tree to `*_CHANGES_IN_RED.pdf`.
4. Verify: same page count as clean twin; red ink only on original-delta regions; original numbers/tables/figures unchanged.

## Applies to

- `SkillGraphLM_CSC895_Report_Submission_CHANGES_IN_RED.pdf`
- `SkillGraphLM_CSC895_Report_Revised_CHANGES_IN_RED.pdf` (if retained)
- Any future `*_CHANGES_IN_RED.pdf` produced in this project
