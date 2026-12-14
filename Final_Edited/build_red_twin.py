#!/usr/bin/env python3
"""Build a red-highlight LaTeX tree from clean source vs ORIGINAL baseline.

Standing policy: red marks deltas from the original submitted report only,
never from an in-session intermediate revision.
"""
from __future__ import annotations

import argparse
import difflib
import shutil
from pathlib import Path

# Visible content files that may carry author-facing deltas.
CONTENT_FILES = (
    "introduction.tex",
    "chap1.tex",
    "chap2.tex",
    "chap3.tex",
    "chap4.tex",
    "chap5.tex",
    "chapdata.tex",
    "appendix.tex",
    "abstract.tex",
    "acknowledgments.tex",
)

# Preamble/navigation config: copy as-is from clean (no red wrap; mostly invisible).
COPY_AS_IS = (
    "thesis.tex",
    "sfsuthesis.cls",
    "references.bib",
)


def wrap_additions(orig_text: str, new_text: str) -> str:
    """Return new_text with contiguous inserted/replaced spans wrapped in red."""
    orig_lines = orig_text.splitlines(keepends=True)
    new_lines = new_text.splitlines(keepends=True)
    sm = difflib.SequenceMatcher(None, orig_lines, new_lines, autojunk=False)
    out: list[str] = []
    for tag, _i1, _i2, j1, j2 in sm.get_opcodes():
        if tag == "equal":
            out.extend(new_lines[j1:j2])
            continue
        if tag in ("insert", "replace"):
            chunk = "".join(new_lines[j1:j2])
            if not chunk.strip():
                out.extend(new_lines[j1:j2])
                continue
            # Keep trailing newline outside the color group for cleaner TeX.
            body = chunk.rstrip("\n")
            out.append("{\\color{red}%\n" + body + "\n}\n")
            continue
        # delete: omitted from the revised document
    return "".join(out)


def special_case_introduction(text: str) -> str:
    """Mark the TOC Introduction entry red when the addcontentsline is present."""
    old = r"\addcontentsline{toc}{chapter}{\introductionname}"
    new = r"\addcontentsline{toc}{chapter}{\protect\textcolor{red}{\introductionname}}"
    if old in text and r"\textcolor{red}{\introductionname}" not in text:
        return text.replace(old, new)
    return text


def build_tree(original: Path, clean: Path, dest: Path) -> None:
    if dest.exists():
        shutil.rmtree(dest)
    shutil.copytree(clean, dest, ignore=shutil.ignore_patterns("*.pdf", "*.log", "*.aux", "*.toc", "*.out", "*.lof", "*.lot", "*.bbl", "*.blg", "*.run.xml", "*-blx.bib"))

    for name in CONTENT_FILES:
        op = original / name
        np = dest / name
        if not np.exists():
            continue
        if not op.exists():
            # Entire file is new relative to original.
            body = np.read_text()
            np.write_text("{\\color{red}%\n" + body.rstrip("\n") + "\n}\n")
            continue
        orig = op.read_text()
        new = np.read_text()
        if orig == new:
            continue
        marked = wrap_additions(orig, new)
        if name == "introduction.tex":
            marked = special_case_introduction(marked)
        np.write_text(marked)
        print(f"marked: {name}")

    for name in COPY_AS_IS:
        src = clean / name
        if src.exists():
            shutil.copy2(src, dest / name)

    # Figures must stay byte-identical to clean/original.
    if (clean / "figures").exists():
        if (dest / "figures").exists():
            shutil.rmtree(dest / "figures")
        shutil.copytree(clean / "figures", dest / "figures")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--original", type=Path, required=True)
    ap.add_argument("--clean", type=Path, required=True)
    ap.add_argument("--dest", type=Path, required=True)
    args = ap.parse_args()
    build_tree(args.original, args.clean, args.dest)
    print(f"red tree ready: {args.dest}")


if __name__ == "__main__":
    main()
