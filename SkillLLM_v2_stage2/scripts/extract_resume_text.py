"""Extract plain text from a resume (PDF or DOCX).

Usage: python scripts/extract_resume_text.py path/to/resume.pdf
Needs: pip install pdfplumber python-docx
"""

import sys

import pdfplumber
from docx import Document


def resume_to_text(path):
    """Return the plain text of a .pdf or .docx resume."""
    if str(path).lower().endswith(".pdf"):
        with pdfplumber.open(path) as pdf:
            return "\n".join(page.extract_text() or "" for page in pdf.pages)

    return "\n".join(p.text for p in Document(path).paragraphs)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(resume_to_text(sys.argv[1]))
