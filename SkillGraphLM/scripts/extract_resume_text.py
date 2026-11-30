"""Extract plain text from an uploaded file: a resume (PDF or DOCX) or an image.

    text out = extract_text(path)      -> feeds llm_extract_user_text.py / the skill extractor

Supported inputs:
    .pdf           digital PDF (pdfplumber); a scanned-image PDF falls back to OCR
    .docx          Word document (python-docx)
    .png .jpg .jpeg .tif .tiff .bmp .webp   an image, read by OCR

The PDF/DOCX paths are from the resume-upload work; the image and scanned-PDF OCR
paths are added so a user can upload a photo or screenshot of their resume.

Needs: pip install pdfplumber python-docx pytesseract pdf2image Pillow
OCR also needs the Tesseract binary. Point to it with $SKILLGRAPHLM_TESSERACT if it
is not on PATH.
"""

import os
import sys
from pathlib import Path

import pdfplumber
from docx import Document

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".webp"}


def _configure_tesseract():
    """Return pytesseract, pointing it at the Tesseract binary. Raise a clear error if absent."""
    try:
        import pytesseract
    except ImportError as exc:  # pragma: no cover - import guard
        raise RuntimeError("OCR needs pytesseract: pip install pytesseract Pillow pdf2image") from exc
    cmd = os.environ.get("SKILLGRAPHLM_TESSERACT")
    if cmd:
        pytesseract.pytesseract.tesseract_cmd = cmd
    import shutil
    if shutil.which(pytesseract.pytesseract.tesseract_cmd) is None:
        raise RuntimeError(
            "Tesseract OCR engine not found. Install it (e.g. conda install -c conda-forge tesseract) "
            "and/or set $SKILLGRAPHLM_TESSERACT to its path.")
    return pytesseract


def _ocr_image(path):
    """OCR a single image file to text."""
    from PIL import Image
    pytesseract = _configure_tesseract()
    with Image.open(path) as img:
        return pytesseract.image_to_string(img)


def _ocr_pdf(path):
    """OCR every page of a scanned-image PDF."""
    from pdf2image import convert_from_path
    pytesseract = _configure_tesseract()
    return "\n".join(pytesseract.image_to_string(page) for page in convert_from_path(path))


def extract_text(path):
    """Return the plain text of an uploaded resume (.pdf/.docx) or image, using OCR when needed."""
    suffix = Path(path).suffix.lower()
    if suffix == ".pdf":
        with pdfplumber.open(path) as pdf:
            text = "\n".join(page.extract_text() or "" for page in pdf.pages)
        if text.strip():
            return text
        return _ocr_pdf(path)  # no embedded text -> scanned image PDF, OCR it
    if suffix == ".docx":
        return "\n".join(p.text for p in Document(path).paragraphs)
    if suffix in IMAGE_SUFFIXES:
        return _ocr_image(path)
    raise ValueError(f"Unsupported upload type {suffix!r}; use a .pdf, .docx, or image file")


# Backwards-compatible name used by the resume-upload work.
resume_to_text = extract_text


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    print(extract_text(sys.argv[1]))
