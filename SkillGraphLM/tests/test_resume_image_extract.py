"""extract_text() handles resume uploads: image (OCR), DOCX, and rejects unknown types."""
import sys
from pathlib import Path

import pytest

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
sys.path.insert(0, str(SCRIPTS))
import extract_resume_text as ert  # noqa: E402


def _make_image(path, text):
    from PIL import Image, ImageDraw, ImageFont
    img = Image.new("RGB", (900, 200), "white")
    draw = ImageDraw.Draw(img)
    try:
        font = ImageFont.truetype("DejaVuSans.ttf", 48)
    except Exception:
        font = ImageFont.load_default()
    draw.text((20, 60), text, fill="black", font=font)
    img.save(path)


def test_image_ocr(tmp_path):
    png = tmp_path / "resume.png"
    _make_image(png, "Python SQL Docker")
    out = ert.extract_text(str(png)).lower()
    assert "python" in out  # OCR recovers at least the first skill token


def test_docx(tmp_path):
    from docx import Document
    doc = Document()
    doc.add_paragraph("Experienced in Java and Kubernetes.")
    p = tmp_path / "resume.docx"
    doc.save(p)
    assert "Kubernetes" in ert.extract_text(str(p))


def test_unsupported_type(tmp_path):
    bad = tmp_path / "resume.xyz"
    bad.write_text("nope")
    with pytest.raises(ValueError):
        ert.extract_text(str(bad))


def test_resume_to_text_alias():
    assert ert.resume_to_text is ert.extract_text
