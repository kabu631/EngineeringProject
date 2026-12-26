"""Render a PDF page with highlighted boxes."""

import io
import threading
from functools import lru_cache
from pathlib import Path

import pdfplumber

from .types import Document

# PDFium is not thread-safe.
_lock = threading.Lock()


Box = tuple[float, float, float, float]
MARGIN = 24
CONTEXT = 90  # points of page kept above and below the highlight in a focused view


def text_box(doc: Document, page: int) -> Box:
    x0, top, x1, bottom = zip(*(ln.bbox for ln in doc.lines if ln.page == page), strict=True)
    return min(x0), min(top), max(x1), max(bottom)


def _frame(sheet, text: Box) -> Box:
    x0, top, x1, bottom = text
    left, upper, right, lower = sheet.bbox
    # Room above and below for the running header and the page number.
    return (max(left, x0 - MARGIN), max(upper, top - 1.5 * MARGIN),
            min(right, x1 + MARGIN), min(lower, bottom + 1.5 * MARGIN))  # fmt: skip


def page_frame(path: Path, page: int, text: Box) -> Box:
    """The part of the sheet that an unfocused `render_page` draws, in PDF points."""
    with _lock, pdfplumber.open(path, pages=[page]) as pdf:
        return _frame(pdf.pages[0], text)


@lru_cache(maxsize=128)
def render_page(
    path: Path, page: int, boxes: tuple[Box, ...], text: Box, focus: bool, dpi: int = 170
) -> bytes:
    """`text` bounds the body text: official PDFs centre a small page on a letter-size sheet.
    With `focus`, only the part of the page around the highlight is drawn."""
    with _lock, pdfplumber.open(path, pages=[page]) as pdf:
        sheet = pdf.pages[0]
        x0, top, x1, bottom = _frame(sheet, text)
        if focus and boxes:
            top = max(top, min(b[1] for b in boxes) - CONTEXT)
            bottom = min(bottom, max(b[3] for b in boxes) + CONTEXT)
        image = sheet.crop((x0, top, x1, bottom)).to_image(resolution=dpi)
        if boxes:
            image.draw_rects(boxes, fill=(255, 214, 0, 80), stroke=None)
        out = io.BytesIO()
        image.annotated.convert("RGB").save(out, "PNG", optimize=True)
        return out.getvalue()
