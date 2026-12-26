"""Render a PDF page with highlighted boxes."""

import io
import threading
from functools import lru_cache
from pathlib import Path

import pdfplumber

# PDFium is not thread-safe.
_lock = threading.Lock()


Box = tuple[float, float, float, float]
MARGIN = 24
CONTEXT = 90  # points of page kept above and below the highlight in a focused view


@lru_cache(maxsize=128)
def render_page(path: Path, page: int, boxes: tuple[Box, ...], text: Box, focus: bool) -> bytes:
    """`text` bounds the body text: official PDFs centre a small page on a letter-size sheet.
    With `focus`, only the part of the page around the highlight is drawn."""
    x0, top, x1, bottom = text
    top, bottom = top - 1.5 * MARGIN, bottom + 1.5 * MARGIN  # running header and page number
    if focus and boxes:
        top = max(top, min(b[1] for b in boxes) - CONTEXT)
        bottom = min(bottom, max(b[3] for b in boxes) + CONTEXT)
    with _lock, pdfplumber.open(path, pages=[page]) as pdf:
        sheet = pdf.pages[0]
        left, upper, right, lower = sheet.bbox
        image = sheet.crop((
            max(left, x0 - MARGIN), max(upper, top), min(right, x1 + MARGIN), min(lower, bottom),
        )).to_image(resolution=170)  # fmt: skip
        if boxes:
            image.draw_rects(boxes, fill=(255, 214, 0, 80), stroke=None)
        out = io.BytesIO()
        image.annotated.convert("RGB").save(out, "PNG", optimize=True)
        return out.getvalue()
