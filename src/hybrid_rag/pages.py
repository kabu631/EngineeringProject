"""Render a PDF page with highlighted boxes."""

import io
import threading
from functools import lru_cache
from pathlib import Path

import pdfplumber

# PDFium is not thread-safe.
_lock = threading.Lock()


@lru_cache(maxsize=128)
def render_page(
    path: Path, page: int, boxes: tuple[tuple[float, float, float, float], ...]
) -> bytes:
    with _lock, pdfplumber.open(path, pages=[page]) as pdf:
        sheet = pdf.pages[0]
        if sheet.chars:  # official PDFs centre a small page on a letter-size sheet
            x0, top, x1, bottom = pdfplumber.utils.objects_to_bbox(sheet.chars)
            sheet = sheet.crop((
                max(sheet.bbox[0], x0 - 24), max(sheet.bbox[1], top - 24),
                min(sheet.bbox[2], x1 + 24), min(sheet.bbox[3], bottom + 24),
            ))  # fmt: skip
        image = sheet.to_image(resolution=150)
        if boxes:
            image.draw_rects(boxes, fill=(255, 214, 0, 80), stroke=None)
        out = io.BytesIO()
        image.annotated.convert("RGB").save(out, "PNG", optimize=True)
        return out.getvalue()
