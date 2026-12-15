"""Read PDF attachments for the investigators.

Text-layer PDFs are returned page by page so findings can cite a page. Scanned
PDFs have no text layer; their first pages are rendered to PNG for the vision
model.
"""

import struct
import zlib
from pathlib import Path

from graph.logging import logger

MAX_TEXT_PAGES = 30
MAX_PAGE_CHARS = 4000
MAX_VISION_PAGES = 3
MIN_TEXT_CHARS = 20
RENDER_MAX_PIXELS = 1600


def is_pdf(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".pdf"


def extract_pdf_text(path: str | Path, max_pages: int = MAX_TEXT_PAGES) -> dict:
    """Return the text layer of a PDF, numbered from page 1."""
    from pypdf import PdfReader
    from pypdf.errors import PyPdfError

    try:
        reader = PdfReader(str(path))
        page_count = len(reader.pages)
        pages = []
        for number, page in enumerate(reader.pages[:max_pages], start=1):
            text = " ".join((page.extract_text() or "").split())
            pages.append({"page": number, "text": text[:MAX_PAGE_CHARS], "truncated": len(text) > MAX_PAGE_CHARS})
    except (PyPdfError, OSError, ValueError, KeyError, TypeError) as exc:
        logger.warning("Could not read PDF %s: %s", path, exc)
        return {"error": f"Could not read PDF: {exc}"}
    text_chars = sum(len(page["text"]) for page in pages)
    return {
        "page_count": page_count,
        "pages_read": len(pages),
        "pages": pages,
        "text_layer": text_chars >= MIN_TEXT_CHARS,
        "truncated": page_count > max_pages or any(page["truncated"] for page in pages),
    }


def pages_as_text(pages: list[dict]) -> str:
    return "\n\n".join(f"[Page {page['page']}]\n{page['text']}" for page in pages if page["text"])


def render_pdf_pages(path: str | Path, max_pages: int = MAX_VISION_PAGES) -> list[bytes]:
    """Render the first pages of a PDF to grayscale PNG images."""
    import pypdfium2 as pdfium

    images = []
    document = pdfium.PdfDocument(str(path))
    try:
        for index in range(min(len(document), max_pages)):
            page = document[index]
            try:
                width, height = page.get_size()
                scale = min(1.5, RENDER_MAX_PIXELS / max(width, height, 1))
                bitmap = page.render(scale=scale, grayscale=True)
                try:
                    images.append(_png_from_bitmap(bitmap))
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        document.close()
    return images


def _png_from_bitmap(bitmap) -> bytes:
    channels = bitmap.n_channels
    if channels not in (1, 3, 4):
        raise ValueError(f"Unsupported bitmap with {channels} channels")
    color_type = {1: 0, 3: 2, 4: 6}[channels]
    buffer = bytes(bitmap.buffer)
    row_bytes = bitmap.width * channels
    rows = b"".join(
        b"\x00" + buffer[offset:offset + row_bytes]
        for offset in range(0, bitmap.stride * bitmap.height, bitmap.stride)
    )
    if channels >= 3 and bitmap.mode.startswith("BGR"):
        raise ValueError("Render PDF pages with RGB byte order")

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)

    header = struct.pack(">IIBBBBB", bitmap.width, bitmap.height, 8, color_type, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b"")
