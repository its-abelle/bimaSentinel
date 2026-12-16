"""Read PDF attachments for the investigators, in an isolated worker process.

Text-layer PDFs are returned page by page so findings can cite a page. The
page count is verified by walking the page tree; the declared /Count is not
trusted. Pages without a text layer (a scanned PDF, or scanned pages in a
mixed one) are rendered to PNG for the vision model, up to MAX_VISION_PAGES;
any page neither read nor rendered is reported so the check is incomplete.

Claimant PDFs are untrusted. Parsing and rendering run in a separate Python
process with a wall-clock timeout, CPU and address-space limits (the worker
refuses to parse if it cannot apply them), and a page
and character budget enforced while reading. Only one worker runs at a time,
so PDFium is never entered concurrently. A PDF that fails, times out or
exceeds a limit returns a structured result with ``status`` set to
``unavailable`` or ``too_large`` and an ``error``; callers treat it as an
evidence gap for manual review.

    python -m graph.pdf   # worker entry point: one JSON request on stdin, one JSON reply on stdout
"""

import base64
import json
import os
import struct
import subprocess
import sys
import threading
import zlib
from pathlib import Path

from graph.investigation_limits import attachment_error
from graph.logging import logger

MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30          # PDFs with more pages are not read at all
MAX_TEXT_PAGES = MAX_PDF_PAGES
MAX_PAGE_CHARS = 4000
MAX_TOTAL_CHARS = 20000     # across all pages
MAX_VISION_PAGES = 3
MIN_TEXT_CHARS = 20
RENDER_MAX_PIXELS = 1600
PDF_TIMEOUT_SECONDS = float(os.getenv("BIMA_PDF_TIMEOUT_SECONDS", "20"))
PDF_MEMORY_BYTES = int(os.getenv("BIMA_PDF_MEMORY_MB", "512")) * 1024 * 1024

_ROOT = Path(__file__).resolve().parent.parent
# One worker at a time: bounds memory and keeps PDFium single-threaded.
_WORKER_LOCK = threading.Lock()


class PdfUnavailable(RuntimeError):
    def __init__(self, result: dict):
        super().__init__(result.get("error", "PDF could not be processed"))
        self.result = result


def is_pdf(path: str | Path) -> bool:
    return Path(path).suffix.lower() == ".pdf"


def _failure(status: str, error: str) -> dict:
    return {"status": status, "error": error}


def extract_pdf_text(path: str | Path, max_pages: int = MAX_TEXT_PAGES) -> dict:
    """Return the text layer of a PDF, numbered from page 1, or a structured failure."""
    return _run_worker({"mode": "text", "path": str(path), "max_pages": max_pages})


def render_pdf_pages(path: str | Path, max_pages: int = MAX_VISION_PAGES, pages: list[int] | None = None) -> list[bytes]:
    """Render PDF pages to grayscale PNG images: the listed page numbers, or else the first pages.

    At most `max_pages` are rendered. Raises PdfUnavailable on failure, or if a listed page
    could not be rendered.
    """
    request = {"mode": "render", "path": str(path), "max_pages": max_pages}
    if pages is not None:
        request["pages"] = [int(page) for page in pages][:max_pages]
    result = _run_worker(request)
    if result.get("error"):
        raise PdfUnavailable(result)
    if pages is not None and result.get("pages_rendered_numbers") != request["pages"]:
        raise PdfUnavailable(_failure("unavailable", "Requested PDF pages could not be rendered"))
    return [base64.b64decode(image) for image in result["images"]]


def pages_as_text(pages: list[dict]) -> str:
    return "\n\n".join(f"[Page {page['page']}]\n{page['text']}" for page in pages if page["text"])


def _run_worker(request: dict, timeout: float | None = None) -> dict:
    timeout = PDF_TIMEOUT_SECONDS if timeout is None else timeout
    # The worker runs in another directory, so it gets the resolved, authorized path the parent checked.
    path = Path(request["path"]).resolve()
    if error := attachment_error(path):
        return _failure("unavailable", error)
    request = {**request, "path": str(path)}
    try:
        size = path.stat().st_size
    except OSError as exc:
        return _failure("unavailable", f"Could not read PDF: {exc.strerror or exc}")
    if size > MAX_PDF_BYTES:
        return _failure("too_large", f"PDF is larger than {MAX_PDF_BYTES // (1024 * 1024)} MB")
    payload = json.dumps({**request, "memory_bytes": PDF_MEMORY_BYTES, "cpu_seconds": int(timeout) + 1})
    if not _WORKER_LOCK.acquire(timeout=timeout * 3):
        return _failure("unavailable", "PDF reader is busy; try again")
    try:
        process = subprocess.Popen(
            # -E: ignore PYTHON* variables; -s: no user site-packages; -B: no bytecode files.
            [sys.executable, "-E", "-s", "-B", "-m", "graph.pdf"],
            cwd=_ROOT,
            env={"PATH": os.environ.get("PATH", ""), "LANG": "C.UTF-8"},
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
        )
        try:
            stdout, _ = process.communicate(payload.encode(), timeout=timeout)
        except subprocess.TimeoutExpired:
            process.kill()
            process.communicate()
            logger.warning("PDF worker timed out on %s", path.name)
            return _failure("unavailable", f"PDF processing exceeded {timeout:g} seconds")
    except OSError as exc:
        logger.warning("Could not start the PDF worker: %s", exc)
        return _failure("unavailable", "PDF reader could not start")
    finally:
        _WORKER_LOCK.release()
    try:
        result = json.loads(stdout)
    except ValueError:
        result = None
    if not isinstance(result, dict):
        logger.warning("PDF worker stopped without a result on %s (exit %s)", path.name, process.returncode)
        return _failure("unavailable", "PDF processing stopped (resource limit or malformed file)")
    return result


# ---------------------------------------------------------------------------
# Worker process
# ---------------------------------------------------------------------------


class _PageBudgetReached(Exception):
    pass


class _LimitsUnavailable(RuntimeError):
    pass


def _limit_resources(memory_bytes: int, cpu_seconds: int) -> None:
    """Apply the address-space and CPU limits, or raise _LimitsUnavailable. Never parse without them."""
    try:
        import resource
    except ImportError:
        raise _LimitsUnavailable("resource limits are not supported on this platform") from None
    for limit, value in ((resource.RLIMIT_AS, memory_bytes), (resource.RLIMIT_CPU, cpu_seconds)):
        try:
            _, hard = resource.getrlimit(limit)
            target = value if hard == resource.RLIM_INFINITY else min(value, hard)
            resource.setrlimit(limit, (target, target))
            soft, _ = resource.getrlimit(limit)
        except (ValueError, OSError) as exc:
            raise _LimitsUnavailable(f"could not set limit {limit}: {exc}") from None
        if soft == resource.RLIM_INFINITY or soft > value:
            raise _LimitsUnavailable(f"limit {limit} is not in force")


MAX_PAGE_TREE_NODES = 4 * MAX_PDF_PAGES


def _declared_page_count(reader) -> int:
    """Read /Root/Pages/Count without walking the page tree. Used only to reject early, never trusted."""
    count = reader.trailer["/Root"]["/Pages"]["/Count"]
    count = int(count.get_object() if hasattr(count, "get_object") else count)
    if count < 0:
        raise ValueError("negative page count")
    return count


def _verified_page_count(reader) -> int:
    """Count the leaf pages by walking the page tree, with a node budget and cycle check.

    Stops early at MAX_PDF_PAGES + 1, so a tree that lies about /Count cannot make the walk unbounded.
    """
    from pypdf.generic import IndirectObject

    stack = [reader.trailer["/Root"].get_object()["/Pages"]]
    seen: set = set()
    pages = nodes = 0
    while stack:
        entry = stack.pop()
        key = (entry.idnum, entry.generation) if isinstance(entry, IndirectObject) else id(entry)
        if key in seen:
            raise ValueError("page tree has a cycle")
        seen.add(key)
        nodes += 1
        if nodes > MAX_PAGE_TREE_NODES:
            raise ValueError("page tree is too large")
        node = entry.get_object()
        if "/Kids" in node:
            stack.extend(reversed(list(node["/Kids"])))
        else:
            pages += 1
            if pages > MAX_PDF_PAGES:
                break
    return pages


def _page_text(page, limit: int) -> tuple[str, bool]:
    """Extract up to `limit` characters, stopping the extractor once the budget is spent."""
    parts: list[str] = []
    size = 0

    def visit(text, *_):
        nonlocal size
        if text:
            parts.append(text)
            size += len(text)
            if size > limit:
                raise _PageBudgetReached

    try:
        page.extract_text(visitor_text=visit)
        stopped = False
    except _PageBudgetReached:
        stopped = True
    text = " ".join("".join(parts)[: limit * 2].split())
    return text[:limit], stopped or len(text) > limit


def _extract_text(path: str, max_pages: int) -> dict:
    from pypdf import PdfReader

    reader = PdfReader(path)
    declared = _declared_page_count(reader)
    if declared > MAX_PDF_PAGES:
        return {**_failure("too_large", f"PDF has {declared} pages; the limit is {MAX_PDF_PAGES}"), "page_count": declared}
    page_count = _verified_page_count(reader)
    if page_count > MAX_PDF_PAGES:
        return {**_failure("too_large", f"PDF has more than {MAX_PDF_PAGES} pages"), "page_count": page_count}
    if len(reader.pages) != page_count:
        raise ValueError("page tree is inconsistent")
    pages, total, truncated = [], 0, False
    for index in range(min(page_count, max_pages)):
        remaining = MAX_TOTAL_CHARS - total
        if remaining <= 0:
            truncated = True
            break
        text, cut = _page_text(reader.pages[index], min(MAX_PAGE_CHARS, remaining))
        total += len(text)
        pages.append({"page": index + 1, "text": text, "truncated": cut})
        truncated = truncated or cut
    text_chars = sum(len(page["text"]) for page in pages)
    return {
        "status": "ok",
        # The page count comes from walking the tree; /Count is reported only when it disagrees.
        "page_count": page_count,
        **({"declared_page_count": declared} if declared != page_count else {}),
        "pages_read": len(pages),
        "pages": pages,
        "text_layer": text_chars >= MIN_TEXT_CHARS,
        "truncated": truncated or len(pages) < page_count,
    }


def _render(path: str, max_pages: int, wanted: list[int] | None = None) -> dict:
    import pypdfium2 as pdfium

    images, rendered = [], []
    document = pdfium.PdfDocument(path)
    try:
        page_count = len(document)
        if page_count > MAX_PDF_PAGES:
            return {**_failure("too_large", f"PDF has {page_count} pages; the limit is {MAX_PDF_PAGES}"), "page_count": page_count}
        numbers = wanted if wanted is not None else list(range(1, page_count + 1))
        for number in [number for number in numbers if 1 <= number <= page_count][:max_pages]:
            index = number - 1
            page = document[index]
            try:
                width, height = page.get_size()
                scale = min(1.5, RENDER_MAX_PIXELS / max(width, height, 1))
                bitmap = page.render(scale=scale, grayscale=True)
                try:
                    images.append(base64.b64encode(_png_from_bitmap(bitmap)).decode())
                    rendered.append(number)
                finally:
                    bitmap.close()
            finally:
                page.close()
    finally:
        document.close()
    return {"status": "ok", "page_count": page_count, "pages_rendered": len(images),
            "pages_rendered_numbers": rendered, "images": images}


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


def _serve(request: dict) -> dict:
    """Handle one worker request: apply the limits first, then parse. Fails closed without limits."""
    try:
        _limit_resources(request["memory_bytes"], request["cpu_seconds"])
    except _LimitsUnavailable:
        return _failure("unavailable", "PDF reader limits could not be applied")
    if not Path(request["path"]).is_absolute():
        return _failure("unavailable", "PDF path must be absolute")
    try:
        if request["mode"] == "text":
            result = _extract_text(request["path"], int(request["max_pages"]))
        else:
            wanted = request.get("pages")
            result = _render(request["path"], int(request["max_pages"]),
                             [int(page) for page in wanted] if wanted is not None else None)
    except MemoryError:
        result = _failure("too_large", "PDF exceeded the memory limit")
    except RecursionError:
        result = _failure("unavailable", "PDF structure is too deeply nested")
    except Exception as exc:  # any parser failure is reported, never raised into the service
        result = _failure("unavailable", f"Could not read PDF: {type(exc).__name__}")
    return result


def _worker_main() -> int:
    import logging

    request = json.loads(sys.stdin.read())
    logging.disable(logging.CRITICAL)
    result = _serve(request)
    sys.stdout.write(json.dumps(result))
    sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(_worker_main())
