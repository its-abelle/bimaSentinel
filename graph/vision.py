"""Vision utilities for analyzing images and scanned PDFs using the Groq Qwen vision model."""

import base64
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from graph.config import cfg
from graph.investigation_limits import (
    MODEL_TIMEOUT_SECONDS,
    InvestigationCancelled,
    InvestigationLimitReached,
    attachment_error,
    reserve_model_attempt,
)
from graph.logging import logger
from graph.pdf import MAX_VISION_PAGES, PdfUnavailable, is_pdf, render_pdf_pages

VISION_MODEL = "qwen/qwen3.6-27b"


def _attachment_images(path: Path, pages: list[int] | None = None) -> list[tuple[str, bytes]]:
    if is_pdf(path):
        return [("image/png", page) for page in render_pdf_pages(path, MAX_VISION_PAGES, pages)]
    mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
            "gif": "image/gif", "webp": "image/webp"}.get(path.suffix.lower().lstrip("."), "image/jpeg")
    return [(mime, path.read_bytes())]


def analyze_image(image_path: str, prompt: str, pages: list[int] | None = None) -> str:
    """Send an image, or the first pages of a scanned PDF, to Groq vision.

    Args:
        image_path: Absolute or relative path to a registered image or PDF attachment.
        prompt: Text prompt describing what to analyze in the image.
        pages: For a PDF, the page numbers to render (default: the first pages).

    Returns:
        The model's response text, or an error message string.
    """
    path = Path(image_path)
    if error := attachment_error(path):
        return f"Error: {error}"

    try:
        images = _attachment_images(path, pages)
        if not images:
            return f"Error: No pages to analyze in {image_path}"

        llm = ChatGroq(
            model=VISION_MODEL,
            groq_api_key=cfg.groq_api_key,
            temperature=0.1,
            timeout=MODEL_TIMEOUT_SECONDS,
            max_retries=0,
        )

        if pages is not None:
            numbers = ", ".join(str(page) for page in pages[:len(images)])
            prompt = f"{prompt}\nThe images are pages {numbers} of one document, in that order. Cite page numbers."
        elif len(images) > 1:
            prompt = f"{prompt}\nThe images are pages 1 to {len(images)} of one document, in order. Cite page numbers."
        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                *(
                    {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{base64.b64encode(raw).decode('utf-8')}"}}
                    for mime, raw in images
                ),
            ]
        )

        reserve_model_attempt()
        response = llm.invoke([msg])
        return response.content or ""

    except (InvestigationLimitReached, InvestigationCancelled):
        raise
    except PdfUnavailable as e:
        return f"Error: PDF {e.result.get('status', 'unavailable')}: {e}"
    except Exception as e:
        logger.error("Vision analysis failed for %s: %s", image_path, e)
        return f"Error analyzing image: {e}"
