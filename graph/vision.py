"""Vision utilities for analyzing images using Groq Qwen vision model."""

import base64
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_groq import ChatGroq

from graph.config import cfg
from graph.investigation_limits import (
    MODEL_TIMEOUT_SECONDS,
    InvestigationCancelled,
    InvestigationLimitReached,
    active_budget,
    reserve_model_attempt,
)
from graph.logging import logger

VISION_MODEL = "qwen/qwen3.6-27b"


def analyze_image(image_path: str, prompt: str) -> str:
    """Send an image to Groq Qwen vision and return the analysis text.

    Args:
        image_path: Absolute or relative path to the image file.
        prompt: Text prompt describing what to analyze in the image.

    Returns:
        The model's response text, or an error message string.
    """
    path = Path(image_path)
    budget = active_budget.get()
    if budget is not None and path.resolve() not in budget.allowed_image_paths:
        return "Error: Image is outside the claim's registered attachments."
    if not path.exists():
        return f"Error: Image not found at {image_path}"

    try:
        raw = path.read_bytes()
        b64 = base64.b64encode(raw).decode("utf-8")

        # Infer MIME type from extension
        ext = path.suffix.lower()
        mime = {"jpg": "image/jpeg", "jpeg": "image/jpeg", "png": "image/png",
                "gif": "image/gif", "webp": "image/webp"}.get(ext, "image/jpeg")

        llm = ChatGroq(
            model=VISION_MODEL,
            groq_api_key=cfg.groq_api_key,
            temperature=0.1,
            timeout=MODEL_TIMEOUT_SECONDS,
            max_retries=0,
        )

        msg = HumanMessage(
            content=[
                {"type": "text", "text": prompt},
                {"type": "image_url", "image_url": {"url": f"data:{mime};base64,{b64}"}},
            ]
        )

        reserve_model_attempt()
        response = llm.invoke([msg])
        return response.content or ""

    except (InvestigationLimitReached, InvestigationCancelled):
        raise
    except Exception as e:
        logger.error("Vision analysis failed for %s: %s", image_path, e)
        return f"Error analyzing image: {e}"
