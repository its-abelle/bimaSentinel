from itertools import islice
from os import getenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_qwq import ChatQwen
from graph.config import cfg
from graph.investigation_limits import (
    MODEL_TIMEOUT_SECONDS,
    InvestigationCancelled,
    InvestigationLimitReached,
    active_budget,
    reserve_model_attempt,
)
from graph.logging import logger

GOOGLE_MODELS = ["gemini-3.5-flash", "gemini-2.5-flash"]
GROQ_MODELS = ["llama-3.3-70b-versatile"]
QWEN_MODELS: list[str] = []

def model_fallbacks(default_provider: str):
    preferred_provider = getenv("BIMA_LLM_PREFERRED_PROVIDER", "")
    first_provider = preferred_provider if preferred_provider in ("gemini", "groq") else default_provider
    second_provider = "gemini" if first_provider == "groq" else "groq"
    groq_models = [model.strip() for model in getenv("BIMA_GROQ_MODELS", "").split(",") if model.strip()]
    models = {"gemini": GOOGLE_MODELS, "groq": groq_models or GROQ_MODELS}
    return ((first_provider, models[first_provider]), (second_provider, models[second_provider]))


def llm(provider: str = "gemini", model: str | None = None):
    if provider == "groq":
        m = model or GROQ_MODELS[0]
        logger.info("Using Groq LLM (%s)", m)
        return ChatGroq(
            model=m,
            groq_api_key=cfg.groq_api_key,
            temperature=0,
            timeout=MODEL_TIMEOUT_SECONDS,
            max_retries=0,
        )

    m = model or GOOGLE_MODELS[0]
    logger.info("Using Gemini LLM (%s)", m)
    return ChatGoogleGenerativeAI(
        model=m,
        google_api_key=cfg.google_api_key,
        temperature=0,
        timeout=MODEL_TIMEOUT_SECONDS,
        # Google counts the initial attempt in this setting.
        max_retries=1,
    )


def invoke_with_fallback(messages, *, default_provider: str, tools=None):
    candidates = ((provider, model) for provider, models in model_fallbacks(default_provider) for model in models)
    for provider, model in islice(candidates, 3):
        try:
            client = llm(provider, model=model)
            runnable = client.bind_tools(tools) if tools is not None else client
            reserve_model_attempt()
            response = runnable.invoke(messages)
            if response and (response.content or getattr(response, "tool_calls", None)):
                return response
        except (InvestigationLimitReached, InvestigationCancelled):
            raise
        except Exception as exc:
            logger.warning("Model %s/%s failed: %s", provider, model, exc)
    if tools is not None and active_budget.get() is not None:
        raise InvestigationLimitReached("The model providers returned no usable response within the retry limit.")
    return None


def summarize_with_fallback(messages) -> str:
    if active_budget.get() is not None:
        # Live claim results already carry structured findings and evidence.
        return ""
    response = invoke_with_fallback(messages, default_provider="groq")
    return response.text if response is not None else ""
