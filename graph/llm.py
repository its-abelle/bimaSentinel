from os import getenv

from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from graph.config import cfg
from graph.logging import logger

GOOGLE_MODELS = ["gemini-3.5-flash", "gemini-2.5-flash", "gemini-2.5-flash-lite"]
GROQ_MODELS = ["llama-3.3-70b-versatile", "openai/gpt-oss-120b", "openai/gpt-oss-20b", "qwen/qwen3.6-27b", "qwen/qwen3-32b"]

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
            temperature=0
        )

    m = model or GOOGLE_MODELS[0]
    logger.info("Using Gemini LLM (%s)", m)
    return ChatGoogleGenerativeAI(
        model=m,
        google_api_key=cfg.google_api_key,
        temperature=0
    )
