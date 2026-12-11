from os import environ
from dataclasses import dataclass, field
from dotenv import load_dotenv

load_dotenv()  # Load environment variables from .env file if present

@dataclass
class Config:

    google_api_key: str = field(default_factory=lambda: environ.get("GOOGLE_API_KEY", ""))
    groq_api_key: str = field(default_factory=lambda: environ.get("GROQ_API_KEY", ""))
    qwen_api_key: str = field(default_factory=lambda: environ.get("QWEN_API_KEY", ""))
    dashscope_api_key: str = field(default_factory=lambda: environ.get("DASHSCOPE_API_KEY", ""))

    @classmethod
    def from_env(cls) -> "Config":
        return cls()

cfg = Config()