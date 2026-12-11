import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


class Settings:
    DATABASE_URL: str = os.getenv(
        "DATABASE_URL",
        "sqlite+aiosqlite:///./bimasential.db",
    )
    UPLOAD_DIR: Path = Path(os.getenv("UPLOAD_DIR", "./uploads"))
    ALLOWED_EXTENSIONS: set[str] = {"jpg", "jpeg", "png", "gif", "pdf"}
    MAX_UPLOAD_SIZE: int = 10 * 1024 * 1024  # 10 MB
    MAX_RECURSION_LIMIT: int = 100
    INVESTIGATION_TIMEOUT_SECONDS: int = 300
    CORS_ORIGINS: list[str] = ["*"]

    # Africa's Talking SMS
    AT_API_KEY: str = os.getenv("AT_API_KEY", "")
    AT_USERNAME: str = os.getenv("AT_USERNAME", "sandbox")


settings = Settings()
