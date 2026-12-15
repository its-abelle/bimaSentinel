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
    # "local" enables the documented demo officers when no officer credentials are configured.
    ENVIRONMENT: str = os.getenv("BIMA_ENV", "local").strip().lower()
    # Origins allowed to call the API with the session cookie (comma-separated).
    CORS_ORIGINS: list[str] = [
        origin.strip()
        for origin in os.getenv("BIMA_FRONTEND_ORIGIN", "http://localhost:5173").split(",")
        if origin.strip()
    ]

    # Officer sessions
    SESSION_COOKIE_NAME: str = "bima_session"
    SESSION_TTL_MINUTES: int = int(os.getenv("BIMA_SESSION_TTL_MINUTES", "480"))
    # Browsers drop Secure cookies on plain-HTTP origins other than localhost.
    # Defaults to Secure everywhere except BIMA_ENV=local.
    SESSION_COOKIE_SECURE: bool = (
        os.getenv("BIMA_COOKIE_SECURE", "").strip().lower() in ("1", "true", "yes")
        if os.getenv("BIMA_COOKIE_SECURE", "").strip()
        else os.getenv("BIMA_ENV", "local").strip().lower() != "local"
    )

    # Africa's Talking SMS
    AT_API_KEY: str = os.getenv("AT_API_KEY", "")
    AT_USERNAME: str = os.getenv("AT_USERNAME", "sandbox")


settings = Settings()


# Synthetic demo officers, used only when BIMA_ENV=local and the matching
# BIMA_OFFICER_* / BIMA_ADMIN_* variables are unset. Never use these outside a laptop demo.
DEMO_OFFICERS = (
    {"username": "demo.officer", "password": "demo-officer-pass", "display_name": "Demo Officer", "role": "officer"},
    {"username": "demo.admin", "password": "demo-admin-pass", "display_name": "Demo Admin", "role": "admin"},
)


def configured_officers() -> list[dict]:
    """Return the officers to seed: from the environment, else the local demo accounts."""
    officers = []
    for prefix, demo in (("BIMA_OFFICER", DEMO_OFFICERS[0]), ("BIMA_ADMIN", DEMO_OFFICERS[1])):
        username = os.getenv(f"{prefix}_USERNAME", "").strip()
        password = os.getenv(f"{prefix}_PASSWORD", "")
        if username and password:
            officers.append({
                "username": username,
                "password": password,
                "display_name": os.getenv(f"{prefix}_DISPLAY_NAME", "").strip() or username,
                "role": demo["role"],
            })
        elif settings.ENVIRONMENT == "local":
            officers.append(dict(demo))
    return officers
