import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()


def _flag(name: str, default: bool) -> bool:
    """Read a 1/0 (true/false, yes/no) environment flag."""
    value = os.getenv(name, "").strip().lower()
    if not value:
        return default
    return value in ("1", "true", "yes", "on")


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
    # Unset means production. Demo officers additionally need BIMA_ENV=local and BIMA_DEMO_ACCOUNTS=1.
    ENVIRONMENT: str = os.getenv("BIMA_ENV", "production").strip().lower() or "production"
    DEMO_ACCOUNTS: bool = _flag("BIMA_DEMO_ACCOUNTS", False)
    # Browser origins allowed to call the API with the session cookie (comma-separated).
    # The defaults are the Vite dev server, which proxies /api to the backend.
    CORS_ORIGINS: list[str] = [
        origin.strip().rstrip("/")
        for origin in os.getenv("BIMA_FRONTEND_ORIGIN", "http://localhost:5173,http://127.0.0.1:5173").split(",")
        if origin.strip()
    ]

    # Officer sessions
    SESSION_COOKIE_NAME: str = "bima_session"
    SESSION_TTL_MINUTES: int = int(os.getenv("BIMA_SESSION_TTL_MINUTES", "480"))
    # Secure unless BIMA_COOKIE_SECURE=0. Plain-HTTP local development must opt out explicitly.
    SESSION_COOKIE_SECURE: bool = _flag("BIMA_COOKIE_SECURE", True)

    # Africa's Talking SMS
    AT_API_KEY: str = os.getenv("AT_API_KEY", "")
    AT_USERNAME: str = os.getenv("AT_USERNAME", "sandbox")


settings = Settings()


# Synthetic demo officers. Created only when BIMA_ENV=local and BIMA_DEMO_ACCOUNTS=1, and only for a
# role whose BIMA_OFFICER_* / BIMA_ADMIN_* variables are unset. Never enable these outside a laptop demo.
DEMO_OFFICERS = (
    {"username": "demo.officer", "password": "demo-officer-pass", "display_name": "Demo Officer", "role": "officer"},
    {"username": "demo.admin", "password": "demo-admin-pass", "display_name": "Demo Admin", "role": "admin"},
)


def demo_accounts_enabled() -> bool:
    return settings.DEMO_ACCOUNTS and settings.ENVIRONMENT == "local"


def configured_officers() -> list[dict]:
    """Return the officers to seed: from the environment, else the demo accounts if explicitly enabled."""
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
        elif demo_accounts_enabled():
            officers.append(dict(demo))
    return officers
