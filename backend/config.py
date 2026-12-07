"""Application configuration shared by local and deployed environments."""

import os
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env")


def _origins() -> list[str]:
    configured = os.getenv("FRONTEND_ORIGIN", "http://localhost:5173")
    origins = [
        origin.strip().rstrip("/")
        for origin in configured.split(",")
        if origin.strip()
    ]
    production_origin = "https://agri-sense-psi.vercel.app"
    if production_origin not in origins:
        origins.append(production_origin)
    return origins


FRONTEND_ORIGINS = _origins()
APP_DATA_DIR = Path(os.getenv("APP_DATA_DIR") or BASE_DIR).expanduser().resolve()


def require_environment(*names: str) -> None:
    """Stop the API from starting with missing production secrets."""
    missing = [name for name in names if not os.getenv(name)]
    if missing:
        raise RuntimeError(
            "Missing required environment variables: " + ", ".join(missing)
        )
