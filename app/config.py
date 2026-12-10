"""Loads project settings from the .env file.

Run `python -m app.config` to check that your setup is correct.
"""

import os
import platform
import re
import sys
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ENV_FILE = PROJECT_ROOT / ".env"
DOCS_DIR = PROJECT_ROOT / "data" / "docs"
ORDERS_FILE = PROJECT_ROOT / "data" / "orders.json"
CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma"
TICKETS_DB = PROJECT_ROOT / "storage" / "tickets.db"
WEB_DIR = PROJECT_ROOT / "web"
DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_ALLOWED_ORIGINS = "https://qamru.com,https://www.qamru.com"

# Real environment variables win over values in .env (useful on Render later).
load_dotenv(ENV_FILE)


@dataclass(frozen=True)
class Settings:
    anthropic_api_key: str
    anthropic_model: str
    support_whatsapp: str
    allowed_origins: tuple[str, ...]  # websites allowed to call the API from a browser


def get_settings() -> Settings:
    origins = os.getenv("ALLOWED_ORIGINS", "").strip() or DEFAULT_ALLOWED_ORIGINS
    return Settings(
        anthropic_api_key=os.getenv("ANTHROPIC_API_KEY", "").strip(),
        anthropic_model=os.getenv("ANTHROPIC_MODEL", "").strip() or DEFAULT_MODEL,
        support_whatsapp=os.getenv("SUPPORT_WHATSAPP", "").strip(),
        allowed_origins=tuple(origin.strip() for origin in origins.split(",") if origin.strip()),
    )


def find_setup_problems(settings: Settings) -> list[str]:
    """Return a list of setup problems. An empty list means everything is fine."""
    problems = []
    if sys.version_info < (3, 11):
        problems.append(f"Python 3.11+ is required, but this is Python {platform.python_version()}.")
    if not ENV_FILE.exists():
        problems.append("No .env file found. Copy .env.example to .env and fill it in.")
    if not settings.anthropic_api_key:
        problems.append("ANTHROPIC_API_KEY is empty in .env.")
    elif not settings.anthropic_api_key.startswith("sk-ant-"):
        problems.append("ANTHROPIC_API_KEY does not look like an Anthropic key (it should start with 'sk-ant-').")
    if not re.fullmatch(r"\d{10,15}", settings.support_whatsapp):
        problems.append(
            "SUPPORT_WHATSAPP must be digits only in international format, "
            "e.g. 92XXXXXXXXXX (no '+', spaces or dashes)."
        )
    return problems


def main() -> None:
    settings = get_settings()
    print(f"Python version : {platform.python_version()}")
    print(f"Claude model   : {settings.anthropic_model}")
    # Never print the key itself, only whether it exists.
    print(f"API key        : {'found' if settings.anthropic_api_key else 'missing'}")
    print(f"WhatsApp number: {'found' if settings.support_whatsapp else 'missing'}")

    problems = find_setup_problems(settings)
    if problems:
        print("\nSetup problems:")
        for problem in problems:
            print(f"  - {problem}")
        sys.exit(1)
    print("\nSetup looks good!")


if __name__ == "__main__":
    main()
