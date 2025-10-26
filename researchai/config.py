import os
from dotenv import load_dotenv

from . import APP_NAME, DEFAULT_MODEL, FALLBACK_MODEL, DEFAULT_GENERATION_CONFIG

_env_loaded = False

def load_env_once():
    global _env_loaded
    if not _env_loaded:
        load_dotenv()
        _env_loaded = True


def get_api_key(provided: str | None = None) -> str:
    load_env_once()
    key = (provided or os.getenv("API_KEY", "")).strip()
    if not key:
        raise ValueError("API_KEY is not set. Provide it in the sidebar, .env, or env var.")
    return key


def get_omnidirection_key(provided: str | None = None) -> str:
    """Read OMNIDIRECTION_API_KEY from environment/.env (or provided override)."""
    load_env_once()
    key = (provided or os.getenv("OMNIDIRECTION_API_KEY", "")).strip()
    if not key:
        raise ValueError("OMNIDIRECTION_API_KEY is not set. Provide it in .env or env var.")
    return key

__all__ = [
    "APP_NAME",
    "DEFAULT_MODEL",
    "FALLBACK_MODEL",
    "DEFAULT_GENERATION_CONFIG",
    "get_api_key",
    "get_omnidirection_key",
    "load_env_once",
]
