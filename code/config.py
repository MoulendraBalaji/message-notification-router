"""
Configuration & Environment Secrets Manager
Reads secrets and configuration settings strictly from environment variables.

A minimal `.env` loader (no third-party dependency) sources optional secrets
like HF_TOKEN / GROQ_API_KEY from `code/.env` or `.env`. Files are gitignored
and must never be committed or submitted.
"""
import os
from typing import Optional


def _load_dotenv(paths=("code/.env", ".env")):
    for path in paths:
        if not os.path.isfile(path):
            continue
        try:
            with open(path, "r", encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line or line.startswith("#") or "=" not in line:
                        continue
                    key, _, value = line.partition("=")
                    key, value = key.strip(), value.strip().strip('"').strip("'")
                    os.environ.setdefault(key, value)
        except OSError:
            continue


_load_dotenv()

class ConfigSettings:
    """Centralized configuration manager reading from environment variables."""
    
    API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY", os.getenv("ANTHROPIC_API_KEY", None))
    ROUTER_ENV: str = os.getenv("ROUTER_ENV", "production")
    MAX_AGENT_ITERATIONS: int = int(os.getenv("MAX_AGENT_ITERATIONS", "10"))
    RETRY_ATTEMPTS: int = int(os.getenv("RETRY_ATTEMPTS", "3"))
    LOG_LEVEL: str = os.getenv("LOG_LEVEL", "INFO")

    @classmethod
    def is_api_available(cls) -> bool:
        """Returns True if a valid API key is present in environment."""
        return cls.API_KEY is not None and len(cls.API_KEY.strip()) > 0

config = ConfigSettings()
