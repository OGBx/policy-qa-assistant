"""Runtime configuration, read from environment variables (and an optional .env file)."""

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


@dataclass(frozen=True)
class Settings:
    policies_dir: Path = Path(os.getenv("POLICIES_DIR", ROOT / "policies"))
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))

    # LLM: any OpenAI-compatible chat completions endpoint. Default is Groq.
    llm_api_key: str = os.getenv("LLM_API_KEY") or os.getenv("GROQ_API_KEY", "")
    llm_base_url: str = os.getenv("LLM_BASE_URL", "https://api.groq.com/openai/v1")
    llm_model: str = os.getenv("LLM_MODEL", "openai/gpt-oss-120b")
    llm_timeout_s: float = float(os.getenv("LLM_TIMEOUT_S", "12"))

    # Retrieval
    embedding_model: str = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
    embedding_cache: str = os.getenv("EMBEDDING_CACHE", str(ROOT / ".cache" / "fastembed"))
    top_k: int = int(os.getenv("TOP_K", "6"))


settings = Settings()
