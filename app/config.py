"""Centralized environment configuration and LLM cost calculation."""
import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent.parent / ".env")
except ImportError:
    pass


def get_database_url() -> str:
    return os.environ["DATABASE_URL"]


def get_database_name(default: str = "labelwise") -> str:
    """Resolve MongoDB database name from MONGODB_DB or the DATABASE_URL path."""
    explicit = os.getenv("MONGODB_DB", "").strip()
    if explicit:
        return explicit
    from urllib.parse import urlparse

    path = urlparse(get_database_url()).path.lstrip("/")
    return path or default


def get_llm_settings() -> dict:
    return {
        "base_url": os.getenv(
            "LLM_BASE_URL",
            "https://generativelanguage.googleapis.com/v1beta/openai/",
        ),
        "api_key": os.environ["LLM_API_KEY"],
        "model": os.environ["LLM_MODEL"],
    }


def get_review_key() -> str:
    return os.getenv("REVIEW_KEY", "")


def get_rate_limit_per_min() -> int:
    return int(os.getenv("RATE_LIMIT_PER_MIN", "10"))


def get_max_tool_loops() -> int:
    return int(os.getenv("MAX_TOOL_LOOPS", "3"))


def estimate_cost_usd(prompt_tokens: int, completion_tokens: int) -> float:
    """Estimate USD cost using configurable per-1M-token rates.

    Defaults to 0.0 (free tier). Set LLM_INPUT_COST_PER_1M and
    LLM_OUTPUT_COST_PER_1M in .env to match your provider's current pricing.
    """
    in_rate = float(os.getenv("LLM_INPUT_COST_PER_1M", "0"))
    out_rate = float(os.getenv("LLM_OUTPUT_COST_PER_1M", "0"))
    cost = (prompt_tokens * in_rate + completion_tokens * out_rate) / 1_000_000
    return round(cost, 8)
