"""Settings, read from environment variables (and a local .env file)."""
from __future__ import annotations

import os
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _f(name: str, default: float) -> float:
    return float(os.getenv(name, default))


def _i(name: str, default: int) -> int:
    return int(os.getenv(name, default))


@dataclass(frozen=True)
class Settings:
    # paths
    urls_file: Path = ROOT / "urls.txt"
    data_dir: Path = ROOT / "data"
    # scraping
    user_agent: str = "AppMixoDocsQA/1.0 (+interview assessment project)"
    request_delay: float = 1.0
    request_timeout: float = 20.0
    max_retries: int = 3
    # indexing
    collection: str = "k8s_docs"
    embed_model: str = "BAAI/bge-small-en-v1.5"
    chunk_max_chars: int = 1400
    # retrieval / answering
    top_k: int = 5
    min_similarity: float = 0.50
    # llm
    llm_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    llm_api_key: str = ""
    llm_model: str = "gemini-3.6-flash"
    llm_timeout: float = 30.0

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def pages_dir(self) -> Path:
        return self.data_dir / "pages"

    @property
    def chroma_dir(self) -> Path:
        return self.data_dir / "chroma"

    @property
    def index_marker(self) -> Path:
        return self.data_dir / "index_version.txt"

    @property
    def report_file(self) -> Path:
        return self.data_dir / "scrape_report.json"

    @classmethod
    def from_env(cls) -> "Settings":
        d = cls()
        return cls(
            urls_file=Path(os.getenv("URLS_FILE", d.urls_file)),
            data_dir=Path(os.getenv("DATA_DIR", d.data_dir)),
            user_agent=os.getenv("USER_AGENT", d.user_agent),
            request_delay=_f("REQUEST_DELAY", d.request_delay),
            request_timeout=_f("REQUEST_TIMEOUT", d.request_timeout),
            max_retries=_i("MAX_RETRIES", d.max_retries),
            collection=os.getenv("COLLECTION", d.collection),
            embed_model=os.getenv("EMBED_MODEL", d.embed_model),
            chunk_max_chars=_i("CHUNK_MAX_CHARS", d.chunk_max_chars),
            top_k=_i("TOP_K", d.top_k),
            min_similarity=_f("MIN_SIMILARITY", d.min_similarity),
            llm_base_url=os.getenv("LLM_BASE_URL", d.llm_base_url),
            llm_api_key=os.getenv("LLM_API_KEY") or os.getenv("GEMINI_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", d.llm_model),
            llm_timeout=_f("LLM_TIMEOUT", d.llm_timeout),
        )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings.from_env()
