import hashlib
import json
from pathlib import Path
from time import time


ARXIV_CACHE_DIR = Path("data") / "metadata" / "arxiv_search_cache"
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60
CACHE_SCHEMA_VERSION = 2


def load_cached_results(
    search_query: str,
    max_results: int,
    ttl_seconds: int = DEFAULT_CACHE_TTL_SECONDS,
) -> list[dict] | None:
    cache_path = _cache_path(search_query, max_results)
    if not cache_path.exists() or time() - cache_path.stat().st_mtime > ttl_seconds:
        return None

    try:
        payload = json.loads(cache_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return payload if isinstance(payload, list) else None


def save_cached_results(
    search_query: str,
    max_results: int,
    papers: list[dict],
) -> None:
    try:
        ARXIV_CACHE_DIR.mkdir(parents=True, exist_ok=True)
        cache_path = _cache_path(search_query, max_results)
        temporary_path = cache_path.with_suffix(".tmp")
        temporary_path.write_text(
            json.dumps(papers, ensure_ascii=False),
            encoding="utf-8",
        )
        temporary_path.replace(cache_path)
    except OSError:
        # 缓存不可写不应影响真实检索结果。
        return


def _cache_path(search_query: str, max_results: int) -> Path:
    raw_key = f"v{CACHE_SCHEMA_VERSION}\n{search_query}\n{max_results}".encode("utf-8")
    digest = hashlib.sha256(raw_key).hexdigest()
    return ARXIV_CACHE_DIR / f"{digest}.json"
