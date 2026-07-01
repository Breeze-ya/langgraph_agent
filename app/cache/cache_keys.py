import hashlib
import json
from pathlib import Path


def stable_hash(data) -> str:
    serialized = json.dumps(
        data,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        default=str,
    )
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def search_cache_key(source: str, query: str, max_results: int = 10) -> str:
    payload = {"query": " ".join(query.split()), "max_results": max_results}
    return f"search:{source.lower()}:{stable_hash(payload)}"


def unpaywall_cache_key(doi: str) -> str:
    return f"unpaywall:{doi.lower().strip()}"


def pdf_cache_key(paper_id: str, url: str = "") -> str:
    return f"pdf:{stable_hash({'paper_id': paper_id, 'url': url})}"


def parsed_text_cache_key(paper_id: str, source_fingerprint: str = "") -> str:
    return f"parsed_text:{stable_hash({'paper_id': paper_id, 'source': source_fingerprint})}"


def pdf_source_fingerprint(path: str | Path) -> str:
    file_path = Path(path)
    if not file_path.exists():
        return str(file_path)
    stat = file_path.stat()
    return f"{file_path.resolve()}:{stat.st_size}:{stat.st_mtime_ns}"


def embedding_cache_key(text: str, model_name: str) -> str:
    return f"embedding:{model_name}:{stable_hash(text)}"


def rerank_cache_key(query: str, candidates: list[dict], model_name: str) -> str:
    candidate_ids = [
        candidate.get("paper_id") or candidate.get("doi") or candidate.get("title")
        for candidate in candidates
    ]
    return f"rerank:{model_name}:{stable_hash({'query': query, 'candidates': candidate_ids})}"


def structured_summary_cache_key(paper_id: str, model_name: str) -> str:
    return f"summary:{model_name}:{paper_id}"
