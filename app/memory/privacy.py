import re
from typing import Any


PRIVATE_PATH_PATTERN = re.compile(
    r"(?:[A-Za-z]:[\\/]|/(?:home|Users|private|tmp)/)[^\s；，。]+",
    flags=re.IGNORECASE,
)
SENSITIVE_KEYS = {
    "api_key",
    "access_token",
    "llm_api_key",
    "openalex_api_key",
    "unpaywall_email",
    "local_pdf_path",
    "path",
    "pdf_path",
}


def sanitize_memory_value(value: Any) -> Any:
    if isinstance(value, dict):
        return {
            key: sanitize_memory_value(item)
            for key, item in value.items()
            if str(key).lower() not in SENSITIVE_KEYS
        }
    if isinstance(value, list):
        return [sanitize_memory_value(item) for item in value]
    if isinstance(value, str):
        return clean_memory_text(value)
    return value


def clean_memory_text(value: Any) -> str:
    return PRIVATE_PATH_PATTERN.sub("[PATH_REMOVED]", str(value or "")).strip()


def unique_clean_strings(values: list[Any]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for value in values:
        item = clean_memory_text(value)
        key = item.lower()
        if item and key not in seen:
            cleaned.append(item)
            seen.add(key)
    return cleaned
