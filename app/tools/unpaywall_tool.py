import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

import httpx

from app.tools.config_check_tool import check_required_env
from app.tools.oa_pdf_candidates import unpaywall_pdf_candidates
from app.tools.schemas import ToolResult


UNPAYWALL_API_URL = "https://api.unpaywall.org/v2"


def find_unpaywall_fulltext(doi: str) -> ToolResult:
    config = check_required_env(["UNPAYWALL_EMAIL"], "unpaywall_tool")
    if config.status == "failed":
        return config

    from os import getenv

    params = urlencode({"email": getenv("UNPAYWALL_EMAIL")})
    url = f"{UNPAYWALL_API_URL}/{doi}?{params}"

    try:
        with urlopen(url, timeout=20) as response:
            data = json.loads(response.read().decode("utf-8"))
    except HTTPError as exc:
        return ToolResult(
            tool_name="unpaywall_tool",
            status="failed",
            result={},
            error=f"Unpaywall HTTP 请求失败：{exc.code}",
            metadata={"error_type": "http_error", "doi": doi},
        )
    except (URLError, json.JSONDecodeError) as exc:
        return ToolResult(
            tool_name="unpaywall_tool",
            status="failed",
            result={},
            error=f"Unpaywall 请求失败：{exc}",
            metadata={"error_type": "network_error", "doi": doi},
        )

    best_location = data.get("best_oa_location") or {}
    pdf_urls = unpaywall_pdf_candidates(data)
    result = {
        "doi": doi,
        "is_oa": data.get("is_oa", False),
        "pdf_url": pdf_urls[0] if pdf_urls else None,
        "pdf_urls": pdf_urls,
        "landing_page_url": best_location.get("url_for_landing_page")
        or best_location.get("url"),
    }
    return ToolResult(
        tool_name="unpaywall_tool",
        status="success",
        result=result,
        metadata={"doi": doi},
    )


async def find_unpaywall_fulltext_async(
    doi: str,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    config = check_required_env(["UNPAYWALL_EMAIL"], "unpaywall_tool")
    if config.status == "failed":
        return config

    from os import getenv

    owns_client = client is None
    active_client = client or httpx.AsyncClient(
        timeout=httpx.Timeout(20),
        follow_redirects=True,
        headers={"User-Agent": "langgraph-paper-survey-agent/0.1"},
    )
    try:
        response = await active_client.get(
            f"{UNPAYWALL_API_URL}/{doi}",
            params={"email": getenv("UNPAYWALL_EMAIL")},
        )
        response.raise_for_status()
        data = response.json()
    except httpx.HTTPStatusError as exc:
        return ToolResult(
            tool_name="unpaywall_tool",
            status="failed",
            result={},
            error=f"Unpaywall 异步 HTTP 请求失败：{exc.response.status_code}",
            metadata={
                "error_type": "http_error",
                "doi": doi,
                "transport": "httpx_async",
            },
        )
    except (httpx.HTTPError, ValueError) as exc:
        return ToolResult(
            tool_name="unpaywall_tool",
            status="failed",
            result={},
            error=f"Unpaywall 异步请求失败：{exc}",
            metadata={
                "error_type": "network_error",
                "doi": doi,
                "transport": "httpx_async",
            },
        )
    finally:
        if owns_client:
            await active_client.aclose()

    best_location = data.get("best_oa_location") or {}
    pdf_urls = unpaywall_pdf_candidates(data)
    result = {
        "doi": doi,
        "is_oa": data.get("is_oa", False),
        "pdf_url": pdf_urls[0] if pdf_urls else None,
        "pdf_urls": pdf_urls,
        "landing_page_url": best_location.get("url_for_landing_page")
        or best_location.get("url"),
    }
    return ToolResult(
        tool_name="unpaywall_tool",
        status="success",
        result=result,
        metadata={"doi": doi, "transport": "httpx_async"},
    )


def check_unpaywall_access(doi: str) -> ToolResult:
    return _access_only_result(find_unpaywall_fulltext(doi))


async def check_unpaywall_access_async(
    doi: str,
    client: httpx.AsyncClient | None = None,
) -> ToolResult:
    result = await find_unpaywall_fulltext_async(doi, client=client)
    return _access_only_result(result)


def _access_only_result(result: ToolResult) -> ToolResult:
    payload = result.result if isinstance(result.result, dict) else {}
    return result.model_copy(
        update={
            "tool_name": "unpaywall_access_tool",
            "result": {
                "doi": payload.get("doi"),
                "is_oa": bool(payload.get("is_oa", False)),
                "landing_page_url": payload.get("landing_page_url"),
            }
            if result.status == "success"
            else {},
            "metadata": {**result.metadata, "role": "access_check"},
        }
    )
