import json
from urllib.error import HTTPError, URLError
from urllib.parse import urlencode
from urllib.request import urlopen

from app.tools.config_check_tool import check_required_env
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
    result = {
        "doi": doi,
        "is_oa": data.get("is_oa", False),
        "pdf_url": best_location.get("url_for_pdf"),
        "landing_page_url": best_location.get("url"),
    }
    return ToolResult(
        tool_name="unpaywall_tool",
        status="success",
        result=result,
        metadata={"doi": doi},
    )
