import os
from contextvars import ContextVar, Token
from datetime import datetime
from typing import Any
from uuid import uuid4


_USAGE_EVENTS: ContextVar[list[dict] | None] = ContextVar(
    "llm_usage_events",
    default=None,
)
_USAGE_CONTEXT: ContextVar[dict[str, str]] = ContextVar(
    "llm_usage_context",
    default={},
)


def start_usage_capture(node: str, run_id: str) -> tuple[Token, Token]:
    events_token = _USAGE_EVENTS.set([])
    context_token = _USAGE_CONTEXT.set({"node": node, "run_id": run_id})
    return events_token, context_token


def finish_usage_capture(tokens: tuple[Token, Token]) -> list[dict]:
    events = list(_USAGE_EVENTS.get() or [])
    _USAGE_EVENTS.reset(tokens[0])
    _USAGE_CONTEXT.reset(tokens[1])
    return events


def current_usage_events() -> list[dict]:
    return list(_USAGE_EVENTS.get() or [])


def usage_capture_active() -> bool:
    return _USAGE_EVENTS.get() is not None


def record_response_usage(response: Any, model: str) -> None:
    events = _USAGE_EVENTS.get()
    if events is None:
        return
    usage = _extract_usage(response)
    context = _USAGE_CONTEXT.get()
    input_tokens = usage["input_tokens"]
    output_tokens = usage["output_tokens"]
    input_price = _price("LLM_INPUT_PRICE_PER_1M")
    output_price = _price("LLM_OUTPUT_PRICE_PER_1M")
    estimated_cost = (
        input_tokens / 1_000_000 * input_price
        + output_tokens / 1_000_000 * output_price
    )
    events.append(
        {
            "call_id": str(uuid4()),
            "run_id": context.get("run_id", ""),
            "node": context.get("node", "unknown"),
            "model": usage.get("model") or model,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
            "total_tokens": usage["total_tokens"],
            "estimated_cost": round(estimated_cost, 8),
            "currency": os.getenv("LLM_COST_CURRENCY", "CNY"),
            "input_price_per_1m": input_price,
            "output_price_per_1m": output_price,
            "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        }
    )


def summarize_usage(events: list[dict] | None) -> dict:
    records = [item for item in (events or []) if isinstance(item, dict)]
    by_node: dict[str, dict] = {}
    for item in records:
        node = str(item.get("node") or "unknown")
        summary = by_node.setdefault(
            node,
            {"node": node, "calls": 0, "input_tokens": 0, "output_tokens": 0,
             "total_tokens": 0, "estimated_cost": 0.0},
        )
        summary["calls"] += 1
        for key in ("input_tokens", "output_tokens", "total_tokens"):
            summary[key] += _int(item.get(key))
        summary["estimated_cost"] += _float(item.get("estimated_cost"))
    rows = list(by_node.values())
    for row in rows:
        row["estimated_cost"] = round(row["estimated_cost"], 8)
    rows.sort(key=lambda item: item["total_tokens"], reverse=True)
    return {
        "calls": len(records),
        "input_tokens": sum(_int(item.get("input_tokens")) for item in records),
        "output_tokens": sum(_int(item.get("output_tokens")) for item in records),
        "total_tokens": sum(_int(item.get("total_tokens")) for item in records),
        "estimated_cost": round(
            sum(_float(item.get("estimated_cost")) for item in records),
            8,
        ),
        "currency": next(
            (str(item.get("currency")) for item in records if item.get("currency")),
            os.getenv("LLM_COST_CURRENCY", "CNY"),
        ),
        "by_node": rows,
    }


def _extract_usage(response: Any) -> dict:
    usage = getattr(response, "usage_metadata", None) or {}
    metadata = getattr(response, "response_metadata", None) or {}
    token_usage = metadata.get("token_usage") or metadata.get("usage") or {}
    input_tokens = _int(
        usage.get("input_tokens")
        or token_usage.get("prompt_tokens")
        or token_usage.get("input_tokens")
    )
    output_tokens = _int(
        usage.get("output_tokens")
        or token_usage.get("completion_tokens")
        or token_usage.get("output_tokens")
    )
    total_tokens = _int(
        usage.get("total_tokens")
        or token_usage.get("total_tokens")
        or input_tokens + output_tokens
    )
    return {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total_tokens,
        "model": metadata.get("model_name") or metadata.get("model"),
    }


def _price(name: str) -> float:
    return _float(os.getenv(name, "0"))


def _int(value: object) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _float(value: object) -> float:
    try:
        return float(value or 0)
    except (TypeError, ValueError):
        return 0.0
