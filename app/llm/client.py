import json
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI

from app.config.env import load_env_file
from app.llm.usage import record_response_usage


def _normalized_base_url(raw_base_url: str) -> str:
    base_url = raw_base_url.rstrip("/")
    if "deepseek.com" in base_url and not base_url.endswith("/v1"):
        return f"{base_url}/v1"
    return base_url


def build_chat_model(
    temperature: float = 0.2,
    timeout: int = 90,
    model_name: str | None = None,
) -> ChatOpenAI:
    load_env_file()
    api_key = os.getenv("LLM_API_KEY")
    base_url = _normalized_base_url(
        os.getenv("LLM_BASE_URL", "https://api.deepseek.com/v1")
    )
    model = model_name or os.getenv("LLM_MODEL", "deepseek-chat")
    return ChatOpenAI(
        api_key=api_key,
        base_url=base_url,
        model=model,
        temperature=temperature,
        timeout=timeout,
        model_kwargs={"response_format": {"type": "json_object"}},
    )


def extract_json_object(text: str) -> dict:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = stripped.strip("`")
        if stripped.startswith("json"):
            stripped = stripped[4:].strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("LLM 未返回 JSON 对象。")
    return json.loads(stripped[start : end + 1])


def invoke_json(
    system_prompt: str,
    user_prompt: str,
    temperature: float = 0.2,
    model_name: str | None = None,
) -> dict:
    model = build_chat_model(temperature=temperature, model_name=model_name)
    response = model.invoke(
        [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt),
        ]
    )
    record_response_usage(
        response,
        model_name or os.getenv("LLM_MODEL", "deepseek-chat"),
    )
    return extract_json_object(str(response.content))
