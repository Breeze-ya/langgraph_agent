from app.llm.usage import record_response_usage, summarize_usage
from app.observability.node_timing import execute_node_with_timing


class FakeResponse:
    usage_metadata = {
        "input_tokens": 1000,
        "output_tokens": 500,
        "total_tokens": 1500,
    }
    response_metadata = {"model_name": "test-model"}


def test_node_execution_collects_llm_usage_and_cost(monkeypatch):
    monkeypatch.setenv("LLM_INPUT_PRICE_PER_1M", "2")
    monkeypatch.setenv("LLM_OUTPUT_PRICE_PER_1M", "4")
    monkeypatch.setenv("LLM_COST_CURRENCY", "CNY")

    def node(state):
        record_response_usage(FakeResponse(), "fallback-model")
        return {"current_step": "done", "next_node": "end"}

    result = execute_node_with_timing(
        "writer_agent",
        node,
        {"run_id": "usage-run"},
    )

    assert len(result["llm_usage"]) == 1
    event = result["llm_usage"][0]
    assert event["node"] == "writer_agent"
    assert event["model"] == "test-model"
    assert event["total_tokens"] == 1500
    assert event["estimated_cost"] == 0.004


def test_usage_summary_groups_calls_by_node():
    summary = summarize_usage(
        [
            {
                "node": "writer_agent",
                "input_tokens": 10,
                "output_tokens": 5,
                "total_tokens": 15,
                "estimated_cost": 0.1,
                "currency": "CNY",
            },
            {
                "node": "writer_agent",
                "input_tokens": 20,
                "output_tokens": 10,
                "total_tokens": 30,
                "estimated_cost": 0.2,
                "currency": "CNY",
            },
        ]
    )

    assert summary["calls"] == 2
    assert summary["total_tokens"] == 45
    assert summary["estimated_cost"] == 0.3
    assert summary["by_node"][0]["calls"] == 2
