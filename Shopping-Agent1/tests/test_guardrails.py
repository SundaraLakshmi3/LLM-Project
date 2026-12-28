import json

from shopping_agent1.agent import (
    calculate_output_tokens_per_second,
    content_to_text,
    estimate_cost_usd,
    is_order_cancellation,
    is_order_confirmation,
    is_shopping_request,
    ObservabilityCallback,
)


def test_shopping_request_allowed():
    assert is_shopping_request("Find organic honey under $20")


def test_off_topic_request_rejected():
    assert not is_shopping_request("Write a poem about the weather")


def test_oversized_request_rejected():
    assert not is_shopping_request("buy " + "x" * 1001)


def test_content_blocks_render_only_their_text():
    content = [
        {"type": "text", "text": "1. Tea — $8.99", "extras": {"signature": "hidden"}},
        {"type": "text", "text": "2. Honey — $12.99"},
    ]

    assert content_to_text(content) == "1. Tea — $8.99\n2. Honey — $12.99"


def test_chat_order_confirmation_requires_a_clear_reply():
    assert is_order_confirmation("Yes!")
    assert is_order_confirmation("go ahead")
    assert not is_order_confirmation("yesterday")
    assert is_order_cancellation("No")
    assert is_order_cancellation("cancel!")


def test_observability_captures_tool_name_and_latency():
    metrics = ObservabilityCallback()
    metrics.on_tool_start({"name": "search_products"}, "query", run_id="tool-run")
    metrics.on_tool_end("[]", run_id="tool-run")

    assert metrics.tool_timings[0]["tool"] == "search_products"
    assert metrics.tool_timings[0]["status"] == "ok"
    assert metrics.tool_timings[0]["latency_ms"] >= 0


def test_model_failure_closes_latency_and_records_safe_error_type():
    metrics = ObservabilityCallback()
    metrics.on_chat_model_start({}, [], run_id="model-run")
    metrics.on_llm_error(RuntimeError("private provider detail"), run_id="model-run")

    assert metrics.model_error == "RuntimeError"
    assert metrics.model_latency_ms >= 0
    assert "private" not in metrics.model_error


def test_output_throughput_is_end_to_end():
    assert calculate_output_tokens_per_second(60, 3000) == 20
    assert calculate_output_tokens_per_second(60, 0) is None


def test_cost_estimate_requires_configured_rates(monkeypatch):
    monkeypatch.setenv("GOOGLE_INPUT_COST_PER_MILLION", "2")
    monkeypatch.setenv("GOOGLE_OUTPUT_COST_PER_MILLION", "8")

    assert estimate_cost_usd(1_000_000, 500_000) == 6.0
