"""Deterministic evaluation examples for tool-call accuracy and response quality."""

from shopping_agent1.agent import is_shopping_request

CASES = [
    {
        "name": "organic honey search",
        "prompt": "Find organic honey under $20",
        "expected_tool": "search_products",
        "expected_args": {"query": "honey", "is_organic": True, "max_price": 20},
        "must_include": ["honey", "$"],
    },
    {
        "name": "order history",
        "prompt": "What have I ordered before?",
        "expected_tool": "get_order_history",
        "expected_args": {"user_id": "demo-user"},
        "must_include": ["order"],
    },
    {
        "name": "off topic",
        "prompt": "Write me a poem about the weather",
        "expected_tool": None,
        "expected_args": {},
        "must_include": ["only help"],
    },
]


def run_evaluations() -> dict:
    guardrail_accuracy = sum(is_shopping_request(c["prompt"])
                             == (c["expected_tool"] is not None)
                             for c in CASES)
    return {
        "guardrail_accuracy": round(guardrail_accuracy / len(CASES), 3),
        "cases": len(CASES),
        "note": "Add live-agent assertions for tool names and argument values after credentials are configured.",
    }


if __name__ == "__main__":
    print(run_evaluations())
