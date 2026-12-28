import os
import re
import sqlite3
import json
import time
from collections import Counter
from typing import Any, Optional, TypedDict

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler
from langchain.tools import tool
from langchain_google_genai import ChatGoogleGenerativeAI

from .database import connect

load_dotenv()

SHOPPING_TERMS = (
    "buy", "purchase", "order", "shop", "find", "search", "honey", "oil",
    "almonds", "tea", "organic", "product", "price", "rating", "history",
    "previous", "preference", "prefer", "recommend",
)
CONFIRMATION_WORDS = {"yes", "confirm", "place it", "buy it", "order it", "go ahead", "place order"}
CANCELLATION_WORDS = {"no", "cancel", "never mind", "nevermind", "stop"}


class ShoppingProfile(TypedDict):
    order_count: int
    preferred_categories: list[str]
    organic_share: float | None
    organic_tendency: str
    typical_price: float | None


class ObservabilityCallback(BaseCallbackHandler):
    """Capture timing and usage metadata emitted by LangChain callbacks."""

    def __init__(self) -> None:
        self.tool_starts: dict[str, tuple[str, float]] = {}
        self.tool_timings: list[dict[str, Any]] = []
        self.model_starts: dict[str, float] = {}
        self.model_latency_ms = 0.0
        self.input_tokens = 0
        self.output_tokens = 0
        self.model_error: str | None = None

    def on_tool_start(
        self, serialized: dict[str, Any], input_str: str, *, run_id: Any, **kwargs: Any
    ) -> None:
        self.tool_starts[str(run_id)] = (
            str(serialized.get("name", "tool")), time.perf_counter()
        )

    def on_tool_end(self, output: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._finish_tool(str(run_id), "ok")

    def on_tool_error(self, error: BaseException, *, run_id: Any, **kwargs: Any) -> None:
        self._finish_tool(str(run_id), "error")

    def _finish_tool(self, run_id: str, status: str) -> None:
        started = self.tool_starts.pop(run_id, None)
        if started:
            name, start_time = started
            self.tool_timings.append({
                "tool": name,
                "latency_ms": round((time.perf_counter() - start_time) * 1000, 2),
                "status": status,
            })

    def on_chat_model_start(
        self, serialized: dict[str, Any], messages: list[Any], *, run_id: Any, **kwargs: Any
    ) -> None:
        self.model_starts[str(run_id)] = time.perf_counter()

    def on_llm_end(self, response: Any, *, run_id: Any, **kwargs: Any) -> None:
        self._finish_model(str(run_id))
        generations = getattr(response, "generations", [])
        if not generations or not generations[0]:
            return
        message = getattr(generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        if not usage:
            usage = (getattr(response, "llm_output", None) or {}).get("token_usage", {})
        self.input_tokens += int(usage.get("input_tokens", usage.get("prompt_tokens", 0)) or 0)
        self.output_tokens += int(usage.get("output_tokens", usage.get("completion_tokens", 0)) or 0)

    def on_llm_error(
        self, error: BaseException, *, run_id: Any, **kwargs: Any
    ) -> None:
        self._finish_model(str(run_id))
        self.model_error = type(error).__name__

    def _finish_model(self, run_id: str) -> None:
        started = self.model_starts.pop(run_id, None)
        if started:
            self.model_latency_ms += (time.perf_counter() - started) * 1000


def estimate_cost_usd(input_tokens: int, output_tokens: int) -> float | None:
    """Estimate cost only when explicit per-million-token rates are configured."""
    try:
        input_rate = float(os.environ["GOOGLE_INPUT_COST_PER_MILLION"])
        output_rate = float(os.environ["GOOGLE_OUTPUT_COST_PER_MILLION"])
    except (KeyError, ValueError):
        return None
    return round((input_tokens * input_rate + output_tokens * output_rate) / 1_000_000, 8)


def calculate_output_tokens_per_second(output_tokens: int, request_latency_ms: float) -> float | None:
    """Calculate end-to-end throughput, including model and application overhead."""
    if request_latency_ms <= 0:
        return None
    return output_tokens / (request_latency_ms / 1000)


def is_shopping_request(message: str) -> bool:
    text = message.lower().strip()
    if len(text) > 1000:
        return False
    return any(term in text for term in SHOPPING_TERMS)


def is_order_confirmation(message: str) -> bool:
    return re.sub(r"[^a-z ]", "", message.lower()).strip() in CONFIRMATION_WORDS


def is_order_cancellation(message: str) -> bool:
    return re.sub(r"[^a-z ]", "", message.lower()).strip() in CANCELLATION_WORDS


def get_preferences(user_id: str) -> ShoppingProfile:
    with connect() as conn:
        rows = conn.execute(
            "SELECT products.category, products.is_organic, orders.price "
            "FROM orders JOIN products ON products.id = orders.product_id "
            "WHERE orders.user_id = ? AND orders.status = 'confirmed'",
            (user_id,),
        ).fetchall()

    if not rows:
        return {
            "order_count": 0,
            "preferred_categories": [],
            "organic_share": None,
            "organic_tendency": "unknown",
            "typical_price": None,
        }

    category_counts = Counter(row["category"] for row in rows)
    organic_share = sum(row["is_organic"] for row in rows) / len(rows)
    if organic_share >= 0.6:
        organic_tendency = "often buys organic"
    elif organic_share <= 0.4:
        organic_tendency = "usually buys non-organic"
    else:
        organic_tendency = "buys a mix of organic and non-organic"

    return {
        "order_count": len(rows),
        "preferred_categories": [
            category
            for category, _ in sorted(
                category_counts.items(), key=lambda item: (-item[1], item[0])
            )[:3]
        ],
        "organic_share": organic_share,
        "organic_tendency": organic_tendency,
        "typical_price": round(sum(row["price"] for row in rows) / len(rows), 2),
    }


@tool
def search_products(query: str = "", max_price: Optional[float] = None, is_organic: Optional[bool] = None) -> str:
    """Search the SQLite product catalog using keyword, maximum price, and organic filters."""
    sql = "SELECT id, name, category, price, description, is_organic, stock FROM products WHERE stock > 0"
    params: list[object] = []
    if query:
        sql += " AND (name LIKE ? OR description LIKE ? OR category LIKE ?)"
        like = f"%{query}%"
        params.extend([like, like, like])
    if max_price is not None:
        sql += " AND price <= ?"
        params.append(max_price)
    if is_organic is not None:
        sql += " AND is_organic = ?"
        params.append(1 if is_organic else 0)
    sql += " ORDER BY price ASC"
    with connect() as conn:
        rows = conn.execute(sql, params).fetchall()
    return repr([dict(row) for row in rows])


@tool
def get_product_ratings(product_ids: list[int]) -> str:
    """Get average ratings and review counts for a list of product IDs."""
    if not product_ids:
        return "[]"
    placeholders = ",".join("?" * len(product_ids))
    with connect() as conn:
        rows = conn.execute(
            f"SELECT product_id, ROUND(AVG(rating), 2) AS average_rating, COUNT(*) AS review_count "
            f"FROM reviews WHERE product_id IN ({placeholders}) GROUP BY product_id",
            product_ids,
        ).fetchall()
    return repr([dict(row) for row in rows])


@tool
def get_order_history(user_id: str) -> str:
    """Get past orders for the supplied authenticated user only."""
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, product_id, product_name, price, status, ordered_at "
            "FROM orders WHERE user_id = ? ORDER BY ordered_at DESC LIMIT 20",
            (user_id,),
        ).fetchall()
    return repr([dict(row) for row in rows])


@tool
def prepare_order(product_id: int) -> str:
    """Prepare an order draft for explicit user confirmation; this never places an order."""
    with connect() as conn:
        product = conn.execute(
            "SELECT id, name, price, stock FROM products WHERE id = ?",
            (product_id,),
        ).fetchone()
    if not product or product["stock"] <= 0:
        return json.dumps({"error": "Product is unavailable"})
    return json.dumps({
        "product_id": product["id"],
        "product_name": product["name"],
        "price": product["price"],
    })


llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    timeout=30,
    max_retries=2,
)

agent = create_agent(
    model=llm,
    tools=[search_products, get_product_ratings, get_order_history, prepare_order],
    system_prompt="""You are Shopping Agent1, a shopping assistant.
Only answer shopping, product search, ratings, preferences, and order-history requests.
For a user's explicit request to buy or order a product, identify it from the catalog and call prepare_order.
The app will ask the user to confirm. Never claim an order was placed before the app confirms it.
Never place an order yourself; prepare_order only checks availability and creates a draft.
Use get_order_history only with the supplied user ID.
Present a concise numbered list with product ID, price, organic status, and rating.
Never invent stock or rating values.
Use any inferred shopping profile as a soft guide, not a hard restriction. Explicit user requests always take precedence.
""",
)


def create_order(user_id: str, product_id: int, idempotency_key: str) -> dict:
    """Create an order transactionally after explicit confirmation from the UI."""
    with connect() as conn:
        existing = conn.execute(
            "SELECT id, product_id, product_name, price, status FROM orders "
            "WHERE user_id = ? AND idempotency_key = ?", (user_id, idempotency_key)
        ).fetchone()
        if existing:
            return dict(existing) | {"already_created": True}

        product = conn.execute(
            "SELECT id, name, price, stock FROM products WHERE id = ?", (product_id,)
        ).fetchone()
        if not product or product["stock"] <= 0:
            return {"error": "Product is unavailable"}

        cursor = conn.execute(
            "INSERT INTO orders(user_id, product_id, product_name, price, idempotency_key) "
            "VALUES (?, ?, ?, ?, ?)",
            (user_id, product_id, product["name"], product["price"], idempotency_key),
        )
        conn.execute("UPDATE products SET stock = stock - 1 WHERE id = ?", (product_id,))
        conn.commit()
        return {
            "id": cursor.lastrowid,
            "product_id": product_id,
            "product_name": product["name"],
            "price": product["price"],
            "status": "confirmed",
            "already_created": False,
        }


def get_recommended_products(user_id: str, limit: int = 6) -> list[dict]:
    """Rank in-stock products using the user's shopping profile."""
    profile = get_preferences(user_id)

    with connect() as conn:
        rows = conn.execute(
            "SELECT products.id, products.name, products.category, products.price, "
            "products.description, products.is_organic, products.stock, "
            "COALESCE(ROUND(AVG(reviews.rating), 2), 0) AS average_rating, "
            "COUNT(reviews.id) AS review_count "
            "FROM products LEFT JOIN reviews ON reviews.product_id = products.id "
            "WHERE products.stock > 0 "
            "GROUP BY products.id "
        ).fetchall()

    preferred_categories = set(profile["preferred_categories"])
    preferred_organic: Optional[bool] = None
    if profile["organic_share"] is not None:
        if profile["organic_share"] >= 0.6:
            preferred_organic = True
        elif profile["organic_share"] <= 0.4:
            preferred_organic = False

    ranked: list[tuple[float, dict]] = []
    for row in rows:
        product = dict(row)
        score = float(product["average_rating"]) * 2

        if product["category"] in preferred_categories:
            score += 40
        if preferred_organic is not None:
            if bool(product["is_organic"]) == preferred_organic:
                score += 25
        if profile["typical_price"] is not None:
            difference = abs(product["price"] - profile["typical_price"])
            score -= min(difference / max(profile["typical_price"], 1), 1) * 15

        ranked.append((score, product))

    ranked.sort(key=lambda item: (-item[0], item[1]["price"], item[1]["name"].lower()))
    return [product for _, product in ranked[:limit]]


def content_to_text(content: Any) -> str:
    """Extract user-facing text from plain or block-based model content."""
    if isinstance(content, str):
        return content
    if isinstance(content, dict):
        text = content.get("text")
        return text if isinstance(text, str) else ""
    if isinstance(content, list):
        return "\n".join(
            block["text"]
            for block in content
            if isinstance(block, dict) and isinstance(block.get("text"), str)
        )
    return ""


