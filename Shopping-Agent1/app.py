import json
import uuid
import sqlite3
import time

import streamlit as st

from shopping_agent1.agent import (
    agent,
    calculate_output_tokens_per_second,
    content_to_text,
    create_order,
    estimate_cost_usd,
    get_preferences,
    get_recommended_products,
    is_order_cancellation,
    is_order_confirmation,
    is_shopping_request,
    ObservabilityCallback,
)
from shopping_agent1.database import (
    connect,
    create_user,
    initialize_database,
    list_recent_agent_runs,
    list_users,
    log_agent_run,
    log_chat_trace,
)

st.set_page_config(page_title="Shopping Agent1", page_icon="🛒", layout="wide")
initialize_database()

st.title("🛒 Shopping Agent1")
st.caption("Shopping search, ratings, history-based profiles, and order history.")

with st.sidebar:
    st.header("Users")
    with st.form("add_user_form"):
        new_user_id = st.text_input("User ID")
        new_display_name = st.text_input("Display name")
        add_user = st.form_submit_button("Add user", width="stretch")

    if add_user:
        try:
            create_user(new_user_id, new_display_name)
        except ValueError as error:
            st.error(str(error))
        except sqlite3.IntegrityError:
            st.error("That user ID already exists.")
        else:
            st.session_state["selected_user_id"] = new_user_id.strip()
            st.rerun()

    users = list_users()
    display_names = {user["id"]: user["display_name"] for user in users}
    user_id = st.selectbox(
        "Active user",
        options=list(display_names),
        format_func=lambda selected_id: display_names[selected_id],
        key="selected_user_id",
    )

    preferences = get_preferences(user_id)

    st.header("Shopping profile")
    if preferences["order_count"]:
        categories = ", ".join(preferences["preferred_categories"])
        st.caption(f"Inferred from {preferences['order_count']} confirmed orders")
        st.write(f"Frequent categories: {categories}")
        st.write(f"Organic tendency: {preferences['organic_tendency']}")
        if preferences["typical_price"] is not None:
            st.write(f"Typical item price: ${preferences['typical_price']:.2f}")
    else:
        st.caption("Place an order to build a shopping profile")

    st.header("My order history")
    with connect() as conn:
        orders = conn.execute(
            "SELECT id, product_name, price, ordered_at, status FROM orders "
            "WHERE user_id = ? ORDER BY ordered_at DESC LIMIT 10", (user_id,)
        ).fetchall()
    if orders:
        for order in orders:
            st.markdown(
                f"**#{order['id']}** {order['product_name']} — ${order['price']:.2f}"
            )
    else:
        st.caption("No orders yet")

    st.header("Place an order")
    with connect() as conn:
        available_products = conn.execute(
            "SELECT id, name, price FROM products WHERE stock > 0 ORDER BY name"
        ).fetchall()
    available_products = [dict(product) for product in available_products]
    if available_products:
        checkout_choice = st.selectbox(
            "Product",
            available_products,
            format_func=lambda row: f"{row['name']} — ${row['price']:.2f}",
        )
        if st.button("Proceed to confirmation", width="stretch"):
            st.session_state.pending_checkout = {
                "name": checkout_choice["name"],
                "price": checkout_choice["price"],
                "product_id": checkout_choice["id"],
                "user_id": user_id,
                "key": str(uuid.uuid4()),
            }
            st.rerun()

chat_history_key = f"messages_{user_id}"
if chat_history_key not in st.session_state:
    st.session_state[chat_history_key] = []
if "pending_checkout" not in st.session_state:
    st.session_state.pending_checkout = None
if (
    st.session_state.pending_checkout
    and st.session_state.pending_checkout["user_id"] != user_id
):
    st.session_state.pending_checkout = None

st.subheader("Recommended for you")
recommended_products = get_recommended_products(user_id, limit=6)
preferences = get_preferences(user_id)

if preferences["order_count"]:
    if preferences["typical_price"] is not None:
        st.caption(
            f"Based on {preferences['order_count']} confirmed orders, preferred categories, "
            f"and a typical price of ${preferences['typical_price']:.2f}"
        )
    else:
        st.caption(f"Based on {preferences['order_count']} confirmed orders")
else:
    st.caption("Top-rated in-stock products until we learn your shopping preferences")

for start in range(0, len(recommended_products), 3):
    columns = st.columns(3)
    for column, product in zip(columns, recommended_products[start:start + 3]):
        with column:
            with st.container(border=True):
                organic_label = "Organic" if product["is_organic"] else "Non-organic"
                st.markdown(f"**{product['name']}**")
                st.caption(f"{product['category'].title()} · {organic_label}")
                st.markdown(f"### ${product['price']:.2f}")
                st.write(f"⭐ {product['average_rating']:.1f} ({product['review_count']} reviews)")
                if st.button("Proceed to confirmation", key=f"recommend-{product['id']}", width="stretch"):
                    st.session_state.pending_checkout = {
                        "name": product["name"],
                        "price": product["price"],
                        "product_id": product["id"],
                        "user_id": user_id,
                        "key": str(uuid.uuid4()),
                    }
                    st.rerun()

st.divider()

for message in st.session_state[chat_history_key]:
    with st.chat_message(message["role"]):
        st.markdown(content_to_text(message["content"]))

if prompt := st.chat_input("Search products, or ask to order one"):
    log_chat_trace(user_id, [("user", prompt)])
    pending_chat_order = st.session_state.get("pending_chat_order")
    if pending_chat_order and pending_chat_order["user_id"] != user_id:
        st.session_state.pending_chat_order = None
        pending_chat_order = None

    if pending_chat_order and is_order_confirmation(prompt):
        result = create_order(
            user_id,
            pending_chat_order["product_id"],
            pending_chat_order["key"],
        )
        if "error" in result:
            response = result["error"]
        else:
            response = (
                f"Order #{result['id']} confirmed: {result['product_name']} "
                f"for ${result['price']:.2f}."
            )
        st.session_state.pending_chat_order = None
    elif pending_chat_order and is_order_cancellation(prompt):
        response = f"Order for {pending_chat_order['product_name']} cancelled."
        st.session_state.pending_chat_order = None
    elif pending_chat_order:
        response = "Please reply yes to place this order, or no to cancel it."
    elif not is_shopping_request(prompt):
        response = "I can only help with product search, ratings, preferences, order history, and shopping requests."
    else:
        preferences = get_preferences(user_id)
        context = f"Active user_id: {user_id}. "
        if (
            preferences["order_count"]
            and preferences["organic_share"] is not None
            and preferences["typical_price"] is not None
        ):
            context += (
                "Inferred shopping profile from confirmed orders: "
                f"frequent categories={preferences['preferred_categories']}, "
                f"organic purchase share={preferences['organic_share']:.0%}, "
                f"typical item price=${preferences['typical_price']:.2f}. "
                "Treat this as a soft guide, not a strict budget or filter."
            )
        else:
            context += "No shopping profile is available yet; use the user's explicit request."
        input_messages = [
            {"role": "system", "content": context},
            *st.session_state[chat_history_key],
            {"role": "user", "content": prompt},
        ]
        metrics = ObservabilityCallback()
        trace_entries = []
        run_error = None
        started_at = time.perf_counter()
        try:
            result = agent.invoke(
                {"messages": input_messages}, config={"callbacks": [metrics]}
            )
            output_messages = result["messages"][len(input_messages):]
            response = content_to_text(result["messages"][-1].content)

            for message in output_messages:
                payload = message.model_dump(
                    exclude={"additional_kwargs", "response_metadata", "usage_metadata", "id"}
                )
                payload["content"] = content_to_text(message.content)
                trace_entries.append((
                    message.type,
                    json.dumps(payload, ensure_ascii=False, default=str),
                ))
                if getattr(message, "name", None) == "prepare_order":
                    try:
                        draft = json.loads(content_to_text(message.content))
                    except (TypeError, json.JSONDecodeError):
                        draft = {}
                    if "product_id" in draft:
                        st.session_state.pending_chat_order = {
                            **draft,
                            "user_id": user_id,
                            "key": str(uuid.uuid4()),
                        }
                        response = (
                            f"I found {draft['product_name']} for ${draft['price']:.2f}. "
                            "Should I place this order? Reply yes to confirm or no to cancel."
                        )
        except Exception as error:
            run_error = metrics.model_error or type(error).__name__
            response = "I couldn't complete that request. Please try again."
        finally:
            latency_ms = (time.perf_counter() - started_at) * 1000

        tokens_per_second = calculate_output_tokens_per_second(
            metrics.output_tokens, latency_ms
        )
        log_agent_run(
            user_id,
            latency_ms=round(latency_ms, 2),
            model_latency_ms=round(metrics.model_latency_ms, 2),
            input_tokens=metrics.input_tokens,
            output_tokens=metrics.output_tokens,
            end_to_end_tokens_per_second=(
                round(tokens_per_second, 2) if tokens_per_second is not None else None
            ),
            python_memory_peak_bytes=None,
            estimated_cost_usd=estimate_cost_usd(metrics.input_tokens, metrics.output_tokens),
            tools=metrics.tool_timings,
            error=run_error,
        )
        log_chat_trace(user_id, trace_entries)

    log_chat_trace(user_id, [("assistant", response)])
    st.session_state[chat_history_key].extend([
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": response},
    ])
    st.rerun()

if st.session_state.pending_checkout:
    pending = st.session_state.pending_checkout
    st.warning(f"Confirm purchase of {pending['name']} for ${pending['price']:.2f}?")
    col1, col2 = st.columns(2)
    if col1.button("Confirm order", type="primary", width="stretch"):
        result = create_order(pending["user_id"], pending["product_id"], pending["key"])
        if "error" in result:
            st.error(result["error"])
        else:
            st.success(f"Order #{result['id']} confirmed for {result['product_name']}.")
        st.session_state.pending_checkout = None
        st.rerun()
    if col2.button("Cancel", width="stretch"):
        st.session_state.pending_checkout = None
        st.rerun()
