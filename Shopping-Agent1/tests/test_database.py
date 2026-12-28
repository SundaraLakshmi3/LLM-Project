import json

import shopping_agent1.database as database
from shopping_agent1.agent import (
    create_order,
    get_preferences,
    get_recommended_products,
    prepare_order,
)
from shopping_agent1.database import (
    connect,
    create_user,
    get_agent_run_summary,
    initialize_database,
    list_recent_agent_runs,
    log_agent_run,
    log_chat_trace,
)


def test_database_initialization():
    initialize_database()
    with connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM products").fetchone()[0] >= 32
        assert conn.execute("SELECT COUNT(*) FROM reviews").fetchone()[0] >= 100
        assert conn.execute("SELECT COUNT(*) FROM users").fetchone()[0] >= 13


def test_synthetic_seed_is_idempotent(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    with connect() as conn:
        initial_counts = tuple(
            conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("products", "reviews", "users")
        )

    initialize_database()
    with connect() as conn:
        repeated_counts = tuple(
            conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            for table in ("products", "reviews", "users")
        )

    assert repeated_counts == initial_counts


def test_preferences_are_inferred_from_each_users_order_history(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    create_user("alice", "Alice")
    create_user("bob", "Bob")

    with connect() as conn:
        conn.executemany(
            "INSERT INTO orders(user_id, product_id, product_name, price, idempotency_key) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("alice", 8, "Organic Green Tea", 12.99, "alice-order-1"),
                ("alice", 19, "Earl Grey Tea", 8.99, "alice-order-2"),
                ("bob", 19, "Earl Grey Tea", 8.99, "bob-order-1"),
            ],
        )

    alice_profile = get_preferences("alice")
    assert alice_profile["order_count"] == 2
    assert alice_profile["preferred_categories"] == ["tea"]
    assert alice_profile["organic_share"] == 0.5
    assert alice_profile["organic_tendency"] == "buys a mix of organic and non-organic"
    assert alice_profile["typical_price"] == 10.99

    bob_profile = get_preferences("bob")
    assert bob_profile["order_count"] == 1
    assert bob_profile["organic_share"] == 0.0
    assert bob_profile["organic_tendency"] == "usually buys non-organic"
    assert bob_profile["typical_price"] == 8.99


def test_recommended_products_follow_user_preferences(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    create_user("alice", "Alice")

    with connect() as conn:
        conn.executemany(
            "INSERT INTO orders(user_id, product_id, product_name, price, idempotency_key) "
            "VALUES (?, ?, ?, ?, ?)",
            [
                ("alice", 8, "Organic Green Tea", 12.99, "rec-order-1"),
                ("alice", 18, "Organic Chamomile Tea", 9.49, "rec-order-2"),
            ],
        )

    recommendations = get_recommended_products("alice", limit=6)

    assert recommendations
    assert recommendations[0]["category"] == "tea"
    assert recommendations[0]["is_organic"] == 1


def test_new_user_has_no_inferred_preferences(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    create_user("alice", "Alice")

    assert get_preferences("alice") == {
        "order_count": 0,
        "preferred_categories": [],
        "organic_share": None,
        "organic_tendency": "unknown",
        "typical_price": None,
    }


def test_chat_trace_entries_are_saved_for_user(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    create_user("alice", "Alice")

    log_chat_trace("alice", [("user", "Find tea"), ("assistant", "Tea results")])

    with connect() as conn:
        rows = conn.execute(
            "SELECT role, content FROM chat_audit WHERE user_id = ? ORDER BY id",
            ("alice",),
        ).fetchall()

    assert [(row["role"], row["content"]) for row in rows] == [
        ("user", "Find tea"),
        ("assistant", "Tea results"),
    ]


def test_prepare_order_returns_draft_without_creating_an_order(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()

    draft = json.loads(prepare_order.invoke({"product_id": 1}))

    assert draft["product_name"] == "Organic Raw Honey"
    with connect() as conn:
        assert conn.execute("SELECT COUNT(*) FROM orders").fetchone()[0] == 0


def test_confirmed_order_is_written_and_stock_decrements(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()

    result = create_order("demo-user", 1, "chat-confirmed-order-1")

    assert result["status"] == "confirmed"
    with connect() as conn:
        order = conn.execute(
            "SELECT user_id, product_id, product_name, price FROM orders WHERE id = ?",
            (result["id"],),
        ).fetchone()
        stock = conn.execute("SELECT stock FROM products WHERE id = 1").fetchone()[0]
    assert tuple(order) == ("demo-user", 1, "Organic Raw Honey", 14.99)
    assert stock == 19


def test_agent_run_metrics_are_persisted(tmp_path, monkeypatch):
    monkeypatch.setattr(database, "DB_PATH", tmp_path / "shopping.db")
    initialize_database()
    log_agent_run(
        "demo-user",
        latency_ms=250,
        model_latency_ms=200,
        input_tokens=100,
        output_tokens=25,
        end_to_end_tokens_per_second=100,
        python_memory_peak_bytes=2048,
        estimated_cost_usd=0.0001,
        tools=[{"tool": "search_products", "latency_ms": 2.5, "status": "ok"}],
    )

    run = list_recent_agent_runs(limit=1)[0]

    assert run["latency_ms"] == 250
    assert run["output_tokens"] == 25
    assert run["end_to_end_tokens_per_second"] == 100
    assert json.loads(run["tools_json"])[0]["tool"] == "search_products"
    summary = get_agent_run_summary()
    assert summary["total_runs"] == 1
    assert summary["error_runs"] == 0
    assert summary["total_input_tokens"] == 100


def test_agent_run_migration_keeps_legacy_throughput_separate(tmp_path, monkeypatch):
    database_path = tmp_path / "shopping.db"
    monkeypatch.setattr(database, "DB_PATH", database_path)
    with database.sqlite3.connect(database_path) as conn:
        conn.executescript("""
        CREATE TABLE users (
            id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE agent_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL REFERENCES users(id),
            latency_ms REAL NOT NULL,
            model_latency_ms REAL NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            tokens_per_second REAL,
            python_memory_peak_bytes INTEGER,
            estimated_cost_usd REAL,
            tools_json TEXT NOT NULL,
            error TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        INSERT INTO users(id, display_name) VALUES ('demo-user', 'Demo User');
        INSERT INTO agent_runs(
            user_id, latency_ms, model_latency_ms, input_tokens, output_tokens,
            tokens_per_second, tools_json
        ) VALUES ('demo-user', 500, 200, 20, 10, 50, '[]');
        """)

    initialize_database()

    run = list_recent_agent_runs(limit=1)[0]
    assert run["tokens_per_second"] == 50
    assert run["end_to_end_tokens_per_second"] is None
