import json
import sqlite3
from pathlib import Path

DB_PATH = Path(__file__).resolve().parent.parent / "shopping.db"


def connect() -> sqlite3.Connection:
    conn = sqlite3.connect(DB_PATH, timeout=30)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA busy_timeout = 30000")
    return conn


def list_users() -> list[dict[str, str]]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, display_name FROM users ORDER BY display_name, id"
        ).fetchall()
    return [dict(row) for row in rows]


def create_user(user_id: str, display_name: str) -> None:
    user_id = user_id.strip()
    display_name = display_name.strip()
    if not user_id or not display_name:
        raise ValueError("User ID and display name are required")

    with connect() as conn:
        conn.execute(
            "INSERT INTO users(id, display_name) VALUES (?, ?)",
            (user_id, display_name),
        )


def log_chat_trace(user_id: str, entries: list[tuple[str, str]]) -> None:
    """Persist application-level conversation and tool trace entries."""
    if not entries:
        return

    with connect() as conn:
        conn.executemany(
            "INSERT INTO chat_audit(user_id, role, content) VALUES (?, ?, ?)",
            [(user_id, role, content) for role, content in entries],
        )


def log_agent_run(
    user_id: str,
    *,
    latency_ms: float,
    model_latency_ms: float,
    input_tokens: int,
    output_tokens: int,
    end_to_end_tokens_per_second: float | None,
    python_memory_peak_bytes: int | None,
    estimated_cost_usd: float | None,
    tools: list[dict],
    error: str | None = None,
) -> None:
    with connect() as conn:
        conn.execute(
            "INSERT INTO agent_runs(user_id, latency_ms, model_latency_ms, input_tokens, "
            "output_tokens, tokens_per_second, end_to_end_tokens_per_second, "
            "python_memory_peak_bytes, estimated_cost_usd, "
            "tools_json, error) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (
                user_id, latency_ms, model_latency_ms, input_tokens, output_tokens,
                None, end_to_end_tokens_per_second, python_memory_peak_bytes, estimated_cost_usd,
                json.dumps(tools), error,
            ),
        )


def list_recent_agent_runs(limit: int = 20) -> list[dict]:
    with connect() as conn:
        rows = conn.execute(
            "SELECT id, user_id, latency_ms, model_latency_ms, input_tokens, output_tokens, "
            "tokens_per_second, end_to_end_tokens_per_second, python_memory_peak_bytes, "
            "estimated_cost_usd, tools_json, "
            "error, created_at FROM agent_runs ORDER BY id DESC LIMIT ?",
            (limit,),
        ).fetchall()
    return [dict(row) for row in rows]


def get_agent_run_summary() -> dict:
    with connect() as conn:
        row = conn.execute(
            "SELECT COUNT(*) AS total_runs, "
            "ROUND(AVG(latency_ms), 2) AS average_latency_ms, "
            "ROUND(AVG(model_latency_ms), 2) AS average_model_latency_ms, "
            "COALESCE(SUM(input_tokens), 0) AS total_input_tokens, "
            "COALESCE(SUM(output_tokens), 0) AS total_output_tokens, "
            "SUM(CASE WHEN error IS NOT NULL THEN 1 ELSE 0 END) AS error_runs, "
            "SUM(estimated_cost_usd) AS estimated_cost_usd "
            "FROM agent_runs"
        ).fetchone()
    return dict(row)


def initialize_database() -> None:
    with connect() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (
            id TEXT PRIMARY KEY,
            display_name TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS products (
            id INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            category TEXT NOT NULL,
            price REAL NOT NULL,
            description TEXT NOT NULL,
            is_organic INTEGER NOT NULL DEFAULT 0,
            stock INTEGER NOT NULL DEFAULT 10
        );
        CREATE TABLE IF NOT EXISTS reviews (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            product_id INTEGER NOT NULL REFERENCES products(id),
            rating REAL NOT NULL CHECK(rating BETWEEN 0 AND 5),
            reviewer_name TEXT NOT NULL,
            review_text TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS orders (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL REFERENCES users(id),
            product_id INTEGER NOT NULL REFERENCES products(id),
            product_name TEXT NOT NULL,
            price REAL NOT NULL,
            status TEXT NOT NULL DEFAULT 'confirmed',
            idempotency_key TEXT NOT NULL UNIQUE,
            ordered_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS chat_audit (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL REFERENCES users(id),
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        CREATE TABLE IF NOT EXISTS agent_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id TEXT NOT NULL REFERENCES users(id),
            latency_ms REAL NOT NULL,
            model_latency_ms REAL NOT NULL,
            input_tokens INTEGER NOT NULL,
            output_tokens INTEGER NOT NULL,
            tokens_per_second REAL,
            python_memory_peak_bytes INTEGER,
            estimated_cost_usd REAL,
            end_to_end_tokens_per_second REAL,
            tools_json TEXT NOT NULL,
            error TEXT,
            created_at TEXT NOT NULL DEFAULT (datetime('now'))
        );
        """)
        run_columns = {
            row["name"] for row in conn.execute("PRAGMA table_info(agent_runs)").fetchall()
        }
        if "end_to_end_tokens_per_second" not in run_columns:
            conn.execute(
                "ALTER TABLE agent_runs ADD COLUMN end_to_end_tokens_per_second REAL"
            )
        users = [
            ("demo-user", "Demo User"),
            ("shopper-01", "Avery Chen"),
            ("shopper-02", "Jordan Patel"),
            ("shopper-03", "Morgan Rivera"),
            ("shopper-04", "Taylor Kim"),
            ("shopper-05", "Casey Brooks"),
            ("shopper-06", "Riley Nguyen"),
            ("shopper-07", "Quinn Foster"),
            ("shopper-08", "Jamie Singh"),
            ("shopper-09", "Drew Alvarez"),
            ("shopper-10", "Skylar Morgan"),
            ("shopper-11", "Emerson Lee"),
            ("shopper-12", "Cameron Diaz"),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO users(id, display_name) VALUES (?, ?)",
            [(user_id, display_name) for user_id, display_name in users],
        )
        products = [
            (1, "Organic Raw Honey", "honey", 14.99, "Pure organic raw honey", 1, 20),
            (2, "Wildflower Honey", "honey", 12.99, "Natural wildflower honey", 0, 20),
            (3, "Organic Manuka Honey", "honey", 29.99, "Premium organic Manuka honey", 1, 8),
            (4, "Clover Honey", "honey", 8.99, "Classic clover honey", 0, 25),
            (5, "Organic Buckwheat Honey", "honey", 18.99, "Dark organic buckwheat honey", 1, 12),
            (6, "Organic Extra Virgin Olive Oil", "oil", 16.99, "Cold-pressed organic olive oil", 1, 15),
            (7, "Organic Almonds", "nuts", 11.99, "Raw organic almonds", 1, 30),
            (8, "Organic Green Tea", "tea", 12.99, "Organic sencha green tea", 1, 24),
            (9, "Orange Blossom Honey", "honey", 13.49, "Light honey with a delicate citrus-floral finish", 0, 18),
            (10, "Organic Acacia Honey", "honey", 17.99, "Mild organic honey with a smooth, pourable texture", 1, 14),
            (11, "Raw Local Honey", "honey", 10.49, "Small-batch raw honey from local wildflowers", 0, 22),
            (12, "Organic Chia Seeds", "pantry", 8.49, "Organic chia seeds for breakfast bowls and baking", 1, 32),
            (13, "Organic Quinoa", "pantry", 9.99, "Rinsed and ready-to-cook organic white quinoa", 1, 26),
            (14, "Rolled Oats", "pantry", 6.49, "Whole-grain rolled oats for porridge and baking", 0, 40),
            (15, "Organic Dried Mango", "snacks", 7.99, "Unsweetened organic mango slices", 1, 20),
            (16, "Roasted Cashews", "nuts", 10.99, "Lightly salted roasted cashews", 0, 24),
            (17, "Organic Walnuts", "nuts", 13.99, "Raw organic walnut halves", 1, 17),
            (18, "Organic Chamomile Tea", "tea", 9.49, "Caffeine-free organic chamomile tea bags", 1, 28),
            (19, "Earl Grey Tea", "tea", 8.99, "Black tea blended with bergamot", 0, 30),
            (20, "Organic Matcha Powder", "tea", 21.99, "Stone-ground organic Japanese matcha", 1, 10),
            (21, "Organic Coconut Oil", "oil", 12.49, "Cold-pressed virgin organic coconut oil", 1, 19),
            (22, "Avocado Oil", "oil", 15.49, "Neutral-tasting avocado oil for cooking", 0, 13),
            (23, "Organic Tomato Sauce", "pantry", 5.99, "Organic tomato sauce with herbs and no added sugar", 1, 35),
            (24, "Dark Chocolate Bar", "snacks", 4.99, "70% cacao dark chocolate bar", 0, 45),
            (25, "Organic Peanut Butter", "pantry", 7.49, "Creamy organic peanut butter with no added sugar", 1, 21),
            (26, "Dried Cranberries", "snacks", 6.99, "Tart dried cranberries for snacks and baking", 0, 27),
            (27, "Organic Pumpkin Seeds", "nuts", 8.99, "Toasted organic pumpkin seeds", 1, 23),
            (28, "Organic Brown Rice", "pantry", 7.99, "Whole-grain organic brown rice", 1, 31),
            (29, "Lemon Ginger Tea", "tea", 7.49, "Herbal tea with ginger and bright lemon", 0, 33),
            (30, "Organic Raisins", "snacks", 5.49, "Naturally sweet organic seedless raisins", 1, 29),
            (31, "Sesame Oil", "oil", 9.99, "Toasted sesame oil for dressings and stir-fries", 0, 16),
            (32, "Organic Lentils", "pantry", 6.99, "Organic green lentils, quick to prepare", 1, 34),
        ]
        conn.executemany("INSERT OR REPLACE INTO products VALUES (?, ?, ?, ?, ?, ?, ?)", products)

        conn.execute("DELETE FROM reviews")
        initial_reviews = [
            (1, 5.0, "Alice", "Excellent pure honey"), (1, 4.5, "Bob", "Very good"),
            (2, 4.0, "Carol", "Good everyday honey"), (3, 4.8, "Dave", "Premium quality"),
            (4, 3.5, "Eve", "Average honey"), (5, 4.7, "Frank", "Rich and organic"),
            (6, 4.6, "Grace", "Fresh olive oil"), (7, 4.8, "Heidi", "Great almonds"),
            (8, 4.7, "Ivan", "Smooth green tea"),
        ]
        reviewers = [display_name for _, display_name in users if display_name != "Demo User"]
        review_templates = [
            "Great quality for the price; I would buy it again.",
            "Fresh and flavorful, and arrived in good condition.",
            "A reliable pantry staple with a nice taste and texture.",
            "Good value and just as described. It worked well in my recipes.",
        ]
        generated_reviews = [
            (
                product_id,
                (3.5, 4.0, 4.5, 5.0)[(product_id + review_index) % 4],
                reviewers[(product_id + review_index) % len(reviewers)],
                review_templates[(product_id + review_index) % len(review_templates)],
            )
            for product_id, *_ in products
            for review_index in range(3)
        ]
        reviews = initial_reviews + generated_reviews
        conn.executemany("INSERT INTO reviews(product_id, rating, reviewer_name, review_text) VALUES (?, ?, ?, ?)", reviews)


if __name__ == "__main__":
    initialize_database()
    print(f"Database initialized at {DB_PATH}")
