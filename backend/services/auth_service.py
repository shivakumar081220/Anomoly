import sqlite3
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.security import check_password_hash, generate_password_hash


def _database_path(app):
    storage = Path(app.config["STORAGE_DIR"])
    storage.mkdir(parents=True, exist_ok=True)
    return storage / "auth.sqlite3"


def _connect(app):
    connection = sqlite3.connect(_database_path(app))
    connection.row_factory = sqlite3.Row
    return connection


def initialize_auth_database(app):
    with _connect(app) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL,
                email TEXT NOT NULL UNIQUE,
                password_hash TEXT NOT NULL,
                role TEXT NOT NULL DEFAULT 'user',
                status TEXT NOT NULL DEFAULT 'pending',
                created_at TEXT NOT NULL
            )
            """
        )
        admin = connection.execute(
            "SELECT id FROM users WHERE email = ?", ("admin@gmail.com",)
        ).fetchone()
        if admin is None:
            connection.execute(
                """
                INSERT INTO users (name, email, password_hash, role, status, created_at)
                VALUES (?, ?, ?, 'admin', 'approved', ?)
                """,
                (
                    "Administrator",
                    "admin@gmail.com",
                    generate_password_hash("admin@123"),
                    datetime.now(timezone.utc).isoformat(),
                ),
            )


def register_user(app, name, email, password):
    now = datetime.now(timezone.utc).isoformat()
    with _connect(app) as connection:
        try:
            connection.execute(
                """
                INSERT INTO users (name, email, password_hash, role, status, created_at)
                VALUES (?, ?, ?, 'user', 'pending', ?)
                """,
                (name.strip(), email.strip().lower(), generate_password_hash(password), now),
            )
        except sqlite3.IntegrityError as error:
            raise ValueError("An account with this email already exists.") from error


def authenticate(app, email, password):
    with _connect(app) as connection:
        user = connection.execute(
            "SELECT * FROM users WHERE lower(email) = lower(?)",
            (email.strip(),),
        ).fetchone()
    if user is None or not check_password_hash(user["password_hash"], password):
        return None
    if user["role"] == "user" and user["status"] != "approved":
        return "pending"
    return dict(user)


def list_users(app):
    with _connect(app) as connection:
        return [dict(row) for row in connection.execute(
            "SELECT id, name, email, role, status, created_at FROM users ORDER BY created_at DESC"
        ).fetchall()]


def set_user_status(app, user_id, status):
    if status not in {"approved", "rejected"}:
        raise ValueError("Invalid status.")
    with _connect(app) as connection:
        connection.execute(
            "UPDATE users SET status = ? WHERE id = ? AND role = 'user'",
            (status, user_id),
        )


def delete_user(app, user_id):
    with _connect(app) as connection:
        connection.execute("DELETE FROM users WHERE id = ? AND role = 'user'", (user_id,))
