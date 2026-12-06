import secrets
import sqlite3
import time

import pytest
from werkzeug.security import check_password_hash

from backend.app import create_app
from backend.config import Config
from backend.services import auth_service, video_service


@pytest.fixture
def auth_app(tmp_path):
    class AuthTestConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        AUTH_REGISTER_MAX_ATTEMPTS = 10
        AUTH_LOGIN_IP_MAX_ATTEMPTS = 10
        AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS = 10

    return create_app(AuthTestConfig)


def _csrf_token(client, path="/login"):
    client.get(path)
    with client.session_transaction() as session:
        return session["_csrf_token"]


def _register(client, username="analyst", email="analyst@example.test"):
    token = _csrf_token(client, "/register")
    return client.post(
        "/register",
        data={
            "username": username,
            "email": email,
            "password": "Secure account password 42!",
            "csrf_token": token,
        },
    )


def _login(client, email="analyst@example.test"):
    token = _csrf_token(client)
    response = client.post(
        "/login",
        data={
            "email": email,
            "password": "Secure account password 42!",
            "csrf_token": token,
        },
    )
    if response.status_code == 302:
        client.get("/dashboard")
        with client.session_transaction() as session:
            client.environ_base["HTTP_X_CSRF_TOKEN"] = session["_csrf_token"]
    return response


def test_registration_hashes_password_and_returns_no_hash(auth_app):
    client = auth_app.test_client()
    response = _register(client)
    assert response.status_code == 302
    assert response.headers["Location"].endswith("/login?registered=1")

    with sqlite3.connect(auth_app.config["DATABASE_PATH"]) as connection:
        username, email, password_hash = connection.execute(
            "SELECT username, email, password_hash FROM users"
        ).fetchone()
    assert username == "analyst"
    assert email == "analyst@example.test"
    assert password_hash != "Secure account password 42!"
    assert check_password_hash(password_hash, "Secure account password 42!")


def test_registration_rejects_duplicate_account_invalid_email_and_weak_password(
    auth_app,
):
    client = auth_app.test_client()
    assert _register(client).status_code == 302
    duplicate = _register(client, "other-analyst", "analyst@example.test")
    assert duplicate.status_code == 409
    assert "password_hash" not in duplicate.get_data(as_text=True)

    token = _csrf_token(client, "/register")
    invalid_email = client.post(
        "/register",
        data={
            "username": "valid-user",
            "email": "not-an-email",
            "password": "Secure account password 42!",
            "csrf_token": token,
        },
    )
    assert invalid_email.status_code == 400
    assert b"valid email" in invalid_email.data

    weak_password = client.post(
        "/register",
        data={
            "username": "valid-user",
            "email": "valid@example.test",
            "password": "password",
            "csrf_token": token,
        },
    )
    assert weak_password.status_code == 400
    assert b"12 and 128" in weak_password.data


def test_login_logout_and_session_account_payload(auth_app):
    client = auth_app.test_client()
    assert _register(client).status_code == 302
    second_client = auth_app.test_client()
    assert _login(second_client).status_code == 302
    token = _csrf_token(client)
    incorrect = client.post(
        "/login",
        data={
            "email": "analyst@example.test",
            "password": "incorrect password",
            "csrf_token": token,
        },
    )
    assert incorrect.status_code == 401
    assert b"Email or password is incorrect" in incorrect.data

    successful = _login(client)
    assert successful.status_code == 302
    account = client.get("/api/auth/me")
    assert account.status_code == 200
    assert account.json["data"]["email"] == "analyst@example.test"
    assert "password_hash" not in account.json["data"]
    assert "Secure account password" not in account.get_data(as_text=True)

    logged_out = client.post("/logout")
    assert logged_out.status_code == 302
    assert client.get("/api/auth/me").status_code == 401
    assert second_client.get("/api/auth/me").status_code == 401
    assert client.get("/dashboard").status_code == 302


def test_authentication_default_deny_and_csrf_protection(auth_app):
    anonymous = auth_app.test_client()
    assert anonymous.get("/api/videos/history").status_code == 401
    dashboard = anonymous.get("/dashboard")
    assert dashboard.status_code == 302
    assert dashboard.headers["Location"].endswith("/login")
    assert anonymous.get("/api/health").status_code == 200
    headers = anonymous.get("/login").headers
    assert headers["X-Content-Type-Options"] == "nosniff"
    assert headers["X-Frame-Options"] == "DENY"
    assert "Content-Security-Policy" in headers
    assert "Access-Control-Allow-Origin" not in headers

    assert anonymous.post("/register", data={}).status_code == 400
    assert anonymous.post("/api/auth/logout").status_code == 401

    client = auth_app.test_client()
    assert _register(client).status_code == 302
    assert _login(client).status_code == 302
    client.environ_base.pop("HTTP_X_CSRF_TOKEN")
    assert client.post("/api/auth/logout").status_code == 400


def test_inactive_accounts_are_logged_out_and_cannot_sign_in(auth_app):
    client = auth_app.test_client()
    assert _register(client).status_code == 302
    assert _login(client).status_code == 302
    with client.session_transaction() as session:
        user_id = session["user_id"]
    with sqlite3.connect(auth_app.config["DATABASE_PATH"]) as connection:
        connection.execute("UPDATE users SET is_active = 0 WHERE id = ?", (user_id,))

    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/logout").status_code == 302
    failed_login = client.post(
        "/login",
        data={
            "email": "analyst@example.test",
            "password": "Secure account password 42!",
            "csrf_token": _csrf_token(client),
        },
    )
    assert failed_login.status_code == 401


def test_login_rate_limit_returns_retry_after(tmp_path):
    class RateLimitConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        AUTH_LOGIN_IP_MAX_ATTEMPTS = 2
        AUTH_LOGIN_IP_WINDOW_SECONDS = 900
        AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS = 10

    app = create_app(RateLimitConfig)
    client = app.test_client()
    token = _csrf_token(client)
    for _ in range(2):
        response = client.post(
            "/login",
            data={
                "email": "missing@example.test",
                "password": "wrong password",
                "csrf_token": token,
            },
        )
        assert response.status_code == 401
    limited = client.post(
        "/login",
        data={
            "email": "missing@example.test",
            "password": "wrong password",
            "csrf_token": token,
        },
    )
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) > 0
    app.extensions["live_monitor_manager"].shutdown()


def test_registration_rate_limit_returns_retry_after(tmp_path):
    class RegistrationRateLimitConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        AUTH_REGISTER_MAX_ATTEMPTS = 1
        AUTH_REGISTER_WINDOW_SECONDS = 3600

    app = create_app(RegistrationRateLimitConfig)
    client = app.test_client()
    assert _register(client).status_code == 302
    token = _csrf_token(client, "/register")
    limited = client.post(
        "/register",
        data={
            "username": "second-user",
            "email": "second@example.test",
            "password": "Secure second account 42!",
            "csrf_token": token,
        },
    )
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) > 0
    app.extensions["live_monitor_manager"].shutdown()


def test_production_requires_secret_and_sets_secure_session_cookie(tmp_path):
    with pytest.raises(RuntimeError, match="FLASK_SECRET_KEY"):
        create_app({"ENVIRONMENT": "production", "SECRET_KEY": None})
    key = secrets.token_urlsafe(48)
    class ProductionConfig(Config):
        ENVIRONMENT = "production"
        SECRET_KEY = key
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")

    app = create_app(ProductionConfig)
    assert app.config["SESSION_COOKIE_SECURE"] is True
    assert "Strict-Transport-Security" in app.test_client().get("/api/health").headers
    app.extensions["live_monitor_manager"].shutdown()


def test_permanent_session_expires(tmp_path):
    class ExpiringSessionConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(tmp_path / "history.sqlite3")
        PERMANENT_SESSION_LIFETIME_SECONDS = 1

    app = create_app(ExpiringSessionConfig)
    client = app.test_client()
    assert _register(client).status_code == 302
    assert _login(client).status_code == 302
    time.sleep(2.1)
    assert client.get("/api/videos/history").status_code == 401
    app.extensions["live_monitor_manager"].shutdown()


def test_legacy_analyses_migrate_without_becoming_owned(tmp_path):
    database_path = tmp_path / "legacy.sqlite3"
    legacy_id = "00000000-0000-0000-0000-000000000001"
    with sqlite3.connect(str(database_path)) as connection:
        connection.execute(
            """
            CREATE TABLE analyses (
                id TEXT PRIMARY KEY,
                filename TEXT NOT NULL,
                original_relpath TEXT NOT NULL,
                processed_relpath TEXT,
                status TEXT NOT NULL,
                progress_stage TEXT,
                duration REAL NOT NULL,
                width INTEGER NOT NULL,
                height INTEGER NOT NULL,
                fps REAL NOT NULL,
                result_json TEXT,
                error_message TEXT,
                processing_seconds REAL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            INSERT INTO analyses (
                id, filename, original_relpath, status, duration, width, height,
                fps, created_at, updated_at
            ) VALUES (?, 'legacy.mp4', 'uploads/legacy.mp4', 'completed',
                      1, 320, 240, 24, '2024-01-01', '2024-01-01')
            """,
            (legacy_id,),
        )

    class MigrationConfig(Config):
        TESTING = True
        STORAGE_DIR = str(tmp_path / "storage")
        UPLOAD_DIR = str(tmp_path / "storage" / "uploads")
        PROCESSED_DIR = str(tmp_path / "storage" / "processed")
        CLIPS_DIR = str(tmp_path / "storage" / "clips")
        TEMP_DIR = str(tmp_path / "storage" / "temp")
        DATABASE_PATH = str(database_path)

    app = create_app(MigrationConfig)
    user = auth_service.register_user(
        "new-owner",
        "new-owner@example.test",
        "Secure migration password 42!",
        app,
    )
    migrated = video_service.get_analysis(legacy_id, app)
    assert migrated["owner_id"] is None
    assert video_service.list_analyses(app=app, owner_id=user["id"]) == []
    with sqlite3.connect(str(database_path)) as connection:
        columns = {
            row[1] for row in connection.execute("PRAGMA table_info(analyses)")
        }
        assert "owner_id" in columns
        foreign_keys = connection.execute("PRAGMA foreign_key_list(analyses)").fetchall()
    assert any(row[2] == "users" for row in foreign_keys)
    app.extensions["live_monitor_manager"].shutdown()
