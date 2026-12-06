import hashlib
import os
import re
import secrets
import sqlite3
import time
import uuid
from datetime import datetime, timezone
from email.utils import parseaddr

from werkzeug.security import check_password_hash, generate_password_hash

from backend.database import connect as _connect


_USERNAME_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{2,31}$")
_EMAIL_LOCAL_PATTERN = re.compile(r"^[A-Za-z0-9.!#$%&'*+/=?^_`{|}~-]+$")
_DOMAIN_LABEL_PATTERN = re.compile(
    r"^[A-Za-z0-9](?:[A-Za-z0-9-]{0,61}[A-Za-z0-9])?$"
)
_DUMMY_PASSWORD_HASH = generate_password_hash(secrets.token_urlsafe(32))


class AuthenticationValidationError(ValueError):
    pass


class DuplicateAccountError(ValueError):
    pass


def initialize_auth_database(app):
    database_directory = os.path.dirname(app.config["DATABASE_PATH"])
    if database_directory:
        os.makedirs(database_directory, exist_ok=True)
    with _connect(app) as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id TEXT PRIMARY KEY,
                username TEXT NOT NULL COLLATE NOCASE UNIQUE,
                email TEXT NOT NULL COLLATE NOCASE UNIQUE,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                is_active INTEGER NOT NULL DEFAULT 1
                    CHECK (is_active IN (0, 1)),
                session_version INTEGER NOT NULL DEFAULT 0
            )
            """
        )
        columns = {
            row["name"]
            for row in connection.execute("PRAGMA table_info(users)").fetchall()
        }
        if "session_version" not in columns:
            connection.execute(
                "ALTER TABLE users ADD COLUMN session_version INTEGER NOT NULL DEFAULT 0"
            )
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS auth_rate_limits (
                rate_key TEXT PRIMARY KEY,
                attempts INTEGER NOT NULL,
                window_started REAL NOT NULL
            )
            """
        )


def validate_email(value):
    if not isinstance(value, str):
        raise AuthenticationValidationError("Enter a valid email address.")
    email = value.strip()
    if len(email) > 254:
        raise AuthenticationValidationError("Enter a valid email address.")
    parsed_name, parsed_email = parseaddr(email)
    if (
        parsed_name
        or parsed_email != email
        or email.count("@") != 1
    ):
        raise AuthenticationValidationError("Enter a valid email address.")
    local, domain = email.rsplit("@", 1)
    labels = domain.split(".")
    if (
        not local
        or len(local) > 64
        or local.startswith(".")
        or local.endswith(".")
        or ".." in local
        or not _EMAIL_LOCAL_PATTERN.fullmatch(local)
        or len(labels) < 2
        or any(not _DOMAIN_LABEL_PATTERN.fullmatch(label) for label in labels)
        or not re.fullmatch(r"[A-Za-z]{2,63}", labels[-1])
    ):
        raise AuthenticationValidationError("Enter a valid email address.")
    return email.lower()


def validate_username(value):
    if not isinstance(value, str):
        raise AuthenticationValidationError(
            "Username must be 3–32 characters using letters, numbers, dot, dash, or underscore."
        )
    username = value.strip()
    if not _USERNAME_PATTERN.fullmatch(username):
        raise AuthenticationValidationError(
            "Username must be 3–32 characters using letters, numbers, dot, dash, or underscore."
        )
    return username


def validate_password(value):
    if not isinstance(value, str) or not 12 <= len(value) <= 128:
        raise AuthenticationValidationError(
            "Password must be between 12 and 128 characters."
        )
    character_classes = (
        any(character.islower() for character in value),
        any(character.isupper() for character in value),
        any(character.isdigit() for character in value),
        any(not character.isalnum() for character in value),
    )
    if sum(character_classes) < 2:
        raise AuthenticationValidationError(
            "Use at least two character types in your password."
        )
    return value


def register_user(username, email, password, app=None):
    username = validate_username(username)
    email = validate_email(email)
    password = validate_password(password)
    user_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    password_hash = generate_password_hash(password, method="scrypt")
    try:
        with _connect(app) as connection:
            connection.execute(
                """
                INSERT INTO users (
                    id, username, email, password_hash, created_at, updated_at,
                    is_active
                ) VALUES (?, ?, ?, ?, ?, ?, 1)
                """,
                (user_id, username, email, password_hash, now, now),
            )
    except sqlite3.IntegrityError as error:
        raise DuplicateAccountError(
            "An account with that username or email already exists."
        ) from error
    return get_user_by_id(user_id, app)


def verify_credentials(email, password, app=None):
    try:
        normalized_email = validate_email(email)
    except AuthenticationValidationError:
        normalized_email = ""
    with _connect(app) as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE email = ? COLLATE NOCASE",
            (normalized_email,),
        ).fetchone()
    password_value = password if isinstance(password, str) else ""
    password_hash = row["password_hash"] if row is not None else _DUMMY_PASSWORD_HASH
    password_valid = check_password_hash(password_hash, password_value[:128])
    if row is None or not row["is_active"] or not password_valid:
        return None
    user = _public_user(row)
    user["_session_version"] = row["session_version"]
    return user


def get_user_by_id(user_id, app=None, session_version=None):
    if not isinstance(user_id, str):
        return None
    version_clause = " AND session_version = ?" if session_version is not None else ""
    parameters = [user_id]
    if session_version is not None:
        parameters.append(session_version)
    with _connect(app) as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE id = ? AND is_active = 1{}".format(
                version_clause
            ),
            tuple(parameters),
        ).fetchone()
    return _public_user(row)


def invalidate_sessions(user_id, app=None):
    with _connect(app) as connection:
        connection.execute(
            "UPDATE users SET session_version = session_version + 1, "
            "updated_at = ? WHERE id = ?",
            (datetime.now(timezone.utc).isoformat(), user_id),
        )


def consume_rate_limit(key, maximum, window_seconds, app=None):
    if maximum < 1 or window_seconds < 1:
        raise ValueError("Rate-limit settings must be positive")
    rate_key = hashlib.sha256(key.encode("utf-8")).hexdigest()
    now = time.time()
    with _connect(app) as connection:
        connection.execute("BEGIN IMMEDIATE")
        connection.execute(
            "DELETE FROM auth_rate_limits WHERE window_started < ?",
            (now - 86400,),
        )
        row = connection.execute(
            "SELECT attempts, window_started FROM auth_rate_limits WHERE rate_key = ?",
            (rate_key,),
        ).fetchone()
        if row is None or now - row["window_started"] >= window_seconds:
            connection.execute(
                """
                INSERT INTO auth_rate_limits (rate_key, attempts, window_started)
                VALUES (?, 1, ?)
                ON CONFLICT(rate_key) DO UPDATE SET
                    attempts = 1, window_started = excluded.window_started
                """,
                (rate_key, now),
            )
            return None
        if row["attempts"] >= maximum:
            return max(1, int(window_seconds - (now - row["window_started"])))
        connection.execute(
            "UPDATE auth_rate_limits SET attempts = attempts + 1 WHERE rate_key = ?",
            (rate_key,),
        )
    return None


def clear_rate_limit(key, app=None):
    rate_key = hashlib.sha256(key.encode("utf-8")).hexdigest()
    with _connect(app) as connection:
        connection.execute(
            "DELETE FROM auth_rate_limits WHERE rate_key = ?",
            (rate_key,),
        )


def _public_user(row):
    if row is None:
        return None
    return {
        "id": row["id"],
        "username": row["username"],
        "email": row["email"],
        "created_at": row["created_at"],
        "updated_at": row["updated_at"],
        "is_active": bool(row["is_active"]),
    }
