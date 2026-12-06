import sqlite3
from contextlib import contextmanager
from typing import Iterator

from flask import Flask, current_app


@contextmanager
def connect(app: Flask | None = None) -> Iterator[sqlite3.Connection]:
    """Open a transactional connection to the configured SQLite database."""
    database_app = app if app is not None else current_app._get_current_object()
    connection = sqlite3.connect(database_app.config["DATABASE_PATH"], timeout=30)
    connection.row_factory = sqlite3.Row
    try:
        connection.execute("PRAGMA foreign_keys=ON")
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()
