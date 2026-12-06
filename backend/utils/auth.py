import hmac
import secrets

from flask import request, session


def csrf_token():
    token = session.get("_csrf_token")
    if not token:
        token = secrets.token_urlsafe(32)
        session["_csrf_token"] = token
    return token


def csrf_request_is_valid():
    expected = session.get("_csrf_token")
    supplied_tokens = (
        request.headers.get("X-CSRF-Token"),
        request.form.get("csrf_token"),
    )
    return isinstance(expected, str) and any(
        isinstance(supplied, str) and hmac.compare_digest(expected, supplied)
        for supplied in supplied_tokens
    )
