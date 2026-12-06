from flask import (
    Blueprint,
    current_app,
    g,
    jsonify,
    redirect,
    render_template,
    request,
    session,
    url_for,
)

from backend.services import auth_service


auth_routes = Blueprint("auth", __name__)


@auth_routes.route("/register", methods=["GET", "POST"])
def register():
    if getattr(g, "current_user", None) is not None:
        return redirect(url_for("main.dashboard"))
    if request.method == "GET":
        return render_template("register.html")

    remote_key = "register:ip:{}".format(request.remote_addr or "unknown")
    retry_after = auth_service.consume_rate_limit(
        remote_key,
        current_app.config["AUTH_REGISTER_MAX_ATTEMPTS"],
        current_app.config["AUTH_REGISTER_WINDOW_SECONDS"],
    )
    if retry_after is not None:
        response = render_template(
            "register.html",
            error="Too many registration attempts. Try again later.",
        ), 429
        return _with_retry_after(response, retry_after)

    username = request.form.get("username", "")
    email = request.form.get("email", "")
    try:
        auth_service.register_user(
            username,
            email,
            request.form.get("password", ""),
        )
    except auth_service.DuplicateAccountError as error:
        return render_template(
            "register.html",
            error=str(error),
            username=username,
            email=email,
        ), 409
    except auth_service.AuthenticationValidationError as error:
        return render_template(
            "register.html",
            error=str(error),
            username=username,
            email=email,
        ), 400
    return redirect(url_for("auth.login", registered="1"))


@auth_routes.route("/login", methods=["GET", "POST"])
def login():
    if getattr(g, "current_user", None) is not None:
        return redirect(url_for("main.dashboard"))
    if request.method == "GET":
        return render_template(
            "login.html",
            registered=request.args.get("registered") == "1",
            expired=request.args.get("expired") == "1",
        )

    email = request.form.get("email", "")
    ip_key = "login:ip:{}".format(request.remote_addr or "unknown")
    email_value = email.strip().lower() if isinstance(email, str) else ""
    email_key = "login:email:{}".format(email_value[:254])
    limits = (
        (
            ip_key,
            current_app.config["AUTH_LOGIN_IP_MAX_ATTEMPTS"],
            current_app.config["AUTH_LOGIN_IP_WINDOW_SECONDS"],
        ),
        (
            email_key,
            current_app.config["AUTH_LOGIN_ACCOUNT_MAX_ATTEMPTS"],
            current_app.config["AUTH_LOGIN_ACCOUNT_WINDOW_SECONDS"],
        ),
    )
    retries = []
    for key, maximum, window_seconds in limits:
        retry_after = auth_service.consume_rate_limit(
            key,
            maximum,
            window_seconds,
        )
        if retry_after is not None:
            retries.append(retry_after)
    if retries:
        response = render_template(
            "login.html",
            error="Too many sign-in attempts. Try again later.",
            email=email,
        ), 429
        return _with_retry_after(response, max(retries))

    user = auth_service.verify_credentials(email, request.form.get("password", ""))
    if user is None:
        return render_template(
            "login.html",
            error="Email or password is incorrect.",
            email=email,
        ), 401

    auth_service.clear_rate_limit(ip_key)
    auth_service.clear_rate_limit(email_key)
    session.clear()
    session["user_id"] = user["id"]
    session["auth_version"] = user["_session_version"]
    session.permanent = True
    return redirect(url_for("main.dashboard"))


@auth_routes.post("/logout")
def logout():
    auth_service.invalidate_sessions(g.current_user["id"])
    session.clear()
    return redirect(url_for("auth.login"))


@auth_routes.get("/api/auth/me")
def current_account():
    return jsonify({"success": True, "data": g.current_user})


@auth_routes.post("/api/auth/logout")
def api_logout():
    auth_service.invalidate_sessions(g.current_user["id"])
    session.clear()
    return jsonify({"success": True, "data": {"logged_out": True}})


def _with_retry_after(rendered_response, retry_after):
    response, status_code = rendered_response
    response = current_app.make_response(response)
    response.status_code = status_code
    response.headers["Retry-After"] = str(retry_after)
    return response
