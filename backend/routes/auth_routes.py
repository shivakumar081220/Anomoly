from functools import wraps

from flask import Blueprint, current_app, flash, redirect, render_template, request, session, url_for

from backend.services import auth_service


auth_routes = Blueprint("auth", __name__)


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("auth.login", next=request.path))
        return view(*args, **kwargs)
    return wrapped


def admin_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if "user_id" not in session:
            return redirect(url_for("auth.login", next=request.path))
        if session.get("role") != "admin":
            flash("Administrator access is required.", "error")
            return redirect(url_for("main.dashboard"))
        return view(*args, **kwargs)
    return wrapped


@auth_routes.get("/login")
def login():
    if "user_id" in session:
        if session.get("role") == "admin":
            return redirect(url_for("auth.admin"))
        return redirect(url_for("main.index"))
    return render_template("login.html")


@auth_routes.post("/login")
def login_post():
    email = request.form.get("email", "").strip()
    password = request.form.get("password", "")
    result = auth_service.authenticate(current_app, email, password)
    if result == "pending":
        flash("Your account is waiting for administrator approval.", "error")
        return redirect(url_for("auth.login"))
    if result is None:
        flash("Invalid email or password.", "error")
        return redirect(url_for("auth.login"))
    session["user_id"] = result["id"]
    session["email"] = result["email"]
    session["name"] = result["name"]
    session["role"] = result["role"]
    if result["role"] == "admin":
        return redirect(url_for("auth.admin"))
    next_url = request.args.get("next")
    if next_url and next_url.startswith("/") and not next_url.startswith("//"):
        return redirect(next_url)
    return redirect(url_for("main.index"))


@auth_routes.get("/register")
def register():
    if "user_id" in session:
        return redirect(url_for("main.index"))
    return render_template("register.html")


@auth_routes.post("/register")
def register_post():
    name = request.form.get("name", "").strip()
    email = request.form.get("email", "").strip()
    password = request.form.get("password", "")
    if not name or not email or not password:
        flash("Name, email and password are required.", "error")
        return redirect(url_for("auth.register"))
    if len(password) < 6:
        flash("Password must be at least 6 characters.", "error")
        return redirect(url_for("auth.register"))
    try:
        auth_service.register_user(current_app, name, email, password)
    except ValueError as error:
        flash(str(error), "error")
        return redirect(url_for("auth.register"))
    flash("Registration submitted. Wait for administrator approval.", "success")
    return redirect(url_for("auth.login"))


@auth_routes.get("/logout")
def logout():
    session.clear()
    return redirect(url_for("auth.login"))


@auth_routes.get("/admin")
@admin_required
def admin():
    users = auth_service.list_users(current_app)
    regular_users = [user for user in users if user["role"] == "user"]
    return render_template(
        "admin.html",
        total_users=len(regular_users),
        pending_users=sum(user["status"] == "pending" for user in regular_users),
        approved_users=sum(user["status"] == "approved" for user in regular_users),
        rejected_users=sum(user["status"] == "rejected" for user in regular_users),
        recent_users=regular_users[:5],
    )


@auth_routes.get("/admin/requests")
@admin_required
def admin_requests():
    users = auth_service.list_users(current_app)
    requests = [user for user in users if user["role"] == "user" and user["status"] == "pending"]
    return render_template("admin_requests.html", requests=requests)


@auth_routes.get("/admin/users")
@admin_required
def admin_users():
    users = [user for user in auth_service.list_users(current_app) if user["role"] == "user"]
    return render_template("admin_users.html", users=users)


@auth_routes.post("/admin/users/<int:user_id>/<action>")
@admin_required
def update_user(user_id, action):
    if action in {"approve", "reject"}:
        auth_service.set_user_status(
            current_app,
            user_id,
            "approved" if action == "approve" else "rejected",
        )
    elif action == "delete":
        auth_service.delete_user(current_app, user_id)
    return redirect(url_for("auth.admin_requests"))
