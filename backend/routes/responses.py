from flask import Response, jsonify


def api_error(code: str, message: str, status: int) -> tuple[Response, int]:
    return jsonify(
        {"success": False, "error": {"code": code, "message": message}}
    ), status
