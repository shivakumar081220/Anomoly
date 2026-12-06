import os

from backend.app import app


def main():
    production = os.environ.get("APP_ENV", "development").strip().lower() == "production"
    app.run(
        host=os.environ.get("FLASK_HOST", "127.0.0.1"),
        port=int(os.environ.get("FLASK_PORT", "5000")),
        debug=(
            not production
            and os.environ.get("FLASK_DEBUG", "").lower() == "true"
        ),
        threaded=True,
    )


if __name__ == "__main__":
    main()
