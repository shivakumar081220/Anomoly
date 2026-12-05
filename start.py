"""Run the Flask backend and Streamlit frontend as one supervised command."""

import os
import signal
import subprocess
import sys
import time
from pathlib import Path


POLL_INTERVAL_SECONDS = 0.25
SHUTDOWN_TIMEOUT_SECONDS = 10


def _process_options(project_root):
    options = {"cwd": str(project_root)}
    if os.name == "nt":
        options["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        options["start_new_session"] = True
    return options


def _stop_processes(processes):
    stopping = []
    for name, process in reversed(processes):
        if process.poll() is not None:
            continue

        try:
            if os.name == "nt":
                process.send_signal(signal.CTRL_BREAK_EVENT)
            else:
                os.killpg(process.pid, signal.SIGTERM)
        except (AttributeError, OSError, ValueError):
            process.terminate()
        stopping.append((name, process))

    deadline = time.monotonic() + SHUTDOWN_TIMEOUT_SECONDS
    for name, process in stopping:
        try:
            process.wait(timeout=max(0, deadline - time.monotonic()))
        except subprocess.TimeoutExpired:
            print("{} did not stop in time; terminating it.".format(name), flush=True)
            process.kill()
            process.wait()


def _run(project_root=None):
    root = Path(project_root or Path(__file__).resolve().parent).resolve()
    python = sys.executable
    options = _process_options(root)
    processes = []

    if os.name == "nt" and hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, signal.default_int_handler)

    try:
        flask = subprocess.Popen(
            [python, str(root / "run.py")],
            **options
        )
        processes.append(("Flask", flask))
        print(
            "Flask started (PID {}).".format(flask.pid),
            flush=True,
        )

        streamlit = subprocess.Popen(
            [
                python,
                "-m",
                "streamlit",
                "run",
                str(root / "app.py"),
            ],
            **options
        )
        processes.append(("Streamlit", streamlit))
        print(
            "Streamlit started in the foreground (PID {}). Press Ctrl+C to stop both.".format(
                streamlit.pid
            ),
            flush=True,
        )
        flask_host = os.environ.get("FLASK_HOST", "127.0.0.1")
        flask_port = os.environ.get("FLASK_PORT", "5000")
        streamlit_host = os.environ.get("STREAMLIT_SERVER_ADDRESS", "localhost")
        streamlit_port = os.environ.get("STREAMLIT_SERVER_PORT", "8501")
        print(
            "Flask: http://{}:{} · Streamlit: http://{}:{}".format(
                flask_host,
                flask_port,
                streamlit_host,
                streamlit_port,
            ),
            flush=True,
        )

        while True:
            for name, process in processes:
                exit_code = process.poll()
                if exit_code is not None:
                    print(
                        "{} exited unexpectedly with code {}. Stopping the other service.".format(
                            name,
                            exit_code,
                        ),
                        flush=True,
                    )
                    return exit_code or 1
            time.sleep(POLL_INTERVAL_SECONDS)
    except KeyboardInterrupt:
        print("\nCtrl+C received; stopping Flask and Streamlit.", flush=True)
        return 0
    except OSError as error:
        print("Could not start both services: {}".format(error), file=sys.stderr)
        return 1
    finally:
        _stop_processes(processes)


def main():
    return _run()


if __name__ == "__main__":
    raise SystemExit(main())
