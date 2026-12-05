import os
import subprocess

import start


class _FakeProcess:
    def __init__(self, pid, exit_code=None):
        self.pid = pid
        self.exit_code = exit_code
        self.signals = []
        self.terminated = False
        self.killed = False

    def poll(self):
        return self.exit_code

    def send_signal(self, value):
        self.signals.append(value)
        self.exit_code = 0

    def terminate(self):
        self.terminated = True
        self.exit_code = 0

    def wait(self, timeout=None):
        if self.exit_code is None:
            self.exit_code = 0
        return self.exit_code

    def kill(self):
        self.killed = True
        self.exit_code = -9


def test_process_options_isolate_children_for_group_shutdown(tmp_path):
    options = start._process_options(tmp_path)
    assert options["cwd"] == str(tmp_path)
    if os.name == "nt":
        assert options["creationflags"] == subprocess.CREATE_NEW_PROCESS_GROUP
    else:
        assert options["start_new_session"] is True


def test_unexpected_streamlit_exit_stops_flask(monkeypatch, tmp_path):
    flask = _FakeProcess(101)
    streamlit = _FakeProcess(102, exit_code=0)
    launched = []

    def fake_popen(command, **options):
        launched.append((command, options))
        return (flask, streamlit)[len(launched) - 1]

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)
    result = start._run(tmp_path)

    assert result == 1
    assert launched[0][0][-1] == str(tmp_path / "run.py")
    assert launched[1][0][-3:] == [
        "streamlit",
        "run",
        str(tmp_path / "app.py"),
    ]
    assert launched[0][1]["cwd"] == str(tmp_path)
    assert flask.exit_code == 0


def test_unexpected_flask_exit_stops_streamlit(monkeypatch, tmp_path):
    flask = _FakeProcess(111, exit_code=2)
    streamlit = _FakeProcess(112)
    launched = []

    def fake_popen(_command, **_options):
        process = (flask, streamlit)[len(launched)]
        launched.append(process)
        return process

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)

    assert start._run(tmp_path) == 2
    assert streamlit.exit_code == 0


def test_keyboard_interrupt_stops_both_services(monkeypatch, tmp_path):
    flask = _FakeProcess(201)
    streamlit = _FakeProcess(202)
    launched = []

    def fake_popen(_command, **_options):
        process = (flask, streamlit)[len(launched)]
        launched.append(process)
        return process

    def interrupt(_delay):
        raise KeyboardInterrupt

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(start.time, "sleep", interrupt)

    assert start._run(tmp_path) == 0
    assert flask.exit_code == 0
    assert streamlit.exit_code == 0


def test_windows_ctrl_break_uses_keyboard_interrupt_cleanup(monkeypatch, tmp_path):
    if os.name != "nt":
        return

    flask = _FakeProcess(211)
    streamlit = _FakeProcess(212)
    launched = []
    installed_handlers = []

    def fake_popen(_command, **_options):
        process = (flask, streamlit)[len(launched)]
        launched.append(process)
        return process

    def install_handler(signum, handler):
        installed_handlers.append((signum, handler))

    def interrupt(_delay):
        raise KeyboardInterrupt

    monkeypatch.setattr(start.subprocess, "Popen", fake_popen)
    monkeypatch.setattr(start.signal, "signal", install_handler)
    monkeypatch.setattr(start.time, "sleep", interrupt)

    assert start._run(tmp_path) == 0
    assert installed_handlers == [
        (start.signal.SIGBREAK, start.signal.default_int_handler)
    ]
    assert flask.exit_code == 0
    assert streamlit.exit_code == 0


def test_streamlit_start_failure_stops_started_flask(monkeypatch, tmp_path):
    flask = _FakeProcess(301)
    calls = []

    def fail_second_start(_command, **_options):
        calls.append(True)
        if len(calls) == 1:
            return flask
        raise OSError("simulated Streamlit launch failure")

    monkeypatch.setattr(start.subprocess, "Popen", fail_second_start)

    assert start._run(tmp_path) == 1
    assert flask.exit_code == 0
