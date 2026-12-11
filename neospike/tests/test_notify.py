"""The psmux worker notify tool ships inside the package in English, and the system prompt points at it."""
from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

from neospike import NeospikeProvider
from neospike.tests.support_provider import ThreeTopicEmbedder

PACKAGED = Path(__file__).resolve().parents[1] / "tools" / "neospike_notify.py"
ORIGINAL = Path("D:/claude/src/tools/hermes_psmux_notify.py")
HANGUL = re.compile("[\uac00-\ud7a3]")
HELP_TIMEOUT_S = 30
SANITIZE_CASES = [("plain text", 200), ("a\x1b[31mred\x07\tb\n c", 200), ("x" * 300, 200), ("short limit text", 5),
                  ("\x9b C1 \x7f DEL", 200), ("", 200)]
OSC9_CASES = [("Hermes", "Turn complete"), ("4;1;50", ""), ("", ""), ("Title", "body\x07with\x1bescape")]
SCREEN_CASES = [
    ["> prompt", "Working... (esc to interrupt)"],
    ["Pick one", "❯ 1. Yes", "  2. No", "Enter to select · Esc to cancel"],
    ["output", "· done \uc624\ud6c4 3:12", "1 shell still running"],
    ["output", "· done PM 3:12"],
    ["output", "2 shells running"],
    ["all quiet", ">"],
    [],
]


def _load(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_packaged_tool_exists_and_is_english():
    assert PACKAGED.is_file()
    assert HANGUL.findall(PACKAGED.read_text(encoding="utf-8-sig")) == []


@pytest.mark.parametrize("args", [["--help"], ["wait", "--help"], ["send", "--help"]])
def test_help_runs(args):
    done = subprocess.run([sys.executable, str(PACKAGED), *args], capture_output=True, text=True,
                          timeout=HELP_TIMEOUT_S)
    assert done.returncode == 0, done.stderr


def test_system_prompt_points_at_the_packaged_tool():
    block = NeospikeProvider(embedder=ThreeTopicEmbedder()).system_prompt_block()
    for phrase in (PACKAGED.as_posix(), "wait", "--sig-dir", "send"):
        assert phrase in block


@pytest.mark.skipif(not ORIGINAL.is_file(), reason="original tool not on this machine")
def test_behaviour_matches_the_original():
    original, packaged = _load(ORIGINAL, "hpn_original"), _load(PACKAGED, "hpn_packaged")
    for text, limit in SANITIZE_CASES:
        assert packaged.sanitize(text, limit) == original.sanitize(text, limit)
    for title, body in OSC9_CASES:
        assert packaged.osc9(title, body) == original.osc9(title, body)
    for lines in SCREEN_CASES:
        assert packaged.screen_state(lines) == original.screen_state(lines)


SIGNAL_POLL = "0.05"
SHORT_TIMEOUT_MIN = "0.003"      # about 0.2 seconds
LONG_TIMEOUT_MIN = "0.5"
WRITE_DELAY_S = 0.2
CHILD_SLEEP = "import time; time.sleep(0.5)"
CHILD_LONG_SLEEP = "import time; time.sleep(30)"


@pytest.fixture(name="hpn")
def fixture_hpn():
    return _load(PACKAGED, "hpn_packaged_signal")


def _wait(hpn, capsys, *args):
    code = hpn.main(["wait", *args, "--poll", SIGNAL_POLL])
    return code, capsys.readouterr().out.strip()


class _DelayedSignal:
    """Writes a signal file after a short delay, from another thread."""

    def __init__(self, path: Path, kind: str):
        self.path, self.kind = path, kind

    def __call__(self):
        import time
        time.sleep(WRITE_DELAY_S)
        self.path.write_text(self.kind, encoding="utf-8")


@pytest.mark.parametrize("kind", ["stop", "notify"])
def test_signal_writes_the_session_file(hpn, monkeypatch, tmp_path, capsys, kind):
    monkeypatch.setenv("CC_SIGNAL_DIR", str(tmp_path / "sig"))
    monkeypatch.setenv("CC_SESSION", "w1")
    assert hpn.main(["signal", kind]) == 0
    assert (tmp_path / "sig" / "w1").read_text(encoding="utf-8") == kind
    assert capsys.readouterr().out == ""


def test_signal_defaults_to_claude_name(hpn, monkeypatch, tmp_path):
    monkeypatch.setenv("CC_SIGNAL_DIR", str(tmp_path))
    monkeypatch.delenv("CC_SESSION", raising=False)
    assert hpn.main(["signal", "stop"]) == 0
    assert (tmp_path / "claude").read_text(encoding="utf-8") == "stop"


def test_signal_bad_kind_still_exits_zero(hpn, monkeypatch, tmp_path, capsys):
    monkeypatch.setenv("CC_SIGNAL_DIR", str(tmp_path))
    assert hpn.main(["signal", "bogus"]) == 0
    assert list(tmp_path.iterdir()) == [] and capsys.readouterr().out == ""


@pytest.mark.parametrize("kind, expected", [("stop", "DONE x"), ("notify", "ASK x")])
def test_wait_signal_only_reads_existing_signal(hpn, tmp_path, capsys, kind, expected):
    (tmp_path / "x").write_text(kind, encoding="utf-8")
    code, out = _wait(hpn, capsys, "x", "--signal-only", "--keep-old", "--sig-dir", str(tmp_path),
                      "--timeout-min", LONG_TIMEOUT_MIN)
    assert (code, out) == (0, expected)


def test_wait_signal_only_drops_old_signal_and_times_out(hpn, tmp_path, capsys):
    (tmp_path / "x").write_text("stop", encoding="utf-8")
    code, out = _wait(hpn, capsys, "x", "--signal-only", "--sig-dir", str(tmp_path), "--timeout-min",
                      SHORT_TIMEOUT_MIN)
    assert (code, out) == (1, "TIMEOUT x")


def test_wait_signal_only_sees_signal_written_while_waiting(hpn, tmp_path, capsys):
    import threading
    writer = threading.Thread(target=_DelayedSignal(tmp_path / "x", "stop"))
    writer.start()
    try:
        code, out = _wait(hpn, capsys, "x", "--signal-only", "--sig-dir", str(tmp_path), "--timeout-min",
                          LONG_TIMEOUT_MIN)
    finally:
        writer.join()
    assert (code, out) == (0, "DONE x")


def test_wait_without_psmux_falls_back_to_signals(hpn, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hpn, "mux_bin", _no_mux)
    (tmp_path / "x").write_text("stop", encoding="utf-8")
    code, out = _wait(hpn, capsys, "x", "--keep-old", "--sig-dir", str(tmp_path), "--timeout-min", LONG_TIMEOUT_MIN)
    assert (code, out) == (0, "DONE x")


def _no_mux():
    return None


def test_wait_pid_done_when_process_exits(hpn, capsys):
    child = subprocess.Popen([sys.executable, "-c", CHILD_SLEEP])
    try:
        code, out = _wait(hpn, capsys, "--pid", str(child.pid), "--timeout-min", LONG_TIMEOUT_MIN)
    finally:
        child.kill()
        child.wait()
    assert (code, out) == (0, f"DONE pid:{child.pid}")


def test_wait_pid_times_out_while_alive(hpn, capsys):
    child = subprocess.Popen([sys.executable, "-c", CHILD_LONG_SLEEP])
    try:
        code, out = _wait(hpn, capsys, "--pid", str(child.pid), "--timeout-min", SHORT_TIMEOUT_MIN)
    finally:
        child.kill()
        child.wait()
    assert (code, out) == (1, f"TIMEOUT pid:{child.pid}")


def test_wait_mixed_name_and_pid_needs_both(hpn, tmp_path, capsys):
    child = subprocess.Popen([sys.executable, "-c", CHILD_SLEEP])
    (tmp_path / "x").write_text("stop", encoding="utf-8")
    try:
        code, out = _wait(hpn, capsys, "x", "--pid", str(child.pid), "--signal-only", "--keep-old", "--sig-dir",
                          str(tmp_path), "--timeout-min", LONG_TIMEOUT_MIN)
    finally:
        child.kill()
        child.wait()
    assert (code, out) == (0, f"DONE x pid:{child.pid}")


def test_wait_needs_a_name_or_pid(hpn):
    with pytest.raises(SystemExit) as exc:
        hpn.main(["wait"])
    assert exc.value.code == 2


def test_rule_covers_signal_and_pid_modes():
    block = NeospikeProvider(embedder=ThreeTopicEmbedder()).system_prompt_block()
    for phrase in ("signal stop|notify", "--signal-only", "--pid", "delegate_task"):
        assert phrase in block


# ── wait over psmux screens (capture, has-session and mux_bin are faked; no real psmux runs) ──

FAKE_MUX = "psmux-fake"
DONE_SCREEN = ["output", "· done 오전 6:41"]
BG_SCREEN = ["output", "· done 오전 6:41 · 1 shell still running"]


def _fake_mux():
    return FAKE_MUX


class _Completed:
    def __init__(self, returncode: int, stdout: str = ""):
        self.returncode, self.stdout = returncode, stdout


class _FakeRun:
    """Stands in for subprocess.run: capture-pane fails `fails` times, then shows `screen`; has-session gives
    `has_code`. Records each psmux subcommand it was called with."""

    def __init__(self, fails: int, screen: str, has_code: int):
        self.fails, self.screen, self.has_code = fails, screen, has_code
        self.calls: list[str] = []

    def __call__(self, cmd, **kwargs):
        self.calls.append(cmd[1])
        if cmd[1] == "has-session":
            return _Completed(self.has_code)
        if self.fails > 0:
            self.fails -= 1
            return _Completed(1)
        return _Completed(0, self.screen)


class _FakeCapture:
    """Stands in for capture(): a fixed screen per session."""

    def __init__(self, screens: dict):
        self.screens = screens

    def __call__(self, exe, session):
        return list(self.screens[session])


def _fake_psmux(hpn, monkeypatch, run: _FakeRun):
    monkeypatch.setattr(hpn.subprocess, "run", run)
    monkeypatch.setattr(hpn, "CAPTURE_RETRY_WAIT", 0)


def test_capture_retries_until_it_succeeds(hpn, monkeypatch):
    run = _FakeRun(fails=2, screen="line one\n\nline two\n", has_code=0)
    _fake_psmux(hpn, monkeypatch, run)
    assert hpn.capture(FAKE_MUX, "s") == ["line one", "line two"]
    assert run.calls == ["capture-pane"] * 3


def test_capture_failure_on_live_session_is_skipped_not_gone(hpn, monkeypatch, tmp_path, capsys):
    run = _FakeRun(fails=10 ** 6, screen="", has_code=0)
    _fake_psmux(hpn, monkeypatch, run)
    monkeypatch.setattr(hpn, "mux_bin", _fake_mux)
    assert hpn.capture(FAKE_MUX, "s") == []
    assert run.calls == ["capture-pane"] * 3 + ["has-session"]
    code, out = _wait(hpn, capsys, "s", "--sig-dir", str(tmp_path), "--timeout-min", SHORT_TIMEOUT_MIN)
    assert (code, out) == (1, "TIMEOUT s")


def test_capture_failure_on_missing_session_is_gone(hpn, monkeypatch, tmp_path, capsys):
    _fake_psmux(hpn, monkeypatch, _FakeRun(fails=10 ** 6, screen="", has_code=1))
    monkeypatch.setattr(hpn, "mux_bin", _fake_mux)
    code, out = _wait(hpn, capsys, "s", "--sig-dir", str(tmp_path), "--timeout-min", LONG_TIMEOUT_MIN)
    assert (code, out) == (3, "GONE s (no psmux session)")


@pytest.mark.parametrize("screen, expected", [(BG_SCREEN, "DONE s (background shell still running)"),
                                              (DONE_SCREEN, "DONE s")])
def test_wait_done_notes_a_background_shell(hpn, monkeypatch, tmp_path, capsys, screen, expected):
    monkeypatch.setattr(hpn, "mux_bin", _fake_mux)
    monkeypatch.setattr(hpn, "capture", _FakeCapture({"s": screen}))
    (tmp_path / "s").write_text("stop", encoding="utf-8")
    code, out = _wait(hpn, capsys, "s", "--keep-old", "--sig-dir", str(tmp_path), "--timeout-min", LONG_TIMEOUT_MIN)
    assert (code, out) == (0, expected)


def test_wait_done_line_only_finishes_after_idle_polls(hpn, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hpn, "mux_bin", _fake_mux)
    monkeypatch.setattr(hpn, "capture", _FakeCapture({"s": BG_SCREEN}))
    code, out = _wait(hpn, capsys, "s", "--sig-dir", str(tmp_path), "--timeout-min", LONG_TIMEOUT_MIN)
    assert (code, out) == (0, "DONE s (background shell still running)")


def test_wait_several_sessions_name_the_one_with_a_background_shell(hpn, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(hpn, "mux_bin", _fake_mux)
    monkeypatch.setattr(hpn, "capture", _FakeCapture({"a": DONE_SCREEN, "b": BG_SCREEN}))
    for name in ("a", "b"):
        (tmp_path / name).write_text("stop", encoding="utf-8")
    code, out = _wait(hpn, capsys, "a", "b", "--keep-old", "--sig-dir", str(tmp_path), "--timeout-min",
                      LONG_TIMEOUT_MIN)
    assert (code, out) == (0, "DONE a b (b: background shell still running)")
