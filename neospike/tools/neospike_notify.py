#!/usr/bin/env python3
"""neospike_notify — deliver Hermes Agent notifications from inside a psmux pane reliably to the host.

Standard library only. Subcommands:

  emit    send one notification (BEL / OSC 9 / OS toast)
  hook    for Hermes shell hooks: read JSON from stdin, send a notification, then write {} to stdout
  doctor  check psmux settings (bell-action, allow-passthrough) and send a test signal
  wait    wait until workers finish, then print one line DONE/ASK/TIMEOUT/GONE (for Hermes conversation notices):
          psmux sessions (screen + signal), signal files only (--signal-only, or no psmux), or processes (--pid)
  signal  for Claude Code Stop/Notification hooks: write the signal file that wait reads (always exits 0)
  send    put a task (a TASK path or one line) into a psmux worker and confirm it started; with --wait, also wait

Channel selection rules (from research):
  * BEL        : delivered by every psmux build. Always the default channel.
  * OSC 9      : delivered by builds after PR #1068, and only for a 'visible pane'. Terminated with BEL
                 (ConPTY may swallow the ST-terminated wrapper). A body starting with a digit is taken
                 for the progress/cwd variants, so a "title: " prefix is always added.
  * toast      : fallback when the pane is hidden or the tty cannot be written (--toast auto).
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

ESC = "\x1b"
BEL = "\x07"
MAX_BODY = 200
_CTRL = re.compile(r"[\x00-\x1f\x7f-\x9f]+")

EVENT_TEXT = {
    "complete": "Turn complete",
    "approval": "Approval needed",
    "clarify": "Waiting for an answer",
    "error": "Error",
    "end": "Session ended",
    "agent": "Agent complete",
    "worker": "Worker complete",
}
# Look up common keys in order so as not to depend on the hook payload schema.
DETAIL_KEYS = ("command", "question", "prompt", "error", "message", "response", "summary")


# ── String handling ─────────────────────────────────────────────────────────

def sanitize(text: str, limit: int = MAX_BODY) -> str:
    """Remove C0/DEL/C1 control characters. Prevents early sequence termination and escape injection."""
    text = " ".join(_CTRL.sub(" ", str(text)).split())
    return text if len(text) <= limit else text[: limit - 1] + "…"


def osc9(title: str, body: str) -> str:
    msg = sanitize(f"{title}: {body}" if body else title)
    if not msg or msg[0].isdigit():  # keep it from being read as "4;1;50" (progress) or "9;..." (cwd)
        msg = "! " + msg
    return f"{ESC}]9;{msg}{BEL}"


def osc777(title: str, body: str) -> str:
    return f"{ESC}]777;notify;{sanitize(title).replace(';', ',')};{sanitize(body)}{BEL}"


def wrap_passthrough(seq: str) -> str:
    """tmux DCS passthrough. Meaningful only with allow-passthrough on/all."""
    return f"{ESC}Ptmux;{seq.replace(ESC, ESC + ESC)}{ESC}\\"


# ── Terminal output ─────────────────────────────────────────────────────────

def write_tty(data: str) -> bool:
    """Hermes captures a hook's stdout, so write to the console device directly."""
    raw = data.encode("utf-8", "replace")
    try:
        if os.name == "nt":
            with open("CONOUT$", "wb", buffering=0) as f:
                _enable_vt(f.fileno())
                f.write(raw)
        else:
            fd = os.open("/dev/tty", os.O_WRONLY | os.O_NOCTTY)
            try:
                os.write(fd, raw)
            finally:
                os.close(fd)
        return True
    except OSError:
        pass
    for stream in (sys.stderr, sys.stdout):  # fallback when run directly rather than as a hook
        try:
            if stream.isatty():
                stream.buffer.write(raw)
                stream.buffer.flush()
                return True
        except (OSError, AttributeError, ValueError):
            continue
    return False


def _enable_vt(fileno: int) -> None:
    """On a console with VT processing off, escapes print as literal text, so turn it on."""
    try:
        import ctypes
        import msvcrt

        handle = msvcrt.get_osfhandle(fileno)
        mode = ctypes.c_uint32()
        k32 = ctypes.windll.kernel32
        if k32.GetConsoleMode(handle, ctypes.byref(mode)):
            k32.SetConsoleMode(handle, mode.value | 0x0004)
    except Exception:
        pass


# ── psmux queries ───────────────────────────────────────────────────────────

def mux_bin() -> str | None:
    for name in (os.environ.get("PSMUX_BIN"), "psmux", "pmux", "tmux"):
        if name and shutil.which(name):
            return shutil.which(name)
    return None


def mux(*args: str) -> str | None:
    exe = mux_bin()
    if not exe:
        return None
    try:
        out = subprocess.run([exe, *args], capture_output=True, text=True, timeout=3)
        return out.stdout.strip() if out.returncode == 0 else None
    except (OSError, subprocess.SubprocessError):
        return None


def inside_mux() -> bool:
    return bool(os.environ.get("TMUX"))


def pane_visible() -> bool | None:
    """Whether the current pane is visible on screen. None if unknown."""
    pane = os.environ.get("TMUX_PANE")
    if not inside_mux() or not pane:
        return None
    out = mux("display-message", "-p", "-t", pane, "#{window_active}")
    return None if out not in ("0", "1") else out == "1"


# ── OS toast ────────────────────────────────────────────────────────────────

_PS_TOAST = r"""
$ErrorActionPreference = 'Stop'
[Windows.UI.Notifications.ToastNotificationManager, Windows.UI.Notifications, ContentType = WindowsRuntime] | Out-Null
[Windows.Data.Xml.Dom.XmlDocument, Windows.Data.Xml.Dom.XmlDocument, ContentType = WindowsRuntime] | Out-Null
$t = [System.Security.SecurityElement]::Escape($env:HPN_TITLE)
$b = [System.Security.SecurityElement]::Escape($env:HPN_BODY)
$x = New-Object Windows.Data.Xml.Dom.XmlDocument
$x.LoadXml("<toast><visual><binding template='ToastGeneric'><text>$t</text><text>$b</text></binding></visual></toast>")
$id = '{1AC14E77-02E7-4E5D-B744-2EB1AE5198B7}\WindowsPowerShell\v1.0\powershell.exe'
[Windows.UI.Notifications.ToastNotificationManager]::CreateToastNotifier($id).Show([Windows.UI.Notifications.ToastNotification]::new($x))
"""


def toast(title: str, body: str) -> bool:
    title, body = sanitize(title, 60), sanitize(body) or " "
    try:
        if os.name == "nt":
            # WinRT type loading works only in Windows PowerShell 5.1 (not pwsh 7).
            # The text is passed through environment variables to block command injection.
            enc = base64.b64encode(_PS_TOAST.encode("utf-16-le")).decode()
            env = dict(os.environ, HPN_TITLE=title, HPN_BODY=body)
            cmd = ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", enc]
            flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
            return subprocess.run(cmd, env=env, capture_output=True, timeout=10,
                                  creationflags=flags).returncode == 0
        if sys.platform == "darwin":
            script = ("on run argv\ndisplay notification (item 2 of argv) "
                      "with title (item 1 of argv)\nend run")
            cmd = ["osascript", "-e", script, title, body]
        else:
            cmd = ["notify-send", "--", title, body]
        return subprocess.run(cmd, capture_output=True, timeout=10).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


# ── Duplicate suppression ───────────────────────────────────────────────────

def is_duplicate(key: str, window: float) -> bool:
    """Filter out the Hermes built-in bell flag and a hook firing the same event back to back."""
    if window <= 0:
        return False
    path = os.path.join(tempfile.gettempdir(), "neospike_notify.json")
    digest = hashlib.sha1(key.encode("utf-8", "replace")).hexdigest()
    now = time.time()
    try:
        with open(path, encoding="utf-8") as f:
            seen = {k: v for k, v in json.load(f).items() if now - v < 60}
    except (OSError, ValueError, AttributeError):
        seen = {}
    dup = now - seen.get(digest, 0) < window
    seen[digest] = now
    try:
        tmp = f"{path}.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(seen, f)
        os.replace(tmp, path)
    except OSError:
        pass
    return dup


# ── Core logic ──────────────────────────────────────────────────────────────

def notify(title: str, body: str, *, channels: set[str], fmt: str, toast_mode: str,
           wrap: bool, dedupe: float) -> dict:
    result = {"sent": [], "skipped": None}
    if is_duplicate(f"{title}\0{body}", dedupe):
        result["skipped"] = "duplicate"
        return result

    seq = ""
    if "osc" in channels:
        osc = osc777(title, body) if fmt == "osc777" else osc9(title, body)
        seq += wrap_passthrough(osc) if (wrap and inside_mux()) else osc
    if "bell" in channels:
        seq += BEL  # after the OSC: placed before it, some parsers might take it for the OSC terminator
    tty_ok = write_tty(seq) if seq else False
    if tty_ok:
        result["sent"] += sorted(channels & {"osc", "bell"})

    visible = pane_visible()
    want_toast = toast_mode == "always" or (
        toast_mode == "auto" and (not tty_ok or visible is False))
    if want_toast and toast(title, body):
        result["sent"].append("toast")
    result["pane_visible"] = visible
    return result


def detail_from_payload(payload: object) -> str:
    """Find one human-readable line in the payload without assuming a schema."""
    stack, depth = [payload], 0
    while stack and depth < 50:
        depth += 1
        node = stack.pop(0)
        if isinstance(node, dict):
            for key in DETAIL_KEYS:
                val = node.get(key)
                if isinstance(val, str) and val.strip():
                    return val
            stack.extend(v for v in node.values() if isinstance(v, (dict, list)))
        elif isinstance(node, list):
            stack.extend(v for v in node if isinstance(v, (dict, list)))
    return ""


def _parse_iso(ts: str) -> float | None:
    from datetime import datetime
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except (TypeError, ValueError):
        return None


def _is_human_prompt(row: dict) -> bool:
    """Whether a Claude Code transcript row is a request a person sent (not a tool result, meta row or slash command)."""
    if row.get("type") != "user" or row.get("isMeta") or row.get("isSidechain"):
        return False
    content = (row.get("message") or {}).get("content")
    if isinstance(content, str):
        return not content.lstrip().startswith(("<local-command", "<command-name>", "<command-message>"))
    if isinstance(content, list):
        kinds = {c.get("type") for c in content if isinstance(c, dict)}
        return "text" in kinds and "tool_result" not in kinds
    return False


def _transcript_start(path: str, chunk: int = 1 << 20) -> float | None:
    """Read the transcript file from the end to find the time of the last human request."""
    try:
        with open(path, "rb") as f:
            f.seek(0, os.SEEK_END)
            end, tail = f.tell(), b""
            while end > 0:
                start = max(0, end - chunk)
                f.seek(start)
                buf = f.read(end - start) + tail
                lines = buf.split(b"\n")
                tail = lines.pop(0) if start > 0 else b""
                for raw in reversed(lines):
                    try:
                        row = json.loads(raw)
                    except ValueError:
                        continue
                    if isinstance(row, dict) and _is_human_prompt(row):
                        return _parse_iso(row.get("timestamp", ""))
                end = start
    except OSError:
        pass
    return None


def work_seconds(payload: object) -> float | None:
    """Work time in seconds. Hermes subagents give duration_ms, Claude Code is timed from the transcript. None if unknown."""
    if not isinstance(payload, dict):
        return None
    extra = payload.get("extra")
    for node in (payload, extra if isinstance(extra, dict) else {}):
        ms = node.get("duration_ms")
        if isinstance(ms, (int, float)) and ms > 0:
            return ms / 1000.0
    tp = payload.get("transcript_path")
    if isinstance(tp, str) and tp:
        t0 = _transcript_start(tp)
        if t0 is not None:
            return max(0.0, time.time() - t0)
    return None


def find_cwd(payload: object) -> str:
    if isinstance(payload, dict):
        for key in ("cwd", "working_directory", "workdir"):
            if isinstance(payload.get(key), str):
                return payload[key]
    return os.getcwd()


# ── Waiting for worker completion (for Hermes conversation notices) ─────────
# A Hermes conversation only receives a 'background command finished' notice. So wait blocks until the workers
# finish, prints one result line (DONE/ASK/TIMEOUT/GONE) and exits -> launched as terminal(background=true,
# notify=true), the notice reaches the conversation.
# Completion: once a Stop hook (cc_signal.ps1) signal file has been received, do not wait for a new signal again;
# watch only the screen. Signal files are deleted when read, so waiting for a signal again after a failed screen
# check would hang forever (a completion was once missed for 30 minutes).
# Without a signal it is also done when a '· done AM/PM' line (without still running) is visible and the screen
# stays quiet for --idle-polls consecutive polls.

BUSY = re.compile(r"esc to interrupt|Waiting for|\d+ shells?\b|\d+ monitors?\b|still running|background agent|"
                  r"general-purpose|explorer")
ASK_TAIL = re.compile(r"Enter to select|Esc to cancel")
ASK_WIDE = re.compile(r"❯ 1\.|Do you want to proceed")
# The Korean-locale AM/PM words are written as escapes so this source stays ASCII/English.
DONE_LINE = re.compile("· done (\uc624\uc804|\uc624\ud6c4|AM|PM)")


# Under load one capture-pane call took about 3 s, and a 5 s limit misread live sessions as GONE.
CAPTURE_TIMEOUT = 20       # limit of one capture-pane or has-session call (seconds)
CAPTURE_TRIES = 3          # capture-pane attempts before checking whether the session exists
CAPTURE_RETRY_WAIT = 1.0   # pause between capture-pane attempts (seconds)
BG_TAIL = 8                # last screen lines searched for a background shell when a session finishes
BG_NOTE = "background shell still running"


def _capture_once(exe: str, session: str) -> list[str] | None:
    """One capture-pane call: non-blank screen lines, or None if it failed."""
    try:
        out = subprocess.run([exe, "capture-pane", "-t", session, "-p"], capture_output=True,
                             encoding="utf-8", errors="replace", timeout=CAPTURE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return None
    if out.returncode != 0:
        return None
    return [ln for ln in out.stdout.splitlines() if ln.strip()]


def session_exists(exe: str, session: str) -> bool:
    """Check with has-session. If the check itself fails, assume the session exists (avoids a false GONE)."""
    try:
        out = subprocess.run([exe, "has-session", "-t", session], capture_output=True, timeout=CAPTURE_TIMEOUT)
    except (OSError, subprocess.SubprocessError):
        return True
    return out.returncode == 0


def capture(exe: str, session: str) -> list[str] | None:
    """Non-blank lines of the session screen. None only if the session is really gone; [] after a transient
    failure (mux() uses the locale encoding and garbles non-ASCII text, hence a separate function)."""
    for attempt in range(CAPTURE_TRIES):
        if attempt:
            time.sleep(CAPTURE_RETRY_WAIT)
        lines = _capture_once(exe, session)
        if lines is not None:
            return lines
    return [] if session_exists(exe, session) else None


def background_running(lines: list[str]) -> bool:
    """Whether the end of a finished session's screen still shows a background shell, monitor or agent."""
    return any(BUSY.search(ln) for ln in lines[-BG_TAIL:])


def screen_state(lines: list[str]) -> str:
    """ask / busy / idle"""
    if any(ASK_TAIL.search(ln) for ln in lines[-3:]) or any(ASK_WIDE.search(ln) for ln in lines[-25:]):
        return "ask"
    tail = lines[-8:]
    if any("esc to interrupt" in ln for ln in tail):
        return "busy"
    # If a background shell the worker started outlives its turn, "1 shell still running" stays visible -> a done
    # line means it has finished
    if any(DONE_LINE.search(ln) for ln in tail):
        return "idle"
    if any(BUSY.search(ln) for ln in tail):
        return "busy"
    return "idle"


def take_signal(sig_dir: str, session: str) -> str | None:
    """Read and delete the signal file kind (stop/notify etc.). None if there is none."""
    path = os.path.join(sig_dir, session)
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            kind = re.sub(r"[^a-z]", "", f.read())
        os.remove(path)
        return kind
    except OSError:
        return None


SIGNAL_STOP, SIGNAL_NOTIFY = "stop", "notify"
SIGNAL_KINDS = (SIGNAL_STOP, SIGNAL_NOTIFY)
SIGNAL_DEFAULT_NAME = "claude"
STILL_ACTIVE = 259                            # GetExitCodeProcess code of a running process
PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
ERROR_ACCESS_DENIED = 5


def default_sig_dir() -> str:
    return os.environ.get("CC_SIGNAL_DIR") or os.path.join(os.path.expanduser("~"), ".claude", "cc_signals")


def write_signal(kind: str) -> str:
    """Write <CC_SIGNAL_DIR>/<CC_SESSION> with the kind, atomically. Returns the path."""
    sig_dir = os.path.expandvars(os.path.expanduser(default_sig_dir()))
    os.makedirs(sig_dir, exist_ok=True)
    path = os.path.join(sig_dir, os.environ.get("CC_SESSION") or SIGNAL_DEFAULT_NAME)
    tmp = f"{path}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        f.write(kind)
    os.replace(tmp, path)
    return path


def _pid_alive_windows(pid: int) -> bool:
    import ctypes
    from ctypes import wintypes

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.OpenProcess.restype = wintypes.HANDLE
    k32.OpenProcess.argtypes = (wintypes.DWORD, wintypes.BOOL, wintypes.DWORD)
    k32.GetExitCodeProcess.argtypes = (wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD))
    k32.CloseHandle.argtypes = (wintypes.HANDLE,)
    handle = k32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
    if not handle:
        return ctypes.get_last_error() == ERROR_ACCESS_DENIED  # exists but belongs to someone else
    try:
        code = wintypes.DWORD()
        if not k32.GetExitCodeProcess(handle, ctypes.byref(code)):
            return False
        return code.value == STILL_ACTIVE
    finally:
        k32.CloseHandle(handle)


def pid_alive(pid: int) -> bool:
    """Whether the process is still running. A pid that does not exist counts as finished."""
    if pid <= 0:
        return False
    if os.name == "nt":
        return _pid_alive_windows(pid)
    try:  # reap our own exited child, otherwise its zombie looks alive
        if os.waitpid(pid, os.WNOHANG)[0] == pid:
            return False
    except (ChildProcessError, OSError):
        pass
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


class Waiter:
    """Waits for psmux sessions (screen + Stop signal), signal-file-only sessions, and processes (--pid)."""

    def __init__(self, a: argparse.Namespace, exe: str | None):
        self.a = a
        self.exe = exe
        self.signal_only = exe is None or bool(getattr(a, "signal_only", False))
        self.sig_dir = os.path.expandvars(os.path.expanduser(a.sig_dir))
        self.pids = {f"pid:{p}": p for p in (getattr(a, "pid", None) or [])}
        self.sessions = list(a.sessions)
        self.targets = self.sessions + [k for k in self.pids if k not in self.sessions]
        self.pending = list(self.targets)
        self.got = {s: False for s in self.sessions}
        self.idle_run = {s: 0 for s in self.sessions}
        self.background: set[str] = set()   # sessions that finished with a background shell still on screen

    def step(self, s: str) -> str | None:
        """Look at one target once. Return the result line if waiting should end."""
        if s in self.pids:
            if not pid_alive(self.pids[s]):
                self.pending.remove(s)
            return None
        if self.signal_only:
            return self.step_signal(s)
        return self.step_screen(s)

    def step_signal(self, s: str) -> str | None:
        """Signal file only: stop -> finished, notify (before any stop) -> ASK."""
        kind = take_signal(self.sig_dir, s)
        if kind == SIGNAL_STOP:
            self.pending.remove(s)
        elif kind == SIGNAL_NOTIFY:
            return f"ASK {s}"
        return None

    def step_screen(self, s: str) -> str | None:
        lines = capture(self.exe, s)
        if lines is None:
            return f"GONE {s} (no psmux session)"
        if not lines:  # transient capture failure: skip this turn without touching the state or idle count
            return None
        state = screen_state(lines)
        if state == "ask":
            return f"ASK {s}"
        if not self.got[s] and state == "idle" and take_signal(self.sig_dir, s) == "stop":
            self.got[s] = True
        self.idle_run[s] = self.idle_run[s] + 1 if state == "idle" else 0
        done_line = any(DONE_LINE.search(ln) for ln in lines[-12:])
        if (self.got[s] and self.idle_run[s] >= 1) or (done_line and self.idle_run[s] >= self.a.idle_polls):
            self.pending.remove(s)
            if background_running(lines):  # the finish rule stays; the result line tells the work is not all over
                self.background.add(s)
        return None

    def done_line(self, names: list[str]) -> str:
        """'DONE <names>', with a note on the sessions that finished with a background shell still running."""
        line = f"DONE {' '.join(names)}"
        bg = [n for n in names if n in self.background]
        if not bg:
            return line
        if len(names) == 1:
            return f"{line} ({BG_NOTE})"
        return f"{line} ({' '.join(bg)}: {BG_NOTE})"

    def run(self) -> tuple[str, int]:
        if not self.a.keep_old:  # so a signal left by an earlier turn does not end it at once; an already finished one is caught by the done line
            for s in self.sessions:
                take_signal(self.sig_dir, s)
        deadline = time.time() + self.a.timeout_min * 60
        while self.pending and time.time() < deadline:
            for s in list(self.pending):
                res = self.step(s)
                if res:
                    return res, 3 if res.startswith("GONE") else 0
                if getattr(self.a, "any", False) and s not in self.pending:  # --any: end at the first finished session
                    rest = " ".join(self.pending)
                    return self.done_line([s]) + (f" (rest unchecked: {rest})" if rest else ""), 0
            if self.pending:
                time.sleep(self.a.poll)
        if self.pending:
            return f"TIMEOUT {' '.join(self.pending)}", 1
        return self.done_line(self.targets), 0


def cmd_wait(a: argparse.Namespace) -> int:
    # Without psmux, session names are waited on through their signal files alone.
    line, code = Waiter(a, mux_bin()).run()
    print(line, flush=True)
    if a.toast == "always":
        toast("Hermes [worker]", line)
    return code


# ── Sending work ────────────────────────────────────────────────────────────
# Same order as send_task.sh: C-u (clear the input line) -> [with --clear: /clear + 4 s] -> text (-l literal) + Enter
# -> every 3 s, up to 3 times, look for 'esc to interrupt' in the last 20 lines (if absent, press Enter once more).

SEND_CLEAR_WAIT = 4.0   # after /clear, until the input box accepts input again (seconds)
SEND_CHECK_WAIT = 3.0   # interval of the start check after sending (seconds)
SEND_TRIES = 3          # number of start checks
SEND_SCROLL = "-20"     # lines to look at in the start check (capture-pane -S)
STARTED = "esc to interrupt"
TASK_MSG = ("[Session start notice] If you need earlier work history or decisions, look them up with neospike-mcp "
            "(by meaning mem_search, by period mem_period / chat_period, exact words chat_search, full text "
            "note_read / chat_read). Now read {task} and proceed.")


def mux_run(exe: str, *args: str) -> bool:
    """Run one psmux command as an argument list without a shell (utf-8). Whether it succeeded."""
    try:
        return subprocess.run([exe, *args], capture_output=True, encoding="utf-8", errors="replace",
                              timeout=5).returncode == 0
    except (OSError, subprocess.SubprocessError):
        return False


def started_count(exe: str, session: str) -> int:
    """Number of 'esc to interrupt' lines on the recent screen (including 20 lines of scrollback). 0 if unreadable."""
    try:
        out = subprocess.run([exe, "capture-pane", "-t", session, "-p", "-S", SEND_SCROLL],
                             capture_output=True, encoding="utf-8", errors="replace", timeout=5)
    except (OSError, subprocess.SubprocessError):
        return 0
    if out.returncode != 0:
        return 0
    return sum(1 for ln in out.stdout.splitlines() if STARTED in ln)


def send_text(exe: str, session: str, text: str, clear: bool) -> tuple[str, int]:
    """Put one line into the session and confirm it started. (result line, exit code)"""
    if not mux_run(exe, "has-session", "-t", session):
        return f"NO SESSION {session}", 2
    mux_run(exe, "send-keys", "-t", session, "C-u")
    if clear:
        mux_run(exe, "send-keys", "-t", session, "-l", "/clear")
        mux_run(exe, "send-keys", "-t", session, "Enter")
        time.sleep(SEND_CLEAR_WAIT)
    mux_run(exe, "send-keys", "-t", session, "-l", text)
    mux_run(exe, "send-keys", "-t", session, "Enter")
    for _ in range(SEND_TRIES):
        time.sleep(SEND_CHECK_WAIT)
        n = started_count(exe, session)
        if n:
            return f"SENT {session} working={n}", 0
        mux_run(exe, "send-keys", "-t", session, "Enter")
    return f"NOT STARTED {session}", 1


def cmd_send(a: argparse.Namespace) -> int:
    exe = mux_bin()
    if not exe:
        print(f"NO SESSION {a.session} (no psmux executable, set PSMUX_BIN)", flush=True)
        return 2
    if (a.task is None) == (a.text is None):
        print("send: give exactly one of a TASK path and --text", file=sys.stderr)
        return 2
    text = sanitize(a.text if a.text is not None else TASK_MSG.format(task=a.task), 4000)
    wait_after = a.wait and not a.quiet
    sig_dir = os.path.expandvars(os.path.expanduser(a.sig_dir))
    if wait_after and not a.keep_old:  # clear before sending, so the stop of a quick answer is not deleted
        take_signal(sig_dir, a.session)
    line, code = send_text(exe, a.session, text, a.clear)
    print(line, flush=True)
    if code != 0 or not wait_after:
        return code
    a.sessions, a.keep_old = [a.session], True
    line, code = Waiter(a, exe).run()
    print(line, flush=True)
    if a.toast == "always":
        toast("Hermes [worker]", line)
    return code


# ── Subcommands ─────────────────────────────────────────────────────────────

def cmd_emit(a: argparse.Namespace) -> int:
    res = notify(a.title, a.body, channels=set(a.channels.split(",")), fmt=a.format,
                 toast_mode=a.toast, wrap=a.wrap, dedupe=a.dedupe)
    if a.verbose:
        print(json.dumps(res, ensure_ascii=False), file=sys.stderr)
    return 0 if res["sent"] or res["skipped"] else 1


def cmd_hook(a: argparse.Namespace) -> int:
    """Never blocks a Hermes turn: swallows exceptions, prints {} and exits with 0."""
    try:
        payload: object = {}
        if not sys.stdin.isatty():
            raw = sys.stdin.read()
            if raw.strip():
                try:
                    payload = json.loads(raw)
                except ValueError:
                    payload = {}
        # Hermes smart approval (automatic decision by an auxiliary LLM) does not wait for a person -> no notice.
        # When the auxiliary LLM hands over to a person (escalate), the hook is called again on the real wait path.
        extra = payload.get("extra") if isinstance(payload, dict) else None
        if isinstance(extra, dict) and extra.get("surface") == "smart":
            sys.stdout.write("{}\n")
            return 0
        # Short work is not announced. If the time is unknown, announce it so nothing is missed.
        if a.min_minutes > 0:
            secs = work_seconds(payload)
            if secs is not None and secs < a.min_minutes * 60:
                sys.stdout.write("{}\n")
                return 0
        project = os.path.basename(os.path.normpath(find_cwd(payload))) or "hermes"
        head = EVENT_TEXT.get(a.event, a.event)
        detail = "" if a.no_detail else detail_from_payload(payload)
        body = f"{head} — {sanitize(detail, 120)}" if detail else head
        notify(f"Hermes [{project}]", body, channels=set(a.channels.split(",")),
               fmt=a.format, toast_mode=a.toast, wrap=a.wrap, dedupe=a.dedupe)
    except Exception as exc:  # noqa: BLE001 - a hook must never fail
        print(f"neospike_notify: {exc}", file=sys.stderr)
    sys.stdout.write("{}\n")
    return 0


def cmd_signal(a: argparse.Namespace) -> int:
    """Claude Code Stop/Notification hook: drain stdin, write the signal file, print nothing, always exit 0."""
    try:
        if sys.stdin is not None and not sys.stdin.isatty():
            sys.stdin.read()
    except (OSError, ValueError):
        pass
    try:
        if a.kind not in SIGNAL_KINDS:
            raise ValueError(f"unknown signal kind {a.kind!r} (use {' or '.join(SIGNAL_KINDS)})")
        write_signal(a.kind)
    except Exception as exc:  # noqa: BLE001 - a hook must never fail
        print(f"neospike_notify signal: {exc}", file=sys.stderr)
    return 0


def cmd_doctor(a: argparse.Namespace) -> int:
    ok = True

    def line(mark: str, text: str) -> None:
        print(f"[{mark}] {text}")

    exe = mux_bin()
    line("OK" if exe else "!!", f"multiplexer executable: {exe or 'not found (set PSMUX_BIN)'}")
    line("OK" if inside_mux() else "--",
         "running inside a psmux session" if inside_mux() else "outside a psmux session (TMUX not set)")
    if exe:
        line("--", f"version: {mux('-V') or 'unknown'}")
        bell = mux("show-options", "-gv", "bell-action")
        if bell == "none":
            ok = False
            line("!!", "bell-action=none -> BEL is blocked. `set -g bell-action any` is needed")
        else:
            line("OK" if bell else "--", f"bell-action={bell or 'unknown (default any)'}")
        pt = mux("show-options", "-gv", "allow-passthrough")
        if pt == "all":
            line("OK", "allow-passthrough=all (passthrough allowed for hidden panes)")
        else:
            line("--", f"allow-passthrough={pt or 'off'} -> hidden panes rely on BEL/toast")
        vis = pane_visible()
        line("--", f"current pane visible: {'unknown' if vis is None else vis}")
    if a.test:
        r = notify("Hermes [doctor]", "Test notification", channels={"bell", "osc"}, fmt="osc9",
                   toast_mode="always", wrap=False, dedupe=0)
        line("OK" if r["sent"] else "!!", f"test channels sent: {', '.join(r['sent']) or 'none'}")
        print("   If you hear only the bell and get no terminal notification, psmux is a build before PR #1068 "
              "(-> use --toast always).")
        ok = ok and bool(r["sent"])
    return 0 if ok else 1


def build_parser() -> argparse.ArgumentParser:
    env = os.environ.get
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--channels", default=env("HPN_CHANNELS", "bell,osc"),
                        help="comma separated: bell,osc (default both). Toasts are controlled by --toast")
    common.add_argument("--format", choices=("osc9", "osc777"), default=env("HPN_FORMAT", "osc9"))
    common.add_argument("--toast", choices=("auto", "always", "never"),
                        default=env("HPN_TOAST", "auto"),
                        help="auto: OS toast only when the pane is hidden or the tty cannot be written")
    common.add_argument("--wrap", action="store_true", default=env("HPN_WRAP") == "1",
                        help="wrap the OSC in tmux DCS passthrough (needs allow-passthrough)")
    common.add_argument("--dedupe", type=float, default=float(env("HPN_DEDUPE", "2")),
                        help="seconds during which the same notification is ignored. 0 turns it off")

    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("emit", parents=[common], help="send one notification")
    e.add_argument("body")
    e.add_argument("--title", default="Hermes")
    e.add_argument("-v", "--verbose", action="store_true")
    e.set_defaults(func=cmd_emit)

    h = sub.add_parser("hook", parents=[common], help="Hermes shell hook (stdin JSON)")
    h.add_argument("--event", default="complete",
                   help="complete|approval|clarify|error|end or any text")
    h.add_argument("--no-detail", action="store_true", help="do not put payload content in the notification")
    h.add_argument("--min-minutes", type=float, default=float(env("HPN_MIN_MINUTES", "0")),
                   help="do not notify when the work took less than this (minutes). 0 turns it off")
    h.set_defaults(func=cmd_hook)

    d = sub.add_parser("doctor", help="check psmux settings")
    d.add_argument("--test", action="store_true", help="send a test notification")
    d.set_defaults(func=cmd_doctor)

    w = sub.add_parser("wait", help="wait until workers finish, then print one line DONE/ASK/TIMEOUT/GONE "
                                    "(launched as a Hermes terminal background+notify job, it notifies the conversation)")
    w.add_argument("sessions", nargs="*",
                   help="psmux session names, or CC_SESSION names with --signal-only (all must finish for DONE)")
    w.add_argument("--signal-only", action="store_true",
                   help="do not look at a screen: stop signal -> done, notify signal -> ASK (automatic without psmux)")
    w.add_argument("--pid", type=int, action="append", default=[],
                   help="also wait until this process exits (repeatable); prints DONE pid:N")
    add_wait_options(w)
    w.set_defaults(func=cmd_wait, channels="")

    sg = sub.add_parser("signal", help="Claude Code Stop/Notification hook: write <CC_SIGNAL_DIR>/<CC_SESSION> "
                                       "with the kind (no output, always exit 0)")
    sg.add_argument("kind", nargs="?", default="", help=" or ".join(SIGNAL_KINDS))
    sg.set_defaults(func=cmd_signal, channels="")

    sd = sub.add_parser("send", help="put a TASK path (with the session start notice) or one --text line into a "
                                     "psmux worker and confirm it started: SENT/NOT STARTED/NO SESSION")
    sd.add_argument("session", help="psmux session name")
    sd.add_argument("task", nargs="?", help="work document path (exactly one of this and --text)")
    sd.add_argument("--text", help="send only this line, without the session start notice")
    sd.add_argument("--clear", action="store_true", help="/clear before sending (waits 4 seconds)")
    sd.add_argument("--quiet", action="store_true",
                    help="short hand-off that only takes an answer: does not wait even with --wait")
    sd.add_argument("--wait", action="store_true", help="after sending, also wait as the wait command does")
    add_wait_options(sd)
    sd.set_defaults(func=cmd_send, channels="")
    return p


def add_wait_options(w: argparse.ArgumentParser) -> None:
    """Wait options shared by wait and send --wait."""
    env = os.environ.get
    w.add_argument("--sig-dir", default=env("CC_SIGNAL_DIR", os.path.join("~", ".claude", "cc_signals")),
                   help="Stop hook signal folder (the CC_SIGNAL_DIR folder if workers were launched with it)")
    w.add_argument("--poll", type=float, default=10, help="screen check interval (seconds)")
    w.add_argument("--idle-polls", type=int, default=3,
                   help="consecutive quiet polls needed to finish on a done line without a signal")
    w.add_argument("--timeout-min", type=float, default=180, help="maximum wait (minutes)")
    w.add_argument("--keep-old", action="store_true", help="do not delete signal files left at start")
    w.add_argument("--any", action="store_true",
                   help="with several sessions, as soon as one finishes print 'DONE <session> (rest unchecked: ...)' "
                        "and exit")
    w.add_argument("--toast", choices=("always", "never"), default="never",
                   help="also show a toast at the end (the Stop hook already shows one, so default never)")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.cmd == "wait" and not args.sessions and not args.pid:
        parser.error("wait: give at least one session name or --pid")
    bad = set(getattr(args, "channels", "").split(",")) - {"bell", "osc", ""}
    if bad:
        print(f"unknown channels: {', '.join(sorted(bad))}", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
