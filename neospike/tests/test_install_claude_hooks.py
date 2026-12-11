"""install.py merges the notify tool's Stop/Notification signal hooks into a scratch Claude Code settings.json,
keeps every other hook and key, and --uninstall takes only its own hooks back out."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from neospike.tests.test_install_check import _install_module

BOM = b"\xef\xbb\xbf"
OTHER_STOP = "pwsh -NoProfile -File C:/hooks/cc_signal.ps1 stop"
OTHER_HOOK = {"type": "command", "command": OTHER_STOP}
OLD_SCRIPT = "C:/old/hermes/plugins/neospike/tools/neospike_notify.py"


@pytest.fixture(name="install")
def fixture_install(tmp_path, monkeypatch):
    module = _install_module()
    monkeypatch.setattr(module, "CLAUDE_SETTINGS_PATH", tmp_path / "claude" / "settings.json")
    return module


@pytest.fixture(name="home")
def fixture_home(tmp_path, monkeypatch):
    monkeypatch.delenv("NEOSPIKE_INFERENCE_HOME", raising=False)
    home = tmp_path / "hermes"
    home.mkdir()
    return home


def _settings(install) -> Path:
    return install.CLAUDE_SETTINGS_PATH


def _load(install) -> dict:
    return json.loads(_settings(install).read_text(encoding="utf-8-sig"))


def _write(install, data: dict, bom: bool = False, newline: str = "\n") -> bytes:
    path = _settings(install)
    path.parent.mkdir(parents=True, exist_ok=True)
    raw = (BOM if bom else b"") + json.dumps(data, indent=2).replace("\n", newline).encode("utf-8") + b"\n"
    path.write_bytes(raw)
    return raw


def _commands(data: dict, event: str) -> list[str]:
    return [hook["command"] for group in data.get("hooks", {}).get(event, []) for hook in group["hooks"]]


def _ours(install, home: Path, kind: str) -> str:
    return install.claude_hook_command(home, kind)


def test_command_uses_the_installed_copy_and_the_provider_launcher(install, home):
    command = _ours(install, home, "stop")
    script = (home / "plugins" / "neospike" / "tools" / "neospike_notify.py").as_posix()
    assert command == f'{install.NOTIFY_LAUNCHER} "{script}" signal stop'
    provider_source = (Path(install.__file__).parent / "neospike" / "provider.py").read_text(encoding="utf-8-sig")
    assert 'NOTIFY_LAUNCHER = "py -3" if sys.platform == "win32" else "python3"' in provider_source
    assert f'/ "{install.NOTIFY_TOOL_FOLDER}" / "{install.NOTIFY_TOOL_NAME}"' in provider_source


def test_missing_file_is_created_with_one_hook_each(install, home, capsys):
    assert install.apply_claude_hooks(home) == "registered"
    data = _load(install)
    assert _commands(data, "Stop") == [_ours(install, home, "stop")]
    assert _commands(data, "Notification") == [_ours(install, home, "notify")]
    assert data["hooks"]["Stop"][0]["hooks"][0]["type"] == "command"
    assert f"Claude Code Stop/Notification hooks registered in {_settings(install)}" in capsys.readouterr().out
    assert not _settings(install).with_name("settings.json.neospike-bak").exists()  # nothing to back up


def test_other_hooks_and_keys_stay_and_a_rerun_adds_nothing(install, home, capsys):
    original = {"model": "opus", "hooks": {"Stop": [{"matcher": "", "hooks": [OTHER_HOOK]}],
                                           "PreToolUse": [{"matcher": "Bash", "hooks": [OTHER_HOOK]}]},
                "env": {"A": "1"}}
    raw = _write(install, original)
    assert install.apply_claude_hooks(home) == "registered"
    data = _load(install)
    assert list(data) == ["model", "hooks", "env"] and data["env"] == {"A": "1"} and data["model"] == "opus"
    assert data["hooks"]["PreToolUse"] == original["hooks"]["PreToolUse"]
    assert data["hooks"]["Stop"][0] == original["hooks"]["Stop"][0]
    assert _commands(data, "Stop") == [OTHER_STOP, _ours(install, home, "stop")]
    assert _settings(install).with_name("settings.json.neospike-bak").read_bytes() == raw
    once = _settings(install).read_bytes()
    assert install.apply_claude_hooks(home) == "present"
    assert _settings(install).read_bytes() == once
    assert _commands(_load(install), "Notification") == [_ours(install, home, "notify")]
    assert "Claude Code Stop/Notification hooks already registered in" in capsys.readouterr().out


def test_an_old_path_only_gets_its_command_changed(install, home, capsys):
    old_stop = f'py -3 "{OLD_SCRIPT}" signal stop'
    group = {"matcher": "", "hooks": [OTHER_HOOK, {"type": "command", "command": old_stop, "timeout": 5}]}
    _write(install, {"hooks": {"Stop": [group]}})
    assert install.apply_claude_hooks(home) == "registered"  # Notification was missing
    data = _load(install)
    assert data["hooks"]["Stop"] == [{"matcher": "", "hooks": [
        OTHER_HOOK, {"type": "command", "command": _ours(install, home, "stop"), "timeout": 5}]}]
    _write(install, {"hooks": {"Stop": [group], "Notification": [{"hooks": [
        {"type": "command", "command": f'py -3 "{OLD_SCRIPT}" signal notify'}]}]}})
    assert install.apply_claude_hooks(home) == "updated"
    assert _commands(_load(install), "Notification") == [_ours(install, home, "notify")]
    assert "Claude Code Stop/Notification hooks updated in" in capsys.readouterr().out


@pytest.mark.parametrize("raw", [b"{not json", b"[]", b'{"hooks": []}', b"\xff\xfe"])
def test_unreadable_settings_are_left_alone_with_a_warning(install, home, capsys, raw):
    _settings(install).parent.mkdir(parents=True)
    _settings(install).write_bytes(raw)
    assert install.apply_claude_hooks(home) == "skipped"
    assert _settings(install).read_bytes() == raw
    assert not _settings(install).with_name("settings.json.neospike-bak").exists()
    out = capsys.readouterr().out
    assert out.startswith(f"Warning: {_settings(install)} is ") and "hooks not registered" in out


@pytest.mark.parametrize("newline", ["\n", "\r\n"])
def test_bom_and_newlines_are_kept(install, home, newline):
    _write(install, {"hooks": {"Stop": [{"hooks": [OTHER_HOOK]}]}}, bom=True, newline=newline)
    install.apply_claude_hooks(home)
    raw = _settings(install).read_bytes()
    assert raw.startswith(BOM) and raw.endswith(newline.encode())
    assert raw.count(b"\r\n") == (raw.count(b"\n") if newline == "\r\n" else 0)
    assert b'\n  "hooks": {' in raw.replace(b"\r\n", b"\n")  # two-space indent


def test_profile_home_registers_nothing(install, home, capsys):
    profile = home / "profiles" / "bot"
    profile.mkdir(parents=True)
    assert install.apply_claude_hooks(profile) == "skipped"
    assert not _settings(install).exists()
    assert "Claude Code hooks left to the root home" in capsys.readouterr().out
    assert install.claude_hook_problems(home) != []


def test_dry_run_prints_one_plan_line_and_writes_nothing(install, home, capsys):
    raw = _write(install, {"hooks": {"Stop": [{"hooks": [OTHER_HOOK]}]}})
    assert install.apply_claude_hooks(home, dry_run=True) == "registered"
    assert _settings(install).read_bytes() == raw
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 1 and lines[0].startswith("+ register Claude Code Stop/Notification hooks in")


def test_check_reports_missing_hooks_until_installed(install, home):
    assert len(install.claude_hook_problems(home)) == 1
    install.apply_claude_hooks(home)
    assert install.claude_hook_problems(home) == []


def test_uninstall_removes_only_this_homes_hooks_and_empty_lists(install, home, capsys):
    _write(install, {"model": "opus", "hooks": {
        "Stop": [{"matcher": "", "hooks": [OTHER_HOOK]}],
        "Notification": [{"hooks": [{"type": "command", "command": f'py -3 "{OLD_SCRIPT}" signal notify'}]}],
        "PreToolUse": [{"matcher": "Bash", "hooks": [OTHER_HOOK]}]}})
    install.apply_claude_hooks(home)  # Stop gets ours next to the other; Notification's old path moves to ours
    install.uninstall_claude_hooks(home, dry_run=False)
    data = _load(install)
    assert data == {"model": "opus", "hooks": {"Stop": [{"matcher": "", "hooks": [OTHER_HOOK]}],
                                               "PreToolUse": [{"matcher": "Bash", "hooks": [OTHER_HOOK]}]}}
    assert f"Removed Claude Code hooks of {install.installed_notify_script(home)}" in capsys.readouterr().out
    install.uninstall_claude_hooks(home, dry_run=False)
    assert "Claude Code hooks: none for" in capsys.readouterr().out


def test_uninstall_keeps_another_homes_hooks_and_drops_an_emptied_hooks_key(install, home, tmp_path):
    other_home = tmp_path / "other"
    install.apply_claude_hooks(other_home)
    install.uninstall_claude_hooks(home, dry_run=False)
    assert _commands(_load(install), "Stop") == [_ours(install, other_home, "stop")]
    install.uninstall_claude_hooks(other_home, dry_run=False)
    assert _load(install) == {}


def test_uninstall_dry_run_changes_nothing(install, home, capsys):
    install.apply_claude_hooks(home)
    before = _settings(install).read_bytes()
    capsys.readouterr()
    install.uninstall_claude_hooks(home, dry_run=True)
    assert _settings(install).read_bytes() == before
    assert capsys.readouterr().out.startswith("+ remove Claude Code hooks of")


def test_settings_path_follows_claude_config_dir(tmp_path, monkeypatch):
    module = _install_module()
    monkeypatch.setenv("CLAUDE_CONFIG_DIR", str(tmp_path / "cfg"))
    assert module.claude_settings_path() == tmp_path / "cfg" / "settings.json"
