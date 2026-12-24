"""Windows behaviour, checked on any OS by simulating Windows: cmd.exe shell, tool text, UTF-8 output."""
import io
import sys
from unittest import mock

import pytest

import collider_cli.tools as T
from collider_cli import cli


class _Stop(Exception):
    pass


def test_shell_runs_without_bash_on_windows(tmp_path):
    seen = {}

    def fake_popen(args, **kw):
        seen["args"], seen["kw"] = args, kw
        raise _Stop

    with mock.patch.object(T.os, "name", "nt"), mock.patch.object(T.subprocess, "Popen", side_effect=fake_popen):
        with pytest.raises(_Stop):
            T.run_shell_command("echo hi", str(tmp_path), 5)
    assert seen["args"] == "echo hi" and seen["kw"].get("shell") is True
    assert "start_new_session" not in seen["kw"]


def test_shell_uses_bash_on_posix(tmp_path):
    if T.os.name != "posix":
        pytest.skip("posix only")
    r = T.run_shell_command("echo $((2+3))", str(tmp_path), 10)
    assert "5" in str(r.get("stdout"))


def test_terminal_tool_names_cmd_exe_on_windows():
    with mock.patch.object(T.os, "name", "nt"):
        reg = T.ToolRegistry()
        T.register_builtin_tools(reg)
        desc = reg.get("terminal").description
    assert "Windows cmd.exe" in desc and "bash" not in desc


def test_cli_reconfigures_non_utf8_stdout():
    class S(io.TextIOWrapper):
        pass
    raw = io.BytesIO()
    s = S(raw, encoding="cp1252")
    with mock.patch.object(sys, "stdout", s), mock.patch.object(sys, "stderr", s):
        try:
            cli.main(["--version"])
        except SystemExit:
            pass
        assert s.encoding.lower().replace("-", "") == "utf8"


@pytest.mark.parametrize("cmd,want", [
    ('echo hi > C:\\Windows\\x.txt', ['C:\\Windows\\x.txt']),
    ('copy /y a.txt "C:\\temp dir\\b.txt"', ['C:\\temp dir\\b.txt']),
    ('del /q C:\\x.txt', ['C:\\x.txt']),
    ('type nul > ..\\out.txt', ['..\\out.txt']),
    ('robocopy src D:\\backup /e', ['D:\\backup']),
    ('MOVE a.txt ..\\b.txt', ['a.txt', '..\\b.txt']),
    ('dir /s & echo ok', []),
])
def test_shell_write_targets_on_windows(cmd, want):
    import collider_cli.agent as A
    with mock.patch.object(A.os, "name", "nt"):
        assert A.shell_write_targets(cmd) == want


def test_shell_write_targets_posix_unchanged():
    import collider_cli.agent as A
    if A.os.name != "posix":
        pytest.skip("posix only")
    assert A.shell_write_targets("echo x > /tmp/a && cp a b/c") == ["/tmp/a", "b/c"]
