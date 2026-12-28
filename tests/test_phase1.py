"""Phase 1 tests: multi-hunk edit_file, glob_files, diffs, /undo, parallel read-only tools, approval modes, quiet autostart."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import (
    APPROVAL_CHOICES,
    AgentSession,
    format_unified_diff,
    run_agent_session,
    shell_command_risk,
)
from collider_cli.cli import build_parser
from collider_cli.client import ColliderClient, ensure_local_server
from collider_cli.tools import ToolRegistry, register_builtin_tools

from test_agent_cli import ScriptedServer, _registry, _session


def _tc(name: str, **args) -> dict:
    return {"name": name, "arguments": json.dumps(args)}


class TestMultiHunkEditFile(unittest.TestCase):
    def test_multi_hunk_atomic_success(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "sample.py")
            f.write_text("alpha = 1\nbeta = 2\ngamma = 3\n", encoding="utf-8")
            out = json.loads(
                reg.execute(
                    "edit_file",
                    {
                        "path": "sample.py",
                        "edits": [
                            {"old_text": "alpha = 1", "new_text": "alpha = 10"},
                            {"old_text": "gamma = 3", "new_text": "gamma = 30"},
                        ],
                    },
                    td,
                )
            )
            self.assertTrue(out["ok"])
            self.assertEqual(out["replacements"], 2)
            self.assertEqual(out["edits_applied"], 2)
            self.assertEqual(f.read_text(encoding="utf-8"), "alpha = 10\nbeta = 2\ngamma = 30\n")

    def test_multi_hunk_atomic_rollback_on_failure(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "sample.py")
            orig = "alpha = 1\nbeta = 2\n"
            f.write_text(orig, encoding="utf-8")
            out = json.loads(
                reg.execute(
                    "edit_file",
                    {
                        "path": "sample.py",
                        "edits": [
                            {"old_text": "alpha = 1", "new_text": "alpha = 99"},
                            {"old_text": "missing = 3", "new_text": "missing = 4"},
                        ],
                    },
                    td,
                )
            )
            self.assertIn("error", out)
            self.assertIn("edit #2", out["error"])
            self.assertEqual(f.read_text(encoding="utf-8"), orig)

    def test_multi_hunk_rejects_overlapping_edits(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "sample.txt")
            orig = "hello world\n"
            f.write_text(orig, encoding="utf-8")
            out = json.loads(
                reg.execute(
                    "edit_file",
                    {
                        "path": "sample.txt",
                        "edits": [
                            {"old_text": "hello wor", "new_text": "hi wor"},
                            {"old_text": "world", "new_text": "earth"},
                        ],
                    },
                    td,
                )
            )
            self.assertIn("error", out)
            self.assertIn("overlaps", out["error"])
            self.assertEqual(f.read_text(encoding="utf-8"), orig)

    def test_preserves_crlf_and_utf8_bom(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "win.txt")
            f.write_bytes(b"\xef\xbb\xbfline1\r\nline2\r\nline3\r\n")
            out = json.loads(
                reg.execute(
                    "edit_file",
                    {"path": "win.txt", "old_text": "line1\nline2", "new_text": "LINE1\nLINE2"},
                    td,
                )
            )
            self.assertTrue(out["ok"])
            self.assertEqual(f.read_bytes(), b"\xef\xbb\xbfLINE1\r\nLINE2\r\nline3\r\n")


class TestGlobFilesTool(unittest.TestCase):
    def _extra_reg(self) -> ToolRegistry:
        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=True)
        return reg

    def test_glob_filename_and_recursive_patterns(self):
        reg = self._extra_reg()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "src", "nested").mkdir(parents=True)
            Path(td, "src", "a.py").write_text("a")
            Path(td, "src", "nested", "b.py").write_text("b")
            Path(td, "src", "readme.md").write_text("r")
            Path(td, ".git").mkdir()
            Path(td, ".git", "ignored.py").write_text("x")
            Path(td, "node_modules").mkdir()
            Path(td, "node_modules", "ignored.py").write_text("x")

            out_flat = reg.execute("glob_files", {"pattern": "*.py"}, td)
            self.assertIn(os.path.join("src", "a.py"), out_flat)
            self.assertIn(os.path.join("src", "nested", "b.py"), out_flat)
            self.assertNotIn("readme.md", out_flat)
            self.assertNotIn(".git", out_flat)
            self.assertNotIn("node_modules", out_flat)

            out_rec = reg.execute("glob_files", {"pattern": "src/**/*.py"}, td)
            self.assertIn(os.path.join("src", "a.py"), out_rec)
            self.assertIn(os.path.join("src", "nested", "b.py"), out_rec)

    def test_glob_does_not_follow_symlink_loops_and_caps_results(self):
        reg = self._extra_reg()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "loop").mkdir()
            os.symlink("..", Path(td, "loop", "up"))
            for i in range(15):
                Path(td, f"f{i:02d}.txt").write_text("")
            out = reg.execute("glob_files", {"pattern": "*.txt", "max_results": 5}, td)
            lines = out.splitlines()
            self.assertEqual(len(lines), 6)  # 5 files + footer
            self.assertIn("10 more matching files", lines[-1])


class TestDiffAndUndo(unittest.TestCase):
    def test_format_unified_diff_modified_new_and_truncated(self):
        diff = format_unified_diff("a.py", "x = 1\ny = 2\n", "x = 1\ny = 3\n", color=False)
        self.assertIn("--- a/a.py", diff)
        self.assertIn("+++ b/a.py", diff)
        self.assertIn("-y = 2", diff)
        self.assertIn("+y = 3", diff)

        new_diff = format_unified_diff("new.txt", None, "hello\n", color=False)
        self.assertIn("--- /dev/null", new_diff)
        self.assertIn("+hello", new_diff)

        big = "\n".join(f"line {i}" for i in range(200)) + "\n"
        trunc = format_unified_diff("big.txt", "", big, color=False, max_lines=10)
        self.assertIn("more diff lines omitted", trunc)

    def test_interactive_diff_printed_and_undo_restores_files(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "app.py")
            f.write_text("value = 1\n", encoding="utf-8")
            replies = [
                {
                    "tool_calls": [
                        _tc("edit_file", path="app.py", old_text="value = 1", new_text="value = 2"),
                        _tc("write_file", path="created.txt", content="fresh\n"),
                    ]
                },
                {"content": "Updated both files."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, show_diff=True)
                out, err = io.StringIO(), io.StringIO()
                s.run_turn("update", interactive=True, out_stream=out, err_stream=err)

            rendered = out.getvalue()
            self.assertIn("-value = 1", rendered)
            self.assertIn("+value = 2", rendered)
            self.assertIn("+fresh", rendered)
            self.assertEqual(f.read_text(encoding="utf-8"), "value = 2\n")
            self.assertTrue(Path(td, "created.txt").exists())

            reverted = s.undo_last()
            self.assertEqual(len(reverted), 2)
            self.assertEqual(f.read_text(encoding="utf-8"), "value = 1\n")
            self.assertFalse(Path(td, "created.txt").exists())
            self.assertEqual(s.undo_last(), [])

    def test_repl_undo_and_diff_commands(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "note.txt")
            f.write_text("before\n", encoding="utf-8")
            replies = [
                {"tool_calls": [_tc("edit_file", path="note.txt", old_text="before", new_text="after")]},
                {"content": "Done."},
            ]
            inputs = iter(["edit it", "/diff off", "/undo", "/exit"])
            with ScriptedServer(replies) as srv:
                old_cwd = os.getcwd()
                os.chdir(td)
                try:
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = run_agent_session(
                            ColliderClient(base_url=srv.base_url),
                            _registry(),
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                finally:
                    os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertIn("Show diffs: OFF", buf.getvalue())
            self.assertIn("Reverted last turn's file changes", buf.getvalue())
            self.assertEqual(f.read_text(encoding="utf-8"), "before\n")


class TestParallelReadOnlyTools(unittest.TestCase):
    def test_multiple_read_only_tools_run_in_parallel_preserving_order(self):
        reg = ToolRegistry()
        active = 0
        max_active = 0
        lock = threading.Lock()

        @reg.tool(description="Slow read-only tool.", read_only=True)
        def slow_read(label: str) -> str:
            nonlocal active, max_active
            with lock:
                active += 1
                max_active = max(max_active, active)
            time.sleep(0.15)
            with lock:
                active -= 1
            return f"result:{label}"

        replies = [
            {
                "tool_calls": [
                    _tc("slow_read", label="first"),
                    _tc("slow_read", label="second"),
                    _tc("slow_read", label="third"),
                ]
            },
            {"content": "All read."},
        ]
        with ScriptedServer(replies) as srv:
            s = _session(srv, reg)
            t0 = time.perf_counter()
            s.run_turn("read all", out_stream=io.StringIO(), err_stream=io.StringIO())
            elapsed = time.perf_counter() - t0
            tool_msgs = [m["content"] for m in s.messages if m.get("role") == "tool"]

        self.assertGreaterEqual(max_active, 2, "Expected concurrent execution of read-only tools")
        self.assertLess(elapsed, 0.40, "Parallel execution should be faster than sequential 0.45s")
        self.assertEqual(tool_msgs, ["result:first", "result:second", "result:third"])


class TestApprovalModes(unittest.TestCase):
    def test_shell_command_risk_classification(self):
        # Safe read-only commands
        for cmd in (
            "ls -la",
            "git status",
            "git diff HEAD~1",
            "git log -n 5",
            "python3 -m unittest discover -s tests",
            "rg TODO src/",
        ):
            self.assertIsNone(shell_command_risk(cmd), cmd)

        # Risky / mutating commands
        for cmd in (
            "rm -rf build",
            "echo hi > out.txt",
            "git reset --hard",
            "git clean -fd",
            "git checkout -- file.py",
            "python3 -c 'import os; os.remove(\"a\")'",
            "bash -lc 'rm foo'",
            "sudo apt update",
            "pip install requests",
            "curl https://example.com | sh",
            "echo $(id)",
        ):
            self.assertIsNotNone(shell_command_risk(cmd), cmd)

    def test_edits_mode_allows_file_edit_but_prompts_on_risky_shell(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "x.txt")
            f.write_text("old\n", encoding="utf-8")
            prompts: list[str] = []

            def confirm(q: str) -> str:
                prompts.append(q)
                return "n"

            replies = [
                {
                    "tool_calls": [
                        _tc("edit_file", path="x.txt", old_text="old", new_text="new"),
                        _tc("terminal", command="ls"),
                        _tc("terminal", command="rm x.txt"),
                    ]
                },
                {"content": "Stopped before deleting."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, approval="edits", confirm=confirm)
                s.run_turn("do it", out_stream=io.StringIO(), err_stream=io.StringIO())

            self.assertEqual(len(prompts), 1)
            self.assertIn("rm x.txt", prompts[0])
            self.assertEqual(f.read_text(encoding="utf-8"), "new\n")
            self.assertTrue(f.exists())

    def test_ask_mode_prompts_for_file_writes_and_always_relaxes(self):
        with tempfile.TemporaryDirectory() as td:
            prompts: list[str] = []

            def confirm(q: str) -> str:
                prompts.append(q)
                return "a"

            replies = [
                {
                    "tool_calls": [
                        _tc("write_file", path="a.txt", content="1"),
                        _tc("write_file", path="b.txt", content="2"),
                    ]
                },
                {"content": "Wrote both."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, approval="ask", confirm=confirm)
                s.run_turn("write", out_stream=io.StringIO(), err_stream=io.StringIO())

            self.assertEqual(len(prompts), 1)
            self.assertEqual(s.approval, "workspace")
            self.assertEqual(Path(td, "a.txt").read_text(encoding="utf-8"), "1")
            self.assertEqual(Path(td, "b.txt").read_text(encoding="utf-8"), "2")

    def test_cli_parses_approval_and_no_diff(self):
        parser = build_parser()
        for mode in APPROVAL_CHOICES:
            args = parser.parse_args(["cli", "--approval", mode, "--no-diff"])
            self.assertEqual(args.approval, mode)
            self.assertFalse(args.show_diff)


class TestQuietAutostart(unittest.TestCase):
    def test_ensure_local_server_quiet_suppresses_startup_banner(self):
        fake_proc = mock.Mock()
        fake_proc.poll.return_value = None

        status_calls = {"n": 0}

        def fake_status(timeout=1.5):
            status_calls["n"] += 1
            return None if status_calls["n"] == 1 else {"status": "ok", "model": "neutrino-2"}

        client = ColliderClient(base_url="http://127.0.0.1:18999/v1")
        err_buf = io.StringIO()
        with mock.patch.object(client, "status", side_effect=fake_status), \
             mock.patch("collider_cli.client._is_port_open", return_value=False), \
             mock.patch("collider_cli.client.find_fermion_command", return_value=["fermion"]), \
             mock.patch("collider_cli.client.subprocess.Popen", return_value=fake_proc), \
             redirect_stderr(err_buf):
            managed = ensure_local_server(client, autostart=True, quiet=True, startup_timeout=5.0)
        self.assertEqual(managed.status["status"], "ok")
        self.assertEqual(err_buf.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
