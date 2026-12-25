"""Phase 9 tests: pre-apply diff approval, managed background processes (/ps, /kill), /commit, /theme --save & /config, tool shimmer."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import _ToolShimmer, run_agent_session
from collider_cli.client import ColliderClient
from collider_cli.theme import get_theme
from collider_cli.tools import (
    ToolRegistry,
    clean_terminal_text,
    get_background_manager,
    preview_edit_file,
    register_builtin_tools,
)

from test_agent_cli import ScriptedServer, _registry, _session


def _tc(name: str, **args) -> dict:
    return {"name": name, "arguments": json.dumps(args)}


def _git(cwd: Path, *args: str) -> str:
    proc = subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        },
    )
    return proc.stdout


class TestPreApplyDiffApproval(unittest.TestCase):
    def test_preview_edit_file_does_not_modify_disk(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "mod.py")
            f.write_text("a = 1\nb = 2\n", encoding="utf-8")
            lbl, bef, aft = preview_edit_file(
                {"path": "mod.py", "edits": [{"old_text": "a = 1", "new_text": "a = 10"}]},
                td,
            )
            self.assertEqual(lbl, "mod.py")
            self.assertEqual(bef, "a = 1\nb = 2\n")
            self.assertEqual(aft, "a = 10\nb = 2\n")
            self.assertEqual(f.read_text(encoding="utf-8"), "a = 1\nb = 2\n")

    def test_ask_mode_shows_diff_before_confirm_and_respects_decline(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "app.py")
            f.write_text("x = 1\n", encoding="utf-8")
            seen_before_confirm: list[str] = []
            out = io.StringIO()

            def confirm(q: str) -> str:
                seen_before_confirm.append(out.getvalue())
                return "n"

            replies = [
                {"tool_calls": [_tc("edit_file", path="app.py", old_text="x = 1", new_text="x = 42")]},
                {"content": "Okay, skipped edit."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, approval="ask", show_diff=True, confirm=confirm)
                s.run_turn("change x", interactive=True, out_stream=out, err_stream=io.StringIO())

            self.assertEqual(len(seen_before_confirm), 1)
            self.assertIn("-x = 1", seen_before_confirm[0])
            self.assertIn("+x = 42", seen_before_confirm[0])
            self.assertEqual(f.read_text(encoding="utf-8"), "x = 1\n")


class TestBackgroundProcesses(unittest.TestCase):
    def tearDown(self):
        get_background_manager().stop_all()

    def test_start_read_and_stop_process_tools(self):
        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=True)
        with tempfile.TemporaryDirectory() as td:
            st = json.loads(
                reg.execute(
                    "start_process",
                    {"command": "python3 -u -c 'import time; print(\"ready-bg\", flush=True); time.sleep(30)'"},
                    td,
                )
            )
            self.assertTrue(st["ok"])
            bg_id = st["id"]
            # Wait briefly for stdout line to arrive
            out = {}
            for _ in range(25):
                out = json.loads(reg.execute("read_process", {"id": bg_id}, td))
                if "ready-bg" in out.get("output", ""):
                    break
                time.sleep(0.05)
            self.assertTrue(out["running"])
            self.assertIn("ready-bg", out["output"])

            stopped = json.loads(reg.execute("stop_process", {"id": bg_id}, td))
            self.assertTrue(stopped["stopped"])
            after = json.loads(reg.execute("read_process", {"id": bg_id}, td))
            self.assertFalse(after["running"])

    def test_repl_ps_and_kill_commands(self):
        mgr = get_background_manager()
        info = mgr.start("python3 -c 'import time; time.sleep(30)'", ".")
        bg_id = info["id"]
        try:
            with ScriptedServer([]) as srv:
                inputs = iter(["/ps", f"/kill {bg_id}", "/exit"])
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
            self.assertEqual(rc, 0)
            txt = buf.getvalue()
            self.assertIn(bg_id, txt)
            self.assertIn("RUNNING", txt)
            self.assertIn(f"Stopped {bg_id}", txt)
        finally:
            mgr.stop_all()


class TestCommitAndConfigCommands(unittest.TestCase):
    def test_repl_commit_drafts_message_and_commits_on_confirm(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td, "repo")
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            (repo / "hello.py").write_text("print('v1')\n", encoding="utf-8")
            _git(repo, "add", "hello.py")
            _git(repo, "commit", "-m", "Initial commit")
            (repo / "hello.py").write_text("print('v2')\n", encoding="utf-8")

            with ScriptedServer([{"content": "Update greeting to v2"}]) as srv:
                old_cwd = os.getcwd()
                os.chdir(repo)
                try:
                    inputs = iter(["/commit", "y", "/exit"])
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf), mock.patch.dict(
                        os.environ,
                        {
                            "GIT_AUTHOR_NAME": "Test",
                            "GIT_AUTHOR_EMAIL": "test@example.com",
                            "GIT_COMMITTER_NAME": "Test",
                            "GIT_COMMITTER_EMAIL": "test@example.com",
                        },
                    ):
                        rc = run_agent_session(
                            ColliderClient(base_url=srv.base_url),
                            _registry(),
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                finally:
                    os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertIn("Update greeting to v2", buf.getvalue())
            log_out = _git(repo, "log", "-n", "1", "--format=%s").strip()
            self.assertEqual(log_out, "Update greeting to v2")

    def test_theme_save_and_config_set_preserve_existing_profiles(self):
        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            cfg_file = xdg / "collider" / "config.json"
            cfg_file.parent.mkdir(parents=True)
            cfg_file.write_text(json.dumps({"profiles": {"ollama": {"model": "qwen3:8b"}}}), encoding="utf-8")

            with ScriptedServer([]) as srv, mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                inputs = iter(["/theme ocean --save", "/config set effort high", "/config", "/exit"])
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
            self.assertEqual(rc, 0)
            saved = json.loads(cfg_file.read_text(encoding="utf-8"))
            self.assertEqual(saved["theme"], "ocean")
            self.assertEqual(saved["effort"], "high")
            self.assertEqual(saved["profiles"]["ollama"]["model"], "qwen3:8b")


class TestToolShimmer(unittest.TestCase):
    def test_tool_shimmer_renders_and_restores_line(self):
        buf = io.StringIO()
        sh = _ToolShimmer(buf, "terminal(pytest)", enabled=True, theme=get_theme("cyberpunk"))
        sh.start()
        time.sleep(0.32)
        sh.stop()
        raw = buf.getvalue()
        self.assertIn("\033[", raw)
        self.assertIn("terminal(pytest)", clean_terminal_text(raw))


if __name__ == "__main__":
    unittest.main()
