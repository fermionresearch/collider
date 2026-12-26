"""Phase 6 tests: streaming shell tail preview, git summary & /review, Markdown /export, completion bell."""
from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import (
    _ShellTailPreview,
    gather_git_diff,
    git_workspace_summary,
    run_agent_session,
)
from collider_cli.cli import _apply_config, build_parser
from collider_cli.client import ColliderClient
from collider_cli.sessions import export_session_markdown
from collider_cli.tools import run_shell_command

from test_agent_cli import ScriptedServer, _registry


def _git(cwd: Path, *args: str) -> None:
    subprocess.run(
        ["git", *args],
        cwd=str(cwd),
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        env={
            **os.environ,
            "GIT_AUTHOR_NAME": "Test",
            "GIT_AUTHOR_EMAIL": "test@example.com",
            "GIT_COMMITTER_NAME": "Test",
            "GIT_COMMITTER_EMAIL": "test@example.com",
        },
    )


class TestShellStreaming(unittest.TestCase):
    def test_run_shell_command_forwards_clean_lines_live(self):
        seen: list[str] = []
        with tempfile.TemporaryDirectory() as td:
            res = run_shell_command(
                "printf '\\033[32mstep 1\\033[0m\\nstep 2\\nstep 3\\n'",
                td,
                10,
                on_output=seen.append,
            )
        self.assertEqual(res["exit_code"], 0)
        self.assertEqual(seen, ["step 1", "step 2", "step 3"])

    def test_shell_tail_preview_draws_and_collapses(self):
        buf = io.StringIO()
        prev = _ShellTailPreview(buf, "  ⚙ terminal(pytest)", enabled=True, max_lines=2)
        prev._last_draw = 0.0
        prev.push("line 1")
        prev._last_draw = 0.0
        prev.push("line 2")
        prev._last_draw = 0.0
        prev.push("line 3")
        prev.clear()
        rendered = buf.getvalue()
        self.assertIn("line 1", rendered)
        self.assertIn("line 3", rendered)
        self.assertTrue(rendered.endswith("  ⚙ terminal(pytest)"))


class TestGitWorkflows(unittest.TestCase):
    def test_git_summary_and_diff_in_repo_and_non_repo(self):
        with tempfile.TemporaryDirectory() as td:
            non_repo = Path(td, "plain")
            non_repo.mkdir()
            self.assertIsNone(git_workspace_summary(str(non_repo)))

            repo = Path(td, "repo")
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            (repo / "app.py").write_text("x = 1\n", encoding="utf-8")
            _git(repo, "add", "app.py")
            _git(repo, "commit", "-m", "init")

            clean_sum = git_workspace_summary(str(repo))
            self.assertIsNotNone(clean_sum)
            self.assertEqual(clean_sum["branch"], "main")
            self.assertEqual(clean_sum["dirty"], 0)
            diff_none, msg = gather_git_diff(str(repo))
            self.assertIsNone(diff_none)
            self.assertIn("No changes to review", msg)

            (repo / "app.py").write_text("x = 2\n", encoding="utf-8")
            (repo / "untracked.txt").write_text("hi\n", encoding="utf-8")
            dirty_sum = git_workspace_summary(str(repo))
            self.assertEqual(dirty_sum["unstaged"], 1)
            self.assertEqual(dirty_sum["untracked"], 1)
            self.assertEqual(dirty_sum["dirty"], 2)

            diff_txt, label = gather_git_diff(str(repo))
            self.assertIn("-x = 1", diff_txt)
            self.assertIn("+x = 2", diff_txt)
            self.assertEqual(label, "git diff HEAD")

    def test_repl_review_sends_git_diff_to_model(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td, "repo")
            repo.mkdir()
            _git(repo, "init", "-b", "main")
            (repo / "foo.py").write_text("a = 1\n", encoding="utf-8")
            _git(repo, "add", "foo.py")
            _git(repo, "commit", "-m", "init")
            (repo / "foo.py").write_text("a = 999\n", encoding="utf-8")

            with ScriptedServer([{"content": "Looks good, minor note on 999."}]) as srv:
                old_cwd = os.getcwd()
                os.chdir(repo)
                try:
                    inputs = iter(["/review", "/exit"])
                    buf = io.StringIO()
                    with mock.patch("sys.stdout", buf):
                        rc = run_agent_session(
                            ColliderClient(base_url=srv.base_url),
                            _registry(),
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                    sent = srv.chat_bodies()[0]["messages"][-1]["content"]
                finally:
                    os.chdir(old_cwd)
            self.assertEqual(rc, 0)
            self.assertIn("Git: main (1 modified)", buf.getvalue())
            self.assertIn("+a = 999", sent)


class TestSessionExportAndBell(unittest.TestCase):
    def test_export_session_markdown_and_repl_export_command(self):
        md = export_session_markdown(
            [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Check foo.py"},
                {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": '{"path":"foo.py"}'}}],
                },
                {"role": "tool", "tool_call_id": "c1", "name": "read_file", "content": "print(1)\n"},
                {"role": "assistant", "content": "It prints 1."},
            ],
            cwd="/tmp/ws",
            model="neutrino-2",
            effort="medium",
            session_name="demo-export",
        )
        self.assertIn("# Fermion Collider — demo-export", md)
        self.assertIn("## Turn 1 — User", md)
        self.assertIn("`read_file`", md)
        self.assertIn("It prints 1.", md)

        with tempfile.TemporaryDirectory() as td, ScriptedServer([{"content": "Hi!"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                inputs = iter(["hello", "/export transcript.md", "/exit"])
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
            exp = Path(td, "transcript.md")
            self.assertTrue(exp.is_file())
            txt = exp.read_text(encoding="utf-8")
            self.assertIn("hello", txt)
            self.assertIn("Hi!", txt)

    def test_bell_cli_flag_and_config(self):
        parser = build_parser()
        self.assertEqual(parser.parse_args(["cli"]).bell_after_s, 15.0)
        self.assertEqual(parser.parse_args(["cli", "--no-bell"]).bell_after_s, 0.0)

        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            (xdg / "collider").mkdir(parents=True)
            (xdg / "collider" / "config.json").write_text(json.dumps({"bell_after_s": 5}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                raw = ["cli"]
                args = parser.parse_args(raw)
                _apply_config(parser, raw, args, cwd=td)
            self.assertEqual(args.bell_after_s, 5.0)


if __name__ == "__main__":
    unittest.main()
