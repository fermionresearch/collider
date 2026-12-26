"""Phase 2 tests: persistent config, project instructions, session save/resume, /context, /compact, readline history."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import AgentSession, build_system_prompt, run_agent_session
from collider_cli.cli import _apply_config, build_parser, main
from collider_cli.client import ColliderClient
from collider_cli.config import load_config, load_project_instructions
from collider_cli.sessions import history_file, latest_session, list_sessions, load_session, save_session

from test_agent_cli import ScriptedServer, _registry, _session


class TestConfig(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.xdg = self.tmp / "xdg"
        self.xdg.mkdir()
        self.env = mock.patch.dict(
            os.environ,
            {
                "XDG_CONFIG_HOME": str(self.xdg),
                "COLLIDER_CONFIG": "",
                "COLLIDER_BASE_URL": "",
                "OPENAI_BASE_URL": "",
                "COLLIDER_API_KEY": "",
                "OPENAI_API_KEY": "",
                "COLLIDER_MODEL": "",
            },
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_user_and_project_config_merge_and_relative_paths(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text(
            json.dumps(
                {
                    "effort": "high",
                    "approval": "edits",
                    "all_tools": True,
                    "tool_modules": ["./u_tool.py"],
                }
            ),
            encoding="utf-8",
        )
        repo = self.tmp / "repo"
        (repo / ".git").mkdir(parents=True)
        sub = repo / "pkg"
        sub.mkdir()
        (repo / ".collider.json").write_text(
            json.dumps(
                {
                    "effort": "low",
                    "mcp_config": "mcp.json",
                    "tool_modules": ["./p_tool.py"],
                }
            ),
            encoding="utf-8",
        )
        cfg = load_config(sub)
        self.assertEqual(cfg["effort"], "low")
        self.assertEqual(cfg["approval"], "edits")
        self.assertTrue(cfg["all_tools"])
        self.assertEqual(cfg["mcp_config"], str((repo / "mcp.json").resolve()))
        self.assertEqual(
            cfg["tool_modules"],
            [str((user_dir / "u_tool.py").resolve()), str((repo / "p_tool.py").resolve())],
        )

    def test_precedence_cli_over_env_over_config(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text(
            json.dumps(
                {
                    "model": "cfg-model",
                    "effort": "high",
                    "approval": "ask",
                    "all_tools": True,
                    "show_diff": False,
                }
            ),
            encoding="utf-8",
        )
        raw = ["cli", "--effort", "low"]
        with mock.patch.dict(os.environ, {"COLLIDER_MODEL": "env-model"}):
            parser = build_parser()
            args = parser.parse_args(raw)
            _apply_config(parser, raw, args, cwd=str(self.tmp))
        self.assertEqual(args.effort, "low")  # CLI wins
        self.assertEqual(args.model, "env-model")  # env wins over config
        self.assertEqual(args.approval, "ask")  # config applied
        self.assertTrue(args.all_tools)
        self.assertFalse(args.show_diff)

        # --no-config ignores config completely
        parser = build_parser()
        raw_no = ["cli", "--no-config"]
        args_no = parser.parse_args(raw_no)
        _apply_config(parser, raw_no, args_no, cwd=str(self.tmp))
        self.assertEqual(args_no.effort, "medium")
        self.assertEqual(args_no.approval, "workspace")
        self.assertFalse(args_no.all_tools)

    def test_invalid_json_config_warns_without_crashing(self):
        user_dir = self.xdg / "collider"
        user_dir.mkdir(parents=True)
        (user_dir / "config.json").write_text("{not valid json", encoding="utf-8")
        warnings: list[str] = []
        cfg = load_config(self.tmp, warn=warnings.append)
        self.assertEqual(cfg, {})
        self.assertEqual(len(warnings), 1)
        self.assertIn("not valid JSON", warnings[0])


class TestProjectInstructions(unittest.TestCase):
    def test_discovers_root_and_subdir_with_priority_and_budget(self):
        with tempfile.TemporaryDirectory() as td:
            repo = Path(td, "repo")
            (repo / ".git").mkdir(parents=True)
            (repo / "AGENTS.md").write_text("Always run unit tests.", encoding="utf-8")
            (repo / "CLAUDE.md").write_text("Ignored because AGENTS.md has higher priority.", encoding="utf-8")
            sub = repo / "sub"
            sub.mkdir()
            (sub / "COLLIDER.md").write_text("Subdir specific rule.", encoding="utf-8")

            text, loaded = load_project_instructions(sub)
            self.assertEqual(len(loaded), 2)
            self.assertIn("Always run unit tests.", text)
            self.assertIn("Subdir specific rule.", text)
            self.assertNotIn("Ignored because AGENTS.md", text)

            # Budget truncation
            (sub / "COLLIDER.md").write_text("x" * 2000, encoding="utf-8")
            trunc_text, _ = load_project_instructions(sub, max_bytes=600)
            self.assertIn("truncated to fit project instruction budget", trunc_text)

    def test_build_system_prompt_places_instructions_before_cwd(self):
        prompt = build_system_prompt("/work/repo", project_instructions="## Project instructions\nUse pytest.")
        idx_inst = prompt.index("Use pytest.")
        idx_cwd = prompt.index("Current working directory: /work/repo")
        self.assertLess(idx_inst, idx_cwd)
        self.assertTrue(prompt.endswith("Current working directory: /work/repo"))

        # Custom prompt bypasses project instructions
        custom = build_system_prompt("/work/repo", custom_prompt="Custom.", project_instructions="Ignored.")
        self.assertNotIn("Ignored.", custom)


class TestSessions(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.fhome = self.tmp / "fermion_home"
        self.env = mock.patch.dict(
            os.environ,
            {"FERMION_HOME": str(self.fhome), "XDG_CONFIG_HOME": str(self.tmp / "xdg"), "COLLIDER_CONFIG": ""},
        )
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self._tmp.cleanup()

    def test_save_load_list_and_latest_by_cwd(self):
        ws_a = self.tmp / "ws_a"
        ws_b = self.tmp / "ws_b"
        ws_a.mkdir()
        ws_b.mkdir()

        r1 = save_session(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello a"}],
            cwd=str(ws_a),
            model="neutrino-2",
            name="alpha",
        )
        r2 = save_session(
            [{"role": "system", "content": "sys"}, {"role": "user", "content": "hello b"}],
            cwd=str(ws_b),
            model="neutrino-2",
            name="beta",
        )
        self.assertEqual(load_session("alpha", cwd=str(ws_a))["id"], r1["id"])
        self.assertEqual(load_session(r1["id"][:-2])["id"], r1["id"])
        with self.assertRaises(RuntimeError):
            load_session(r1["id"][:8])  # ambiguous same-day prefix
        self.assertEqual(latest_session(cwd=str(ws_a))["id"], r1["id"])
        self.assertEqual(latest_session(cwd=str(ws_b))["id"], r2["id"])
        self.assertEqual(len(list_sessions(cwd=str(ws_a))), 1)
        self.assertEqual(len(list_sessions(cwd=None)), 2)

    def test_repl_save_sessions_clear_and_resume(self):
        ws = self.tmp / "proj"
        ws.mkdir()
        replies = [
            {"content": "Remembered 42."},
            {"content": "Still remember 42."},
        ]
        inputs = iter(["remember 42", "/save secret", "/sessions", "/clear", "/resume secret", "what number?", "/exit"])
        with ScriptedServer(replies) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws)
            try:
                buf = io.StringIO()
                with mock.patch("sys.stdout", buf):
                    rc = run_agent_session(
                        ColliderClient(base_url=srv.base_url),
                        _registry(),
                        interactive=True,
                        input_fn=lambda _p="": next(inputs),
                    )
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Saved session: secret", out)
        self.assertIn("Resumed session: secret", out)
        # Second turn after /clear + /resume should include the first turn's messages
        second_msgs = [m.get("content") for m in bodies[1]["messages"]]
        self.assertIn("remember 42", second_msgs)
        self.assertIn("Remembered 42.", second_msgs)

    def test_cli_continue_and_resume_flags(self):
        ws = self.tmp / "cli_ws"
        ws.mkdir()
        save_session(
            [
                {"role": "system", "content": "old sys"},
                {"role": "user", "content": "earlier task"},
                {"role": "assistant", "content": "earlier answer"},
            ],
            cwd=str(ws),
            model="neutrino-2",
            name="work1",
        )
        with ScriptedServer([{"content": "continued ok"}]) as srv:
            old_cwd = os.getcwd()
            os.chdir(ws)
            try:
                out = io.StringIO()
                with mock.patch("sys.stdout", out):
                    rc = main(["cli", "--base-url", srv.base_url, "--no-autostart", "--no-config", "--continue", "next step"])
                bodies = srv.chat_bodies()
            finally:
                os.chdir(old_cwd)
        self.assertEqual(rc, 0)
        sent = [m.get("content") for m in bodies[0]["messages"]]
        self.assertIn("earlier task", sent)
        self.assertIn("earlier answer", sent)
        self.assertIn("next step", sent)

        # --continue in an empty workspace returns 1 with clear message
        empty = self.tmp / "empty_ws"
        empty.mkdir()
        old_cwd = os.getcwd()
        os.chdir(empty)
        try:
            err = io.StringIO()
            with mock.patch("sys.stderr", err):
                rc_empty = main(["cli", "--no-autostart", "--no-config", "--continue", "hi"])
        finally:
            os.chdir(old_cwd)
        self.assertEqual(rc_empty, 1)
        self.assertIn("No saved session found", err.getvalue())


class TestContextAndCompact(unittest.TestCase):
    def test_context_stats_and_formatted_meter(self):
        with ScriptedServer([{"content": "hello"}]) as srv:
            s = _session(srv, _registry(), context_window=32768)
            s.run_turn("hi", out_stream=io.StringIO(), err_stream=io.StringIO())
            st = s.context_stats()
            txt = s.format_context_status(color=False)
        self.assertEqual(st["context_window"], 32768)
        self.assertEqual(st["last_prompt_tokens"], 10)
        self.assertEqual(st["last_cached_tokens"], 4)
        self.assertEqual(st["last_cache_pct"], 40)
        self.assertEqual(st["user_turns"], 1)
        self.assertIn("32,768 tokens", txt)
        self.assertIn("40% KV cached", txt)

    def test_compact_with_model_preserves_recent_turn_and_resets_cache(self):
        replies = [
            {"content": "Answer 1"},
            {"content": "Answer 2"},
            {"content": "Answer 3"},
            {"content": "Summary: did 1 and 2."},
        ]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry(), context_window=32768)
            for i in (1, 2, 3):
                s.run_turn(f"Question {i} " + ("detail " * 40), out_stream=io.StringIO(), err_stream=io.StringIO())
            res = s.compact_with_model(focus="keep file paths")
            reset_calls = [r for r in srv.requests if r["path"] == "/api/reset"]
        self.assertTrue(res["compacted"])
        self.assertEqual(res["mode"], "llm")
        self.assertGreaterEqual(len(reset_calls), 1)
        self.assertIn("Summary: did 1 and 2.", s.messages[1]["content"])
        # Latest user turn (Question 3 + Answer 3) preserved verbatim
        self.assertTrue(any("Question 3" in str(m.get("content") or "") for m in s.messages))
        self.assertTrue(any("Answer 3" in str(m.get("content") or "") for m in s.messages))
        self.assertFalse(any("Question 1" in str(m.get("content") or "") for m in s.messages))

    def test_compact_falls_back_to_heuristic_when_server_fails(self):
        replies = [
            {"content": "Answer 1"},
            {"content": "Answer 2"},
            {"status": 500, "error": "server overloaded"},
        ]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry())
            s.run_turn("Q1 " + ("x" * 1000), out_stream=io.StringIO(), err_stream=io.StringIO())
            s.run_turn("Q2", out_stream=io.StringIO(), err_stream=io.StringIO())
            err = io.StringIO()
            res = s.compact_with_model(err_stream=err)
        self.assertEqual(res["mode"], "heuristic")
        self.assertIn("heuristic trim", err.getvalue())


class TestReadlineHistory(unittest.TestCase):
    def test_history_file_uses_fermion_home(self):
        with tempfile.TemporaryDirectory() as td:
            with mock.patch.dict(os.environ, {"FERMION_HOME": td}):
                self.assertEqual(history_file(), Path(td) / "collider_history")


if __name__ == "__main__":
    unittest.main()
