"""Phase 10 tests: Plan Mode (/plan, /go), live task checklist (update_tasks, /tasks), /rewind, /fork, delegate subagent."""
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

from collider_cli.agent import run_agent_session
from collider_cli.client import ColliderClient
from collider_cli.sessions import list_sessions, load_session
from collider_cli.tools import ToolRegistry, register_builtin_tools

from test_agent_cli import ScriptedServer, _registry, _session


def _tc(name: str, **args) -> dict:
    return {"name": name, "arguments": json.dumps(args)}


class TestPlanMode(unittest.TestCase):
    def test_plan_mode_filters_tools_and_blocks_writes_until_go(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "target.py")
            f.write_text("v = 1\n", encoding="utf-8")
            replies = [
                # Turn 1 (in Plan Mode): model tries to write anyway -> blocked!
                {"tool_calls": [_tc("write_file", path="target.py", content="v = 99\n")]},
                {"content": "Plan: update target.py to v = 2."},
                # Turn 2 (after /go): full tools unlocked -> edit succeeds
                {"tool_calls": [_tc("edit_file", path="target.py", old_text="v = 1", new_text="v = 2")]},
                {"content": "Executed plan."},
            ]
            with ScriptedServer(replies) as srv:
                old_cwd = os.getcwd()
                os.chdir(td)
                try:
                    inputs = iter(["/plan Plan updating target.py", "/go", "/exit"])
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
            # First request in Plan Mode only advertised read-only tools (read_file, list_dir, search_files)
            plan_tool_names = {t["function"]["name"] for t in bodies[0]["tools"]}
            self.assertEqual(plan_tool_names, {"read_file", "list_dir", "search_files"})
            # Blocked tool result returned to model
            blocked_msg = [m for m in bodies[1]["messages"] if m.get("role") == "tool"][0]
            self.assertIn("Plan Mode is active", blocked_msg["content"])
            # After /go, full 6 tools were advertised and edit succeeded
            go_tool_names = {t["function"]["name"] for t in bodies[2]["tools"]}
            self.assertIn("edit_file", go_tool_names)
            self.assertEqual(f.read_text(encoding="utf-8"), "v = 2\n")


class TestTasksRewindFork(unittest.TestCase):
    def test_update_tasks_tool_and_repl_tasks_command(self):
        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=True)
        replies = [
            {
                "tool_calls": [
                    _tc(
                        "update_tasks",
                        tasks=[
                            {"title": "Read config", "status": "done"},
                            {"title": "Implement feature", "status": "in_progress"},
                            {"title": "Run tests", "status": "pending"},
                        ],
                    )
                ]
            },
            {"content": "Working on it."},
        ]
        with ScriptedServer(replies) as srv:
            inputs = iter(["track tasks", "/tasks", "/tasks clear", "/tasks", "/exit"])
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    reg,
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Read config", out)
        self.assertIn("Implement feature", out)
        self.assertIn("Task checklist cleared", out)
        self.assertIn("(no tasks tracked yet)", out)

    def test_rewind_rolls_back_both_messages_and_file_edits(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td, "num.txt")
            f.write_text("1\n", encoding="utf-8")
            replies = [
                {"tool_calls": [_tc("edit_file", path="num.txt", old_text="1", new_text="2")]},
                {"content": "Set to 2."},
                {"tool_calls": [_tc("edit_file", path="num.txt", old_text="2", new_text="3")]},
                {"content": "Set to 3."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                s.run_turn("make it 2", out_stream=io.StringIO(), err_stream=io.StringIO())
                self.assertEqual(f.read_text(encoding="utf-8"), "2\n")
                s.run_turn("make it 3", out_stream=io.StringIO(), err_stream=io.StringIO())
                self.assertEqual(f.read_text(encoding="utf-8"), "3\n")

                rw1 = s.rewind(1)
                self.assertEqual(rw1["rewound_turns"], 1)
                self.assertEqual(rw1["remaining_turns"], 1)
                self.assertEqual(f.read_text(encoding="utf-8"), "2\n")

                rw2 = s.rewind(1)
                self.assertEqual(rw2["rewound_turns"], 1)
                self.assertEqual(rw2["remaining_turns"], 0)
                self.assertEqual(f.read_text(encoding="utf-8"), "1\n")
                self.assertEqual(len(s.messages), 1)  # system prompt only

    def test_fork_creates_independent_saved_session(self):
        with tempfile.TemporaryDirectory() as td:
            fhome = Path(td, "fhome")
            with mock.patch.dict(os.environ, {"FERMION_HOME": str(fhome)}), \
                 ScriptedServer([{"content": "Base reply."}, {"content": "Branch reply."}]) as srv:
                s = _session(srv, _registry(), cwd=td)
                s.run_turn("base question", out_stream=io.StringIO(), err_stream=io.StringIO())
                orig = s.save(name="base-session")
                forked = s.fork(name="alt-branch")
                self.assertNotEqual(orig["id"], forked["id"])
                s.run_turn("branch question", out_stream=io.StringIO(), err_stream=io.StringIO())
                s.save()

                orig_loaded = load_session("base-session", cwd=td)
                fork_loaded = load_session("alt-branch", cwd=td)
                self.assertEqual(len(list_sessions(cwd=td)), 2)
                self.assertFalse(any("branch question" in str(m.get("content") or "") for m in orig_loaded["messages"]))
                self.assertTrue(any("branch question" in str(m.get("content") or "") for m in fork_loaded["messages"]))


class TestDelegateSubagent(unittest.TestCase):
    def test_delegate_runs_isolated_read_only_child_and_returns_summary(self):
        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=True)
        with tempfile.TemporaryDirectory() as td:
            Path(td, "ver.txt").write_text("version = 9.8.7\n", encoding="utf-8")
            replies = [
                # Parent step 1: delegates research
                {"tool_calls": [_tc("delegate", task="Find the version in ver.txt")]},
                # Child step 1: reads ver.txt
                {"tool_calls": [_tc("read_file", path="ver.txt")]},
                # Child step 2: summarizes concisely
                {"content": "ver.txt specifies version 9.8.7."},
                # Parent step 2: final answer
                {"content": "The version is 9.8.7."},
            ]
            with ScriptedServer(replies) as srv:
                s = _session(srv, reg, cwd=td)
                res = s.run_turn("What version is in ver.txt?", out_stream=io.StringIO(), err_stream=io.StringIO())
                bodies = srv.chat_bodies()

            self.assertEqual(res["content"], "The version is 9.8.7.")
            # Child request (bodies[1]) must only have read-only tools and must NOT include `delegate`
            child_tools = {t["function"]["name"] for t in bodies[1]["tools"]}
            self.assertIn("read_file", child_tools)
            self.assertNotIn("write_file", child_tools)
            self.assertNotIn("terminal", child_tools)
            self.assertNotIn("delegate", child_tools)
            # Parent received structured summary JSON from delegate
            parent_tool_msg = [m for m in s.messages if m.get("role") == "tool"][0]
            payload = json.loads(parent_tool_msg["content"])
            self.assertTrue(payload["ok"])
            self.assertIn("9.8.7", payload["summary"])
            self.assertEqual(payload["tools_used"], ["read_file"])


if __name__ == "__main__":
    unittest.main()
