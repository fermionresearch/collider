"""Phase 12 tests: tool steering, per-prefix session approvals, head+tail tool trimming, and /retry."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from collider_cli.agent import (
    AgentSession,
    SYSTEM_PROMPT_BASE,
    approval_prefix_key,
    run_agent_session,
)
from collider_cli.client import ColliderClient
from collider_cli.tools import ToolRegistry, register_builtin_tools
from tests.test_agent_cli import ScriptedServer


class TestPhase12SteeringAndApprovals(unittest.TestCase):
    def test_system_prompt_steers_toward_native_file_tools(self):
        self.assertIn("edit_file", SYSTEM_PROMPT_BASE)
        self.assertIn("cat/sed/python", SYSTEM_PROMPT_BASE)

    def test_approval_prefix_key_blocks_chains_and_scopes_single_commands(self):
        self.assertEqual(approval_prefix_key("terminal", {"command": "git add foo.py"}), ("terminal:git add", "git add"))
        self.assertEqual(approval_prefix_key("terminal", {"command": "npm test -- --browser"}), ("terminal:npm test", "npm test"))
        self.assertEqual(approval_prefix_key("terminal", {"command": "rm -f tmp.txt"}), ("terminal:rm", "rm"))
        self.assertEqual(approval_prefix_key("edit_file", {"path": "a.py"}), ("tool:edit_file", "edit_file"))
        # Chained commands or command substitutions must NOT be prefix-allowlistable
        self.assertIsNone(approval_prefix_key("terminal", {"command": "git add . && rm -rf /"}))
        self.assertIsNone(approval_prefix_key("terminal", {"command": "echo $(whoami)"}))
        self.assertIsNone(approval_prefix_key("terminal", {"command": "git status; rm -f x"}))

    def test_prefix_approval_allows_matching_prefix_but_still_prompts_other_commands(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ToolRegistry()
            register_builtin_tools(reg, include_extra=True)
            replies = [
                {"tool_calls": [{"id": "c1", "name": "terminal", "arguments": json.dumps({"command": "rm -f nonexistent1.tmp"})}]},
                {"tool_calls": [{"id": "c2", "name": "terminal", "arguments": json.dumps({"command": "rm -f nonexistent2.tmp"})}]},
                {"tool_calls": [{"id": "c3", "name": "terminal", "arguments": json.dumps({"command": "python3 -c 'print(1)'"})}]},
                {"content": "done"},
            ]
            prompts_seen: list[str] = []

            def fake_confirm(q: str) -> str:
                prompts_seen.append(q)
                if len(prompts_seen) == 1:
                    return "p"  # allow `rm` prefix for session
                return "n"  # deny `python3`

            with ScriptedServer(replies) as srv:
                client = ColliderClient(base_url=srv.base_url)
                session = AgentSession(
                    client,
                    reg,
                    cwd=td,
                    approval="edits",
                    confirm=fake_confirm,
                )
                res = session.run_turn("run commands", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertEqual(res["content"], "done")
            # Prompted for first `rm` (answered `p`), auto-approved second `rm`, STILL prompted for `python3 -c`!
            self.assertEqual(len(prompts_seen), 2)
            self.assertIn("p=always 'rm'", prompts_seen[0])
            self.assertIn("python3", prompts_seen[1])
            self.assertEqual(session.approval, "edits")


class TestPhase12TrimmingAndRetry(unittest.TestCase):
    def test_trim_old_tool_outputs_preserves_identity_head_and_tail(self):
        client = ColliderClient(base_url="http://127.0.0.1:9/v1")
        session = AgentSession(client, registry=None)
        big_out = "HEADER_START_MARKER\n" + ("middle line\n" * 400) + "FINAL_PASS_SUMMARY: 42/42 OK"
        session.messages.extend([
            {"role": "user", "content": "run tests"},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tc1", "type": "function", "function": {"name": "terminal", "arguments": json.dumps({"command": "npm test"})}}],
            },
            {"role": "tool", "tool_call_id": "tc1", "name": "terminal", "content": big_out},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tc2", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "a.py"})}}],
            },
            {"role": "tool", "tool_call_id": "tc2", "name": "read_file", "content": "X" * 1000},
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [{"id": "tc3", "type": "function", "function": {"name": "read_file", "arguments": json.dumps({"path": "b.py"})}}],
            },
            {"role": "tool", "tool_call_id": "tc3", "name": "read_file", "content": "Y" * 1000},
        ])
        changed = session._trim_old_tool_outputs(keep_last=2)
        self.assertTrue(changed)
        trimmed = session.messages[3]["content"]
        self.assertIn("[trimmed terminal(npm test)", trimmed)
        self.assertIn("HEADER_START_MARKER", trimmed)
        self.assertIn("FINAL_PASS_SUMMARY: 42/42 OK", trimmed)
        self.assertTrue(trimmed.endswith(AgentSession.TRIMMED_NOTE))
        # Calling again with keep_last=2 should not re-trim the already trimmed entry
        self.assertFalse(session._trim_old_tool_outputs(keep_last=2))

    def test_retry_rewinds_file_edit_updates_effort_and_reruns(self):
        with tempfile.TemporaryDirectory() as td:
            reg = ToolRegistry()
            register_builtin_tools(reg, include_extra=False)
            replies = [
                {"tool_calls": [{"id": "w1", "name": "write_file", "arguments": json.dumps({"path": "demo.txt", "content": "first draft\n"})}]},
                {"content": "wrote first draft"},
                {"content": "retried cleanly at high effort"},
            ]
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer(replies) as srv:
                    client = ColliderClient(base_url=srv.base_url)
                    inputs = iter(["create demo", "/retry high", "/exit"])
                    out = io.StringIO()
                    with redirect_stdout(out):
                        rc = run_agent_session(
                            client,
                            reg,
                            effort="medium",
                            interactive=True,
                            input_fn=lambda _p="": next(inputs),
                        )
                    self.assertEqual(rc, 0)
                    # File created in first attempt was reverted by /retry rewind
                    self.assertFalse((Path(td) / "demo.txt").exists())
                    self.assertIn("retried cleanly at high effort", out.getvalue())
                    # Second request used effort="high" and re-sent "create demo"
                    bodies = srv.chat_bodies()
                    self.assertEqual(bodies[-1].get("reasoning_effort"), "high")
                    self.assertEqual(bodies[-1]["messages"][-1]["content"], "create demo")
            finally:
                os.chdir(old_cwd)


if __name__ == "__main__":
    unittest.main()
