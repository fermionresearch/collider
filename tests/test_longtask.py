"""Longer real tasks: big outputs, big files, links, loops, step limits, context window (mock server, no GPU)."""
from __future__ import annotations

import io
import json
import os
import struct
import tempfile
import unittest
import zlib
from pathlib import Path
from unittest import mock

from collider_cli.agent import LOOP_STOP_AT, AgentSession, shell_write_targets
from collider_cli.cli import build_parser
from collider_cli.tools import ToolRegistry, clean_terminal_text, run_shell_command, truncate_lines

from test_agent_cli import ScriptedServer, _registry, _session


def _tc(name, **args):
    return {"name": name, "arguments": json.dumps(args)}


class TestTerminalOutput(unittest.TestCase):
    def test_ansi_codes_and_progress_bars_are_cleaned(self):
        raw = "\x1b[32mBuilding\x1b[0m [##  ] 10%\r\x1b[32mBuilding\x1b[0m [####] 100%\nBUILD \x1b[1;32mOK\x1b[0m\r\n\x1b]0;title\x07done"
        self.assertEqual(clean_terminal_text(raw), "Building [####] 100%\nBUILD OK\ndone")

    def test_big_output_keeps_its_end_and_the_command_finishes(self):
        with tempfile.TemporaryDirectory() as td:
            res = run_shell_command("python3 -c 'for i in range(1, 2000001): print(i)'", td, 60)
            self.assertEqual(res["exit_code"], 0)
            self.assertFalse(res["flooded"])
            self.assertTrue(res["stdout"].rstrip().endswith("2000000"))
            self.assertIn("bytes cut here", res["stdout"])
            self.assertGreater(res["stdout_bytes"], 10_000_000)

    def test_terminal_tool_shows_start_and_end_with_a_note(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            out = json.loads(reg.execute("terminal", {"command": "python3 -c 'for i in range(1, 500001): print(i)'"}, td))
            self.assertEqual(out["exit_code"], 0)
            self.assertTrue(out["stdout"].startswith("1\n2\n3\n"))
            self.assertTrue(out["stdout"].rstrip().endswith("500000"))
            self.assertIn("lines", out["stdout"])
            self.assertIn("Redirect", out["note"])
            self.assertLess(len(out["stdout"]), 11000)

    def test_timeout_explains_what_to_do(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            out = json.loads(reg.execute("terminal", {"command": "echo started; sleep 30", "timeout": 1}, td))
            self.assertIsNone(out["exit_code"])
            self.assertIn("started", out["stdout"])
            self.assertIn("background", out["error"])

    def test_background_job_does_not_block_the_tool(self):
        import time
        with tempfile.TemporaryDirectory() as td:
            t0 = time.time()
            res = run_shell_command("sleep 20 & echo launched", td, 30)
            self.assertLess(time.time() - t0, 5)
            self.assertIn("launched", res["stdout"])

    def test_shell_keeps_the_callers_path_order(self):
        # `bash -l` on macOS runs path_helper and moves an activated venv behind /usr/bin.
        with tempfile.TemporaryDirectory() as td:
            fake = os.path.join(td, "venvbin")
            with mock.patch.dict(os.environ, {"PATH": fake + os.pathsep + os.environ.get("PATH", "")}):
                res = run_shell_command('echo "$PATH"', td, 10)
            self.assertTrue(res["stdout"].startswith(fake + os.pathsep), res["stdout"][:200])

    def test_no_pager_and_no_prompts(self):
        with tempfile.TemporaryDirectory() as td:
            res = run_shell_command('echo "$PAGER $GIT_PAGER $GIT_TERMINAL_PROMPT"', td, 10)
            self.assertEqual(res["stdout"].strip(), "cat cat 0")

    def test_truncate_lines_keeps_whole_lines(self):
        text = "\n".join(f"line {i}" for i in range(10000))
        t = truncate_lines(text, 2000)
        self.assertTrue(t.startswith("line 0\nline 1\n"))
        self.assertTrue(t.endswith("line 9999"))
        self.assertIn("lines (", t)
        for ln in t.splitlines():
            self.assertTrue(ln.startswith("line ") or ln.startswith("[..."), ln)


class TestReadFile(unittest.TestCase):
    def test_big_file_without_range_shows_first_lines_and_how_to_continue(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "big.log").write_text("".join(f"row {i} " + "x" * 30 + "\n" for i in range(400000)))
            out = reg.execute("read_file", {"path": "big.log"}, td)
            self.assertTrue(out.startswith("1: row 0 "))
            self.assertIn("of 400000", out)
            self.assertIn("start_line=", out)
            self.assertLess(len(out), 17000)

    def test_range_in_a_big_file(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "big.log").write_text("".join(f"row {i}\n" for i in range(1, 2000001)))
            out = reg.execute("read_file", {"path": "big.log", "start_line": 1999998, "end_line": 2000000}, td)
            self.assertEqual(out.splitlines(), ["1999998: row 1999998", "1999999: row 1999999", "2000000: row 2000000"])

    def test_medium_file_that_does_not_fit_says_where_it_stopped(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "m.txt").write_text("".join(f"line {i}\n" for i in range(1, 5001)))
            out = reg.execute("read_file", {"path": "m.txt"}, td)
            self.assertIn("[showing lines 1-", out)
            self.assertIn("of 5000", out)

    def test_binary_file_names_its_kind(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + b"\x00" * 17
            Path(td, "x.dat").write_bytes(png)
            out = json.loads(reg.execute("read_file", {"path": "x.dat"}, td))
            self.assertIn("Binary file", out["error"])
            self.assertIn("PNG image", out["error"])
            Path(td, "z.bin").write_bytes(zlib.compress(os.urandom(5000)))
            self.assertIn("Binary file", json.loads(reg.execute("read_file", {"path": "z.bin"}, td))["error"])

    def test_utf16_and_bom_text(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "u16.txt").write_text("héllo wörld\n", encoding="utf-16")
            self.assertEqual(reg.execute("read_file", {"path": "u16.txt"}, td).strip(), "héllo wörld")
            Path(td, "bom.txt").write_bytes(b"\xef\xbb\xbfhello\n")
            self.assertEqual(reg.execute("read_file", {"path": "bom.txt"}, td), "hello\n")

    def test_bad_line_numbers_are_an_error_not_a_crash(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "a.txt").write_text("a\n")
            out = json.loads(reg.execute("read_file", {"path": "a.txt", "start_line": "first"}, td))
            self.assertIn("integers", out["error"])

    def test_unicode_file_names(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            for n in ("résumé.txt", "日本語.md", "emoji 🚀 notes.txt"):
                Path(td, n).write_text(n + "\n")
            listing = reg.execute("list_dir", {}, td)
            for n in ("résumé.txt", "日本語.md", "emoji 🚀 notes.txt"):
                self.assertIn(n, listing)
                self.assertEqual(reg.execute("read_file", {"path": n}, td), n + "\n")


class TestListAndSearch(unittest.TestCase):
    def test_links_are_shown_and_never_followed(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            Path(ext, "secret.txt").write_text("x")
            os.symlink(ext, Path(td, "notes"))
            Path(td, "loop").mkdir()
            os.symlink("..", Path(td, "loop", "up"))
            os.symlink("missing.txt", Path(td, "dangling.txt"))
            out = reg.execute("list_dir", {"max_depth": 3}, td)
            self.assertIn(f"notes/ -> {ext}", out)
            self.assertIn("dangling.txt (broken link) -> missing.txt", out)
            self.assertIn("loop/up/ -> ..", out)
            self.assertNotIn("secret.txt", out)
            self.assertNotIn("loop/up/loop", out)

    def test_long_listing_says_how_many_were_left_out(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            for i in range(300):
                Path(td, f"f{i:03d}.txt").write_text("")
            out = reg.execute("list_dir", {}, td)
            self.assertIn("50 more entries not shown", out)

    def test_search_without_ripgrep(self):
        reg = _registry()
        with tempfile.TemporaryDirectory() as td:
            Path(td, "sub").mkdir()
            Path(td, "sub", "a.py").write_text("x = 1\nneedle(2)\n")
            Path(td, "img.bin").write_bytes(b"\x00needle(" * 100)
            with mock.patch("collider_cli.tools.shutil.which", return_value=None):
                out = reg.execute("search_files", {"pattern": "needle("}, td)  # not a valid regex
            self.assertIn("plain text", out)
            self.assertIn(os.path.join("sub", "a.py") + ":2:needle(2)", out)
            self.assertNotIn(td, out)  # paths are relative to the workspace
            self.assertNotIn("img.bin", out)


_NO_TEMP_EXEMPTION = mock.patch("collider_cli.agent._is_scratch_path", lambda p, ws=None: p.startswith("/dev/"))


class TestWorkspaceGuard(unittest.TestCase):
    def test_temp_and_dev_are_scratch(self):
        import tempfile as tf
        from collider_cli.agent import _is_scratch_path
        self.assertTrue(_is_scratch_path("/dev/null"))
        self.assertTrue(_is_scratch_path(os.path.realpath(os.path.join(tf.gettempdir(), "x.txt"))))
        self.assertFalse(_is_scratch_path(os.path.expanduser("~/x.txt")))
        # a workspace inside the temp directory: other temp folders may be other projects
        ws = os.path.realpath(os.path.join(tf.gettempdir(), "proj"))
        self.assertFalse(_is_scratch_path(os.path.realpath(os.path.join(tf.gettempdir(), "other", "x.txt")), ws))

    def test_shell_write_targets(self):
        cases = {
            'printf "x\\n" >> notes/todo.txt && cat notes/todo.txt': ["notes/todo.txt"],
            "ls -la /etc && cat /etc/hosts": [],
            "cp /etc/hosts .": ["."],
            "rm -rf ../other": ["../other"],
            "cat a 2>&1 | tee ../log.txt": ["../log.txt"],
            'git commit -m "a > b"': [],
            "python3 x.py > out.log 2>&1 &": ["out.log"],
            "dd if=/dev/zero of=../disk.img bs=1M": ["../disk.img"],
            "FOO=1 sudo mv a ../b": ["a", "../b"],
            "cd .. && rm -rf build": ["../build"],
            "cd /etc; touch x": ["/etc/x"],
            "ls\nrm ../y": ["../y"],
        }
        for cmd, want in cases.items():
            self.assertEqual(shell_write_targets(cmd), want, cmd)

    @_NO_TEMP_EXEMPTION
    def test_terminal_write_through_a_link_outside_is_refused_one_shot(self):
        with tempfile.TemporaryDirectory() as td, tempfile.TemporaryDirectory() as ext:
            Path(ext, "todo.txt").write_text("milk\n")
            os.symlink(ext, Path(td, "notes"))
            replies = [{"tool_calls": [_tc("terminal", command="echo checked >> notes/todo.txt")]}, {"content": "could not"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                err = io.StringIO()
                s.run_turn("append", out_stream=io.StringIO(), err_stream=err)
                tool_msg = [m for m in s.messages if m.get("role") == "tool"][0]
            self.assertEqual(Path(ext, "todo.txt").read_text(), "milk\n")
            self.assertIn("outside the workspace", tool_msg["content"])
            self.assertIn("blocked", err.getvalue())

    def test_terminal_reads_outside_and_temp_writes_are_fine(self):
        with tempfile.TemporaryDirectory() as td:
            ws = AgentSession(mock.Mock(), _registry(), cwd="/opt/collider-test-ws")  # a workspace outside the temp dir
            self.assertEqual(ws._outside_paths("terminal", json.dumps({"command": "cat /etc/hosts > /dev/null"})), [])
            self.assertEqual(ws._outside_paths("terminal", json.dumps({"command": "seq 9 > /tmp/x.txt"})), [])
            self.assertEqual(ws._outside_paths("terminal", json.dumps({"command": "seq 9 > /etc/x.txt"})), [os.path.realpath("/etc/x.txt")])
            s = AgentSession(mock.Mock(), _registry(), cwd=td)
            with _NO_TEMP_EXEMPTION:
                self.assertEqual(s._outside_paths("terminal", json.dumps({"command": "echo 1 > ../x.txt"})),
                                 [os.path.realpath(os.path.join(td, "..", "x.txt"))])

    def test_ctrl_c_at_the_question_stops_the_turn(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [{"tool_calls": [_tc("write_file", path="/etc/collider_never.txt", content="x")]}, {"content": "?"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, confirm=lambda q: None)
                with self.assertRaises(KeyboardInterrupt):
                    s.run_turn("write it", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertFalse(os.path.exists("/etc/collider_never.txt"))
            self.assertEqual([m["role"] for m in s.messages], ["system"])  # nothing ran: the question is dropped


class TestLoopsAndLimits(unittest.TestCase):
    def test_same_call_same_result_is_stopped(self):
        calls = []
        reg = ToolRegistry()

        @reg.tool(description="Fetch a report.")
        def fetch_report(report_id: int) -> dict:
            calls.append(report_id)
            return {"status": "not ready"}

        replies = [{"tool_calls": [_tc("fetch_report", report_id=7)]} for _ in range(12)] + [{"content": "It is not ready."}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, reg)
            err = io.StringIO()
            res = s.run_turn("get report 7", out_stream=io.StringIO(), err_stream=err)
            bodies = srv.chat_bodies()
        self.assertEqual(len(calls), LOOP_STOP_AT)
        self.assertIn("same result", err.getvalue())
        self.assertIn("Do not call any more tools", bodies[-1]["messages"][-1]["content"])
        # the third repeat already carries a hint for the model
        tool_msgs = [m for m in bodies[-1]["messages"] if m.get("role") == "tool"]
        self.assertIn("Repeating it will not change anything", tool_msgs[2]["content"])
        self.assertTrue(res["ok"])
        self.assertEqual(s.messages[-1]["role"], "assistant")

    def test_same_call_with_new_results_is_not_a_loop(self):
        n = {"i": 0}
        reg = ToolRegistry()

        @reg.tool(description="Count.")
        def tick() -> dict:
            n["i"] += 1
            return {"i": n["i"]}

        replies = [{"tool_calls": [_tc("tick")]} for _ in range(8)] + [{"content": "done"}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, reg)
            res = s.run_turn("tick 8 times", out_stream=io.StringIO(), err_stream=io.StringIO())
        self.assertEqual(n["i"], 8)
        self.assertEqual(res["content"], "done")

    def test_step_limit_asks_for_a_summary(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [{"tool_calls": [_tc("list_dir", path=".", max_depth=(i % 3) + 1)]} for i in range(3)]
            replies += [{"tool_calls": [_tc("list_dir", path=".")]}]  # ignored: the turn is over
            replies += [{"content": "never asked"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td, max_steps=3)
                err = io.StringIO()
                out = io.StringIO()
                res = s.run_turn("explore", out_stream=out, err_stream=err)
                bodies = srv.chat_bodies()
            self.assertIn("Collider stopped this turn", out.getvalue())
            self.assertEqual(len(bodies), 4)
            self.assertEqual(res["content"], "")
            self.assertIn("limit of 3 tool steps", bodies[-1]["messages"][-1]["content"])
            self.assertIn("reached the limit of 3 tool steps", err.getvalue())
            self.assertEqual(res["tools"], ["list_dir"] * 3)
            self.assertEqual(s.messages[-1]["role"], "assistant")
            self.assertNotIn("limit of 3", json.dumps(s.messages))  # the wrap-up note is not kept in history

    def test_max_steps_flag(self):
        self.assertEqual(build_parser().parse_args(["cli", "--max-steps", "80"]).max_steps, 80)
        self.assertEqual(build_parser().parse_args(["cli"]).max_steps, 50)

    def test_server_loop_break_is_shown(self):
        replies = [{"content": "I could not finish.", "final_extra": {"fermion_stuck": {"tripped": True, "detail": "read_file x3"}}}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry())
            err = io.StringIO()
            s.run_turn("go", out_stream=io.StringIO(), err_stream=err)
        self.assertIn("server stopped a repeating tool loop: read_file x3", err.getvalue())


class TestContextWindow(unittest.TestCase):
    def _history(self, s, n, size):
        for i in range(n):
            s.messages += [{"role": "user", "content": f"q{i}"},
                           {"role": "assistant", "content": None, "tool_calls": [
                               {"id": f"c{i}", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]},
                           {"role": "tool", "tool_call_id": f"c{i}", "name": "read_file", "content": f"{i}:" + "y" * size},
                           {"role": "assistant", "content": f"a{i}"}]

    def test_shortens_old_tool_output_before_the_window_is_full(self):
        with ScriptedServer([{"content": "fine"}]) as srv:
            s = _session(srv, _registry(), context_window=8000)
            self._history(s, 6, 6000)
            err = io.StringIO()
            res = s.run_turn("next", out_stream=io.StringIO(), err_stream=err)
            sent = srv.chat_bodies()[0]["messages"]
        self.assertEqual(res["content"], "fine")
        self.assertIn("context nearly full", err.getvalue())
        self.assertLess(sum(len(str(m.get("content") or "")) for m in sent), 8000 * 3 * 0.75)
        self.assertEqual(sent[-1]["content"], "next")

    def test_drops_oldest_exchanges_when_shortening_is_not_enough(self):
        with ScriptedServer([{"content": "fine"}]) as srv:
            s = _session(srv, None, context_window=4000)
            for i in range(30):
                s.messages += [{"role": "user", "content": f"question {i} " + "z" * 1500}, {"role": "assistant", "content": f"answer {i}"}]
            s.run_turn("latest", out_stream=io.StringIO(), err_stream=io.StringIO())
            sent = srv.chat_bodies()[0]["messages"]
        self.assertEqual(sent[0]["role"], "system")
        self.assertEqual(sent[1]["role"], "user")
        self.assertTrue(sent[1]["content"].startswith(AgentSession.DROPPED_NOTE))
        self.assertEqual(sent[-1]["content"], "latest")
        self.assertLess(len(sent), 30)

    def test_server_overflow_message_sets_the_window(self):
        replies = [{"status": 400, "error": "Prompt length 9000 exceeds active context window 8192."}, {"content": "ok"}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, _registry())
            self._history(s, 4, 3000)
            res = s.run_turn("go", out_stream=io.StringIO(), err_stream=io.StringIO())
        self.assertEqual(res["content"], "ok")
        self.assertEqual(s.context_window, 8192)

    def test_length_stop_at_a_full_window_says_so(self):
        replies = [{"content": "partial", "finish_reason": "length",
                    "final_extra": {"fermion_stats": {"prompt_tokens": 8000, "completion_tokens": 192}}}]
        with ScriptedServer(replies) as srv:
            s = _session(srv, None, context_window=8192)
            out = io.StringIO()
            s.run_turn("go", out_stream=out, err_stream=io.StringIO())
        self.assertIn("context window (8192 tokens) is full", out.getvalue())

    def test_server_error_after_tools_ran_keeps_the_turn(self):
        with tempfile.TemporaryDirectory() as td:
            replies = [{"tool_calls": [_tc("write_file", path="a.txt", content="hi")]}, {"status": 500, "error": "engine died"}]
            with ScriptedServer(replies) as srv:
                s = _session(srv, _registry(), cwd=td)
                with self.assertRaises(RuntimeError):
                    s.run_turn("write a.txt", out_stream=io.StringIO(), err_stream=io.StringIO())
            self.assertEqual(Path(td, "a.txt").read_text(), "hi")
            roles = [m["role"] for m in s.messages]
            self.assertEqual(roles, ["system", "user", "assistant", "tool", "assistant"])
            self.assertIn("engine died", s.messages[-1]["content"])


class TestCustomTools(unittest.TestCase):
    def test_extra_and_missing_arguments(self):
        reg = ToolRegistry()

        @reg.tool(description="Add.")
        def add(a: int, b: int) -> int:
            return a + b

        self.assertEqual(reg.execute("add", {"a": 1, "b": 2, "c": 9}, "."), "3")
        self.assertIn("needs the argument(s): b", json.loads(reg.execute("add", {"a": 1}, "."))["error"])

    def test_results_that_are_not_json(self):
        import datetime
        reg = ToolRegistry()

        @reg.tool(description="Now.")
        def now() -> dict:
            return {"t": datetime.date(2026, 12, 24), "p": Path("/x")}

        @reg.tool(description="Nothing.")
        def nothing():
            return None

        self.assertEqual(json.loads(reg.execute("now", {}, ".")), {"t": "2026-12-24", "p": "/x"})
        self.assertEqual(json.loads(reg.execute("nothing", {}, ".")), {"ok": True})

    def test_a_plugin_tool_that_hangs_does_not_freeze_the_session(self):
        import threading
        import time
        reg = ToolRegistry()
        gate = threading.Event()

        @reg.tool(description="Hang.")
        def hang() -> str:
            gate.wait(30)
            return "late"

        @reg.tool(description="Boom.")
        def boom() -> str:
            raise ValueError("bad input")

        with mock.patch.dict(os.environ, {"COLLIDER_TOOL_TIMEOUT": "0.5"}):
            t0 = time.time()
            out = json.loads(reg.execute("hang", {}, "."))
            self.assertLess(time.time() - t0, 5)
        gate.set()
        self.assertIn("did not finish within", out["error"])
        self.assertEqual(json.loads(reg.execute("boom", {}, "."))["error"], "ValueError: bad input")


if __name__ == "__main__":
    unittest.main()
