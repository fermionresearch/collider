"""MCP bridge tests with mock stdio MCP servers (no model, no network, no GPU)."""
from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

from collider_cli.cli import main
from collider_cli.mcp import MCPError, MCPServerBridge, close_all_servers, load_mcp_servers_from_config
from collider_cli.tools import ToolRegistry

REPO_ROOT = Path(__file__).resolve().parent.parent

# One mock server, behaviour picked by argv[1]. Optional argv[2] is a file that receives the pid
# (and, for "spawnchild", the pid of a child process it starts).
MOCK_SERVER = textwrap.dedent(
    r'''
    import json, os, subprocess, sys, time

    mode = sys.argv[1] if len(sys.argv) > 1 else "good"
    pidfile = sys.argv[2] if len(sys.argv) > 2 else None
    pids = [os.getpid()]
    if mode == "spawnchild":
        child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        pids.append(child.pid)
    if pidfile:
        with open(pidfile, "w") as f:
            f.write(" ".join(str(p) for p in pids))

    if mode == "crash":
        sys.stderr.write("Traceback (most recent call last):\n  ...\nRuntimeError: boom, missing API token\n")
        sys.exit(3)
    if mode == "hang":
        time.sleep(120)
        sys.exit(0)

    TOOL = {"name": "echo_" + mode, "description": "Echo text back",
            "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}

    def reply(rid, result):
        sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}) + "\n")
        sys.stdout.flush()

    for line in sys.stdin:
        req = json.loads(line)
        method, rid = req.get("method"), req.get("id")
        if rid is None:
            continue
        if mode == "garbage":
            sys.stdout.write("server ready, listening...\n")
            sys.stdout.flush()
            continue
        if mode == "badresult" and method == "initialize":
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "result": "not-an-object"}) + "\n")
            sys.stdout.flush()
            continue
        if mode == "noresult" and method == "initialize":
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid}) + "\n")
            sys.stdout.flush()
            continue
        if method == "initialize":
            # A server notification before the answer must be ignored.
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/message", "params": {}}) + "\n")
            reply(rid, {"protocolVersion": "2024-11-05", "capabilities": {"tools": {}}, "serverInfo": {"name": mode}})
        elif method == "tools/list":
            reply(rid, {"tools": [TOOL]})
        elif method == "tools/call":
            if mode == "hangcall":
                time.sleep(120)
            reply(rid, {"content": [{"type": "text", "text": "echo:" + req["params"]["arguments"].get("text", "")}]})
        else:
            sys.stdout.write(json.dumps({"jsonrpc": "2.0", "id": rid, "error": {"code": -32601, "message": "nope"}}) + "\n")
            sys.stdout.flush()
    '''
)


def _alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # In containers / PID namespaces, a terminated orphan may remain as a zombie (state 'Z')
    # if PID 1 does not reap it promptly; os.kill(pid, 0) still succeeds for zombies.
    try:
        stat_txt = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        rparen = stat_txt.rfind(")")
        if rparen != -1 and stat_txt[rparen + 2 : rparen + 3] == "Z":
            return False
    except OSError:
        pass
    return True


def _wait_dead(pid: int, timeout: float = 5.0) -> bool:
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        try:  # reap if it is our own child
            os.waitpid(pid, os.WNOHANG)
        except ChildProcessError:
            pass
        time.sleep(0.05)
    return not _alive(pid)


class MCPTestBase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        self.cfg_dir = self.tmp / "cfg"
        self.cfg_dir.mkdir()
        (self.cfg_dir / "mock_server.py").write_text(MOCK_SERVER, encoding="utf-8")
        self.elsewhere = self.tmp / "elsewhere"
        self.elsewhere.mkdir()
        self._old_cwd = os.getcwd()
        os.chdir(self.elsewhere)  # never run from the config's directory or the repo root
        self.warnings: list[str] = []

    def tearDown(self):
        os.chdir(self._old_cwd)
        close_all_servers()
        self._tmp.cleanup()

    def write_config(self, servers: dict, name: str = "mcp.json") -> Path:
        p = self.cfg_dir / name
        p.write_text(json.dumps({"mcpServers": servers}), encoding="utf-8")
        return p

    def server(self, mode: str, **extra) -> dict:
        cfg = {"command": sys.executable, "args": ["mock_server.py", mode]}
        cfg.update(extra)
        return cfg

    def load(self, cfg_path, reg=None):
        reg = reg if reg is not None else ToolRegistry()
        bridges = load_mcp_servers_from_config(cfg_path, reg, warn=self.warnings.append)
        self.addCleanup(lambda: [b.close() for b in bridges])
        return reg, bridges


class TestMCPConfig(MCPTestBase):
    def test_example_config_works_from_any_directory(self):
        reg, bridges = self.load(REPO_ROOT / "examples" / "mcp_servers.example.json")
        self.assertEqual(self.warnings, [])
        self.assertEqual([b.name for b in bridges], ["demo"])
        out = json.loads(reg.execute("mcp_add", {"a": 17, "b": 23}, str(self.elsewhere)))
        self.assertEqual(out, {"sum": 40})

    def test_relative_command_args_and_cwd_resolve_against_config_dir(self):
        sub = self.cfg_dir / "servers"
        sub.mkdir()
        (sub / "mock_server.py").write_text(MOCK_SERVER, encoding="utf-8")
        launcher = self.cfg_dir / "run_server.sh"
        launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n', encoding="utf-8")
        launcher.chmod(0o755)
        pidfile = self.tmp / "cwd_check.txt"
        cfg = self.write_config(
            {
                "rel": {"command": "./run_server.sh", "args": ["servers/mock_server.py", "good", str(pidfile)]},
                "withcwd": {"command": sys.executable, "args": ["mock_server.py", "cwdmode"], "cwd": "servers"},
            }
        )
        reg, bridges = self.load(cfg)
        self.assertEqual(self.warnings, [])
        self.assertEqual(sorted(b.name for b in bridges), ["rel", "withcwd"])
        self.assertEqual(bridges[1].cwd, str(sub.resolve()))
        self.assertEqual(reg.execute("echo_good", {"text": "hi"}, "."), "echo:hi")
        self.assertEqual(reg.execute("echo_cwdmode", {"text": "x"}, "."), "echo:x")

    def test_missing_config_file_is_one_line_not_a_crash(self):
        reg, bridges = self.load(self.tmp / "nope.json")
        self.assertEqual(bridges, [])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("MCP config not found", self.warnings[0])

    def test_invalid_json_config(self):
        p = self.cfg_dir / "bad.json"
        p.write_text("{not json", encoding="utf-8")
        _, bridges = self.load(p)
        self.assertEqual(bridges, [])
        self.assertIn("not valid JSON", self.warnings[0])

    def test_missing_server_script_is_skipped(self):
        cfg = self.write_config(
            {"gone": {"command": sys.executable, "args": ["does_not_exist.py"]}, "ok": self.server("good")}
        )
        reg, bridges = self.load(cfg)
        self.assertEqual([b.name for b in bridges], ["ok"])
        self.assertEqual(len(self.warnings), 1)
        self.assertIn("'gone' skipped", self.warnings[0])
        self.assertIn("does_not_exist.py", self.warnings[0])
        self.assertEqual(reg.execute("echo_good", {"text": "a"}, "."), "echo:a")

    def test_missing_command_is_skipped(self):
        cfg = self.write_config({"nocmd": {"command": "collider-no-such-binary-xyz"}, "ok": self.server("good")})
        _, bridges = self.load(cfg)
        self.assertEqual([b.name for b in bridges], ["ok"])
        self.assertIn("command not found: collider-no-such-binary-xyz", self.warnings[0])


class TestMCPFailures(MCPTestBase):
    def test_server_that_crashes_at_start_is_skipped_with_reason(self):
        cfg = self.write_config({"crashy": self.server("crash"), "ok": self.server("good")})
        reg, bridges = self.load(cfg)
        self.assertEqual([b.name for b in bridges], ["ok"])
        self.assertEqual(len(self.warnings), 1)
        w = self.warnings[0]
        self.assertIn("'crashy' skipped", w)
        self.assertIn("exit code 3", w)
        self.assertIn("boom, missing API token", w)
        self.assertNotIn("\n", w)
        self.assertEqual(reg.execute("echo_good", {"text": "still works"}, "."), "echo:still works")

    def test_server_that_hangs_at_start_times_out_and_is_stopped(self):
        pidfile = self.tmp / "hang.pid"
        cfg = self.write_config(
            {"hung": self.server("hang", startupTimeout=1), "ok": self.server("good")}
        )
        cfg_data = json.loads(cfg.read_text())
        cfg_data["mcpServers"]["hung"]["args"].append(str(pidfile))
        cfg.write_text(json.dumps(cfg_data))
        t0 = time.monotonic()
        _, bridges = self.load(cfg)
        self.assertLess(time.monotonic() - t0, 10)
        self.assertEqual([b.name for b in bridges], ["ok"])
        self.assertIn("'hung' skipped: no answer to initialize within 1s", self.warnings[0])
        pid = int(pidfile.read_text().split()[0])
        self.assertTrue(_wait_dead(pid), "hung MCP server was not stopped")

    def test_garbage_stdout_reports_non_json_output(self):
        cfg = self.write_config({"noisy": self.server("garbage", startupTimeout=1)})
        _, bridges = self.load(cfg)
        self.assertEqual(bridges, [])
        self.assertIn("non-JSON-RPC output", self.warnings[0])
        self.assertIn("server ready", self.warnings[0])

    def test_malformed_jsonrpc_result_is_skipped(self):
        cfg = self.write_config({"bad1": self.server("badresult"), "bad2": self.server("noresult"), "ok": self.server("good")})
        _, bridges = self.load(cfg)
        self.assertEqual([b.name for b in bridges], ["ok"])
        self.assertEqual(len(self.warnings), 2)
        for w in self.warnings:
            self.assertIn("malformed JSON-RPC answer to initialize", w)

    def test_tool_call_timeout_returns_error_and_does_not_freeze(self):
        cfg = self.write_config({"slow": self.server("hangcall", timeout=1)})
        reg, bridges = self.load(cfg)
        self.assertEqual(len(bridges), 1)
        t0 = time.monotonic()
        out = json.loads(reg.execute("echo_hangcall", {"text": "x"}, "."))
        self.assertLess(time.monotonic() - t0, 5)
        self.assertIn("no answer to tools/call within 1s", out["error"])

    def test_server_dying_mid_session_gives_tool_error(self):
        cfg = self.write_config({"ok": self.server("good")})
        reg, bridges = self.load(cfg)
        bridges[0]._proc.kill()
        bridges[0]._proc.wait()
        out = json.loads(reg.execute("echo_good", {"text": "x"}, "."))
        self.assertIn("MCP server 'ok'", out["error"])

    def test_bridge_start_raises_mcperror_not_traceback_types(self):
        br = MCPServerBridge("x", sys.executable, [str(self.cfg_dir / "mock_server.py"), "crash"])
        with self.assertRaises(MCPError):
            br.start()
        self.assertIsNone(br._proc)


class TestMCPProcessLifecycle(MCPTestBase):
    @unittest.skipUnless(os.name == "posix", "process groups are POSIX only")
    def test_server_runs_in_own_session_so_ctrl_c_does_not_reach_it(self):
        cfg = self.write_config({"ok": self.server("good")})
        _, bridges = self.load(cfg)
        pid = bridges[0]._proc.pid
        self.assertNotEqual(os.getsid(pid), os.getsid(0))
        self.assertEqual(os.getpgid(pid), pid)

    @unittest.skipUnless(os.name == "posix", "process groups are POSIX only")
    def test_close_stops_server_and_its_children(self):
        pidfile = self.tmp / "spawn.pid"
        cfg = self.write_config({"kids": {"command": sys.executable, "args": ["mock_server.py", "spawnchild", str(pidfile)]}})
        _, bridges = self.load(cfg)
        self.assertEqual(len(bridges), 1)
        server_pid, child_pid = (int(x) for x in pidfile.read_text().split())
        self.assertTrue(_alive(child_pid))
        close_all_servers()  # what atexit runs
        self.assertTrue(_wait_dead(server_pid))
        self.assertTrue(_wait_dead(child_pid), "MCP server child process was left running")
        bridges[0].close()  # idempotent


class TestMCPCli(MCPTestBase):
    def _run_cli(self, argv):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = main(argv)
        return code, out.getvalue(), err.getvalue()

    def test_collider_tools_with_bad_servers_prints_one_line_each(self):
        cfg = self.write_config(
            {
                "crashy": self.server("crash"),
                "hung": self.server("hang", startupTimeout=1),
                "gone": {"command": sys.executable, "args": ["missing.py"]},
                "ok": self.server("good"),
            }
        )
        code, out, err = self._run_cli(["tools", "--mcp-config", str(cfg)])
        self.assertEqual(code, 0)
        self.assertNotIn("Traceback", out + err)
        err_lines = [ln for ln in err.splitlines() if ln.strip()]
        self.assertEqual(len(err_lines), 3, err)
        for name in ("crashy", "hung", "gone"):
            self.assertTrue(any(f"MCP server '{name}' skipped" in ln for ln in err_lines), err)
        self.assertIn("echo_good", out)
        self.assertIn("mcp:ok", out)

    def test_collider_tools_with_example_config_from_other_directory(self):
        code, out, err = self._run_cli(["tools", "--mcp-config", str(REPO_ROOT / "examples" / "mcp_servers.example.json")])
        self.assertEqual(code, 0)
        self.assertEqual(err.strip(), "")
        self.assertIn("mcp_add", out)

    def test_collider_tools_with_missing_config(self):
        code, out, err = self._run_cli(["tools", "--mcp-config", "no_such_config.json"])
        self.assertEqual(code, 0)
        self.assertNotIn("Traceback", out + err)
        self.assertIn("MCP config not found", err)

    def test_collider_run_with_bad_mcp_config_has_no_traceback(self):
        # --no-autostart and an unused port: nothing is loaded, nothing touches port 8000.
        cfg = self.write_config({"crashy": self.server("crash")})
        code, out, err = self._run_cli(
            ["--no-autostart", "--base-url", "http://127.0.0.1:9/v1", "--mcp-config", str(cfg), "hello"]
        )
        self.assertNotIn("Traceback", out + err)
        self.assertIn("MCP server 'crashy' skipped", err)
        self.assertEqual(code, 1)  # no model server reachable


if __name__ == "__main__":
    unittest.main()
