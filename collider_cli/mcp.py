"""Zero-dependency Model Context Protocol (MCP) stdio bridge for Fermion Collider.

Connects any local stdio MCP server (`tools/list` + `tools/call` over JSON-RPC 2.0)
and exposes its tools directly inside Collider's OpenAI tool registry.

Servers that fail to start, hang, or speak malformed JSON-RPC are skipped with one
clear line on stderr; the other servers keep working. Every request has a timeout,
and every server process (with its children) is stopped when Collider exits.
"""
from __future__ import annotations

import atexit
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

from .tools import ToolRegistry, ToolSpec

DEFAULT_STARTUP_TIMEOUT = 30.0
DEFAULT_CALL_TIMEOUT = 120.0

_LIVE: "weakref.WeakSet[MCPServerBridge]" = weakref.WeakSet()


def _one_line(text: str, limit: int = 300) -> str:
    s = " ".join(str(text).split())
    return s if len(s) <= limit else s[: limit - 3] + "..."


def _env_float(name: str, default: float) -> float:
    try:
        v = float(os.environ.get(name, ""))
        return v if v > 0 else default
    except ValueError:
        return default


class MCPError(RuntimeError):
    """An MCP server could not be started, stopped, timed out, or answered with an error."""

    def __init__(self, server: str, reason: str):
        self.server = server
        self.reason = _one_line(reason)
        super().__init__(f"MCP server {server!r}: {self.reason}")


class MCPServerBridge:
    """Minimal JSON-RPC 2.0 stdio client for a single MCP server process."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: Optional[float] = None,
        cwd: Optional[str] = None,
        startup_timeout: Optional[float] = None,
    ):
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.timeout = float(timeout) if timeout else _env_float("COLLIDER_MCP_TIMEOUT", DEFAULT_CALL_TIMEOUT)
        self.startup_timeout = (
            float(startup_timeout)
            if startup_timeout
            else _env_float("COLLIDER_MCP_STARTUP_TIMEOUT", DEFAULT_STARTUP_TIMEOUT)
        )
        self.cwd = cwd
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 1
        self._lines: "queue.Queue[Optional[str]]" = queue.Queue()
        self._stderr_file = None
        self._bad_lines = 0
        self._last_bad_line = ""

    # -- process management -------------------------------------------------

    def start(self) -> Dict[str, Any]:
        """Start the server process and run the MCP `initialize` handshake."""
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        # stderr goes to a temp file: a chatty server can never fill a pipe and block.
        self._stderr_file = tempfile.TemporaryFile()
        popen_kw: Dict[str, Any] = {}
        if os.name == "posix":
            # Own process group, so Ctrl-C in the terminal does not kill the server mid-session.
            popen_kw["start_new_session"] = True
        try:
            self._proc = subprocess.Popen(
                [self.command, *self.args],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=self._stderr_file,
                env=merged_env,
                cwd=self.cwd,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                **popen_kw,
            )
        except FileNotFoundError:
            self.close()
            if self.cwd and not Path(self.cwd).is_dir():
                raise MCPError(self.name, f"working directory not found: {self.cwd}") from None
            raise MCPError(self.name, f"command not found: {self.command}") from None
        except OSError as exc:
            self.close()
            raise MCPError(self.name, f"could not start {self.command}: {exc.strerror or exc}") from None
        _LIVE.add(self)
        threading.Thread(target=self._reader, args=(self._proc.stdout,), daemon=True).start()
        try:
            init_res = self._rpc(
                "initialize",
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {},
                    "clientInfo": {"name": "fermion-collider", "version": _collider_version()},
                },
                timeout=self.startup_timeout,
            )
            self._notify("notifications/initialized", {})
        except BaseException:
            self.close()
            raise
        return init_res

    def close(self) -> None:
        """Stop the server and any processes it started. Safe to call more than once."""
        proc = self._proc
        self._proc = None
        _LIVE.discard(self)
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.close()
            except Exception:
                pass
            try:
                proc.wait(timeout=0.5)
            except subprocess.TimeoutExpired:
                _signal_tree(proc, signal.SIGTERM)
                try:
                    proc.wait(timeout=2.0)
                except subprocess.TimeoutExpired:
                    _signal_tree(proc, getattr(signal, "SIGKILL", signal.SIGTERM))
                    try:
                        proc.wait(timeout=2.0)
                    except Exception:
                        pass
            except Exception:
                pass
            # The server exited; stop anything it left running in its process group.
            _signal_tree(proc, signal.SIGTERM, leader_gone=True)
            try:
                if proc.stdout:
                    proc.stdout.close()
            except Exception:
                pass
        f = self._stderr_file
        self._stderr_file = None
        if f is not None:
            try:
                f.close()
            except Exception:
                pass

    @property
    def running(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def __enter__(self) -> "MCPServerBridge":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # -- JSON-RPC -------------------------------------------------------------

    def _reader(self, stream) -> None:
        try:
            for line in stream:
                self._lines.put(line)
        except Exception:
            pass
        finally:
            self._lines.put(None)

    def _stderr_tail(self) -> str:
        f = self._stderr_file
        if f is None:
            return ""
        try:
            f.flush()
            f.seek(0)
            lines = [ln.strip() for ln in f.read().decode("utf-8", errors="replace").splitlines() if ln.strip()]
            return lines[-1] if lines else ""
        except Exception:
            return ""

    def _died_reason(self, method: str) -> str:
        code = None
        if self._proc is not None:
            try:
                code = self._proc.wait(timeout=0.5)
            except Exception:
                code = self._proc.poll()
        reason = f"exited during {method}" + (f" (exit code {code})" if code is not None else "")
        tail = self._stderr_tail()
        if tail:
            reason += f": {tail}"
        elif self._bad_lines:
            reason += f"; it printed non-JSON-RPC output: {self._last_bad_line!r}"
        return reason

    def _write(self, msg: Dict[str, Any], method: str) -> None:
        if not self._proc or not self._proc.stdin:
            raise MCPError(self.name, "is not running")
        try:
            self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()
        except (BrokenPipeError, OSError, ValueError):
            raise MCPError(self.name, self._died_reason(method)) from None

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        self._write({"jsonrpc": "2.0", "method": method, "params": params}, method)

    def _rpc(self, method: str, params: Dict[str, Any], timeout: Optional[float] = None) -> Dict[str, Any]:
        limit = float(timeout if timeout is not None else self.timeout)
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            self._write({"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}, method)
            deadline = time.monotonic() + limit
            while True:
                left = deadline - time.monotonic()
                if left <= 0:
                    reason = f"no answer to {method} within {limit:g}s"
                    if self._bad_lines:
                        reason += f"; it printed non-JSON-RPC output: {self._last_bad_line!r}"
                    raise MCPError(self.name, reason)
                try:
                    line = self._lines.get(timeout=min(left, 0.25))
                except queue.Empty:
                    continue
                if line is None:
                    self._lines.put(None)
                    raise MCPError(self.name, self._died_reason(method))
                line = line.strip()
                if not line:
                    continue
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    self._bad_lines += 1
                    self._last_bad_line = _one_line(line, 80)
                    continue
                if not isinstance(resp, dict):
                    self._bad_lines += 1
                    self._last_bad_line = _one_line(line, 80)
                    continue
                if "method" in resp:
                    continue  # server notification or request; Collider does not answer these
                if resp.get("id") != req_id:
                    continue  # late answer to an earlier, timed-out or interrupted request
                if resp.get("error") is not None:
                    err = resp["error"]
                    msg = err.get("message") if isinstance(err, dict) else err
                    raise MCPError(self.name, f"{method} failed: {msg}")
                if "result" not in resp:
                    raise MCPError(self.name, f"malformed JSON-RPC answer to {method} (no result or error)")
                res = resp["result"]
                if res is None:
                    return {}
                if not isinstance(res, dict):
                    raise MCPError(self.name, f"malformed JSON-RPC answer to {method} (result is not an object)")
                return res

    # -- MCP methods ----------------------------------------------------------

    def list_tools(self, timeout: Optional[float] = None) -> List[Dict[str, Any]]:
        res = self._rpc("tools/list", {}, timeout=timeout)
        tools = res.get("tools") or []
        if not isinstance(tools, list):
            raise MCPError(self.name, "malformed tools/list answer (tools is not a list)")
        return [t for t in tools if isinstance(t, dict)]

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> str:
        res = self._rpc("tools/call", {"name": tool_name, "arguments": arguments})
        content = res.get("content")
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")))
                else:
                    parts.append(json.dumps(item, ensure_ascii=False))
            text = "\n".join(parts)
        else:
            text = json.dumps(res, ensure_ascii=False)
        if res.get("isError"):
            return json.dumps({"error": text or f"{tool_name} failed"}, ensure_ascii=False)
        return text

    def register_into(self, registry: ToolRegistry, *, prefix: bool = False) -> List[str]:
        """Discover all tools from this MCP server and register them in `ToolRegistry`."""
        added: List[str] = []
        for t in self.list_tools(timeout=self.startup_timeout):
            orig_name = str(t.get("name") or "")
            if not orig_name:
                continue
            reg_name = f"{self.name}__{orig_name}" if prefix else orig_name
            schema = t.get("inputSchema")
            if not isinstance(schema, dict):
                schema = {"type": "object", "properties": {}, "required": []}
            desc = str(t.get("description") or f"MCP tool {orig_name} from {self.name}")

            def _make_handler(remote_name: str):
                def _handler(args: Dict[str, Any], _base_dir: str) -> str:
                    try:
                        return self.call_tool(remote_name, args)
                    except MCPError as exc:
                        return json.dumps({"error": str(exc)}, ensure_ascii=False)

                return _handler

            registry.register(
                ToolSpec(
                    name=reg_name,
                    description=desc,
                    parameters=schema,
                    handler=_make_handler(orig_name),
                    source=f"mcp:{self.name}",
                )
            )
            added.append(reg_name)
        return added


def _signal_tree(proc: subprocess.Popen, sig: int, *, leader_gone: bool = False) -> None:
    """Signal the server's process group (POSIX) or the process itself."""
    if os.name == "posix":
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError, OSError):
            pass
        return
    if leader_gone:
        return
    try:
        if sig == signal.SIGTERM:
            proc.terminate()
        else:
            proc.kill()
    except Exception:
        pass


def close_all_servers() -> None:
    """Stop every MCP server Collider started (also runs at interpreter exit)."""
    for br in list(_LIVE):
        try:
            br.close()
        except Exception:
            pass


atexit.register(close_all_servers)


def _collider_version() -> str:
    try:
        from . import __version__

        return str(__version__)
    except Exception:
        return "1.0"


def _looks_like_path(value: str) -> bool:
    return "/" in value or "\\" in value or value.startswith(".") or os.path.splitext(value)[1] != ""


def _resolve_relative(value: str, config_dir: Path) -> str:
    """Resolve a relative path against the config file's directory.

    Values that are not relative paths (flags, module names, absolute paths) are kept. A path that
    exists next to the config file wins; a path that only exists in the current directory is kept
    as is, so older configs written relative to the working directory still run.
    """
    if not value or value.startswith("-"):
        return value
    expanded = os.path.expanduser(value)
    if os.path.isabs(expanded):
        return expanded
    if not _looks_like_path(value):
        return value
    cand = config_dir / expanded
    if cand.exists():
        return str(cand.resolve())
    return value


def _resolve_command(cmd: str, config_dir: Path) -> str:
    cmd = os.path.expanduser(cmd)
    if cmd in ("python", "python3") and shutil.which(cmd) is None:
        return sys.executable
    return _resolve_relative(cmd, config_dir)


def _positive_float(value: Any) -> Optional[float]:
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if v > 0 else None


def _default_warn(message: str) -> None:
    print(f"✗ {message}", file=sys.stderr, flush=True)


def load_mcp_servers_from_config(
    config_path: str | Path,
    registry: ToolRegistry,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> List[MCPServerBridge]:
    """Load and attach all MCP servers declared in a standard `mcpServers` JSON file.

    Relative paths in `command`, `args` and `cwd` are resolved against the config file's directory,
    so a config works from any directory. Optional per-server `timeout` and `startupTimeout` are in
    seconds. A server that fails to start, hangs or answers malformed JSON-RPC is skipped with one
    line through `warn` (stderr by default); the servers that started are returned and stay attached.
    """
    warn = warn or _default_warn
    p = Path(config_path).expanduser()
    try:
        p = p.resolve()
        data = json.loads(p.read_text(encoding="utf-8"))
    except FileNotFoundError:
        warn(f"MCP config not found: {p}; no MCP servers attached")
        return []
    except json.JSONDecodeError as exc:
        warn(f"MCP config {p} is not valid JSON ({exc}); no MCP servers attached")
        return []
    except (OSError, UnicodeDecodeError) as exc:
        warn(f"Could not read MCP config {p} ({_one_line(str(exc))}); no MCP servers attached")
        return []
    servers_cfg = data.get("mcpServers", data.get("servers")) if isinstance(data, dict) else None
    if not isinstance(servers_cfg, dict):
        warn(f'MCP config {p} needs an "mcpServers" object of name -> server; no MCP servers attached')
        return []
    cfg_dir = p.parent
    bridges: List[MCPServerBridge] = []
    try:
        for name, cfg in servers_cfg.items():
            name = str(name)
            if not isinstance(cfg, dict) or not isinstance(cfg.get("command"), str) or not cfg.get("command"):
                warn(f'MCP server {name!r} skipped: no "command" in {p.name}')
                continue
            if cfg.get("disabled") is True:
                continue
            args = cfg.get("args") or []
            env = cfg.get("env") or {}
            if not isinstance(args, list) or not isinstance(env, dict):
                warn(f'MCP server {name!r} skipped: "args" must be a list and "env" an object')
                continue
            cwd = cfg.get("cwd")
            if cwd:
                cwd_p = Path(os.path.expanduser(str(cwd)))
                cwd = str(cwd_p if cwd_p.is_absolute() else (cfg_dir / cwd_p).resolve())
            br = MCPServerBridge(
                name=name,
                command=_resolve_command(str(cfg["command"]), cfg_dir),
                args=[_resolve_relative(str(a), cfg_dir) for a in args],
                env={str(k): str(v) for k, v in env.items()},
                cwd=cwd,
                timeout=_positive_float(cfg.get("timeout")),
                startup_timeout=_positive_float(cfg.get("startupTimeout")),
            )
            try:
                br.start()
                br.register_into(registry, prefix=bool(cfg.get("prefix", False)))
            except MCPError as exc:
                br.close()
                warn(f"MCP server {name!r} skipped: {exc.reason}")
                continue
            except Exception as exc:
                br.close()
                warn(f"MCP server {name!r} skipped: {type(exc).__name__}: {_one_line(str(exc))}")
                continue
            bridges.append(br)
    except BaseException:
        # Ctrl-C (or exit) during startup: stop what already started, then let it through.
        for b in bridges:
            b.close()
        raise
    return bridges
