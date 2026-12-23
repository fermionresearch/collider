"""Zero-dependency Model Context Protocol (MCP) stdio bridge for Fermion Collider.

Connects any local stdio MCP server (`tools/list` + `tools/call` over JSON-RPC 2.0)
and exposes its tools directly inside Collider's OpenAI tool registry.
"""
from __future__ import annotations

import json
import os
import subprocess
import threading
from pathlib import Path
from typing import Any, Dict, List, Optional

from .tools import ToolRegistry, ToolSpec


class MCPServerBridge:
    """Minimal JSON-RPC 2.0 stdio client for a single MCP server process."""

    def __init__(
        self,
        name: str,
        command: str,
        args: Optional[List[str]] = None,
        env: Optional[Dict[str, str]] = None,
        timeout: float = 30.0,
    ):
        self.name = name
        self.command = command
        self.args = list(args or [])
        self.env = dict(env or {})
        self.timeout = float(timeout)
        self._proc: Optional[subprocess.Popen] = None
        self._lock = threading.Lock()
        self._next_id = 1

    def start(self) -> Dict[str, Any]:
        merged_env = dict(os.environ)
        merged_env.update(self.env)
        self._proc = subprocess.Popen(
            [self.command, *self.args],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=merged_env,
            text=True,
            bufsize=1,
            # Own process group: Ctrl-C in the terminal must not kill the MCP server mid-session.
            start_new_session=(os.name == "posix"),
        )
        init_res = self._rpc(
            "initialize",
            {
                "protocolVersion": "2024-11-05",
                "capabilities": {},
                "clientInfo": {"name": "fermion-collider", "version": "1.0.0"},
            },
        )
        self._notify("notifications/initialized", {})
        return init_res

    def _notify(self, method: str, params: Dict[str, Any]) -> None:
        if not self._proc or not self._proc.stdin:
            return
        msg = {"jsonrpc": "2.0", "method": method, "params": params}
        self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
        self._proc.stdin.flush()

    def _rpc(self, method: str, params: Dict[str, Any]) -> Dict[str, Any]:
        with self._lock:
            if not self._proc or not self._proc.stdin or not self._proc.stdout:
                raise RuntimeError(f"MCP server {self.name!r} is not running")
            req_id = self._next_id
            self._next_id += 1
            msg = {"jsonrpc": "2.0", "id": req_id, "method": method, "params": params}
            self._proc.stdin.write(json.dumps(msg, ensure_ascii=False) + "\n")
            self._proc.stdin.flush()

            while True:
                line = self._proc.stdout.readline()
                if not line:
                    err = ""
                    try:
                        err = self._proc.stderr.read() if self._proc.stderr else ""
                    except Exception:
                        pass
                    raise RuntimeError(f"MCP server {self.name!r} closed stdout unexpectedly: {err}")
                line = line.strip()
                if not line:
                    continue
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if resp.get("id") != req_id:
                    continue
                if "error" in resp and resp["error"]:
                    raise RuntimeError(f"MCP error from {self.name!r}: {resp['error']}")
                return resp.get("result") or {}

    def list_tools(self) -> List[Dict[str, Any]]:
        res = self._rpc("tools/list", {})
        return list(res.get("tools") or [])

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
            return "\n".join(parts)
        return json.dumps(res, ensure_ascii=False)

    def register_into(self, registry: ToolRegistry, *, prefix: bool = False) -> List[str]:
        """Discover all tools from this MCP server and register them in `ToolRegistry`."""
        added: List[str] = []
        for t in self.list_tools():
            orig_name = str(t.get("name") or "")
            if not orig_name:
                continue
            reg_name = f"{self.name}__{orig_name}" if prefix else orig_name
            schema = t.get("inputSchema") or {"type": "object", "properties": {}, "required": []}
            desc = str(t.get("description") or f"MCP tool {orig_name} from {self.name}")

            def _make_handler(remote_name: str):
                def _handler(args: Dict[str, Any], _base_dir: str) -> str:
                    return self.call_tool(remote_name, args)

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

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.stdin:
                self._proc.stdin.close()
        except Exception:
            pass
        try:
            self._proc.terminate()
            self._proc.wait(timeout=2.0)
        except Exception:
            try:
                self._proc.kill()
            except Exception:
                pass
        for stream in (self._proc.stdout, self._proc.stderr):
            try:
                if stream:
                    stream.close()
            except Exception:
                pass
        self._proc = None

    def __enter__(self) -> "MCPServerBridge":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


def load_mcp_servers_from_config(config_path: str | Path, registry: ToolRegistry) -> List[MCPServerBridge]:
    """Load and attach all MCP servers declared in a standard `mcpServers` JSON file."""
    p = Path(config_path).expanduser().resolve()
    data = json.loads(p.read_text(encoding="utf-8"))
    servers_cfg = data.get("mcpServers") or data.get("servers") or {}
    bridges: List[MCPServerBridge] = []
    for name, cfg in servers_cfg.items():
        if not isinstance(cfg, dict) or not cfg.get("command"):
            continue
        br = MCPServerBridge(
            name=str(name),
            command=str(cfg["command"]),
            args=[str(a) for a in (cfg.get("args") or [])],
            env={str(k): str(v) for k, v in (cfg.get("env") or {}).items()},
        )
        br.start()
        br.register_into(registry, prefix=bool(cfg.get("prefix", False)))
        bridges.append(br)
    return bridges
