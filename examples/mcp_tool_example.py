#!/usr/bin/env python3
"""Minimal zero-dependency MCP stdio server example for Fermion Collider.

Attach this server with (paths in the config are relative to the config file, so this works
from any directory):
  collider tools --mcp-config examples/mcp_servers.example.json
  collider --mcp-config examples/mcp_servers.example.json "Add 17 and 23 using mcp_add"
"""
from __future__ import annotations

import json
import sys


TOOLS = [
    {
        "name": "mcp_add",
        "description": "Add two numbers via a local MCP stdio server.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "a": {"type": "number", "description": "First number"},
                "b": {"type": "number", "description": "Second number"},
            },
            "required": ["a", "b"],
        },
    }
]


def _reply(req_id, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": req_id}
    if error is not None:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        method = req.get("method")
        req_id = req.get("id")
        params = req.get("params") or {}

        if method == "initialize":
            _reply(
                req_id,
                {
                    "protocolVersion": "2024-11-05",
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "collider-mcp-example", "version": "1.0.0"},
                },
            )
        elif method == "notifications/initialized":
            continue
        elif method == "tools/list":
            _reply(req_id, {"tools": TOOLS})
        elif method == "tools/call":
            name = params.get("name")
            args = params.get("arguments") or {}
            if name == "mcp_add":
                total = float(args.get("a", 0)) + float(args.get("b", 0))
                val = int(total) if total.is_integer() else total
                _reply(req_id, {"content": [{"type": "text", "text": json.dumps({"sum": val})}]})
            else:
                _reply(req_id, error={"code": -32601, "message": f"Unknown tool: {name}"})
        elif req_id is not None:
            _reply(req_id, error={"code": -32601, "message": f"Method not found: {method}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
