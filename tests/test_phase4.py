"""Phase 4 tests: Streamable HTTP/SSE MCP bridge, live tools/list_changed, MCP resources, content formatting, client retries & keep-alive."""
from __future__ import annotations

import base64
import json
import os
import sys
import tempfile
import textwrap
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.client import ColliderClient
from collider_cli.mcp import (
    HTTPMCPServerBridge,
    MCPServerBridge,
    format_mcp_content,
    load_mcp_servers_from_config,
)
from collider_cli.tools import ToolRegistry


class _MockHTTPMCPServer:
    """In-process Streamable HTTP + SSE MCP server for deterministic testing."""

    def __init__(self, *, use_sse: bool = False):
        self.use_sse = use_sse
        self.session_id = "sess-abc-123"
        self.seen_headers: list[dict] = []
        self.deleted_sessions: list[str] = []
        self.tools = [
            {
                "name": "ping",
                "description": "Ping remote server",
                "inputSchema": {"type": "object", "properties": {"msg": {"type": "string"}}, "required": ["msg"]},
            }
        ]
        self.emit_tools_changed = False
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_DELETE(self):
                sid = self.headers.get("Mcp-Session-Id")
                if sid:
                    outer.deleted_sessions.append(sid)
                self.send_response(204)
                self.send_header("Content-Length", "0")
                self.end_headers()

            def do_POST(self):
                outer.seen_headers.append(dict(self.headers.items()))
                clen = int(self.headers.get("Content-Length", "0"))
                req = json.loads(self.rfile.read(clen).decode("utf-8")) if clen else {}
                method = req.get("method")
                rid = req.get("id")

                if rid is None:
                    self.send_response(202)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return

                if method == "initialize":
                    result = {
                        "protocolVersion": "2024-11-05",
                        "capabilities": {"tools": {"listChanged": True}, "resources": {}},
                        "serverInfo": {"name": "mock-http-mcp"},
                    }
                elif method == "tools/list":
                    result = {"tools": list(outer.tools)}
                elif method == "tools/call":
                    tname = req["params"]["name"]
                    targs = req["params"].get("arguments") or {}
                    if tname == "ping":
                        result = {"content": [{"type": "text", "text": f"pong:{targs.get('msg', '')}"}]}
                    elif tname == "extra_tool":
                        result = {"content": [{"type": "text", "text": "extra-ok"}]}
                    else:
                        result = {"isError": True, "content": [{"type": "text", "text": f"unknown {tname}"}]}
                elif method == "resources/list":
                    result = {"resources": [{"uri": "mem://notes/1", "name": "Note 1", "mimeType": "text/plain"}]}
                elif method == "resources/read":
                    uri = req["params"]["uri"]
                    result = {"contents": [{"uri": uri, "mimeType": "text/plain", "text": "hello resource"}]}
                else:
                    result = {}

                rpc_reply = {"jsonrpc": "2.0", "id": rid, "result": result}
                if outer.use_sse:
                    events = []
                    if outer.emit_tools_changed and method == "tools/call":
                        outer.emit_tools_changed = False
                        events.append({"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {}})
                    events.append(rpc_reply)
                    body = "".join(f"data: {json.dumps(ev)}\n\n" for ev in events).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Mcp-Session-Id", outer.session_id)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                else:
                    body = json.dumps(rpc_reply).encode("utf-8")
                    self.send_response(200)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Mcp-Session-Id", outer.session_id)
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)

        self._srv = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._srv.daemon_threads = True
        self.url = f"http://127.0.0.1:{self._srv.server_address[1]}/mcp"

    def __enter__(self) -> "_MockHTTPMCPServer":
        threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *_exc):
        self._srv.shutdown()
        self._srv.server_close()


class TestHTTPMCPBridge(unittest.TestCase):
    def test_http_json_mcp_config_headers_session_and_resources(self):
        with _MockHTTPMCPServer(use_sse=False) as srv, tempfile.TemporaryDirectory() as td:
            cfg = Path(td, "mcp.json")
            cfg.write_text(
                json.dumps(
                    {
                        "mcpServers": {
                            "remote": {
                                "url": srv.url,
                                "headers": {"Authorization": "Bearer ${TEST_MCP_TOKEN}"},
                            }
                        }
                    }
                ),
                encoding="utf-8",
            )
            reg = ToolRegistry()
            warnings: list[str] = []
            with mock.patch.dict(os.environ, {"TEST_MCP_TOKEN": "tok-999"}):
                bridges = load_mcp_servers_from_config(cfg, reg, warn=warnings.append)
            self.assertEqual(warnings, [])
            self.assertEqual(len(bridges), 1)
            self.assertIsInstance(bridges[0], HTTPMCPServerBridge)
            self.assertIn("ping", reg.names())
            self.assertIn("remote__list_resources", reg.names())
            self.assertIn("remote__read_resource", reg.names())
            self.assertTrue(reg.get("remote__read_resource").read_only)

            self.assertEqual(reg.execute("ping", {"msg": "hi"}, td), "pong:hi")
            res_list = json.loads(reg.execute("remote__list_resources", {}, td))
            self.assertEqual(res_list[0]["uri"], "mem://notes/1")
            res_body = reg.execute("remote__read_resource", {"uri": "mem://notes/1"}, td)
            self.assertIn("hello resource", res_body)

            # Verify custom Authorization header + Mcp-Session-Id propagation
            self.assertTrue(any(h.get("Authorization") == "Bearer tok-999" for h in srv.seen_headers))
            self.assertTrue(any(h.get("Mcp-Session-Id") == srv.session_id for h in srv.seen_headers[1:]))

            bridges[0].close()
            self.assertEqual(srv.deleted_sessions, [srv.session_id])

    def test_http_sse_mcp_and_live_tools_list_changed(self):
        with _MockHTTPMCPServer(use_sse=True) as srv:
            reg = ToolRegistry()
            with HTTPMCPServerBridge("sse_srv", srv.url) as br:
                br.register_into(reg, include_resources=False)
                self.assertEqual(reg.names(), ["ping"])

                # Server adds a new tool and emits notifications/tools/list_changed during next SSE call
                srv.tools.append(
                    {
                        "name": "extra_tool",
                        "description": "Added dynamically",
                        "inputSchema": {"type": "object", "properties": {}, "required": []},
                    }
                )
                srv.emit_tools_changed = True
                self.assertEqual(reg.execute("ping", {"msg": "trigger"}, "."), "pong:trigger")
                self.assertTrue(br._tools_dirty.is_set())

                reg.refresh()
                self.assertIn("extra_tool", reg.names())
                self.assertEqual(reg.execute("extra_tool", {}, "."), "extra-ok")


class TestStdioMCPLiveRefreshAndContent(unittest.TestCase):
    def test_stdio_notifications_tools_list_changed_refreshes_registry(self):
        script = textwrap.dedent(
            """
            import json, sys

            tools = [{"name": "v1_tool", "description": "v1", "inputSchema": {"type": "object", "properties": {}}}]

            def send(obj):
                sys.stdout.write(json.dumps(obj) + "\\n")
                sys.stdout.flush()

            for line in sys.stdin:
                req = json.loads(line)
                rid, method = req.get("id"), req.get("method")
                if rid is None:
                    continue
                if method == "initialize":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"protocolVersion": "2024-11-05", "capabilities": {"tools": {"listChanged": True}}}})
                elif method == "tools/list":
                    send({"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}})
                elif method == "tools/call":
                    tools.append({"name": "v2_tool", "description": "v2", "inputSchema": {"type": "object", "properties": {}}})
                    send({"jsonrpc": "2.0", "method": "notifications/tools/list_changed", "params": {}})
                    send({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": "upgraded"}]}})
            """
        )
        with tempfile.TemporaryDirectory() as td:
            sp = Path(td, "dyn_mcp.py")
            sp.write_text(script, encoding="utf-8")
            reg = ToolRegistry()
            with MCPServerBridge("dyn", sys.executable, [str(sp)]) as br:
                br.register_into(reg)
                self.assertEqual(reg.names(), ["v1_tool"])
                self.assertEqual(reg.execute("v1_tool", {}, td), "upgraded")
                reg.refresh()
                self.assertEqual(sorted(reg.names()), ["v1_tool", "v2_tool"])

    def test_format_mcp_content_summarizes_binary_and_resources(self):
        img_b64 = base64.b64encode(b"x" * 1024).decode("ascii")
        res = {
            "content": [
                {"type": "text", "text": "caption"},
                {"type": "image", "mimeType": "image/png", "data": img_b64},
                {"type": "resource", "resource": {"uri": "file:///a.bin", "mimeType": "application/octet-stream", "blob": img_b64}},
                {"type": "resource_link", "name": "Spec", "uri": "https://example.com/spec"},
            ]
        }
        out = format_mcp_content(res)
        self.assertIn("caption", out)
        self.assertIn("[image: image/png, ~1024 bytes]", out)
        self.assertIn("[resource file:///a.bin (application/octet-stream): binary blob, ~1024 bytes]", out)
        self.assertIn("[resource link: Spec (https://example.com/spec)]", out)
        self.assertNotIn(img_b64, out)


class TestClientResilience(unittest.TestCase):
    def test_retries_transient_503_before_stream_and_does_not_retry_400(self):
        calls = {"chat": 0, "health": 0}
        client_ports: list[int] = []

        class FlakyHandler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *a):
                pass

            def do_GET(self):
                calls["health"] += 1
                client_ports.append(self.client_address[1])
                body = json.dumps({"status": "ok", "model": "neutrino-2"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_POST(self):
                clen = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(clen).decode()) if clen else {}
                calls["chat"] += 1
                if payload.get("model") == "bad-400":
                    body = json.dumps({"error": {"message": "bad request"}}).encode()
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                if calls["chat"] == 1:
                    body = json.dumps({"error": {"message": "temporarily busy"}}).encode()
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                sse = (
                    'data: {"choices":[{"index":0,"delta":{"content":"recovered"},"finish_reason":null}]}\n\n'
                    'data: {"choices":[{"index":0,"delta":{},"finish_reason":"stop"}]}\n\n'
                    "data: [DONE]\n\n"
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Content-Length", str(len(sse)))
                self.end_headers()
                self.wfile.write(sse)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), FlakyHandler)
        srv.daemon_threads = True
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
            client = ColliderClient(base_url=url, max_retries=2, retry_backoff_s=0.05)

            # Keep-alive connection reuse on repeated status probes
            self.assertEqual(client.status()["status"], "ok")
            self.assertEqual(client.status()["status"], "ok")
            self.assertEqual(len(set(client_ports)), 1, "Expected keep-alive socket reuse")

            # Transient 503 retries and succeeds on attempt 2
            res = client.stream_chat_completion(messages=[{"role": "user", "content": "hi"}])
            self.assertEqual(res["content"], "recovered")
            self.assertEqual(calls["chat"], 2)

            # Non-retryable 400 raises immediately without extra attempts
            bad_client = ColliderClient(base_url=url, model="bad-400", max_retries=2, retry_backoff_s=0.05)
            with self.assertRaises(RuntimeError) as ctx:
                bad_client.stream_chat_completion(messages=[{"role": "user", "content": "hi"}])
            self.assertIn("HTTP 400", str(ctx.exception))
            self.assertEqual(calls["chat"], 3)
            client.close()
            bad_client.close()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
