"""Phase 8 tests: multimodal @image & /paste-image vision attachments, /copy [code], HTML-to-Markdown web_fetch."""
from __future__ import annotations

import base64
import io
import json
import os
import struct
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import (
    expand_mentions,
    extract_last_code_block,
    run_agent_session,
)
from collider_cli.client import ColliderClient
from collider_cli.sessions import export_session_markdown
from collider_cli.tools import ToolRegistry, html_to_markdown, register_builtin_tools

from test_agent_cli import ScriptedServer, _registry, _session

_TINY_PNG = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + b"\x00" * 17


class TestVisionAttachments(unittest.TestCase):
    def test_at_image_attaches_openai_image_url_block(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "screen.png").write_bytes(_TINY_PNG)
            expanded, attached, images = expand_mentions("Debug @screen.png please", td)
            self.assertEqual(expanded, "Debug @screen.png please")
            self.assertEqual(len(attached), 1)
            self.assertIn("screen.png (image", attached[0])
            self.assertEqual(len(images), 1)
            url = images[0]["image_url"]["url"]
            self.assertTrue(url.startswith("data:image/png;base64,"))
            self.assertEqual(base64.b64decode(url.split(",", 1)[1]), _TINY_PNG)

            # End-to-end turn sends multi-part user message and exports cleanly
            with ScriptedServer([{"content": "I see the screenshot."}]) as srv:
                s = _session(srv, _registry(), cwd=td)
                s.run_turn("Debug @screen.png", out_stream=io.StringIO(), err_stream=io.StringIO())
                sent_user = srv.chat_bodies()[0]["messages"][-1]["content"]
                self.assertIsInstance(sent_user, list)
                self.assertEqual(sent_user[0]["type"], "text")
                self.assertEqual(sent_user[1]["type"], "image_url")
                md = export_session_markdown(s.messages, cwd=td, model="gemma-4")
                self.assertIn("[1 image attached]", md)
                self.assertNotIn("data:image/png;base64", md)

    def test_repl_paste_image_queues_and_inline_sends(self):
        with ScriptedServer([{"content": "Inline vision ok."}, {"content": "Queued vision ok."}]) as srv:
            inputs = iter([
                "/paste-image What is on screen?",
                "/paste-image",
                "Now describe this second one",
                "/exit",
            ])
            buf = io.StringIO()
            with mock.patch("collider_cli.agent.read_clipboard_image", return_value=((_TINY_PNG, "image/png"), "wl-paste")), \
                 mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    _registry(),
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
            bodies = srv.chat_bodies()
        self.assertEqual(rc, 0)
        self.assertEqual(len(bodies), 2)
        for b in bodies:
            user_c = b["messages"][-1]["content"]
            self.assertIsInstance(user_c, list)
            self.assertEqual(user_c[1]["type"], "image_url")
        self.assertIn("type your prompt next", buf.getvalue())


class TestClipboardCopy(unittest.TestCase):
    def test_extract_last_code_block_and_repl_copy_commands(self):
        md_reply = "First:\n```py\nx = 1\n```\nSecond:\n```bash\necho hello\n```\nDone."
        self.assertEqual(extract_last_code_block(md_reply), "echo hello")
        self.assertIsNone(extract_last_code_block("no code here"))

        copied: list[str] = []

        def fake_copy(txt: str):
            copied.append(txt)
            return True, "wl-copy"

        with ScriptedServer([{"content": md_reply}]) as srv:
            inputs = iter(["give code", "/copy", "/copy code", "/exit"])
            buf = io.StringIO()
            with mock.patch("collider_cli.agent.copy_to_clipboard", side_effect=fake_copy), \
                 mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    _registry(),
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
        self.assertEqual(rc, 0)
        self.assertEqual(copied, [md_reply, "echo hello"])
        self.assertIn("Copied last reply", buf.getvalue())
        self.assertIn("Copied code block", buf.getvalue())


class TestWebFetchHtmlToMarkdown(unittest.TestCase):
    def test_html_to_markdown_strips_scripts_and_keeps_structure(self):
        sample = (
            "<!doctype html><html><head><title>Ignored</title><style>body{color:red}</style></head>"
            "<body><script>alert('bad')</script>"
            "<h1>Docs Title</h1><p>Visit <a href='https://example.com'>Example</a> now.</p>"
            "<ul><li>Item <code>one</code></li><li>Item two</li></ul>"
            "<pre>def f():\n    return 42</pre></body></html>"
        )
        md = html_to_markdown(sample)
        self.assertIn("# Docs Title", md)
        self.assertIn("[Example](https://example.com)", md)
        self.assertIn("- Item `one`", md)
        self.assertIn("def f():\n    return 42", md)
        self.assertNotIn("alert('bad')", md)
        self.assertNotIn("color:red", md)

    def test_web_fetch_converts_html_by_default_and_supports_raw(self):
        html_bytes = b"<html><body><script>noise()</script><h2>Hello</h2><p>Clean body</p></body></html>"

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_GET(self):
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(html_bytes)))
                self.end_headers()
                self.wfile.write(html_bytes)

        srv = HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            url = f"http://127.0.0.1:{srv.server_address[1]}/page"
            reg = ToolRegistry()
            register_builtin_tools(reg, include_extra=True)

            clean = reg.execute("web_fetch", {"url": url}, ".")
            self.assertIn("## Hello", clean)
            self.assertIn("Clean body", clean)
            self.assertNotIn("noise()", clean)

            raw = reg.execute("web_fetch", {"url": url, "raw": True}, ".")
            self.assertIn("<script>noise()</script>", raw)
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
