"""Issue #7: native routes keep the base URL's proxy prefix."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

from collider_cli.client import ColliderClient


def test_root_path_prefixes():
    cases = {
        "http://127.0.0.1:8080": "/api/status",
        "http://127.0.0.1:8080/v1": "/api/status",
        "http://127.0.0.1:8080/v1/": "/api/status",
        "http://127.0.0.1:8080/proxy/v1": "/proxy/api/status",
        "http://127.0.0.1:8080/a/b/v1": "/a/b/api/status",
        "http://127.0.0.1:8080/proxy": "/proxy/api/status",
    }
    for base, want in cases.items():
        assert ColliderClient(base_url=base)._root_path("/api/status") == want, base
        assert ColliderClient(base_url=base)._root_path("api/status") == want, base


def test_native_calls_go_through_proxy_prefix():
    seen = []

    class H(BaseHTTPRequestHandler):
        def _ok(self):
            seen.append((self.command, self.path))
            if self.path.startswith("/proxy/"):
                body = json.dumps({"status": "ok", "ok": True}).encode()
                self.send_response(200)
            else:
                body = b"{}"
                self.send_response(404)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self._ok()

        def do_POST(self):
            n = int(self.headers.get("Content-Length") or 0)
            self.rfile.read(n)
            self._ok()

        def log_message(self, *a):
            pass

    srv = HTTPServer(("127.0.0.1", 0), H)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        c = ColliderClient(base_url=f"http://127.0.0.1:{srv.server_port}/proxy/v1")
        assert c.status() == {"status": "ok", "ok": True}
        assert c.reset_cache() is not None
        assert c.warm_prefix([{"role": "user", "content": "hi"}]) is not None
    finally:
        srv.shutdown()
    paths = [p for _, p in seen]
    assert paths == ["/proxy/api/status", "/proxy/api/reset", "/proxy/api/warm_prefix"], paths
