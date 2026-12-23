"""Zero-dependency OpenAI-compatible HTTP/SSE client and optional `fermion serve` launcher."""
from __future__ import annotations

import http.client
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urlparse

DEFAULT_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_API_KEY = "fermion-local"
DEFAULT_MODEL = "neutrino-2"

KV_PUBLIC_CHOICES = ("auto", "compact", "fp16")
KV_AUTO_COMPACT_MIN_CTX = 98304

_KV_LABELS = {
    "auto": "Fermion-KV (Balanced)",
    "compact": "Fermion-KV (Compact)",
    "fp16": "FP16 (Standard)",
}


def parse_ctx_tokens(spec: Optional[str]) -> Optional[int]:
    """Parse user-friendly `--ctx` values like 32k, 65k, 131k, or integer token counts."""
    if spec is None:
        return None
    s = str(spec).strip().lower()
    if not s:
        return None
    named = {
        "8k": 8192,
        "16k": 16384,
        "32k": 32768,
        "64k": 65536,
        "65k": 65536,
        "128k": 131072,
        "131k": 131072,
    }
    if s in named:
        return named[s]
    if s.endswith("k") and s[:-1].isdigit():
        return int(s[:-1]) * 1024
    if s.isdigit():
        val = int(s)
        if val >= 512:
            return val
    raise ValueError(f"Invalid --ctx value {spec!r}. Valid examples: 32k, 65k, 131k.")


def resolve_kv_alias(kv_alias: str = "auto", ctx: Optional[str] = None) -> str:
    """Resolve context-aware `--kv` alias: `auto` picks `compact` at >= 98,304 tokens (131K)."""
    key = str(kv_alias or "auto").strip().lower()
    if key not in KV_PUBLIC_CHOICES:
        raise ValueError(f"Unknown --kv mode {kv_alias!r}. Valid choices: {', '.join(KV_PUBLIC_CHOICES)}")
    if key == "auto":
        ctx_tok = parse_ctx_tokens(ctx)
        if ctx_tok is not None and ctx_tok >= KV_AUTO_COMPACT_MIN_CTX:
            return "compact"
    return key


def kv_display_label(kv_alias: str, ctx: Optional[str] = None) -> str:
    eff = resolve_kv_alias(kv_alias, ctx=ctx)
    return _KV_LABELS.get(eff, "Fermion-KV (Balanced)")


def normalize_base_url(base_url: str) -> str:
    url = (base_url or DEFAULT_BASE_URL).strip().rstrip("/")
    if not url.startswith(("http://", "https://")):
        url = "http://" + url
    return url


def _split_url(base_url: str) -> tuple[str, str, int, str]:
    parsed = urlparse(normalize_base_url(base_url))
    scheme = parsed.scheme or "http"
    host = parsed.hostname or "127.0.0.1"
    port = parsed.port or (443 if scheme == "https" else 80)
    prefix = parsed.path.rstrip("/")
    return scheme, host, port, prefix


def _make_conn(scheme: str, host: str, port: int, timeout: float) -> http.client.HTTPConnection:
    if scheme == "https":
        return http.client.HTTPSConnection(host, port, timeout=timeout)
    return http.client.HTTPConnection(host, port, timeout=timeout)


class ColliderClient:
    """Minimal, inspectable OpenAI-compatible HTTP + SSE client."""

    def __init__(
        self,
        *,
        base_url: str = DEFAULT_BASE_URL,
        api_key: str = DEFAULT_API_KEY,
        model: str = DEFAULT_MODEL,
        timeout: float = 300.0,
    ):
        self.base_url = normalize_base_url(base_url)
        self.api_key = api_key or DEFAULT_API_KEY
        self.model = model or DEFAULT_MODEL
        self.timeout = float(timeout)
        self._scheme, self._host, self._port, self._prefix = _split_url(self.base_url)

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        return self._port

    def _headers(self, extra: Optional[Dict[str, str]] = None) -> Dict[str, str]:
        h = {"Accept": "application/json"}
        if self.api_key:
            h["Authorization"] = f"Bearer {self.api_key}"
        if extra:
            h.update(extra)
        return h

    def _root_path(self, path: str) -> str:
        return path if path.startswith("/") else "/" + path

    def _v1_path(self, suffix: str) -> str:
        clean = suffix if suffix.startswith("/") else "/" + suffix
        if self._prefix:
            return f"{self._prefix}{clean}"
        return f"/v1{clean}"

    def get_json(self, path: str, timeout: float = 3.0) -> Optional[dict]:
        conn = _make_conn(self._scheme, self._host, self._port, timeout)
        try:
            conn.request("GET", path, headers=self._headers())
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                return json.loads(body)
        except Exception:
            return None
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return None

    def post_json(self, path: str, payload: dict, timeout: float = 15.0) -> Optional[dict]:
        conn = _make_conn(self._scheme, self._host, self._port, timeout)
        try:
            raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            conn.request(
                "POST",
                path,
                body=raw,
                headers=self._headers({"Content-Type": "application/json"}),
            )
            resp = conn.getresponse()
            body = resp.read().decode("utf-8", errors="replace")
            if resp.status == 200:
                return json.loads(body)
        except Exception:
            return None
        finally:
            try:
                conn.close()
            except Exception:
                pass
        return None

    def status(self, timeout: float = 1.5) -> Optional[dict]:
        """Probe `/api/status` or `/health`, falling back to `/v1/models` for generic OpenAI servers."""
        for p in ("/api/status", "/health"):
            res = self.get_json(self._root_path(p), timeout=timeout)
            if isinstance(res, dict):
                return res
        models = self.list_models(timeout=timeout)
        if models is not None:
            return {"status": "ok", "model": self.model, "models": models}
        return None

    def list_models(self, timeout: float = 2.0) -> Optional[List[dict]]:
        res = self.get_json(self._v1_path("/models"), timeout=timeout)
        if isinstance(res, dict) and isinstance(res.get("data"), list):
            return res["data"]
        return None

    def reset_cache(self) -> Optional[dict]:
        return self.post_json(self._root_path("/api/reset"), {}, timeout=5.0)

    def warm_prefix(
        self,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: str = "medium",
    ) -> Optional[dict]:
        payload: Dict[str, Any] = {"messages": messages, "reasoning_effort": effort}
        if tools:
            payload["tools"] = tools
        return self.post_json(self._root_path("/api/warm_prefix"), payload, timeout=120.0)

    def stream_chat_completion(
        self,
        *,
        messages: List[Dict[str, Any]],
        tools: Optional[List[Dict[str, Any]]] = None,
        effort: str = "medium",
        temperature: float = 0.4,
        max_tokens: int = 16384,
        on_thinking: Optional[Callable[[str], None]] = None,
        on_content: Optional[Callable[[str], None]] = None,
    ) -> Dict[str, Any]:
        """Stream `/v1/chat/completions` SSE chunks (content, reasoning_content, tool_calls)."""
        payload: Dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": float(temperature),
            "max_tokens": int(max_tokens),
            "stream": True,
        }
        if effort:
            payload["reasoning_effort"] = effort
        if tools:
            payload["tools"] = tools

        raw_body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        conn = _make_conn(self._scheme, self._host, self._port, self.timeout)

        t_req = time.perf_counter()
        first_tok_t: Optional[float] = None
        thinking_parts: List[str] = []
        content_parts: List[str] = []
        tool_calls_by_idx: Dict[int, Dict[str, Any]] = {}
        finish_reason = "stop"
        stats: Dict[str, Any] = {}
        usage: Dict[str, Any] = {}

        try:
            conn.request(
                "POST",
                self._v1_path("/chat/completions"),
                body=raw_body,
                headers=self._headers(
                    {"Content-Type": "application/json", "Accept": "text/event-stream"}
                ),
            )
            resp = conn.getresponse()
            if resp.status != 200:
                err_body = resp.read().decode("utf-8", errors="replace")
                raise RuntimeError(f"Server error HTTP {resp.status}: {err_body}")

            ctype = (resp.getheader("Content-Type") or "").lower()
            if "application/json" in ctype and "text/event-stream" not in ctype:
                obj = json.loads(resp.read().decode("utf-8", errors="replace"))
                choice = (obj.get("choices") or [{}])[0]
                msg = choice.get("message") or {}
                rc = msg.get("reasoning_content") or ""
                ct = msg.get("content") or ""
                if rc and on_thinking:
                    on_thinking(rc)
                if ct and on_content:
                    on_content(ct)
                return {
                    "thinking": rc,
                    "content": ct,
                    "tool_calls": msg.get("tool_calls") or [],
                    "finish_reason": choice.get("finish_reason") or "stop",
                    "stats": obj.get("fermion_stats") or {},
                    "usage": obj.get("usage") or {},
                    "ttft_s": round(time.perf_counter() - t_req, 3),
                    "total_s": round(time.perf_counter() - t_req, 3),
                }

            while True:
                raw_line = resp.readline()
                if not raw_line:
                    break
                line = raw_line.decode("utf-8", errors="replace").strip()
                if not line or not line.startswith("data:"):
                    continue
                data_str = line[5:].strip()
                if data_str == "[DONE]":
                    break
                try:
                    obj = json.loads(data_str)
                except json.JSONDecodeError:
                    continue
                if obj.get("fermion_stats"):
                    stats = obj["fermion_stats"]
                if obj.get("usage"):
                    usage = obj["usage"]
                choices = obj.get("choices") or []
                if not choices:
                    continue
                ch = choices[0]
                if ch.get("finish_reason"):
                    finish_reason = ch["finish_reason"]
                delta = ch.get("delta") or {}
                rc = delta.get("reasoning_content")
                if rc:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    thinking_parts.append(rc)
                    if on_thinking:
                        on_thinking(rc)
                ct = delta.get("content")
                if ct:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    content_parts.append(ct)
                    if on_content:
                        on_content(ct)
                tcs = delta.get("tool_calls")
                if tcs:
                    if first_tok_t is None:
                        first_tok_t = time.perf_counter()
                    for tc in tcs:
                        idx = int(tc.get("index", len(tool_calls_by_idx)))
                        entry = tool_calls_by_idx.get(idx)
                        if entry is None:
                            entry = {
                                "id": tc.get("id") or f"call_{idx}",
                                "type": tc.get("type") or "function",
                                "function": {"name": "", "arguments": ""},
                            }
                            tool_calls_by_idx[idx] = entry
                        if tc.get("id"):
                            entry["id"] = tc["id"]
                        fn = tc.get("function") or {}
                        if fn.get("name"):
                            entry["function"]["name"] += fn["name"]
                        if fn.get("arguments"):
                            entry["function"]["arguments"] += fn["arguments"]
        finally:
            try:
                conn.close()
            except Exception:
                pass

        t_end = time.perf_counter()
        ordered_tcs = [tool_calls_by_idx[i] for i in sorted(tool_calls_by_idx.keys())]
        return {
            "thinking": "".join(thinking_parts),
            "content": "".join(content_parts),
            "tool_calls": ordered_tcs,
            "finish_reason": finish_reason,
            "stats": stats,
            "usage": usage,
            "ttft_s": round((first_tok_t - t_req), 3) if first_tok_t is not None else round(t_end - t_req, 3),
            "total_s": round(t_end - t_req, 3),
        }


@dataclass
class ManagedServer:
    """Handle for a `fermion serve` child process spawned automatically by Collider."""

    process: Optional[subprocess.Popen]
    status: Dict[str, Any]

    def stop(self) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        try:
            os.killpg(os.getpgid(self.process.pid), signal.SIGTERM)
        except Exception:
            try:
                self.process.terminate()
            except Exception:
                pass
        try:
            self.process.wait(timeout=3.0)
        except Exception:
            try:
                self.process.kill()
            except Exception:
                pass


def _is_loopback(host: str) -> bool:
    return host in ("127.0.0.1", "localhost", "::1")


def _is_port_open(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.25)
        return s.connect_ex((host, int(port))) == 0


def ensure_local_server(
    client: ColliderClient,
    *,
    autostart: bool = True,
    kv: str = "auto",
    ctx: Optional[str] = None,
    no_spec: bool = False,
    effort: str = "medium",
    quiet: bool = False,
    startup_timeout: float = 120.0,
) -> ManagedServer:
    """Connect to a running OpenAI server or auto-spawn `fermion serve neutrino-2`."""
    st = client.status(timeout=1.5)
    if st is not None:
        return ManagedServer(process=None, status=st)

    if not autostart or not _is_loopback(client.host):
        raise RuntimeError(
            f"No server responding at {client.base_url}.\n"
            f"Start one locally with:\n"
            f"  pip install fermion-research\n"
            f"  fermion serve {client.model} --kv {kv}" + (f" --ctx {ctx}" if ctx else "")
        )

    if _is_port_open(client.host, client.port):
        raise RuntimeError(
            f"Port {client.port} on {client.host} is open, but did not answer OpenAI /health or /v1/models."
        )

    fermion_bin = shutil.which("fermion")
    if not fermion_bin:
        raise RuntimeError(
            f"Local server is not running at {client.base_url} and `fermion` CLI was not found on PATH.\n"
            "Install the Fermion runtime and launch Neutrino-2:\n"
            "  pip install fermion-research\n"
            f"  fermion serve {client.model} --kv {kv}"
        )

    eff_kv = resolve_kv_alias(kv, ctx=ctx)
    cmd = [
        fermion_bin,
        "serve",
        client.model,
        "--host",
        client.host,
        "--port",
        str(client.port),
        "--kv",
        eff_kv,
        "--effort",
        effort,
    ]
    if ctx:
        cmd.extend(["--ctx", str(ctx)])
    if no_spec:
        cmd.append("--no-spec")

    if not quiet:
        ctx_str = f" · {ctx.upper()} ctx" if ctx else ""
        print(
            f"[collider] Auto-starting `{fermion_bin} serve {client.model}` "
            f"({kv_display_label(kv, ctx=ctx)}{ctx_str}) on http://{client.host}:{client.port}/v1 ...",
            file=sys.stderr,
            flush=True,
        )

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        start_new_session=True,
    )

    deadline = time.time() + startup_timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            err_txt = ""
            try:
                err_txt = (proc.stderr.read() or b"").decode("utf-8", errors="replace")[-1200:]
            except Exception:
                pass
            raise RuntimeError(f"`fermion serve` exited early (code={proc.returncode}):\n{err_txt}")
        st = client.status(timeout=0.5)
        if st is not None:
            return ManagedServer(process=proc, status=st)
        time.sleep(0.15)

    ManagedServer(process=proc, status={}).stop()
    raise RuntimeError(f"Timed out waiting for local server at {client.base_url} after {startup_timeout:.0f}s.")
