"""Open-source Fermion Collider CLI (`collider`).

Connects to any OpenAI-compatible local server (default: http://127.0.0.1:8000/v1)
or auto-spawns `fermion serve neutrino-2` from `pip install fermion-research`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
from typing import List, Optional

from . import __version__
from .agent import run_agent_session
from .client import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    KV_PUBLIC_CHOICES,
    ColliderClient,
    ensure_local_server,
    kv_display_label,
)
from .mcp import MCPServerBridge, load_mcp_servers_from_config
from .tools import ToolRegistry, register_builtin_tools

_KNOWN_SUBCMDS = {"cli", "agent", "chat", "tools", "status", "doctor"}


def _build_registry(
    *,
    no_tools: bool,
    all_tools: bool,
    tool_modules: List[str],
    mcp_config: Optional[str],
) -> tuple[Optional[ToolRegistry], List[MCPServerBridge]]:
    bridges: List[MCPServerBridge] = []
    if no_tools and not tool_modules and not mcp_config:
        return None, bridges
    reg = ToolRegistry()
    if not no_tools:
        register_builtin_tools(reg, include_extra=all_tools)
    for mod in tool_modules:
        reg.load_plugin_module(mod)
    if mcp_config:
        bridges.extend(load_mcp_servers_from_config(mcp_config, reg))
    return reg, bridges


def _add_shared_args(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
        help=f"OpenAI-compatible API base URL (default: {DEFAULT_BASE_URL})",
    )
    p.add_argument(
        "--api-key",
        default=os.environ.get("COLLIDER_API_KEY") or os.environ.get("OPENAI_API_KEY") or DEFAULT_API_KEY,
        help="Bearer API key (default: fermion-local)",
    )
    p.add_argument(
        "--model",
        default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL,
        help=f"Model ID to request (default: {DEFAULT_MODEL})",
    )
    p.add_argument(
        "--kv",
        default="auto",
        choices=list(KV_PUBLIC_CHOICES),
        help=(
            "KV cache mode when auto-starting `fermion serve`: "
            "auto (context-aware default: Fermion-KV Balanced for 32K/65K, Compact at 131K), "
            "compact (Fermion-KV Compact for ultra-low RAM), "
            "fp16 (standard uncompressed FP16)"
        ),
    )
    p.add_argument(
        "--ctx",
        default=None,
        help="Context window when auto-starting `fermion serve` (e.g. 32k, 65k, 131k)",
    )
    p.add_argument(
        "--no-spec",
        action="store_true",
        help="Disable speculative decoding when auto-starting `fermion serve`",
    )
    p.add_argument(
        "--no-autostart",
        action="store_true",
        help="Do not auto-spawn `fermion serve`; require an already-running server",
    )
    p.add_argument("--effort", default="medium", choices=["none", "low", "medium", "high"], help="Reasoning effort (default: medium)")
    p.add_argument("--temp", type=float, default=0.4, help="Sampling temperature (default: 0.4)")
    p.add_argument("--max-tokens", type=int, default=16384, help="Max completion tokens (default: 16384)")
    p.add_argument("--show-thinking", action="store_true", help="Stream reasoning tokens before answers")
    p.add_argument("--system", default=None, help="Custom system prompt")
    p.add_argument("--no-tools", action="store_true", help="Disable built-in local coding tools (pure chat)")
    p.add_argument("--all-tools", action="store_true", help="Enable extra tools (web_fetch, delete_file, move_file)")
    p.add_argument(
        "--tool-module",
        action="append",
        default=[],
        metavar="PATH_OR_MODULE",
        help="Load custom Python tool plugin (repeatable; module defines register_tools(registry))",
    )
    p.add_argument(
        "--mcp-config",
        default=None,
        metavar="JSON_PATH",
        help="Attach stdio MCP servers defined in an mcpServers JSON config file",
    )


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="collider",
        description=(
            f"Fermion Collider v{__version__} (Apache-2.0): Open-source local agent CLI for Neutrino-2 "
            "and OpenAI-compatible servers (http://127.0.0.1:8000/v1), with extensible Python tools & MCP support."
        ),
    )
    ap.add_argument("--version", action="version", version=f"Fermion Collider {__version__}")
    sub = ap.add_subparsers(dest="cmd", metavar="{cli,chat,tools,status,doctor}")

    p_cli = sub.add_parser("cli", help="Interactive or one-shot local agent session with tools")
    _add_shared_args(p_cli)
    p_cli.add_argument("prompt", nargs="*", help="Optional one-shot prompt (omit for interactive REPL)")

    # Backward-compatible hidden alias `agent` -> `cli`
    p_ag = sub.add_parser("agent")
    _add_shared_args(p_ag)
    p_ag.add_argument("prompt", nargs="*", help="Optional one-shot prompt")

    p_chat = sub.add_parser("chat", help="Plain streaming terminal chat without local tools")
    _add_shared_args(p_chat)
    p_chat.set_defaults(no_tools=True)
    p_chat.add_argument("prompt", nargs="*", help="Optional one-shot message")

    p_tools = sub.add_parser("tools", help="List built-in, plugin, and MCP tools (with optional JSON schemas)")
    p_tools.add_argument("--all-tools", action="store_true", help="Include optional extra tools")
    p_tools.add_argument("--tool-module", action="append", default=[], metavar="PATH_OR_MODULE")
    p_tools.add_argument("--mcp-config", default=None, metavar="JSON_PATH")
    p_tools.add_argument("--json", action="store_true", help="Print OpenAI function tool schemas as JSON")

    p_stat = sub.add_parser("status", help="Check live status of the local OpenAI server")
    p_stat.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
    )
    p_stat.add_argument("--api-key", default=os.environ.get("COLLIDER_API_KEY") or DEFAULT_API_KEY)
    p_stat.add_argument("--model", default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL)
    p_stat.add_argument("--json", action="store_true")

    p_doc = sub.add_parser("doctor", help="Check Python environment, `fermion` runtime availability, and local server")
    p_doc.add_argument(
        "--base-url",
        default=os.environ.get("COLLIDER_BASE_URL") or os.environ.get("OPENAI_BASE_URL") or DEFAULT_BASE_URL,
    )
    p_doc.add_argument("--api-key", default=os.environ.get("COLLIDER_API_KEY") or DEFAULT_API_KEY)
    p_doc.add_argument("--model", default=os.environ.get("COLLIDER_MODEL") or DEFAULT_MODEL)
    p_doc.add_argument("--json", action="store_true")

    return ap


def _cmd_tools(args) -> int:
    reg, bridges = _build_registry(
        no_tools=False,
        all_tools=bool(args.all_tools),
        tool_modules=list(args.tool_module or []),
        mcp_config=args.mcp_config,
    )
    try:
        if args.json:
            print(json.dumps(reg.openai_schemas() if reg else [], indent=2))
            return 0
        print(f"\nRegistered Collider Tools ({len(reg.list_tools()) if reg else 0}):")
        if reg:
            for spec in reg.list_tools():
                print(f"  - {spec.name:20s} [{spec.source:12s}] {spec.description}")
        print()
        return 0
    finally:
        for b in bridges:
            b.close()


def _cmd_status(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    st = client.status(timeout=1.5)
    if args.json:
        print(json.dumps(st if st else {"status": "stopped", "base_url": client.base_url}, indent=2))
        return 0 if st else 1
    if not st:
        print(f"● STOPPED  No server responding at {client.base_url}")
        print("  Start locally: fermion serve neutrino-2")
        return 1
    print(f"● RUNNING  {client.base_url} (model={st.get('model', client.model)})")
    if st.get("kv_label"):
        print(f"  KV Cache : {st.get('kv_label')} · {st.get('max_seq', '?')} ctx")
    if st.get("phys_footprint_gb") is not None:
        print(f"  RAM      : {float(st['phys_footprint_gb']):.2f} GB physical")
    return 0


def _cmd_doctor(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    fermion_bin = shutil.which("fermion")
    st = client.status(timeout=1.0)
    checks = [
        {"check": "python", "ok": sys.version_info >= (3, 10), "detail": f"Python {sys.version.split()[0]}"},
        {
            "check": "fermion_runtime",
            "ok": True,
            "detail": f"found at {fermion_bin}" if fermion_bin else "not on PATH (install with `pip install fermion-research`)",
        },
        {
            "check": "local_api",
            "ok": True,
            "detail": (
                f"reachable at {client.base_url} ({st.get('kv_label', st.get('model', 'ok'))})"
                if st
                else f"idle at {client.base_url} (auto-starts `fermion serve neutrino-2` when needed)"
            ),
        },
        {
            "check": "kv_modes",
            "ok": True,
            "detail": ", ".join(f"{k}={kv_display_label(k)}" for k in KV_PUBLIC_CHOICES),
        },
    ]
    all_ok = all(c["ok"] for c in checks)
    if args.json:
        print(json.dumps({"ok": all_ok, "version": __version__, "checks": checks}, indent=2))
        return 0 if all_ok else 1
    print(f"\nFermion Collider (OSS) Doctor v{__version__}")
    for c in checks:
        mark = "✓" if c["ok"] else "✗"
        print(f"  {mark} {c['check']:16s} {c['detail']}")
    print()
    return 0 if all_ok else 1


def _cmd_run(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    prompt_text = " ".join(args.prompt).strip() if getattr(args, "prompt", None) else None
    reg, bridges = _build_registry(
        no_tools=bool(args.no_tools),
        all_tools=bool(args.all_tools),
        tool_modules=list(args.tool_module or []),
        mcp_config=args.mcp_config,
    )
    managed = None
    try:
        managed = ensure_local_server(
            client,
            autostart=(not args.no_autostart),
            kv=args.kv,
            ctx=args.ctx,
            no_spec=bool(args.no_spec),
            effort=args.effort,
            quiet=bool(prompt_text),
        )
        return run_agent_session(
            client,
            reg,
            server_status=managed.status,
            one_shot_prompt=prompt_text,
            effort=args.effort,
            temperature=float(args.temp),
            max_tokens=int(args.max_tokens),
            show_thinking=bool(args.show_thinking),
            system_prompt=args.system,
        )
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    finally:
        for b in bridges:
            b.close()
        if managed is not None:
            managed.stop()


def main(argv: Optional[List[str]] = None) -> int:
    raw = list(sys.argv[1:] if argv is None else argv)
    if not raw:
        raw = ["cli"]
    elif raw[0] in ("-h", "--help", "--version"):
        pass
    elif raw[0] not in _KNOWN_SUBCMDS:
        # Allow `collider "Inspect this repo"` or `collider --kv fp16 "Explain 391"`
        raw = ["cli", *raw]

    parser = build_parser()
    args = parser.parse_args(raw)
    if args.cmd == "tools":
        return _cmd_tools(args)
    if args.cmd == "status":
        return _cmd_status(args)
    if args.cmd == "doctor":
        return _cmd_doctor(args)
    if args.cmd in ("cli", "agent", "chat"):
        return _cmd_run(args)
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
