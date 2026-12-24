"""Fermion Collider command line (`collider`), the open-source agent interface for Neutrino-2.

Connects to any OpenAI-compatible local server (default: http://127.0.0.1:8000/v1)
or auto-spawns `fermion serve neutrino-2` from `pip install fermion-research`.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
from typing import List, Optional

from . import __version__
from .agent import EFFORT_CHOICES, run_agent_session
from .client import (
    DEFAULT_API_KEY,
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    KV_PUBLIC_CHOICES,
    ColliderClient,
    ensure_local_server,
    find_fermion_command,
    kv_display_label,
    local_cache_label,
)
from .mcp import MCPServerBridge, load_mcp_servers_from_config
from .tools import ToolRegistry, register_builtin_tools

_KNOWN_SUBCMDS = {"cli", "agent", "chat", "tools", "status", "doctor"}


class _VersionAction(argparse.Action):
    """`--version`: the version, plus one line when PyPI has a newer release (checked at most once a day;
    FERMION_NO_UPDATE_CHECK=1 or HF_HUB_OFFLINE=1 turn the check off)."""

    def __call__(self, parser, namespace, values, option_string=None):
        print(f"Fermion Collider {__version__}")
        from .update import newer_note

        note = newer_note()
        if note:
            print(note)
        parser.exit()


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
            "compact (Fermion-KV Compact for ultra-low RAM), balanced (Fermion-KV Balanced), "
            "fp16 (standard uncompressed FP16). NVIDIA GPUs: auto picks BF16 or the 4-bit Fermion-KV cache by what fits "
            "GPU memory (the context, then more conversations at once); compact and balanced always use the 4-bit cache"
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
        help="Disable speculative decoding (the draft head) when auto-starting `fermion serve`; output is the same either way",
    )
    p.add_argument(
        "--no-autostart",
        action="store_true",
        help="Do not auto-spawn `fermion serve`; require an already-running server",
    )
    p.add_argument("--effort", default="medium", choices=list(EFFORT_CHOICES), help="Reasoning effort: none, low, medium, high, xhigh (default: medium)")
    p.add_argument("--temp", type=float, default=0.4, help="Sampling temperature (default: 0.4)")
    p.add_argument("--max-tokens", type=int, default=16384, help="Max completion tokens (default: 16384)")
    p.add_argument("--max-steps", type=int, default=50,
                   help="Most tool steps in one turn before Collider asks the model to wrap up (default: 50)")
    p.add_argument("--hide-thinking", dest="show_thinking", action="store_false",
                   help="Do not show the model's thinking (shown dimmed by default; /think toggles it)")
    p.add_argument("--show-thinking", dest="show_thinking", action="store_true", help=argparse.SUPPRESS)
    p.set_defaults(show_thinking=True)
    p.add_argument("--system", default=None, help="Custom system prompt")
    p.add_argument("--no-tools", action="store_true", help="Disable the built-in local tools (chat only)")
    p.add_argument("--all-tools", action="store_true", help="Enable extra tools (web_fetch, delete_file, move_file)")
    p.add_argument("--allow-outside-workspace", action="store_true",
                   help="Let tools change files outside the current directory without asking")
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
    class _P(argparse.ArgumentParser):  # options by full name only (no prefix matching), subcommands included
        def __init__(self, *a, **k):
            k.setdefault("allow_abbrev", False)
            super().__init__(*a, **k)

    ap = _P(
        prog="collider",
        description=(
            f"Fermion Collider v{__version__} (Apache-2.0): the open-source agent interface for Neutrino-2, "
            "also for OpenAI-compatible servers (http://127.0.0.1:8000/v1), with extensible Python tools and MCP support."
        ),
    )
    ap.add_argument("--version", action=_VersionAction, nargs=0, help="show the version (and whether a newer release exists) and exit")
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
    try:
        reg, bridges = _build_registry(
            no_tools=False,
            all_tools=bool(args.all_tools),
            tool_modules=list(args.tool_module or []),
            mcp_config=args.mcp_config,
        )
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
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


def _neutrino2_engine_check(fermion_cmd: Optional[List[str]], timeout: float = 120.0) -> tuple[Optional[bool], str]:
    """Ask `fermion doctor --json` whether Neutrino-2 can run on this machine.

    Returns (True, detail) when it can, (False, reason) when it cannot, (None, detail) when unknown.
    """
    if not fermion_cmd:
        return None, "fermion-research is not installed"
    try:
        proc = subprocess.run(
            [*fermion_cmd, "doctor", "--json"],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return None, "`fermion doctor` did not finish"
    except OSError as exc:
        return None, f"could not run `fermion doctor`: {exc}"
    out = proc.stdout or ""
    try:
        rep = json.loads(out[out.find("{"):]) if "{" in out else None
    except json.JSONDecodeError:
        rep = None
    if not isinstance(rep, dict):
        return None, "`fermion doctor` gave no report"
    checks = {c.get("check"): c for c in rep.get("checks") or [] if isinstance(c, dict)}
    for name in ("neutrino2_runtime", "neutrino2_dylib"):
        c = checks.get(name)
        if c is None:
            continue
        detail = str(c.get("detail") or "")
        if c.get("status") == "unavailable" or not c.get("ok"):
            reason = detail
            if reason.lower().startswith("not available:"):
                reason = reason.split(":", 1)[1].strip()
            reason = reason.replace(" (speech models still work)", "")
            return False, reason or "the Neutrino-2 engine is not available"
        return True, detail
    return None, "`fermion doctor` did not report the Neutrino-2 engine"


def _cmd_doctor(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    fermion_cmd = find_fermion_command()
    st = client.status(timeout=1.0)
    checks = [{"check": "python", "ok": sys.version_info >= (3, 10), "detail": f"Python {sys.version.split()[0]}"}]

    if st:
        checks.append({
            "check": "local_api",
            "ok": True,
            "detail": f"reachable at {client.base_url} ({st.get('kv_label', st.get('model', 'ok'))})",
        })
    else:
        checks.append({
            "check": "local_api",
            "ok": True,
            "status": "idle",
            "detail": f"no server at {client.base_url} yet (Collider starts `fermion serve {client.model}` when needed)",
        })

    if fermion_cmd:
        where = fermion_cmd[0] if len(fermion_cmd) == 1 else f"{fermion_cmd[0]} (Python module)"
        checks.append({"check": "fermion_runtime", "ok": True, "detail": f"found: {where}"})
    else:
        checks.append({
            "check": "fermion_runtime",
            "ok": bool(st),
            "detail": "not installed (install with `pip install -U fermion-research`)"
            + (", but a server is already running" if st else ""),
        })

    if not st:
        eng_ok, eng_detail = _neutrino2_engine_check(fermion_cmd)
        if eng_ok is True:
            checks.append({"check": "neutrino2_engine", "ok": True, "detail": eng_detail})
        elif eng_ok is False:
            checks.append({
                "check": "neutrino2_engine",
                "ok": False,
                "detail": f"Neutrino-2 cannot run on this machine: {eng_detail}. "
                          "Use --base-url to point Collider at an OpenAI-compatible server elsewhere.",
            })
        elif fermion_cmd:
            checks.append({"check": "neutrino2_engine", "ok": False, "detail": eng_detail})

    checks.append({
        "check": "kv_modes",
        "ok": True,
        "detail": (
            ", ".join(f"{k}={kv_display_label(k)}" for k in KV_PUBLIC_CHOICES)
            if not local_cache_label("fp16").startswith("BF16")
            else "NVIDIA GPU: auto = BF16 or Fermion-KV 4-bit, whichever fits the context and more conversations at once; "
                 "compact/balanced = Fermion-KV 4-bit; fp16 = BF16"
        ),
    })
    all_ok = all(c["ok"] for c in checks)
    if args.json:
        print(json.dumps({"ok": all_ok, "version": __version__, "checks": checks}, indent=2))
        return 0 if all_ok else 1
    print(f"\nFermion Collider Doctor v{__version__}")
    for c in checks:
        mark = "-" if c.get("status") == "idle" else ("✓" if c["ok"] else "✗")
        print(f"  {mark} {c['check']:16s} {c['detail']}")
    print()
    return 0 if all_ok else 1


def _cmd_run(args) -> int:
    client = ColliderClient(base_url=args.base_url, api_key=args.api_key, model=args.model)
    prompt_text = " ".join(args.prompt).strip() if getattr(args, "prompt", None) else None
    managed = None
    bridges: List[MCPServerBridge] = []

    def _on_term(signum, _frame):
        raise SystemExit(128 + int(signum))

    for _sig in ("SIGTERM", "SIGHUP"):
        if hasattr(signal, _sig):
            try:
                signal.signal(getattr(signal, _sig), _on_term)
            except (ValueError, OSError):
                pass
    try:
        reg, bridges = _build_registry(
            no_tools=bool(args.no_tools),
            all_tools=bool(args.all_tools),
            tool_modules=list(args.tool_module or []),
            mcp_config=args.mcp_config,
        )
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
            allow_outside_workspace=bool(getattr(args, "allow_outside_workspace", False)),
            max_steps=max(1, int(getattr(args, "max_steps", 50) or 50)),
        )
    except RuntimeError as exc:
        print(f"✗ {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    finally:
        for b in bridges:
            b.close()
        if managed is not None and managed.process is not None:
            managed.stop()


def main(argv: Optional[List[str]] = None) -> int:
    for _stream in (sys.stdout, sys.stderr):
        try:
            if _stream is not None and (getattr(_stream, "encoding", "") or "").lower().replace("-", "") != "utf8":
                _stream.reconfigure(encoding="utf-8", errors="backslashreplace")
        except Exception:
            pass
    raw = list(sys.argv[1:] if argv is None else argv)
    if raw == ["update"]:
        # exactly `collider update`: upgrade this install (a prompt such as `collider "update my notes"` goes to the model)
        from .update import run_update

        return run_update()
    if not raw:
        raw = ["cli"]
    elif raw[0] in ("-h", "--help", "--version"):
        pass
    elif raw[0] not in _KNOWN_SUBCMDS:
        # Allow `collider "Inspect this repo"` or `collider --kv fp16 "Explain 391"`
        raw = ["cli", *raw]

    parser = build_parser()
    args = parser.parse_args(raw)
    try:
        if args.cmd == "tools":
            return _cmd_tools(args)
        if args.cmd == "status":
            return _cmd_status(args)
        if args.cmd == "doctor":
            return _cmd_doctor(args)
        if args.cmd in ("cli", "agent", "chat"):
            return _cmd_run(args)
    except KeyboardInterrupt:
        print(file=sys.stderr)
        return 130
    parser.print_help()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
