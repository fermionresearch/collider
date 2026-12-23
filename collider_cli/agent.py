"""Interactive and one-shot local agent loop for Fermion Collider (Apache-2.0)."""
from __future__ import annotations

import json
import os
import sys
import threading
import time
from typing import Any, Dict, List, Optional

from .client import ColliderClient
from .tools import ToolRegistry

BOLD = "\033[1m"
DIM = "\033[2m"
CYAN = "\033[1;36m"
GREEN = "\033[1;32m"
YELLOW = "\033[1;33m"
RED = "\033[1;31m"
RESET = "\033[0m"

SYSTEM_PROMPT_BASE = (
    "You are Neutrino-2, a local AI assistant developed by Fermion Research, "
    "running locally via Fermion Collider.\n"
    "You are helpful, accurate, and direct. You help users answer questions, read and edit code, "
    "analyze files, run local shell commands, and complete technical tasks using your tools.\n\n"
    "Response style:\n"
    "- For casual greetings (e.g., 'hi', 'hello'), reply warmly and briefly in one short sentence.\n"
    "- When asked who you are or who made you, state that you are Neutrino-2 by Fermion Research.\n"
    "- Report exact observed file paths, command outputs, and verified results concisely.\n\n"
    "Tool use guidelines:\n"
    "- Use tools whenever the user asks to inspect files, modify code, search a directory, or run commands.\n"
    "- Do NOT call tools for simple conversational prompts.\n"
    "- Prefer read_file before edit_file, keep edits minimal and exact, and verify results with real tool output."
)


def _use_color(stream=None) -> bool:
    s = stream or sys.stdout
    return bool(getattr(s, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def _c(code: str, text: str, color: bool) -> str:
    return f"{code}{text}{RESET}" if color else text


def build_system_prompt(cwd: Optional[str] = None, custom_prompt: Optional[str] = None) -> str:
    base = custom_prompt if custom_prompt is not None else SYSTEM_PROMPT_BASE
    cur_dir = cwd or os.getcwd()
    # Dynamic working directory placed strictly at the end for maximum server prefix cache reuse
    return f"{base}\nCurrent working directory: {cur_dir}"


def _summarize_tool_call(name: str, raw_args: Any) -> str:
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
    except Exception:
        a = {}
    if name == "terminal":
        cmd = str(a.get("command", ""))
        return f"terminal({cmd[:70]}{'...' if len(cmd) > 70 else ''})"
    if "path" in a:
        return f"{name}({a['path']})"
    if "pattern" in a:
        return f"{name}({a['pattern']!r})"
    return f"{name}({json.dumps(a, ensure_ascii=False)[:60]})"


def _format_stats_line(res: Dict[str, Any], color: bool) -> str:
    st = res.get("stats") or {}
    usage = res.get("usage") or {}
    in_tok = int(st.get("prompt_tokens") or usage.get("prompt_tokens") or 0)
    cached = int(st.get("cached_tokens") or 0)
    gen_tok = int(st.get("completion_tokens") or usage.get("completion_tokens") or 0)
    tps = float(st.get("decode_tok_s") or 0.0)
    ttft = float(res.get("ttft_s") or st.get("prefill_s") or 0.0)
    cache_pct = int(round(100.0 * cached / in_tok)) if in_tok > 0 else 0
    cache_note = f"{cache_pct}% cached" if cached > 0 else "cold"
    tau = st.get("spec_tau")
    tau_s = f" · τ={tau:.2f}" if tau else ""
    tps_s = f" @ {tps:.1f} tok/s" if tps > 0 else ""
    return _c(DIM, f"  [{in_tok} in ({cache_note}) · TTFT {ttft:.2f}s · {gen_tok} out{tps_s}{tau_s}]", color)


class AgentSession:
    """Stateful multi-turn OpenAI tool-calling session."""

    def __init__(
        self,
        client: ColliderClient,
        registry: Optional[ToolRegistry] = None,
        *,
        cwd: Optional[str] = None,
        system_prompt: Optional[str] = None,
        effort: str = "medium",
        temperature: float = 0.4,
        max_tokens: int = 16384,
        max_steps: int = 12,
        show_thinking: bool = False,
    ):
        self.client = client
        self.registry = registry
        self.cwd = cwd or os.getcwd()
        self.system_prompt = build_system_prompt(self.cwd, system_prompt)
        self.effort = effort
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_steps = int(max_steps)
        self.show_thinking = bool(show_thinking)
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.client.reset_cache()

    def run_turn(
        self,
        user_text: str,
        *,
        interactive: bool = False,
        out_stream=None,
        err_stream=None,
    ) -> Dict[str, Any]:
        out = out_stream or sys.stdout
        err = err_stream or sys.stderr
        color = _use_color(out)
        self.messages.append({"role": "user", "content": user_text})
        tools_schema = self.registry.openai_schemas() if self.registry else None
        used_tools: List[str] = []
        last_res: Dict[str, Any] = {}

        for step in range(self.max_steps):
            in_think = False
            started_content = False

            if interactive and step == 0:
                out.write(f"\n{_c(CYAN, f'⚡ {self.client.model}', color)}\n")
                out.flush()

            def on_th(chunk: str):
                nonlocal in_think
                if not self.show_thinking:
                    return
                if not in_think:
                    out.write(_c(DIM, "  [thinking] ", color))
                    in_think = True
                out.write(_c(DIM, chunk, color))
                out.flush()

            def on_ct(chunk: str):
                nonlocal in_think, started_content
                if in_think:
                    out.write("\n")
                    in_think = False
                started_content = True
                out.write(chunk)
                out.flush()

            res = self.client.stream_chat_completion(
                messages=self.messages,
                tools=tools_schema if tools_schema else None,
                effort=self.effort,
                temperature=self.temperature,
                max_tokens=self.max_tokens,
                on_thinking=on_th,
                on_content=on_ct,
            )
            last_res = res
            tcs = res.get("tool_calls") or []
            content = res.get("content") or ""

            if in_think and not started_content:
                out.write("\n")

            if tcs and self.registry is not None:
                if started_content and not content.endswith("\n"):
                    out.write("\n")
                self.messages.append(
                    {
                        "role": "assistant",
                        "content": content if content else None,
                        "tool_calls": tcs,
                    }
                )
                for tc in tcs:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name", ""))
                    fn_args = fn.get("arguments", "{}")
                    used_tools.append(fn_name)
                    summary = _summarize_tool_call(fn_name, fn_args)
                    t_stream = out if interactive else err
                    t_stream.write(_c(DIM, f"  ⚙ {summary}", _use_color(t_stream)))
                    t_stream.flush()
                    t0 = time.perf_counter()
                    tool_out = self.registry.execute(fn_name, fn_args, self.cwd)
                    ms = (time.perf_counter() - t0) * 1000.0
                    t_stream.write(_c(DIM, f"  ({len(tool_out)} chars, {ms:.0f}ms)\n", _use_color(t_stream)))
                    t_stream.flush()
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id") or "call_0",
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )
                continue

            if content and not content.endswith("\n"):
                out.write("\n")
            if interactive or os.environ.get("COLLIDER_SHOW_STATS") == "1":
                out.write(_format_stats_line(res, color) + "\n")
            out.flush()
            self.messages.append({"role": "assistant", "content": content})
            return {"ok": True, "content": content, "tools": used_tools, "steps": step + 1, "response": res}

        err.write(_c(YELLOW, f"Reached max tool steps ({self.max_steps}).\n", _use_color(err)))
        return {"ok": True, "content": last_res.get("content", ""), "tools": used_tools, "steps": self.max_steps, "response": last_res}


def run_agent_session(
    client: ColliderClient,
    registry: Optional[ToolRegistry],
    *,
    server_status: Optional[dict] = None,
    one_shot_prompt: Optional[str] = None,
    effort: str = "medium",
    temperature: float = 0.4,
    max_tokens: int = 16384,
    show_thinking: bool = False,
    system_prompt: Optional[str] = None,
) -> int:
    """Run one-shot or interactive REPL session."""
    session = AgentSession(
        client,
        registry,
        effort=effort,
        temperature=temperature,
        max_tokens=max_tokens,
        show_thinking=show_thinking,
        system_prompt=system_prompt,
    )
    color = _use_color(sys.stdout)
    interactive = one_shot_prompt is None and sys.stdin.isatty()

    if one_shot_prompt is not None:
        try:
            session.run_turn(one_shot_prompt, interactive=False)
            return 0
        except KeyboardInterrupt:
            return 130
        except Exception as exc:
            print(f"{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
            return 1

    if interactive:
        try:
            import readline  # noqa: F401
        except Exception:
            pass
        if registry is not None:
            threading.Thread(
                target=client.warm_prefix,
                args=(
                    [{"role": "system", "content": session.system_prompt}, {"role": "user", "content": "hi"}],
                    registry.openai_schemas(),
                    session.effort,
                ),
                daemon=True,
            ).start()
        kv_lbl = (server_status or {}).get("kv_label", "OpenAI Local API")
        n_tools = len(registry.names()) if registry else 0
        tool_note = f"{n_tools} tools" if registry else "chat-only"
        print()
        print(
            f"{_c(CYAN, '⚡', color)} {_c(BOLD, 'Fermion Collider (OSS)', color)} · "
            f"{_c(GREEN, client.model, color)} {_c(DIM, f'({client.base_url})', color)}"
        )
        print(_c(DIM, f"  {kv_lbl} · {tool_note} · effort={session.effort}", color))
        print(_c(DIM, f"  Workspace: {session.cwd}  ·  /help /clear /tools /effort /think /status /exit", color))
        print()

    while True:
        try:
            prompt_str = f"\n{_c(BOLD, '❯', color)} " if interactive else ""
            line = input(prompt_str)
        except EOFError:
            if interactive:
                print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
            return 0
        except KeyboardInterrupt:
            if interactive:
                print()
                continue
            return 130

        text = line.strip()
        if not text:
            continue
        if text.startswith("/"):
            parts = text.split()
            cmd = parts[0].lower()
            if cmd in ("/exit", "/quit", "/q"):
                if interactive:
                    print(_c(DIM, "Goodbye from Fermion Collider!", color))
                return 0
            if cmd == "/help":
                print(
                    "  /clear              Reset conversation history\n"
                    "  /tools              List registered built-in, custom, and MCP tools\n"
                    "  /effort <l|m|h>     Set reasoning effort (low, medium, high)\n"
                    "  /think [on|off]     Toggle streaming thinking display\n"
                    "  /status             Query server health and KV cache telemetry\n"
                    "  /exit               Quit Collider"
                )
                continue
            if cmd == "/clear":
                session.reset()
                print(_c(GREEN, "✓ Conversation cleared.", color))
                continue
            if cmd == "/tools":
                if not registry or not registry.list_tools():
                    print("  No tools active (--no-tools).")
                else:
                    for t in registry.list_tools():
                        print(f"  - {t.name:20s} [{t.source}] {t.description}")
                continue
            if cmd == "/effort":
                if len(parts) >= 2 and parts[1].lower() in ("none", "low", "medium", "high", "off", "n", "l", "m", "h"):
                    mp = {"off": "none", "n": "none", "l": "low", "m": "medium", "h": "high"}
                    session.effort = mp.get(parts[1].lower(), parts[1].lower())
                    print(_c(GREEN, f"✓ Reasoning effort set to {session.effort}.", color))
                else:
                    print(f"Current effort: {session.effort} (usage: /effort none|low|medium|high)")
                continue
            if cmd == "/think":
                session.show_thinking = (
                    parts[1].lower() in ("on", "1", "true", "yes")
                    if len(parts) >= 2
                    else not session.show_thinking
                )
                print(_c(GREEN, f"✓ Show thinking: {'ON' if session.show_thinking else 'OFF'}", color))
                continue
            if cmd == "/status":
                st = client.status(timeout=2.0)
                print(json.dumps(st, indent=2) if st else "  Server unavailable.")
                continue
            print(_c(YELLOW, f"Unknown command: {cmd} (try /help)", color))
            continue

        try:
            session.run_turn(text, interactive=interactive)
        except KeyboardInterrupt:
            print("\n" + _c(YELLOW, "[interrupted]", color))
        except Exception as exc:
            print(f"\n{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
