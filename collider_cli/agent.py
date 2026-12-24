"""Interactive and one-shot local agent loop for Fermion Collider (Apache-2.0)."""
from __future__ import annotations

import json
import os
import re
import sys
import threading
import time
import uuid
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

EFFORT_CHOICES = ("none", "low", "medium", "high", "xhigh")
_EFFORT_ALIASES = {"off": "none", "n": "none", "l": "low", "m": "medium", "h": "high", "x": "xhigh", "max": "xhigh"}

# Thinking is shown dimmed under a "thinking…" header, each line behind this bar.
THINK_BAR = "┊"
THINK_END = "└"

# Loop breaker: the same tool call returning the same result this many times in one turn gets a note,
# and at LOOP_STOP_AT the turn stops using tools and answers.
LOOP_WARN_AT = 3
LOOP_STOP_AT = 5

# Seconds within which a second Ctrl-C at the prompt exits.
CTRL_C_EXIT_WINDOW_S = 2.0

SYSTEM_PROMPT_BASE = (
    "You are Neutrino-2, a model by Fermion Research. "
    "You run locally via Fermion Collider.\n"
    "You are helpful, accurate, and direct. You help users answer questions, read and edit code, "
    "analyze files, run local shell commands, and complete technical tasks using your tools.\n\n"
    "Response style:\n"
    "- For casual greetings (e.g., 'hi', 'hello'), reply warmly and briefly in one short sentence.\n"
    "- When asked who you are, who made you or what model you are based on, state that you are Neutrino-2 by Fermion Research.\n"
    "- Report exact observed file paths, command outputs, and verified results concisely.\n\n"
    "Tool use guidelines:\n"
    "- Use tools whenever the user asks to inspect files, modify code, search a directory, or run commands.\n"
    "- Do NOT call tools for simple conversational prompts.\n"
    "- Prefer read_file before edit_file, keep edits minimal and exact, and verify results with real tool output."
)

# Chat mode (`collider chat`, `--no-tools`): no tools are sent, so the prompt must not promise any.
SYSTEM_PROMPT_CHAT = (
    "You are Neutrino-2, a model by Fermion Research. "
    "You run locally via Fermion Collider in chat mode.\n"
    "You are helpful, accurate, and direct.\n\n"
    "Response style:\n"
    "- For casual greetings (e.g., 'hi', 'hello'), reply warmly and briefly in one short sentence.\n"
    "- When asked who you are, who made you or what model you are based on, state that you are Neutrino-2 by Fermion Research.\n\n"
    "In this mode you have no tools: you cannot read files, list directories, or run commands. "
    "Never write tool calls or function-call JSON. If a request needs files or commands, answer from what "
    "the user has shared, or tell them to run `collider` (agent mode) so you can use tools."
)


def _use_color(stream=None) -> bool:
    s = stream or sys.stdout
    return bool(getattr(s, "isatty", lambda: False)()) and not os.environ.get("NO_COLOR")


def _c(code: str, text: str, color: bool) -> str:
    return f"{code}{text}{RESET}" if color else text


def normalize_effort(value: Optional[str]) -> Optional[str]:
    if value is None:
        return None
    v = str(value).strip().lower()
    v = _EFFORT_ALIASES.get(v, v)
    return v if v in EFFORT_CHOICES else None


def build_system_prompt(
    cwd: Optional[str] = None,
    custom_prompt: Optional[str] = None,
    *,
    tools_enabled: bool = True,
) -> str:
    if custom_prompt is not None:
        base = custom_prompt
    else:
        base = SYSTEM_PROMPT_BASE if tools_enabled else SYSTEM_PROMPT_CHAT
    cur_dir = cwd or os.getcwd()
    # Dynamic working directory placed strictly at the end for maximum server prefix cache reuse
    return f"{base}\nCurrent working directory: {cur_dir}"


def _call_key(name: str, raw_args: Any) -> str:
    """A tool call with its arguments in canonical form, so the same call always gives the same key."""
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
        return name + "\x00" + json.dumps(a, sort_keys=True, ensure_ascii=False)
    except Exception:
        return name + "\x00" + str(raw_args)


def _summarize_tool_call(name: str, raw_args: Any) -> str:
    try:
        a = json.loads(raw_args) if isinstance(raw_args, str) and raw_args.strip() else (raw_args if isinstance(raw_args, dict) else {})
    except Exception:
        a = {}
    if not isinstance(a, dict):
        a = {}
    if name == "terminal":
        cmd = str(a.get("command", ""))
        return f"terminal({cmd[:70]}{'...' if len(cmd) > 70 else ''})"
    if "path" in a:
        return f"{name}({a['path']})"
    if "pattern" in a:
        return f"{name}({a['pattern']!r})"
    return f"{name}({json.dumps(a, ensure_ascii=False)[:60]})"


# ---------------------------------------------------------------------------
# Tool calls written into the answer text
# ---------------------------------------------------------------------------
# A model sometimes writes a tool call as JSON in its answer instead of the tool-call channel (or the
# server cannot parse it). Collider holds back answers that start like a tool call, and if the whole
# answer is one, runs it as a tool call (agent mode) or explains that tools are off (chat mode) instead
# of printing raw JSON.

_FENCE_RE = re.compile(r"^```[a-zA-Z]*\s*")
_TOOLISH_KEYS = ("name", "function", "tool_calls", "tool", "tool_name", "type", "arguments", "args")


def _strip_fence(s: str) -> str:
    t = s.lstrip()
    if t.startswith("```"):
        t = _FENCE_RE.sub("", t, count=1)
        if t.rstrip().endswith("```"):
            t = t.rstrip()[:-3]
    return t.strip()


def _toolish_prefix_state(text: str) -> str:
    """'hold' while text could still be a tool-call JSON, 'release' once it clearly is not."""
    t = text.lstrip()
    if not t:
        return "hold"
    if t.startswith("`"):
        if len(t) < 3:
            return "hold" if t == "`" * len(t) else "release"
        if not t.startswith("```"):
            return "release"
        first_nl = t.find("\n")
        lang = (t[3:first_nl] if first_nl != -1 else t[3:]).strip().lower()
        if first_nl == -1:
            return "hold" if (lang == "" or "json".startswith(lang) or lang == "json") else "release"
        if lang not in ("", "json"):
            return "release"
        t = t[first_nl + 1:].lstrip()
        if not t:
            return "hold"
    if t[0] == "[":
        t = t[1:].lstrip()
        if not t:
            return "hold"
    if t[0] != "{":
        return "release"
    rest = t[1:].lstrip()
    if not rest:
        return "hold"
    if rest[0] != '"':
        return "release"
    key = rest[1:]
    end = key.find('"')
    if end == -1:
        return "hold" if any(k.startswith(key) for k in _TOOLISH_KEYS) else "release"
    return "hold" if key[:end] in _TOOLISH_KEYS else "release"


def _call_from_obj(obj: Any, known_names: Optional[set] = None) -> Optional[Dict[str, Any]]:
    if not isinstance(obj, dict):
        return None
    if isinstance(obj.get("function"), dict):
        obj = {**obj["function"], **{k: v for k, v in obj.items() if k != "function"}}
    name = obj.get("name") or obj.get("tool") or obj.get("tool_name")
    if not isinstance(name, str) or not re.match(r"^[A-Za-z_][\w.\-]{0,63}$", name):
        return None
    args: Any = None
    for k in ("arguments", "args", "parameters", "input"):
        if k in obj:
            args = obj[k]
            break
    if args is None:
        # Flat form {"name": "read_file", "path": "a"}: only for a tool this session really has.
        if not known_names or name not in known_names:
            return None
        args = {k: v for k, v in obj.items() if k not in ("name", "tool", "tool_name", "type", "id")}
    if isinstance(args, str):
        try:
            parsed = json.loads(args) if args.strip() else {}
        except json.JSONDecodeError:
            parsed = None
        if not isinstance(parsed, dict):
            return None
        args = parsed
    if not isinstance(args, dict):
        return None
    return {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}


def extract_text_tool_calls(content: str, known_names: Optional[set] = None) -> List[Dict[str, Any]]:
    """Parse an answer that is only a tool call (or a list of them) written as JSON. [] when it is not."""
    body = _strip_fence(content or "")
    if not body or body[0] not in "{[":
        return []
    try:
        obj = json.loads(body)
    except json.JSONDecodeError:
        return []
    if isinstance(obj, dict) and isinstance(obj.get("tool_calls"), list):
        items = obj["tool_calls"]
    elif isinstance(obj, list):
        items = obj
    else:
        items = [obj]
    calls = []
    for it in items:
        c = _call_from_obj(it, known_names)
        if c is None:
            return []
        calls.append(c)
    return calls


# ---------------------------------------------------------------------------
# Shell commands that write files
# ---------------------------------------------------------------------------
# The workspace guardrail asks before a tool changes files outside the directory Collider runs in. For the terminal
# tool this is a best-effort reading of the command (redirections and the usual file-changing commands); it is a
# guardrail against mistakes, not a sandbox.

_REDIRECTS = {">", ">>", ">|", "&>", "&>>", "1>", "2>", "1>>", "2>>"}
_ALL_ARGS_WRITE = {"rm", "rmdir", "touch", "mkdir", "chmod", "chown", "chgrp", "truncate", "tee", "shred", "unlink", "mv"}
_LAST_ARG_WRITE = {"cp", "ln", "install", "rsync", "scp"}
_SEPARATORS = {"|", "||", "&&", ";", "&", "(", ")", "\n", "|&"}
# Windows (the terminal tool runs cmd.exe): its file-changing commands, `/x` switches and backslash paths
_WIN_ALL_ARGS_WRITE = {"del", "erase", "rd", "rmdir", "md", "mkdir", "ren", "rename", "move", "attrib", "icacls"}
_WIN_LAST_ARG_WRITE = {"copy", "xcopy", "mklink"}


def _is_switch(tok: str) -> bool:
    return tok.startswith("-") or (os.name == "nt" and bool(re.match(r"^/[A-Za-z0-9?][A-Za-z0-9:+-]*$", tok)))


def _is_abs(p: str) -> bool:
    return p.startswith(("/", "~", "$")) or (os.name == "nt" and (p.startswith(("\\", "%")) or bool(re.match(r"^[A-Za-z]:", p))))


def _looks_like_path(tok: str) -> bool:
    return bool(tok) and not _is_switch(tok) and (
        "/" in tok or tok.startswith(("~", ".")) or tok in (".", "..")
        or (os.name == "nt" and ("\\" in tok or bool(re.match(r"^[A-Za-z]:", tok))))
    )


def shell_write_targets(command: str) -> List[str]:
    """Paths a shell command would write to, as written in the command (best effort)."""
    import shlex

    win = os.name == "nt"
    command = command.replace("\r\n", "\n").replace("\n", " ; ")
    try:
        # cmd.exe keeps backslashes (they are path separators there); quotes are stripped below
        lex = shlex.shlex(command, posix=not win, punctuation_chars=True)
        lex.whitespace_split = True
        toks = list(lex)
    except ValueError:
        return []
    if win:
        toks = [t[1:-1] if len(t) >= 2 and t[0] == t[-1] and t[0] in "\"'" else t for t in toks]
    targets: List[str] = []
    seg: List[str] = []
    state = {"cd": ""}  # where a `cd` earlier in the command moved to

    def add(paths) -> None:
        for p in paths:
            if state["cd"] and not _is_abs(p):
                p = os.path.join(state["cd"], p)
            targets.append(p)

    def flush(seg: List[str]) -> None:
        if not seg:
            return
        words = list(seg)
        while words and (words[0] in ("sudo", "env", "nohup", "time", "command", "exec", "xargs")
                         or re.match(r"^[A-Za-z_][A-Za-z0-9_]*=", words[0])):
            words = words[1:]
        if not words:
            return
        cmd = os.path.basename(words[0])
        args = words[1:]
        if win:
            cmd = cmd.lower()
            if cmd.endswith(".exe"):
                cmd = cmd[:-4]
        if cmd in ("cd", "pushd", "chdir"):
            dest = next((a for a in args if not _is_switch(a)), "~")
            state["cd"] = dest if _is_abs(dest) else os.path.join(state["cd"], dest)
            return
        all_w = _ALL_ARGS_WRITE | (_WIN_ALL_ARGS_WRITE if win else set())
        last_w = _LAST_ARG_WRITE | (_WIN_LAST_ARG_WRITE if win else set())
        paths = [a for a in args if _looks_like_path(a) or (cmd in all_w | last_w | {"robocopy"} and not _is_switch(a))]
        if win and cmd == "robocopy":
            add(paths[1:2])
        elif win and cmd == "mklink":
            add(paths[:1])
        elif cmd in all_w:
            add(paths)
        elif cmd in last_w and paths:
            add(paths[-1:])
        elif cmd in ("sed", "perl") and any(a == "-i" or a.startswith(("-i", "--in-place")) for a in args):
            add([a for a in paths if _looks_like_path(a)])
        elif cmd == "dd":
            add([a[3:] for a in args if a.startswith("of=")])

    i = 0
    while i < len(toks):
        t = toks[i]
        if t in _REDIRECTS or (t.endswith(">") and t.rstrip(">").isdigit()):
            if i + 1 < len(toks):
                nxt = toks[i + 1]
                if not nxt.startswith("&"):
                    add([nxt])
                i += 2
                continue
        if t in _SEPARATORS or set(t) <= set("|&;()<>"):
            flush(seg)
            seg = []
        else:
            seg.append(t)
        i += 1
    flush(seg)
    return [t for t in targets if t and t != "-"]


def _is_scratch_path(path: str, workspace: Optional[str] = None) -> bool:
    """Writes here never need asking: /dev/null and friends, and the system temp directory (unless the workspace
    itself is in the temp directory, where other folders there may be other projects)."""
    import tempfile

    if path.startswith("/dev/"):
        return True

    def under(p: str, root: str) -> bool:
        return p == root or p.startswith(root.rstrip(os.sep) + os.sep)

    ws = os.path.realpath(workspace) if workspace else None
    for tmp in {"/tmp", "/var/tmp", "/private/tmp", os.path.realpath(tempfile.gettempdir())}:
        t = os.path.realpath(tmp)
        if under(path, t) and not (ws and under(ws, t)):
            return True
    return False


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
        max_steps: int = 50,
        show_thinking: bool = True,
        allow_outside_workspace: bool = False,
        confirm=None,
        context_window: Optional[int] = None,
    ):
        self.client = client
        self.registry = registry
        self.cwd = cwd or os.getcwd()
        self.tools_enabled = bool(registry is not None and registry.names())
        self.system_prompt = build_system_prompt(self.cwd, system_prompt, tools_enabled=self.tools_enabled)
        self.effort = normalize_effort(effort) or "medium"
        self.temperature = float(temperature)
        self.max_tokens = int(max_tokens)
        self.max_steps = int(max_steps)
        self.show_thinking = bool(show_thinking)
        self.allow_outside = bool(allow_outside_workspace)
        self.confirm = confirm  # callable(question) -> "y" | "a" | "n"; None means not interactive
        self.messages: List[Dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        self.context_window = int(context_window) if context_window else None
        self._last_prompt_tokens = 0
        self._last_prompt_chars = 0
        schemas = registry.openai_schemas() if self.tools_enabled else []
        self._schema_tokens = int(len(json.dumps(schemas)) / 3.0) if schemas else 0

    _WRITE_TOOLS = {"write_file": ("path",), "edit_file": ("path",), "delete_file": ("path",), "move_file": ("src", "dst")}

    def _is_outside(self, raw_path: str, base: Optional[str] = None) -> Optional[str]:
        """The resolved path when it is outside the workspace (symlinks followed), else None."""
        root = os.path.realpath(self.cwd)
        p = os.path.expanduser(os.path.expandvars(raw_path))
        p = os.path.realpath(p if os.path.isabs(p) else os.path.join(base or self.cwd, p))
        if p == root or p.startswith(root.rstrip(os.sep) + os.sep):
            return None
        return p

    def _outside_paths(self, fn_name: str, raw_args: Any) -> List[str]:
        """Paths a file-changing tool (or a shell command that writes) would touch outside the workspace."""
        try:
            a = json.loads(raw_args) if isinstance(raw_args, str) else (raw_args or {})
        except Exception:
            return []
        if not isinstance(a, dict):
            return []
        if fn_name == "terminal" and self.registry is not None and getattr(self.registry.get("terminal"), "source", "") == "builtin":
            cmd = a.get("command")
            if not isinstance(cmd, str):
                return []
            wd = a.get("workdir")
            base = self.cwd
            if isinstance(wd, str) and wd:
                base = os.path.realpath(os.path.join(self.cwd, os.path.expanduser(wd)))
            out = []
            for raw in shell_write_targets(cmd):
                hit = self._is_outside(raw, base)
                if hit and not _is_scratch_path(hit, self.cwd) and hit not in out:
                    out.append(hit)
            return out
        keys = self._WRITE_TOOLS.get(fn_name)
        if not keys:
            return []
        out = []
        for k in keys:
            v = a.get(k)
            if not isinstance(v, str) or not v:
                continue
            hit = self._is_outside(v)
            if hit and not _is_scratch_path(hit, self.cwd):
                out.append(hit)
        return out

    def _allowed_outside(self, fn_name: str, paths: List[str]) -> bool:
        if self.allow_outside or not paths:
            return True
        if self.confirm is None:
            return False
        ans = self.confirm(f"{fn_name} wants to change {', '.join(paths)}, outside the workspace {self.cwd}. Allow? [y/N/a=always] ")
        if ans is None:
            raise KeyboardInterrupt
        ans = (ans or "").strip().lower()
        if ans in ("a", "always"):
            self.allow_outside = True
            return True
        return ans in ("y", "yes")

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": self.system_prompt}]
        self.client.reset_cache()

    INTERRUPTED_NOTE = "(Stopped: the user interrupted this turn before it finished.)"

    def _close_interrupted_turn(self, n_before: int) -> None:
        """After Ctrl-C, leave a history the model will not try to finish.

        If nothing ran yet, the interrupted question is dropped, so the next message is answered on its own.
        If tools already ran (files may have changed), the turn is kept, every open tool call gets a result,
        and a short assistant note closes the turn.
        """
        turn = self.messages[n_before + 1:]
        if not any(m.get("role") == "tool" for m in turn):
            del self.messages[n_before:]
            return
        self._repair_history()
        self.messages.append({"role": "assistant", "content": self.INTERRUPTED_NOTE})

    TRIMMED_NOTE = "[earlier tool output removed to fit the context window]"
    DROPPED_NOTE = "[Earlier messages in this conversation were removed to fit the context window.]"
    SHORT_TOOL_CHARS = 400

    def _msg_chars(self, msgs: Optional[List[Dict[str, Any]]] = None) -> int:
        n = 0
        for m in (self.messages if msgs is None else msgs):
            n += len(str(m.get("content") or "")) + 16
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function") or {}
                n += len(str(fn.get("name") or "")) + len(str(fn.get("arguments") or "")) + 16
        return n

    def _estimate_tokens(self, extra_chars: int = 0) -> int:
        """Prompt size in tokens, scaled from the last prompt the server measured."""
        chars = self._msg_chars() + extra_chars
        if self._last_prompt_tokens and self._last_prompt_chars:
            ratio = self._last_prompt_chars / max(1, self._last_prompt_tokens - self._schema_tokens)
            ratio = min(6.0, max(1.5, ratio))
        else:
            ratio = 3.0
        return int(chars / ratio) + self._schema_tokens

    def _trim_old_tool_outputs(self, keep_last: int = 2) -> bool:
        """Shorten the oldest tool outputs (all but the last few). False when nothing is left to shorten."""
        idx = [i for i, m in enumerate(self.messages)
               if m.get("role") == "tool" and len(str(m.get("content") or "")) > self.SHORT_TOOL_CHARS + 120]
        if len(idx) <= keep_last:
            return False
        for i in idx[: max(1, (len(idx) - keep_last + 1) // 2)]:
            c = str(self.messages[i].get("content") or "")
            self.messages[i] = dict(self.messages[i], content=c[: self.SHORT_TOOL_CHARS] + "\n" + self.TRIMMED_NOTE)
        return True

    def _drop_oldest_turn(self) -> bool:
        """Remove the oldest whole exchange (a user message and everything up to the next one), never the current turn."""
        users = [i for i, m in enumerate(self.messages) if m.get("role") == "user"]
        if len(users) < 2:
            return False
        start, end = users[0], users[1]
        del self.messages[start:end]
        first = self.messages[start]
        if not str(first.get("content") or "").startswith(self.DROPPED_NOTE):
            self.messages[start] = dict(first, content=f"{self.DROPPED_NOTE}\n\n{first.get('content') or ''}")
        return True

    def _compact(self, target_tokens: int) -> bool:
        """Make the conversation fit in target_tokens: shorten old tool output, then drop the oldest exchanges."""
        changed = False
        while self._estimate_tokens() > target_tokens:
            if self._trim_old_tool_outputs():
                changed = True
                continue
            if self._drop_oldest_turn():
                changed = True
                continue
            if self._trim_old_tool_outputs(keep_last=1):
                changed = True
                continue
            break
        return changed

    def _complete_fitting(self, tools_schema, on_th, on_ct, err, extra: Optional[List[Dict[str, Any]]] = None):
        """One model call that fits the context window: compact before sending when near the limit, and once more
        (harder) if the server still says the prompt is too long."""
        extra = extra or []
        color = _use_color(err)
        if self.context_window:
            budget = int(self.context_window * 0.70)
            if self._estimate_tokens(self._msg_chars(extra)) > budget and self._compact(budget):
                err.write(_c(DIM, "  [context nearly full: shortened older tool output to make room]\n", color))
                err.flush()
        attempts = 0
        while True:
            try:
                msgs = self.messages + extra
                res = self.client.stream_chat_completion(
                    messages=msgs,
                    tools=tools_schema,
                    effort=self.effort,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                    on_thinking=on_th,
                    on_content=on_ct,
                )
                pt = int((res.get("stats") or {}).get("prompt_tokens") or (res.get("usage") or {}).get("prompt_tokens") or 0)
                if pt > 0:
                    self._last_prompt_tokens = pt
                    self._last_prompt_chars = self._msg_chars(msgs)
                return res
            except RuntimeError as exc:
                msg = str(exc)
                if "context window" not in msg and "context_length" not in msg:
                    raise
                attempts += 1
                m = re.search(r"length (\d+) exceeds (?:active )?context window (\d+)", msg)
                if m:
                    self.context_window = int(m.group(2))
                    self._last_prompt_tokens = int(m.group(1))
                    self._last_prompt_chars = self._msg_chars(self.messages + extra)
                target = int((self.context_window or 32768) * (0.6 if attempts == 1 else 0.4))
                if attempts > 3 or not (self._compact(target) or self._trim_old_tool_outputs()
                                        or self._drop_oldest_turn() or self._trim_old_tool_outputs(keep_last=1)):
                    raise RuntimeError(
                        "The conversation no longer fits in the model's context window. Type /clear to start over, "
                        "or restart the server with a larger --ctx."
                    ) from None
                err.write(_c(DIM, "  [context full: shortened older messages and retried]\n", color))
                err.flush()

    def _repair_history(self) -> None:
        """After an interrupt, give every pending tool call a result so the history stays valid."""
        answered = {m.get("tool_call_id") for m in self.messages if m.get("role") == "tool"}
        fixed: List[Dict[str, Any]] = []
        for m in self.messages:
            fixed.append(m)
            if m.get("role") == "assistant" and m.get("tool_calls"):
                for tc in m["tool_calls"]:
                    if tc.get("id") not in answered:
                        fixed.append({
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": (tc.get("function") or {}).get("name", ""),
                            "content": json.dumps({"error": "interrupted by the user"}),
                        })
                        answered.add(tc.get("id"))
        self.messages = fixed

    def run_turn(
        self,
        user_text: str,
        *,
        interactive: bool = False,
        out_stream=None,
        err_stream=None,
    ) -> Dict[str, Any]:
        n_before = len(self.messages)
        self.messages.append({"role": "user", "content": user_text})
        try:
            return self._run_turn(interactive=interactive, out_stream=out_stream, err_stream=err_stream)
        except KeyboardInterrupt:
            self._close_interrupted_turn(n_before)
            raise
        except Exception as exc:
            turn = self.messages[n_before + 1:]
            if not any(m.get("role") == "tool" for m in turn):
                # Failed before anything ran (server error, lost connection): drop it so a retry starts clean.
                del self.messages[n_before:]
            else:
                # Tools already ran and may have changed files: keep what happened, close the turn.
                self._repair_history()
                self.messages.append({"role": "assistant", "content": f"(Stopped by an error before finishing: {exc})"})
            raise

    def _run_turn(self, *, interactive: bool, out_stream, err_stream) -> Dict[str, Any]:
        out = out_stream or sys.stdout
        err = err_stream or sys.stderr
        color = _use_color(out)
        tools_schema = self.registry.openai_schemas() if self.tools_enabled else None
        used_tools: List[str] = []
        last_res: Dict[str, Any] = {}
        repeats: Dict[str, int] = {}  # (call, result) -> times seen this turn
        wrap_up: Optional[str] = None  # set when the turn must end: the reason, sent to the model with a last call

        for step in range(self.max_steps + 1):
            if step == self.max_steps and wrap_up is None:
                wrap_up = (f"[Collider: this turn has used its limit of {self.max_steps} tool steps. Do not call any "
                           "more tools. Tell the user what you did, what you found, and what is left to do.]")
                err.write(_c(YELLOW, f"  [reached the limit of {self.max_steps} tool steps; asking for a summary]\n", _use_color(err)))
                err.flush()
            in_think = False
            started_content = False
            last_char = "\n"
            held: List[str] = []
            holding = True

            if interactive and step == 0:
                out.write(f"\n{_c(CYAN, f'⚡ {self.client.model}', color)}\n")
                out.flush()

            th_out = out if interactive else err
            th_color = _use_color(th_out)
            th_state = {"at_line_start": True, "t0": 0.0, "chars": 0}

            def on_th(chunk: str):
                nonlocal in_think
                if not self.show_thinking or not chunk:
                    return
                if not in_think:
                    chunk = chunk.lstrip("\n")
                    if not chunk:
                        return
                    th_out.write(_c(DIM, f"  {THINK_BAR} thinking…", th_color) + "\n")
                    in_think = True
                    th_state.update(at_line_start=True, t0=time.perf_counter(), chars=0)
                th_state["chars"] += len(chunk)
                parts = chunk.split("\n")
                for i, piece in enumerate(parts):
                    if i > 0:
                        th_out.write("\n")
                        th_state["at_line_start"] = True
                    if piece:
                        if th_state["at_line_start"]:
                            th_out.write(_c(DIM, f"  {THINK_BAR} ", th_color))
                            th_state["at_line_start"] = False
                        th_out.write(_c(DIM, piece, th_color))
                th_out.flush()

            def end_thinking():
                nonlocal in_think
                if not in_think:
                    return
                in_think = False
                if not th_state["at_line_start"]:
                    th_out.write("\n")
                secs = time.perf_counter() - th_state["t0"]
                th_out.write(_c(DIM, f"  {THINK_END} thought for {secs:.1f}s", th_color) + "\n\n")
                th_out.flush()

            def write_content(chunk: str):
                nonlocal started_content, last_char
                if not chunk:
                    return
                end_thinking()
                started_content = True
                out.write(chunk)
                last_char = chunk[-1]
                out.flush()

            def on_ct(chunk: str):
                nonlocal holding
                if holding:
                    held.append(chunk)
                    if _toolish_prefix_state("".join(held)) == "release":
                        holding = False
                        write_content("".join(held))
                        held.clear()
                    return
                write_content(chunk)

            extra = [{"role": "user", "content": wrap_up}] if wrap_up else None
            res = self._complete_fitting(tools_schema, on_th, on_ct, err, extra=extra)
            last_res = res
            tcs = [tc for tc in (res.get("tool_calls") or []) if isinstance(tc, dict)]
            if res.get("stuck"):
                st = res["stuck"]
                detail = st.get("detail") if isinstance(st, dict) else None
                err.write(_c(YELLOW, f"  [the server stopped a repeating tool loop{': ' + str(detail) if detail else ''}]\n", _use_color(err)))
                err.flush()
            content = res.get("content") or ""
            if wrap_up and tcs:
                tcs = []  # the turn is over: tool calls after the wrap-up note are not run
                if not content.strip():
                    res = dict(res, content="")
                    write_content(_c(YELLOW, "[Collider stopped this turn: the model kept asking for tools after it was "
                                             "told to answer. Ask again, or rephrase the task.]", color))
            if res.get("finish_reason") == "length" and tcs:
                # a call the token limit cut off has unfinished arguments: never run it (a guess at the missing part
                # could act on the wrong thing)
                def _whole(tc: Dict[str, Any]) -> bool:
                    try:
                        json.loads((tc.get("function") or {}).get("arguments") or "")
                        return True
                    except (TypeError, ValueError):
                        return False
                cut = [tc for tc in tcs if not _whole(tc)]
                if cut:
                    tcs = [tc for tc in tcs if _whole(tc)]
                    names = ", ".join(str((tc.get("function") or {}).get("name", "")) for tc in cut)
                    write_content(_c(YELLOW, f"[The token limit cut off a tool call ({names}); it was not run.]", color))
            text_calls: List[Dict[str, Any]] = []

            if holding and content:
                # The whole answer looked like the start of a tool call: decide now.
                known = set(self.registry.names()) if self.tools_enabled else None
                text_calls = extract_text_tool_calls(content, known) if not tcs and not wrap_up else []
                if not text_calls:
                    write_content(content)
                elif self.tools_enabled:
                    tcs = [
                        {"id": f"call_{uuid.uuid4().hex[:12]}", "type": "function", "function": c}
                        for c in text_calls
                    ]
                    content = ""
                else:
                    names = ", ".join(c["name"] for c in text_calls)
                    note = (
                        f"[The model tried to use a tool ({names}), but tools are off in chat mode. "
                        "Run `collider` for agent mode with tools.]"
                    )
                    write_content(_c(YELLOW, note, color))

            end_thinking()

            if tcs and self.tools_enabled:
                if started_content and last_char != "\n":
                    out.write("\n")
                # ids must be unique across the whole conversation (some servers reuse "call_0" every step)
                seen_ids = {
                    tc0.get("id") for m in self.messages if m.get("role") == "assistant" for tc0 in (m.get("tool_calls") or [])
                }
                for i, tc in enumerate(tcs):
                    tid = tc.get("id")
                    if not tid or tid in seen_ids:
                        tc["id"] = f"call_{uuid.uuid4().hex[:12]}"
                    seen_ids.add(tc["id"])
                    tc.setdefault("type", "function")
                    fn = tc.setdefault("function", {})
                    fn.setdefault("name", "")
                    if not isinstance(fn.get("arguments"), str):
                        fn["arguments"] = json.dumps(fn.get("arguments") or {}, ensure_ascii=False)
                assistant_msg: Dict[str, Any] = {"role": "assistant", "content": content if content else None, "tool_calls": tcs}
                self.messages.append(assistant_msg)
                for tc in tcs:
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name", ""))
                    fn_args = fn.get("arguments", "{}")
                    used_tools.append(fn_name)
                    summary = _summarize_tool_call(fn_name, fn_args)
                    t_stream = out if interactive else err
                    t_color = _use_color(t_stream)
                    t_stream.write(_c(DIM, f"  ⚙ {summary}", t_color))
                    t_stream.flush()
                    t0 = time.perf_counter()
                    outside = self._outside_paths(fn_name, fn_args)
                    try:
                        if outside and not self._allowed_outside(fn_name, outside):
                            tool_out = json.dumps({"error": f"not allowed: {', '.join(outside)} is outside the workspace "
                                                            f"{self.cwd}. Change files inside it, or ask the user to run "
                                                            "Collider with --allow-outside-workspace."})
                        else:
                            tool_out = self.registry.execute(fn_name, fn_args, self.cwd)
                    except KeyboardInterrupt:
                        t_stream.write(_c(YELLOW, "  [stopped]\n", t_color))
                        t_stream.flush()
                        raise
                    ms = (time.perf_counter() - t0) * 1000.0
                    is_err = tool_out.startswith('{"error"')
                    note = f"  ({len(tool_out)} chars, {ms:.0f}ms{', error' if is_err else ''})\n"
                    t_stream.write(_c(DIM, note, t_color))
                    if outside and is_err and tool_out.startswith('{"error": "not allowed'):
                        t_stream.write(_c(YELLOW, f"    blocked: {', '.join(outside)} is outside the workspace\n", t_color))
                    t_stream.flush()
                    key = _call_key(fn_name, fn_args) + "\x00" + str(hash(tool_out))
                    repeats[key] = repeats.get(key, 0) + 1
                    if repeats[key] >= LOOP_STOP_AT and wrap_up is None:
                        wrap_up = ("[Collider: you have made the same tool call with the same result "
                                   f"{repeats[key]} times. Do not call any more tools. Give the user your answer with "
                                   "what you have, and say plainly what you could not finish.]")
                        t_stream.write(_c(YELLOW, f"  [{fn_name} returned the same result {repeats[key]} times: "
                                                  "stopping tool use for this turn]\n", t_color))
                        t_stream.flush()
                    elif repeats[key] >= LOOP_WARN_AT:
                        tool_out += (f"\n[Collider: this exact call has returned this exact result {repeats[key]} times "
                                     "in this turn. Repeating it will not change anything. Try something different, or "
                                     "answer with what you have.]")
                    self.messages.append(
                        {
                            "role": "tool",
                            "tool_call_id": tc.get("id"),
                            "name": fn_name,
                            "content": tool_out,
                        }
                    )
                continue

            if tcs and not self.tools_enabled:
                names = ", ".join(str((tc.get("function") or {}).get("name", "")) for tc in tcs)
                write_content(_c(YELLOW, f"[The model asked for tools ({names}), but tools are off in this mode.]", color))
                content = content or ""

            if res.get("finish_reason") == "length":
                st = res.get("stats") or {}
                used = int(st.get("prompt_tokens") or 0) + int(st.get("completion_tokens") or 0)
                if self.context_window and used >= self.context_window - 64:
                    note = (f"[Stopped: the context window ({self.context_window} tokens) is full. Older messages will be "
                            "shortened on the next message; /clear starts over.]")
                else:
                    note = f"[Stopped at the {self.max_tokens}-token limit; raise it with --max-tokens.]"
                write_content(("\n" if started_content and last_char != "\n" else "") + _c(YELLOW, note, color))
            if started_content and last_char != "\n":
                out.write("\n")
            if interactive or os.environ.get("COLLIDER_SHOW_STATS") == "1":
                out.write(_format_stats_line(res, color) + "\n")
            out.flush()
            self.messages.append({"role": "assistant", "content": content})
            return {"ok": True, "content": content, "tools": used_tools, "steps": step + 1, "response": res}

        # Not reached: the last step always ends the turn (tool calls after the wrap-up note are not run).
        self.messages.append({"role": "assistant", "content": last_res.get("content", "") or ""})
        return {"ok": True, "content": last_res.get("content", ""), "tools": used_tools, "steps": self.max_steps, "response": last_res}


HELP_TEXT = (
    "  /clear              Reset conversation history\n"
    "  /tools              List registered built-in, custom, and MCP tools\n"
    "  /effort <level>     Set reasoning effort (none, low, medium, high, xhigh)\n"
    "  /think [on|off]     Show or hide the model's thinking (shown by default)\n"
    "  /status             Query server health and KV cache telemetry\n"
    "  /exit               Quit Collider (also Ctrl-D, or Ctrl-C twice)"
)


def read_pasted_lines(first: str, stream=None, wait_s: float = 0.03) -> str:
    """Join lines that arrive in one burst (a multi-line paste) into one message.

    A paste reaches input() one line at a time; lines still waiting on stdin right after the first are part of it.
    """
    import select

    stream = stream or sys.stdin
    lines = [first]
    try:
        while True:
            r, _, _ = select.select([stream], [], [], wait_s)
            if not r:
                break
            nxt = stream.readline() if stream is not sys.stdin else input("")
            if nxt == "" and stream is not sys.stdin:
                break
            lines.append(nxt.rstrip("\n"))
    except (EOFError, OSError, ValueError):
        pass
    return "\n".join(lines)


def run_agent_session(
    client: ColliderClient,
    registry: Optional[ToolRegistry],
    *,
    server_status: Optional[dict] = None,
    one_shot_prompt: Optional[str] = None,
    effort: str = "medium",
    temperature: float = 0.4,
    max_tokens: int = 16384,
    show_thinking: bool = True,
    system_prompt: Optional[str] = None,
    interactive: Optional[bool] = None,
    input_fn=None,
    allow_outside_workspace: bool = False,
    max_steps: int = 50,
) -> int:
    """Run one-shot or interactive REPL session."""
    ctx = None
    try:
        ctx = int((server_status or {}).get("max_seq") or (server_status or {}).get("context_window") or 0) or None
    except (TypeError, ValueError):
        ctx = None
    session = AgentSession(
        client,
        registry,
        effort=effort,
        temperature=temperature,
        max_tokens=max_tokens,
        show_thinking=show_thinking,
        system_prompt=system_prompt,
        allow_outside_workspace=allow_outside_workspace,
        max_steps=max_steps,
        context_window=ctx,
    )
    color = _use_color(sys.stdout)
    if interactive is None:
        interactive = one_shot_prompt is None and sys.stdin.isatty()
    read_line = input_fn or input
    if interactive:
        def _confirm(q: str) -> Optional[str]:
            try:
                return read_line("\n" + _c(YELLOW, "  ? ", color) + q)
            except EOFError:
                return "n"
            except KeyboardInterrupt:
                return None  # Ctrl-C at the question stops the turn

        session.confirm = _confirm

    if one_shot_prompt is not None:
        try:
            session.run_turn(one_shot_prompt, interactive=False)
            return 0
        except KeyboardInterrupt:
            print(file=sys.stderr)
            return 130
        except Exception as exc:
            print(f"{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
            return 1

    if interactive:
        if input_fn is None:
            try:
                import readline  # noqa: F401
            except Exception:
                pass
        if session.tools_enabled:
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
        tool_note = f"{n_tools} tools" if session.tools_enabled else "chat only, no tools"
        print()
        print(
            f"{_c(CYAN, '⚡', color)} {_c(BOLD, 'Fermion Collider', color)} · "
            f"{_c(GREEN, client.model, color)} {_c(DIM, f'({client.base_url})', color)}"
        )
        print(_c(DIM, f"  {kv_lbl} · {tool_note} · effort={session.effort}", color))
        print(_c(DIM, f"  Workspace: {session.cwd}  ·  /help /clear /tools /effort /think /status /exit", color))
        print()

    last_ctrl_c = 0.0
    while True:
        try:
            prompt_str = f"\n{_c(BOLD, '❯', color)} " if interactive else ""
            line = read_line(prompt_str)
        except EOFError:
            if interactive:
                print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
            return 0
        except KeyboardInterrupt:
            if not interactive:
                return 130
            now = time.monotonic()
            if now - last_ctrl_c <= CTRL_C_EXIT_WINDOW_S:
                print(f"\n{_c(DIM, 'Goodbye from Fermion Collider!', color)}")
                return 0
            last_ctrl_c = now
            print("\n" + _c(DIM, "(Press Ctrl-C again to exit, or Ctrl-D / /exit)", color))
            continue

        if interactive and input_fn is None:
            line = read_pasted_lines(line)
        text = line.strip()
        if not text:
            continue
        if text.startswith("/") and "\n" not in text:
            parts = text.split()
            cmd = parts[0].lower()
            if cmd in ("/exit", "/quit", "/q"):
                if interactive:
                    print(_c(DIM, "Goodbye from Fermion Collider!", color))
                return 0
            if cmd == "/help":
                print(HELP_TEXT)
                continue
            if cmd == "/clear":
                session.reset()
                print(_c(GREEN, "✓ Conversation cleared.", color))
                continue
            if cmd == "/tools":
                if not session.tools_enabled:
                    print("  No tools active (chat mode).")
                else:
                    for t in registry.list_tools():
                        print(f"  - {t.name:20s} [{t.source}] {t.description}")
                continue
            if cmd == "/effort":
                eff = normalize_effort(parts[1]) if len(parts) >= 2 else None
                if eff:
                    session.effort = eff
                    print(_c(GREEN, f"✓ Reasoning effort set to {session.effort}.", color))
                else:
                    print(f"Current effort: {session.effort} (usage: /effort none|low|medium|high|xhigh)")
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
            if not interactive:
                return 130
        except Exception as exc:
            print(f"\n{_c(RED, '✗', _use_color(sys.stderr))} {exc}", file=sys.stderr)
