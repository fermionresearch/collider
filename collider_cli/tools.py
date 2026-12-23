"""Extensible Tool Registry and built-in local tools for Fermion Collider."""
from __future__ import annotations

import fnmatch
import importlib
import importlib.util
import inspect
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MAX_TOOL_OUTPUT_CHARS = 16000
MAX_READ_BYTES = 8 * 1024 * 1024


@dataclass
class ToolSpec:
    """Single OpenAI-compatible function tool registered with Collider."""

    name: str
    description: str
    parameters: Dict[str, Any]
    handler: Callable[[Dict[str, Any], str], str]
    source: str = "builtin"

    def to_openai_schema(self) -> Dict[str, Any]:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


def _py_type_to_json_schema(ann: Any) -> str:
    if ann in (int, "int"):
        return "integer"
    if ann in (float, "float"):
        return "number"
    if ann in (bool, "bool"):
        return "boolean"
    if ann in (list, "list"):
        return "array"
    if ann in (dict, "dict"):
        return "object"
    return "string"


def _infer_parameters(fn: Callable[..., Any]) -> Dict[str, Any]:
    sig = inspect.signature(fn)
    props: Dict[str, Any] = {}
    required: List[str] = []
    for pname, param in sig.parameters.items():
        if pname in ("base_dir", "workdir", "_ctx"):
            continue
        props[pname] = {"type": _py_type_to_json_schema(param.annotation)}
        if param.default is inspect.Parameter.empty:
            required.append(pname)
    return {"type": "object", "properties": props, "required": required}


class ToolRegistry:
    """Hackable registry for built-in, custom Python, and MCP server tools."""

    def __init__(self) -> None:
        self._tools: Dict[str, ToolSpec] = {}

    def register(self, spec: ToolSpec) -> ToolSpec:
        self._tools[spec.name] = spec
        return spec

    def unregister(self, name: str) -> None:
        self._tools.pop(name, None)

    def get(self, name: str) -> Optional[ToolSpec]:
        return self._tools.get(name)

    def list_tools(self) -> List[ToolSpec]:
        return list(self._tools.values())

    def names(self) -> List[str]:
        return list(self._tools.keys())

    def openai_schemas(self) -> List[Dict[str, Any]]:
        return [spec.to_openai_schema() for spec in self._tools.values()]

    def tool(
        self,
        *,
        name: Optional[str] = None,
        description: Optional[str] = None,
        parameters: Optional[Dict[str, Any]] = None,
        source: str = "custom",
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        """Decorator that registers a regular Python function as an agent tool."""

        def decorator(fn: Callable[..., Any]) -> Callable[..., Any]:
            t_name = name or fn.__name__
            t_desc = description or (inspect.getdoc(fn) or f"Run custom tool {t_name}").splitlines()[0]
            t_params = parameters or _infer_parameters(fn)
            sig = inspect.signature(fn)
            accepts_base_dir = "base_dir" in sig.parameters

            def _wrapper(args: Dict[str, Any], base_dir: str) -> str:
                call_kwargs = dict(args)
                if accepts_base_dir and "base_dir" not in call_kwargs:
                    call_kwargs["base_dir"] = base_dir
                res = fn(**call_kwargs)
                if isinstance(res, str):
                    return res
                return json.dumps(res, ensure_ascii=False)

            self.register(
                ToolSpec(
                    name=t_name,
                    description=t_desc,
                    parameters=t_params,
                    handler=_wrapper,
                    source=source,
                )
            )
            return fn

        return decorator

    def execute(self, name: str, raw_args: Any, base_dir: str) -> str:
        spec = self._tools.get(name)
        if spec is None:
            avail = ", ".join(sorted(self._tools)) or "none"
            return json.dumps({"error": f"Unknown tool: {name!r}. Available tools: {avail}"})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"error": f"Invalid JSON arguments for {name}: {exc}. Send the arguments as a JSON object."})
        elif isinstance(raw_args, dict):
            args = raw_args
        elif raw_args is None:
            args = {}
        else:
            args = raw_args
        if not isinstance(args, dict):
            return json.dumps({"error": f"Arguments for {name} must be a JSON object, got {type(args).__name__}"})
        try:
            out = spec.handler(args, base_dir)
            return out if isinstance(out, str) else json.dumps(out, ensure_ascii=False)
        except subprocess.TimeoutExpired:
            return json.dumps({"error": f"Tool {name} timed out"})
        except Exception as exc:
            return json.dumps({"error": f"{type(exc).__name__}: {exc}"})

    def load_plugin_module(self, target: str) -> List[str]:
        """Load a custom Python tool plugin from a file path or importable module name.

        Plugins define `register_tools(registry: ToolRegistry)` or a `TOOLS` list of ToolSpec.
        """
        _alias_collider_cli()
        before = set(self._tools.keys())
        p = Path(target).expanduser()
        try:
            if p.is_file():
                mod_name = f"collider_plugin_{p.stem}"
                spec = importlib.util.spec_from_file_location(mod_name, str(p.resolve()))
                if spec is None or spec.loader is None:
                    raise RuntimeError(f"Cannot load Python plugin from {p}")
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
            elif target.endswith(".py") or os.sep in target or "/" in target:
                raise RuntimeError(f"Tool module file not found: {p}")
            else:
                mod = importlib.import_module(target)

            if hasattr(mod, "register_tools") and callable(mod.register_tools):
                mod.register_tools(self)
            elif hasattr(mod, "TOOLS"):
                for item in mod.TOOLS:
                    if isinstance(item, ToolSpec) or all(hasattr(item, a) for a in ("name", "parameters", "handler")):
                        self.register(item)
            else:
                raise RuntimeError(
                    f"Plugin {target!r} must define `register_tools(registry)` or `TOOLS = [ToolSpec(...)]`"
                )
        except RuntimeError:
            raise
        except Exception as exc:
            raise RuntimeError(f"Could not load tool module {target!r}: {type(exc).__name__}: {exc}") from None
        return sorted(set(self._tools.keys()) - before)


def _alias_collider_cli() -> None:
    """Let plugins written as `from collider_cli.tools import ...` load in every install of Collider.

    Collider ships inside fermion-research as `fermion._collider`; a plugin that imports `collider_cli`
    then gets this package when no separate checkout is installed.
    """
    pkg = __name__.rsplit(".", 1)[0]
    if pkg == "collider_cli" or "collider_cli" in sys.modules:
        return
    if importlib.util.find_spec("collider_cli") is not None:
        return
    parent = sys.modules.get(pkg)
    if parent is None:
        return
    sys.modules["collider_cli"] = parent
    for sub in ("tools", "client", "agent", "mcp", "cli"):
        full = f"{pkg}.{sub}"
        try:
            sys.modules[f"collider_cli.{sub}"] = importlib.import_module(full)
        except Exception:
            pass


def _resolve_path(raw: str, base_dir: str) -> Path:
    p = Path(raw).expanduser()
    if not p.is_absolute():
        p = Path(base_dir) / p
    return p.resolve()


def _truncate(s: str, limit: int = MAX_TOOL_OUTPUT_CHARS) -> str:
    if len(s) <= limit:
        return s
    half = limit // 2 - 40
    return f"{s[:half]}\n... [truncated {len(s) - limit} chars] ...\n{s[-half:]}"


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Stop a command started by run_shell_command and everything it spawned."""
    if proc.poll() is not None:
        return
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGTERM)
        else:
            proc.terminate()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
        return
    except Exception:
        pass
    try:
        if os.name == "posix":
            os.killpg(proc.pid, signal.SIGKILL)
        else:
            proc.kill()
    except Exception:
        pass
    try:
        proc.wait(timeout=2.0)
    except Exception:
        pass


MAX_CAPTURE_BYTES = 2 * 1024 * 1024  # per stream; a command that prints more is stopped


def run_shell_command(command: str, workdir: str, timeout_s: float, max_bytes: int = MAX_CAPTURE_BYTES) -> Dict[str, Any]:
    """Run a shell command with no stdin, in its own process group.

    Output is read as it arrives and capped at max_bytes per stream: a command that floods its output is stopped
    instead of filling memory. On timeout or Ctrl-C (KeyboardInterrupt) the whole process group is stopped; Ctrl-C
    is then re-raised.
    """
    import threading

    bash = ("/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")) if os.name == "posix" else None
    popen_kw: Dict[str, Any] = dict(cwd=workdir, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    if os.name == "posix":
        popen_kw["start_new_session"] = True
    if bash:
        proc = subprocess.Popen([bash, "-lc", command], **popen_kw)
    else:
        proc = subprocess.Popen(command, shell=True, **popen_kw)
    bufs = {"out": bytearray(), "err": bytearray()}
    flooded = threading.Event()

    def _pump(stream, key):
        try:
            while True:
                chunk = stream.read1(65536) if hasattr(stream, "read1") else stream.read(65536)
                if not chunk:
                    break
                b = bufs[key]
                room = max_bytes - len(b)
                if room > 0:
                    b.extend(chunk[:room])
                if len(chunk) > room:
                    flooded.set()
                    break
        except (OSError, ValueError):
            pass

    th = [threading.Thread(target=_pump, args=(proc.stdout, "out"), daemon=True),
          threading.Thread(target=_pump, args=(proc.stderr, "err"), daemon=True)]
    for t in th:
        t.start()
    timed_out = False
    deadline = time.monotonic() + float(timeout_s)
    try:
        while proc.poll() is None:
            if flooded.is_set():
                _kill_process_tree(proc)
                break
            if time.monotonic() >= deadline:
                timed_out = True
                _kill_process_tree(proc)
                break
            time.sleep(0.02)
    except BaseException:
        _kill_process_tree(proc)
        raise
    for t in th:
        t.join(timeout=2.0)
    dec = lambda b: bytes(b).decode("utf-8", errors="replace")
    out, err = dec(bufs["out"]), dec(bufs["err"])
    if flooded.is_set():
        err += f"\n[output passed {max_bytes // (1024 * 1024)} MB; the command was stopped]"
    return {
        "exit_code": None if (timed_out or flooded.is_set()) else proc.returncode,
        "stdout": out,
        "stderr": err,
        "timed_out": timed_out,
        "flooded": flooded.is_set(),
    }


def register_builtin_tools(registry: ToolRegistry, *, include_extra: bool = False) -> ToolRegistry:
    """Register the 6 core local tools (plus 3 optional extra tools)."""

    def _read_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        if not p.exists():
            return json.dumps({"error": f"File not found: {p}"})
        if p.is_dir():
            return json.dumps({"error": f"Path is a directory, use list_dir: {p}"})
        start, end = args.get("start_line"), args.get("end_line")
        size = p.stat().st_size
        if size > MAX_READ_BYTES and start is None and end is None:
            return json.dumps({"error": f"File is {size} bytes; read it in parts with start_line and end_line: {p}"})
        with p.open("rb") as fh:
            head = fh.read(4096)
        if b"\x00" in head:
            return json.dumps({"error": f"Binary file, not text: {p} ({size} bytes)"})
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        if start is not None or end is not None:
            s_idx = max(0, int(start or 1) - 1)
            e_idx = int(end) if end is not None else len(lines)
            sliced = lines[s_idx:e_idx]
            return _truncate("\n".join(f"{s_idx + i + 1}: {ln}" for i, ln in enumerate(sliced)))
        return _truncate(text)

    def _write_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        content = str(args.get("content", ""))
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(content, encoding="utf-8")
        return json.dumps({"ok": True, "path": str(p), "bytes": len(content.encode("utf-8"))})

    def _edit_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        if not p.exists():
            return json.dumps({"error": f"File not found: {p}"})
        old_t = str(args.get("old_text", ""))
        new_t = str(args.get("new_text", ""))
        if not old_t:
            return json.dumps({"error": "old_text must not be empty; use write_file to create or overwrite a file"})
        cur = p.read_text(encoding="utf-8", errors="replace")
        if old_t not in cur:
            return json.dumps({"error": f"old_text not found in {p}"})
        count = cur.count(old_t)
        replace_all = bool(args.get("replace_all"))
        if count > 1 and not replace_all:
            return json.dumps({"error": f"old_text appears {count} times in {p}; include more surrounding text so it "
                                        "matches once, or set replace_all to change every occurrence"})
        p.write_text(cur.replace(old_t, new_t) if replace_all else cur.replace(old_t, new_t, 1), encoding="utf-8")
        return json.dumps({"ok": True, "path": str(p), "replacements": count if replace_all else 1})

    def _list_dir(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path") or "."), base_dir)
        if not p.exists():
            return json.dumps({"error": f"Directory not found: {p}"})
        if not p.is_dir():
            return json.dumps({"error": f"Not a directory: {p}"})
        max_depth = max(1, min(3, int(args.get("max_depth") or 1)))
        entries: List[str] = []

        def walk(cur: Path, depth: int):
            if len(entries) >= 250:
                return
            try:
                items = sorted(cur.iterdir(), key=lambda x: (not x.is_dir(), x.name.lower()))
            except OSError:
                return
            for it in items:
                if it.name.startswith(".") and depth > 1:
                    continue
                rel = str(it.relative_to(p))
                entries.append(rel + ("/" if it.is_dir() else ""))
                if it.is_dir() and depth < max_depth and it.name not in (".git", ".venv", "node_modules", "__pycache__"):
                    walk(it, depth + 1)
                if len(entries) >= 250:
                    return

        walk(p, 1)
        return "\n".join(entries) if entries else "(empty directory)"

    def _search_files(args: Dict[str, Any], base_dir: str) -> str:
        pattern = str(args.get("pattern", ""))
        if not pattern:
            return json.dumps({"error": "pattern is required"})
        root = _resolve_path(str(args.get("path") or "."), base_dir)
        glob_pat = args.get("glob")
        if not root.exists():
            return json.dumps({"error": f"Path not found: {root}"})
        rg = shutil.which("rg")
        if rg:
            cmd = [rg, "-n", "--max-count", "50", "--color", "never"]
            if glob_pat:
                cmd.extend(["-g", str(glob_pat)])
            cmd.extend(["-e", pattern, "--", str(root)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20, stdin=subprocess.DEVNULL)
            out = (proc.stdout or "").strip()
            if proc.returncode == 2 and not out:
                return json.dumps({"error": (proc.stderr or "search failed").strip()[:500]})
            return _truncate(out) if out else "(no matches)"
        rx = re.compile(pattern)
        hits: List[str] = []
        files = [root] if root.is_file() else root.rglob("*")
        for f in files:
            if len(hits) >= 100:
                break
            if not f.is_file():
                continue
            if any(part in (".git", ".venv", "node_modules", "__pycache__") for part in f.parts):
                continue
            if glob_pat and not fnmatch.fnmatch(f.name, str(glob_pat)):
                continue
            try:
                for ln_no, line in enumerate(f.read_text(encoding="utf-8", errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f}:{ln_no}:{line[:200]}")
                        if len(hits) >= 100:
                            break
            except OSError:
                continue
        return _truncate("\n".join(hits)) if hits else "(no matches)"

    def _terminal(args: Dict[str, Any], base_dir: str) -> str:
        command = str(args.get("command", "")).strip()
        if not command:
            return json.dumps({"error": "command is required"})
        workdir = str(_resolve_path(str(args["workdir"]), base_dir)) if args.get("workdir") else base_dir
        if not Path(workdir).is_dir():
            return json.dumps({"error": f"workdir is not a directory: {workdir}"})
        timeout_s = max(1, min(300, int(args.get("timeout") or 60)))
        res = run_shell_command(command, workdir, timeout_s)
        return json.dumps(
            {
                "exit_code": res["exit_code"],
                "stdout": _truncate(res["stdout"], 10000),
                "stderr": _truncate(res["stderr"], 4000),
                **({"error": f"command timed out after {timeout_s}s and was stopped"} if res["timed_out"] else {}),
            },
            ensure_ascii=False,
        )

    core = [
        ToolSpec(
            name="read_file",
            description="Read a UTF-8 text file from disk. Supports optional 1-based line range.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Absolute or relative file path."},
                    "start_line": {"type": "integer", "description": "Optional 1-based start line."},
                    "end_line": {"type": "integer", "description": "Optional 1-based end line (inclusive)."},
                },
                "required": ["path"],
            },
            handler=_read_file,
        ),
        ToolSpec(
            name="write_file",
            description="Create or overwrite a UTF-8 text file (creates parent directories automatically).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Destination file path."},
                    "content": {"type": "string", "description": "Full text content to write."},
                },
                "required": ["path", "content"],
            },
            handler=_write_file,
        ),
        ToolSpec(
            name="edit_file",
            description="Replace an exact text occurrence in an existing file (it must match exactly once unless replace_all is set).",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "old_text": {"type": "string", "description": "Exact substring to find."},
                    "new_text": {"type": "string", "description": "Replacement text."},
                    "replace_all": {"type": "boolean", "description": "Replace every occurrence (default: the text must match once)."},
                },
                "required": ["path", "old_text", "new_text"],
            },
            handler=_edit_file,
        ),
        ToolSpec(
            name="list_dir",
            description="List files and directories under a path.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Directory path (default: current directory)."},
                    "max_depth": {"type": "integer", "description": "Max recursion depth (1-3, default 1)."},
                },
                "required": [],
            },
            handler=_list_dir,
        ),
        ToolSpec(
            name="search_files",
            description="Search file contents with a regex pattern inside a directory.",
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression or literal string to match."},
                    "path": {"type": "string", "description": "Root directory or file to search (default '.')."},
                    "glob": {"type": "string", "description": "Optional filename glob filter (e.g. '*.py')."},
                },
                "required": ["pattern"],
            },
            handler=_search_files,
        ),
        ToolSpec(
            name="terminal",
            description=(
                f"Execute a local shell command ({'bash' if os.name == 'posix' else 'Windows cmd.exe'}) "
                "and return stdout, stderr, and exit_code."
            ),
            parameters={
                "type": "object",
                "properties": {
                    "command": {"type": "string", "description": "Shell command to run."},
                    "workdir": {"type": "string", "description": "Optional working directory."},
                    "timeout": {"type": "integer", "description": "Timeout in seconds (default 60)."},
                },
                "required": ["command"],
            },
            handler=_terminal,
        ),
    ]
    for spec in core:
        registry.register(spec)

    if include_extra:
        def _web_fetch(args: Dict[str, Any], _base_dir: str) -> str:
            url = str(args.get("url", "")).strip()
            if not (url.startswith("http://") or url.startswith("https://")):
                return json.dumps({"error": "url must start with http:// or https://"})
            max_chars = max(500, min(20000, int(args.get("max_chars") or 8000)))
            req = urllib.request.Request(url, headers={"User-Agent": "FermionCollider/1.0"})
            with urllib.request.urlopen(req, timeout=15) as r:
                txt = r.read(max_chars * 2).decode("utf-8", errors="replace")
            return _truncate(txt, max_chars)

        def _delete_file(args: Dict[str, Any], base_dir: str) -> str:
            p = _resolve_path(str(args.get("path", "")), base_dir)
            if not p.exists():
                return json.dumps({"error": f"File not found: {p}"})
            if p.is_dir():
                return json.dumps({"error": f"Refusing to delete directory via delete_file: {p}"})
            p.unlink()
            return json.dumps({"ok": True, "deleted": str(p)})

        def _move_file(args: Dict[str, Any], base_dir: str) -> str:
            src = _resolve_path(str(args.get("src", "")), base_dir)
            dst = _resolve_path(str(args.get("dst", "")), base_dir)
            if not src.exists():
                return json.dumps({"error": f"Source not found: {src}"})
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(src), str(dst))
            return json.dumps({"ok": True, "src": str(src), "dst": str(dst)})

        for spec in (
            ToolSpec(
                name="web_fetch",
                description="Fetch text content from an HTTP/HTTPS URL.",
                parameters={
                    "type": "object",
                    "properties": {
                        "url": {"type": "string", "description": "HTTP or HTTPS URL to fetch."},
                        "max_chars": {"type": "integer", "description": "Max characters to return (default 8000)."},
                    },
                    "required": ["url"],
                },
                handler=_web_fetch,
            ),
            ToolSpec(
                name="delete_file",
                description="Delete a single file on disk.",
                parameters={
                    "type": "object",
                    "properties": {"path": {"type": "string", "description": "File path to delete."}},
                    "required": ["path"],
                },
                handler=_delete_file,
            ),
            ToolSpec(
                name="move_file",
                description="Move or rename a file or directory.",
                parameters={
                    "type": "object",
                    "properties": {
                        "src": {"type": "string", "description": "Source path."},
                        "dst": {"type": "string", "description": "Destination path."},
                    },
                    "required": ["src", "dst"],
                },
                handler=_move_file,
            ),
        ):
            registry.register(spec)

    return registry
