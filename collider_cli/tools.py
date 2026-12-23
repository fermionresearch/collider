"""Extensible Tool Registry and built-in local coding tools for Fermion Collider."""
from __future__ import annotations

import fnmatch
import importlib
import importlib.util
import inspect
import json
import re
import shutil
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

MAX_TOOL_OUTPUT_CHARS = 16000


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
            return json.dumps({"error": f"Unknown tool: {name}"})
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError as exc:
                return json.dumps({"error": f"Invalid JSON arguments: {exc}"})
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {}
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
        before = set(self._tools.keys())
        p = Path(target).expanduser()
        if p.is_file():
            mod_name = f"collider_plugin_{p.stem}"
            spec = importlib.util.spec_from_file_location(mod_name, str(p.resolve()))
            if spec is None or spec.loader is None:
                raise RuntimeError(f"Cannot load Python plugin from {p}")
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
        else:
            mod = importlib.import_module(target)

        if hasattr(mod, "register_tools") and callable(mod.register_tools):
            mod.register_tools(self)
        elif hasattr(mod, "TOOLS"):
            for item in mod.TOOLS:
                if isinstance(item, ToolSpec):
                    self.register(item)
        else:
            raise RuntimeError(
                f"Plugin {target!r} must define `register_tools(registry)` or `TOOLS = [ToolSpec(...)]`"
            )
        return sorted(set(self._tools.keys()) - before)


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


def register_builtin_tools(registry: ToolRegistry, *, include_extra: bool = False) -> ToolRegistry:
    """Register the 6 lean core coding tools (plus 3 optional extra tools)."""

    def _read_file(args: Dict[str, Any], base_dir: str) -> str:
        p = _resolve_path(str(args.get("path", "")), base_dir)
        if not p.exists():
            return json.dumps({"error": f"File not found: {p}"})
        if p.is_dir():
            return json.dumps({"error": f"Path is a directory, use list_dir: {p}"})
        text = p.read_text(encoding="utf-8", errors="replace")
        lines = text.splitlines()
        start, end = args.get("start_line"), args.get("end_line")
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
        cur = p.read_text(encoding="utf-8", errors="replace")
        if old_t not in cur:
            return json.dumps({"error": f"old_text not found in {p}"})
        count = cur.count(old_t)
        p.write_text(cur.replace(old_t, new_t, 1), encoding="utf-8")
        return json.dumps({"ok": True, "path": str(p), "replacements": 1, "matches_found": count})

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
            cmd.extend([pattern, str(root)])
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=20)
            out = (proc.stdout or "").strip()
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
        timeout_s = max(1, min(300, int(args.get("timeout") or 60)))
        proc = subprocess.run(
            ["/bin/bash", "-lc", command],
            cwd=workdir,
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
        return json.dumps(
            {
                "exit_code": int(proc.returncode),
                "stdout": _truncate(proc.stdout or "", 10000),
                "stderr": _truncate(proc.stderr or "", 4000),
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
            description="Replace an exact text occurrence in an existing file.",
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string", "description": "Target file path."},
                    "old_text": {"type": "string", "description": "Exact substring to find."},
                    "new_text": {"type": "string", "description": "Replacement text."},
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
            description="Execute a local shell command via bash and return stdout, stderr, and exit_code.",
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
