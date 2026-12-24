"""Persistent configuration and project instructions loader for Fermion Collider (stdlib only)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_INSTRUCTION_FILES = ("COLLIDER.md", "AGENTS.md", "CLAUDE.md")
DEFAULT_MAX_INSTRUCTION_BYTES = 12 * 1024

KNOWN_CONFIG_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "kv",
        "ctx",
        "no_spec",
        "no_autostart",
        "effort",
        "temp",
        "max_tokens",
        "max_steps",
        "show_thinking",
        "show_diff",
        "raw_output",
        "all_tools",
        "approval",
        "allow_outside_workspace",
        "tool_modules",
        "mcp_config",
        "project_instructions",
    }
)


def user_config_path() -> Path:
    """Path to the user-level config file (`$COLLIDER_CONFIG` or `~/.config/collider/config.json`)."""
    override = os.environ.get("COLLIDER_CONFIG", "").strip()
    if override:
        return Path(override).expanduser()
    xdg = os.environ.get("XDG_CONFIG_HOME", "").strip()
    base = Path(xdg).expanduser() if xdg else (Path.home() / ".config")
    return base / "collider" / "config.json"


def find_repo_root(start_dir: str | Path) -> Optional[Path]:
    """Walk upward from `start_dir` looking for `.git`; returns repo root or None."""
    cur = Path(start_dir).expanduser().resolve()
    if cur.is_file():
        cur = cur.parent
    for cand in (cur, *cur.parents):
        if (cand / ".git").exists():
            return cand
    return None


def project_config_path(cwd: str | Path) -> Optional[Path]:
    """Locate `.collider.json` in `cwd` or the enclosing git repo root."""
    cur = Path(cwd).expanduser().resolve()
    local = cur / ".collider.json"
    if local.is_file():
        return local
    root = find_repo_root(cur)
    if root is not None and root != cur:
        cand = root / ".collider.json"
        if cand.is_file():
            return cand
    return None


def _default_warn(msg: str) -> None:
    print(f"✗ {msg}", file=sys.stderr, flush=True)


def _read_config_file(path: Path, warn: Callable[[str], None]) -> Dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        warn(f"Config {path} is not valid JSON ({exc}); ignoring it")
        return {}
    except (OSError, UnicodeDecodeError) as exc:
        warn(f"Could not read config {path} ({exc}); ignoring it")
        return {}
    if not isinstance(raw, dict):
        warn(f"Config {path} must be a JSON object; ignoring it")
        return {}

    out: Dict[str, Any] = {}
    cfg_dir = path.parent
    for k, v in raw.items():
        if k not in KNOWN_CONFIG_KEYS:
            continue
        if k == "mcp_config" and isinstance(v, str) and v.strip():
            p = Path(os.path.expanduser(v.strip()))
            out[k] = str(p if p.is_absolute() else (cfg_dir / p).resolve())
        elif k == "tool_modules" and isinstance(v, list):
            resolved: List[str] = []
            for item in v:
                if not isinstance(item, str) or not item.strip():
                    continue
                s = item.strip()
                if s.endswith(".py") or "/" in s or os.sep in s:
                    p = Path(os.path.expanduser(s))
                    resolved.append(str(p if p.is_absolute() else (cfg_dir / p).resolve()))
                else:
                    resolved.append(s)
            out[k] = resolved
        else:
            out[k] = v
    return out


def load_config(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Any]:
    """Load merged user + project configuration (project overrides user)."""
    w = warn or _default_warn
    merged = _read_config_file(user_config_path(), w)
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    proj_path = project_config_path(work)
    if proj_path is not None and proj_path.resolve() != user_config_path().resolve():
        proj = _read_config_file(proj_path, w)
        if "tool_modules" in merged and "tool_modules" in proj:
            # Combine unique tool modules preserving order: user first, then project.
            combined = list(merged["tool_modules"])
            for m in proj["tool_modules"]:
                if m not in combined:
                    combined.append(m)
            proj = dict(proj, tool_modules=combined)
        merged.update(proj)
    return merged


def load_project_instructions(
    cwd: Optional[str | Path] = None,
    *,
    max_bytes: int = DEFAULT_MAX_INSTRUCTION_BYTES,
) -> Tuple[str, List[str]]:
    """Discover project instruction markdown files (`COLLIDER.md`, `AGENTS.md`, `CLAUDE.md`).

    Checks the enclosing git repo root (if inside a git repo) and `cwd`, loading at most one
    matching file per directory in priority order. Returns `(combined_text, loaded_paths)`.
    """
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)
    search_dirs: List[Path] = []
    if root is not None and root != work:
        search_dirs.append(root)
    search_dirs.append(work)

    seen_real: set[str] = set()
    sections: List[str] = []
    loaded: List[str] = []
    budget = max(512, int(max_bytes))
    used = 0

    for d in search_dirs:
        picked: Optional[Path] = None
        for fname in PROJECT_INSTRUCTION_FILES:
            cand = d / fname
            if cand.is_file():
                picked = cand
                break
        if picked is None:
            continue
        real = str(picked.resolve())
        if real in seen_real:
            continue
        seen_real.add(real)
        try:
            text = picked.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            continue
        if not text:
            continue
        try:
            label = os.path.relpath(picked, work)
            if label.startswith(".."):
                label = str(picked)
        except ValueError:
            label = str(picked)
        remaining = budget - used
        if remaining <= 0:
            break
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            text = encoded[:remaining].decode("utf-8", errors="ignore").rstrip()
            text += "\n[... truncated to fit project instruction budget ...]"
            used = budget
        else:
            used += len(encoded)
        sections.append(f"## Project instructions ({label})\n{text}")
        loaded.append(label)

    return "\n\n".join(sections), loaded
