"""Persistent configuration and project instructions loader for Fermion Collider (stdlib only)."""
from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

PROJECT_INSTRUCTION_FILES = ("COLLIDER.md", "AGENTS.md", "CLAUDE.md")
DEFAULT_MAX_INSTRUCTION_BYTES = 12 * 1024
_ENV_PLACEHOLDER_RE = re.compile(r"\$\{([A-Za-z_][A-Za-z0-9_]*)\}")
_SAFE_CMD_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")

KNOWN_CONFIG_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "kv",
        "ctx",
        "no_spec",
        "low_vram",
        "no_autostart",
        "unload_on_exit",
        "strata_profile",
        "effort",
        "temp",
        "top_p",
        "max_tokens",
        "max_steps",
        "show_thinking",
        "show_diff",
        "raw_output",
        "auto_compact_pct",
        "bell_after_s",
        "theme",
        "search_url",
        "test_cmd",
        "all_tools",
        "approval",
        "allow_outside_workspace",
        "tool_modules",
        "mcp_config",
        "project_instructions",
        "profiles",
        "default_profile",
    }
)

PROFILE_KEYS = frozenset(
    {
        "base_url",
        "api_key",
        "model",
        "kv",
        "ctx",
        "no_spec",
        "low_vram",
        "no_autostart",
        "unload_on_exit",
        "strata_profile",
        "effort",
        "temp",
        "top_p",
        "max_tokens",
        "max_steps",
        "show_thinking",
        "show_diff",
        "raw_output",
        "auto_compact_pct",
        "bell_after_s",
        "theme",
        "search_url",
        "test_cmd",
        "all_tools",
        "approval",
        "allow_outside_workspace",
    }
)


def _expand_env_str(value: str) -> str:
    return _ENV_PLACEHOLDER_RE.sub(lambda m: os.environ.get(m.group(1), m.group(0)), value)


@dataclass(frozen=True)
class CustomCommand:
    """User- or project-defined `/command` backed by a Markdown prompt template."""

    name: str  # without leading slash, e.g. "review"
    description: str
    template: str
    source: str  # "user" or "project"
    path: str

    def render(self, arguments: str = "") -> str:
        arg_str = (arguments or "").strip()
        if "$ARGUMENTS" in self.template:
            return self.template.replace("$ARGUMENTS", arg_str).strip()
        if arg_str:
            return f"{self.template.strip()}\n\n{arg_str}"
        return self.template.strip()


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
        if k == "api_key" and isinstance(v, str):
            out[k] = _expand_env_str(v)
        elif k == "profiles" and isinstance(v, dict):
            cleaned_profiles: Dict[str, Dict[str, Any]] = {}
            for pname, pval in v.items():
                if not isinstance(pname, str) or not pname.strip() or not isinstance(pval, dict):
                    continue
                pdict: Dict[str, Any] = {}
                for pk, pv in pval.items():
                    if pk not in PROFILE_KEYS:
                        continue
                    pdict[pk] = _expand_env_str(pv) if pk == "api_key" and isinstance(pv, str) else pv
                if pdict:
                    cleaned_profiles[pname.strip()] = pdict
            out[k] = cleaned_profiles
        elif k == "mcp_config" and isinstance(v, str) and v.strip():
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
        if "profiles" in merged and "profiles" in proj:
            merged_profiles = dict(merged["profiles"])
            for pname, pval in proj["profiles"].items():
                base_p = dict(merged_profiles.get(pname) or {})
                base_p.update(pval)
                merged_profiles[pname] = base_p
            proj = dict(proj, profiles=merged_profiles)
        merged.update(proj)
    return merged


def load_profiles(
    cwd: Optional[str | Path] = None,
    *,
    warn: Optional[Callable[[str], None]] = None,
) -> Dict[str, Dict[str, Any]]:
    """Return merged named backend profiles from user and project config files."""
    cfg = load_config(cwd, warn=warn)
    profs = cfg.get("profiles")
    return dict(profs) if isinstance(profs, dict) else {}


def _parse_frontmatter(raw: str) -> Tuple[Dict[str, str], str]:
    """Parse lightweight YAML frontmatter (`name`, `description`, including multi-line `>`/`|`)."""
    meta: Dict[str, str] = {}
    body = raw
    if not raw.startswith("---"):
        return meta, body
    lines = raw.splitlines()
    end_idx = None
    for idx in range(1, len(lines)):
        if lines[idx].strip() == "---":
            end_idx = idx
            break
    if end_idx is None:
        return meta, body

    cur_key: Optional[str] = None
    cur_vals: List[str] = []

    def _flush() -> None:
        nonlocal cur_key, cur_vals
        if cur_key is not None:
            joined = " ".join(v.strip() for v in cur_vals if v.strip()).strip()
            if joined:
                meta[cur_key] = joined
        cur_key = None
        cur_vals = []

    for fline in lines[1:end_idx]:
        if cur_key is not None and (fline.startswith(" ") or fline.startswith("\t") or not fline.strip()):
            if fline.strip():
                cur_vals.append(fline.strip())
            continue
        _flush()
        if ":" not in fline:
            continue
        fk, fv = fline.split(":", 1)
        key = fk.strip().lower()
        val = fv.strip()
        if val in (">", "|", ">-", "|-"):
            cur_key = key
            cur_vals = []
        else:
            val = val.strip("\"'")
            if val:
                meta[key] = val
    _flush()
    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def _parse_command_template(path: Path) -> Tuple[str, str]:
    """Parse optional YAML frontmatter (`description: ...`) or leading `# Heading` from a `.md` template."""
    raw = path.read_text(encoding="utf-8", errors="replace").strip()
    if not raw:
        return "", ""
    meta, body = _parse_frontmatter(raw)
    desc = " ".join(meta.get("description", "").split())
    if len(desc) > 96:
        desc = desc[:93].rstrip() + "..."
    if not desc:
        for ln in body.splitlines():
            s = ln.strip()
            if s:
                desc = s.lstrip("#").strip()[:72]
                break
    return desc or f"Run custom template {path.name}", body


_SKILL_SKIP_DIRS = frozenset({".git", "node_modules", "__pycache__", ".venv", "venv"})


def _discover_skill_files(base_dir: Path, max_depth: int = 3) -> List[Path]:
    """Find `SKILL.md` files under `base_dir` up to `max_depth` levels deep.

    Supports both flat layouts (`skills/<name>/SKILL.md`) and cloned GitHub skill
    repositories (`skills/<repo>/skills/<name>/SKILL.md`).
    """
    if not base_dir.is_dir():
        return []
    found: List[Path] = []

    def _walk(cur: Path, depth: int) -> None:
        if depth > max_depth:
            return
        try:
            entries = sorted(cur.iterdir(), key=lambda p: p.name.lower())
        except OSError:
            return
        for entry in entries:
            if entry.is_file() and entry.name == "SKILL.md" and depth >= 1:
                found.append(entry)
            elif entry.is_dir() and not entry.name.startswith(".") and entry.name not in _SKILL_SKIP_DIRS:
                _walk(entry, depth + 1)

    _walk(base_dir, 0)
    return found


def _skill_command_name(skill_path: Path, meta: Dict[str, str]) -> Optional[str]:
    for cand in (meta.get("name", ""), skill_path.parent.name):
        cleaned = re.sub(r"[\s.]+", "-", cand.strip().lower()).strip("-")
        if cleaned and _SAFE_CMD_NAME_RE.match(cleaned):
            return cleaned
    return None


def load_custom_commands(cwd: Optional[str | Path] = None) -> Dict[str, CustomCommand]:
    """Discover custom `/command` Markdown templates and `SKILL.md` skills from user and project folders.

    Search order (later overrides earlier):
      1. `~/.config/collider/skills/**/SKILL.md`
      2. `~/.config/collider/commands/*.md`
      3. `<git-root>/.collider/skills/**/SKILL.md`
      4. `<git-root>/.collider/commands/*.md`
      5. `<cwd>/.collider/skills/**/SKILL.md` and `<cwd>/.collider/commands/*.md`
    """
    cfg_root = user_config_path().parent
    work = Path(cwd or os.getcwd()).expanduser().resolve()
    root = find_repo_root(work)

    scopes: List[Tuple[str, Path, Path]] = [
        ("user", cfg_root / "skills", cfg_root / "commands"),
    ]
    if root is not None and root != work:
        scopes.append(("project", root / ".collider" / "skills", root / ".collider" / "commands"))
    scopes.append(("project", work / ".collider" / "skills", work / ".collider" / "commands"))

    out: Dict[str, CustomCommand] = {}
    for scope, skills_dir, cmds_dir in scopes:
        skill_source = "skill" if scope == "user" else "project skill"
        for smd in _discover_skill_files(skills_dir):
            try:
                raw = smd.read_text(encoding="utf-8", errors="replace").strip()
            except OSError:
                continue
            if not raw:
                continue
            meta, body = _parse_frontmatter(raw)
            if not body:
                continue
            name = _skill_command_name(smd, meta)
            if not name:
                continue
            desc = " ".join(meta.get("description", "").split())
            if len(desc) > 96:
                desc = desc[:93].rstrip() + "..."
            if not desc:
                for ln in body.splitlines():
                    s = ln.strip()
                    if s:
                        desc = s.lstrip("#").strip()[:72]
                        break
            out[name] = CustomCommand(
                name=name,
                description=desc or f"Run skill {name}",
                template=body,
                source=skill_source,
                path=str(smd.resolve()),
            )

        if not cmds_dir.is_dir():
            continue
        try:
            entries = sorted(cmds_dir.glob("*.md"), key=lambda p: p.name.lower())
        except OSError:
            continue
        for md in entries:
            if not md.is_file():
                continue
            stem = md.stem.strip().lower()
            if not _SAFE_CMD_NAME_RE.match(stem):
                continue
            try:
                desc, body = _parse_command_template(md)
            except OSError:
                continue
            if not body:
                continue
            out[stem] = CustomCommand(
                name=stem,
                description=desc,
                template=body,
                source=scope,
                path=str(md.resolve()),
            )
    return out


def load_project_instructions(
    cwd: Optional[str | Path] = None,
    *,
    max_bytes: int = DEFAULT_MAX_INSTRUCTION_BYTES,
) -> Tuple[str, List[str]]:
    """Discover global (`~/.config/collider/COLLIDER.md`) and project (`COLLIDER.md`, `AGENTS.md`, `CLAUDE.md`) rules.

    Checks user global `COLLIDER.md`, enclosing git repo root (if inside a git repo), and `cwd`,
    loading at most one matching file per project directory in priority order. Returns `(combined_text, loaded_paths)`.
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

    def _add_file(picked: Path, *, is_global: bool = False) -> None:
        nonlocal used
        real = str(picked.resolve())
        if real in seen_real:
            return
        seen_real.add(real)
        try:
            text = picked.read_text(encoding="utf-8", errors="replace").strip()
        except OSError:
            return
        if not text:
            return
        if is_global:
            try:
                rel_home = picked.resolve().relative_to(Path.home().resolve())
                label = f"~/{rel_home.as_posix()}"
            except ValueError:
                label = str(picked)
        else:
            try:
                label = os.path.relpath(picked, work)
                if label.startswith(".."):
                    label = str(picked)
            except ValueError:
                label = str(picked)
        remaining = budget - used
        if remaining <= 0:
            return
        encoded = text.encode("utf-8")
        if len(encoded) > remaining:
            text = encoded[:remaining].decode("utf-8", errors="ignore").rstrip()
            text += "\n[... truncated to fit project instruction budget ...]"
            used = budget
        else:
            used += len(encoded)
        heading = "Global instructions" if is_global else "Project instructions"
        sections.append(f"## {heading} ({label})\n{text}")
        loaded.append(label)

    global_inst = user_config_path().parent / "COLLIDER.md"
    if global_inst.is_file():
        _add_file(global_inst, is_global=True)

    for d in search_dirs:
        picked: Optional[Path] = None
        for fname in PROJECT_INSTRUCTION_FILES:
            cand = d / fname
            if cand.is_file():
                picked = cand
                break
        if picked is not None:
            _add_file(picked, is_global=False)

    return "\n\n".join(sections), loaded


def save_user_config_updates(updates: Dict[str, Any]) -> Path:
    """Merge `updates` into the user's `config.json` atomically while preserving existing settings."""
    import tempfile

    cfg_path = user_config_path()
    existing: Dict[str, Any] = {}
    if cfg_path.is_file():
        try:
            raw = json.loads(cfg_path.read_text(encoding="utf-8"))
            if isinstance(raw, dict):
                existing = raw
        except (OSError, json.JSONDecodeError, UnicodeDecodeError):
            existing = {}
    for k, v in updates.items():
        if k in KNOWN_CONFIG_KEYS:
            existing[k] = v
    cfg_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(existing, ensure_ascii=False, indent=2) + "\n"
    fd, tmp_name = tempfile.mkstemp(prefix=".config.", suffix=".tmp", dir=str(cfg_path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        os.replace(tmp_name, cfg_path)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    return cfg_path
