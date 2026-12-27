"""JSON session persistence (`/save`, `/resume`, `/sessions`, `--continue`) for Fermion Collider."""
from __future__ import annotations

import datetime
import json
import os
import re
import tempfile
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

SESSION_SCHEMA_VERSION = 1
_SAFE_ID_RE = re.compile(r"[^A-Za-z0-9._-]+")
DEFAULT_MAX_UNNAMED_SESSIONS = 100
DEFAULT_MAX_UNNAMED_BYTES = 50 * 1024 * 1024  # 50 MiB across unnamed autosaved sessions
_STALE_TMP_AGE_S = 3600.0


def fermion_home() -> Path:
    env = os.environ.get("FERMION_HOME", "").strip()
    return Path(env).expanduser() if env else (Path.home() / ".fermion")


def sessions_dir() -> Path:
    return fermion_home() / "sessions"


def history_file() -> Path:
    return fermion_home() / "collider_history"


def _utc_now() -> str:
    return datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _new_session_id() -> str:
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    return f"{stamp}-{uuid.uuid4().hex[:6]}"


def _sanitize_id(raw: str) -> str:
    cleaned = _SAFE_ID_RE.sub("-", raw.strip()).strip(".-")
    return cleaned[:80] or _new_session_id()


def _content_to_text(content: Any) -> str:
    """Render string or OpenAI multi-part content list cleanly as readable text."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: List[str] = []
        img_count = 0
        for item in content:
            if isinstance(item, dict):
                if item.get("type") == "text":
                    parts.append(str(item.get("text") or ""))
                elif item.get("type") == "image_url":
                    img_count += 1
            elif isinstance(item, str):
                parts.append(item)
        if img_count:
            parts.append(f"[{img_count} image{'s' if img_count != 1 else ''} attached]")
        return "\n".join(p for p in parts if p).strip()
    return str(content or "")


def _first_user_preview(messages: List[Dict[str, Any]], limit: int = 72) -> str:
    for m in messages:
        if m.get("role") == "user":
            txt = " ".join(_content_to_text(m.get("content")).split())
            if txt:
                return txt if len(txt) <= limit else txt[: limit - 3] + "..."
    return "(empty)"


def _turn_count(messages: List[Dict[str, Any]]) -> int:
    return sum(1 for m in messages if m.get("role") == "user")


def save_session(
    messages: List[Dict[str, Any]],
    *,
    cwd: str,
    model: str,
    effort: str = "medium",
    name: Optional[str] = None,
    session_id: Optional[str] = None,
    created_at: Optional[str] = None,
) -> Dict[str, Any]:
    """Save a session atomically to `$FERMION_HOME/sessions/<id>.json`."""
    sdir = sessions_dir()
    sdir.mkdir(parents=True, exist_ok=True)
    sid = _sanitize_id(session_id) if session_id else _new_session_id()
    now = _utc_now()
    record: Dict[str, Any] = {
        "version": SESSION_SCHEMA_VERSION,
        "id": sid,
        "name": (name.strip()[:80] if isinstance(name, str) and name.strip() else None),
        "cwd": os.path.realpath(cwd),
        "model": model,
        "effort": effort,
        "created_at": created_at or now,
        "updated_at": now,
        "messages": list(messages),
    }
    target = sdir / f"{sid}.json"
    raw = json.dumps(record, ensure_ascii=False, indent=2)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{sid}.", suffix=".tmp", dir=str(sdir))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(raw)
        os.replace(tmp_name, target)
    except BaseException:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise
    try:
        prune_sessions(keep_ids=(sid,))
    except OSError:
        pass
    return record


def prune_sessions(
    *,
    max_unnamed: int = DEFAULT_MAX_UNNAMED_SESSIONS,
    max_bytes: int = DEFAULT_MAX_UNNAMED_BYTES,
    keep_ids: Optional[Sequence[str]] = None,
    stale_tmp_age_s: float = _STALE_TMP_AGE_S,
) -> Dict[str, int]:
    """Enforce bounded disk usage on `$FERMION_HOME/sessions/`.

    - Always preserves explicitly named sessions (`/save <name>`) and any ID in `keep_ids`.
    - Keeps up to `max_unnamed` newest unnamed sessions AND caps their combined size at `max_bytes`.
    - Removes orphaned `.*.tmp` files older than `stale_tmp_age_s`.
    """
    sdir = sessions_dir()
    if not sdir.is_dir():
        return {"removed": 0, "freed_bytes": 0, "removed_tmp": 0, "kept_named": 0, "kept_unnamed": 0}

    removed_tmp = 0
    now_ts = time.time()
    for tp in sdir.glob(".*.tmp"):
        try:
            if (now_ts - tp.stat().st_mtime) >= float(stale_tmp_age_s):
                tp.unlink()
                removed_tmp += 1
        except OSError:
            pass

    max_u = max(0, int(max_unnamed))
    max_b = max(0, int(max_bytes))
    json_files: List[tuple[Path, int]] = []
    total_bytes = 0
    for p in sdir.glob("*.json"):
        try:
            sz = p.stat().st_size
        except OSError:
            continue
        json_files.append((p, sz))
        total_bytes += sz

    # Fast path: when well within both limits (and caller isn't pruning down to 0), skip JSON reads.
    if max_u > 0 and len(json_files) <= max_u and total_bytes <= max_b:
        return {
            "removed": 0,
            "freed_bytes": 0,
            "removed_tmp": removed_tmp,
            "kept_named": 0,
            "kept_unnamed": len(json_files),
        }

    protected = {str(k) for k in (keep_ids or ()) if k}
    named_count = 0
    unnamed: List[tuple[str, str, Path, int]] = []
    for p, sz in json_files:
        data = _read_session_file(p)
        if data is None:
            continue
        sid = str(data.get("id") or p.stem)
        if data.get("name"):
            named_count += 1
            continue
        updated = str(data.get("updated_at") or "")
        unnamed.append((updated, sid, p, sz))

    unnamed.sort(key=lambda item: (item[0], item[1]), reverse=True)
    kept_unnamed = 0
    kept_bytes = 0
    removed = 0
    freed_bytes = 0
    for _updated, sid, p, sz in unnamed:
        if sid in protected:
            kept_unnamed += 1
            kept_bytes += sz
            continue
        over_count = kept_unnamed >= max_u
        over_bytes = max_b > 0 and (kept_bytes + sz) > max_b
        if over_count or over_bytes:
            try:
                p.unlink()
                removed += 1
                freed_bytes += sz
            except OSError:
                kept_unnamed += 1
                kept_bytes += sz
        else:
            kept_unnamed += 1
            kept_bytes += sz

    return {
        "removed": removed,
        "freed_bytes": freed_bytes,
        "removed_tmp": removed_tmp,
        "kept_named": named_count,
        "kept_unnamed": kept_unnamed,
    }


def _read_session_file(path: Path) -> Optional[Dict[str, Any]]:
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("messages"), list):
        return None
    data.setdefault("id", path.stem)
    return data


def list_sessions(
    *,
    cwd: Optional[str] = None,
    limit: int = 20,
) -> List[Dict[str, Any]]:
    """Return saved session summaries sorted newest-first."""
    sdir = sessions_dir()
    if not sdir.is_dir():
        return []
    want_cwd = os.path.realpath(cwd) if cwd else None
    rows: List[Dict[str, Any]] = []
    for p in sdir.glob("*.json"):
        data = _read_session_file(p)
        if data is None:
            continue
        scwd = os.path.realpath(str(data.get("cwd") or "")) if data.get("cwd") else ""
        if want_cwd and scwd != want_cwd:
            continue
        msgs = data.get("messages") or []
        rows.append(
            {
                "id": str(data.get("id") or p.stem),
                "name": data.get("name"),
                "cwd": scwd,
                "model": str(data.get("model") or ""),
                "effort": str(data.get("effort") or "medium"),
                "created_at": str(data.get("created_at") or ""),
                "updated_at": str(data.get("updated_at") or ""),
                "turns": _turn_count(msgs),
                "messages_count": len(msgs),
                "preview": _first_user_preview(msgs),
                "path": str(p),
            }
        )
    rows.sort(key=lambda r: (r["updated_at"], r["id"]), reverse=True)
    return rows[: max(1, int(limit))]


def latest_session(cwd: Optional[str] = None) -> Optional[Dict[str, Any]]:
    """Load the most recently updated session (matching `cwd` when provided)."""
    rows = list_sessions(cwd=cwd, limit=1)
    if not rows:
        return None
    return _read_session_file(Path(rows[0]["path"]))


def search_sessions(query: str, *, cwd: Optional[str] = None, limit: int = 20) -> List[Dict[str, Any]]:
    """Case-insensitive substring search across saved session names, IDs, and message text."""
    q = (query or "").strip()
    if not q:
        return []
    q_low = q.lower()
    sdir = sessions_dir()
    if not sdir.is_dir():
        return []
    want_cwd = os.path.realpath(cwd) if cwd else None
    matches: List[Dict[str, Any]] = []
    for p in sdir.glob("*.json"):
        data = _read_session_file(p)
        if data is None:
            continue
        rec_cwd = str(data.get("cwd") or "")
        if want_cwd and rec_cwd and os.path.realpath(rec_cwd) != want_cwd:
            continue
        msgs = data.get("messages") or []
        snippet = ""
        name_s = str(data.get("name") or "")
        id_s = str(data.get("id") or p.stem)
        if q_low in name_s.lower() or q_low in id_s.lower():
            snippet = _first_user_preview(msgs)
        else:
            for m in msgs:
                if not isinstance(m, dict) or m.get("role") == "system":
                    continue
                txt = " ".join(_content_to_text(m.get("content")).split())
                pos = txt.lower().find(q_low)
                if pos != -1:
                    start = max(0, pos - 28)
                    end = min(len(txt), pos + len(q) + 52)
                    prefix = "…" if start > 0 else ""
                    suffix = "…" if end < len(txt) else ""
                    snippet = f"{prefix}{txt[start:end]}{suffix}"
                    break
        if not snippet:
            continue
        matches.append(
            {
                "id": id_s,
                "name": data.get("name"),
                "cwd": rec_cwd,
                "model": data.get("model"),
                "updated_at": str(data.get("updated_at") or ""),
                "turns": _turn_count(msgs),
                "snippet": snippet,
                "path": str(p),
            }
        )
    matches.sort(key=lambda r: (r["updated_at"], r["id"]), reverse=True)
    return matches[: max(1, int(limit))]


def load_session(ref: str, *, cwd: Optional[str] = None) -> Dict[str, Any]:
    """Load a saved session by exact id, unique id prefix, or name."""
    key = (ref or "").strip()
    if not key:
        raise RuntimeError("Session name or ID is required.")
    sdir = sessions_dir()
    if not sdir.is_dir():
        raise RuntimeError(f"No saved sessions found (looking for {key!r}).")

    # 1. Direct filename match by sanitized ID
    direct = sdir / f"{_sanitize_id(key)}.json"
    if direct.is_file():
        data = _read_session_file(direct)
        if data is not None:
            return data

    # 2. Scan all sessions for exact name match, then unique ID prefix match
    all_records: List[Dict[str, Any]] = []
    for p in sdir.glob("*.json"):
        data = _read_session_file(p)
        if data is not None:
            all_records.append(data)
    all_records.sort(key=lambda d: (str(d.get("updated_at") or ""), str(d.get("id") or "")), reverse=True)

    want_cwd = os.path.realpath(cwd) if cwd else None
    name_hits = [d for d in all_records if str(d.get("name") or "").lower() == key.lower()]
    if name_hits:
        if want_cwd:
            local = [d for d in name_hits if d.get("cwd") and os.path.realpath(str(d["cwd"])) == want_cwd]
            if local:
                return local[0]
        return name_hits[0]

    prefix_hits = [d for d in all_records if str(d.get("id") or "").startswith(key)]
    if len(prefix_hits) == 1:
        return prefix_hits[0]
    if len(prefix_hits) > 1:
        ids = ", ".join(str(d.get("id")) for d in prefix_hits[:5])
        raise RuntimeError(f"Ambiguous session prefix {key!r}; matches: {ids}")

    raise RuntimeError(f"Session not found: {key!r}. Run /sessions to list saved sessions.")


def export_session_markdown(
    messages: List[Dict[str, Any]],
    *,
    cwd: str,
    model: str,
    effort: str = "medium",
    session_name: Optional[str] = None,
    session_id: Optional[str] = None,
) -> str:
    """Format conversation history as a clean, readable Markdown transcript."""
    now = _utc_now()
    title = session_name or session_id or "Session Transcript"
    user_turns = _turn_count(messages)
    lines: List[str] = [
        f"# Fermion Collider — {title}",
        "",
        f"- **Model:** `{model}` (effort: `{effort}`)",
        f"- **Workspace:** `{os.path.realpath(cwd)}`",
        f"- **Exported:** `{now}`",
        f"- **User turns:** {user_turns}",
        "",
        "---",
        "",
    ]

    turn_no = 0
    for m in messages:
        role = str(m.get("role") or "")
        if role == "system":
            continue
        content = _content_to_text(m.get("content")).strip()
        if role == "user":
            turn_no += 1
            lines.append(f"## Turn {turn_no} — User")
            lines.append("")
            lines.append(content or "*(empty)*")
            lines.append("")
        elif role == "assistant":
            tcs = m.get("tool_calls") or []
            if tcs:
                lines.append("### Tool Calls")
                lines.append("")
                for tc in tcs:
                    fn = tc.get("function") or {}
                    nm = str(fn.get("name") or "tool")
                    raw_args = str(fn.get("arguments") or "{}")
                    if len(raw_args) > 240:
                        raw_args = raw_args[:237] + "..."
                    lines.append(f"- `{nm}`: `{raw_args}`")
                lines.append("")
            if content:
                lines.append("### Assistant")
                lines.append("")
                lines.append(content)
                lines.append("")
        elif role == "tool":
            nm = str(m.get("name") or "tool")
            snippet = content
            if len(snippet) > 1200:
                snippet = snippet[:800] + "\n... [truncated] ...\n" + snippet[-300:]
            lines.append(f"<details><summary>Tool result: <code>{nm}</code> ({len(content)} chars)</summary>")
            lines.append("")
            lines.append("```text")
            lines.append(snippet)
            lines.append("```")
            lines.append("")
            lines.append("</details>")
            lines.append("")

    return "\n".join(lines).rstrip() + "\n"

