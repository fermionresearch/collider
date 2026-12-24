"""Upgrade in place (`collider update`, `fermion update`) and a once-a-day check for a newer release.

Standard library only. The package upgraded is the one this code was installed with: `fermion-research` when it runs
from inside it (fermion._collider), else `fermion-collider`. The upgrade uses the tool that installed it: pip in this
interpreter's environment, pipx, or `uv tool`. Where an upgrade cannot be done safely from here (a system Python
managed by the OS, no pip), it prints the command to run instead.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
import sysconfig
import time
import urllib.request
from pathlib import Path
from typing import List, Optional, Tuple

CHECK_EVERY_S = 24 * 3600


def package_name() -> str:
    return "fermion-research" if (__package__ or __name__).startswith("fermion.") else "fermion-collider"


def installed_version(pkg: Optional[str] = None) -> str:
    pkg = pkg or package_name()
    try:
        from importlib.metadata import version

        return version(pkg)
    except Exception:
        return "?"


def _vkey(v: str) -> tuple:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def _cache_file() -> Path:
    home = Path(os.environ.get("FERMION_HOME", "") or (Path.home() / ".fermion")).expanduser()
    return home / "update_check.json"


def check_disabled() -> bool:
    off = ("1", "true", "yes")
    return (os.environ.get("FERMION_NO_UPDATE_CHECK", "").strip().lower() in off
            or os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in off)


def latest_version(pkg: Optional[str] = None, use_cache: bool = True, timeout: float = 3.0) -> Optional[str]:
    """The newest release on PyPI (asked at most once a day and cached; None when unknown or switched off)."""
    pkg = pkg or package_name()
    if check_disabled():
        return None
    cf = _cache_file()
    data: dict = {}
    try:
        data = json.loads(cf.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    ent = data.get(pkg) or {}
    if use_cache and ent.get("latest") and time.time() - float(ent.get("t", 0)) < CHECK_EVERY_S:
        return str(ent["latest"])
    try:
        req = urllib.request.Request(f"https://pypi.org/pypi/{pkg}/json", headers={"User-Agent": "fermion-update-check"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            latest = str(json.loads(r.read().decode("utf-8"))["info"]["version"])
    except Exception:
        return str(ent["latest"]) if ent.get("latest") else None
    try:
        data[pkg] = {"latest": latest, "t": time.time()}
        cf.parent.mkdir(parents=True, exist_ok=True)
        cf.write_text(json.dumps(data), encoding="utf-8")
    except Exception:
        pass
    return latest


def newer_note(pkg: Optional[str] = None) -> Optional[str]:
    """One line when PyPI has a newer release than the one installed (for --version), else None. Never raises."""
    try:
        pkg = pkg or package_name()
        cur, new = installed_version(pkg), latest_version(pkg)
        if new and cur != "?" and _vkey(new) > _vkey(cur):
            cmd = "fermion update" if pkg == "fermion-research" else "collider update"
            return f"{pkg} {new} is available (installed: {cur}). Run: {cmd}"
    except Exception:
        pass
    return None


def _externally_managed() -> bool:
    if sys.prefix != getattr(sys, "base_prefix", sys.prefix):
        return False  # a virtual environment
    try:
        return (Path(sysconfig.get_paths()["stdlib"]) / "EXTERNALLY-MANAGED").exists()
    except Exception:
        return False


def _has_pip() -> bool:
    try:
        r = subprocess.run([sys.executable, "-m", "pip", "--version"], capture_output=True, text=True, timeout=60)
        return r.returncode == 0
    except Exception:
        return False


def _in_user_site() -> bool:
    try:
        import site

        here = Path(__file__).resolve()
        return Path(site.getusersitepackages()).resolve() in here.parents
    except Exception:
        return False


def plan(pkg: Optional[str] = None) -> Tuple[Optional[List[str]], str, str]:
    """(command to run or None, how it was installed, the command to show when it cannot run here)."""
    pkg = pkg or package_name()
    prefix = Path(sys.prefix).resolve()
    parts = [p.lower() for p in prefix.parts]
    if "pipx" in parts and "venvs" in parts:
        cmd = ["pipx", "upgrade", pkg]
        return (cmd if shutil.which("pipx") else None), "pipx", " ".join(cmd)
    uv_tools = os.environ.get("UV_TOOL_DIR") or ""
    if ("uv" in parts and "tools" in parts) or (uv_tools and str(prefix).startswith(str(Path(uv_tools).resolve()))):
        cmd = ["uv", "tool", "upgrade", pkg]
        return (cmd if shutil.which("uv") else None), "uv tool", " ".join(cmd)
    show = f'"{sys.executable}" -m pip install -U {pkg}'
    if _externally_managed():
        return None, "a system Python managed by the operating system", (
            f"pipx install {pkg}   (or create a virtual environment: python3 -m venv ~/.venvs/fermion && "
            f"~/.venvs/fermion/bin/pip install {pkg})")
    if _has_pip():
        cmd = [sys.executable, "-m", "pip", "install", "-U", pkg]
        if _in_user_site():
            cmd.insert(5, "--user")
        return cmd, "pip", " ".join(cmd)
    if shutil.which("uv"):
        cmd = ["uv", "pip", "install", "--python", sys.executable, "-U", pkg]
        return cmd, "uv pip", " ".join(cmd)
    return None, "an environment without pip", show


def _running_servers() -> List[dict]:
    """Neutrino-2 servers on this machine (pid, port, version), best effort."""
    out: List[dict] = []
    seen = set()
    cands: List[Tuple[str, int, Optional[int]]] = []
    try:
        from fermion._neutrino2.platform_check import _running_servers as rs  # type: ignore

        for s in rs():
            cands.append((s.get("host", "127.0.0.1"), int(s["port"]), s.get("pid")))
    except Exception:
        pass
    cands.append(("127.0.0.1", 8000, None))
    for host, port, pid in cands:
        if (host, port) in seen:
            continue
        seen.add((host, port))
        try:
            with urllib.request.urlopen(f"http://{host}:{port}/health", timeout=2) as r:
                h = json.loads(r.read().decode("utf-8"))
        except Exception:
            continue
        if str(h.get("model", "")).startswith("neutrino"):
            out.append({"port": port, "pid": h.get("pid") or pid, "version": h.get("version", "?")})
    return out


def run_update(pkg: Optional[str] = None, dry_run: bool = False) -> int:
    pkg = pkg or package_name()
    old = installed_version(pkg)
    new = latest_version(pkg, use_cache=False) if not check_disabled() else None
    print(f"{pkg} {old} is installed" + (f"; the latest release is {new}." if new else "."), flush=True)
    if new and old != "?" and _vkey(new) <= _vkey(old):
        print("Already up to date.")
        return 0
    cmd, how, show = plan(pkg)
    if cmd is None:
        print(f"This copy was installed with {how}, so it is not upgraded from here. Run:\n  {show}")
        return 1
    servers = _running_servers()
    for s in servers:
        print(f"Note: a Neutrino-2 server is running (pid {s['pid']}, port {s['port']}, version {s['version']}). It keeps "
              f"running the version it started with until you restart it (stop it with Ctrl-C, then start "
              f"`fermion serve neutrino-2` again).", flush=True)
    print(f"Upgrading with {how}: {' '.join(cmd)}", flush=True)
    if dry_run:
        return 0
    try:
        rc = subprocess.call(cmd)
    except OSError as exc:
        print(f"Could not run {cmd[0]} ({exc}). Run:\n  {show}")
        return 1
    if rc != 0:
        print(f"The upgrade did not finish (exit code {rc}). Run:\n  {show}")
        return rc
    try:
        r = subprocess.run([sys.executable, "-c", f"from importlib.metadata import version; print(version('{pkg}'))"],
                           capture_output=True, text=True, timeout=60)
        now = r.stdout.strip() or "?"
    except Exception:
        now = "?"
    print(f"{pkg} {old} -> {now}")
    if servers:
        print("Restart the running server to use the new version.")
    return 0
