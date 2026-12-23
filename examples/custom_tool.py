"""Example custom Python tool plugin for Fermion Collider.

Usage:
  collider --tool-module examples/custom_tool.py "Compute the SHA-256 of README.md"
  collider tools --tool-module examples/custom_tool.py
"""
from __future__ import annotations

import hashlib
from pathlib import Path

from collider_cli.tools import ToolRegistry


def register_tools(registry: ToolRegistry) -> None:
    """Called automatically by `collider --tool-module examples/custom_tool.py`."""

    @registry.tool(
        name="file_sha256",
        description="Compute the SHA-256 checksum and byte size of a local file.",
    )
    def file_sha256(path: str, base_dir: str = ".") -> dict:
        p = Path(path).expanduser()
        if not p.is_absolute():
            p = Path(base_dir) / p
        p = p.resolve()
        if not p.is_file():
            return {"error": f"File not found: {p}"}
        h = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        return {"path": str(p), "bytes": p.stat().st_size, "sha256": h.hexdigest()}

    @registry.tool(
        name="word_stats",
        description="Count lines, words, and characters in a text string.",
    )
    def word_stats(text: str) -> dict:
        return {
            "lines": len(text.splitlines()),
            "words": len(text.split()),
            "chars": len(text),
        }
