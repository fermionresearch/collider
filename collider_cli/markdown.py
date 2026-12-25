"""Zero-dependency incremental ANSI Markdown renderer for streamed CLI output."""
from __future__ import annotations

import re
from typing import Callable, Optional

from .theme import Theme

BOLD = "\033[1m"
DIM = "\033[2m"
ITALIC = "\033[3m"
CYAN = "\033[36m"
BRIGHT_CYAN = "\033[1;36m"
YELLOW = "\033[33m"
RESET = "\033[0m"

_FENCE_RE = re.compile(r"^(\s*)```([A-Za-z0-9_.+-]*)\s*$")
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
_BULLET_RE = re.compile(r"^(\s*)([-*+])\s+(.*)$")
_CODE_SPAN_RE = re.compile(r"`([^`\n]+)`")
_BOLD_RE = re.compile(r"\*\*([^\n*]+(?:\*(?!\*)[^\n*]*)*)\*\*")


def _render_inline(text: str, *, inline_code: str = CYAN) -> str:
    """Apply lightweight ANSI styling to inline `code` and **bold** spans."""
    slots: list[str] = []

    def _hold_code(m: re.Match[str]) -> str:
        idx = len(slots)
        slots.append(f"{inline_code}{m.group(1)}{RESET}" if inline_code else m.group(1))
        return f"\x00CODE{idx}\x00"

    work = _CODE_SPAN_RE.sub(_hold_code, text)
    work = _BOLD_RE.sub(lambda m: f"{BOLD}{m.group(1)}{RESET}", work)
    for idx, styled in enumerate(slots):
        work = work.replace(f"\x00CODE{idx}\x00", styled)
    return work


class MarkdownStreamer:
    """Line-buffered streaming Markdown-to-ANSI renderer (passthrough when disabled)."""

    def __init__(self, write_fn: Callable[[str], None], *, enabled: bool = True, theme: Optional[Theme] = None):
        self._write = write_fn
        self.enabled = bool(enabled)
        self._theme = theme
        self._buf = ""
        self._in_code = False
        self._code_indent = ""
        self.ended_with_newline = True

    def _render_line(self, line: str) -> str:
        th = self._theme
        dim_c = th.muted if th and th.name != "default" else DIM
        code_c = th.code if th and th.name != "default" else YELLOW
        head_c = th.heading if th and th.name != "default" else BRIGHT_CYAN
        bul_c = th.bullet if th and th.name != "default" else CYAN
        inline_c = th.accent if th and th.name != "default" else CYAN

        m_fence = _FENCE_RE.match(line)
        if m_fence:
            indent, lang = m_fence.group(1), m_fence.group(2)
            if not self._in_code:
                self._in_code = True
                self._code_indent = indent
                hdr = f"┌─ {lang} " if lang else "┌─"
                return f"{indent}{dim_c}{hdr}{'─' * max(4, 36 - len(hdr))}{RESET}"
            self._in_code = False
            out = f"{self._code_indent}{dim_c}└{'─' * 37}{RESET}"
            self._code_indent = ""
            return out

        if self._in_code:
            return f"{self._code_indent}{dim_c}│{RESET} {code_c}{line}{RESET}" if code_c else f"{self._code_indent}{dim_c}│{RESET} {line}"

        m_head = _HEADING_RE.match(line)
        if m_head:
            level = len(m_head.group(1))
            title = _render_inline(m_head.group(2), inline_code=inline_c)
            color = head_c if level <= 2 else BOLD
            return f"{color}{title}{RESET}"

        m_bul = _BULLET_RE.match(line)
        if m_bul:
            indent, _mark, rest = m_bul.group(1), m_bul.group(2), m_bul.group(3)
            return f"{indent}{bul_c}•{RESET} {_render_inline(rest, inline_code=inline_c)}"

        return _render_inline(line, inline_code=inline_c)

    def feed(self, chunk: str) -> None:
        if not chunk:
            return
        if not self.enabled:
            self._write(chunk)
            self.ended_with_newline = chunk.endswith("\n")
            return
        self._buf += chunk
        while "\n" in self._buf:
            line, self._buf = self._buf.split("\n", 1)
            self._write(self._render_line(line) + "\n")
            self.ended_with_newline = True

    def flush(self) -> None:
        if not self.enabled or not self._buf:
            return
        self._write(self._render_line(self._buf))
        self.ended_with_newline = False
        self._buf = ""
