"""Zero-dependency 24-bit TrueColor theme engine, gradient bars, and rainbow shimmer waves."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

RGB = Tuple[int, int, int]
RESET = "\033[0m"
BOLD = "\033[1m"
DIM = "\033[2m"

THEME_CHOICES = ("default", "cyberpunk", "neon", "ocean", "mono")


def rgb_code(color: RGB, *, bold: bool = False) -> str:
    r, g, b = color
    return f"\033[1;38;2;{r};{g};{b}m" if bold else f"\033[38;2;{r};{g};{b}m"


def interpolate_rgb(stops: Sequence[RGB], t: float) -> RGB:
    """Piecewise linear RGB interpolation across `stops` for `t` in `[0.0, 1.0]`."""
    if not stops:
        return (200, 200, 200)
    if len(stops) == 1:
        return stops[0]
    tc = max(0.0, min(1.0, float(t)))
    scaled = tc * (len(stops) - 1)
    idx = min(len(stops) - 2, int(scaled))
    frac = scaled - idx
    r0, g0, b0 = stops[idx]
    r1, g1, b1 = stops[idx + 1]
    return (
        int(round(r0 + (r1 - r0) * frac)),
        int(round(g0 + (g1 - g0) * frac)),
        int(round(b0 + (b1 - b0) * frac)),
    )


def gradient_text(
    text: str,
    stops: Sequence[RGB],
    *,
    color: bool = True,
    bold: bool = False,
) -> str:
    """Render `text` smoothly colored across TrueColor gradient `stops`."""
    if not color or not text or not stops:
        return text
    n = max(1, len(text) - 1)
    parts: List[str] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            parts.append(ch)
        else:
            c = interpolate_rgb(stops, i / n)
            parts.append(f"{rgb_code(c, bold=bold)}{ch}")
    parts.append(RESET)
    return "".join(parts)


def gradient_rule(
    width: int,
    stops: Sequence[RGB],
    *,
    char: str = "─",
    color: bool = True,
) -> str:
    """Render a horizontal separator rule smoothly transitioning across `stops`."""
    w = max(8, int(width))
    line = char * w
    if not color or not stops:
        return line
    n = max(1, w - 1)
    parts: List[str] = []
    # Quantize slightly across wide widths to keep escape bytes compact while staying silky smooth
    step = 1 if w <= 120 else 2
    for i in range(0, w, step):
        seg = line[i : i + step]
        c = interpolate_rgb(stops, i / n)
        parts.append(f"{rgb_code(c)}{seg}")
    parts.append(RESET)
    return "".join(parts)


def shimmer_text(
    text: str,
    step: int,
    stops: Sequence[RGB],
    *,
    base_rgb: RGB = (128, 138, 165),
    color: bool = True,
    band_width: float = 4.5,
) -> str:
    """Render `text` with a rainbow/accent highlight wave sweeping smoothly back and forth."""
    if not color or not text or not stops:
        return text
    n = len(text)
    if n <= 1:
        return f"{rgb_code(stops[0], bold=True)}{text}{RESET}"
    # Smooth ping-pong oscillation across [0, n - 1]
    period = max(8, n * 2)
    phase = (step % period) / float(period)
    center = (0.5 - 0.5 * math.cos(2.0 * math.pi * phase)) * (n - 1)

    br, bg, bb = base_rgb
    parts: List[str] = []
    for i, ch in enumerate(text):
        if ch.isspace():
            parts.append(ch)
            continue
        dist = abs(i - center)
        if dist <= band_width:
            # Cosine falloff blends brightly into the traveling rainbow band
            strength = 0.5 * (1.0 + math.cos(math.pi * dist / band_width))
            grad_t = ((i / max(1, n - 1)) + step * 0.03) % 1.0
            hr, hg, hb = interpolate_rgb(stops, grad_t)
            r = int(round(br + (hr - br) * strength))
            g = int(round(bg + (hg - bg) * strength))
            b = int(round(bb + (hb - bb) * strength))
            parts.append(f"{rgb_code((r, g, b), bold=(strength > 0.55))}{ch}")
        else:
            parts.append(f"{rgb_code(base_rgb)}{ch}")
    parts.append(RESET)
    return "".join(parts)


@dataclass(frozen=True)
class Theme:
    name: str
    description: str
    framed_prompt: bool
    accent: str
    secondary: str
    prompt_symbol: str
    success: str
    warning: str
    error: str
    muted: str
    heading: str
    code: str
    bullet: str
    diff_add: str
    diff_del: str
    diff_hunk: str
    rule_stops: Tuple[RGB, ...]
    shimmer_stops: Tuple[RGB, ...]
    shimmer_base: RGB
    banner_stops: Tuple[RGB, ...]
    mono: bool = False

    def style(self, code: str, text: str, color: bool) -> str:
        if not color or not code:
            return text
        return f"{code}{text}{RESET}"


THEMES: Dict[str, Theme] = {
    "default": Theme(
        name="default",
        description="Clean classic ANSI palette",
        framed_prompt=False,
        accent="\033[1;36m",
        secondary="\033[1;32m",
        prompt_symbol="\033[1m",
        success="\033[1;32m",
        warning="\033[1;33m",
        error="\033[1;31m",
        muted="\033[2m",
        heading="\033[1;36m",
        code="\033[33m",
        bullet="\033[36m",
        diff_add="\033[1;32m",
        diff_del="\033[1;31m",
        diff_hunk="\033[1;36m",
        rule_stops=((0, 195, 225), (96, 165, 250)),
        shimmer_stops=((0, 210, 255), (96, 165, 250), (168, 85, 247)),
        shimmer_base=(140, 148, 165),
        banner_stops=((0, 210, 255), (56, 232, 176)),
    ),
    "cyberpunk": Theme(
        name="cyberpunk",
        description="Neon cyan, violet & hot magenta gradient bars + rainbow shimmer",
        framed_prompt=True,
        accent=rgb_code((0, 245, 212), bold=True),
        secondary=rgb_code((255, 42, 164), bold=True),
        prompt_symbol=rgb_code((185, 103, 255), bold=True),
        success=rgb_code((57, 255, 136), bold=True),
        warning=rgb_code((255, 190, 11), bold=True),
        error=rgb_code((255, 62, 108), bold=True),
        muted=rgb_code((122, 134, 168)),
        heading=rgb_code((0, 245, 212), bold=True),
        code=rgb_code((255, 209, 102)),
        bullet=rgb_code((255, 42, 164)),
        diff_add=rgb_code((57, 255, 136)),
        diff_del=rgb_code((255, 62, 108)),
        diff_hunk=rgb_code((168, 85, 247), bold=True),
        rule_stops=((0, 245, 212), (59, 130, 246), (168, 85, 247), (255, 42, 164)),
        shimmer_stops=(
            (0, 245, 212),
            (56, 189, 248),
            (168, 85, 247),
            (255, 42, 164),
            (255, 190, 11),
            (57, 255, 136),
        ),
        shimmer_base=(118, 128, 162),
        banner_stops=((0, 245, 212), (168, 85, 247), (255, 42, 164)),
    ),
    "neon": Theme(
        name="neon",
        description="Full-spectrum synthwave rainbow bars + hyper-bright shimmer",
        framed_prompt=True,
        accent=rgb_code((0, 255, 255), bold=True),
        secondary=rgb_code((255, 0, 153), bold=True),
        prompt_symbol=rgb_code((132, 255, 0), bold=True),
        success=rgb_code((132, 255, 0), bold=True),
        warning=rgb_code((255, 214, 10), bold=True),
        error=rgb_code((255, 45, 85), bold=True),
        muted=rgb_code((135, 140, 175)),
        heading=rgb_code((255, 0, 153), bold=True),
        code=rgb_code((255, 230, 0)),
        bullet=rgb_code((0, 255, 255)),
        diff_add=rgb_code((132, 255, 0)),
        diff_del=rgb_code((255, 45, 85)),
        diff_hunk=rgb_code((0, 255, 255), bold=True),
        rule_stops=((255, 0, 128), (255, 166, 0), (132, 255, 0), (0, 255, 255), (168, 85, 247)),
        shimmer_stops=((255, 0, 128), (255, 190, 11), (132, 255, 0), (0, 255, 255), (168, 85, 247)),
        shimmer_base=(125, 130, 160),
        banner_stops=((255, 0, 128), (255, 214, 10), (0, 255, 255)),
    ),
    "ocean": Theme(
        name="ocean",
        description="Bioluminescent aqua, sky blue & deep indigo gradients",
        framed_prompt=True,
        accent=rgb_code((56, 239, 215), bold=True),
        secondary=rgb_code((96, 165, 250), bold=True),
        prompt_symbol=rgb_code((56, 239, 215), bold=True),
        success=rgb_code((52, 211, 153), bold=True),
        warning=rgb_code((251, 191, 36), bold=True),
        error=rgb_code((248, 113, 113), bold=True),
        muted=rgb_code((110, 140, 170)),
        heading=rgb_code((96, 165, 250), bold=True),
        code=rgb_code((125, 211, 252)),
        bullet=rgb_code((56, 239, 215)),
        diff_add=rgb_code((52, 211, 153)),
        diff_del=rgb_code((248, 113, 113)),
        diff_hunk=rgb_code((96, 165, 250), bold=True),
        rule_stops=((20, 184, 166), (56, 189, 248), (99, 102, 241)),
        shimmer_stops=((56, 239, 215), (56, 189, 248), (129, 140, 248)),
        shimmer_base=(105, 135, 165),
        banner_stops=((56, 239, 215), (56, 189, 248), (129, 140, 248)),
    ),
    "mono": Theme(
        name="mono",
        description="Minimal monochrome (bold/dim only, no colors)",
        framed_prompt=False,
        accent=BOLD,
        secondary=BOLD,
        prompt_symbol=BOLD,
        success=BOLD,
        warning=BOLD,
        error=BOLD,
        muted=DIM,
        heading=BOLD,
        code="",
        bullet=DIM,
        diff_add="",
        diff_del="",
        diff_hunk=BOLD,
        rule_stops=(),
        shimmer_stops=(),
        shimmer_base=(180, 180, 180),
        banner_stops=(),
        mono=True,
    ),
}


def get_theme(name: Optional[str] = None) -> Theme:
    key = (name or "default").strip().lower()
    return THEMES.get(key, THEMES["default"])
