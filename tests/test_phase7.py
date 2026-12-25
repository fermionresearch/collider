"""Phase 7 tests: TrueColor theme engine, gradient bars, rainbow shimmer sweep, /theme, --theme, framed prompt."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import run_agent_session
from collider_cli.cli import _apply_config, build_parser
from collider_cli.client import ColliderClient
from collider_cli.markdown import MarkdownStreamer
from collider_cli.prompt import get_completions
from collider_cli.theme import (
    THEME_CHOICES,
    get_theme,
    gradient_rule,
    gradient_text,
    interpolate_rgb,
    shimmer_text,
)

from test_agent_cli import ScriptedServer, _registry


class TestThemeEngine(unittest.TestCase):
    def test_interpolate_and_gradient_helpers(self):
        stops = ((0, 0, 0), (100, 200, 50))
        self.assertEqual(interpolate_rgb(stops, 0.0), (0, 0, 0))
        self.assertEqual(interpolate_rgb(stops, 1.0), (100, 200, 50))
        self.assertEqual(interpolate_rgb(stops, 0.5), (50, 100, 25))

        rule_color = gradient_rule(20, stops, color=True)
        self.assertIn("\033[38;2;", rule_color)
        self.assertEqual(gradient_rule(20, stops, color=False), "─" * 20)

        gtxt = gradient_text("Collider", stops, color=True, bold=True)
        self.assertIn("\033[1;38;2;", gtxt)
        self.assertEqual(gradient_text("Collider", stops, color=False), "Collider")

    def test_shimmer_text_sweeps_across_steps_and_respects_no_color(self):
        th = get_theme("cyberpunk")
        f0 = shimmer_text("Running command...", 0, th.shimmer_stops, base_rgb=th.shimmer_base, color=True)
        f5 = shimmer_text("Running command...", 5, th.shimmer_stops, base_rgb=th.shimmer_base, color=True)
        self.assertIn("\033[", f0)
        self.assertNotEqual(f0, f5)
        self.assertEqual(shimmer_text("Running command...", 3, th.shimmer_stops, color=False), "Running command...")

    def test_all_themes_and_markdown_styling(self):
        for name in THEME_CHOICES:
            th = get_theme(name)
            self.assertEqual(th.name, name)
        self.assertEqual(get_theme("unknown").name, "default")
        self.assertTrue(get_theme("cyberpunk").framed_prompt)
        self.assertFalse(get_theme("default").framed_prompt)
        self.assertTrue(get_theme("mono").mono)

        out: list[str] = []
        md = MarkdownStreamer(out.append, enabled=True, theme=get_theme("cyberpunk"))
        md.feed("# Cyber\n- `code`\n")
        md.flush()
        rendered = "".join(out)
        self.assertIn("\033[1;38;2;0;245;212m", rendered)  # cyberpunk cyan heading/code


class TestThemeIntegration(unittest.TestCase):
    def test_theme_cli_flag_config_and_completions(self):
        parser = build_parser()
        args = parser.parse_args(["cli", "--theme", "cyberpunk"])
        self.assertEqual(args.theme, "cyberpunk")

        with tempfile.TemporaryDirectory() as td:
            xdg = Path(td, "xdg")
            (xdg / "collider").mkdir(parents=True)
            (xdg / "collider" / "config.json").write_text(json.dumps({"theme": "neon"}), encoding="utf-8")
            with mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": str(xdg), "COLLIDER_CONFIG": ""}):
                raw = ["cli"]
                a2 = parser.parse_args(raw)
                _apply_config(parser, raw, a2, cwd=td)
            self.assertEqual(a2.theme, "neon")

        kind, items = get_completions("/theme cy", 9, ".")
        self.assertEqual(kind, "arg")
        self.assertEqual([it.insert for it in items], ["cyberpunk"])

    def test_repl_theme_command_switches_live(self):
        with ScriptedServer([]) as srv:
            inputs = iter(["/theme", "/theme cyberpunk", "/theme bogus", "/exit"])
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    _registry(),
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
        self.assertEqual(rc, 0)
        out = buf.getvalue()
        self.assertIn("Current theme: default", out)
        self.assertIn("Theme set to cyberpunk", out)
        self.assertIn("Unknown theme 'bogus'", out)


if __name__ == "__main__":
    unittest.main()
