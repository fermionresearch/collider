"""Phase 3 tests: live `/` & `@file` prompt completions, `@file` mention expansion, streaming Markdown, spinner, multiline."""
from __future__ import annotations

import io
import os
import struct
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

_TESTS_DIR = str(Path(__file__).resolve().parent)
if _TESTS_DIR not in sys.path:
    sys.path.insert(0, _TESTS_DIR)

from collider_cli.agent import (
    _Spinner,
    expand_file_mentions,
    read_multiline_input,
    run_agent_session,
)
from collider_cli.cli import build_parser
from collider_cli.client import ColliderClient
from collider_cli.markdown import MarkdownStreamer
from collider_cli.prompt import SLASH_COMMANDS, _layout_input, get_completions

from test_agent_cli import ScriptedServer, _registry, _session


class TestPromptCompletions(unittest.TestCase):
    def test_slash_command_list_and_filtering(self):
        kind, items = get_completions("/", 1, ".")
        self.assertEqual(kind, "slash")
        self.assertEqual(len(items), len(SLASH_COMMANDS))

        kind2, items2 = get_completions("/co", 3, ".")
        self.assertEqual(kind2, "slash")
        names = [it.insert.strip() for it in items2]
        self.assertEqual(names, ["/context", "/compact"])
        self.assertTrue(all(it.submit_on_enter for it in items2))

        kind3, items3 = get_completions("/eff", 4, ".")
        self.assertEqual(kind3, "slash")
        self.assertEqual(items3[0].insert, "/effort ")
        self.assertFalse(items3[0].submit_on_enter)

    def test_slash_subcommand_arg_completions(self):
        kind, items = get_completions("/effort ", 8, ".")
        self.assertEqual(kind, "arg")
        self.assertEqual([it.insert for it in items], ["none", "low", "medium", "high", "xhigh"])

        kind2, items2 = get_completions("/approval e", 11, ".")
        self.assertEqual(kind2, "arg")
        self.assertEqual([it.insert for it in items2], ["edits"])

    def test_at_file_completions_skip_noisy_dirs(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "src").mkdir()
            Path(td, "src", "main.py").write_text("print(1)\n")
            Path(td, "README.md").write_text("# hi\n")
            Path(td, ".git").mkdir()
            Path(td, ".git", "config").write_text("x")
            Path(td, "node_modules").mkdir()
            Path(td, "node_modules", "pkg.js").write_text("x")

            kind, items = get_completions("inspect @", 9, td)
            self.assertEqual(kind, "file")
            labels = [it.label for it in items]
            self.assertIn("@README.md", labels)
            self.assertIn("@src/main.py", labels)
            self.assertFalse(any(".git" in lbl for lbl in labels))
            self.assertFalse(any("node_modules" in lbl for lbl in labels))

            kind2, items2 = get_completions("check @main", 11, td)
            self.assertEqual(kind2, "file")
            self.assertEqual(items2[0].insert, "@src/main.py ")

    def test_wrapped_input_layout_exact_rows_and_cursor(self):
        # width=10, prompt_vis_len=2 ("❯ ") -> 8 chars fit on row 0
        rows, end_row, crow, ccol = _layout_input(2, "1234567", 7, 10)
        self.assertEqual((rows, end_row, crow, ccol), (["1234567"], 0, 0, 9))

        # Exactly filling row 0 advances cleanly onto row 1 col 0
        rows, end_row, crow, ccol = _layout_input(2, "12345678", 8, 10)
        self.assertEqual((rows, end_row, crow, ccol), (["12345678", ""], 1, 1, 0))

        # Multi-row wrap with cursor in the middle of row 0 vs row 1 vs row 2
        text = "12345678" + "abcdefghij" + "XYZ"
        rows, end_row, crow, ccol = _layout_input(2, text, len(text), 10)
        self.assertEqual(rows, ["12345678", "abcdefghij", "XYZ"])
        self.assertEqual((end_row, crow, ccol), (2, 2, 3))

        _, end_row2, crow2, ccol2 = _layout_input(2, text, 3, 10)
        self.assertEqual((end_row2, crow2, ccol2), (2, 0, 5))

        _, end_row3, crow3, ccol3 = _layout_input(2, text, 10, 10)
        self.assertEqual((end_row3, crow3, ccol3), (2, 1, 2))


class TestFileMentions(unittest.TestCase):
    def test_expands_file_and_line_range_and_ignores_emails_and_binary(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "code.py").write_text("line1\nline2\nline3\nline4\n", encoding="utf-8")
            png = b"\x89PNG\r\n\x1a\n" + struct.pack(">I", 13) + b"IHDR" + b"\x00" * 17
            Path(td, "pic.png").write_bytes(png)

            prompt = "Email user@example.com about @code.py:2-3 and @pic.png and @missing.py and @property"
            expanded, attached = expand_file_mentions(prompt, td)
            self.assertEqual(attached, ["code.py:2-3 (2 lines)"])
            self.assertIn('<file path="code.py" lines="2-3">', expanded)
            self.assertIn("2: line2\n3: line3", expanded)
            self.assertNotIn("line4", expanded)
            self.assertNotIn("pic.png\"", expanded)

    def test_mentions_flow_into_agent_turn(self):
        with tempfile.TemporaryDirectory() as td:
            Path(td, "hello.txt").write_text("secret value 99\n", encoding="utf-8")
            with ScriptedServer([{"content": "Got 99."}]) as srv:
                s = _session(srv, _registry(), cwd=td)
                out = io.StringIO()
                s.run_turn("Explain @hello.txt", interactive=True, out_stream=out, err_stream=io.StringIO())
                sent = srv.chat_bodies()[0]["messages"][-1]["content"]
            self.assertIn("attached hello.txt", out.getvalue())
            self.assertIn("secret value 99", sent)


class TestMarkdownStreamer(unittest.TestCase):
    def test_streams_headings_bold_inline_code_bullets_and_fences_across_chunks(self):
        sample = (
            "# Title\n"
            "- **Bold** and `inline`\n"
            "```python\n"
            "x = **not_bold**\n"
            "```\n"
            "tail without newline"
        )
        chunks: list[str] = []
        md = MarkdownStreamer(chunks.append, enabled=True)
        for i in range(0, len(sample), 3):
            md.feed(sample[i : i + 3])
        md.flush()
        out = "".join(chunks)
        self.assertIn("\033[1;36mTitle\033[0m", out)
        self.assertIn("•", out)
        self.assertIn("\033[1mBold\033[0m", out)
        self.assertIn("\033[36minline\033[0m", out)
        self.assertIn("┌─ python", out)
        self.assertIn("x = **not_bold**", out)
        self.assertIn("└────", out)
        self.assertIn("tail without newline", out)

    def test_disabled_passthrough_is_exact(self):
        sample = "## Raw **text** `code`"
        buf: list[str] = []
        md = MarkdownStreamer(buf.append, enabled=False)
        md.feed(sample)
        md.flush()
        self.assertEqual("".join(buf), sample)


class TestMultilineSpinnerAndBareSlash(unittest.TestCase):
    def test_triple_quote_and_backslash_multiline(self):
        lines = iter(["second line", 'third"""'])
        res = read_multiline_input('"""first', lambda _p: next(lines))
        self.assertEqual(res, "first\nsecond line\nthird")

        lines2 = iter(["line two\\", "line three"])
        res2 = read_multiline_input("line one\\", lambda _p: next(lines2))
        self.assertEqual(res2, "line one\nline two\nline three")

        self.assertEqual(read_multiline_input("plain line", lambda _p: ""), "plain line")

    def test_spinner_draws_and_clears(self):
        from collider_cli.tools import clean_terminal_text

        buf = io.StringIO()
        sp = _Spinner(buf, enabled=True, label="waiting…")
        sp.start()
        time.sleep(0.28)
        sp.stop()
        out = buf.getvalue()
        self.assertIn("waiting…", clean_terminal_text(out))
        self.assertTrue(out.endswith("\r\033[2K"))

    def test_bare_slash_prints_help_and_raw_flag_parses(self):
        args = build_parser().parse_args(["cli", "--raw"])
        self.assertTrue(args.raw_output)

        inputs = iter(["/", "/exit"])
        with ScriptedServer([]) as srv:
            buf = io.StringIO()
            with mock.patch("sys.stdout", buf):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    _registry(),
                    interactive=True,
                    input_fn=lambda _p="": next(inputs),
                )
        self.assertEqual(rc, 0)
        self.assertIn("/compact", buf.getvalue())
        self.assertIn("/context", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
