"""Phase 15 tests: /bench multi-profile shootout, --out reports, Ctrl-C unload, and opt-in auto_compact_pct."""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

from collider_cli.agent import (
    AgentSession,
    format_bench_report,
    format_bench_table,
    parse_bench_args,
    run_agent_session,
)
from collider_cli.client import ColliderClient
from collider_cli.config import KNOWN_CONFIG_KEYS, PROFILE_KEYS
from collider_cli.prompt import SLASH_COMMANDS, get_completions
from collider_cli.tools import ToolRegistry, ToolSpec

from test_agent_cli import ScriptedServer


class TestPhase15(unittest.TestCase):
    def test_parse_bench_args_profiles_flags_and_prompts(self):
        avail = ["qwen4", "cascade3", "inkling", "glimmer"]

        # Basic two profiles with no prompt (uses /ask handoff)
        t, out_p, prompt, err = parse_bench_args("cascade3 inkling", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertIsNone(out_p)
        self.assertEqual(prompt, "")

        # Profiles + --out + explicit -- prompt (even if prompt starts with a profile name)
        t, out_p, prompt, err = parse_bench_args("cascade3 inkling --out report.md -- qwen4 vs cascade3", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertEqual(out_p, "report.md")
        self.assertEqual(prompt, "qwen4 vs cascade3")

        # Implicit prompt start without -- and duplicate deduplication
        t, out_p, prompt, err = parse_bench_args("cascade3 cascade3 inkling -o out.json check @foo.js:1-10", avail)
        self.assertIsNone(err)
        self.assertEqual(t, ["cascade3", "inkling"])
        self.assertEqual(out_p, "out.json")
        self.assertEqual(prompt, "check @foo.js:1-10")

        # Unknown first profile
        t, _o, _p, err = parse_bench_args("nope inkling", avail)
        self.assertIn("Unknown profile", err or "")
        self.assertEqual(t, [])

    def test_bench_runs_multiple_profiles_hot_swaps_and_exports_reports(self):
        with tempfile.TemporaryDirectory() as td:
            src = Path(td) / "calc.py"
            src.write_text("def add(a, b):\n    return a - b\n", encoding="utf-8")
            md_out = Path(td) / "shootout.md"
            json_out = Path(td) / "shootout.json"
            seen_models = []
            unloaded = []

            def fake_stream(self_client, messages, **kwargs):
                seen_models.append((self_client.model, kwargs.get("temperature"), kwargs.get("top_p"), messages[-1]["content"]))
                on_ct = kwargs.get("on_content")
                reply = f"{self_client.model}: line 2 subtracts instead of adding."
                if on_ct:
                    on_ct(reply)
                tps = 62.5 if self_client.model == "nemotron-cascade-3" else 42.1
                return {
                    "content": reply,
                    "thinking": "",
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": 110, "completion_tokens": 18, "decode_tok_s": tps},
                    "ttft_s": 1.2,
                    "total_s": 2.4,
                }

            fake_snap = {"vram_used_mib": 7168, "vram_total_mib": 8151, "ram_avail_gib": 3.5}
            old_cwd = os.getcwd()
            os.chdir(td)
            try:
                with ScriptedServer([]) as srv:
                    client = ColliderClient(base_url=srv.base_url, model="qwen4-35b-a3b-compact")
                    profiles = {
                        "cascade3": {
                            "base_url": "http://127.0.0.1:8080/v1",
                            "model": "nemotron-cascade-3",
                            "temp": 0.6,
                            "top_p": 0.95,
                            "no_autostart": True,
                        },
                        "inkling": {
                            "base_url": "http://127.0.0.1:8080/v1",
                            "model": "inkling-2-mini",
                            "no_autostart": True,
                        },
                    }
                    inputs = iter([
                        f"/bench cascade3 inkling --out {md_out.name} -- @calc.py:1-2 find the bug",
                        f"/bench cascade3 --out {json_out.name} -- quick check",
                        "/exit",
                    ])
                    out = io.StringIO()
                    with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                        with mock.patch("collider_cli.agent.read_gpu_ram_snapshot", return_value=fake_snap):
                            with mock.patch(
                                "collider_cli.agent.stop_local_server",
                                side_effect=lambda c, **kw: unloaded.append((c.base_url, c.model)) or {"stopped": True, "message": "Stopped."},
                            ):
                                with redirect_stdout(out):
                                    rc = run_agent_session(
                                        client,
                                        None,
                                        profiles=profiles,
                                        low_vram=True,
                                        interactive=True,
                                        input_fn=lambda _p="": next(inputs),
                                    )
                    self.assertEqual(rc, 0)
                    self.assertEqual([m[0] for m in seen_models], ["nemotron-cascade-3", "inkling-2-mini", "nemotron-cascade-3"])
                    # Verify temp/top_p and @file expansion were applied
                    self.assertEqual(seen_models[0][1], 0.6)
                    self.assertEqual(seen_models[0][2], 0.95)
                    self.assertIn("2:     return a - b", seen_models[0][3])
                    # Verify summary table printed
                    txt = out.getvalue()
                    self.assertIn("Benchmark Summary", txt)
                    self.assertIn("62.5 tok/s", txt)
                    self.assertIn("42.1 tok/s", txt)
                    # Verify Markdown and JSON reports saved
                    self.assertTrue(md_out.is_file())
                    md_txt = md_out.read_text(encoding="utf-8")
                    self.assertIn("# Collider Model Benchmark", md_txt)
                    self.assertIn("nemotron-cascade-3: line 2 subtracts", md_txt)
                    self.assertTrue(json_out.is_file())
                    jdata = json.loads(json_out.read_text(encoding="utf-8"))
                    self.assertEqual(len(jdata["results"]), 1)
                    self.assertEqual(jdata["results"][0]["profile"], "cascade3")
                    # Primary and benchmark profiles unloaded cleanly under low_vram
                    self.assertTrue(len(unloaded) >= 3)
            finally:
                os.chdir(old_cwd)

    def test_bench_ctrl_c_prints_partial_table_and_unloads(self):
        unloaded = []
        call_n = {"n": 0}

        def fake_stream(self_client, messages, **kwargs):
            call_n["n"] += 1
            if call_n["n"] == 1:
                return {
                    "content": "First done.",
                    "thinking": "",
                    "finish_reason": "stop",
                    "stats": {"prompt_tokens": 50, "completion_tokens": 10, "decode_tok_s": 55.0},
                    "ttft_s": 0.5,
                    "total_s": 1.0,
                }
            raise KeyboardInterrupt()

        with ScriptedServer([]) as srv:
            client = ColliderClient(base_url=srv.base_url, model="qwen4")
            profiles = {
                "cascade3": {"base_url": "http://127.0.0.1:8080/v1", "model": "nemotron-cascade-3", "no_autostart": True},
                "glimmer": {"base_url": "http://127.0.0.1:8082/v1", "model": "glimmer", "strata_profile": "glimmer", "no_autostart": True},
            }
            inputs = iter(["/bench cascade3 glimmer -- test prompt", "/exit"])
            out = io.StringIO()
            with mock.patch.object(ColliderClient, "stream_chat_completion", fake_stream):
                with mock.patch("collider_cli.agent.read_gpu_ram_snapshot", return_value=None):
                    with mock.patch(
                        "collider_cli.agent.stop_local_server",
                        side_effect=lambda c, **kw: unloaded.append(kw.get("strata_profile") or c.model) or {"stopped": True, "message": "ok"},
                    ):
                        with redirect_stdout(out):
                            rc = run_agent_session(
                                client,
                                None,
                                profiles=profiles,
                                low_vram=True,
                                interactive=True,
                                input_fn=lambda _p="": next(inputs),
                            )
            self.assertEqual(rc, 0)
            txt = out.getvalue()
            self.assertIn("interrupted", txt.lower())
            self.assertIn("Benchmark Summary", txt)
            self.assertIn("glimmer", unloaded)

    def test_auto_compact_pct_triggers_proactively_before_turn(self):
        client = ColliderClient(base_url="http://127.0.0.1:1/v1", model="qwen4")
        session = AgentSession(client, None, context_window=1000)
        session.auto_compact_pct = 85.0
        # Seed 2 prior turns so compact_with_model has enough history
        session.messages.extend([
            {"role": "user", "content": "turn 1 " + ("x" * 400)},
            {"role": "assistant", "content": "reply 1 " + ("y" * 400)},
            {"role": "user", "content": "turn 2 " + ("z" * 400)},
            {"role": "assistant", "content": "reply 2 " + ("w" * 400)},
        ])
        session._last_prompt_tokens = 900
        session._last_prompt_chars = session._msg_chars(session.messages)

        compact_called = {"n": 0}
        orig_compact = session.compact_with_model

        def fake_compact(**kwargs):
            compact_called["n"] += 1
            session.messages = [session.messages[0], {"role": "user", "content": "[Compacted summary]"}]
            session._last_prompt_tokens = 120
            return {"compacted": True, "mode": "model", "before_tokens": 900, "after_tokens": 120}

        fake_turn_res = {
            "content": "Turn 3 done.",
            "thinking": "",
            "tool_calls": [],
            "finish_reason": "stop",
            "stats": {"prompt_tokens": 150, "completion_tokens": 10, "decode_tok_s": 50.0},
            "ttft_s": 0.1,
            "total_s": 0.3,
        }
        out = io.StringIO()
        with mock.patch.object(session, "compact_with_model", side_effect=fake_compact):
            with mock.patch.object(client, "stream_chat_completion", return_value=fake_turn_res):
                session.run_turn("turn 3", interactive=True, out_stream=out, err_stream=io.StringIO())
        self.assertEqual(compact_called["n"], 1)
        self.assertIn("Auto-compacted", out.getvalue())

    def test_bench_completions_and_config_keys(self):
        self.assertIn("auto_compact_pct", KNOWN_CONFIG_KEYS)
        self.assertIn("auto_compact_pct", PROFILE_KEYS)
        self.assertIn("/bench", {s.name for s in SLASH_COMMANDS})

        def _prov(prefix: str):
            return [(n, "") for n in ("cascade3", "glimmer", "inkling") if n.startswith(prefix)]

        # Completes second profile while excluding already-chosen first profile
        kind, items = get_completions("/bench cascade3 ", len("/bench cascade3 "), ".", arg_providers={"/bench": _prov})
        self.assertEqual(kind, "arg")
        labels = [it.insert.strip() for it in items]
        self.assertIn("glimmer", labels)
        self.assertIn("inkling", labels)
        self.assertNotIn("cascade3", labels)

        # Table & report helpers smoke check
        rows = [{"profile": "p1", "model": "m1", "status": "stop", "ttft_s": 1.0, "decode_tok_s": 50.0, "total_s": 2.0, "prompt_tokens": 10, "completion_tokens": 20, "vram_mib": 4096, "ram_avail_gib": 4.0, "content": "ok"}]
        self.assertIn("50.0 tok/s", format_bench_table(rows))
        self.assertIn("# Collider Model Benchmark", format_bench_report(rows, "hi", as_json=False))

    def test_step_pacing_nudge_and_wide_context_trim_retention(self):
        reg = ToolRegistry()
        reg.register(ToolSpec(
            name="read_file",
            description="read",
            parameters={"type": "object", "properties": {}},
            handler=lambda _a, _c: "ok",
            read_only=True,
        ))
        client = ColliderClient(base_url="http://127.0.0.1:8081/v1", model="qwen4")
        s128 = AgentSession(client, reg, max_steps=10, context_window=131072)
        self.assertEqual(s128._default_keep_last_tools(), 10)
        self.assertEqual(s128._trimmed_tool_chars(), 800)

        # At 60% (step 6/10) with no edits, pacing nudge fires; suppressed if edits already landed.
        note_mid = s128._step_pacing_note(6, [])
        self.assertIsNotNone(note_mid)
        self.assertIn("no file edits have been made yet", note_mid)
        self.assertIsNone(s128._step_pacing_note(6, [{"path": "a.py"}]))

        # At 85% (step 8/10), late pacing nudge fires even with edits.
        note_late = s128._step_pacing_note(8, [{"path": "a.py"}])
        self.assertIsNotNone(note_late)
        self.assertIn("only 2 tool steps left", note_late)

        # Plan mode stays quiet.
        s128.plan_mode = True
        self.assertIsNone(s128._step_pacing_note(6, []))
        self.assertIsNone(s128._step_pacing_note(8, []))

        # Wide-context trim preserves up to 10 recent tool outputs (vs 2 on <=32K).
        s32 = AgentSession(client, reg, max_steps=10, context_window=32768)
        self.assertEqual(s32._default_keep_last_tools(), 2)
        for sess in (s128, s32):
            for i in range(6):
                sess.messages.append({"role": "tool", "tool_call_id": f"tc{i}", "name": "read_file", "content": "x" * 2000})
        self.assertFalse(s128._trim_old_tool_outputs(), "128K keeps up to 10 tool outputs untouched")
        self.assertTrue(s32._trim_old_tool_outputs(), "32K trims once >2 tool outputs accumulate")
        self.assertTrue(any(str(m.get("content", "")).endswith(AgentSession.TRIMMED_NOTE) for m in s32.messages))

    def test_one_shot_autosaves_session_when_hitting_step_limit(self):
        from collider_cli.sessions import list_sessions

        reg = ToolRegistry()
        reg.register(ToolSpec(
            name="read_file",
            description="read",
            parameters={"type": "object", "properties": {}},
            handler=lambda _a, _c: "file body",
            read_only=True,
        ))
        replies = [
            {"content": "", "tool_calls": [{"id": "c1", "name": "read_file", "arguments": "{}"}]},
            {"content": "Summary of what I researched so far."},
        ]
        with tempfile.TemporaryDirectory() as td, ScriptedServer(replies) as srv:
            fhome = Path(td) / "fhome"
            ws = Path(td) / "ws"
            ws.mkdir()
            err = io.StringIO()
            out = io.StringIO()
            with mock.patch.dict(os.environ, {"FERMION_HOME": str(fhome)}), \
                 mock.patch("sys.stderr", err), \
                 mock.patch("sys.stdout", out):
                rc = run_agent_session(
                    ColliderClient(base_url=srv.base_url),
                    reg,
                    cwd=str(ws),
                    one_shot_prompt="research everything",
                    max_steps=1,
                    autosave=False,
                )
            self.assertEqual(rc, 0)
            self.assertIn("session saved:", err.getvalue())
            self.assertIn("collider --resume", err.getvalue())
            with mock.patch.dict(os.environ, {"FERMION_HOME": str(fhome)}):
                saved = list_sessions(cwd=str(ws), limit=10)
            self.assertEqual(len(saved), 1)

    def test_view_image_tool_and_multimodal_history(self):
        import struct
        from collider_cli.tools import register_builtin_tools

        # Minimal valid 4x3 PNG (signature + IHDR + empty IDAT + IEND)
        png_bytes = (
            b"\x89PNG\r\n\x1a\n"
            + struct.pack(">I", 13)
            + b"IHDR"
            + struct.pack(">IIBBBBB", 4, 3, 8, 2, 0, 0, 0)
            + b"\x00\x00\x00\x00"
            + b"\x00\x00\x00\x00IEND\xaeB`\x82"
        )

        reg = ToolRegistry()
        register_builtin_tools(reg, include_extra=True)

        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "strip.png"
            img.write_bytes(png_bytes)
            txt = Path(td) / "notes.txt"
            txt.write_text("hello", encoding="utf-8")

            # read_file on a PNG should hint view_image
            rf_out = reg.execute("read_file", {"path": str(img)}, td)
            self.assertIn("view_image", rf_out)

            # view_image rejects text files and missing files
            self.assertIn("Unsupported image format", reg.execute("view_image", {"path": str(txt)}, td))
            self.assertIn("not found", reg.execute("view_image", {"path": "missing.png"}, td))

            # End-to-end tool execution sends [text, image_url] to server
            replies = [
                {"content": "", "tool_calls": [{"id": "c_img", "name": "view_image", "arguments": json.dumps({"path": "strip.png"})}]},
                {"content": "I see a 4x3 PNG strip."},
            ]
            with ScriptedServer(replies) as srv:
                sess = AgentSession(ColliderClient(base_url=srv.base_url), reg, cwd=td, context_window=32768)
                out = io.StringIO()
                err = io.StringIO()
                sess.run_turn("Inspect strip.png", out_stream=out, err_stream=err, interactive=False)
                self.assertIn("4x3 PNG", out.getvalue())

                # Verify second server call received multimodal role="tool" message
                second_req = srv.requests[1]["body"]
                tool_msgs = [m for m in second_req["messages"] if m.get("role") == "tool"]
                self.assertEqual(len(tool_msgs), 1)
                parts = tool_msgs[0]["content"]
                self.assertIsInstance(parts, list)
                self.assertEqual(parts[0]["type"], "text")
                self.assertIn("4x3", parts[0]["text"])
                self.assertEqual(parts[1]["type"], "image_url")
                self.assertTrue(parts[1]["image_url"]["url"].startswith("data:image/png;base64,"))

                # /ask handoff must extract text cleanly, never leaking base64
                handoff = sess.build_ask_handoff("check my work")
                self.assertIsNotNone(handoff)
                self.assertNotIn("data:image/png;base64", handoff)

                # _trim_old_tool_outputs omits old image_url payloads cleanly
                for i in range(4):
                    sess.messages.append({"role": "tool", "tool_call_id": f"tx{i}", "name": "read_file", "content": "Z" * 1000})
                self.assertTrue(sess._trim_old_tool_outputs(keep_last=2))
                trimmed_img_msg = [m for m in sess.messages if m.get("tool_call_id") == "c_img"][0]
                self.assertIsInstance(trimmed_img_msg["content"], str)
                self.assertIn("image omitted", trimmed_img_msg["content"])


if __name__ == "__main__":
    unittest.main()
