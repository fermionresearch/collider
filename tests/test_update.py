"""`collider update` (exactly that word) upgrades the install; `--version` notes a newer release; prompts still go to the model."""
import io, json, os, sys, tempfile, unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from collider_cli import cli, update  # noqa: E402


class UpdateTests(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.env = mock.patch.dict(os.environ, {"FERMION_HOME": self.td.name, "FERMION_NO_UPDATE_CHECK": "", "HF_HUB_OFFLINE": ""})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.td.cleanup()

    def test_update_word_runs_upgrade_not_prompt(self):
        with mock.patch.object(update, "run_update", return_value=0) as ru, mock.patch.object(cli, "_cmd_run") as cr:
            self.assertEqual(cli.main(["update"]), 0)
            ru.assert_called_once()
            cr.assert_not_called()

    def test_update_inside_prompt_goes_to_model(self):
        with mock.patch.object(update, "run_update") as ru, mock.patch.object(cli, "_cmd_run", return_value=0) as cr:
            cli.main(["update my notes"])
            cli.main(["update", "my", "notes"])
            ru.assert_not_called()
            self.assertEqual(cr.call_count, 2)

    def test_pip_plan_in_venv(self):
        with mock.patch.object(update, "_externally_managed", return_value=False), \
             mock.patch.object(update, "_has_pip", return_value=True), mock.patch.object(update, "_in_user_site", return_value=False), \
             mock.patch.object(update.sys, "prefix", "/home/u/.venvs/fermion"):
            cmd, how, _ = update.plan("fermion-collider")
        self.assertEqual(how, "pip")
        self.assertEqual(cmd[1:], ["-m", "pip", "install", "-U", "fermion-collider"])

    def test_pipx_and_uv_tool_plans(self):
        with mock.patch.object(update.sys, "prefix", "/home/u/.local/pipx/venvs/fermion-collider"), \
             mock.patch.object(update.shutil, "which", return_value="/usr/bin/pipx"):
            self.assertEqual(update.plan("fermion-collider")[0], ["pipx", "upgrade", "fermion-collider"])
        with mock.patch.object(update.sys, "prefix", "/home/u/.local/share/uv/tools/fermion-collider"), \
             mock.patch.object(update.shutil, "which", return_value="/usr/bin/uv"):
            self.assertEqual(update.plan("fermion-collider")[0], ["uv", "tool", "upgrade", "fermion-collider"])

    def test_system_python_prints_command(self):
        with mock.patch.object(update, "_externally_managed", return_value=True), \
             mock.patch.object(update.sys, "prefix", "/usr"), \
             mock.patch.object(update, "latest_version", return_value="99.0.0"), mock.patch.object(update, "installed_version", return_value="1.0.0"):
            buf = io.StringIO()
            with redirect_stdout(buf), mock.patch.object(update.subprocess, "call") as call:
                rc = update.run_update("fermion-collider")
            call.assert_not_called()
        self.assertEqual(rc, 1)
        self.assertIn("pipx install fermion-collider", buf.getvalue())

    def test_upgrade_reports_running_server_and_versions(self):
        with mock.patch.object(update, "plan", return_value=(["pip", "install", "-U", "x"], "pip", "pip install -U x")), \
             mock.patch.object(update, "latest_version", return_value="2.0.0"), mock.patch.object(update, "installed_version", return_value="1.0.0"), \
             mock.patch.object(update, "_running_servers", return_value=[{"pid": 42, "port": 8000, "version": "1.0.0"}]), \
             mock.patch.object(update.subprocess, "call", return_value=0), \
             mock.patch.object(update.subprocess, "run", return_value=mock.Mock(stdout="2.0.0\n")):
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = update.run_update("fermion-collider")
        out = buf.getvalue()
        self.assertEqual(rc, 0)
        self.assertIn("pid 42", out)
        self.assertIn("1.0.0 -> 2.0.0", out)
        self.assertIn("Restart the running server", out)

    def test_version_check_cached_and_switchable(self):
        calls = []

        class R(io.BytesIO):
            def __enter__(self): return self
            def __exit__(self, *a): return False

        def fake_open(req, timeout=0):
            calls.append(1)
            return R(json.dumps({"info": {"version": "9.9.9"}}).encode())
        with mock.patch.object(update.urllib.request, "urlopen", side_effect=fake_open):
            self.assertEqual(update.latest_version("fermion-collider"), "9.9.9")
            self.assertEqual(update.latest_version("fermion-collider"), "9.9.9")
            self.assertEqual(len(calls), 1)
            with mock.patch.dict(os.environ, {"FERMION_NO_UPDATE_CHECK": "1"}):
                self.assertIsNone(update.latest_version("fermion-collider"))
            with mock.patch.dict(os.environ, {"HF_HUB_OFFLINE": "1"}):
                self.assertIsNone(update.newer_note("fermion-collider"))
        with mock.patch.object(update.urllib.request, "urlopen", side_effect=OSError("offline")):
            os.remove(Path(self.td.name) / "update_check.json")
            self.assertIsNone(update.latest_version("fermion-collider"))

    def test_version_flag_mentions_newer(self):
        with mock.patch.object(update, "newer_note", return_value="fermion-collider 9.9.9 is available"):
            buf = io.StringIO()
            with redirect_stdout(buf), self.assertRaises(SystemExit):
                cli.main(["--version"])
        self.assertIn("9.9.9 is available", buf.getvalue())


if __name__ == "__main__":
    unittest.main()
