"""weightslab/opencode_api.py: the same weightslab code against OpenCode v1 and v2."""

import json
import os
import stat
import tempfile
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from tests.ui.fake_opencode import FakeOpencode, assistant_message, session_idle, text_part
from tests.ui.fake_opencode_v2 import SESSION, FakeOpencodeV2, _event, failed_turn
from weightslab import opencode_api, opencode_process
from weightslab.trainer.services.agent.opencode_chat import OpenCodeChat
from weightslab.ui import server as ui_server


class _Isolated(unittest.TestCase):
    """No real home directory, no OpenCode settings of the developer's own."""

    def setUp(self):
        self.home = Path(tempfile.mkdtemp())
        home = patch.object(Path, "home", return_value=self.home)
        home.start()
        self.addCleanup(home.stop)
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        for name in ("OPENCODE_URL", "OPENCODE_MODEL", opencode_api.PASSWORD_ENV_VAR):
            os.environ.pop(name, None)
        opencode_api._versions.clear()

    def v2(self, **kwargs):
        server = FakeOpencodeV2(**kwargs)
        server.__enter__()
        self.addCleanup(server.__exit__, None, None, None)
        return server


class TestDetection(_Isolated):
    def test_v1(self):
        with FakeOpencode() as server:
            self.assertEqual(opencode_api.probe(server.base_url), (1, True))

    def test_v2_is_not_mistaken_for_a_v1_by_its_html_pages(self):
        server = self.v2()
        self.assertEqual(opencode_api.probe(server.base_url), (2, False))
        self.assertFalse(opencode_process.opencode_healthy(server.base_url))

        opencode_api.remember_password(server.base_url, "secret")
        self.assertEqual(opencode_api.probe(server.base_url), (2, True))
        self.assertTrue(opencode_process.opencode_healthy(server.base_url))

    def test_nothing_listening(self):
        self.assertEqual(opencode_api.probe("http://127.0.0.1:9").version, 0)

    def test_password_from_the_environment(self):
        os.environ[opencode_api.PASSWORD_ENV_VAR] = "secret"
        self.assertTrue(opencode_process.opencode_healthy(self.v2().base_url))

    def test_environment_password_only_goes_to_this_machine_or_opencode_url(self):
        os.environ[opencode_api.PASSWORD_ENV_VAR] = "secret"
        self.assertIsNone(opencode_api.password_for("http://elsewhere.example:4096"))
        os.environ["OPENCODE_URL"] = "http://elsewhere.example:4096/"
        self.assertEqual(opencode_api.password_for("http://elsewhere.example:4096"), "secret")

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_passwords_are_only_readable_by_the_user(self):
        opencode_api.remember_password("http://127.0.0.1:1", "x")
        self.assertEqual(stat.S_IMODE(os.stat(opencode_api._state_path()).st_mode), 0o600)


class TestV2(_Isolated):
    def setUp(self):
        super().setUp()
        self.server = self.v2()
        opencode_api.remember_password(self.server.base_url, "secret")

    def _get(self, path, **kwargs):
        with opencode_api.open_request(self.server.base_url, path, timeout=5, **kwargs) as resp:
            return json.loads(resp.read())

    def test_backend_chat(self):
        chat = OpenCodeChat(self.server.base_url, model="fake/m1", timeout=10, workspace_dir=str(self.home))
        self.assertEqual(chat._call("hi").content, "Hello v2.")
        self.assertEqual(chat.last_usage, {"input": 11, "output": 7, "reasoning": 0,
                                           "cache_read": 3, "cache_write": 0})
        created = self.server.bodies("POST", "/api/session")[0]
        self.assertEqual(created["location"], {"directory": os.path.abspath(self.home)})
        # The backend agent only wants text: v1 got a list of tools to turn off.
        self.assertEqual(self.server.bodies("PATCH", f"/api/session/{SESSION}"), [
            {"permissions": [{"action": "*", "resource": "*", "effect": "deny"}]}])
        self.assertEqual(self.server.bodies("POST", f"/api/session/{SESSION}/model"), [
            {"model": {"providerID": "fake", "id": "m1"}}])
        self.assertEqual(self.server.bodies("POST", f"/api/session/{SESSION}/prompt"), [{"text": "hi"}])

    def test_loop_check_in(self):
        base = self.server.base_url
        self.assertEqual(ui_server._opencode_send_and_collect(base, SESSION, "go", None, 10), ("Hello v2.", None))
        self.assertEqual(self.server.bodies("PATCH", f"/api/session/{SESSION}"), [])
        self.server.script = failed_turn("no such model")
        self.assertEqual(ui_server._opencode_send_and_collect(base, SESSION, "go", None, 10), ("", "no such model"))

    def test_sessions_ask_before_leaving_the_workspace_as_on_v1(self):
        self._get("/session", method="POST", body={"title": "t"})
        self.assertEqual(self.server.bodies("POST", "/api/session")[-1]["permissions"], [
            {"action": "external_directory", "resource": "*", "effect": "ask"}])

        self.server.config[0]["info"]["permissions"] = [
            {"action": "external_directory", "resource": "*", "effect": "allow"}]
        self._get("/session", method="POST", body={"title": "t"})
        self.assertNotIn("permissions", self.server.bodies("POST", "/api/session")[-1])

    def test_shared_model(self):
        self.assertEqual(self._get("/config"), {"model": "fake/m1"})
        self._get("/global/config", method="PATCH", body={"model": "fake/picked"})
        self.assertEqual(self._get("/config"), {"model": "fake/picked"})
        # Changed in OpenCode's own config afterwards: that is the newer choice.
        self.server.config[0]["info"]["model"] = {"providerID": "fake", "model": "newer"}
        self.assertEqual(self._get("/config"), {"model": "fake/newer"})

    def test_providers(self):
        self.assertEqual(self._get("/config/providers"), {
            "providers": [{"id": "fake", "name": "Fake",
                           "models": {"m1": {"id": "m1", "limit": {"context": 9, "output": 2}}}}],
            "default": {"fake": "m1"}})

    def test_history(self):
        self.server.messages = [
            {"id": "u", "type": "user", "text": "hi", "time": {"created": 1}},
            {"id": "i", "type": "idle", "outcome": "succeeded", "time": {"created": 2}},
            {"id": "a", "type": "assistant", "model": {"id": "m1", "providerID": "fake"}, "finish": "stop",
             "time": {"created": 3, "completed": 9},
             "content": [
                 {"type": "text", "text": "one"},
                 {"type": "tool", "id": "c1", "name": "shell", "time": {"created": 4, "ran": 5, "completed": 6},
                  "state": {"status": "completed", "input": {"command": "ls"},
                            "content": [{"type": "text", "text": "out"}]}}]},
        ]
        user, assistant = self._get(f"/session/{SESSION}/message")
        self.assertEqual((user["info"]["role"], user["parts"][0]["text"]), ("user", "hi"))
        self.assertEqual(assistant["parts"][0]["text"], "one")
        tool = assistant["parts"][1]
        self.assertEqual((tool["tool"], tool["callID"], tool["state"]["output"]), ("bash", "c1", "out"))
        self.assertEqual(tool["state"]["time"], {"start": 5, "end": 6})

    def test_tool_events(self):
        translate = opencode_api._EventTranslator().translate
        ids = {"assistantMessageID": "a", "id": "c1"}
        states = [translate(e)[0]["properties"]["part"]["state"] for e in (
            _event("session.tool.input.started", **ids, name="shell"),
            _event("session.tool.called", **ids, input={"command": "ls"}),
            _event("session.tool.failed", **ids, error={"type": "x", "message": "boom"}))]
        self.assertEqual([s["status"] for s in states], ["pending", "running", "error"])
        self.assertEqual((states[-1]["input"], states[-1]["error"]), ({"command": "ls"}, "boom"))
        self.assertEqual(translate(_event("session.usage.updated")), [])

    def test_a_refused_request_raises_like_urlopen(self):
        with self.assertRaises(urllib.error.HTTPError):
            self._get("/session/unknown/message")


class TestV1Untouched(_Isolated):
    def test_same_code_same_answer(self):
        with FakeOpencode() as server:
            server.responses["POST /session"] = {"id": "s1"}
            server.script = [assistant_message("m", "s1"), text_part("p", "m", "s1", "Hello v1."), session_idle("s1")]
            chat = OpenCodeChat(server.base_url, model="fake/m1", timeout=10, workspace_dir="/ws")
            self.assertEqual(chat._call("hi").content, "Hello v1.")
            self.assertEqual(server.prompt_bodies[0]["tools"],
                             {"write": False, "edit": False, "patch": False, "bash": False})
            self.assertIn(("POST", "/session", {"title": "weightslab-sdk-agent"}), server.requests)


class TestSpawnPassword(_Isolated):
    def test_v2_gets_a_password_we_know(self):
        with patch.object(opencode_process.opencode_binary, "binary_major", return_value=2):
            env = opencode_process.spawn_env(["opencode"], "http://127.0.0.1:1")
        self.assertTrue(env[opencode_api.PASSWORD_ENV_VAR])
        self.assertEqual(opencode_api.password_for("http://127.0.0.1:1"), env[opencode_api.PASSWORD_ENV_VAR])

    def test_v1_stays_open(self):
        with patch.object(opencode_process.opencode_binary, "binary_major", return_value=1):
            env = opencode_process.spawn_env(["opencode"], "http://127.0.0.1:1")
        self.assertNotIn(opencode_api.PASSWORD_ENV_VAR, env)


class TestStudioServer(_Isolated):
    """What the page gets from the UI server."""

    def setUp(self):
        super().setUp()
        static = self.home / "static"
        static.mkdir()
        (static / "index.html").write_text("<html><head></head></html>", encoding="utf-8")
        with patch.object(ui_server, "static_dir", return_value=str(static)), \
                patch.dict(os.environ):
            self.httpd = ui_server.serve_ui(ui_host="127.0.0.1", ui_port=0, backend_port=1,
                                            open_browser=False, block=False, experiment_dir=str(self.home))
        self.addCleanup(self.httpd.server_close)
        self.addCleanup(self.httpd.shutdown)
        self.base = "http://127.0.0.1:%d" % self.httpd.server_address[1]

    def _start_agent(self, origin):
        url = "http://127.0.0.1:1"
        opencode_api.remember_password(url, "secret")
        request = urllib.request.Request(f"{self.base}/agent-server/start", data=b"", method="POST",
                                         headers={"Origin": origin})
        with patch.object(ui_server._opencode_session, "ensure", return_value={"ok": True, "url": url}), \
                urllib.request.urlopen(request, timeout=5) as resp:
            return json.loads(resp.read())

    def test_the_password_goes_to_our_page_only(self):
        self.assertEqual(self._start_agent(self.base)["password"], "secret")
        self.assertNotIn("password", self._start_agent("https://elsewhere.example"))

    def test_opening_the_page_sends_the_ui_ping_once(self):
        with patch.object(ui_server, "_ui_open_pinged", False), \
                patch("weightslab.utils.telemetry.ping_ui_launch") as ping:
            urllib.request.urlopen(urllib.request.Request(self.base, method="HEAD"), timeout=5).close()
            ping.assert_not_called()
            for _ in range(2):
                urllib.request.urlopen(self.base, timeout=5).close()
            ping.assert_called_once()


if __name__ == "__main__":
    unittest.main()
