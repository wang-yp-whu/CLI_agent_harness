"""Configuration and diagnostics through the CLI with isolated environments."""

from contextlib import redirect_stderr, redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from harness.cli import main


class SettingsTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.config = self.root / "settings.json"
        self.enterContext(patch.dict(os.environ, {}, clear=True))

    def cli(self, *args, expected=0):
        with redirect_stdout(StringIO()) as out, redirect_stderr(StringIO()) as err:
            try:
                code = main(list(args))
            except SystemExit as exc:
                code = exc.code
        self.assertEqual(code, expected, err.getvalue())
        return out.getvalue(), err.getvalue()

    def test_precedence_and_explicit_default_value(self):
        self.config.write_text(json.dumps({"provider": "openai-compatible", "model": "disk",
                                           "base_url": "http://127.0.0.1:11111/v1", "context_window": 16384,
                                           "max_rounds": 5, "stream": True}))
        os.environ.update(HARNESS_CONFIG=str(self.config), HARNESS_MODEL="environment", HARNESS_MAX_ROUNDS="9")
        shown = json.loads(self.cli("--show-config", "--max-rounds", "8", "--no-stream")[0])
        self.assertEqual((shown["model"], shown["max_rounds"], shown["context_window"], shown["stream"]),
                         ("environment", 8, 16384, False))
        sources = shown["setting_sources"]
        self.assertEqual([sources[k] for k in ("model", "max_rounds", "context_window", "stream")],
                         ["env", "cli", "file", "cli"])
        shown = json.loads(self.cli("--show-config", "--provider", "deepseek")[0])
        self.assertNotEqual(shown["model"], "environment")
        self.assertEqual(shown["base_url"], "https://api.deepseek.com")
        self.assertEqual(shown["setting_sources"]["model"], "default")
        other = self.root / "explicit.json"
        other.write_text('{"context_window":4096}')
        explicit = json.loads(self.cli("--config", str(other), "--provider", "fake", "--show-config")[0])
        self.assertEqual(explicit["context_window"], 4096)

    def test_skill_overrides_clear_unused_lower_layer_settings(self):
        self.config.write_text(json.dumps({"auto_skills": True, "skill_matching": "hybrid",
                                           "skill_embedding_url": "http://127.0.0.1:12345",
                                           "skill_threshold": 0.46}))
        args = ("--config", str(self.config), "--show-config")
        shown = json.loads(self.cli(*args)[0])
        self.assertEqual((shown["skill_matching"], shown["skill_threshold"]), ("hybrid", 0.46))
        lexical = json.loads(self.cli(*args, "--skill-matching", "lexical")[0])
        self.assertEqual(lexical["skill_matching"], "lexical")
        self.assertNotIn("skill_embedding_url", lexical)
        disabled = json.loads(self.cli(*args, "--no-auto-skills")[0])
        self.assertFalse(disabled["auto_skills"])
        self.assertNotIn("skill_matching", disabled)

    def test_invalid_json_unknown_or_secret_fields_and_types(self):
        for text in ('{"api_key":"DO-NOT-ECHO"}', '{"web_search":true}', '{"mcp_config":"mcp.json"}',
                     '{"stream":true,"stream":false}', '{"stream":"true"}', '{"max_rounds":true}',
                     '{"skill_threshold":NaN}', '{"context_window":4096.0}', ' ' * (64 * 1024 + 1)):
            with self.subTest(text=text[:60]):
                self.config.write_text(text)
                out, err = self.cli("--config", str(self.config), "--show-config", expected=2)
                self.assertEqual(out, "")
                self.assertNotIn("DO-NOT-ECHO", err)
        with patch.dict(os.environ, {"HARNESS_STREAM": "invalid"}):
            self.assertIn("stream", self.cli("--show-config", expected=2)[1])

    def test_service_settings_do_not_apply_to_tool_or_admin_modes(self):
        os.environ.update(HARNESS_CONFIG=str(self.config), HARNESS_PROVIDER="deepseek", HARNESS_STREAM="oops")
        out, _ = self.cli("--call-tool", "add", "--tool-args", '{"a":7,"b":3}')
        self.assertEqual(json.loads(out), 10)
        self.cli("--config", str(self.config), "--workspace-info", "--workspace", str(self.root), expected=2)
        self.cli("--doctor", "--session", str(self.root / "no.json"), expected=2)
        self.assertFalse((self.root / "no.json").exists())

    def test_doctor_offline_and_missing_deepseek_key_do_not_open_network(self):
        with patch("harness.doctor.build_opener") as opener:
            offline = json.loads(self.cli("--doctor")[0])
            unavailable = json.loads(self.cli("--doctor", "--provider", "deepseek", expected=1)[0])
        opener.assert_not_called()
        self.assertEqual(offline["checks"][0]["status"], "skipped")
        self.assertEqual(unavailable["checks"][0]["reason"], "credentials_missing_or_invalid")

    def test_deepseek_uses_only_official_endpoint_with_key_not_in_output(self):
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-secret"}), patch("harness.doctor.build_opener") as opener:
            opener.return_value.open.return_value = BytesIO(b'{"data":[{"id":"configured-model"}]}')
            out, err = self.cli("--doctor", "--provider", "deepseek", "--model", "configured-model")
        request = opener.return_value.open.call_args.args[0]
        self.assertEqual(request.full_url, "https://api.deepseek.com/models")
        self.assertEqual(request.get_header("Authorization"), "Bearer test-secret")
        self.assertNotIn("test-secret", out + err)

    def test_doctor_uses_catalog_and_fixed_embedding_probe_without_redirect(self):
        requests = []

        class Fixture(BaseHTTPRequestHandler):
            def do_GET(self):
                requests.append((self.path, None))
                if self.path == "/redirect/v1/models":
                    self.send_response(302)
                    self.send_header("Location", "/unexpected")
                    self.end_headers()
                else:
                    self.reply(b'{"data":[{"id":"served"}]}')

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                requests.append((self.path, body))
                self.reply(b'{"embeddings":[[1,2,3]]}')

            def reply(self, body):
                self.send_response(200)
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        server = self.enterContext(ThreadingHTTPServer(("127.0.0.1", 0), Fixture))
        worker = Thread(target=server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join, 3)
        self.addCleanup(server.shutdown)
        url = f"http://127.0.0.1:{server.server_port}"
        args = ("--doctor", "--provider", "openai-compatible", "--base-url", url + "/proxy/v1/", "--model", "served")
        out, _ = self.cli(*args, "--summary-model", "served", "--summary-base-url", url,
                          "--auto-skills", "--skill-embedding-url", url, "--skill-embedding-model", "embedding-demo")
        self.assertEqual([item["check"] for item in json.loads(out)["checks"]], ["model", "summary", "embedding"])
        self.assertEqual(requests, [("/proxy/v1/models", None), ("/v1/models", None),
                                    ("/api/embed", {"model": "embedding-demo", "input": ["harness diagnostic"],
                                                    "truncate": False})])
        missing = json.loads(self.cli(*args, "--model", "missing", expected=1)[0])
        self.assertEqual(missing["checks"][0]["reason"], "model_not_listed")
        redirect = json.loads(self.cli(*args, "--base-url", url + "/redirect", expected=1)[0])
        self.assertEqual(redirect["checks"][0]["http_status"], 302)
        self.assertNotIn(("/unexpected", None), requests)
