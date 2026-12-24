import hashlib
import json
import os
import tempfile
import tomllib
import unittest
from io import BytesIO, StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from zipfile import BadZipFile, ZipFile

from scripts.check_kit import REQUIRED
from scripts.download_kaggle import PROJECT, call_tool, client_options, download_kit, download_url


URL = "https://storage.googleapis.com/kaggle-data/kit.zip?X-Goog-Signature=private"


class CodexClientTest(unittest.TestCase):
    def test_requires_token_and_passes_only_environment_variable_name(self):
        with patch.dict(os.environ, {"KAGGLE_API_TOKEN": ""}):
            with self.assertRaisesRegex(RuntimeError, "Set KAGGLE_API_TOKEN"):
                client_options()
        with patch.dict(os.environ, {"KAGGLE_API_TOKEN": "test-secret"}):
            options = client_options()
        self.assertNotIn("test-secret", " ".join(options))
        server = tomllib.loads(options[1])["mcp_servers"]["kaggle"]
        local = tomllib.loads((PROJECT / ".codex/config.toml").read_text())
        self.assertEqual(server, local["mcp_servers"]["kaggle"])
        self.assertEqual(server["bearer_token_env_var"], "KAGGLE_API_TOKEN")

    def test_requests_only_competition_archive(self):
        replies = [
            {"id": 1, "result": {}},
            {"method": "thread/started"},
            {"id": 2, "result": {"thread": {"id": "test"}}},
            {"id": 3, "result": {"structuredContent": {"url": URL}}},
        ]
        client = SimpleNamespace(stdin=StringIO(), stdout=map(json.dumps, replies))
        self.assertEqual(download_url(call_tool(client)), URL)
        calls = [json.loads(line) for line in client.stdin.getvalue().splitlines()]
        self.assertEqual([m["method"] for m in calls], [
            "initialize", "initialized", "thread/start", "mcpServer/tool/call",
        ])
        self.assertEqual(calls[-1]["params"], {
            "threadId": "test", "server": "kaggle", "tool": "download_competition_data_files",
            "arguments": {"request": {"competitionName": "generalist-gaming-agent"}},
        })


class DownloadUrlTest(unittest.TestCase):
    def test_structured_and_text_results(self):
        payload = {"url": URL}
        self.assertEqual(download_url({"structuredContent": payload}), URL)
        text = {"type": "text", "text": json.dumps(payload)}
        self.assertEqual(download_url({"content": [text]}), URL)

    def test_rejects_invalid_results_without_exposing_secrets(self):
        for result in (
            {"isError": True, "content": [{"type": "text", "text": URL}]},
            {"structuredContent": {"message": "private"}},
            {"structuredContent": {"url": URL.replace("https:", "http:")}},
            {"structuredContent": {"url": URL.replace(".com/", ".com.example.org/")}},
        ):
            with self.subTest(result=result):
                with self.assertRaises(RuntimeError) as error:
                    download_url(result)
                self.assertNotIn("private", str(error.exception))


class DownloadKitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.data = self.project / "data"
        self.archive = self.data / "generalist-gaming-agent.zip"
        self.log = self.project / "logs" / "kit.json"
        self.open_download = self.enterContext(patch("scripts.download_kaggle.open_download"))

    def test_imports_kit_and_preserves_original_zip(self):
        stream = BytesIO()
        with ZipFile(stream, "w") as archive:
            for name in (*REQUIRED, "assets/example", "kit/wheels/example"):
                archive.writestr(name, b"mock-data")
        content = stream.getvalue()
        self.open_download.return_value = BytesIO(content)
        download_kit(URL, self.project)
        self.open_download.assert_called_once_with(URL)
        self.assertEqual(self.archive.read_bytes(), content)
        self.assertEqual((self.data / "official" / REQUIRED[0]).read_bytes(), b"mock-data")
        summary = json.loads(self.log.read_text())
        self.assertEqual(summary["sha256"], hashlib.sha256(content).hexdigest())

    def test_incomplete_download_leaves_no_kit_or_partial_archive(self):
        self.open_download.return_value = BytesIO(b"PK\x03\x04truncated")
        with self.assertRaises((BadZipFile, RuntimeError, ValueError)):
            download_kit(URL, self.project)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.data.glob("*")), [])

    def test_interrupted_transfer_removes_partial_download(self):
        self.open_download.return_value = stream = BytesIO()
        with patch.object(stream, "read", side_effect=[b"first chunk", ConnectionResetError()]):
            with self.assertRaises((OSError, RuntimeError)):
                download_kit(URL, self.project)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.data.glob("*")), [])

    def test_existing_archive_is_preserved(self):
        self.data.mkdir()
        self.archive.write_bytes(b"keep")
        with self.assertRaises(FileExistsError):
            download_kit(URL, self.project)
        self.open_download.assert_not_called()
        self.assertEqual(self.archive.read_bytes(), b"keep")
