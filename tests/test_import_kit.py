import hashlib
import json
import stat
import tempfile
import unittest
from pathlib import Path
from zipfile import BadZipFile, ZipFile, ZipInfo

from scripts.check_kit import REQUIRED
from scripts.import_kit import import_kit


class ImportKitTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.path = self.project / "test.zip"
        self.dest = self.project / "data" / "official"
        self.log = self.project / "logs" / "kit.json"

    def make_kit(self, prefix="", extra=None):
        with ZipFile(self.path, "w") as zipfile:
            for name in (*REQUIRED, "assets/example", "kit/wheels/example"):
                zipfile.writestr(prefix + name, b"mock-data")
            if extra is not None:
                zipfile.writestr(extra, b"extra")

    def test_import_nested_and_flat_archives(self):
        for prefix in ("", "sample/"):
            with self.subTest(prefix=prefix), tempfile.TemporaryDirectory() as project:
                self.make_kit(prefix)
                content = self.path.read_bytes()
                summary = import_kit(self.path, Path(project))
                self.assertEqual(summary, {
                    "sha256": hashlib.sha256(content).hexdigest(),
                    "files": 5, "uncompressed_bytes": 45,
                })
                log = Path(project) / "logs" / "kit.json"
                self.assertEqual(json.loads(log.read_text()), summary)
                for name in REQUIRED:
                    self.assertEqual((Path(project) / "data/official" / name).read_bytes(), b"mock-data")
                self.assertEqual(self.path.read_bytes(), content)

    def test_unsafe_members(self):
        link = ZipInfo("assets/link")
        link.external_attr = (stat.S_IFLNK | 0o777) << 16
        for name in ("../escaped", "/absolute", "foo/../../bad", "C:/file", "a\\b", link):
            with self.subTest(name=name):
                self.make_kit(extra=name)
                with self.assertRaises(ValueError):
                    import_kit(self.path, self.project)
                self.assertFalse(self.log.exists())
                self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_corrupt_archive_and_missing_members(self):
        self.make_kit()
        content = self.path.read_bytes()
        self.path.write_bytes(content.replace(b"mock-data", b"corrupted", 1))
        with self.assertRaises(BadZipFile):
            import_kit(self.path, self.project)
        with ZipFile(self.path, "w") as archive:
            archive.writestr("gga/protocol.py", b"mock")
        with self.assertRaises(ValueError):
            import_kit(self.path, self.project)
        self.assertFalse(self.log.exists())
        self.assertEqual(list(self.dest.parent.iterdir()), [])

    def test_preserves_existing_destination(self):
        self.make_kit()
        self.dest.mkdir(parents=True)
        marker = self.dest / "keep"
        marker.write_bytes(b"untouched")
        with self.assertRaises(FileExistsError):
            import_kit(self.path, self.project)
        self.assertEqual(marker.read_bytes(), b"untouched")
        self.assertFalse(self.log.exists())

    def test_preserves_existing_report(self):
        self.make_kit()
        self.log.parent.mkdir()
        self.log.write_bytes(b"unrelated")
        with self.assertRaises(FileExistsError):
            import_kit(self.path, self.project)
        self.assertEqual(self.log.read_bytes(), b"unrelated")
        self.assertFalse(self.dest.exists())
