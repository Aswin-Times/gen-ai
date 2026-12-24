import tempfile
import unittest
from pathlib import Path
from zipfile import ZipFile

from scripts.check_kit import check, REQUIRED


class KitCheckTest(unittest.TestCase):
    def test_nested_archive_is_inspected_without_extraction(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'sample.zip'
            with ZipFile(path, 'w') as archive:
                for name in (*REQUIRED, 'assets/example', 'kit/wheels/example'):
                    archive.writestr('sample/' + name, b'fake')
            self.assertEqual(check(path), 'sample/')
            self.assertFalse((path.parent / 'sample').exists())

    def test_missing_or_multiple_kits(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for prefix in ['one', 'two']:
                location = root / prefix / 'gga'
                location.mkdir(parents=True)
                (location / 'protocol.py').touch()
            with self.assertRaisesRegex(ValueError, 'found 2'):
                check(root)
            with self.assertRaisesRegex(ValueError, 'gga/game.py'):
                check(root / 'one')
