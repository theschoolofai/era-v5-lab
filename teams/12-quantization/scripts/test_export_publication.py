"""Publication contract tests; numerical export/load controls live in test_export_hf."""
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import export_hf as e

class PublicationTests(unittest.TestCase):
    def test_failed_generation_is_invisible_and_retry_publishes_complete_folder(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'hf'
            def failed(checkpoint, stage):
                (stage / 'config.json').write_text('{}')
                raise RuntimeError('interrupted')
            with patch.object(e, '_export', failed), self.assertRaises(RuntimeError):
                e.export('fixture', out)
            self.assertFalse(out.exists())
            self.assertEqual(list(Path(tmp).iterdir()), [])
            def complete(checkpoint, stage):
                (stage / 'config.json').write_text('{}')
                (stage / 'model.safetensors').write_bytes(b'fixture')
                report = {'target': e.GRANITE, 'parameters': 1, 'dtype': 'fp32'}
                (stage / 'export_report.json').write_text(json.dumps(report))
                return report
            with patch.object(e, '_export', complete):
                report = e.export('fixture', out)
            self.assertEqual(json.loads((out / 'export_report.json').read_text()), report)
            self.assertEqual((out / 'model.safetensors').read_bytes(), b'fixture')
            before = {p.name: p.read_bytes() for p in out.iterdir()}
            with patch.object(e, '_export') as writer, self.assertRaises(FileExistsError):
                e.export('other', out)
            writer.assert_not_called()
            self.assertEqual(before, {p.name: p.read_bytes() for p in out.iterdir()})

    def test_existing_empty_directory_is_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'hf'
            out.mkdir()
            before = list(Path(tmp).iterdir())
            with patch.object(e, '_export') as writer, self.assertRaises(FileExistsError):
                e.export('fixture', out)
            writer.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), before)
            self.assertEqual(list(out.iterdir()), [])

    def test_dangling_symlink_is_refused_without_writing(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'hf'
            target = Path(tmp) / 'missing'
            try:
                out.symlink_to(target, target_is_directory=True)
            except (OSError, NotImplementedError) as exc:
                self.skipTest(f'symlinks unavailable: {exc}')
            before = list(Path(tmp).iterdir())
            with patch.object(e, '_export') as writer, self.assertRaises(FileExistsError):
                e.export('fixture', out)
            writer.assert_not_called()
            self.assertEqual(list(Path(tmp).iterdir()), before)
            self.assertTrue(out.is_symlink())
            self.assertEqual(out.readlink(), target)
            self.assertFalse(target.exists())

if __name__ == '__main__':
    unittest.main()
