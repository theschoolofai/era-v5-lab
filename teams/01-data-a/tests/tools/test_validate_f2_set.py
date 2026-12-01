"""Run with: python -m unittest discover -s teams/01-data-a/tests/tools -p test_validate_f2_set.py -v

The checks that run before the fingerprint set loads: no set is loaded, so each run takes seconds.
"""
import hashlib
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

REPO = Path(__file__).resolve().parents[4]
SCRIPT = REPO / 'teams/01-data-a/tools/validate_f2_set.py'
F2_RULE = REPO / 'teams/01-data-a/spec_v1/f2_rule.py'


def run(*args):
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / 'report.json'
        done = subprocess.run([sys.executable, '-I', str(SCRIPT), '--packs', tmp, '--out', str(out), *args],
                              capture_output=True, text=True, timeout=300)
        return done, out.exists()


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class RefusedBeforeLoading(unittest.TestCase):
    def test_a_wrong_set_sha256_is_refused_and_no_report_is_written(self):
        done, wrote = run('--set', 'v2', '--set-sha256', '0' * 64)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('not the pinned', done.stderr)
        self.assertFalse(wrote)

    def test_a_missing_set_folder_is_refused(self):
        done, wrote = run('--set', 'no-such-set', '--set-sha256', '0' * 64)
        self.assertNotEqual(done.returncode, 0)
        self.assertIn('no fingerprint set', done.stderr)
        self.assertFalse(wrote)

    def test_f2_rule_is_not_edited(self):
        before = sha(F2_RULE)
        run('--set', 'v2', '--set-sha256', '0' * 64)
        self.assertEqual(sha(F2_RULE), before)


if __name__ == '__main__':
    unittest.main()
