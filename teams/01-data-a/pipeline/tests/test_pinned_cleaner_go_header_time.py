"""The pinned cleaner must clean a Go file with a run of blank lines in its header in well under a minute.

DA-E1-001 (code-go, clean.py:592-603) looks for a generated-code marker with
(?im)^\\s*(?://|/\\*|\\*)?\\s*(?:code generated\\b|...) in the text before the package clause (or the first 2,000
characters when there is none, or the first 40 lines when that text is longer than 4,000 characters) and in the 1,500
characters after it. \\s also matches a newline, so in a run of blank lines the pattern starts at every line, and the
two \\s* split the rest of the run in every way before the marker words fail: about n**3 / 6 steps for n blank lines.
1,500 blank lines after `package main` take minutes; 4,000 before the package clause would take far longer. The clean
job has no deadline of its own: the stream ends the stage after 1,800 s with no output (stream_v1.py:1528), and every
retry meets the same file, so the part is lost.

The test runs clean() on such a file (`package main`, 1,500 blank lines, `func main() {}`) in a child process with a
deadline of DEADLINE s. The control is the same file with 100 blank lines, which finishes in under a second (most of
it loading clean.py) on main. The runs and the setup checks (the cleaner is the pinned one; the control finished, inside the deadline) are in
setUpClass, so a broken setup is reported as an error, not as the expected failure.

Expected to fail on main 0863fad3 (clean.json pins spec_v1_5/clean.py, caabce25...): the child is still running at the
deadline. Remove @unittest.expectedFailure when clean.json pins a cleaner with the fix (for example [ \\t]* in place of both \\s*, which finds the same markers:
any match that crosses a newline also matches from the marker's own line); until then a pass is an unexpected success.

  cd teams/01-data-a/pipeline/tests && python -m pytest test_pinned_cleaner_go_header_time.py -q
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import unittest

REPO = Path(__file__).resolve().parents[4]
PIN = json.loads((REPO / "teams/01-data-a/pipeline/clean.json").read_text(encoding="utf8"))
CLEAN = REPO / PIN["clean"]                              # the cleaner the pipeline runs (clean.json)
DEADLINE = 30                                            # seconds; main takes minutes, the control under 1
CHILD = r"""
import importlib.util, sys
spec = importlib.util.spec_from_file_location("pinned_clean_go_header", sys.argv[1])
clean = importlib.util.module_from_spec(spec); spec.loader.exec_module(clean)
text = "package main\n" + "\n" * int(sys.argv[2]) + "func main() {}\n"
print(clean.clean({"doc_id": "x", "pack_id": "code-go", "lang_label": "go", "url": "", "text": text})[0])
"""


def clean_go_file(blank_lines):
    """(seconds, action) for clean() on the Go file in a child process; action None when the deadline passed."""
    start = time.perf_counter()
    try:
        out = subprocess.run([sys.executable, "-c", CHILD, str(CLEAN), str(blank_lines)],
                             capture_output=True, text=True, timeout=DEADLINE)
    except subprocess.TimeoutExpired:
        return time.perf_counter() - start, None
    if out.returncode:
        raise AssertionError(f"setup: clean() failed on the Go file with {blank_lines} blank lines: {out.stderr[-300:]}")
    return time.perf_counter() - start, out.stdout.strip()


class GoHeaderBlankLinesTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if hashlib.sha256(CLEAN.read_bytes()).hexdigest() != PIN["clean_sha256"]:
            raise AssertionError(f"setup: {PIN['clean']} is not the pinned cleaner ({PIN['clean_sha256'][:12]}...)")
        cls.control = clean_go_file(100)
        if cls.control[1] is None:
            raise AssertionError(f"setup: the control (100 blank lines) did not finish in {DEADLINE} s")
        cls.long = clean_go_file(1500)

    def test_control_100_blank_lines_finish_inside_the_deadline(self):
        self.assertEqual(self.control[1], "keep")

    @unittest.expectedFailure
    def test_1500_blank_lines_after_the_package_clause_finish_inside_the_deadline(self):
        seconds, action = self.long
        self.assertIsNotNone(action, f"clean() on a Go file with 1,500 blank lines after `package main` was still running after "
                                     f"{seconds:.0f} s (DA-E1-001's ^\\s*...\\s* backtracks over the run; the control took "
                                     f"{self.control[0]:.1f} s)")


if __name__ == "__main__":
    unittest.main()
