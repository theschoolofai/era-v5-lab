"""A file that is not on the Hub (HPLT) is pinned by the 64-hex sha256 of its listing; a Hub file keeps the 40-hex commit rule."""
import pathlib
import sys
import unittest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import admission  # noqa: E402

C40, C64 = "a" * 40, "b" * 64
HUB = "https://huggingface.co/datasets/x/y/resolve/" + C40 + "/f.parquet"
HPLT = "https://data.hplt-project.org/three/sorted/hin_Deva/5_1.jsonl.zst"


class RevisionPin(unittest.TestCase):
    def test_a_40_hex_commit_passes_for_every_url(self):
        self.assertTrue(admission.revision_ok(C40, HUB))
        self.assertTrue(admission.revision_ok(C40, HPLT))
        self.assertTrue(admission.revision_ok(C40, ""))

    def test_a_64_hex_listing_pin_passes_only_off_the_hub(self):
        self.assertTrue(admission.revision_ok(C64, HPLT))
        self.assertFalse(admission.revision_ok(C64, HUB))
        self.assertFalse(admission.revision_ok(C64, "https://cdn.huggingface.co/x"))
        self.assertFalse(admission.revision_ok(C64, ""))

    def test_anything_else_is_refused(self):
        for rev in ("", "main", "a" * 39, "a" * 41, "a" * 63, "A" * 40, None):
            self.assertFalse(admission.revision_ok(rev, HPLT), rev)
            self.assertFalse(admission.revision_ok(rev, HUB), rev)


if __name__ == "__main__":
    unittest.main()
