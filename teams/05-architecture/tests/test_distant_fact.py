"""T2 (#891): the distant-fact scorer (lab5/sequence_length/distant_fact.py, #825 step 4).

Checks the parts that decide what the test measures: the items (where the fact sits, how far back, the control),
what a window keeps, the candidate scores (batched and padded rows give the same numbers as one row at a time), and
the paired comparison. A tiny random model stands in for a trained one; no accuracy is expected from it.
"""
from pathlib import Path
import sys
import unittest

import torch
from torch.nn import functional as F

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
sys.path.insert(0, str(TEAM / "lab5" / "sequence_length"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from test_week2_model import fixture  # noqa: E402
from week2.model import LanguageModel  # noqa: E402
import distant_fact as df  # noqa: E402


def encode(text):
    """A stand-in tokenizer: one id per character, inside the tiny model's vocabulary (2 to 30)."""
    return [2 + ord(ch) % 29 for ch in text]


def decode_digits(ids):
    """encode() maps the digit d to 2 + (48 + d) % 29; invert it."""
    table = {2 + (48 + d) % 29: str(d) for d in range(10)}
    return "".join(table[i] for i in ids)


def filler(n=5000):
    g = torch.Generator().manual_seed(5)
    stream = torch.randint(2, 31, (n,), generator=g).tolist()
    return {"en": stream, "hi": list(reversed(stream))}


class ItemTests(unittest.TestCase):
    def setUp(self):
        self.items = df.build_items(filler(), encode, n_items=3, k=5, seed=7)

    def test_same_seed_same_items_and_counts(self):
        again = df.build_items(filler(), encode, n_items=3, k=5, seed=7)
        self.assertEqual(df.items_digest(self.items), df.items_digest(again))
        self.assertNotEqual(df.items_digest(self.items), df.items_digest(df.build_items(filler(), encode, 3, 5, seed=8)))
        self.assertEqual(len(self.items), 2 * len(df.BINS) * 3 * len(df.CONDITIONS))

    def test_fact_sits_at_the_stated_distance_before_the_question(self):
        for it in self.items:
            lo, hi = df.BINS[it["bin"]]
            self.assertTrue(lo <= it["distance"] <= hi)
            if it["condition"] != "fact":
                continue
            fact = it["context"][df.LEAD:df.LEAD + it["fact_len"]]
            digits = it["candidates"][0][1:]               # the true code, without its leading space
            self.assertEqual(len(digits), 4)
            self.assertIn(digits, [fact[i:i + 4] for i in range(len(fact) - 3)])
            question = it["context"][df.LEAD + it["fact_len"] + it["distance"]:]
            t = df.TEMPLATES[it["lang"]]
            asked = [n for n in t["names"] if question == encode(t["question"].format(name=n))]
            self.assertEqual(len(asked), 1)                    # the text ends with the question, about one name
            self.assertEqual(fact, encode(t["fact"].format(name=asked[0], code=int(decode_digits(digits)))))
            self.assertEqual(len(set(map(tuple, it["candidates"]))), len(it["candidates"]))

    def test_removed_control_has_the_same_shape_and_no_fact(self):
        pairs = {}
        for it in self.items:
            pairs.setdefault(it["id"].rsplit("-", 1)[0], {})[it["condition"]] = it
        for p in pairs.values():
            a, b = p["fact"], p["removed"]
            self.assertEqual(len(a["context"]), len(b["context"]))
            self.assertEqual(a["candidates"], b["candidates"])
            s, e = df.LEAD, df.LEAD + a["fact_len"]
            self.assertEqual(a["context"][:s], b["context"][:s])
            self.assertEqual(a["context"][e:], b["context"][e:])
            self.assertNotEqual(a["context"][s:e], b["context"][s:e])

    def test_a_2048_window_cuts_far_facts_and_keeps_near_ones(self):
        for it in self.items:
            self.assertTrue(df.fact_visible(it, 4096), it["id"])
            self.assertEqual(df.fact_visible(it, 2048), it["bin"] != "far", it["id"])
            cut = df.cut_to_window(it["context"], it["candidates"][0], 2048)
            self.assertLessEqual(len(cut) + len(it["candidates"][0]), 2048)
            self.assertEqual(cut, it["context"][-len(cut):])


class ScoreTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(3)
        cfg, rows, lengths = fixture()
        self.model = LanguageModel(dict(cfg["model"], block_size=16), rows, lengths).eval()

    def reference(self, context, cand, window):
        ctx = df.cut_to_window(context, cand, window)
        ids = torch.tensor([ctx + cand])
        with torch.no_grad():
            logits = self.model(ids, torch.ones_like(ids, dtype=torch.bool))
        logp = F.log_softmax(logits[0].float(), -1)
        return float(sum(logp[len(ctx) - 1 + j, t] for j, t in enumerate(cand)))

    def test_batched_padded_scores_match_one_row_at_a_time(self):
        context = list(range(2, 22))                       # 20 tokens: cut to the window
        cands = [[5, 6, 7], [8, 9], [10, 11, 12, 13]]      # different lengths, so rows are padded
        got = df.candidate_logprobs(self.model, context, cands, 16)
        for g, cand in zip(got, cands):
            self.assertAlmostEqual(g, self.reference(context, cand, 16), places=4)

    def test_summary_and_compare(self):
        a = [dict(id=str(i), lang="en", bin="far", condition="fact", distance=3000, visible=True, correct=i < 3, margin=0.0)
             for i in range(10)]
        b = [dict(r, correct=r["correct"] or int(r["id"]) < 8) for r in a]
        s = df.summarize(a, 10)["en/far/fact"]
        self.assertEqual((s["n"], s["correct"]), (10, 3))
        self.assertTrue(s["ci95"][0] < 0.3 < s["ci95"][1])
        r = df.compare(dict(results=a, items_sha256="x"), dict(results=b, items_sha256="x"), resamples=2000)["en/far/fact"]
        self.assertAlmostEqual(r["diff"], 0.5)
        self.assertEqual((r["only_b"], r["only_a"]), (5, 0))
        self.assertGreater(r["ci95"][0], 0)
        same = df.compare(dict(results=a, items_sha256="x"), dict(results=a, items_sha256="x"), resamples=200)["en/far/fact"]
        self.assertEqual((same["diff"], same["ci95"]), (0.0, (0.0, 0.0)))
        with self.assertRaises(AssertionError):
            df.compare(dict(results=a, items_sha256="x"), dict(results=a, items_sha256="y"))


if __name__ == "__main__":
    unittest.main()
