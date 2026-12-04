"""Tests for caps_1t_v1.py (no network; the first class reads the files on main, the others use small stubs)."""
import csv
import io
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import caps_1t_v1 as c1  # noqa: E402


def run_main():
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "caps.csv"
        with redirect_stdout(io.StringIO()):
            c1.main(["--out", str(out)])
        return out.read_bytes()


class OnMain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.fresh = run_main()
        cls.caps = list(csv.DictReader(io.StringIO(cls.fresh.decode("utf-8"))))
        cls.sources = c1.read_csv(c1.INPUTS["source list"])

    def test_committed_csv_is_a_fresh_run_and_runs_are_identical(self):
        self.assertEqual((HERE / "source_list_v1_caps_1t.csv").read_bytes(), self.fresh)
        self.assertEqual(run_main(), self.fresh)

    def test_one_row_per_source_row_in_the_same_order(self):
        self.assertEqual([r["pack_id"] for r in self.caps], [r["pack_id"] for r in self.sources])
        self.assertEqual(len(self.caps), 79)

    def test_rows_1223_proposes_or_holds_are_not_queued(self):
        for s, c in zip(self.sources, self.caps):
            held = s["status"].startswith(("proposed", "on hold"))
            self.assertEqual(c["queued"], "no" if held else "yes", s["pack_id"])
            if held:
                self.assertEqual(float(c["cap_tokens_b"]), 0.0)
        self.assertEqual(sum(c["queued"] == "yes" for c in self.caps), 50)

    def test_every_group_demands_its_share_of_1t(self):
        shares = c1.group_shares(c1.read_csv(c1.INPUTS["lane shares"]), c1.read_csv(c1.INPUTS["Indic split"]))
        for g, (pct, _) in shares.items():
            d = sum(float(c["demand_tokens_b"]) for c in self.caps if c["group"] == g and c["queued"] == "yes")
            self.assertAlmostEqual(d, pct * 10, delta=0.01, msg=g)
        total = sum(float(c["demand_tokens_b"]) for c in self.caps if c["queued"] == "yes")
        self.assertAlmostEqual(total, 1000.0, delta=0.05)

    def test_cap_is_at_most_three_reads_and_a_group_reads_its_sources_alike(self):
        reads = {}
        for c in self.caps:
            if c["queued"] != "yes":
                continue
            sup, cap, dem = (float(c[k]) for k in ("supply_tokens_b", "cap_tokens_b", "demand_tokens_b"))
            self.assertLessEqual(cap, 3 * sup + 1e-3, c["pack_id"])
            self.assertAlmostEqual(float(c["shortfall_tokens_b"]), dem - cap, delta=2e-3)
            reads.setdefault(c["group"], set()).add(c["reads_in_first_1t"])
        for g, rs in reads.items():
            self.assertEqual(len(rs), 1, g)

    def test_code_adjacent_is_in_the_code_group(self):
        self.assertEqual({c["group"] for c in self.caps if c["lane"] == "code-adjacent"}, {"code"})

    def test_placeholder_lanes_keep_w1_ratio_and_add_up_to_42(self):
        lanes = {r["lane"]: float(r["share_pct"]) for r in c1.read_csv(c1.INPUTS["lane shares"])}
        self.assertAlmostEqual(sum(lanes.values()), 100.0)
        w1 = {"english": 33.5, "math": 14.8, "science": 4.5}
        for lane, w in w1.items():
            self.assertAlmostEqual(lanes[lane], 42 * w / sum(w1.values()), delta=0.01)


def src(pack, lane="code", gb="10", status="corpus v1", hub="o/d"):
    return dict(lane=lane, pack_id=pack, status=status, worker="shared", size_gb=gb, hub_id=hub)


class Rules(unittest.TestCase):
    def test_supply_rules_in_order(self):
        rows = [src("a"), src("b", hub="x/new"), src("c", lane="english", gb=""), src("d", gb="5"),
                src("e", status="proposed, #1223 group 1")]
        t1 = [dict(pack_id="a", tokens_p1536="6e9", tokens_card="", card_tokenizer=""),
              dict(pack_id="c", tokens_p1536="", tokens_card="1.9T", card_tokenizer="paper")]
        new = [dict(hub_id="x/new", tokens_p1536_B="2", stored_size_GB="4"),
               dict(hub_id="x/new", tokens_p1536_B="1", stored_size_GB="2")]
        s = c1.supply(rows, t1, new)
        self.assertEqual(s["a"][0], 6.0)
        self.assertTrue(s["a"][1].startswith("(a)"))
        self.assertAlmostEqual(s["b"][0], 5.0)  # 3 B / 6 GB x 10 GB
        self.assertTrue(s["b"][1].startswith("(b)"))
        self.assertEqual((s["c"][0], s["c"][2]), (1900.0, None))
        self.assertTrue(s["c"][1].startswith("(c)"))
        self.assertAlmostEqual(s["d"][0], 5 * (6 + 5) / 20)  # code rate over a and b: 11 B / 20 GB
        self.assertTrue(s["d"][1].startswith("(d)"))
        self.assertNotIn("e", s)

    def test_build_caps_at_three_reads_and_reports_the_shortfall(self):
        rows = [src("big"), src("small"), src("ind-xx-fw2", lane="indic"), src("p", status="on hold, #1223")]
        shares = {"code": (99.0, ""), "indic:xx": (1.0, "")}
        sup = {"big": (900.0, "", 1.0), "small": (100.0, "", 0.5), "ind-xx-fw2": (2.0, "", 0.25)}
        out = {r["pack_id"]: r for r in c1.build(rows, shares, sup)}
        self.assertEqual((out["big"]["demand_tokens_b"], out["small"]["demand_tokens_b"]), ("891.000", "99.000"))
        self.assertEqual(out["small"]["stored_gb_to_read"], "198.000")  # 99 B / 0.5 B per GB
        x = out["ind-xx-fw2"]  # demand 10 B on a 2 B source: 5 reads, capped at 3
        self.assertEqual((x["demand_tokens_b"], x["cap_tokens_b"], x["shortfall_tokens_b"]), ("10.000", "6.000", "4.000"))
        self.assertEqual((x["reads_in_first_1t"], x["unique_tokens_to_shard_b"], x["stored_gb_to_read"]),
                         ("3.000", "2.000", "8.000"))
        self.assertIn("over 3 reads", x["note"])
        self.assertEqual((out["p"]["queued"], out["p"]["cap_tokens_b"]), ("no", "0.000"))

    def test_shares_must_add_up(self):
        lanes = [dict(lane="indic", share_pct="8"), dict(lane="code", share_pct="91")]
        with self.assertRaises(SystemExit):
            c1.group_shares(lanes, [dict(lang="hi", share_of_batch_pct="8")])
        lanes[1]["share_pct"] = "92"
        with self.assertRaises(SystemExit):
            c1.group_shares(lanes, [dict(lang="hi", share_of_batch_pct="7.5")])
        self.assertEqual(c1.group_shares(lanes, [dict(lang="hi", share_of_batch_pct="8")])["indic:hi"][0], 8.0)

    def test_a_group_with_a_share_needs_a_queued_source(self):
        with self.assertRaises(SystemExit):
            c1.build([src("a")], {"code": (50.0, ""), "math": (50.0, "")}, {"a": (1.0, "", 1.0)})


if __name__ == "__main__":
    unittest.main()
