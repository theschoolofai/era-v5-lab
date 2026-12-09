"""V4-PK-001 and V4-PK-002: the pilot token cap is compiled into admission (CORE too) and a cap rejection stops the dataset for good."""
import csv
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "registry"))
import admission  # noqa: E402
import pilot_ledger as pl  # noqa: E402
import stream_v1 as sv  # noqa: E402
import test_queue_admission_v3 as qt  # noqa: E402

SUPPLY = HERE.parent / "supply"
REGISTRY = HERE.parent / "registry" / "source_registry_v1.csv"
CAPS = SUPPLY / "source_list_v1_caps_1t.csv"


class CommittedMetadata(unittest.TestCase):
    """V4-PK-001: the three 50M Nemotron pilots resolve to a 50,000,000-token ceiling, whatever the registry says."""
    def rows(self, pack):
        out = []
        for name in ("source_list_v1_files_code.csv", "source_list_v1_files_math.csv"):
            with open(SUPPLY / name, newline="", encoding="utf-8") as f:
                out += [r for r in csv.DictReader(f) if r["pack_id"] == pack]
        self.assertTrue(out, pack)
        return out

    def test_the_three_nemotron_packs_have_a_50m_ceiling(self):
        for pack in ("code-nemotron-code-v2", "code-nemotron-cc-code", "math-nemotron-cc-math"):
            m = admission.build(str(REGISTRY), str(CAPS), self.rows(pack), pilot_ledger_id="x")
            self.assertEqual(m["packs"][pack]["ceiling_tokens"], 50_000_000, pack)
            self.assertEqual(m["packs"][pack]["pilot_cap_tokens"], 50_000_000, pack)


class Cap(qt.Fixture):
    N = 5

    def set_caps(self, **pilot_cap):
        with open(self.caps, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=["lane", "lane_cap_b", "pack_id", "queued", "cap_tokens_b", "pilot_cap_tokens"])
            w.writeheader()
            for p in ("ind-hi-fw2", "ind-gu-fw2"):
                w.writerow(dict(lane=f"l-{p}", lane_cap_b="", pack_id=p, queued="yes", cap_tokens_b="1", pilot_cap_tokens=pilot_cap.get(p, "")))

    def test_core_with_a_pilot_cap_gets_a_ceiling_and_pilot_with_a_smaller_cap_takes_it(self):
        self.set_caps(**{"ind-hi-fw2": "10", "ind-gu-fw2": "10"})   # registry: CORE none, PILOT 1000
        m = admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")
        self.assertEqual(m["packs"]["ind-hi-fw2"]["ceiling_tokens"], 10)       # CORE sampled as a pilot
        self.assertEqual(m["packs"]["ind-gu-fw2"]["ceiling_tokens"], 10)       # the smaller of 1000 and 10
        self.set_caps(**{"ind-gu-fw2": "5000"})
        m = admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")
        self.assertIsNone(m["packs"]["ind-hi-fw2"]["ceiling_tokens"])          # no cap: nothing changes
        self.assertEqual(m["packs"]["ind-gu-fw2"]["ceiling_tokens"], 1000)     # the registry ceiling is the smaller one
        self.set_caps(**{"ind-gu-fw2": "-3"})
        with self.assertRaises(admission.AdmissionRefused):
            admission.build(str(self.reg), str(self.caps), self.rows, pilot_ledger_id="x")

    def test_a_core_pack_with_a_pilot_cap_needs_the_ledger(self):
        self.set_caps(**{"ind-hi-fw2": "10"})
        with self.assertRaises(admission.AdmissionRefused):
            admission.build(str(self.reg), str(self.caps), [r for r in self.rows if r["pack_id"] == "ind-hi-fw2"])

    def run_loop(self, pack, workdir, staged, store="first"):
        q = self.tmp / "run" / "queue.jsonl"
        if not q.exists():
            rc, so, se = self.make(q, packs=(pack,))
            self.assertEqual(rc, 0, so + se)
        adm = sv.load_admission(str(q) + ".admission.json")
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text(json.dumps({'fixture':sys.argv[2]})); f=open(sys.argv[3],'a'); f.write(sys.argv[2]+'\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged)]}]
        logs = []
        counts = sv.run(q, sv.LocalStore(self.tmp / store / "corpus" / "shared"), stages, workdir, worker_class="shared", upload=["*.json"],
                        record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                        idle_shutdown=0, poll=0, log=logs.append)
        return adm, counts, logs

    def check_stops(self, pack):
        staged = self.tmp / "staged.txt"
        adm, counts, logs = self.run_loop(pack, self.tmp / "work", staged)
        ds = adm["packs"][pack]["dataset_id"]
        executed = len(staged.read_text().splitlines())
        # five parts of 6 tokens, cap 10: the first is kept, the second is refused after its encoding, and then NOTHING else starts
        self.assertEqual(executed, 2, (executed, counts, logs))
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.exhausted(self.ledger, ds, 10))
        self.assertEqual(pl.stop_reason(self.ledger, ds)["tokens"], 6)
        # a restart (a new worker, the same ledger) starts no encoder at all, and the rejection does not reopen the budget
        adm, counts, logs = self.run_loop(pack, self.tmp / "work2", staged, store="restart")   # a new worker on a new store, the same ledger
        # V5-PK-001: only the part that already owns the charge (f0) may run again, to publish into the new store; no other part starts
        self.assertEqual(len(staged.read_text().splitlines()), 3)
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.exhausted(self.ledger, ds, 10))
        # only an explicit clear reopens it
        pl.clear_stop(self.ledger, ds)
        self.assertIsNone(pl.stop_reason(self.ledger, ds))

    def test_five_parts_cap_ten_stops_after_the_first_rejection_pilot_pack(self):
        self.set_caps(**{"ind-gu-fw2": "10"})
        self.check_stops("ind-gu-fw2")

    def test_five_parts_cap_ten_stops_after_the_first_rejection_core_pack(self):
        self.set_caps(**{"ind-hi-fw2": "10"})
        self.check_stops("ind-hi-fw2")

    def test_the_ledger_records_the_stop_before_it_raises_and_never_charges_the_rejected_part(self):
        led = self.tmp / "l.json"
        pl.charge_tokens(led, "d", "p0", 6, 10)
        with self.assertRaises(pl.PilotExhausted):
            pl.charge_tokens(led, "d", "p1", 6, 10)
        self.assertEqual(pl.charged_total(led, "d"), 6)
        self.assertTrue(pl.exhausted(led, "d", 10))
        with self.assertRaises(pl.PilotExhausted):                       # a retry of the same rejection stays rejected
            pl.charge_tokens(led, "d", "p1", 6, 10)
        self.assertEqual(pl.charged_total(led, "d"), 6)
        self.assertFalse(pl.exhausted(led, "d", None))                   # no ceiling, no stop


    def test_v5_pk001_a_charged_part_finishes_publication_after_a_failed_upload_without_a_second_charge_or_encoding(self):
        self.set_caps(**{"ind-gu-fw2": "6"})                       # one part of 6 tokens fills the cap exactly
        pack, staged = "ind-gu-fw2", self.tmp / "staged.txt"
        q = self.tmp / "run" / "queue.jsonl"
        self.assertEqual(self.make(q, packs=(pack,))[0], 0)
        adm = sv.load_admission(str(q) + ".admission.json")
        ds = adm["packs"][pack]["dataset_id"]
        script = ("from pathlib import Path; import sys,json; p=Path(sys.argv[1]); p.mkdir(parents=True,exist_ok=True); "
                  "(p/'fixture.json').write_text(json.dumps({'fixture':sys.argv[2]})); f=open(sys.argv[3],'a'); f.write(sys.argv[2]+'\\n'); f.close()")
        stages = [{"name": "fixture", "cmd": [sys.executable, "-B", "-c", script, "{out}", "{part}", str(staged)]}]
        store_dir = self.tmp / "s" / "corpus" / "shared"
        fail = {"on": True}

        class Flaky(sv.LocalStore):
            def put_file(self, *a, **k):
                if fail["on"]:
                    raise OSError("injected storage failure")
                return super().put_file(*a, **k)

        def go(store):
            return sv.run(q, store, stages, self.tmp / "work", worker_class="shared", upload=["*.json"],
                          record=lambda out: {"pins": {}, "counts": {"tokens": 6}}, admission=adm, pilot_ledger=self.ledger,
                          idle_shutdown=0, poll=0, log=lambda m: None)
        c1 = go(Flaky(store_dir))
        self.assertEqual(c1["done"], 0)
        first_part = staged.read_text().splitlines()[0]
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)
        self.assertTrue(pl.owns_charge(self.ledger, ds, first_part))
        fail["on"] = False                                          # the storage is healthy again: a restart of the actual worker
        executed_before = len(staged.read_text().splitlines())
        go(sv.LocalStore(store_dir))
        self.assertTrue((store_dir / "done" / f"{first_part}.json").exists(), "the charged part commits")
        self.assertEqual(len(staged.read_text().splitlines()), executed_before, "no second encoding, no other part starts")
        self.assertEqual(pl.charged_total(self.ledger, ds), 6)    # the charge is unchanged
        self.assertTrue(pl.exhausted(self.ledger, ds, 6))        # later parts stay stopped
        self.assertFalse(pl.owns_charge(self.ledger, ds, "another-part"))


if __name__ == "__main__":
    unittest.main()
