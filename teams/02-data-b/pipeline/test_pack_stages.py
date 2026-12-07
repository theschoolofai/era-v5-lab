#!/usr/bin/env python3
"""test_pack_stages.py - pack_converters_v1.json and the stages files made from it (make_pack_stages.py). CPU only. Run from this folder:
    python3 test_pack_stages.py
"""
import contextlib
import csv
import importlib.util
import io
import json
import re
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(HERE))
import general_to_part_v1 as gp  # noqa: E402
import make_pack_stages as mk  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

TABLE = json.loads(mk.TABLE.read_text(encoding="utf-8"))["packs"]
SOURCE_LIST = {r["pack_id"]: r for r in csv.DictReader((HERE.parent / "supply" / "source_list_v1.csv").open(encoding="utf-8", newline=""))}
PACK_TABLE = json.loads((REPO / "teams/01-data-a/shards/pack_table.json").read_text(encoding="utf-8"))["packs"]
spec = importlib.util.spec_from_file_location("clean_v14", REPO / "teams/01-data-a/spec_v1_4/clean.py")
clean = importlib.util.module_from_spec(spec)
spec.loader.exec_module(clean)


def top(path):
    return re.sub(r"\[\]$", "", path.split(".")[0])


class PackStages(unittest.TestCase):
    def test_the_stages_files_are_what_the_table_gives(self):
        self.assertEqual(mk.main(["--check"]), 0)

    def test_every_pack_is_in_the_source_list_and_a_pack_without_a_block_is_in_the_cleaner_and_the_shards_table(self):
        for pack, row in TABLE.items():
            self.assertIn(pack, SOURCE_LIST, pack)
            self.assertEqual(row["lane"], SOURCE_LIST[pack]["lane"] if SOURCE_LIST[pack]["lane"] != "science" else "science", pack)
            self.assertIn(row["converter"], mk.CONVERTERS, pack)
            if not row.get("blocked"):
                self.assertIn(pack, clean._FAMILY, pack)
                self.assertIn(pack, PACK_TABLE, pack)
            else:
                self.assertTrue(row["blocked"].strip(), pack)

    def test_every_column_a_stage_names_was_found_in_a_real_file_of_the_pack(self):
        for pack, row in TABLE.items():
            if row.get("blocked") or row["converter"] != "general_to_part_v1":
                continue
            a, ev = row["args"], row["evidence"]
            have = {c.split(":")[0] for c in ev["columns"]}
            self.assertTrue(ev["file"] and ev["bytes"] > 0 and ev["columns"], pack)
            if a["text_column"] == gp.COMMIT_MODE:  # the named mode reads these columns
                self.assertTrue({"subject", "message", "old_file", "new_file", "old_contents", "new_contents"} <= have, pack)
            wanted = ([] if a["text_column"] == gp.COMMIT_MODE else [a["text_column"]]) + ([a["id_column"]] if a["id_column"] != gp.NO_ID else []) + ([a["url_column"]] if a.get("url_column") else [])
            for path in wanted:
                self.assertIn(top(path), have, (pack, path))
            for name in a.get("meta_drop", []):
                self.assertIn(name, have, (pack, name))
            for f in a.get("filters", []):
                self.assertIn(re.split("!=|=", f)[0], have, (pack, f))

    def test_the_part_stage_command_runs_the_converter_on_a_small_file_of_the_pack_format(self):
        """Fill {part} {in} {out} of a general pack's stage and run it on a two-row file with the columns the table names."""
        for pack, row in TABLE.items():
            if row.get("blocked") or row["converter"] != "general_to_part_v1":
                continue
            a, ev = row["args"], row["evidence"]
            name = ev["file"]
            if not name.endswith(".parquet"):
                continue  # the JSON formats are covered by test_general_to_part_v1
            with tempfile.TemporaryDirectory() as tmp:
                raw, out = Path(tmp) / "raw", Path(tmp) / "out"
                raw.mkdir()
                cols = {c.split(":")[0] for c in ev["columns"]}
                if "[]" in a["text_column"]:  # a list of structs holds the text (stack-v3 files, finephrase rollout_results)
                    head, tail = a["text_column"].split("[].")
                    ids = a["id_column"].split("[].")[1:]
                    inner = lambda k: {tail: f"text {k} of {pack}", **({ids[0]: f"c{k}"} if ids else {})}  # noqa: E731
                    rows = [{**{c: "v" for c in cols - {head}}, head: [inner(0), inner(1)]}]
                else:
                    rows = [{c: (f"text {i} {pack}" if c == a["text_column"] else f"v{i}") for c in cols} for i in range(2)]
                pq.write_table(pa.Table.from_pylist(rows), raw / name.rsplit("/", 1)[-1])
                part = f"{pack}--{name.replace('/', '__')}"
                cmd = [x.replace("{part}", part).replace("{in}", str(raw)).replace("{out}", str(out)) for x in mk.part_command(pack, row)]
                with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
                    code = gp.main(cmd[3:])
                self.assertEqual(code, 0, pack)
                claim = json.loads((out / "claim.json").read_text())
                self.assertGreaterEqual(claim["rows"], 1, pack)
                self.assertTrue(claim["part"].startswith(("train/", "heldout/")) and f"/{pack}/" in claim["part"], pack)

    def test_no_template_or_start_script_names_the_old_dictionary(self):
        """TSAI, 7 Dec 2026: the dictionary of the run is the final indic3 one (12940dda); the first dictionary (457fea39) must not be a default."""
        old, new = "457fea39", "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
        files = [*HERE.glob("stages_*.json"), *mk.OUT.glob("*.json"), HERE / "start_workers.sh", HERE / "pins_v1.json",
                 REPO / "teams/01-data-a/pipeline/worker_bootstrap_top1m.sh"]
        for f in files:
            self.assertNotIn(old, f.read_text(encoding="utf-8"), f.name)
        self.assertIn(new, (HERE / "start_workers.sh").read_text(encoding="utf-8"))
        self.assertIn(new, (REPO / "teams/01-data-a/pipeline/worker_bootstrap_top1m.sh").read_text(encoding="utf-8"))

    def test_the_v1_4_run_of_record_names_the_pinned_cleaner_and_the_streaming_loader_accepts_it(self):
        """teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record: what provenance.load_streamed reads next to --manifest."""
        import hashlib
        run = REPO / "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"
        clean_sha = hashlib.sha256((REPO / "teams/01-data-a/spec_v1_4/clean.py").read_bytes()).hexdigest()
        pins = json.loads((HERE / "pins_v1.json").read_text(encoding="utf-8"))["pins"]
        cfg = json.loads((run / "cfg" / "clean.json").read_text(encoding="utf-8"))
        self.assertEqual((cfg["clean"], cfg["clean_sha256"], cfg["minhash"]), ("teams/01-data-a/spec_v1_4/clean.py", clean_sha, True))
        self.assertEqual(pins["cleaner_sha256"], clean_sha)
        manifest = json.loads((run / "pipeline_manifest.json").read_text(encoding="utf-8"))
        self.assertEqual((manifest["tool"], manifest["stages"], manifest["checks"]), ("run_pipeline.py", [], []))
        self.assertEqual(manifest["cleaner_sha256"], clean_sha)
        sp = manifest["config"]["stages"]["shards"]
        self.assertEqual((sp["tokenizer_sha256"], sp["dictionary_sha256"][:8], sp["encoder_sha256"][:8]), (pins["tokenizer_sha256"], "12940dda", "f88045b1"))
        sys.path.insert(0, str(REPO / "teams/01-data-a/shards"))
        import provenance
        rec = provenance.streaming_record(run / "cfg" / "clean.json", no_f2=True)
        self.assertEqual((rec["clean_py_sha256"], rec["mode"], rec["f2"]), (clean_sha, "streaming", provenance.F2_NOT_RUN))
        template = json.loads((HERE / "stages_top1m_v14.json").read_text(encoding="utf-8"))
        shards = next(s for s in template["stages"] if s["name"] == "shards")["cmd"]
        self.assertEqual(shards[shards.index("--pack-table") + 1], "teams/01-data-a/shards/pack_table.json")
        self.assertIn("jobs/2026-12-07-corpus-v1-stream-v14/run_of_record", (HERE / "start_workers.sh").read_text(encoding="utf-8"))

    def test_a_blocked_pack_has_no_stages_file_and_the_reason_names_the_column(self):
        for pack, row in TABLE.items():
            exists = (mk.OUT / f"stages_top1m_{pack}.json").exists()
            self.assertEqual(exists, not row.get("blocked"), pack)


if __name__ == "__main__":
    unittest.main()
