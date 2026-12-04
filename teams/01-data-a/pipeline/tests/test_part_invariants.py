"""R3 tests: part_invariants.py and s3_readback.py on a made-up run in the formats the stages write (ledger.py's columns,
clean_job.py's reports, shard_writer.py's shard files and run_shards.py's summary). No real data, no network.

  python -m pytest teams/01-data-a/pipeline/tests/test_part_invariants.py -q

The run: train/code-go/part-00000 has 6 raw rows (cleaner drop by RULE-A, a dedup copy, an F2 drop, 3 final: 2 written,
1 left out as secret); train/en-dclm/part-00000 has 3 (a drop by RULE-B, 2 written); heldout/code-go/part-00000 has 2,
both final and not sharded.
"""
import hashlib
import json
import shutil
import subprocess
import sys

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from conftest import PIPELINE
import part_invariants as pi
import s3_readback as s3r

EOS = 130822
# raw part -> [(doc_id, ledger final outcome, n_tokens if written, left-out reason)]
RUN = {
    ("train", "code-go/part-00000.parquet"): [("g0", "dropped_by_clean", None, None), ("g1", "removed_by_dedup", None, None),
                                               ("g2", "dropped_by_f2", None, None), ("g3", "kept", 3, None),
                                               ("g4", "kept", None, "secret"), ("g5", "kept", 5, None)],
    ("train", "en-dclm/part-00000.parquet"): [("e0", "kept", 4, None), ("e1", "dropped_by_clean", None, None),
                                               ("e2", "kept", 2, None)],
    ("heldout", "code-go/part-00000.parquet"): [("h0", "kept", None, None), ("h1", "kept", None, None)],
}
RULES = {("train", "code-go/part-00000.parquet"): "RULE-A", ("train", "en-dclm/part-00000.parquet"): "RULE-B"}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_ledger(run):
    by_pack = {}
    for (split, part), docs in RUN.items():
        pack = part.split("/")[0]
        kept = [d for d in docs if d[1] != "dropped_by_clean"]
        for i, (doc_id, final, _, _) in enumerate(docs):
            row = {"split": split, "part": part, "doc_id": doc_id, "final": final,
                   "clean_action": "drop" if final == "dropped_by_clean" else "keep",
                   "dedup_role": "removed" if final == "removed_by_dedup" else ("none" if final != "dropped_by_clean" else None),
                   "f2_action": {"dropped_by_f2": "dropped", "kept": "kept"}.get(final),
                   "final_part": part if final == "kept" else None}
            by_pack.setdefault((split, pack), []).append(row)
    for (split, pack), rows in by_pack.items():
        (run / "ledger" / split).mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(rows), run / "ledger" / split / f"{pack}.parquet")


def write_reports(run):
    for (split, part), docs in RUN.items():
        drops = sum(d[1] == "dropped_by_clean" for d in docs)
        rule = RULES.get((split, part), "RULE-A")
        report = {"part": f"{split}/{part}", "input_rows": len(docs), "output_rows": len(docs) - drops, "errors": 0,
                  "actions": {"keep": len(docs) - drops, "fix": 0, "drop": drops},
                  "rule_counts": {rule: {"keep": len(docs) - drops, "fix": 0, "drop": drops, "error": 0},
                                  "RULE-C": {"keep": len(docs) - drops, "fix": 0, "drop": 0, "error": 0}}}
        path = run / "clean" / "reports" / split / (part + ".json")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(report), encoding="utf-8")


def write_shard(out, sid, key, docs):
    tokens = sum(n for _, n in docs)
    header = np.zeros(256, dtype="<i4")
    header[:3] = [20261025, 2, tokens]
    with open(out / f"{sid}.bin", "wb") as f:
        header.tofile(f)
        for _, n in docs:
            np.array([7] * (n - 1) + [EOS], dtype="<u4").tofile(f)
    np.save(out / f"{sid}.idx.npy", np.concatenate([[0], np.cumsum([n for _, n in docs])]).astype(np.int64))
    pq.write_table(pa.Table.from_pylist([{"doc_id": d, "input_part": key, "input_row": i, "n_tokens": n}
                                         for i, (d, n) in enumerate(docs)]), out / f"{sid}.docs.parquet")
    (out / f"{sid}.quality_report.json").write_text(json.dumps({"shard_id": sid}), encoding="utf-8")
    names = {"payload": ".bin", "index": ".idx.npy", "sample_metadata": ".docs.parquet", "quality_report": ".quality_report.json"}
    m = {"shard_id": sid, "pack_id": key.split("/")[1], "split": key.split("/")[0], "doc_count": len(docs),
         "token_count": tokens, "payload_bytes": (out / f"{sid}.bin").stat().st_size}
    m |= {f"{k}_uri": sid + s for k, s in names.items()} | {f"{k}_sha256": sha(out / (sid + s)) for k, s in names.items()}
    (out / f"{sid}.json").write_text(json.dumps(m), encoding="utf-8")
    return tokens


def write_shards(run):
    out = run / "shards"
    out.mkdir(parents=True)
    (out / "cleaning_pipeline.json").write_text("{}", encoding="utf-8")
    parts = {}
    for (split, part), docs in RUN.items():
        key, final = f"{split}/{part}", [d for d in docs if d[1] == "kept"]
        if split == "heldout":
            parts[key] = {"pack_id": part.split("/")[0], "status": "not_sharded", "reason": "held-out"}
            continue
        sid = f"{part.split('/')[0]}-train-000000"
        written = [(d, n) for d, _, n, why in final if why is None]
        tokens = write_shard(out, sid, key, written)
        left = {r: sum(1 for d in final if d[3] == r) for r in ("secret", "empty", "special", "roundtrip", "oversize")}
        parts[key] = {"pack_id": part.split("/")[0], "status": "written", "rows_in_part": len(final), "rows_read": len(final),
                      "truncated": False, "docs": len(written), "tokens": tokens, "left_out": left,
                      "shards": [{"shard_id": sid, "docs": len(written), "tokens": tokens, "first_row": 0, "rows_read": len(final)}]}
    (out / "shards_summary.json").write_text(json.dumps({"run_id": "made-up", "settings": {}, "parts": parts}), encoding="utf-8")


@pytest.fixture
def run(tmp_path):
    run = tmp_path / "run"
    write_ledger(run)
    write_reports(run)
    write_shards(run)
    return run


def check(run):
    return pi.check(run / "clean", run / "ledger", run / "shards")


def edit_json(path, change):
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


# --- part_invariants ---------------------------------------------------------------------------------------------------

def test_valid_run_passes_with_every_drop_named(run):
    r = check(run)
    assert r["ok"], r["problems"]
    go = r["parts"]["train/code-go/part-00000.parquet"]
    assert (go["rows_in"], go["written_docs"], go["written_tokens"]) == (6, 2, 8)
    assert go["dropped"] == {"clean:RULE-A": 1, "dedup:removed": 1, "f2:dropped": 1, "shard:secret": 1}
    assert r["parts"]["heldout/code-go/part-00000.parquet"]["dropped"] == {"shard:not_sharded": 2}
    t = r["totals"]
    assert (t["rows_in"], t["written_docs"], t["written_tokens"], t["shards"]) == (11, 4, 14, 2)
    assert t["rows_in_equals_written_plus_dropped"]


def test_cleaner_drops_per_rule_must_add_up(run):
    edit_json(run / "clean/reports/train/code-go/part-00000.parquet.json",
              lambda d: d["rule_counts"]["RULE-C"].update(drop=1))
    assert any("drops per rule sum to 2" in p for p in check(run)["problems"])


def test_report_and_ledger_must_agree_on_rows_in(run):
    edit_json(run / "clean/reports/train/en-dclm/part-00000.parquet.json",
              lambda d: d.update(input_rows=4, output_rows=3, actions={"keep": 3, "fix": 0, "drop": 1}))
    assert any("input_rows 4 != ledger rows 3" in p for p in check(run)["problems"])


def test_shard_tokens_must_equal_per_document_tokens(run):
    docs = run / "shards/code-go-train-000000.docs.parquet"
    t = pq.read_table(docs)
    pq.write_table(t.set_column(t.schema.get_field_index("n_tokens"), "n_tokens", pa.array([3, 6], pa.int64())), docs)
    problems = check(run)["problems"]
    assert any("token counts disagree" in p and "sum of docs n_tokens = 9" in p for p in problems)
    assert any("tokens in shards: summary 8 tokens" in p for p in problems)


def test_summary_tokens_must_match_the_shards(run):
    edit_json(run / "shards/shards_summary.json",
              lambda d: d["parts"]["train/en-dclm/part-00000.parquet"].update(tokens=7))
    assert any("en-dclm" in p and "tokens or docs are not the sum" in p for p in check(run)["problems"])


def test_a_final_row_neither_written_nor_left_out_fails(run):
    edit_json(run / "shards/shards_summary.json",
              lambda d: d["parts"]["train/code-go/part-00000.parquet"]["left_out"].update(secret=0))
    problems = check(run)["problems"]
    assert any("3 final rows != 2 written + 0 left out" in p for p in problems)
    assert any("rows in 6 != written 2 + dropped 3" in p for p in problems)


def test_inconsistent_ledger_row_fails(run):
    path = run / "ledger/train/en-dclm.parquet"
    rows = pq.read_table(path).to_pylist()
    rows[0]["final_part"] = None  # kept, but in no final part
    pq.write_table(pa.Table.from_pylist(rows), path)
    assert any("kept but in no final part" in p for p in check(run)["problems"])


def test_missing_shard_file_and_unlisted_shard_fail(run):
    (run / "shards/en-dclm-train-000000.json").unlink()
    shutil.copy(run / "shards/code-go-train-000000.json", run / "shards/code-go-train-000009.json")
    edit_json(run / "shards/code-go-train-000009.json", lambda d: d.update(shard_id="code-go-train-000009"))
    problems = check(run)["problems"]
    assert any("no manifest on disk: ['en-dclm-train-000000']" in p for p in problems)
    assert any("not in shards_summary.json: ['code-go-train-000009']" in p for p in problems)


def test_cli_writes_outputs_and_exits_1_on_failure(run, tmp_path):
    cmd = [sys.executable, "-I", str(PIPELINE / "part_invariants.py"), "--run", str(run), "--out", str(tmp_path / "ok")]
    assert subprocess.run(cmd, capture_output=True).returncode == 0
    report = json.loads((tmp_path / "ok/part_invariants.json").read_text(encoding="utf-8"))
    assert report["ok"] and (tmp_path / "ok/part_invariants.csv").read_text(encoding="utf-8").startswith("part,status")
    edit_json(run / "shards/shards_summary.json", lambda d: d["parts"].pop("train/en-dclm/part-00000.parquet"))
    cmd[-1] = str(tmp_path / "bad")
    assert subprocess.run(cmd, capture_output=True).returncode == 1
    assert not json.loads((tmp_path / "bad/part_invariants.json").read_text(encoding="utf-8"))["ok"]


# --- s3_readback --------------------------------------------------------------------------------------------------------

class Body:
    def __init__(self, data):
        self.data = data

    def iter_chunks(self, size):
        for i in range(0, len(self.data), size):
            yield self.data[i:i + size]


class FakeS3:
    """get_object over an in-memory bucket, as boto3's client returns it."""
    def __init__(self):
        self.objects = {}

    def upload_folder(self, folder, bucket, prefix):
        for p in folder.iterdir():
            self.objects[(bucket, f"{prefix}/{p.name}")] = p.read_bytes()

    def get_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise FileNotFoundError(f"NoSuchKey {Key}")
        return {"Body": Body(self.objects[(Bucket, Key)])}


S3 = "s3://made-up-bucket/corpus/shards"


@pytest.fixture
def uploaded(run):
    client = FakeS3()
    client.upload_folder(run / "shards", "made-up-bucket", "corpus/shards")
    return client


def test_read_back_of_every_shard_allows_deletion(run, uploaded, tmp_path):
    r = s3r.verify(run / "shards", S3, client=uploaded, check_local=True)
    assert r["verified"] and r["raw_deletion_allowed"] and not r["problems"]
    assert r["counts"]["shards"] == 2 and r["counts"]["objects"] == 2 * 5 + 2 and r["counts"]["ok"] == 12
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(r), encoding="utf-8")
    assert s3r.gate(receipt, run / "shards") == []


def test_a_changed_byte_in_s3_blocks_deletion(run, uploaded):
    key = ("made-up-bucket", "corpus/shards/code-go-train-000000.bin")
    data = bytearray(uploaded.objects[key])
    data[-1] ^= 1
    uploaded.objects[key] = bytes(data)
    r = s3r.verify(run / "shards", S3, client=uploaded)
    assert not r["raw_deletion_allowed"]
    assert [o["status"] for o in r["objects"] if o["key"] == key[1]] == ["sha256 mismatch"]


def test_a_missing_or_short_object_blocks_deletion(run, uploaded):
    del uploaded.objects[("made-up-bucket", "corpus/shards/en-dclm-train-000000.idx.npy")]
    key = ("made-up-bucket", "corpus/shards/code-go-train-000000.bin")
    uploaded.objects[key] = uploaded.objects[key][:-4]
    r = s3r.verify(run / "shards", S3, client=uploaded)
    statuses = {o["key"].rsplit("/", 1)[1]: o["status"] for o in r["objects"]}
    assert statuses["en-dclm-train-000000.idx.npy"].startswith("error: FileNotFoundError")
    assert statuses["code-go-train-000000.bin"] in ("sha256 mismatch", "size mismatch")
    assert not r["verified"] and r["counts"]["failed"] == 2


def test_dry_run_plans_without_network_and_never_allows_deletion(run, tmp_path):
    out = tmp_path / "dry.json"
    code = s3r.main(["--shards", str(run / "shards"), "--s3", S3, "--out", str(out), "--dry-run", "--check-local"])
    r = json.loads(out.read_text(encoding="utf-8"))
    assert code == 0 and r["dry_run"] and not r["raw_deletion_allowed"]
    assert {o["status"] for o in r["objects"]} == {"planned"} and r["counts"]["objects"] == 12
    assert "the receipt is from a dry run" in s3r.gate(out, run / "shards")


def test_gate_refuses_when_the_shards_changed_after_the_read_back(run, uploaded, tmp_path):
    receipt = tmp_path / "receipt.json"
    receipt.write_text(json.dumps(s3r.verify(run / "shards", S3, client=uploaded)), encoding="utf-8")
    edit_json(run / "shards/shards_summary.json", lambda d: d.update(run_id="another"))
    assert any("shards changed after the read-back" in p for p in s3r.gate(receipt, run / "shards"))


def test_pack_split_layout_and_local_check(run, uploaded):
    objects, _, problems = s3r.plan(run / "shards", S3, layout="pack-split", check_local=True)
    assert not problems
    assert "corpus/shards/code-go/train/code-go-train-000000.bin" in {o["key"] for o in objects}
    (run / "shards/en-dclm-train-000000.quality_report.json").write_text("{}", encoding="utf-8")
    _, _, problems = s3r.plan(run / "shards", S3, check_local=True)
    assert any("quality_report.json sha256 differs" in p for p in problems)


def test_bad_s3_uri_is_refused(run):
    with pytest.raises(ValueError):
        s3r.plan(run / "shards", "https://example.org/shards")
