"""The IndicCorpV2 packs are queued as one logical stream with the join-aware converter (PT-001, PT-002).

Every queue part id is accepted by the converter named in its stages file BEFORE any byte is transferred, the Hindi stream has no part that stops at a file joint,
and no pack of the pack table can reach the generic fallback."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_stream_queue as msq  # noqa: E402
import run_manifest as rm  # noqa: E402
import txt_to_part  # noqa: E402  (teams/04-ke2/txt_pieces, put on sys.path by make_stream_queue)

PIPELINE = HERE.parent
CAPS = PIPELINE.parent / "supply" / "source_list_v1_caps_10t.csv"
EIGHT = ["ind-as-indiccorp", "ind-brx-indiccorp", "ind-doi-indiccorp", "ind-gom-indiccorp", "ind-hi-indiccorp", "ind-mai-indiccorp", "ind-ne-indiccorp", "ind-pa-indiccorp"]


def test_the_eight_indiccorp_packs_are_stream_packs_and_nothing_else_is():
    assert msq.stream_packs() == EIGHT


@pytest.fixture(scope="module")
def queues(tmp_path_factory):
    out = {}
    for pack in EIGHT:
        d = tmp_path_factory.mktemp(pack)
        assert msq.main(["--pack", pack, "--out", str(d / "queue.jsonl"), "--caps", str(CAPS)]) == 0
        out[pack] = d
    return out


def test_every_queue_part_id_is_accepted_by_the_converter_before_transfer(queues):
    n = 0
    for pack, d in queues.items():
        for line in (d / "queue.jsonl").read_text().splitlines():
            part = json.loads(line)["part"]
            assert txt_to_part.parse_part(part)[0] == pack   # the converter's own guard: no --pcNNNNNN, no whole-file id
            n += 1
    assert n == 837   # the converter's README: 627 for hi, 837 for the eight packs


def test_the_stages_file_of_each_pack_names_the_stream_converter(queues):
    for pack in EIGHT:
        spec = json.loads((PIPELINE / "stages_packs" / f"stages_top1m_{pack}.json").read_text())
        assert spec["stages"][0]["cmd"][2] == "teams/04-ke2/txt_pieces/txt_to_part.py", pack


def test_the_hindi_stream_covers_its_three_files_exactly_once_across_both_joints():
    rows = txt_to_part.pack_files("ind-hi-indiccorp")
    stream = txt_to_part.tp.Stream([(r["path"], r["bytes"], None) for r in rows])
    pieces = txt_to_part.tp.plan(stream, txt_to_part.tp.PIECE_BYTES)
    assert len(rows) == 3 and len(pieces) == 627
    total = sum(r["bytes"] for r in rows)
    assert pieces[0].start == 0 or pieces[0].start is not None
    ends = [(p.file, p.start, p.end) for p in pieces]
    # a piece's own bytes never overlap its neighbour's and together they are every byte of every file
    per_file = {}
    for f, s, e in ends:
        per_file.setdefault(f, []).append((s, e))
    for r in rows:
        spans = per_file[r["path"]]
        assert spans[0][0] == 0 and spans[-1][1] == r["bytes"]
        assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))
    assert sum(e - s for _, s, e in ends) == total


def test_each_stream_queue_is_sealed_and_passes_the_real_validators(queues):
    for pack, d in queues.items():
        c = {k: (d / n).read_bytes() for k, n in (("queue", "queue.jsonl"), ("admission", "queue.jsonl.admission.json"), ("sample", "verify_sample.json"))}
        assert rm.validate_pack_content(pack, c) == [], pack


def test_the_admission_binds_the_converter_and_the_source_list(queues):
    adm = json.loads((queues["ind-hi-indiccorp"] / "queue.jsonl.admission.json").read_text())
    assert set(adm["inputs"]) >= {"registry_sha256", "caps_sha256", "source_list_sha256", "stream_converter_sha256"}
    assert adm["allocation"]["stream_rule"] == msq.STREAM_RULE and adm["allocation"]["per_pack"]["ind-hi-indiccorp"]["parts_in_catalog"] == 627


def test_a_source_list_other_than_the_converters_is_refused(tmp_path):
    other = tmp_path / "list.csv"
    other.write_text(txt_to_part.SOURCE_FILES.read_text())
    assert msq.main(["--pack", "ind-hi-indiccorp", "--out", str(tmp_path / "q.jsonl"), "--caps", str(CAPS), "--source-list", str(other)]) == 2


def test_a_pack_that_is_not_a_stream_pack_is_refused(tmp_path):
    assert msq.main(["--pack", "ind-bn-fw2", "--out", str(tmp_path / "q.jsonl"), "--caps", str(CAPS)]) == 2
    assert msq.main(["--is-stream", "ind-bn-fw2"]) == 3 and msq.main(["--is-stream", "ind-hi-indiccorp"]) == 0


def test_every_queued_pack_has_its_own_stages_file_so_no_pack_falls_back_to_a_default():
    import csv
    queued = [r["pack_id"] for r in csv.DictReader(open(CAPS, encoding="utf-8")) if r["queued"] == "yes"]
    have = {p.name for p in (PIPELINE / "stages_packs").glob("stages_top1m_*.json")}
    assert [p for p in queued if f"stages_top1m_{p}.json" not in have] == []


def test_materialize_pieces_keeps_the_first_pieces_the_cap_allows(tmp_path):
    import make_stream_queue as msq
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,cap_tokens_b,supply_tokens_b\nind-hi-indiccorp,2.5,10.0\nother,9,3\n")
    ids = [f"ind-hi-indiccorp--x--p{i:05d}" for i in range(100)]
    kept, rep = msq.materialize_pieces("ind-hi-indiccorp", ids, caps, 128_000_000)
    assert kept == ids[:25] and rep["selected_files"] == 25 and rep["fraction"] == 0.25 and rep["selected_bytes"] == 25 * 128_000_000
    kept, rep = msq.materialize_pieces("other", ids, caps, 128_000_000)
    assert kept == ids and rep["fraction"] == 1.0
    caps.write_text("pack_id,cap_tokens_b,supply_tokens_b\nind-hi-indiccorp,2.5,\n")
    with pytest.raises(msq.stream_v1.QueueRefused, match="cannot be turned into a selection"):
        msq.materialize_pieces("ind-hi-indiccorp", ids, caps, 128_000_000)


def test_review_ce28edf1_a_classifier_failure_is_not_a_non_stream_pack(tmp_path):
    import subprocess
    here = Path(__file__).resolve().parent
    repo = tmp_path / "repo"
    (repo / "teams/02-data-b/pipeline/run").mkdir(parents=True)
    (repo / "teams/02-data-b/supply").mkdir(parents=True)
    (repo / "teams/02-data-b/pipeline/run/make_stream_queue.py").write_text("import txt_to_part_does_not_exist\n")           # the converter's import fails: exit 1
    import shutil
    shutil.copy(here / "make_queue_one.sh", repo / "make_queue_one.sh")
    shutil.copy(here.parents[1] / "supply/catalog.py", repo / "teams/02-data-b/supply/catalog.py")
    (repo / "teams/02-data-b/supply/source_list_v1_files_t.csv").write_text("lane,pack_id,hub_id,revision,path,bytes,sha256,url\nl,pk,h,r,data/f,1," + "a" * 64 + ",u\n")
    r = subprocess.run(["bash", "make_queue_one.sh", "pk"], cwd=repo, env=dict(__import__("os").environ, PY=sys.executable, CAPS="x", PILOT_LEDGER="y"), capture_output=True, text=True)
    assert r.returncode == 1 and "classifier failed" in r.stdout and "NOT treated as a non-stream" in r.stdout
