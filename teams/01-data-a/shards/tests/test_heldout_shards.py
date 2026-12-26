"""heldout_shards.py: a fixed held-out set (a .jsonl of {"id", "text"}, such as Team 5's heldout_v1) written as validation shards with
the dictionary's unit encoder (#2047).

What it checks: every document is written once, in file order, with the encoder's own ids, its id as doc_id and its line as
input_row; the shards pass Team 9's shard contract and load through Team 6's read_shards (the reader of the trainer's
--heldout-shards, #2093); the manifest names the input file and its sha256;
another input file, a malformed set or a used --out is refused; a document that shard_writer.py would leave out stops the run,
named with its reason, and nothing is written. The dictionary, byte table and encoder are the stand-ins of dictionary_stand_in.py
(the real ones are not public; the encoder is a program that runs the fake one, so these tests are skipped on Windows).

  python -m pytest teams/01-data-a/shards/tests/test_heldout_shards.py -q
"""
import hashlib
import json
import os
import shutil
import subprocess
import sys
import unicodedata
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import pytest

HERE = Path(__file__).resolve().parent
SHARDS = HERE.parent
REPO = SHARDS.parents[2]
for p in (HERE, SHARDS, SHARDS.parent / "pipeline", REPO / "teams" / "09-evaluation" / "val_bpb"):
    sys.path.insert(0, str(p))
import byte_table as bt  # noqa: E402
import dictionary_stand_in as si  # noqa: E402
import heldout_shards as hs  # noqa: E402
import shard_contract  # noqa: E402  (Team 9's contract of the evaluation readers)
from tokenize_stage import Dictionary, UnitTokenizer  # noqa: E402
from dataio.loader import open_shard  # noqa: E402  (G6's reader; shard_writer.py, which heldout_shards imports, put its folder on the path)
from dataio.mixture.shards import doc_tables, read_shards  # noqa: E402  (Team 6's shard reader, which the trainer's --heldout-shards uses)

pytestmark = pytest.mark.skipif(os.name == "nt", reason="the fake encoder is a shell script here")
HELDOUT = REPO / "teams" / "05-architecture" / "heldout_v1" / "data"
COMMIT = "c" * 40  # --script-commit in every run here, so a test does not depend on this checkout's git state
DOCS = [("h-000", " w1 w2 w5"), ("h-001", "<EMAIL> w3 <PHONE>"), ("h-002", "The tide rises twice a day.\nSecond line, with café."),
        ("h-003", "café w4"), ("h-004", " w1"), ("h-005", "ಕನ್ನಡ ಪಠ್ಯ, ଓଡ଼ିଆ")]  # h-003: NFD input, NFC output


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FAKE_ENC", raising=False)
    monkeypatch.delenv("SUPERTOK_ENC", raising=False)


@pytest.fixture
def dic(tmp_path):
    stand_in = si.make(tmp_path / "dictionary", n_words=20, dup_rows=3)
    stand_in.program = si.executable_encoder(tmp_path)
    return stand_in


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_set(folder, docs=DOCS, lines=None):
    """The set as a .jsonl (one {"id", "text"} a line, as heldout_v1 is written), or these raw lines."""
    path = Path(folder) / "heldout_x.jsonl"
    body = lines if lines is not None else [json.dumps({"id": i, "text": t}, ensure_ascii=False) for i, t in docs]
    path.write_text("".join(line + "\n" for line in body), encoding="utf-8")
    return path


def argv(dic, path, out, *, input_sha=None, extra=(), commit=COMMIT):
    """heldout_shards.py's arguments for the stand-in; commit None leaves --script-commit out (the checkout's HEAD)."""
    return ["--input", str(path), "--input-sha256", input_sha or sha(path), *(["--script-commit", commit] if commit else []),
            "--dictionary", str(dic.package), "--encoder", str(dic.program), "--threads", "2",
            "--byte-table", str(dic.byte_table), "--byte-table-sha256", dic.pin,
            "--vocab-size", str(len(dic.rows)), "--eos-id", str(dic.eos_id), "--tokenizer-sha256", dic.dictionary_sha256,
            "--special-start", str(dic.eos_id), "--special-end", str(dic.eos_id + 1), "--out", str(out), *extra]


def shards_of(out):
    """(manifests in list order, the manifest list) of a finished set."""
    listed = json.loads((out / hs.MANIFEST_LIST).read_text(encoding="utf-8"))
    return [json.loads((out / row["path"]).read_text(encoding="utf-8")) for row in listed], listed


def docs_of(out, manifest):
    """(the docs.parquet rows as a dict of columns, each document's ids with its EOS) of one shard, read the way G6's loader reads it."""
    tokens, idx = open_shard(out / manifest["payload_uri"]), np.load(out / manifest["index_uri"])
    return pq.read_table(out / manifest["sample_metadata_uri"]).to_pydict(), [tokens[idx[k]:idx[k + 1]] for k in range(len(idx) - 1)]


def written(out):
    return sorted(p.name for p in out.iterdir()) if out.exists() else []


# --- a set that can be written


@pytest.mark.parametrize("rt_check", [False, True], ids=["no encoder check", "--rt-check"])
def test_every_document_is_written_once_in_file_order_with_the_encoders_ids(tmp_path, dic, rt_check):
    """With --rt-check (the production command's) the encoder checks each round trip too, and says yes for every document here."""
    path, out = write_set(tmp_path), tmp_path / "out"
    hs.main(argv(dic, path, out, extra=["--rt-check"] if rt_check else []))
    (m,), listed = shards_of(out)
    meta, docs = docs_of(out, m)
    assert meta["doc_id"] == [i for i, _ in DOCS] and meta["input_row"] == list(range(len(DOCS)))
    with UnitTokenizer(Dictionary(dic.package, expect_sha=dic.dictionary_sha256), threads=2, binary=dic.program) as tk:
        want = [d.ids for d in tk.encode_batch([t for _, t in DOCS])]  # each ends with the EOS
    assert [d.tolist() for d in docs] == [w.tolist() for w in want]
    table = bt.ByteTable.load(dic.byte_table, dic.pin, len(dic.rows))
    for (_, text), ids, n_bytes, n_raw in zip(DOCS, docs, meta["n_bytes"], meta["n_raw_bytes"], strict=True):
        normed = unicodedata.normalize("NFC", text).encode("utf-8")
        assert ids[-1] == dic.eos_id and table.decode(ids[:-1]) == normed
        assert (n_bytes, n_raw) == (len(normed), len(text.encode("utf-8")))
    assert meta["n_tokens"] == [len(d) for d in docs] and meta["n_chars"] == [len(t) for _, t in DOCS]


def test_the_manifest_names_the_input_the_dictionary_and_the_encoder(tmp_path, dic):
    path, out = write_set(tmp_path), tmp_path / "out"
    hs.main(argv(dic, path, out))
    (m,), listed = shards_of(out)
    assert listed == [{"path": "heldout_x-validation-000000.json", "sha256": sha(out / "heldout_x-validation-000000.json")}]
    assert (m["shard_id"], m["pack_id"], m["split"]) == ("heldout_x-validation-000000", "heldout_x", "validation")
    assert (m["capability_lane"], m["language"]) == ("heldout", "mixed")
    assert (m["heldout_input"], m["heldout_input_sha256"], m["heldout_docs"]) == ("heldout_x.jsonl", sha(path), len(DOCS))
    assert m["dictionary_sha256"] == dic.dictionary_sha256 and m["tokenizer_sha256"] == sha(dic.package / "tokenizer_p1536.json")
    assert m["encoder_sha256"] == sha(dic.program) and m["eos_token_id"] == dic.eos_id
    header = np.fromfile(out / m["payload_uri"], dtype="<i4", count=256)
    assert header[3:11].tobytes() == bytes.fromhex(dic.dictionary_sha256) and not header[11:].any()


def test_the_shards_pass_team_9s_shard_contract(tmp_path, dic):
    """The contract Team 9's ShardWindows reads under (Team 5 ports it): the pinned manifest list, the binding to the dictionary and
    encoder, the structure, and n_bytes = the bytes of each document's ids in the byte table."""
    path, out = write_set(tmp_path), tmp_path / "out"
    hs.main(argv(dic, path, out))
    cat = shard_contract.discover(out, "validation", out / hs.MANIFEST_LIST)
    (mpath, m), = cat.items
    profile = shard_contract.Profile(sha(dic.package / "tokenizer_p1536.json"), eos_id=dic.eos_id, vocab=len(dic.rows),
                                     dictionary_sha=dic.dictionary_sha256, encoder_sha=sha(dic.program))
    raw = (out / m["payload_uri"]).read_bytes()
    shard_contract.check_binding(mpath.name, m, np.frombuffer(raw[:1024], dtype="<i4"), profile)
    meta, docs = docs_of(out, m)
    shard_contract.check_structure(mpath.name, m, len(raw), np.load(out / m["index_uri"]), meta, vocab=len(dic.rows),
                                   tokens=np.frombuffer(raw[1024:], dtype="<u4"))
    lengths = bt.ByteTable.load(dic.byte_table, dic.pin, len(dic.rows)).lengths
    assert [int(lengths[d[:-1]].sum()) for d in docs] == meta["n_bytes"]


def test_rollover_keeps_every_document_once_and_in_order(tmp_path, dic):
    docs = [(f"r-{k:03d}", f" w{k % 20} w{(k + 3) % 20} abc") for k in range(40)]
    path, out = write_set(tmp_path, docs), tmp_path / "out"
    hs.main(argv(dic, path, out, extra=["--tokens", "40"]))
    manifests, listed = shards_of(out)
    assert len(manifests) > 2 and [m["shard_id"] for m in manifests] == [f"heldout_x-validation-{k:06d}" for k in range(len(manifests))]
    ids, rows = [], []
    for m in manifests:
        meta, _ = docs_of(out, m)
        ids += meta["doc_id"]
        rows += meta["input_row"]
        assert m["token_count"] <= 40 and m["heldout_docs"] == len(docs)
    assert ids == [i for i, _ in docs] and rows == list(range(len(docs)))


@pytest.mark.parametrize("extra, lane, language", [([], "heldout", "mixed"), (["--lane", "eval-x", "--language", "en"], "eval-x", "en")],
                         ids=["default", "--lane --language"])
def test_the_shards_load_through_team_6s_read_shards(tmp_path, dic, extra, lane, language):
    """The reader the trainer's --heldout-shards goes through (#2093): Team 6's read_shards refuses a manifest without pack_id,
    capability_lane, language, split or payload_sha256, and checks the pins, the .bin sha256 (verify full), the index and each EOS.
    Rollover gives it several shards of the set, which doc_tables needs to agree on lane and language."""
    docs = [(f"r-{k:03d}", f" w{k % 20} w{(k + 3) % 20} abc") for k in range(40)]
    path, out = write_set(tmp_path, docs), tmp_path / "out"
    hs.main(argv(dic, path, out, extra=["--tokens", "40", *extra]))
    shards = read_shards(out, sha(dic.package / "tokenizer_p1536.json"), dic.eos_id, split="validation", verify="full",
                         dictionary_sha256=dic.dictionary_sha256)
    assert len(shards) > 2 and {(s.pack_id, s.lane, s.language, s.split) for s in shards} == {("heldout_x", lane, language, "validation")}
    (table,) = doc_tables(shards).values()
    manifests, _ = shards_of(out)
    want = [n for m in manifests for n in docs_of(out, m)[0]["n_tokens"]]
    assert len(want) == len(docs) and table.length.tolist() == want


@pytest.mark.parametrize("flag", ["--lane", "--language"])
def test_an_empty_lane_or_language_is_refused(tmp_path, dic, flag):
    path, out = write_set(tmp_path), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, extra=[flag, ""]))
    assert f"{flag} '' must be letters" in str(e.value) and written(out) == []


# --- a set that cannot be written as it stands: nothing is written


@pytest.mark.parametrize("bad,mode,extra,reason", [
    (("b-1", "key AKIA" + "Q" * 16 + " here"), None, (), "secret"),
    (("b-1", ""), None, (), "empty"),
    (("b-1", "x" * 64), None, ("--max-doc-bytes", "60"), "oversize"),
    (("b-1", " w1 " + "y" * 60), None, ("--tokens", "60"), "oversize"),
    (("b-1", "<EMAIL> tail"), None, ("special-block",), "special"),
    (("b-1", "bad tide"), {"lie": "bad tide"}, (), "roundtrip"),
    (("b-1", "bad tide"), {"nfc": 3}, (), "roundtrip"),
    (("b-1", "bad tide"), {"flag0": "bad tide"}, ("--rt-check",), "roundtrip")],
    ids=["key-like", "empty", "over --max-doc-bytes", "longer than a shard", "special id inside", "ids of another row",
         "the encoder's byte count", "the encoder's flag"])
def test_a_document_shard_writer_would_leave_out_stops_the_run(tmp_path, dic, monkeypatch, bad, mode, extra, reason):
    if mode:
        monkeypatch.setenv("FAKE_ENC", json.dumps(mode))
    if extra == ("special-block",):  # the forced row of "<EMAIL>" made a reserved id: the encoder writes it inside the text
        extra = ("--special-start", str(dic.forced_start), "--special-end", str(dic.forced_start + 1))
    path, out = write_set(tmp_path, [bad] + DOCS), tmp_path / "out"  # first, so each reason's list starts with it
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, extra=extra))  # a second --special-start and --special-end: argparse takes the last
    assert f"{reason}: b-1" in str(e.value) and "no shard is written" in str(e.value)
    assert [n for n in written(out) if n.endswith((".json", ".bin"))] == []


def test_every_document_that_stops_the_run_is_named(tmp_path, dic):
    docs = DOCS[:2] + [("b-1", ""), ("b-2", "AKIA" + "Z" * 16)] + DOCS[2:] + [("b-3", "")]
    path, out = write_set(tmp_path, docs), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out))
    assert "empty: b-1, b-3" in str(e.value) and "secret: b-2" in str(e.value)


# --- inputs that are refused before any encoding


def test_the_commit_given_is_each_manifests_created_by(tmp_path, dic):
    path, out = write_set(tmp_path), tmp_path / "out"
    hs.main(argv(dic, path, out, extra=["--tokens", "80"]))
    manifests, _ = shards_of(out)
    assert len(manifests) > 1 and {m["created_by"] for m in manifests} == {COMMIT}


def test_without_a_commit_the_run_stops_before_it_writes(tmp_path, dic, monkeypatch):
    """No --script-commit and no git checkout (an unpacked worker bundle has no .git): the shard auditors would fail every shard."""
    monkeypatch.setattr(hs, "script_commit_of", lambda folder: (None, f"git rev-parse failed in {folder} (not a git repository)"))
    path, out = write_set(tmp_path), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, commit=None))
    assert "not a git repository" in str(e.value) and "--script-commit" in str(e.value) and not out.exists()


@pytest.mark.parametrize("commit", ["abc123", "C" * 40, "g" * 40])
def test_a_commit_that_is_not_40_lowercase_hex_is_refused(tmp_path, dic, commit):
    path, out = write_set(tmp_path), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, commit=commit))
    assert "not a 40-character lowercase hex commit" in str(e.value) and not out.exists()


@pytest.mark.skipif(shutil.which("git") is None, reason="needs git")
def test_the_commit_of_a_checkout_is_its_head_unless_a_tracked_file_changed(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    for args in (["init", "-q"], ["config", "user.email", "t@example.com"], ["config", "user.name", "t"]):
        subprocess.run(["git", "-C", str(repo), *args], check=True)
    (repo / "f.txt").write_text("a\n", encoding="utf-8")
    subprocess.run(["git", "-C", str(repo), "add", "f.txt"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "commit.gpgsign=false", "commit", "-q", "-m", "a"], check=True)
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    assert hs.script_commit_of(repo) == (head, None)
    (repo / "new.txt").write_text("b\n", encoding="utf-8")  # an untracked file does not count, as in stream_v1.py
    assert hs.script_commit_of(repo) == (head, None)
    (repo / "f.txt").write_text("changed\n", encoding="utf-8")
    commit, why = hs.script_commit_of(repo)
    assert commit is None and "not committed" in why and "f.txt" in why
    commit, why = hs.script_commit_of(tmp_path / "not-a-checkout")
    assert commit is None and "failed" in why


def test_more_than_2_26_tokens_a_shard_is_refused(tmp_path, dic):
    """The shard auditors fail a shard of more than 2^26 tokens and more than one document."""
    path, out = write_set(tmp_path), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, extra=["--tokens", str(hs.MAX_TOKENS + 1)]))
    assert "--tokens must be 2 to 2^26" in str(e.value) and not out.exists()


def test_another_input_file_is_refused(tmp_path, dic):
    path, out = write_set(tmp_path), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out, input_sha="0" * 64))
    assert "not the --input-sha256" in str(e.value) and written(out) == []


@pytest.mark.parametrize("lines,why", [
    (['{"id": "a", "text": "x"}', '{"id": "a", "text": "y"}'], "a repeated id: a"),
    (['{"id": "", "text": "x"}'], "an empty id (line 0)"),
    (['{"id": 7, "text": "x"}'], "every id must be a string; the column is int64"),
    (['{"id": "a", "text": "x", "url": "u"}'], "exactly the fields id and text; found id, text, url"),
    (['{"id": "a"}'], "exactly the fields id and text; found id"),
    (['{"id": "a", "text": null}'], "every text must be a string; the column is null"),
    (['not json'], "is not a .jsonl of objects")],
    ids=["repeated id", "empty id", "a number id", "another field", "no text", "a null text", "not JSON"])
def test_a_malformed_set_is_refused(tmp_path, dic, lines, why):
    path, out = write_set(tmp_path, lines=lines), tmp_path / "out"
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out))
    assert str(e.value).startswith("heldout_shards: ") and why in str(e.value) and written(out) == []


def test_an_out_folder_with_files_in_it_is_refused(tmp_path, dic):
    path, out = write_set(tmp_path), tmp_path / "out"
    out.mkdir()
    (out / "old.json").write_text("{}", encoding="utf-8")
    with pytest.raises(SystemExit) as e:
        hs.main(argv(dic, path, out))
    assert "not empty" in str(e.value) and written(out) == ["old.json"]


def test_another_dictionary_is_refused(tmp_path, dic):
    path, out = write_set(tmp_path), tmp_path / "out"
    words = argv(dic, path, out)
    words[words.index("--tokenizer-sha256") + 1] = "1" * 64
    with pytest.raises(SystemExit) as e:
        hs.main(words)
    assert f"dictionary sha256 {dic.dictionary_sha256}, expected {'1' * 64}" in str(e.value) and written(out) == []


# --- the real set


def test_the_real_set_reads_as_json_reads_it():
    """heldout_v1.jsonl as the script reads it (pyarrow, one pass) is what Python's json gives line by line, and its sha256 is SHA256SUMS'."""
    path = HELDOUT / "heldout_v1.jsonl"
    ids, texts = hs.read_set(path)
    want = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]
    assert ids.to_pylist() == [d["id"] for d in want] and texts.to_pylist() == [d["text"] for d in want]
    sums = dict(line.split()[::-1] for line in (HELDOUT / "SHA256SUMS").read_text(encoding="utf-8").splitlines())
    assert sha(path) == sums["heldout_v1.jsonl"]
