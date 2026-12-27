"""Tests for post_shard.py (G10, docs/post_training_shard_spec_v1.md). Needs pyarrow (the shard's docs.parquet)."""
import json
import random
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import post_shard as ps  # noqa: E402

START, END, EOS, FIM = 5, 6, 9, 7          # chat markers, EOS, and one special id that no document may hold
PINS = dict(tokenizer_sha256="ab" * 32, vocab_size=100, eos_id=EOS, allowed_special_ids=[START, END, EOS], special_ids=[START, END, FIM, EOS, 8],
            dictionary_sha256="cd" * 32, encoder_sha256="ef" * 32)


def doc(i, n_ctx=3, n_ans=4, eos=True, seed=0):
    rng = random.Random(seed + i)
    ctx = [START] + [rng.randint(20, 90) for _ in range(n_ctx)] + [END]
    ans = [START] + [rng.randint(20, 90) for _ in range(n_ans)] + [END]
    ids = ctx + ans + ([EOS] if eos else [])
    mask = [0] * len(ctx) + [0] + [1] * (n_ans + 1) + [0] * (1 if eos else 0)
    return {"id": f"s/{i}", "set": "toy", "effort": "4k", "content_sha256": f"{i:064x}", "input_ids": ids, "loss_mask": mask[:len(ids)]}


def write(tmp_path, docs, role="sft", name="t-000000", **over):
    return ps.write_shard(tmp_path, name, docs, role=role, **{**PINS, **over})


def test_round_trip_keeps_ids_mask_boundaries_and_labels(tmp_path):
    docs = [doc(0), doc(1, eos=False), doc(2, 5, 9)]
    m = write(tmp_path, docs)
    assert m["documents"] == 3 and m["left_out"] == [] and m["records_in"] == 3
    shard = ps.open_shard(tmp_path, "t-000000", expect_tokenizer_sha256="ab" * 32, expect_dictionary_sha256="cd" * 32, expect_vocab_size=100)
    assert len(shard) == 3 and int(shard.starts[-1]) == m["token_count"]
    for i, d in enumerate(docs):
        ids, bits = shard.doc(i)
        assert ids.tolist() == d["input_ids"] + ([] if d["input_ids"][-1] == EOS else [EOS])          # one terminal EOS, appended when missing
        assert bits.tolist() == d["loss_mask"] + ([] if d["input_ids"][-1] == EOS else [0])
        lab = shard.labels(i)
        assert (lab[bits == 0] == ps.IGNORE).all() and (lab[bits == 1] == ids[bits == 1]).all()
    assert m["trained_tokens"] == sum(sum(d["loss_mask"]) for d in docs)
    assert ps.check_shard(tmp_path, "t-000000", docs)["documents"] == 3


def test_the_first_token_of_a_document_never_trains(tmp_path):
    d = doc(0)
    d["loss_mask"][0] = 1
    write(tmp_path, [d])
    assert ps.open_shard(tmp_path, "t-000000").doc(0)[1][0] == 0


@pytest.mark.parametrize("seed", range(6))
def test_bit_packing_matches_a_plain_loop_at_every_window(seed):
    rng = random.Random(seed)
    mask = [rng.randint(0, 1) for _ in range(rng.randint(1, 70))]
    data = ps.pack_bits(mask)
    assert len(data) == (len(mask) + 7) // 8
    for i, m in enumerate(mask):
        assert (data[i // 8] >> (i % 8)) & 1 == m                                  # token i is bit i % 8, least significant first
    for a in range(len(mask) + 1):
        for b in range(a, len(mask) + 1):
            assert ps.unpack_bits(data, a, b).tolist() == mask[a:b]
    with pytest.raises(ps.ShardError):
        ps.unpack_bits(data, 0, len(data) * 8 + 1)


@pytest.mark.parametrize("bad, reason", [
    (lambda d: d.update(input_ids=d["input_ids"][:-3] + [100, END, EOS]), "id_out_of_range"),
    (lambda d: d.update(input_ids=[FIM] + d["input_ids"][1:]), "disallowed_special_id"),
    (lambda d: d["input_ids"].insert(3, EOS) or d["loss_mask"].insert(3, 0), "eos_inside"),
    (lambda d: d.update(loss_mask=[0] * len(d["loss_mask"])), "zero_targets"),
    (lambda d: d.update(loss_mask=d["loss_mask"][:-1]), "bad_record"),
    (lambda d: d.update(loss_mask=[2] + d["loss_mask"][1:]), "bad_record"),
])
def test_documents_that_cannot_be_written_are_left_out_with_a_reason_and_counted(tmp_path, bad, reason):
    broken = doc(1)
    bad(broken)
    docs = [doc(0), broken, doc(2)]
    m = write(tmp_path, docs)
    assert m["left_out"] == [{"id": "s/1", "index": 1, "reason": reason}] and m["documents"] == 2 and m["records_in"] == 3
    assert ps.check_shard(tmp_path, "t-000000", docs)["left_out"] == 1


def test_duplicate_ids_and_a_missing_id_are_left_out(tmp_path):
    nameless = doc(5)
    nameless["id"] = ""
    m = write(tmp_path, [doc(0), doc(0), nameless])
    assert [x["reason"] for x in m["left_out"]] == ["duplicate_id", "bad_record"] and m["documents"] == 1


def test_roles_have_their_own_target_rules(tmp_path):
    prompt = doc(0)
    prompt["loss_mask"] = [0] * len(prompt["loss_mask"])
    assert write(tmp_path / "a", [prompt], role="rl_prompt")["documents"] == 1                  # all zero by design
    with pytest.raises(ps.ShardError, match="no document"):
        write(tmp_path / "b", [prompt], role="sft")                                             # zero targets: left out, nothing left to write
    m = write(tmp_path / "c", [prompt, doc(1)], role="rl_prompt")
    assert m["left_out"] == [{"id": "s/1", "index": 1, "reason": "prompt_has_targets"}]
    m = write(tmp_path / "d", [prompt, doc(1)], role="dpo_chosen")
    assert m["left_out"] == [{"id": "s/0", "index": 0, "reason": "zero_targets"}] and m["documents"] == 1
    with pytest.raises(ps.ShardError, match="role"):
        write(tmp_path / "e", [doc(0)], role="chosen")


def test_a_full_shard_leaves_the_rest_for_the_next_one(tmp_path):
    docs = [doc(i) for i in range(4)]
    n = len(doc(0)["input_ids"])
    m = write(tmp_path, docs, max_tokens=2 * n)
    assert m["documents"] == 2 and [x["reason"] for x in m["left_out"]] == ["does_not_fit"] * 2
    big = write(tmp_path / "x", [doc(0), doc(1, 30, 30)], max_tokens=n)
    assert big["left_out"] == [{"id": "s/1", "index": 1, "reason": "too_long_for_a_shard"}]


def test_a_crash_before_the_manifest_leaves_no_shard(tmp_path, monkeypatch):
    real = ps._write_atomic

    def crash(path, data):
        if path.name.endswith(".json"):
            raise OSError("disk full")
        real(path, data)
    monkeypatch.setattr(ps, "_write_atomic", crash)
    with pytest.raises(OSError):
        write(tmp_path, [doc(0)])
    with pytest.raises(ps.ShardError, match="no manifest"):
        ps.open_shard(tmp_path, "t-000000")


def _flip(path, offset):
    data = bytearray(path.read_bytes())
    data[offset] ^= 1
    path.write_bytes(bytes(data))


def test_only_the_tokens_file_ends_in_bin_so_a_strict_reader_that_takes_every_bin_finds_one_shard(tmp_path):
    # Team 1's read_shards_strict.py reads every *.bin under a folder as a shard (line 101). A sidecar named *.mask.bin would be read as a
    # shard and fail on its magic, so the folder of a post-training shard must hold exactly one *.bin per shard.
    write(tmp_path, [doc(0), doc(1)], name="t-000000")
    write(tmp_path, [doc(2)], name="t-000001")
    bins = sorted(p.name for p in tmp_path.rglob("*.bin"))
    assert bins == ["t-000000.bin", "t-000001.bin"]
    assert (tmp_path / "t-000000.mask").is_file()


def test_open_refuses_changed_files_a_foreign_mask_and_wrong_pins(tmp_path):
    write(tmp_path, [doc(0), doc(1)], name="a-000000")
    write(tmp_path, [doc(2), doc(3, 6, 2)], name="b-000000")
    base = tmp_path / "a-000000"
    for suffix, off in ((".bin", ps.HEADER_BYTES + 3), (".mask", ps.HEADER_BYTES), (".idx.npy", 140)):
        work = tmp_path / ("w" + suffix.replace(".", "_"))
        work.mkdir()
        for p in tmp_path.glob("a-000000*"):
            shutil.copy(p, work / p.name)
        _flip(work / f"a-000000{suffix}", off)
        with pytest.raises(ps.ShardError, match="does not match the manifest"):
            ps.open_shard(work, "a-000000")
    swap = tmp_path / "swap"
    swap.mkdir()
    for p in tmp_path.glob("a-000000*"):
        shutil.copy(p, swap / p.name)
    foreign = (tmp_path / "b-000000.mask").read_bytes()
    (swap / "a-000000.mask").write_bytes(foreign)
    man = json.loads((swap / "a-000000.json").read_text())
    man["mask_sha256"] = ps.sha256_file(swap / "a-000000.mask")                 # the manifest is made to agree: the header binding must still refuse
    (swap / "a-000000.json").write_text(json.dumps(man))
    with pytest.raises(ps.ShardError, match="token counts differ|bound to another"):
        ps.open_shard(swap, "a-000000")
    with pytest.raises(ps.ShardError, match="expects"):
        ps.open_shard(tmp_path, "a-000000", expect_tokenizer_sha256="00" * 32)
    with pytest.raises(ps.ShardError, match="expects"):
        ps.open_shard(tmp_path, "a-000000", expect_dictionary_sha256="00" * 32)
    assert base.with_suffix(".bin").exists()


def test_the_parity_check_catches_a_row_that_differs_from_the_shard(tmp_path):
    docs = [doc(0), doc(1)]
    write(tmp_path, docs)
    other = [dict(docs[0]), dict(docs[1])]
    other[1] = {**docs[1], "loss_mask": docs[1]["loss_mask"][:5] + [1 - docs[1]["loss_mask"][5]] + docs[1]["loss_mask"][6:]}
    with pytest.raises(ps.ShardError, match="mask bits differ"):
        ps.check_shard(tmp_path, "t-000000", other)
    other = [docs[0], {**docs[1], "input_ids": docs[1]["input_ids"][:4] + [50] + docs[1]["input_ids"][5:]}]
    with pytest.raises(ps.ShardError, match="ids differ"):
        ps.check_shard(tmp_path, "t-000000", other)
    with pytest.raises(ps.ShardError, match="source rows"):
        ps.check_shard(tmp_path, "t-000000", docs + [doc(9)])
    with pytest.raises(ps.ShardError, match="same order"):
        ps.check_shard(tmp_path, "t-000000", docs[::-1])


def test_shard_documents_feed_pack_layout_unchanged(tmp_path):
    pl = pytest.importorskip("pack_layout", reason="sft/pack_layout.py (#2027) is not on this branch")
    docs = [doc(i, 2 + i, 3 + i) for i in range(5)]
    write(tmp_path, docs)
    shard = ps.open_shard(tmp_path, "t-000000")
    rows = [{"input_ids": shard.doc(i)[0].tolist(), "loss_mask": shard.doc(i)[1].tolist()} for i in range(len(shard))]
    lay = pl.layout(rows, sum(len(r["input_ids"]) for r in rows) + 3)
    want = np.concatenate([shard.doc(i)[1] for i in range(len(shard))])
    assert lay["loss_mask"][:len(want)].tolist() == want.tolist()                  # the layout's own first-token rule changes nothing: bit 0 already
    labels = pl.shifted_labels(lay)
    assert (labels != pl.IGNORE).sum() == sum(int(shard.doc(i)[1][1:].sum()) for i in range(len(shard)))


def _clone(tmp_path, name, shard_id):
    work = tmp_path / name
    work.mkdir()
    for p in tmp_path.glob(f"{shard_id}*"):
        shutil.copy(p, work / p.name)
    return work


def _remanifest(work, shard_id, **changes):
    man = json.loads((work / f"{shard_id}.json").read_text())
    man.update(changes)
    (work / f"{shard_id}.json").write_text(json.dumps(man))


def test_a_mask_of_the_same_length_from_another_shard_is_refused_even_when_the_manifest_agrees(tmp_path):
    write(tmp_path, [doc(0, seed=1), doc(1, seed=1)], name="a-000000")
    write(tmp_path, [doc(0, seed=2), doc(1, seed=2)], name="b-000000")                 # same shape, other tokens: same counts
    work = _clone(tmp_path, "swap", "a-000000")
    shutil.copy(tmp_path / "b-000000.mask", work / "a-000000.mask")
    _remanifest(work, "a-000000", mask_sha256=ps.sha256_file(work / "a-000000.mask"))
    with pytest.raises(ps.ShardError, match="bound to another .bin"):
        ps.open_shard(work, "a-000000")


def test_a_changed_token_is_refused_even_when_the_manifest_file_hash_agrees(tmp_path):
    write(tmp_path, [doc(0), doc(1)], name="a-000000")
    work = _clone(tmp_path, "edit", "a-000000")
    _flip(work / "a-000000.bin", ps.HEADER_BYTES + 3)
    digest = ps.sha256_file(work / "a-000000.bin")
    _remanifest(work, "a-000000", bin_sha256=digest, payload_sha256=digest)       # every hash field of the manifest agrees with the changed file
    with pytest.raises(ps.ShardError, match="payload does not match"):
        ps.open_shard(work, "a-000000")


# ---- reading shards back as the rows the bench trainer collates (the spec's section 8: the same loss from the shards as from the records)

def test_read_rows_gives_documents_in_order_across_shards_with_roles_and_pairs(tmp_path):
    a = [doc(0), doc(1, eos=False)]
    b = [dict(doc(2), pair_id="p1"), dict(doc(3), pair_id="p1")]
    write(tmp_path, a, name="t-000000")
    write(tmp_path, b, role="dpo_chosen", name="t-000001")
    assert ps.list_shards(tmp_path) == ["t-000000", "t-000001"]
    rows = list(ps.read_rows(tmp_path))
    assert [r["id"] for r in rows] == ["s/0", "s/1", "s/2", "s/3"]
    assert [r["role"] for r in rows] == ["sft", "sft", "dpo_chosen", "dpo_chosen"]
    assert [r["pair_id"] for r in rows] == [None, None, "p1", "p1"]
    assert [r["shard"] for r in rows] == ["t-000000"] * 2 + ["t-000001"] * 2
    # the record without an EOS got one, with mask 0; every first bit is 0; ids and bits are plain ints
    assert rows[1]["input_ids"] == doc(1, eos=False)["input_ids"] + [EOS] and rows[1]["loss_mask"][-1] == 0
    assert all(r["loss_mask"][0] == 0 and set(r["loss_mask"]) <= {0, 1} for r in rows)
    assert all(r["n_trained"] == sum(r["loss_mask"]) for r in rows)
    assert [r["id"] for r in ps.read_rows(tmp_path, roles=["dpo_chosen"])] == ["s/2", "s/3"]
    assert [r["id"] for r in ps.read_rows(tmp_path, ["t-000001"])] == ["s/2", "s/3"]


def test_read_rows_refuses_before_the_first_row_of_a_changed_shard_and_a_folder_that_is_not_post_training(tmp_path):
    write(tmp_path, [doc(0), doc(1)])
    raw = bytearray((tmp_path / "t-000000.bin").read_bytes())
    raw[ps.HEADER_BYTES + 4] ^= 1                                   # one id changed: the .bin no longer matches its manifest
    (tmp_path / "t-000000.bin").write_bytes(bytes(raw))
    with pytest.raises(ps.ShardError):
        next(ps.read_rows(tmp_path))
    other = tmp_path / "pretraining"
    other.mkdir()
    (other / "x-000000.json").write_text(json.dumps({"shard_id": "x-000000", "token_count": 3}))   # a Team 1 manifest: no mask_sha256
    with pytest.raises(ps.ShardError, match="not a post-training shard manifest"):
        ps.list_shards(other)
    pinned = tmp_path / "pins"
    pinned.mkdir()
    write(pinned, [doc(0)])
    with pytest.raises(ps.ShardError, match="expects"):                  # the consuming run's pins are checked on open
        next(ps.read_rows(pinned, expect_vocab_size=999))


def test_read_rows_refuses_a_docs_table_that_disagrees_with_the_mask_even_when_the_manifest_agrees(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    write(tmp_path, [doc(0), doc(1)])
    table = pq.read_table(tmp_path / "t-000000.docs.parquet").to_pydict()
    table["n_trained"][0] += 1                                          # .docs.parquet claims one more target than the mask holds
    pq.write_table(pa.table(table), tmp_path / "t-000000.docs.parquet")
    _remanifest(tmp_path, "t-000000", docs_sha256=ps.sha256_file(tmp_path / "t-000000.docs.parquet"))
    with pytest.raises(ps.ShardError, match="mask bits set"):
        list(ps.read_rows(tmp_path))
    short = {k: v[:1] for k, v in table.items()}                        # and a table with fewer rows than the index has documents
    pq.write_table(pa.table(short), tmp_path / "t-000000.docs.parquet")
    _remanifest(tmp_path, "t-000000", docs_sha256=ps.sha256_file(tmp_path / "t-000000.docs.parquet"))
    with pytest.raises(ps.ShardError, match="rows in .docs.parquet"):
        list(ps.read_rows(tmp_path))


def test_the_bench_loss_from_the_shards_equals_the_loss_from_the_records(tmp_path):
    torch = pytest.importorskip("torch")
    bench = pytest.importorskip("bench.train")
    import train_probe as probe
    docs = [doc(i, n_ctx=2 + i, n_ans=3 + 2 * i, eos=bool(i % 2)) for i in range(5)]     # some records have an EOS and some do not
    write(tmp_path, docs)
    rows = list(ps.read_rows(tmp_path))
    torch.manual_seed(0)
    emb, head = torch.randn(100, 8), torch.randn(8, 100)

    def model_logits(ids):
        h = emb[ids]
        causal = h.cumsum(1) / torch.arange(1, ids.size(1) + 1)[None, :, None]       # position t sees only tokens 0..t, so an appended EOS changes nothing before it
        return causal @ head

    def total(rows_):
        b = bench.collate(rows_, 0)
        return probe.masked_nll_sum(model_logits(b.input_ids)[:, :-1, :], b.labels)

    from_records, n_records = total([{"input_ids": d["input_ids"], "loss_mask": d["loss_mask"]} for d in docs])
    from_shards, n_shards = total(rows)
    assert n_shards == n_records == sum(sum(d["loss_mask"][1:]) for d in docs)
    assert torch.allclose(from_shards, from_records, rtol=1e-6)
    # negative control: a reader that lost the mask (every bit 1) trains on the prompt too, and the count and the loss move
    all_ones, n_ones = total([dict(r, loss_mask=[1] * len(r["input_ids"])) for r in rows])
    assert n_ones > n_shards and not torch.allclose(all_ones, from_shards, rtol=1e-3)


def test_a_duplicate_id_leaves_out_the_later_copy_and_the_kept_one_passes_its_own_parity_check(tmp_path):
    docs = [doc(0), doc(0), doc(1)]
    m = write(tmp_path, docs)                                   # write_shard re-reads the shard itself: it would raise here if the kept copy were dropped
    assert m["left_out"] == [{"id": "s/0", "index": 1, "reason": "duplicate_id"}] and m["documents"] == 2
    assert ps.check_shard(tmp_path, "t-000000", docs) == {"documents": 2, "tokens": m["token_count"], "trained_tokens": m["trained_tokens"], "left_out": 1}
    assert ps.open_shard(tmp_path, "t-000000").doc(0)[0].tolist()[:2] == docs[0]["input_ids"][:2]       # the FIRST s/0 is the one kept


def test_a_document_whose_only_target_is_its_first_token_is_left_out_as_zero_targets(tmp_path):
    only_first = doc(1)
    only_first["loss_mask"] = [1] + [0] * (len(only_first["loss_mask"]) - 1)
    m = write(tmp_path, [doc(0), only_first], role="sft")
    assert m["left_out"] == [{"id": "s/1", "index": 1, "reason": "zero_targets"}] and m["documents"] == 1 and m["trained_tokens"] > 0
    with pytest.raises(ps.ShardError, match="no document"):
        write(tmp_path / "b", [only_first], role="sft")        # it used to be written with 0 trained tokens, for the trainer to refuse later
    m = write(tmp_path / "d", [doc(0), only_first], role="dpo_rejected")
    assert [x["reason"] for x in m["left_out"]] == ["zero_targets"]
    quiet = doc(2)
    quiet["loss_mask"] = [0] * len(quiet["loss_mask"])
    m = write(tmp_path / "e", [quiet, only_first], role="rl_prompt")
    assert m["documents"] == 1 and m["left_out"] == [{"id": "s/1", "index": 1, "reason": "prompt_has_targets"}]   # a prompt with any bit set, including the first, is still refused


def test_write_shard_always_runs_the_parity_check_and_removes_a_shard_that_fails_it(tmp_path, monkeypatch):
    calls = []
    real = ps.check_shard
    monkeypatch.setattr(ps, "check_shard", lambda *a, **k: calls.append(k) or real(*a, **k))
    write(tmp_path / "ok", [doc(0), doc(1)])
    assert len(calls) == 1 and calls[0]["expect_vocab_size"] == 100 and calls[0]["expect_tokenizer_sha256"] == PINS["tokenizer_sha256"]
    assert "expect_encoder_sha256" in calls[0]                                   # the encoder pin is checked on the re-read as well

    def fail(*a, **k):
        raise ps.ShardError("parity broke")
    monkeypatch.setattr(ps, "check_shard", fail)
    with pytest.raises(ps.ShardError, match="parity broke"):
        write(tmp_path / "bad", [doc(0), doc(1)])
    assert sorted(x.name for x in (tmp_path / "bad").iterdir()) == []             # nothing of the failed shard is left


def test_check_shard_refuses_left_out_entries_without_a_usable_source_index(tmp_path):
    docs = [doc(0), doc(0)]
    write(tmp_path, docs)
    mpath = tmp_path / "t-000000.json"
    good = json.loads(mpath.read_text(encoding="utf-8"))
    for entry, match in (({"id": "s/0", "reason": "duplicate_id"}, "no source row index"),
                         ({"id": "s/0", "index": 7, "reason": "duplicate_id"}, "repeated or outside")):
        bad = dict(good, left_out=[entry])
        mpath.write_text(json.dumps(bad), encoding="utf-8")
        with pytest.raises(ps.ShardError, match=match):
            ps.check_shard(tmp_path, "t-000000", docs)
    mpath.write_text(json.dumps(dict(good, left_out=good["left_out"] * 2)), encoding="utf-8")
    with pytest.raises(ps.ShardError):
        ps.check_shard(tmp_path, "t-000000", docs)


def test_open_refuses_another_encoder_and_read_rows_give_the_content_hash_and_effort(tmp_path):
    write(tmp_path, [doc(0), doc(1)])
    assert ps.open_shard(tmp_path, "t-000000", expect_encoder_sha256="ef" * 32)
    with pytest.raises(ps.ShardError, match="encoder_sha256"):
        ps.open_shard(tmp_path, "t-000000", expect_encoder_sha256="aa" * 32)
    rows = list(ps.read_rows(tmp_path, expect_encoder_sha256="ef" * 32))
    assert [r["content_sha256"] for r in rows] == [f"{i:064x}" for i in range(2)] and {r["effort"] for r in rows} == {"4k"}
