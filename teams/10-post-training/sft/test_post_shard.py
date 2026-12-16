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
    assert m["left_out"] == [{"id": "s/1", "reason": reason}] and m["documents"] == 2 and m["records_in"] == 3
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
    assert m["left_out"] == [{"id": "s/1", "reason": "prompt_has_targets"}]
    m = write(tmp_path / "d", [prompt, doc(1)], role="dpo_chosen")
    assert m["left_out"] == [{"id": "s/0", "reason": "zero_targets"}] and m["documents"] == 1
    with pytest.raises(ps.ShardError, match="role"):
        write(tmp_path / "e", [doc(0)], role="chosen")


def test_a_full_shard_leaves_the_rest_for_the_next_one(tmp_path):
    docs = [doc(i) for i in range(4)]
    n = len(doc(0)["input_ids"])
    m = write(tmp_path, docs, max_tokens=2 * n)
    assert m["documents"] == 2 and [x["reason"] for x in m["left_out"]] == ["does_not_fit"] * 2
    big = write(tmp_path / "x", [doc(0), doc(1, 30, 30)], max_tokens=n)
    assert big["left_out"] == [{"id": "s/1", "reason": "too_long_for_a_shard"}]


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
    _remanifest(work, "a-000000", bin_sha256=ps.sha256_file(work / "a-000000.bin"))
    with pytest.raises(ps.ShardError, match="payload does not match"):
        ps.open_shard(work, "a-000000")
