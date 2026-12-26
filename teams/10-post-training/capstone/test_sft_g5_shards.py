"""The G5 SFT consumer reading post-training shards (`--train-shards` / `--eval-shards`, docs/post_training_shard_spec_v1.md): the same
losses as from the record files they were cut from, resume, and the refusals (a mix of inputs, a receipt, a paid launch, another dictionary
or encoder, another role, an evaluation population that overlaps the training one, a changed shard, a folder that is not post-training shards).
Uses the tiny Team 5 stand-in model of test_sft_g5_native.py (needs Team 5's harness and pyarrow: skipped without them)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
for p in (HERE, HERE.parent / "sft"):
    sys.path.insert(0, str(p))
try:
    import test_sft_g5_native as nat
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import _argv, _die_in_update, _losses, deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_shard as ps  # noqa: E402
import sft_g5  # noqa: E402

SPECIALS = sorted(nat.MK.values())
EOS = nat.MK["<|endoftext|>"]


def cut(folder, rows, *, per_shard=5, role="sft", pins=None, **over):
    """Cut records into shards of `per_shard` documents, as the writer does, with this run's pins (or the given ones)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    pins = pins or nat.PINS
    for n, at in enumerate(range(0, len(rows), per_shard)):
        ps.write_shard(folder, f"s-{n:06d}", rows[at:at + per_shard], role=role, tokenizer_sha256="ab" * 32, vocab_size=nat.VALID, eos_id=EOS,
                       allowed_special_ids=SPECIALS[:9], special_ids=SPECIALS, dictionary_sha256=pins["dictionary_sha256"],
                       encoder_sha256=pins["encoder_sha256"], **over)


def eval_records(codec, n):
    """Evaluation records whose source content differs from every training record's (the fixture's three conversations cycle in training)."""
    out = []
    for i in range(n):
        msgs = [{"role": "user", "content": f"evaluation question {i}"}, {"role": "assistant", "content": f"evaluation answer {i}"}]
        effort, text, spans = nat.g10.finish_row(msgs, [codec.count(x) for x in nat.g10.prepare_row(msgs)])
        rec = nat.g10._native().build_record(f"eval/{i}", "t", codec, text, spans, msgs, effort)
        rec["split"] = "eval"
        out.append(rec)
    return out


@pytest.fixture
def shard_standin(native_standin):
    d, codec = native_standin
    nat.write(d / "eval.jsonl", eval_records(codec, 3))             # the record files and the shards hold the same documents
    cut(d / "train_shards", nat.records(codec, 8, "train"))          # two shards: 5 and 3 documents
    cut(d / "eval_shards", eval_records(codec, 3))
    return d, codec


def _shard_argv(d, out, method, *extra, **kw):
    argv = _argv(d, out, method, *extra, **kw)
    for flag, new in (("--train", "--train-shards"), ("--eval", "--eval-shards")):
        i = argv.index(flag)
        argv[i], argv[i + 1] = new, str(d / ("train_shards" if flag == "--train" else "eval_shards"))
    return argv


def _run_shards(d, out, method, *extra, **kw):
    return sft_g5.run(sft_g5.parse_args(_shard_argv(d, out, method, *extra, **kw)))


def test_shards_train_to_the_same_losses_as_the_record_files_they_were_cut_from(shard_standin):
    d, _ = shard_standin
    files = nat._run(d, "files", "full", steps=4)
    shards = _run_shards(d, "shards", "full", steps=4)
    assert files["route"] == "native" and shards["route"] == "native-shards"
    assert _losses(shards) == _losses(files)
    assert shards["train_rows"] == 8 and shards["eval_rows"] == 3
    assert [x["documents"] for x in shards["shards"]["train"]] == [5, 3] and [x["documents"] for x in shards["shards"]["eval"]] == [3]
    assert "consumer_receipt" not in shards                         # no slice receipt on this route: the manifests carry the pins and hashes
    assert shards["mask_checks"] == files["mask_checks"]


def test_a_shard_run_resumes_to_the_losses_of_the_uninterrupted_run(shard_standin, monkeypatch):
    d, _ = shard_standin
    whole = _run_shards(d, "whole", "full", "--save-every", "2", steps=5)
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run_shards(d, "crashed", "full", "--save-every", "2", steps=5)
    restore()
    done = _run_shards(d, "crashed", "full", "--save-every", "2", steps=5)
    assert done["resumed_from_step"] == 2 and _losses(done) == _losses(whole)


def test_a_state_saved_from_other_shards_is_refused_on_resume(shard_standin, monkeypatch):
    d, codec = shard_standin
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run_shards(d, "crashed", "full", "--save-every", "2", steps=5)
    restore()
    shutil.rmtree(d / "train_shards")
    cut(d / "train_shards", nat.records(codec, 7, "train"))        # one document fewer: other shards, other manifests
    with pytest.raises(SystemExit, match="belongs to a different run"):
        _run_shards(d, "crashed", "full", "--save-every", "2", steps=5)


def test_the_same_shards_in_another_folder_are_the_same_run_for_resume(shard_standin, monkeypatch):
    d, _ = shard_standin
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run_shards(d, "crashed", "full", "--save-every", "2", steps=5)
    restore()
    shutil.move(str(d / "train_shards"), str(d / "moved"))
    argv = _shard_argv(d, "crashed", "full", "--save-every", "2", steps=5)
    argv[argv.index("--train-shards") + 1] = str(d / "moved")
    assert sft_g5.run(sft_g5.parse_args(argv))["resumed_from_step"] == 2     # bytes are bound by the manifests' hashes, not by the path


@pytest.mark.parametrize("extra, match", [
    (("--train", "x"), "both of one pair"),
    (("--slice-receipt", "x"), "binds record files"),
    (("--paid-launch",), "paid launch is refused on the shard route"),
])
def test_shard_inputs_refuse_a_mix_a_receipt_and_a_paid_launch_before_any_model_is_built(shard_standin, extra, match):
    d, _ = shard_standin
    argv = _shard_argv(d, "x", "full", *extra, steps=2)
    if "--train" in extra:
        argv = [a for a in argv if a != "--eval-shards"]            # also one of the shard pair missing
        argv.pop(argv.index(str(d / "eval_shards")))
    with pytest.raises(SystemExit, match=match):
        sft_g5.run(sft_g5.parse_args(argv))
    assert not (d / "x" / "model.safetensors").exists()


def test_one_shard_flag_alone_is_refused(shard_standin):
    d, _ = shard_standin
    argv = _shard_argv(d, "x", "full", steps=2)
    i = argv.index("--eval-shards")
    del argv[i:i + 2]
    with pytest.raises(SystemExit, match="both of one pair"):
        sft_g5.run(sft_g5.parse_args(argv))


def test_shards_of_another_dictionary_or_encoder_are_refused_before_any_training(shard_standin):
    d, codec = shard_standin
    for name, pins in (("dictionary", dict(nat.PINS, dictionary_sha256="b" * 64)), ("encoder", dict(nat.PINS, encoder_sha256="c" * 64))):
        shutil.rmtree(d / "train_shards")
        cut(d / "train_shards", nat.records(codec, 8, "train"), pins=pins)
        with pytest.raises(SystemExit, match=f"manifest {name}_sha256"):
            _run_shards(d, name, "full", steps=2)
        assert not (d / name / "model.safetensors").exists()


@pytest.mark.parametrize("missing", [None, ""])
def test_a_shard_document_without_a_content_hash_is_refused(shard_standin, missing):
    d, codec = shard_standin
    shutil.rmtree(d / "train_shards")
    rows = nat.records(codec, 8, "train")
    rows[2] = dict(rows[2], content_sha256=missing)
    cut(d / "train_shards", rows)
    with pytest.raises(SystemExit, match="no content_sha256"):
        _run_shards(d, "nohash", "full", steps=2)
    assert not (d / "nohash" / "model.safetensors").exists()


def test_only_the_sft_role_trains(shard_standin):
    d, codec = shard_standin
    shutil.rmtree(d / "train_shards")
    cut(d / "train_shards", nat.records(codec, 4, "train"), role="dpo_chosen")
    with pytest.raises(SystemExit, match="role 'dpo_chosen'"):
        _run_shards(d, "x", "full", steps=2)


def test_the_evaluation_shards_may_not_overlap_the_training_shards(shard_standin):
    d, codec = shard_standin
    train = nat.records(codec, 8, "train")
    shutil.rmtree(d / "eval_shards")
    cut(d / "eval_shards", [dict(train[0])] + eval_records(codec, 2))                          # the same id and the same content in both
    with pytest.raises(SystemExit, match="documents are in both"):
        _run_shards(d, "same-id", "full", steps=2)
    shutil.rmtree(d / "eval_shards")
    twin = dict(train[0], id="eval/other")                                                    # another id, the same source content
    cut(d / "eval_shards", [twin] + eval_records(codec, 2))
    with pytest.raises(SystemExit, match="same content_sha256"):
        _run_shards(d, "same-content", "full", steps=2)
    shutil.rmtree(d / "eval_shards")
    shutil.copytree(d / "train_shards", d / "eval_shards")
    with pytest.raises(SystemExit, match="documents are in both"):
        _run_shards(d, "copy", "full", steps=2)
    argv = _shard_argv(d, "same-folder", "full", steps=2)
    argv[argv.index("--eval-shards") + 1] = str(d / "train_shards")
    with pytest.raises(SystemExit, match="same folder"):
        sft_g5.run(sft_g5.parse_args(argv))


def test_a_changed_shard_or_a_folder_that_is_not_post_training_shards_is_refused(shard_standin):
    d, _ = shard_standin
    raw = bytearray((d / "train_shards" / "s-000000.bin").read_bytes())
    raw[ps.HEADER_BYTES + 4] ^= 1
    (d / "train_shards" / "s-000000.bin").write_bytes(bytes(raw))
    with pytest.raises(SystemExit, match="does not match the manifest"):
        _run_shards(d, "changed", "full", steps=2)
    other = d / "pretraining"
    other.mkdir()
    (other / "x-000000.json").write_text(json.dumps({"shard_id": "x-000000", "token_count": 3}))
    argv = _shard_argv(d, "pre", "full", steps=2)
    argv[argv.index("--train-shards") + 1] = str(other)
    with pytest.raises(SystemExit, match="not a post-training shard manifest"):
        sft_g5.run(sft_g5.parse_args(argv))
    assert not (d / "pre" / "model.safetensors").exists()


def test_a_document_with_no_target_is_refused(shard_standin, monkeypatch):
    d, codec = shard_standin
    rows = nat.records(codec, 4, "train")
    rows[1]["loss_mask"] = [0] * len(rows[1]["input_ids"])
    shutil.rmtree(d / "train_shards")
    monkeypatch.setattr(ps, "check_document", lambda *a, **k: None)           # a writer that let it through (the real one leaves it out)
    cut(d / "train_shards", rows)
    with pytest.raises(SystemExit, match="no supervised target"):
        _run_shards(d, "x", "full", steps=2)


def test_shards_need_the_native_route(standin):
    d = standin
    argv = _shard_argv(d, "x", "full", steps=2)
    (d / "train_shards").mkdir(), (d / "eval_shards").mkdir()
    for folder in ("train_shards", "eval_shards"):
        (d / folder / "s-000000.json").write_text(json.dumps({"mask_sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="native route only"):
        sft_g5.run(sft_g5.parse_args(argv))


def test_shard_rows_carry_the_prompt_length_and_the_split_the_record_files_give(shard_standin):
    d, codec = shard_standin
    proto = nat.npr.NativeProtocol(codec, nat.VALID, nat.PINS)
    from_shards, _ = sft_g5.read_shard_rows(d / "train_shards", "train", proto)
    from_files = sft_g5.read_rows(d / "train.jsonl", "train", proto, False)       # prompt_len derived from each record's turn table
    assert [(r["id"], r["prompt_len"], r["input_ids"], r["loss_mask"]) for r in from_shards] == \
           [(r["id"], r["prompt_len"], r["input_ids"], r["loss_mask"]) for r in from_files]
    assert {r["split"] for r in from_shards} == {"train"} and all(r["prompt_len"] >= 1 for r in from_shards)


def test_a_document_id_in_two_shards_of_one_folder_is_refused(shard_standin):
    d, codec = shard_standin
    rows = nat.records(codec, 8, "train")
    rows[6] = dict(rows[0])                                          # the same id twice, in different shards (5 per shard)
    shutil.rmtree(d / "train_shards")
    cut(d / "train_shards", rows)
    with pytest.raises(SystemExit, match="appears twice"):
        _run_shards(d, "x", "full", steps=2)


def test_a_record_file_run_keeps_the_resume_key_it_had_before_the_shard_arguments_existed(standin):
    d = standin
    args = sft_g5.parse_args(_argv(d, "o", "full"))
    legacy = json.loads(sft_g5.resume_key(args, {}, torch.nn.Linear(1, 1)))
    assert "train_shards" not in legacy["args"] and "eval_shards" not in legacy["args"] and "shards" not in legacy and "train_sha256" in legacy


# ---- the split of a shard is the role of its folder (Data A's review of #2330)

def test_validation_shards_cannot_be_trained_on_and_train_shards_cannot_be_scored(shard_standin):
    d, codec = shard_standin
    shutil.rmtree(d / "train_shards")
    cut(d / "train_shards", nat.records(codec, 8, "train"), description={"split": "validation"})
    with pytest.raises(SystemExit, match="shard s-000000 is split 'validation', but the folder is given as the 'train' role, which reads 'train' shards"):
        _run_shards(d, "val-as-train", "full", steps=2)
    shutil.rmtree(d / "train_shards")
    shutil.rmtree(d / "eval_shards")
    cut(d / "train_shards", nat.records(codec, 8, "train"), description={"split": "train"})
    cut(d / "eval_shards", eval_records(codec, 3), description={"split": "train"})
    with pytest.raises(SystemExit, match="split 'train', but the folder is given as the 'eval' role, which reads 'validation' shards"):
        _run_shards(d, "train-as-eval", "full", steps=2)


def test_shards_labelled_with_the_right_splits_train(shard_standin):
    d, codec = shard_standin
    shutil.rmtree(d / "train_shards")
    shutil.rmtree(d / "eval_shards")
    cut(d / "train_shards", nat.records(codec, 8, "train"), description={"split": "train"})
    cut(d / "eval_shards", eval_records(codec, 3), description={"split": "validation"})
    sft_g5.run(sft_g5.parse_args(_shard_argv(d, "labelled", "full", "--require-shard-split", steps=2)))


def test_a_shard_with_no_split_passes_by_default_and_is_refused_with_require_shard_split(shard_standin):
    d, codec = shard_standin                                           # the fixture's shards state no split
    with pytest.raises(SystemExit, match="names no split, and --require-shard-split is set: cut it with --split train"):
        sft_g5.run(sft_g5.parse_args(_shard_argv(d, "strict", "full", "--require-shard-split", steps=2)))
    _run_shards(d, "lenient", "full", steps=2)


def test_the_split_check_reads_each_shard_of_a_folder(shard_standin):
    d, codec = shard_standin
    shutil.rmtree(d / "train_shards")
    cut(d / "train_shards", nat.records(codec, 8, "train"), description={"split": "train"})
    m = d / "train_shards" / "s-000001.json"
    data = json.loads(m.read_text(encoding="utf-8"))
    data["split"] = "validation"
    m.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(SystemExit, match="shard s-000001 is split 'validation'"):
        sft_g5.check_shard_splits(d / "train_shards", ["s-000000", "s-000001"], "train", False)
