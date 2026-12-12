"""Unit tests for capstone/base_self_replay.py (marker exclusion, determinism, KV-cache parity, mixing, schema)."""
from __future__ import annotations

import hashlib
import json
import sys
import warnings
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from pytest import fixture
from torch import nn

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import base_self_replay as bsr
import sft_g5
import team5_adapter as ta

parametrize = pytest.mark.parametrize


class _TinyLM(nn.Module):
    def __init__(self, vocab: int = 48, dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab, dim)
        self.head = nn.Linear(dim, vocab, bias=False)

    def forward(self, ids, valid):
        return self.head(self.emb(ids))


def test_determinism_marker_exclusion_and_schema():
    torch.manual_seed(0)
    lm = _TinyLM(vocab=48)
    forbidden = {2, 3, 4, 5, 6, 7, 8, 9, 10}
    r1, st1 = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, temperature=1.0, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    r2, _ = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids=forbidden,
        n_rows=10, seq_len=16, temperature=1.0, seed=29000, batch_size=4, device="cpu", use_bf16=False,
    )
    assert r1 == r2
    assert st1["chat_marker_hits"] == 0 and st1["n_rows"] == 10 and st1["temperature"] == 1.0
    for row in r1:
        assert len(row["input_ids"]) == 16
        assert row["loss_mask"] == [0] + [1] * 15
        assert row["prompt_len"] == 1 and row["n_tokens"] == 16 and row["n_trained"] == 15
        assert row["split"] == "train"
        assert not (set(row["input_ids"][1:]) & forbidden)


def test_non_unit_temperature_warns_and_invalid_raises():
    lm = _TinyLM(vocab=32)
    with pytest.raises(ValueError):
        bsr.generate_base_self_replay(
            lm, 0, 1, 32, (), n_rows=2, seq_len=8, temperature=0.0, device="cpu", use_bf16=False,
        )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        bsr.generate_base_self_replay(
            lm, 0, 1, 32, (), n_rows=2, seq_len=8, temperature=0.8, device="cpu", use_bf16=False,
        )
    assert any("Study 30" in str(w.message) for w in caught)


def test_seed_prefixes_mask_prefix_and_supervise_continuations():
    torch.manual_seed(3)
    lm = _TinyLM(vocab=48)
    prefixes = [[0, 11, 12], [1, 13, 14]]
    rows, st = bsr.generate_base_self_replay(
        lm, bos_id=0, eos_id=1, vocab_size=48, forbidden_ids={2, 3},
        n_rows=4, seq_len=10, temperature=1.0, seed=77, batch_size=2, device="cpu", use_bf16=False,
        seed_prefixes=prefixes,
    )
    assert st["prefix_len"] == 3 and st["chat_marker_hits"] == 0
    for i, row in enumerate(rows):
        assert row["input_ids"][:3] == prefixes[i % 2]
        assert row["loss_mask"] == [0, 0, 0] + [1] * 7
        assert row["prompt_len"] == 3 and row["n_trained"] == 7
        assert not (set(row["input_ids"][3:]) & {2, 3})


def test_mix_chat_and_replay_exact_counts_and_sft_g5_preflight(tmp_path: Path):
    chat_rows = [
        {"id": f"chat_{i}", "input_ids": [0, 20, 21, 22, 23], "loss_mask": [0, 0, 1, 1, 1],
         "prompt_len": 2, "n_tokens": 5, "n_trained": 3, "split": "train"}
        for i in range(95)
    ]
    chat_path = tmp_path / "chat.jsonl"
    bsr.write_jsonl(chat_path, chat_rows)

    lm = _TinyLM(vocab=48)
    rep_rows, _ = bsr.generate_base_self_replay(
        lm, 0, 1, 48, {2, 3}, n_rows=10, seq_len=8, temperature=1.0, seed=1, batch_size=5, device="cpu", use_bf16=False,
    )
    mixed_path = tmp_path / "mixed.jsonl"
    meta = bsr.mix_chat_and_replay(chat_path, rep_rows, mixed_path, replay_frac=0.05)
    assert meta["chat_rows"] == 95 and meta["replay_rows"] == 5 and meta["total_rows"] == 100
    assert abs(meta["actual_replay_row_frac"] - 0.05) < 1e-6

    # Verify compatibility with production sft_g5.preflight_rows + read_rows contracts
    sft_g5.preflight_rows(mixed_path, "train", True)
    loaded = sft_g5.read_rows(mixed_path, "train")
    assert len(loaded) == 100
    assert sum(len(r["input_ids"]) for r in loaded) == 95 * 5 + 5 * 8
    assert sum(r["id"].startswith("base_self_replay_") for r in loaded[:50]) in (2, 3)


def test_required_replay_rows_bounds():
    assert bsr.required_replay_rows(3903, 0.05) == 205
    assert bsr.required_replay_rows(3903, 0.20) == 976
    with pytest.raises(ValueError):
        bsr.required_replay_rows(3903, 0.0)
    with pytest.raises(ValueError):
        bsr.required_replay_rows(3903, 1.0)


def _legacy_row(row_id, split="train"):
    row = {"id": row_id, "input_ids": [0, 20, 21], "loss_mask": [0, 0, 1], "prompt_len": 2}
    if split is not None:
        row["split"] = split
    return row


@fixture
def replay_cli(tmp_path, monkeypatch):
    """Real CLI/generator with a small local model in place of artifact loading."""
    config = tmp_path / "adapter.yaml"
    config.write_text("mode: run_folder\nnative: null\n", encoding="utf-8")
    chat = tmp_path / "chat.jsonl"
    bsr.write_jsonl(chat, [_legacy_row(f"chat_{i}") for i in range(4)])
    out = tmp_path / "out"
    bundle = SimpleNamespace(
        model=_TinyLM(), spec={"vocab_size": 48}, native=None,
        artifacts=SimpleNamespace(tokenizer=SimpleNamespace(
            token_to_id={"<|begin_of_text|>": 0, "<|end_of_text|>": 1, "<|im_start|>": 2}.get,
            get_vocab_size=lambda: 48,
        )),
        special={"bos_id_g5": 0, "tokens": {"end_of_sequence": {"id": 3}}},
    )
    calls = []

    def build(adapter_config, device):
        calls.append((adapter_config, device))
        return SimpleNamespace(require_bundle=lambda: bundle)

    monkeypatch.setattr(ta, "build", build)
    args = ["--adapter-config", str(config), "--chat-train", str(chat), "--out", str(out),
            "--device", "cpu", "--seq-len", "4", "--replay-frac", "0.5", "--batch-size", "2"]
    return args, config, chat, out, bundle, calls


@parametrize("alias_missing", [False, True])
def test_cli_legacy_output_reaches_real_consumer(replay_cli, capsys, alias_missing):
    args, config, chat, out, bundle, calls = replay_cli
    if alias_missing:
        config.write_text("mode: run_folder\n", encoding="utf-8")
        bundle.artifacts.tokenizer.token_to_id = {"<|begin_of_text|>": 0, "<|im_start|>": 2}.get
    assert bsr.main(args) == 0
    assert len(calls) == 1
    assert capsys.readouterr().out.startswith("BASE_SELF_REPLAY_OK ")
    manifest = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["chat_train_sha256"] == bsr.sha256_file(chat)
    assert manifest["replay"]["prefix_source"] == "adapter_bos_eos"
    assert (manifest["replay"]["bos_id"], manifest["replay"]["eos_id"]) == (0, 3)
    sft_g5.preflight_rows(out / "mixed_train.jsonl", "train", True)
    rows = sft_g5.read_rows(out / "mixed_train.jsonl", "train")
    assert [row["id"] for row in rows[::2]] == [f"chat_{i}" for i in range(4)]
    assert [row["input_ids"][0] for row in rows[1::2]] == [0, 3, 0, 3]
    assert all(2 not in row["input_ids"][1:] for row in rows[1::2])


def test_native_record_is_refused_before_build_and_by_real_consumer(replay_cli):
    from test_sft_g5_native import codec_with, records

    args, _, chat, out, _, calls = replay_cli
    native_row = records(codec_with(), 1, "train")[0]
    bsr.write_jsonl(chat, [_legacy_row("legacy"), native_row])
    with pytest.raises(SystemExit, match="sft-record-v1"):
        sft_g5.read_rows(chat, "train")
    with pytest.raises(ValueError, match="sft-record-v1"):
        bsr.main(args)
    assert not calls and not out.exists()


@parametrize("value", ["eval", None, "malformed-json", "missing-mask"])
def test_cli_rejects_legacy_bad_input_before_build(replay_cli, value):
    args, _, chat, out, _, calls = replay_cli
    row = _legacy_row("bad", value)
    error = "split='train'"
    if value == "malformed-json":
        with chat.open("a", encoding="utf-8") as f:
            f.write("invalid\n")
        error = "JSON"
    else:
        if value == "missing-mask":
            row["split"] = "train"
            del row["loss_mask"]
            error = "loss_mask"
        bsr.write_jsonl(chat, [_legacy_row("valid"), row])
    with pytest.raises(ValueError, match=error):
        bsr.main(args)
    assert not calls and not out.exists()


@parametrize("from_config", [True, False], ids=["config", "bundle"])
def test_cli_rejects_native_configuration_or_loaded_bundle(replay_cli, from_config):
    args, config, _, out, bundle, calls = replay_cli
    if from_config:
        config.write_text(
            "mode: run_folder\nnative:\n  dictionary_dir: dictionary\n  encoder: encode.py\n"
            f"  dictionary_sha256: {'d' * 64}\n  encoder_sha256: {'e' * 64}\n"
            "  valid_vocab_size: 48\n",
            encoding="utf-8",
        )
    bundle.native = SimpleNamespace(valid_vocab_size=48)
    with pytest.raises(ValueError, match="native"):
        bsr.main(args)
    assert len(calls) == int(not from_config)
    assert not out.exists()


@parametrize(("input_name", "output_name", "alias"), [
    ("chat", "mixed_train.jsonl", "same"),
    ("chat", "replay.jsonl", "symlink"),
    ("config", "manifest.json", "symlink"),
    ("prefixes", "replay.jsonl", "hardlink"),
    ("chat", "manifest.json", "parent-symlink"),
    ("output", "mixed_train.jsonl", "symlink"),
])
def test_cli_rejects_output_aliases_before_build(replay_cli, input_name, output_name, alias):
    args, config, chat, out, _, calls = replay_cli
    out.mkdir()
    output = out / output_name
    if input_name == "prefixes":
        source = chat.with_name("prefixes.json")
        source.write_text("[[0]]\n", encoding="utf-8")
        args += ["--seed-prefixes-json", str(source)]
    elif input_name == "config":
        source = config
    elif input_name == "output":
        source = out / "replay.jsonl"
        source.write_bytes(b"existing output\n")
    else:
        source = chat
    before = source.read_bytes()
    if alias == "same":
        source.rename(output)
        source = output
        args[3] = str(source)
    elif alias == "hardlink":
        output.hardlink_to(source)
    elif alias == "parent-symlink":
        source.rename(output)
        source = output
        linked_out = out.with_name("linked-out")
        linked_out.symlink_to(out, target_is_directory=True)
        args[3] = str(linked_out / output_name)
    else:
        output.symlink_to(source)
    existing = set(out.iterdir())
    with pytest.raises(ValueError, match="aliases"):
        bsr.main(args)
    assert not calls and set(out.iterdir()) == existing and source.read_bytes() == before


@parametrize(("location", "split"), [("chat", "eval"), ("replay", "eval"),
                                                 ("replay", None), ("replay", "native")])
def test_direct_mix_refuses_invalid_rows_without_rewriting_output(tmp_path, location, split):
    bad = _legacy_row("bad", split)
    if split == "native":
        bad.update(split="train", schema="sft-record-v1")
    chat = tmp_path / "chat.jsonl"
    bsr.write_jsonl(chat, [bad if location == "chat" else _legacy_row("chat")])
    replay = [bad if location == "replay" else _legacy_row("replay")]
    out = tmp_path / "mixed.jsonl"
    out.write_bytes(b"existing output\n")
    with pytest.raises(ValueError, match="split='train'|sft-record-v1"):
        bsr.mix_chat_and_replay(chat, replay, out, replay_frac=0.5)
    assert out.read_bytes() == b"existing output\n"


@parametrize("broken_link", [False, True])
def test_cli_refuses_existing_output_including_run_folder_manifest(replay_cli, broken_link):
    args, config, _, out, _, calls = replay_cli
    out.mkdir()
    config.write_text("mode: run_folder\nrun_folder:\n  path: out\n", encoding="utf-8")
    manifest = out / "manifest.json"
    if broken_link:
        manifest.symlink_to(out / "missing")
    else:
        manifest.write_bytes(b"run folder manifest\n")
    with pytest.raises(ValueError, match="output already exists: .*manifest.json"):
        bsr.main(args)
    assert not calls and list(out.iterdir()) == [manifest]
    if broken_link:
        assert manifest.is_symlink() and not manifest.exists()
    else:
        assert manifest.read_bytes() == b"run folder manifest\n"


def test_cli_does_not_clobber_output_created_after_preflight(replay_cli, monkeypatch):
    args, _, _, out, _, _ = replay_cli
    replay_path = out / "replay.jsonl"
    generate = bsr.generate_base_self_replay

    def generate_with_concurrent_writer(*args, **kwargs):
        out.mkdir()
        replay_path.write_bytes(b"other process output\n")
        return generate(*args, **kwargs)

    monkeypatch.setattr(bsr, "generate_base_self_replay", generate_with_concurrent_writer)
    with pytest.raises(FileExistsError):
        bsr.main(args)
    assert list(out.iterdir()) == [replay_path]
    assert replay_path.read_bytes() == b"other process output\n"


@parametrize(("mask", "error"), [
    ([1, 0, 0], "first token"),
    ([0, 0, 0], "supervised next-token target"),
    ([0, 2, 1], "binary"),
    ([], "as long as input_ids"),
])
def test_cli_rejects_invalid_shifted_masks_before_build(replay_cli, mask, error):
    args, _, chat, out, _, calls = replay_cli
    bsr.write_jsonl(chat, [{**_legacy_row("bad-mask"), "loss_mask": mask}])
    with pytest.raises(ValueError, match=error):
        bsr.main(args)
    assert not calls and not out.exists()


def test_cli_refuses_empty_chat_file_before_build(replay_cli):
    args, _, chat, out, _, calls = replay_cli
    chat.write_bytes(b"\r\n  \n")
    with pytest.raises(ValueError, match="chat_rows must be > 0"):
        bsr.main(args)
    assert not calls and not out.exists()


def test_p1536_configured_boundaries_win_over_named_specials(replay_cli, monkeypatch):
    args, _, _, out, bundle, _ = replay_cli
    data = (HERE.parents[1] / "03-tokenizer/release/tokenizer.json").read_bytes()
    assert hashlib.sha256(data).hexdigest() == "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
    by_name = {item["content"]: item["id"] for item in json.loads(data)["added_tokens"]}
    assert by_name["<|end_of_text|>"] == 36
    assert by_name["<|endoftext|>"] == 130822
    assert by_name["<|begin_of_text|>"] == 130725
    bundle.artifacts.tokenizer.token_to_id = by_name.get
    bundle.special = {"bos_id_g5": 130725, "tokens": {"end_of_sequence": {"id": 130822}}}
    bundle.spec["vocab_size"] = 131072

    def check_seeds(lm, bos_id, eos_id, vocab_size, forbidden_ids, **kwargs):
        assert (bos_id, eos_id) == (130725, 130822)
        assert eos_id in forbidden_ids
        raise RuntimeError("boundary check complete")

    monkeypatch.setattr(bsr, "generate_base_self_replay", check_seeds)
    with pytest.raises(RuntimeError, match="boundary check complete"):
        bsr.main(args)
    assert not out.exists()


def test_configured_bos_overrides_a_different_named_id(replay_cli):
    args, _, _, out, bundle, _ = replay_cli
    bundle.special["bos_id_g5"] = 16
    bsr.main(args)
    rows = sft_g5.read_rows(out / "replay.jsonl", "train")
    assert [row["input_ids"][0] for row in rows] == [16, 3, 16, 3]


def test_invalid_generated_mask_leaves_no_partial_replay(replay_cli, monkeypatch):
    args, _, _, out, _, _ = replay_cli
    generate = bsr.generate_base_self_replay

    def corrupt(*a, **kw):
        rows, stats = generate(*a, **kw)
        rows[-1]["loss_mask"][0] = 1
        return rows, stats

    monkeypatch.setattr(bsr, "generate_base_self_replay", corrupt)
    with pytest.raises(ValueError, match="first token"):
        bsr.main(args)
    assert not out.exists()
