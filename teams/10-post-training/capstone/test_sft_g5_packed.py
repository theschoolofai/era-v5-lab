"""`sft_g5.py --pack`: an update's rows packed into sequences with no padding, attention kept inside each document (Team 5's `segments`), RoPE restarted at
each document's first token. The packed loss and gradients equal those of the same rows unpacked (up to float rounding); a pack that lets documents see each
other, or that does not restart positions, does not; the whole run (from shards) follows the unpacked run's losses, resumes, and refuses a capacity below the
longest row. Uses the tiny Team 5 stand-in model of test_sft_g5_native.py (needs Team 5's harness and pyarrow: skipped without them)."""
from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
try:
    import test_sft_g5_shards as sh
    from test_sft_g5_native import native_standin  # noqa: F401  (fixture)
    from test_sft_g5_resume import _argv, _die_in_update, _losses, deterministic, standin  # noqa: F401  (fixtures)
    from test_sft_g5_shards import shard_standin  # noqa: F401  (fixture)
except ImportError as exc:       # Team 5's harness is not in this checkout
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402

bench = sft_g5.bench

# Not caught by a test in this file, on purpose: a label that crosses a document boundary is covered by `sft/test_pack_layout.py` (`shifted_labels`, #2027),
# and the order of the rows inside a pack changes the loss only by float rounding.


def _setup(d, codec):
    bundle = ta.build(d / "adapter.yaml", device="cpu").require_bundle()
    wrapper = sft_g5.G5ForBench(bundle.model, bundle.native.valid_vocab_size)
    rows = sft_g5.read_rows(d / "train.jsonl", "train", bundle.native, False)
    return wrapper, rows


def _loss_and_grads(wrapper, mbs):
    wrapper.zero_grad(set_to_none=True)
    loss, count = bench.accumulate(wrapper, mbs, "cpu")
    grads = {n: p.grad.detach().clone() for n, p in wrapper.named_parameters() if p.grad is not None}
    return loss, count, grads


def _close(a, b, rtol=1e-3, atol=1e-5):
    return all(torch.allclose(a[n], b[n], rtol=rtol, atol=atol) for n in a) and set(a) == set(b)


def test_packed_loss_and_gradients_equal_the_unpacked_ones_and_the_pack_has_no_padding(native_standin):
    d, codec = native_standin
    wrapper, rows = _setup(d, codec)
    rows = rows[:6]
    unpacked = [bench.collate(g, 0) for g in bench.plan_microbatches(rows, 128)]
    packed = sft_g5.pack_microbatches(rows, 512)
    assert sum(mb.input_ids.numel() for mb in packed) == sum(len(r["input_ids"]) for r in rows)     # no padding slot at all
    assert sum(mb.input_ids.numel() for mb in unpacked) >= sum(mb.input_ids.numel() for mb in packed)
    assert all(int((mb.attention_mask > 0).all()) for mb in packed) and max(int(mb.attention_mask.max()) for mb in packed) > 1   # several documents in a pack
    loss_u, n_u, g_u = _loss_and_grads(wrapper, unpacked)
    loss_p, n_p, g_p = _loss_and_grads(wrapper, packed)
    assert n_p == n_u == sum(sum(r["loss_mask"][1:]) for r in rows)
    assert loss_p == pytest.approx(loss_u, rel=1e-5) and _close(g_p, g_u)
    assert any(float(g.abs().sum()) > 0 for g in g_p.values())                                        # the comparison is not between two zero gradients


def test_a_pack_whose_documents_can_see_each_other_gives_another_loss(native_standin):
    d, codec = native_standin
    wrapper, rows = _setup(d, codec)
    packed = sft_g5.pack_microbatches(rows[:6], 512)
    base, _, _ = _loss_and_grads(wrapper, packed)
    merged = [dataclasses.replace(mb, attention_mask=torch.ones_like(mb.attention_mask)) for mb in packed]            # one document: no isolation
    assert abs(_loss_and_grads(wrapper, merged)[0] - base) > 1e-4
    # Positions are not tested the same way: RoPE depends on relative positions only, so restarting them at each document does not change this
    # model's loss as long as attention is isolated; the restart is for encodings that read absolute positions, and is kept as Team 5's format asks.


def test_labels_never_cross_a_document_boundary_and_the_first_token_never_trains(native_standin):
    d, codec = native_standin
    wrapper, rows = _setup(d, codec)
    for mb in sft_g5.pack_microbatches(rows, 512):
        doc, lab, ids = mb.attention_mask[0], mb.labels[0], mb.input_ids[0]
        for t in range(len(lab)):
            if lab[t] != -100:
                assert doc[t] == doc[t + 1] and lab[t] == ids[t + 1]                 # the target is the next token of the same document
        starts = [0] + [t for t in range(1, len(doc)) if doc[t] != doc[t - 1]]
        assert all(mb.labels[0][s - 1] == -100 for s in starts[1:])                  # nothing predicts a document's first token


def test_a_packed_run_from_shards_follows_the_unpacked_losses_and_resumes(shard_standin, monkeypatch):
    d, _ = shard_standin
    extra = ("--micro-tokens", "512")
    plain = sh._run_shards(d, "plain", "full", *extra, steps=4)
    calls = []
    real = sft_g5.pack_microbatches
    monkeypatch.setattr(sft_g5, "pack_microbatches", lambda rows, cap: calls.append(len(rows)) or real(rows, cap))
    packed = sh._run_shards(d, "packed", "full", "--pack", *extra, steps=4)
    assert len(calls) == 4 and set(calls) == {3}                      # one packing per update, of its --batch rows
    monkeypatch.setattr(sft_g5, "pack_microbatches", real)
    a, b = [r["loss"] for r in plain["log"]], [r["loss"] for r in packed["log"]]
    assert len(a) == len(b) == 4 and all(abs(x - y) <= 1e-3 * abs(x) for x, y in zip(a, b)), (a, b)
    whole = sh._run_shards(d, "whole", "full", "--pack", *extra, "--save-every", "2", steps=5)
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        sh._run_shards(d, "crashed", "full", "--pack", *extra, "--save-every", "2", steps=5)
    restore()
    done = sh._run_shards(d, "crashed", "full", "--pack", *extra, "--save-every", "2", steps=5)
    assert done["resumed_from_step"] == 2 and _losses(done) == _losses(whole)


def test_pack_is_refused_before_the_first_update_when_the_model_has_no_segments_path(shard_standin, monkeypatch):
    d, _ = shard_standin
    from week2.model import LanguageModel
    real = LanguageModel.hidden
    monkeypatch.setattr(LanguageModel, "hidden", lambda self, ids, valid: real(self, ids, valid))     # a model whose hidden takes no `segments`
    with pytest.raises(SystemExit, match="no packed-attention path"):
        sh._run_shards(d, "nopack", "full", "--pack", "--micro-tokens", "512", steps=2)
    assert not (d / "nopack" / "model.safetensors").exists()


def test_pack_is_refused_before_the_first_update_when_micro_tokens_is_above_the_models_packed_ceiling(shard_standin, monkeypatch):
    d, _ = shard_standin
    import week2.model as wm
    assert sft_g5.packed_ceiling(wm.LanguageModel.__new__(wm.LanguageModel)) == wm.PACKED_MAX_T == 65536       # the real limit of Team 5's model is read, not copied
    monkeypatch.setattr(wm, "PACKED_MAX_T", 256)
    with pytest.raises(SystemExit, match=r"--micro-tokens 512 is above the model's PACKED_MAX_T=256"):
        sh._run_shards(d, "toolong", "full", "--pack", "--micro-tokens", "512", steps=2)
    assert not (d / "toolong" / "model.safetensors").exists()
    monkeypatch.setattr(wm, "PACKED_MAX_T", 512)                                      # at the ceiling it runs
    done = sh._run_shards(d, "atceiling", "full", "--pack", "--micro-tokens", "512", steps=1)
    assert len(done["log"]) == 1
    class Plain(torch.nn.Module):                                                      # a model whose module has no such limit: nothing to ask
        pass
    assert sft_g5.packed_ceiling(Plain()) is None


def test_pack_says_so_when_no_model_limit_is_found_and_stays_quiet_when_one_is(shard_standin, monkeypatch, capsys):
    d, _ = shard_standin
    sh._run_shards(d, "known", "full", "--pack", "--micro-tokens", "512", steps=1)
    assert "no PACKED_MAX_T found" not in capsys.readouterr().err                      # the real limit is found: no line
    monkeypatch.setattr(sft_g5, "packed_ceiling", lambda lm: None)                     # a wrapper from another module: no limit found
    sh._run_shards(d, "unknown", "full", "--pack", "--micro-tokens", "512", steps=1)
    err = capsys.readouterr().err
    assert "no PACKED_MAX_T found for this model" in err and "--micro-tokens 512 is not checked" in err


def test_pack_needs_a_capacity_for_the_longest_row_and_changes_the_resume_key_only_when_asked_for(shard_standin):
    d, _ = shard_standin
    with pytest.raises(SystemExit, match="--pack needs --micro-tokens"):
        sh._run_shards(d, "x", "full", "--pack", "--micro-tokens", "8", steps=2)
    assert not (d / "x" / "model.safetensors").exists()
    off = json.loads(sft_g5.resume_key(sft_g5.parse_args(_argv(d, "o", "full")), {}, torch.nn.Linear(1, 1)))
    on = json.loads(sft_g5.resume_key(sft_g5.parse_args(_argv(d, "o", "full", "--pack")), {}, torch.nn.Linear(1, 1)))
    assert "pack" not in off["args"] and on["args"]["pack"] == "True"
