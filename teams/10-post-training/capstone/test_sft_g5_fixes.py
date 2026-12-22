"""Regression tests for PR 1: sft_g5.py and hybrid_optim.py OOM, crash, and throughput fixes."""
from __future__ import annotations

import ast
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAPSTONE = Path(__file__).resolve().parent
SFT_G5 = CAPSTONE / "sft_g5.py"
HYBRID_OPTIM = CAPSTONE / "hybrid_optim.py"


def _parse_ast(path: Path) -> ast.Module:
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def test_sft_g5_and_hybrid_optim_compile_cleanly():
    for path in (SFT_G5, HYBRID_OPTIM):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_sft_g5_no_read_bytes_for_state_or_export_sha256():
    src = SFT_G5.read_text(encoding="utf-8")
    tree = _parse_ast(SFT_G5)
    for fn_name in ("save_state", "save_and_export_team7"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        segment = ast.get_source_segment(src, fn) or ""
        assert "read_bytes()" not in segment, f"{fn_name} must use stream_sha256 instead of read_bytes()"
        assert "stream_sha256(" in segment


def test_sft_g5_structural_guards_in_ast():
    src = SFT_G5.read_text(encoding="utf-8")
    assert "while len(order) < args.batch:" in src
    assert "while len(order) < self.batch:" in src
    assert "if len(order) < args.batch:" not in src
    assert "if len(order) < self.batch:" not in src
    assert 'r["prompt_len"] > 0 and r["loss_mask"][r["prompt_len"] - 1] == 1' in src
    assert "cap_t0 = time.perf_counter()\n" in src
    assert "del st" in src
    assert "del fresh" in src
    assert "lm.cpu()" in src
    assert '"autocast": "none"' in src


def test_muon_bucket_chunk_equivalence():
    torch = pytest.importorskip("torch")
    sys.path[:0] = [str(CAPSTONE)]
    import hybrid_optim as ho  # noqa: PLC0415

    torch.manual_seed(0)
    ps_full = [torch.randn(8, 8, requires_grad=True) for _ in range(5)]
    ps_chunk = [p.detach().clone().requires_grad_(True) for p in ps_full]
    grads = [torch.randn_like(p) for p in ps_full]
    for p, g in zip(ps_full, grads):
        p.grad = g.clone()
    for p, g in zip(ps_chunk, grads):
        p.grad = g.clone()

    opt_full = ho.Muon(ps_full, lr=1e-2, bucket_chunk=None)
    opt_chunk = ho.Muon(ps_chunk, lr=1e-2, bucket_chunk=2)
    opt_full.step()
    opt_chunk.step()
    for a, b in zip(ps_full, ps_chunk):
        assert torch.allclose(a, b, atol=1e-6)


def test_muon_invalid_bucket_chunk_raises():
    torch = pytest.importorskip("torch")
    sys.path[:0] = [str(CAPSTONE)]
    import hybrid_optim as ho  # noqa: PLC0415

    with pytest.raises(ValueError, match="bucket_chunk"):
        ho.Muon([torch.zeros(4, 4)], lr=1e-3, bucket_chunk=0)


def test_sft_g5_parse_args_autocast_and_judge_prompt_error(tmp_path):
    pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("sft_g5_under_test", SFT_G5)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    args = mod.parse_args([
        "--adapter-config", str(tmp_path / "a.yaml"),
        "--train", str(tmp_path / "train.jsonl"),
        "--eval", str(tmp_path / "eval.jsonl"),
        "--method", "full",
        "--autocast", "bf16",
        "--out", str(tmp_path / "out"),
    ])
    assert args.autocast == "bf16"

    class _FakeTok:
        def token_to_id(self, tok):
            return 100

    class _FakeBundle:
        special = {"tokens": {"end_of_turn": {"id": 2}, "end_of_sequence": {"id": 3}}}
        artifacts = SimpleNamespace(tokenizer=_FakeTok())

        @staticmethod
        def completion_bytes(ids):
            # Ends with assistant header, but prompt body is malformed for render.parse
            head = f"{mod.render.T['im_start']}assistant\n"
            if ids == [1]:
                return ("bad_prompt_without_im_start" + head).encode("utf-8")
            return b"hello"

    rec = mod.judge(_FakeBundle(), [1], [2])
    assert rec["valid"] is False
    assert rec["reason"].startswith("prompt_parse_error:")
