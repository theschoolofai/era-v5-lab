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
    assert "cap_t0 = time.perf_counter() if team7 is not None else t0" in src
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


def test_sft_g5_generate_and_judge_batch_vs_single_and_mask_checks_prompt_len_zero():
    torch = pytest.importorskip("torch")
    spec = importlib.util.spec_from_file_location("sft_g5_under_test2", SFT_G5)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    class _FakeTok:
        def token_to_id(self, tok):
            return {"<|im_start|>": 10, "<|im_end|>": 2, "<|endoftext|>": 3}.get(tok, 100)

    im_s, im_e = mod.render.T["im_start"], mod.render.T["im_end"]
    prompt_str = f"{im_s}system\nReasoning effort: 1k{im_e}\n{im_s}user\nhi{im_e}\n{im_s}assistant\n"
    p_ids = list(prompt_str.encode("utf-8"))
    g_ids = list(b"ok") + [2]

    class _Bundle:
        spec = {"block_size": 256}
        kv_cache = False
        special = {"tokens": {"end_of_turn": {"id": 2}, "end_of_sequence": {"id": 3}}}
        artifacts = SimpleNamespace(tokenizer=_FakeTok())

        @staticmethod
        def completion_bytes(ids):
            out = bytearray()
            for t in ids:
                if t == 2:
                    out.extend(im_e.encode("utf-8"))
                else:
                    out.append(t)
            return bytes(out)

        @staticmethod
        def sample(prompt, k, mn, temp, gen):
            seq = torch.tensor([prompt + g_ids + [0] * (mn - len(g_ids))], dtype=torch.long)
            cm = torch.zeros((1, mn), dtype=torch.bool)
            cm[0, : len(g_ids)] = True
            return seq, cm, ["stop:2"]

        def sample_many(self, prompts, k, mn, temp, gen):
            return [self.sample(p, k, mn, temp, gen) for p in prompts]

    rows = [
        {"id": 0, "input_ids": p_ids + g_ids, "prompt_len": len(p_ids)},
        {"id": 1, "input_ids": p_ids + g_ids, "prompt_len": len(p_ids)},
    ]
    b_single = _Bundle()
    delattr(_Bundle, "sample_many")
    sum_s, recs_s = mod.generate_and_judge(b_single, rows, max_new=32, limit=2)
    many_calls = []
    b_batch = _Bundle()
    def _sample_many(prompts, k, mn, temp, gen):
        many_calls.append(len(prompts))
        return [b_batch.sample(p, k, mn, temp, gen) for p in prompts]
    b_batch.sample_many = _sample_many
    sum_b, recs_b = mod.generate_and_judge(b_batch, rows, max_new=32, limit=2)
    assert many_calls == [2], "generate_and_judge must dispatch via sample_many when available"
    assert sum_s["format_validity"] == sum_b["format_validity"] == 1.0
    assert [r["reason"] for r in recs_s] == [r["reason"] for r in recs_b] == ["ok", "ok"]

    # prompt_len == 0 must NOT index loss_mask[-1] and falsely report assistant_header_supervised=True
    class _TinyLM(torch.nn.Module):
        def forward(self, ids, mask):
            return mod._Hidden(torch.zeros((ids.shape[0], ids.shape[1], 4)))
    class _TinyWrapper:
        model = _TinyLM()
        @staticmethod
        def lm_head(h):
            return torch.zeros((h.shape[0], 16))
    mc = mod.mask_checks(
        _TinyWrapper(),
        [{"id": 0, "input_ids": [1, 2, 3], "loss_mask": [0, 0, 1], "prompt_len": 0, "kind": 0}],
        "cpu",
        _Bundle(),
        micro_tokens=8,
    )
    assert mc["assistant_header_supervised"] is False
