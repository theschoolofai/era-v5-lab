"""Config-driven CPU gates for KE-gram, depth attention, and step-rank RNG."""

from __future__ import annotations

import importlib
import os
import sys
from contextlib import nullcontext
from pathlib import Path

import pytest
import torch

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "src"))

from layer_attention import DepthAttention  # noqa: E402
from production_readiness import (  # noqa: E402
    ReadinessConfig,
    check_depth_attention,
    check_kegram,
)

pytestmark = pytest.mark.no_kronecker


def small_config(**overrides):
    values = dict(batch_size=2, sequence_length=8, vocab_size=12, model_width=8,
                  n_layers=3, max_token_bytes=4, activation_dtype="float32",
                  norm_eps=1e-5,
                  kegram_n=3, kegram_layers=(1,), kegram_join="pre_spread", hash_slots=0,
                  attention_layer=1)
    values.update(overrides)
    return ReadinessConfig(**values)


def review_kegram_classes():
    """Load the public review-repo implementation from T4_REVIEW_REPO, without vendoring it here."""
    root = os.environ.get("T4_REVIEW_REPO")
    if not root:
        pytest.skip("set T4_REVIEW_REPO to the public Team 4 review checkout")
    root = Path(root).resolve()
    if not (root / "v5/model/kegram.py").is_file():
        pytest.fail("T4_REVIEW_REPO must contain v5/model/kegram.py")
    sys.path.insert(0, str(root))
    try:
        module = importlib.import_module("v5.model.kegram")
    except ImportError as exc:
        pytest.fail(f"could not import review KE-gram module: {exc}")
    return module.KEGram, module.KEGramTables


@pytest.mark.parametrize(("order", "dtype"), [(2, "float32"), (2, "bfloat16"), (3, "float32"), (3, "bfloat16")])
def test_review_kegram_g2_g3_cpu(order, dtype):
    cfg = small_config(kegram_n=order, activation_dtype=dtype)
    KEGram, KEGramTables = review_kegram_classes()
    torch.manual_seed(1234)
    rows = torch.randint(0, 256, (cfg.vocab_size, cfg.max_token_bytes), dtype=torch.uint8)
    lengths = torch.randint(1, cfg.max_token_bytes + 1, (cfg.vocab_size,))
    tables = KEGramTables(rows, lengths, L=cfg.max_token_bytes)
    gram = KEGram(torch.eye(256), torch.eye(cfg.max_token_bytes), cfg.model_width,
                  cfg.n_layers, order, hash_slots=cfg.hash_slots)
    ids = torch.randint(0, cfg.vocab_size, (cfg.batch_size, cfg.sequence_length))
    doc_ids = torch.zeros_like(ids)
    doc_ids[:, cfg.sequence_length // 2:] = 1
    hidden = torch.randn(cfg.batch_size, cfg.sequence_length, cfg.model_width,
                         dtype=cfg.torch_dtype, requires_grad=True)
    context = torch.autocast("cpu", dtype=cfg.torch_dtype) if dtype == "bfloat16" else nullcontext()
    with context:
        result = check_kegram(cfg, gram, tables, ids, doc_ids, hidden)
    assert result["memory_shape"] == [cfg.batch_size, cfg.sequence_length, cfg.model_width]
    assert result["memory_dtype"] == "torch.float32"
    assert result["parameters_with_grad"] == sum(p.requires_grad for p in gram.parameters())
    half = cfg.sequence_length // 2
    with torch.no_grad():
        packed = gram.memory(ids, tables, doc_ids)
        separate = torch.cat((gram.memory(ids[:, :half], tables), gram.memory(ids[:, half:], tables)), dim=1)
    torch.testing.assert_close(packed, separate, atol=1e-6, rtol=1e-6)


@pytest.mark.parametrize("dtype", ["float32", "bfloat16"])
def test_depth_attention_cpu_config_and_gradients(dtype):
    cfg = small_config(activation_dtype=dtype)
    torch.manual_seed(1234)
    module = DepthAttention(cfg.n_layers, cfg.model_width, eps=cfg.norm_eps)
    with torch.no_grad():
        module.queries.normal_()
    states = [torch.randn(cfg.batch_size, cfg.sequence_length, cfg.model_width,
                          dtype=cfg.torch_dtype, requires_grad=True)
              for _ in range(cfg.n_layers + 1)]
    result = check_depth_attention(cfg, module, states, layer=cfg.attention_layer)
    assert result["weights_shape"] == [cfg.batch_size, cfg.sequence_length, 2]
    assert result["activation_dtype"] == str(cfg.torch_dtype)


def test_depth_attention_zero_query_starts_as_prior_state_mean():
    module = DepthAttention(n_layer=3, width=8, eps=1e-5)
    states = [torch.randn(2, 8, 8) for _ in range(3)]
    torch.testing.assert_close(module.mix(2, states), torch.stack(states).mean(dim=0), atol=1e-6, rtol=1e-6)


def test_production_defaults_are_kegram_g3_hash_off_and_pre_spread():
    cfg = ReadinessConfig(batch_size=1, sequence_length=2, vocab_size=2, model_width=4, n_layers=2)
    assert cfg.kegram_n == 3
    assert cfg.kegram_layers == (1,)
    assert cfg.kegram_join == "pre_spread"
    assert cfg.hash_slots == 0
    assert cfg.attention_layer is None


def test_layer_attention_rejects_future_or_malformed_states():
    module = DepthAttention(3, 4, eps=1e-5)
    with pytest.raises(ValueError, match="layer"):
        module.weights(3, [torch.zeros(1, 2, 4)] * 4)
    with pytest.raises(ValueError, match="shape"):
        module.mix(1, [torch.zeros(1, 2, 4), torch.zeros(1, 2, 5)])


def test_step_generator_state_restores_mask():
    if not os.environ.get("T4_REVIEW_REPO"):
        pytest.skip("set T4_REVIEW_REPO to the public Team 4 review checkout")
    review_root = Path(os.environ["T4_REVIEW_REPO"]).resolve()
    sys.path.insert(0, str(review_root))
    from v5.model.embedding_head import KASCodec, KASHead

    rows = torch.tensor([[1], [2], [3], [4]], dtype=torch.uint8)
    lengths = torch.ones(4, dtype=torch.long)
    codec = KASCodec(torch.eye(256)[:, :2], torch.eye(32))
    head = KASHead(rows, lengths, width=4, codec=codec, tok_dropout=0.5).train()
    generator = torch.Generator(device="cpu").manual_seed(6404)
    saved_state = generator.get_state()
    head.begin_step(generator)
    first = head._row_mask.clone()
    restored = torch.Generator(device="cpu")
    restored.set_state(saved_state)
    head.end_step()
    head.begin_step(restored)
    torch.testing.assert_close(head._row_mask, first, atol=0, rtol=0)


def test_two_rank_local_generators_draw_identical_masks():
    if not os.environ.get("T4_REVIEW_REPO"):
        pytest.skip("set T4_REVIEW_REPO to the public Team 4 review checkout")
    review_root = Path(os.environ["T4_REVIEW_REPO"]).resolve()
    sys.path.insert(0, str(review_root))
    from v5.model.embedding_head import KASCodec, KASHead

    rows = torch.tensor([[1], [2], [3], [4]], dtype=torch.uint8)
    lengths = torch.ones(4, dtype=torch.long)
    heads = [KASHead(rows, lengths, width=4,
                     codec=KASCodec(torch.eye(256)[:, :2], torch.eye(32)),
                     tok_dropout=0.5).train() for _ in range(2)]
    generators = [torch.Generator(device="cpu").manual_seed(6404) for _ in range(2)]
    saved_states = [generator.get_state() for generator in generators]
    for head, generator in zip(heads, generators, strict=True):
        head.begin_step(generator)
    torch.testing.assert_close(heads[0]._row_mask, heads[1]._row_mask, atol=0, rtol=0)
    expected = heads[0]._row_mask.clone()
    for head, state in zip(heads, saved_states, strict=True):
        generator = torch.Generator(device="cpu")
        generator.set_state(state)
        head.end_step()
        head.begin_step(generator)
        torch.testing.assert_close(head._row_mask, expected, atol=0, rtol=0)
