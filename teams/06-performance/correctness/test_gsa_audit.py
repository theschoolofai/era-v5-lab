"""CPU source diagnostics and guarded runtime checks of pinned V4 GSA."""
import ast
import json

import pytest
import torch

from models.v4_kas import V4_COMMIT, default_root
from perfkit.gsa_audit import (
    boundary_probe, document_causal_mask, inspect, mask_normalizer,
    source_evidence, sparse_reference, verified_source,
)


@pytest.fixture(scope="module")
def pinned_source():
    root = default_root()
    if not root.exists():
        pytest.skip("pinned V4 unavailable; fetch it or set G6_V4_ROOT")
    tree, provenance = verified_source(root)
    assert provenance["v4_commit"] == V4_COMMIT
    return root, tree


def test_window_and_padding_contract():
    ids = torch.tensor([[1, 1, 2, 2, 0, 0]], dtype=torch.int32)
    expected = torch.tensor([[
        [1, 0, 0, 0, 0, 0], [1, 1, 0, 0, 0, 0],
        [0, 0, 1, 0, 0, 0], [0, 0, 1, 1, 0, 0],
        [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 1, 1],
    ]], dtype=torch.bool)
    assert torch.equal(document_causal_mask(ids), expected)


@pytest.mark.parametrize("ids", [
    torch.ones(3, dtype=torch.int64),
    torch.ones(1, 0, dtype=torch.int64),
    torch.ones(1, 3),
    torch.tensor([[1, -1]]),
])
def test_invalid_document_metadata(ids):
    with pytest.raises(ValueError):
        document_causal_mask(ids)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_sparse_reference_against_independent_dense_equations(dtype):
    generator = torch.Generator().manual_seed(1234)
    q, k, v = [torch.randn(2, 5, 2, 3, generator=generator, dtype=dtype,
                          requires_grad=True) for _ in range(3)]
    # Unique selected keys; two batches and heads, with uneven valid counts.
    indices = torch.tensor([[[0, 1, 2], [1, 0, 2], [2, 0, 1],
                             [3, 1, 0], [4, 2, 0]]] * 2)
    keep = torch.tensor([[[1, 0, 0], [1, 1, 0], [1, 1, 1],
                          [1, 1, 0], [1, 1, 1]]] * 2, dtype=torch.bool)
    actual = sparse_reference(q, k, v, indices, keep)
    dense_mask = torch.zeros(2, 5, 5, dtype=torch.bool)
    dense_mask.scatter_(2, indices, keep)
    scores = (q.permute(0, 2, 1, 3) @ k.permute(0, 2, 3, 1)) / 3 ** .5
    probs = scores.masked_fill(~dense_mask[:, None], -torch.inf).softmax(-1)
    expected = (probs @ v.permute(0, 2, 1, 3)).permute(0, 2, 1, 3)
    upstream = torch.randn(actual.shape, generator=generator, dtype=dtype)
    actual_grads = torch.autograd.grad(actual, (q, k, v), upstream, retain_graph=True)
    expected_grads = torch.autograd.grad(expected, (q, k, v), upstream)
    tol = 2e-6 if dtype == torch.float32 else 1e-12
    torch.testing.assert_close(actual, expected, rtol=tol, atol=tol)
    for a, b in zip(actual_grads, expected_grads):
        torch.testing.assert_close(a, b, rtol=tol, atol=tol)


def test_reference_gradcheck():
    torch.manual_seed(4321)
    tensors = tuple(torch.randn(1, 3, 1, 2, dtype=torch.float64, requires_grad=True)
                    for _ in range(3))
    indices = torch.arange(3).view(1, 1, 3).expand(1, 3, 3)
    mask = torch.ones(1, 3, 3, dtype=torch.bool).tril()
    assert torch.autograd.gradcheck(
        lambda *x: sparse_reference(*x, indices, mask), tensors, atol=1e-5, rtol=1e-4)


def test_reference_document_isolation_outputs_and_gradients():
    torch.manual_seed(1234)
    q, k, v = [torch.randn(1, 6, 2, 3, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    indices = torch.arange(6).view(1, 1, 6).expand(1, 6, 6)
    keep = document_causal_mask(torch.tensor([[1, 1, 2, 2, 2, 0]]))
    output = sparse_reference(q, k, v, indices, keep)
    changed = [x.detach().clone() for x in (q, k, v)]
    for x in changed:
        x[:, :2] += 17
    perturbed = sparse_reference(*changed, indices, keep)
    torch.testing.assert_close(output[:, 2:5], perturbed[:, 2:5], rtol=0, atol=0)
    grads = torch.autograd.grad(output[:, 2:5].sum(), (q, k, v))
    for grad in grads:
        assert torch.count_nonzero(grad[:, :2]) == 0


def test_reference_causality():
    torch.manual_seed(4321)
    tensors = [torch.randn(1, 5, 1, 3, dtype=torch.float64) for _ in range(3)]
    indices = torch.arange(5).view(1, 1, 5).expand(1, 5, 5)
    keep = document_causal_mask(torch.ones(1, 5, dtype=torch.int64))
    before = sparse_reference(*tensors, indices, keep)
    changed = [x.clone() for x in tensors]
    for x in changed:
        x[:, 3:] += 100
    after = sparse_reference(*changed, indices, keep)
    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=0, atol=0)


def test_reference_self_only():
    tensors = [torch.randn(2, 3, 2, 4, dtype=torch.float64) for _ in range(3)]
    indices = torch.arange(3).view(1, 3, 1).expand(2, 3, 1)
    actual = sparse_reference(*tensors, indices, torch.ones_like(indices, dtype=torch.bool))
    torch.testing.assert_close(actual, tensors[2], rtol=0, atol=0)


@pytest.mark.parametrize("failure", ["bounds", "empty", "shape", "dtype"])
def test_reference_rejects_unsafe_selection(failure):
    q = torch.zeros(1, 3, 1, 2)
    indices = torch.arange(3).view(1, 3, 1)
    keep = torch.ones_like(indices, dtype=torch.bool)
    if failure == "bounds":
        indices[0, 0, 0] = 3
    elif failure == "empty":
        keep.zero_()
    elif failure == "shape":
        indices = indices[:, :2]
    else:
        indices = indices.float()
    with pytest.raises(ValueError):
        sparse_reference(q, q, q, indices, keep)


def test_normalizer_missing_helper_fails():
    with pytest.raises(ValueError, match="no _token_keep_mask"):
        mask_normalizer(ast.parse("pass"))


def test_pinned_helper_exposes_pairwise_mask_loss(pinned_source):
    _, tree = pinned_source
    probe = boundary_probe(mask_normalizer(tree))
    assert probe["normalized_bool_keep"] == [[True] * 6]
    assert probe["normalized_additive_keep"] == [[True] * 6]
    assert probe["cross_document_edges_after_normalization"] == 6
    assert probe["cross_document_edges_in_intended_mask"] == 0
    assert probe["reference_last_doc2_output_without_isolation"] == [.4, .4]
    assert probe["reference_last_doc2_output_with_isolation"] == [0., 0.]
    assert probe["cross_document_value_gradient_without_isolation"] > 0
    assert probe["cross_document_value_gradient_with_isolation"] == 0


def test_pinned_source_call_contract(pinned_source):
    _, tree = pinned_source
    evidence = source_evidence(tree)
    assert evidence["forward_arguments"] == ["self", "x", "attention_mask"]
    by_name = {call["callee"]: call for call in evidence["calls"]}
    assert set(by_name) == {"_token_keep_mask", "fused_indexer_topk", "triton_sparse_attention"}
    indexer = by_name["fused_indexer_topk"]["keywords"]
    assert indexer["causal"] == "True"
    assert indexer["is_training"] == "False"
    assert not {"doc_ids", "position_ids", "cu_seqlens"} & set(indexer)


def test_report_is_serializable_and_marks_runtime_unverified(pinned_source):
    root, _ = pinned_source
    report = json.loads(json.dumps(inspect(root)))
    assert report["provenance"]["v4_commit"] == V4_COMMIT
    assert report["environment"]["device"] == "cpu"
    assert report["timing"] is None
    assert report["full_model_correctness"] == "not tested"
    assert len(report["kernel_sha256"]) == 3
    assert report["config"]["data"]["batch"] == 2

def test_selected_reference_per_head_duplicates_and_inactive_sentinels():
    from perfkit.gsa_audit import selected_attention_reference
    torch.manual_seed(1234)
    tensors = [torch.randn(1, 3, 2, 2, dtype=torch.float64, requires_grad=True)
               for _ in range(3)]
    ids = torch.tensor([[[[0, 0, -1], [0, 1, -1], [2, 1, 1]],
                         [[0, 0, -1], [1, 1, -1], [0, 2, 2]]]])
    keep = ids >= 0
    actual = selected_attention_reference(*tensors, ids, keep, .7)
    q, k, v = tensors
    batches = []
    for b in range(1):
        rows = []
        for t in range(3):
            heads = []
            for h in range(2):
                selected = ids[b, h, t][keep[b, h, t]]
                scores = (k[b, selected, h] * q[b, t, h]).sum(-1) * .7
                heads.append((scores.softmax(0)[:, None] * v[b, selected, h]).sum(0))
            rows.append(torch.stack(heads))
        batches.append(torch.stack(rows))
    expected = torch.stack(batches)
    torch.testing.assert_close(actual, expected, rtol=1e-12, atol=1e-12)
    upstream = torch.randn_like(actual)
    a_grads = torch.autograd.grad(actual, tensors, upstream, retain_graph=True)
    b_grads = torch.autograd.grad(expected, tensors, upstream)
    for a, b in zip(a_grads, b_grads):
        torch.testing.assert_close(a, b, rtol=1e-12, atol=1e-12)


def test_selection_summary_counts_real_edges_and_duplicates():
    from perfkit.gsa_audit import selection_summary
    ids = torch.tensor([[[[0, 0], [0, 1], [0, 2], [3, 0]]]])
    keep = torch.tensor([[[[1, 0], [1, 1], [1, 1], [1, 0]]]], dtype=torch.bool)
    result = selection_summary(ids, keep, torch.tensor([[1, 1, 2, 0]]))
    assert result["cross_document_edges"] == 1
    assert result["future_edges"] == result["empty_rows"] == 0
    assert result["real_query_to_padding_edges"] == 0
    assert result["duplicate_active_slots"] == 0
    keep[0, 0, 0, 1] = True
    assert selection_summary(ids, keep, torch.tensor([[1, 1, 2, 0]]))["duplicate_active_slots"] == 1


@pytest.mark.parametrize("kind", ["empty", "bounds", "shape"])
def test_selected_reference_rejects_bad_selections(kind):
    from perfkit.gsa_audit import selected_attention_reference
    q = torch.zeros(1, 2, 1, 2)
    indices = torch.zeros(1, 1, 2, 1, dtype=torch.int64)
    mask = torch.ones_like(indices, dtype=torch.bool)
    if kind == "empty":
        mask.zero_()
    elif kind == "bounds":
        indices.fill_(2)
    else:
        indices = indices[:, :, :1]
    with pytest.raises(ValueError):
        selected_attention_reference(q, q, q, indices, mask, .5)


def _cuda_unavailable(reason):
    import os
    if os.environ.get("G6_REQUIRE_GSA_CUDA") == "1":
        pytest.fail(reason)
    pytest.skip(reason)


@pytest.fixture(scope="module")
def cuda_v4():
    """Fail closed in explicit server runs; missing optional local deps may skip."""
    import importlib.util
    import inspect as python_inspect
    import sys
    from pathlib import Path
    from models.v4_kas import V4_MODEL_FILE, import_model1b

    if not torch.cuda.is_available():
        _cuda_unavailable("GSA runtime checks require CUDA; CPU checks are separate")
    root = default_root().expanduser().resolve()
    if not root.exists():
        _cuda_unavailable("pinned V4 checkout absent; set G6_V4_ROOT")
    verified_source(root)  # A wrong/dirty checkout is an error, never a skip.
    if importlib.util.find_spec("triton") is None:
        _cuda_unavailable("Triton is required by the real V4 GSA")
    try:
        model_class, _, provenance = import_model1b(root)
    except ModuleNotFoundError as exc:
        _cuda_unavailable(f"V4 import dependency absent: {exc.name}")
    owner = sys.modules[model_class.__module__]
    assert Path(owner.__file__).resolve() == (root / V4_MODEL_FILE).resolve()
    if not owner.HAS_TRITON or not owner.HAS_FUSED_INDEXER or owner.triton_sparse_attention is None:
        _cuda_unavailable("V4 did not load its Triton indexer/sparse attention")
    for kernel in (owner.triton_sparse_attention, owner.fused_indexer_topk):
        assert Path(python_inspect.getfile(kernel)).resolve().is_relative_to(root), (
            "V4 loaded a kernel outside the verified checkout")
    for name in ("_EXP_GSA_QK_NORM", "_EXP_ZERO_INIT"):
        assert not getattr(owner, name), f"clear {name} overrides for baseline audit"
    return owner, provenance


def _gsa_fixture(owner, dtype, length, hidden=128):
    if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
        _cuda_unavailable("BF16 unsupported on this device")
    torch.manual_seed(1234)
    torch.cuda.manual_seed_all(1234)
    # k settings match Sunil's V4 defaults; only component dimensions are reduced.
    module = owner.GatedSparseAttention(
        hidden_size=hidden, num_heads=4, max_seq_len=max(256, length),
        k_base=128, k_min=32, k_max=256, require_fused_kernel=True,
    ).to(device="cuda", dtype=dtype).train()
    x = torch.randn(1, length, hidden, device="cuda", dtype=dtype, requires_grad=True)
    return module, x


def _record_runtime(record_property, provenance, **details):
    import triton
    details.update(v4=provenance, torch=torch.__version__, triton=triton.__version__,
                   gpu=torch.cuda.get_device_name(), capability=torch.cuda.get_device_capability())
    record_property("gsa_audit", json.dumps(details))


def _assert_relative(actual, expected, tolerance, label):
    from framework import rel_err
    # A one-key softmax has exactly zero Q/K derivatives. Relative error is
    # undefined there; retain an explicit absolute roundoff bound instead.
    if torch.count_nonzero(expected) == 0:
        assert actual.shape == expected.shape
        assert torch.isfinite(actual).all()
        absolute = float(actual.detach().double().abs().max())
        absolute_limit = 1e-7 if actual.dtype == torch.float32 else 1e-4
        assert absolute <= absolute_limit, (
            f"{label}: zero-reference max absolute error {absolute:.6g} > {absolute_limit}")
        return absolute
    error = rel_err(actual, expected)
    assert error <= tolerance, f"{label}: relative error {error:.6g} > {tolerance}"
    return error


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["fp32", "bf16"])
@pytest.mark.parametrize("length,hidden,mask_kind", [
    (1, 128, "none"), (37, 128, "bool"), (129, 128, "additive"),
    (65, 1024, "bool"), (37, 128, "token_padding"),
], ids=["single", "uneven", "multi_tile_padding", "baseline_head_width", "token_padding"])
def test_cuda_actual_gsa_sparse_outputs_and_gradients(
        cuda_v4, dtype, length, hidden, mask_kind, record_property):
    import copy
    from perfkit.gsa_audit import capture_gsa, selected_attention_reference, selection_summary

    owner, provenance = cuda_v4
    module, x = _gsa_fixture(owner, dtype, length, hidden)
    reference_module = copy.deepcopy(module)
    docs = torch.ones(1, length, device="cuda", dtype=torch.int32)
    if length > 1:
        docs[:, length // 2:] = 2
    if mask_kind in ("additive", "token_padding"):
        docs[:, -3:] = 0
    desired = document_causal_mask(docs)[:, None]
    attention_mask = None if mask_kind == "none" else desired
    if mask_kind == "additive":
        attention_mask = torch.zeros_like(desired, dtype=torch.float32).masked_fill(~desired, -torch.inf)
    if mask_kind == "token_padding":
        attention_mask = docs > 0
    output, call = capture_gsa(module, x, attention_mask)
    if mask_kind == "token_padding":
        assert torch.count_nonzero(output[:, -3:]) == 0
    summary = selection_summary(call["indices"], call["mask"], docs)
    assert summary["future_edges"] == summary["empty_rows"] == 0
    if length > 1:
        assert summary["cross_document_edges"] > 0, "pinned baseline behavior changed: re-audit"
    assert summary["active_sink_slots"] > 0
    assert summary["real_query_to_padding_edges"] == 0

    # Isolate the real sparse kernel from projection, RoPE and gating behavior.
    expected_sparse = selected_attention_reference(
        call["q"], call["k"], call["v"], call["indices"], call["mask"], call["scale"])
    cotangent = torch.randn_like(call["output"])
    fast_grads = torch.autograd.grad(call["output"], (call["q"], call["k"], call["v"]),
                                     cotangent, retain_graph=True)
    ref_grads = torch.autograd.grad(expected_sparse, (call["q"], call["k"], call["v"]),
                                    cotangent.double(), retain_graph=True)
    out_tol, grad_tol = (1e-5, 5e-5) if dtype == torch.float32 else (1e-2, 3e-2)
    errors = {"sparse.output": _assert_relative(call["output"], expected_sparse, out_tol, "sparse output")}
    for name, actual, expected in zip(("dq", "dk", "dv"), fast_grads, ref_grads):
        errors[name] = _assert_relative(actual, expected, grad_tol, name)

    # Full GSA comparison shares V4 surrounding ops but replaces sparse attention
    # by its FP64 definition. Selection must be identical in both arms.
    rx = x.detach().clone().requires_grad_()
    reference_output, reference_call = capture_gsa(
        reference_module, rx, attention_mask, reference=True)
    assert torch.equal(call["indices"], reference_call["indices"])
    assert torch.equal(call["mask"], reference_call["mask"])
    errors["gsa.output"] = _assert_relative(output, reference_output, out_tol, "GSA output")
    upstream = torch.randn_like(output)
    actual_parameters = dict(module.named_parameters())
    reference_parameters = dict(reference_module.named_parameters())
    actual_gradients = torch.autograd.grad(
        output, [x, *actual_parameters.values()], upstream, allow_unused=True)
    reference_gradients = torch.autograd.grad(
        reference_output, [rx, *reference_parameters.values()], upstream, allow_unused=True)
    for name, actual, expected in zip(["input", *actual_parameters], actual_gradients, reference_gradients):
        indexer_parameter = name == "gate_bias" or name.startswith(("W_Iq.", "W_Ik.", "W_Iw."))
        if indexer_parameter:
            assert actual is None and expected is None, f"indexer gradient policy changed: {name}"
        else:
            assert actual is not None and expected is not None, f"missing GSA gradient: {name}"
            errors[name] = _assert_relative(actual, expected, grad_tol, name)
    if dtype == torch.float32:
        with pytest.raises(AssertionError):
            _assert_relative(call["output"] * 1.01, expected_sparse, out_tol, "1.01 negative control")
    _record_runtime(record_property, provenance, dtype=str(dtype), length=length, hidden=hidden,
                    mask_kind=mask_kind, selection=summary, errors=errors,
                    scope="sparse kernel and GSA boundary comparison; document isolation is NOT fixed")


@pytest.mark.parametrize("seed", [1234, 4321])
def test_cuda_baseline_cross_document_influence_is_observable(cuda_v4, seed, record_property):
    from perfkit.gsa_audit import capture_gsa, selection_summary
    owner, provenance = cuda_v4
    module, x = _gsa_fixture(owner, torch.bfloat16, 37)
    torch.manual_seed(seed)
    with torch.no_grad():
        x.copy_(torch.randn_like(x))
    docs = torch.tensor([[1] * 18 + [2] * 16 + [0] * 3], device="cuda", dtype=torch.int32)
    mask = document_causal_mask(docs)[:, None]
    output, call = capture_gsa(module, x, mask)
    summary = selection_summary(call["indices"], call["mask"], docs)
    assert summary["cross_document_edges"] > 0
    assert summary["future_edges"] == 0
    source_grad = torch.autograd.grad(output[:, 18:34].float().sum(), x)[0][:, :18]
    assert torch.isfinite(source_grad).all()
    assert float(source_grad.float().abs().max()) > 0, "baseline leakage witness no longer reproduces"
    changed = x.detach().clone()
    changed[:, :18] += .5
    changed_output, _ = capture_gsa(module, changed, mask)
    delta = (changed_output[:, 18:34].float() - output[:, 18:34].float()).abs().max()
    assert float(delta) > 0
    # Positive causality control: changing future padding must not affect real tokens.
    future = x.detach().clone()
    future[:, 34:] += 2
    future_output, _ = capture_gsa(module, future, mask)
    torch.testing.assert_close(future_output[:, :34], output[:, :34], rtol=0, atol=0)
    _record_runtime(record_property, provenance, seed=seed, selection=summary,
                    cross_document_input_gradient_max=float(source_grad.float().abs().max()),
                    changed_document_output_delta_max=float(delta),
                    scope="known baseline leakage characterization, NOT isolation acceptance")

@pytest.mark.parametrize("kernel_raises", [False, True])
def test_capture_restores_boundary_even_on_failure(monkeypatch, kernel_raises):
    import sys
    from perfkit.gsa_audit import capture_gsa
    owner = sys.modules[__name__]

    def original(q, k, v, indices, mask, scale, **kwargs):
        if kernel_raises:
            raise RuntimeError("intentional kernel failure")
        return v * 2

    monkeypatch.setattr(owner, "triton_sparse_attention", original, raising=False)

    class Component(torch.nn.Module):
        def forward(self, x, attention_mask=None):
            ids = torch.arange(x.shape[1]).view(1, 1, -1, 1)
            mask = torch.ones_like(ids, dtype=torch.bool)
            return owner.triton_sparse_attention(x, x, x, ids, mask, .5)

    x = torch.randn(1, 3, 1, 2)
    if kernel_raises:
        with pytest.raises(RuntimeError, match="intentional kernel failure"):
            capture_gsa(Component(), x, None)
    else:
        output, call = capture_gsa(Component(), x, None)
        torch.testing.assert_close(output, x * 2, rtol=0, atol=0)
        assert call["q"] is x
    assert owner.triton_sparse_attention is original
    # Reference arm bypasses this fake kernel, even if it would raise.
    reference, _ = capture_gsa(Component(), x, None, reference=True)
    torch.testing.assert_close(reference, x, rtol=0, atol=0)
    assert owner.triton_sparse_attention is original


@pytest.mark.parametrize("strict", [False, True])
def test_runtime_requirement_policy(monkeypatch, strict):
    monkeypatch.setenv("G6_REQUIRE_GSA_CUDA", "1" if strict else "0")
    expected = pytest.fail.Exception if strict else pytest.skip.Exception
    with pytest.raises(expected, match="intentional unavailable requirement"):
        _cuda_unavailable("intentional unavailable requirement")

def test_zero_reference_gradient_has_explicit_absolute_roundoff_bound():
    zeros = torch.zeros(3)
    assert _assert_relative(zeros + 1e-9, zeros, 5e-5, "roundoff") < 1e-7
    with pytest.raises(AssertionError, match="zero-reference"):
        _assert_relative(zeros + 1e-4, zeros, 5e-5, "wrong gradient")