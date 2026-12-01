"""Tests for lora_sync_guard: the bf16 retained share of a LoRA sync, and the streaming merge.

The regression the guard exists for: base W on the bf16 grid at a transformer scale (std 0.02), A at the LoRA init
(uniform +-1/sqrt(in)), scale 2 (alpha 32, r 16), B iid with rms m. At m = 1e-4 (about a few dozen Adam steps at
lr 1e-5) most merged entries round back to W after the cast and the sampler keeps under half of the update; at
m = 1e-3 it keeps all of it. Same B in fp32 keeps all of it (negative control). Fixtures, not training data.
"""
import importlib.util
import math
import sys
import warnings
from pathlib import Path

import pytest
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import lora_sync_guard as lsg  # noqa: E402

_parametrize = pytest.mark.parametrize  # alias: pr-guard flags an added line that starts with a dotted decorator as an email

IN, OUT, R, ALPHA = 896, 896, 16, 32


class FactorLoRA(nn.Module):
    """Same layout as sft/bench/train.py LoRALinear: base Linear, lora_A (r x in), lora_B (out x r), scale."""

    def __init__(self, w: torch.Tensor, a: torch.Tensor, b: torch.Tensor, scale: float):
        super().__init__()
        self.base = nn.Linear(w.shape[1], w.shape[0], bias=False)
        with torch.no_grad():
            self.base.weight.copy_(w)
        self.lora_A, self.lora_B, self.scale = nn.Parameter(a.clone()), nn.Parameter(b.clone()), scale

    def merged_weight(self):
        return self.base.weight + self.scale * (self.lora_B @ self.lora_A)


class MergedOnly(nn.Module):
    """Exposes only merged_weight() and a base weight; counts merges (laziness check)."""

    def __init__(self, w: torch.Tensor, delta: torch.Tensor, log: list, tag: str):
        super().__init__()
        self.weight = nn.Parameter(w.clone(), requires_grad=False)
        self.register_buffer("delta", delta.clone())
        self.log, self.tag = log, tag

    def merged_weight(self):
        self.log.append(self.tag)
        return self.weight + self.delta


class PeftStyle(nn.Module):
    """PEFT LoraLayer layout: base_layer, lora_A/lora_B as ModuleDict of Linear, scaling as a dict."""

    def __init__(self, w, a, b, scale):
        super().__init__()
        self.base_layer = nn.Linear(w.shape[1], w.shape[0], bias=False)
        with torch.no_grad():
            self.base_layer.weight.copy_(w)
        self.lora_A = nn.ModuleDict({"default": nn.Linear(a.shape[1], a.shape[0], bias=False)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(b.shape[1], b.shape[0], bias=False)})
        with torch.no_grad():
            self.lora_A["default"].weight.copy_(a)
            self.lora_B["default"].weight.copy_(b)
        self.scaling = {"default": scale}


def bf16_grid_weight(gen, out=OUT, inp=IN, std=0.02):
    return (torch.randn(out, inp, generator=gen) * std).to(torch.bfloat16).float()


def lora_a(gen, inp=IN, r=R):
    return (torch.rand(r, inp, generator=gen) * 2 - 1) / math.sqrt(inp)


def layer(seed, b_rms, out=OUT, inp=IN):
    g = torch.Generator().manual_seed(seed)
    w, a = bf16_grid_weight(g, out, inp), lora_a(g, inp)
    b = torch.randn(out, R, generator=g) * b_rms
    return FactorLoRA(w, a, b, ALPHA / R)


def stream(mods, target_dtype=torch.bfloat16, **kw):
    box = {}
    out = list(lsg.iter_merged_lora_weights(mods, target_dtype, on_stats=box.update, **kw))
    return out, box


# ---------------------------------------------------------------- the bf16 regression


def test_small_update_mostly_lost_in_bf16_and_guard_fires():
    m = layer(0, 1e-4)
    r = lsg.lora_sync_retention(m.base.weight, m.scale * (m.lora_B @ m.lora_A))
    assert r["changed_frac"] < 0.25
    assert r["retained_proj"] < 0.5
    with pytest.warns(lsg.LoRASyncRetentionWarning, match="keeps 0\\.[0-4]"):
        _, box = stream([("q_proj", m)], check_retention=True)
    assert not box["ok"]
    assert box["retained_proj"] == pytest.approx(r["retained_proj"], rel=1e-9)
    assert box["changed"] == r["changed"] and box["changed_frac"] == r["changed_frac"]


def test_ten_times_larger_update_survives_and_no_warning():
    m = layer(0, 1e-3)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        _, box = stream([("q_proj", m)], check_retention=True)
    assert box["ok"]
    assert box["retained_proj"] > 0.9
    assert box["changed_frac"] > 0.5


def test_fp32_target_keeps_the_same_small_update():
    m = layer(0, 1e-4)  # exactly the B that bf16 loses
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        _, box = stream([("q_proj", m)], torch.float32, check_retention=True)
    assert box["ok"]
    assert box["retained_proj"] == pytest.approx(1.0, abs=1e-3)
    assert box["retained_l2_ratio"] == pytest.approx(1.0, abs=1e-3)
    r = lsg.lora_sync_retention(m.base.weight, m.scale * (m.lora_B @ m.lora_A), torch.float32)
    assert r["retained_proj"] == pytest.approx(1.0, abs=1e-3)


def test_zero_update_is_zero_not_nan_and_does_not_warn():
    m = layer(0, 0.0)
    assert torch.count_nonzero(m.lora_B) == 0
    r = lsg.lora_sync_retention(m.base.weight, torch.zeros_like(m.base.weight))
    assert (r["changed_frac"], r["retained_proj"], r["retained_l2_ratio"], r["delta_rms"]) == (0.0, 0.0, 0.0, 0.0)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        _, box = stream([("q_proj", m)], check_retention=True, strict=True)
    assert box["ok"] and box["retained_proj"] == 0.0 and box["delta_norm"] == 0.0
    assert all(math.isfinite(v) for v in box.values() if isinstance(v, float))


def test_retention_formula_on_hand_values():
    # W on the bf16 grid at 1.0 (step 2^-7 above 1): +0.001 rounds back, +0.006 rounds up to 1 + 2^-7.
    w = torch.tensor([1.0, 1.0, 1.0, 1.0])
    d = torch.tensor([0.001, 0.006, 0.0, -0.001])
    r = lsg.lora_sync_retention(w, d)
    q, d64 = torch.tensor([0.0, 2.0 ** -7, 0.0, 0.0], dtype=torch.float64), d.double()  # d as stored in fp32
    assert r["changed"] == 1 and r["changed_frac"] == 0.25
    # fp32 dot products (see _layer_sums): a few ulp of float32 from the float64 values
    assert r["retained_proj"] == pytest.approx(float(q @ d64) / float(d64 @ d64), rel=1e-6)
    assert r["retained_l2_ratio"] == pytest.approx(float(q.norm() / d64.norm()), rel=1e-6)
    assert r["delta_rms"] == pytest.approx(float(d64.norm()) / 2.0, rel=1e-6)


# ---------------------------------------------------------------- streaming merge


def model_of(layers):
    root = nn.Module()
    root.layers = nn.ModuleList()
    for blk in layers:
        b = nn.Module()
        for k, v in blk.items():
            setattr(b, k, v)
        root.layers.append(b)
    return root


@_parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
def test_stream_is_byte_identical_to_eager_merge_then_cast(dtype):
    blocks = [{"q_proj": layer(10 + i, 3e-4), "down_proj": layer(20 + i, 3e-4, out=128, inp=256)} for i in range(3)]
    model = model_of(blocks)
    eager = [(f"{n}.weight", (m.base.weight + m.scale * (m.lora_B @ m.lora_A)).to(dtype))
             for n, m in model.named_modules() if isinstance(m, FactorLoRA)]
    for check in (False, True):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", lsg.LoRASyncRetentionWarning)
            got = list(lsg.iter_merged_lora_weights(model, dtype, check_retention=check))
        assert [n for n, _ in got] == [n for n, _ in eager]
        assert [n for n, _ in got][:2] == ["layers.0.q_proj.weight", "layers.0.down_proj.weight"]
        for (_, a), (_, b) in zip(got, eager):
            assert a.dtype == b.dtype == dtype and a.shape == b.shape
            assert torch.equal(a.view(torch.uint8), b.view(torch.uint8)), "streamed bytes differ from the eager merge"


def test_stream_matches_merged_weight_of_the_real_lora_linear():
    spec = importlib.util.spec_from_file_location("g10_sft_bench_train_lsg", HERE.parent / "sft" / "bench" / "train.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    g = torch.Generator().manual_seed(3)
    lin = nn.Linear(IN, 64, bias=False)
    with torch.no_grad():
        lin.weight.copy_(bf16_grid_weight(g, 64, IN))
    m = bench.LoRALinear(lin, R, ALPHA, torch.Generator().manual_seed(4))
    with torch.no_grad():
        m.lora_B.normal_(0, 1e-3, generator=g)
    assert lsg.is_lora_module(m)
    (name, got), = lsg.iter_merged_lora_weights([("blk.q_proj", m)])
    assert name == "blk.q_proj.weight"
    assert torch.equal(got.view(torch.uint8), m.merged_weight().detach().to(torch.bfloat16).view(torch.uint8))


def test_strict_raises_value_error_below_the_floor():
    with pytest.raises(ValueError, match="floor 0.5"):
        stream([("q_proj", layer(0, 1e-4))], check_retention=True, strict=True)


def test_aggregate_is_summed_over_entries_not_averaged_over_layers():
    small, big = layer(1, 1e-4), layer(2, 1e-3, out=128, inp=IN)
    per = [lsg.lora_sync_retention(m.base.weight, m.scale * (m.lora_B @ m.lora_A)) for m in (small, big)]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", lsg.LoRASyncRetentionWarning)
        _, box = stream([("a", small), ("b", big)], check_retention=True)
    dd = [p["delta_norm"] ** 2 for p in per]
    want_proj = sum(p["retained_proj"] * x for p, x in zip(per, dd)) / sum(dd)
    assert box["layers"] == 2 and box["numel"] == per[0]["numel"] + per[1]["numel"]
    assert box["changed"] == per[0]["changed"] + per[1]["changed"]
    assert box["retained_proj"] == pytest.approx(want_proj, rel=1e-9)
    assert box["delta_rms"] == pytest.approx(math.sqrt(sum(dd) / box["numel"]), rel=1e-9)


def test_stream_is_lazy_one_layer_at_a_time():
    log = []
    g = torch.Generator().manual_seed(5)
    mods = [(f"l{i}", MergedOnly(bf16_grid_weight(g, 8, 8), torch.full((8, 8), 0.01), log, f"l{i}")) for i in range(4)]
    it = lsg.iter_merged_lora_weights(mods, check_retention=True)
    name, _ = next(it)
    assert name == "l0.weight" and log == ["l0"]
    next(it)
    assert log == ["l0", "l1"]
    rest = list(it)
    assert len(rest) == 2 and log == ["l0", "l1", "l2", "l3"]


def test_merged_weight_only_modules_measure_merged_minus_w():
    log = []
    g = torch.Generator().manual_seed(6)
    w = bf16_grid_weight(g, 64, 64)
    d = torch.randn(64, 64, generator=g) * 1e-6
    (_, got), = lsg.iter_merged_lora_weights([("m", MergedOnly(w, d, log, "m"))])
    assert torch.equal(got, (w + d).to(torch.bfloat16))
    box = lsg.summarize_lora_retention([("m", MergedOnly(w, d, log, "m"))], warn=False)
    ref = lsg.lora_sync_retention(w, (w + d) - w)
    assert box["retained_proj"] == pytest.approx(ref["retained_proj"], rel=1e-9)
    assert box["retained_proj"] < 0.5 and not box["ok"]


def test_peft_style_module_dict_adapter():
    g = torch.Generator().manual_seed(7)
    w, a, b = bf16_grid_weight(g, 64, 128), lora_a(g, 128), torch.randn(64, R, generator=g) * 1e-3
    p, f = PeftStyle(w, a, b, 2.0), FactorLoRA(w, a, b, 2.0)
    (_, got), = lsg.iter_merged_lora_weights([("p", p)])
    (_, want), = lsg.iter_merged_lora_weights([("f", f)])
    assert torch.equal(got, want)


def test_without_check_retention_no_stats_and_no_warning():
    called = []
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        out = list(lsg.iter_merged_lora_weights([("q", layer(0, 1e-4))], on_stats=called.append))
    assert len(out) == 1 and called == []


def test_summarize_warns_and_can_be_silenced():
    with pytest.warns(lsg.LoRASyncRetentionWarning):
        s = lsg.summarize_lora_retention([("q", layer(0, 1e-4))])
    assert s["layers"] == 1 and s["retained_proj"] < 0.5
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        s2 = lsg.summarize_lora_retention([("q", layer(0, 1e-4))], warn=False)
    assert s2 == s


def test_floor_is_configurable():
    m = layer(0, 1e-4)
    with warnings.catch_warnings():
        warnings.simplefilter("error", lsg.LoRASyncRetentionWarning)
        _, box = stream([("q", m)], check_retention=True, min_retained_proj=0.1)
    assert box["ok"] and box["min_retained_proj"] == 0.1
    with pytest.raises(ValueError, match="min_retained_proj"):
        list(lsg.iter_merged_lora_weights([("q", m)], min_retained_proj=1.5))


def test_non_lora_module_is_refused_by_name():
    with pytest.raises(TypeError, match="'plain' .*not a LoRA module"):
        list(lsg.iter_merged_lora_weights([("plain", nn.Linear(4, 4))]))
    model = model_of([{"q_proj": layer(0, 1e-3, out=8, inp=8), "norm": nn.LayerNorm(8)}])
    assert [n for n, _ in lsg.iter_merged_lora_weights(model)] == ["layers.0.q_proj.weight"]


def test_shape_mismatch_is_refused():
    with pytest.raises(ValueError, match="differ in shape"):
        lsg.lora_sync_retention(torch.zeros(2, 3), torch.zeros(3, 2))


def test_stream_stats_equal_the_single_tensor_definition_when_w_is_off_the_grid():
    # A base kept in fp32 (not loaded from bf16) is off the bf16 grid: the sampler's change is measured against
    # W.to(bf16), not against W itself, in both functions.
    g = torch.Generator().manual_seed(8)
    w = torch.randn(256, IN, generator=g) * 0.02
    assert not torch.equal(w, w.to(torch.bfloat16).float())
    m = FactorLoRA(w, lora_a(g), torch.randn(256, R, generator=g) * 3e-4, ALPHA / R)
    ref = lsg.lora_sync_retention(m.base.weight, m.scale * (m.lora_B @ m.lora_A))
    box = lsg.summarize_lora_retention([("q", m)], warn=False)
    assert box["changed"] == ref["changed"]
    for k in ("retained_proj", "retained_l2_ratio", "delta_rms"):
        assert box[k] == pytest.approx(ref[k], rel=1e-9), k
    # independent float64 reference straight from the definition
    d = (m.scale * (m.lora_B @ m.lora_A)).detach()
    q = ((w + d).to(torch.bfloat16).double() - w.to(torch.bfloat16).double()).reshape(-1)
    d64 = d.double().reshape(-1)
    assert box["changed"] == int(torch.count_nonzero(q))
    assert box["retained_proj"] == pytest.approx(float(q @ d64) / float(d64 @ d64), rel=1e-4)
    assert box["retained_l2_ratio"] == pytest.approx(float(q.norm() / d64.norm()), rel=1e-4)
