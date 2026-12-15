"""Screen stock-compatible BF16 forward and fixed-order BF16 against #1799."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from bench_deterministic_reduction import FixedReduction, digest
from bench_input_packing import pack, reduce
from diagnose_reduction_bf16 import compare
from embedding_head import KASCodec, KASInput

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def ordered_forward(W, I, O, S, Y, D: tl.constexpr, C: tl.constexpr,
                        FMA: tl.constexpr):
        bag = tl.program_id(0)
        col = tl.program_id(1) * C + tl.arange(0, C)
        start = tl.load(O + bag).to(tl.int32)
        end = tl.load(O + bag + 1).to(tl.int32)
        total = tl.full((C,), 0, tl.float32)
        for ix in range(start, end):
            row = tl.load(I + ix).to(tl.int32)
            scale = tl.load(S + ix)
            value = tl.load(W + row * D + col, col < D, 0)
            if FMA:
                total = tl.fma(scale, value, total)
            else:
                total = total + scale * value
        tl.store(Y + bag * D + col, total, col < D)


def stock_backward(grad, indices, offsets, scales, cells):
    """Use PyTorch's SUM-mode backward with the same occurrence-to-bag map."""
    occurrence = torch.arange(indices.numel(), device=indices.device, dtype=indices.dtype)
    bag = torch.searchsorted(offsets[1:].contiguous(), occurrence, right=True)
    sizes = offsets.diff()
    empty = indices.new_empty(0)
    return torch.ops.aten._embedding_bag_dense_backward.default(
        grad.contiguous(), indices, bag, sizes, empty, cells, False, 0, scales, -1
    )


class StockOrderHybrid(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, offsets, scales, fma):
        sizes = (offsets.numel() - 1, weight.shape[1])
        if weight.is_cuda:
            out = weight.new_empty(sizes)
            ordered_forward[(sizes[0], triton.cdiv(sizes[1], 128))](
                weight, indices, offsets, scales, out, sizes[1], 128, fma,
                num_warps=4, enable_fp_fusion=False,
            )
        else:
            out = reduce(weight, (indices, offsets, scales))
        ctx.save_for_backward(indices, offsets, scales)
        ctx.cells = weight.shape[0]
        return out

    @staticmethod
    def backward(ctx, gradient):
        return stock_backward(gradient, *ctx.saved_tensors, ctx.cells), None, None, None, None


def bit_equal(a, b):
    assert a.dtype == b.dtype
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def setup(device, mode, smoke):
    width, slots, vocab = (64, 64, 8192) if smoke else (4096, 8192, 1288064)
    torch.manual_seed(1234)
    rows = torch.randint(256, (vocab, 32), dtype=torch.uint8)
    lengths = (torch.rand(vocab).square() * 32).long() + 1
    codec = KASCodec.onehot8192().to(device)
    model = KASInput(rows, lengths, width, codec, layout="d_width").to(device, dtype=torch.bfloat16)
    assert model._bag_identity_codec()
    ids = torch.randint(vocab, (1, slots), device=device)
    counts = None
    if mode == "bags16":
        ids = ids.reshape(1, -1, 16)
        counts = torch.full(ids.shape[:-1], 16, dtype=torch.long, device=device)
        counts[0, 0], counts[0, 1], counts[0, -1] = 0, 1, 7
        ids = ids.masked_fill(torch.arange(16, device=device) >= counts[..., None], -100)
    return model, ids, counts, width, slots, vocab


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--input", choices=["forward", "bags16"], required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--time-strict", choices=["stock_order_fma", "stock_order_mul_add"])
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.device == "cpu":
        if not args.smoke or args.time_strict:
            parser.error("CPU runs are smoke controls only")
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    if args.smoke and args.time_strict:
        parser.error("use the target shape for timing")
    model, ids, counts, width, slots, vocab = setup(args.device, args.input, args.smoke)
    entries = 32 if counts is None else 512

    def stock():
        out = model(ids) if counts is None else model.forward_bags(ids, counts)
        return out.reshape(-1, width)

    def packed_path(name, weight, inputs):
        if name == "fixed_order":
            return FixedReduction.apply(weight, *inputs, entries)
        return StockOrderHybrid.apply(weight, *inputs, name == "stock_order_fma")

    def module_path(name):
        weight, _, pos_major = model._lookup()
        assert not pos_major and weight.is_contiguous() and weight.dtype == torch.float32
        inputs = pack(model, ids, counts, weight.dtype, False)
        return packed_path(name, weight, inputs).bfloat16()

    with torch.no_grad():
        upstream = torch.randn_like(stock())
    stock_y = stock()
    stock_g, = torch.autograd.grad(stock_y, model.input_weight, upstream)
    stock_y, stock_g = stock_y.detach(), stock_g.detach()
    inputs = pack(model, ids, counts, torch.float32, False)
    weight = model.input_weight.detach().float().requires_grad_()
    grad = upstream.float()
    stock_pre_y = reduce(weight, inputs)
    stock_pre_g, = torch.autograd.grad(stock_pre_y, weight, grad)
    stock_pre_y = stock_pre_y.detach()
    for actual, pre in ((stock_y, stock_pre_y), (stock_g, stock_pre_g)):
        assert bit_equal(actual, pre.bfloat16()), "stock reconstruction differs from native BF16"

    oracle = None
    if args.smoke:
        w64 = weight.detach().cpu().double().requires_grad_()
        i, o, s = (x.cpu() for x in inputs)
        oracle_y = reduce(w64, (i, o, s.double()))
        oracle_g, = torch.autograd.grad(oracle_y, w64, grad.cpu().double())
        oracle = oracle_y.detach(), oracle_g.detach()

    file_names = ("embedding_head.py", "bench_input_packing.py", "bench_deterministic_reduction.py",
                  "diagnose_reduction_bf16.py", Path(__file__).name)
    result = {
        "input": args.input, "width": width, "slots": slots, "vocab": vocab, "seed": 1234,
        "torch": torch.__version__, "hardware": "a GPU" if args.device == "cuda" else "CPU",
        "reference_head": "f91fe9f9", "synthetic": True, "stock_control_bit_equal": True,
        "stock_sha256": {"output": digest(stock_y), "gradient": digest(stock_g)},
        "source_sha256": {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                          for n in file_names},
        "arms": {},
    }
    for name in ("stock_order_fma", "stock_order_mul_add", "fixed_order"):
        if args.device == "cpu" and name != "stock_order_fma":
            continue
        out = packed_path(name, weight, inputs)
        got_grad, = torch.autograd.grad(out, weight, grad)
        rounded_y, rounded_g = out.detach().bfloat16(), got_grad.bfloat16()
        arm = {}
        for key, got, native, pre, ref in (
            ("output", rounded_y, stock_y, out.detach(), stock_pre_y),
            ("gradient", rounded_g, stock_g, got_grad, stock_pre_g),
        ):
            arm[key] = {
                "bit_equal_to_stock": bit_equal(got, native),
                "sha256": digest(got),
                "before_cast": compare(pre, ref, key),
                "after_cast": compare(got, native, key),
            }
        if oracle is not None:
            for key, actual, ref, exact in (
                ("output", out.detach(), stock_pre_y, oracle[0]),
                ("gradient", got_grad, stock_pre_g, oracle[1]),
            ):
                def error(x):
                    diff = x.cpu().double() - exact
                    return {"max_abs": diff.abs().max().item(), "rmse": diff.square().mean().sqrt().item()}
                arm[key]["fp64_oracle"] = {
                    "candidate_fp32": error(actual), "stock_fp32": error(ref),
                    "candidate_after_cast": error(actual.bfloat16()), "stock_after_cast": error(ref.bfloat16()),
                }
        result["arms"][name] = arm
        del out, got_grad, rounded_y, rounded_g
    if args.device == "cpu":
        assert all(row["bit_equal_to_stock"] for row in result["arms"]["stock_order_fma"].values())

    if args.time_strict and all(x["bit_equal_to_stock"] for x in result["arms"][args.time_strict].values()):
        del stock_y, stock_g, stock_pre_y, stock_pre_g, inputs, weight, grad, got, native, pre, ref
        funcs = {"stock": stock, "hybrid": lambda: module_path(args.time_strict)}
        for region in ("forward", "forward_backward"):
            times = {name: [] for name in funcs}
            for rep in range(25):
                order = list(funcs) if rep % 2 == 0 else list(reversed(funcs))
                for name in order:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if region == "forward":
                        with torch.no_grad():
                            funcs[name]()
                    else:
                        torch.autograd.grad(funcs[name](), model.input_weight, upstream)
                    torch.cuda.synchronize()
                    if rep >= 5:
                        times[name].append((time.perf_counter() - start) * 1000)
            result[region + "_median_ms"] = {name: statistics.median(t) for name, t in times.items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.device, args.input, "strict", {n: all(v["bit_equal_to_stock"] for v in a.values())
          for n, a in result["arms"].items()}, flush=True)


if __name__ == "__main__":
    main()
