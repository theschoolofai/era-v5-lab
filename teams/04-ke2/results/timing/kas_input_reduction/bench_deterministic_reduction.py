"""Screen an atomics-free byte reduction against public lab PR #1799."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch

from bench_input_packing import pack
from embedding_head import KASCodec, KASInput

if torch.cuda.is_available():
    import triton
    import triton.language as tl

    @triton.jit
    def forward_kernel(W, IND, OFF, S, OUT, D: tl.constexpr, E: tl.constexpr, C: tl.constexpr):
        bag = tl.program_id(0)
        d = tl.program_id(1) * C + tl.arange(0, C)
        e = tl.load(OFF + bag) + tl.arange(0, E)
        valid = e < tl.load(OFF + bag + 1)
        row = tl.load(IND + e, valid, 0).to(tl.int32)
        s = tl.load(S + e, valid, 0)
        w = tl.load(W + row[:, None] * D + d[None, :],
                    valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
        out = tl.sum(w * s[:, None], 0)
        tl.store(OUT + bag * D + d, out, d < D)

    @triton.jit
    def backward_kernel(G, ORDER, CELL_OFF, BAGS, S, GW, D: tl.constexpr,
                        E: tl.constexpr, C: tl.constexpr):
        cell = tl.program_id(0)
        d = tl.program_id(1) * C + tl.arange(0, C)
        begin = tl.load(CELL_OFF + cell).to(tl.int32)
        end = tl.load(CELL_OFF + cell + 1).to(tl.int32)
        accumulated = tl.full((E, C), 0, tl.float32)
        for start in range(begin, end, E):
            e = start + tl.arange(0, E)
            valid = e < end
            ix = tl.load(ORDER + e, valid, 0)
            bag = tl.load(BAGS + ix, valid, 0).to(tl.int32)
            scale = tl.load(S + ix, valid, 0)
            grad = tl.load(G + bag[:, None] * D + d[None, :],
                           valid[:, None] & (d[None, :] < D), 0).to(tl.float32)
            accumulated = accumulated + grad * scale[:, None]
        result = tl.sum(accumulated, 0)
        tl.store(GW + cell * D + d, result, d < D)


def groups(indices, offsets, num_cells):
    """Stable occurrence order inside each cell and the bag for every occurrence."""
    keys, order = torch.sort(indices, stable=True)
    queries = torch.arange(num_cells + 1, device=indices.device)
    cell_offsets = torch.searchsorted(keys, queries)
    occurrences = torch.arange(indices.numel(), device=indices.device)
    bags = torch.searchsorted(offsets[1:].contiguous(), occurrences, right=True)
    return order, cell_offsets, bags


class FixedReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, indices, offsets, scales, entries):
        n, width = offsets.numel() - 1, weight.shape[1]
        out = weight.new_empty((n, width))
        forward_kernel[(n, triton.cdiv(width, 64))](
            weight, indices, offsets, scales, out, width, entries, 64,
            num_warps=4, enable_fp_fusion=False,
        )
        ctx.save_for_backward(indices, offsets, scales)
        ctx.shape = weight.shape
        return out

    @staticmethod
    def backward(ctx, grad):
        indices, offsets, scales = ctx.saved_tensors
        cells, width = ctx.shape
        order, cell_offsets, bags = groups(indices, offsets, cells)
        grad_weight = grad.new_empty(ctx.shape)
        backward_kernel[(cells, triton.cdiv(width, 128))](
            grad.contiguous(), order, cell_offsets, bags, scales, grad_weight,
            width, 16, 128, num_warps=4, enable_fp_fusion=False,
        )
        return grad_weight, None, None, None, None


def cpu_check():
    # Empty bags at both ends and two repeated cells across the interior bags.
    indices = torch.tensor([2, 0, 2, 0])
    offsets = torch.tensor([0, 0, 3, 4, 4])
    order, cell_offsets, bags = groups(indices, offsets, 4)
    assert order.tolist() == [1, 3, 0, 2]
    assert cell_offsets.tolist() == [0, 2, 2, 4, 4]
    assert bags.tolist() == [1, 1, 1, 2]
    print("CPU grouping check passed")


def digest(tensor):
    return hashlib.sha256(tensor.detach().contiguous().view(torch.uint8).cpu().numpy().tobytes()).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["cpu", "fingerprint", "bench"], required=True)
    p.add_argument("--dtype", choices=["float32", "bfloat16"])
    p.add_argument("--input", choices=["forward", "bags16"])
    p.add_argument("--output", type=Path)
    p.add_argument("--smoke", action="store_true")
    a = p.parse_args()
    if a.mode == "cpu":
        cpu_check()
        return
    if not (a.dtype and a.input and a.output) or not torch.cuda.is_available():
        p.error("CUDA runs require a GPU, --dtype, --input and --output")
    width, slots, vocab = (64, 64, 8192) if a.smoke else (4096, 8192, 1288064)
    torch.manual_seed(1234)
    dtype = getattr(torch, a.dtype)
    rows = torch.randint(256, (vocab, 32), dtype=torch.uint8)
    lengths = (torch.rand(vocab).square() * 32).long() + 1
    codec = KASCodec.onehot8192().to("cuda")
    model = KASInput(rows, lengths, width, codec, layout="d_width").to("cuda", dtype=dtype)
    assert model._bag_identity_codec()
    ids = torch.randint(vocab, (1, slots), device="cuda")
    bag_len = None
    if a.input == "bags16":
        ids = ids.reshape(1, -1, 16)
        bag_len = torch.full(ids.shape[:-1], 16, device="cuda", dtype=torch.long)
        bag_len[0, 0], bag_len[0, 1], bag_len[0, -1] = 0, 1, 7
        ids = ids.masked_fill(torch.arange(16, device="cuda") >= bag_len[..., None], -100)

    def reference():
        out = model(ids) if bag_len is None else model.forward_bags(ids, bag_len)
        return out.reshape(-1, width)

    def candidate():
        w, _, pos_major = model._lookup()
        assert not pos_major and w.is_contiguous() and w.dtype == torch.float32
        index, offsets, scales = pack(model, ids, bag_len, w.dtype, False)
        return FixedReduction.apply(w, index, offsets, scales, 32 if bag_len is None else 512).to(dtype)

    with torch.no_grad():
        upstream = torch.randn_like(reference())

    def step(fn):
        out = fn()
        grad, = torch.autograd.grad(out, model.input_weight, upstream)
        return out, grad

    got_out, got_grad = step(candidate)
    ref_out, ref_grad = step(reference)
    tolerances = {"output": {"rtol": 2e-5, "atol": 2e-6}, "gradient": {"rtol": 2e-4, "atol": 2e-5}}
    result = {"input": a.input, "dtype": a.dtype, "synthetic": True, "seed": 1234,
              "width": width, "slots": slots, "vocab": vocab, "torch": torch.__version__,
              "hardware": "a GPU", "public_pr": 1799, "reference_head": "f91fe9f9",
              "tolerances": tolerances,
              "source_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                for name in ("embedding_head.py", "bench_input_packing.py",
                                             "bench_deterministic_reduction.py")},
              "parity": {}}
    for name, got, ref in (("output", got_out, ref_out), ("gradient", got_grad, ref_grad)):
        got32, ref32 = got.float(), ref.float()
        result["parity"][name] = {"passed": bool(torch.allclose(got32, ref32, **tolerances[name])),
                                  "bit_equal": bool(torch.equal(got, ref)),
                                  "max_abs_error": (got32 - ref32).abs().max().item(),
                                  "sha256": digest(got)}
    del got_out, got_grad, ref_out, ref_grad, got, ref, got32, ref32
    result["parity_pass"] = all(v["passed"] for v in result["parity"].values())
    if a.mode == "bench" and result["parity_pass"]:
        arm_steps = {"reference": lambda: step(reference), "candidate": lambda: step(candidate)}
        times = {name: [] for name in arm_steps}
        peaks = {}
        for name, fn in arm_steps.items():
            for _ in range(5):
                fn()
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            fn()
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() - base
        for i in range(20):
            order = list(arm_steps) if i % 2 == 0 else list(reversed(arm_steps))
            for name in order:
                start = time.perf_counter()
                arm_steps[name]()
                torch.cuda.synchronize()
                times[name].append((time.perf_counter() - start) * 1000)
        result["median_forward_backward_ms"] = {k: statistics.median(v) for k, v in times.items()}
        forward_times = {"reference": [], "candidate": []}
        forward_arms = {"reference": reference, "candidate": candidate}
        with torch.no_grad():
            for i in range(25):
                arm_order = list(forward_arms) if i % 2 == 0 else list(reversed(forward_arms))
                for name in arm_order:
                    start = time.perf_counter()
                    forward_arms[name]()
                    torch.cuda.synchronize()
                    if i >= 5:
                        forward_times[name].append((time.perf_counter() - start) * 1000)
        result["median_forward_ms"] = {k: statistics.median(v) for k, v in forward_times.items()}
        result["peak_extra_allocated_bytes"] = peaks
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print(a.input, a.dtype, a.mode, "parity", result["parity_pass"], flush=True)


if __name__ == "__main__":
    main()
