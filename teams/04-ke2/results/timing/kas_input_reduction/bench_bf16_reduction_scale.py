"""Compare the BF16 FMA hybrid with stock on pinned p1536 byte rows."""
import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import numpy as np
import torch

from bench_bf16_reduction_paths import StockOrderHybrid, bit_equal, digest
from bench_input_packing import pack
from embedding_head import KASCodec, KASInput

TABLE_SHA256 = "e19a6cae8a6e9e5f74c47748f459df4b156bb61b8cec2af485b439c7132a39b0"
TOKENIZER_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
REFERENCE_HEAD = "f91fe9f9d27636e6ca32ef1c56ca7d280daba73d"


def read_table(path):
    if hashlib.sha256(path.read_bytes()).hexdigest() != TABLE_SHA256:
        raise ValueError("p1536 byte table SHA-256 mismatch")
    with np.load(path, allow_pickle=False) as table:
        if str(table["kind"]) != "raw" or str(table["tokenizer_sha256"]) != TOKENIZER_SHA256:
            raise ValueError("expected raw bytes from the frozen p1536 tokenizer")
        rows, lengths = table["bytes"], table["lengths"]
    if (rows.shape != (131072, 32) or rows.dtype != np.uint8 or
            lengths.shape != (131072,) or not ((1 <= lengths) & (lengths <= 32)).all()):
        raise ValueError("invalid byte table dimensions, dtype or lengths")
    return rows, lengths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", choices=["forward", "bags16"], required=True)
    parser.add_argument("--slots", choices=[64, 16384, 32768], type=int, required=True)
    parser.add_argument("--device", choices=["cpu", "cuda"], required=True)
    parser.add_argument("--table", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--time", action="store_true")
    args = parser.parse_args()
    if args.device == "cpu":
        if args.slots != 64 or args.time:
            parser.error("CPU is for the 64-slot correctness smoke")
        torch.set_num_threads(1)
    elif not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    width = 64 if args.slots == 64 else 4096
    torch.manual_seed(1234)
    rows, lengths = read_table(args.table)
    codec = KASCodec.onehot8192().to(args.device)
    model = KASInput(rows, lengths, width, codec, layout="d_width").to(args.device, dtype=torch.bfloat16)
    assert model._bag_identity_codec()
    ids = torch.randint(len(rows), (1, args.slots), device=args.device)
    bag_len = None
    if args.input == "bags16":
        ids = ids.reshape(1, -1, 16)
        bag_len = torch.full(ids.shape[:-1], 16, dtype=torch.long, device=args.device)
        bag_len[0, 0], bag_len[0, 1], bag_len[0, -1] = 0, 1, 7
        ids = ids.masked_fill(torch.arange(16, device=args.device) >= bag_len[..., None], -100)

    def stock():
        value = model(ids) if bag_len is None else model.forward_bags(ids, bag_len)
        return value.reshape(-1, width)

    def hybrid():
        weight, _, pos_major = model._lookup()
        assert not pos_major and weight.is_contiguous() and weight.dtype == torch.float32
        packed = pack(model, ids, bag_len, weight.dtype, False)
        return StockOrderHybrid.apply(weight, *packed, True).bfloat16()

    output_shape = (args.slots if bag_len is None else bag_len.numel(), width)
    upstream = torch.randn(output_shape, device=args.device, dtype=torch.bfloat16)

    def backward(fn):
        out = fn()
        grad, = torch.autograd.grad(out, model.input_weight, upstream)
        return out.detach(), grad

    ref_out, ref_grad = backward(stock)
    got_out, got_grad = backward(hybrid)
    source_names = ("embedding_head.py", "bench_input_packing.py", "bench_deterministic_reduction.py",
                    "diagnose_reduction_bf16.py", "bench_bf16_reduction_paths.py", Path(__file__).name)
    result = {
        "torch": torch.__version__, "hardware": "a GPU" if args.device == "cuda" else "CPU",
        "reference_head": REFERENCE_HEAD, "tokenizer_sha256": TOKENIZER_SHA256,
        "table_sha256": TABLE_SHA256, "vocab": len(rows), "dtype": "bfloat16",
        "input": args.input, "slots": args.slots, "sampled_ids": "uniform from real p1536 byte rows",
        "width": width, "seed": 1234,
        "source_sha256": {n: hashlib.sha256(Path(__file__).with_name(n).read_bytes()).hexdigest()
                          for n in source_names},
        "parity": {
            key: {"bit_equal": bit_equal(ref, got), "stock_sha256": digest(ref), "hybrid_sha256": digest(got)}
            for key, ref, got in (("output", ref_out, got_out), ("gradient", ref_grad, got_grad))
        },
    }
    del ref_out, ref_grad, got_out, got_grad
    if args.time and all(row["bit_equal"] for row in result["parity"].values()):
        funcs = {"stock": stock, "hybrid": hybrid}
        peaks = {}
        for name, fn in funcs.items():
            backward(fn)
            torch.cuda.synchronize()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            backward(fn)
            torch.cuda.synchronize()
            peaks[name] = torch.cuda.max_memory_allocated() - base
        result["forward_backward_peak_extra_allocated_bytes"] = peaks
        for region in ("forward", "forward_backward"):
            samples = {name: [] for name in funcs}
            for run in range(25):
                order = list(funcs) if run % 2 == 0 else list(reversed(funcs))
                for name in order:
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    if region == "forward":
                        with torch.no_grad():
                            funcs[name]()
                    else:
                        backward(funcs[name])
                    torch.cuda.synchronize()
                    if run >= 5:
                        samples[name].append((time.perf_counter() - start) * 1000)
            result[region + "_samples_ms"] = samples
            result[region + "_median_ms"] = {name: statistics.median(v) for name, v in samples.items()}
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print(args.device, args.input, args.slots, {k: v["bit_equal"] for k, v in result["parity"].items()})


if __name__ == "__main__":
    main()
