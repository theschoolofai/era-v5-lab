"""Locate BF16 mismatches on the #1799 input path before and after casting."""
import argparse
import hashlib
import json
from pathlib import Path

import torch

from bench_deterministic_reduction import FixedReduction
from bench_input_packing import pack, reduce
from embedding_head import KASCodec, KASInput


TOLERANCES = {
    "output": {"rtol": 2e-5, "atol": 2e-6},
    "gradient": {"rtol": 2e-4, "atol": 2e-5},
}


def compare(actual, expected, name):
    """Summarize elementwise differences and BF16 spacing when both sides are BF16."""
    a, b = actual.float(), expected.float()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    delta = (a - b).abs()
    unequal = a != b
    result = {
        "elements": a.numel(),
        "unequal": int(unequal.count_nonzero()),
        "outside_original_tolerance": int((~torch.isclose(a, b, **TOLERANCES[name])).count_nonzero()),
        "max_abs": delta.max().item(),
        "rmse": delta.square().mean().sqrt().item(),
    }
    if actual.dtype == expected.dtype == torch.bfloat16:
        result["bit_equal"] = torch.equal(actual.contiguous().view(torch.int16),
                                          expected.contiguous().view(torch.int16))

        def ordered_bits(tensor):
            signed = tensor.contiguous().view(torch.int16).to(torch.int32)
            return torch.where(signed < 0, -32768 - signed, signed)

        ulps = (ordered_bits(actual) - ordered_bits(expected)).abs()
        result["bf16_ulp"] = {
            "differ_by_one": int((ulps == 1).count_nonzero()),
            "differ_by_more_than_one": int((ulps > 1).count_nonzero()),
            "sign_changes_excluding_zero": int(((a < 0) & (b > 0) | (a > 0) & (b < 0)).count_nonzero()),
            "max": int(ulps.max()),
        }
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--input", choices=["forward", "bags16"], required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.device == "cpu" and not args.smoke:
        p.error("CPU mode uses the stock operation as a control and requires --smoke")
    if args.device == "cuda" and not torch.cuda.is_available():
        p.error("CUDA unavailable")
    if args.device == "cpu":
        torch.set_num_threads(1)
    width, slots, vocab = (64, 64, 8192) if args.smoke else (4096, 8192, 1288064)
    torch.manual_seed(1234)
    rows = torch.randint(256, (vocab, 32), dtype=torch.uint8)
    lengths = (torch.rand(vocab).square() * 32).long() + 1
    codec = KASCodec.onehot8192().to(args.device)
    model = KASInput(rows, lengths, width, codec, layout="d_width").to(args.device, dtype=torch.bfloat16)
    assert model._bag_identity_codec()
    ids = torch.randint(vocab, (1, slots), device=args.device)
    bag_len = None
    if args.input == "bags16":
        ids = ids.reshape(1, -1, 16)
        bag_len = torch.full(ids.shape[:-1], 16, device=args.device, dtype=torch.long)
        bag_len[0, 0], bag_len[0, 1], bag_len[0, -1] = 0, 1, 7
        ids = ids.masked_fill(torch.arange(16, device=args.device) >= bag_len[..., None], -100)
    native_out = model(ids) if bag_len is None else model.forward_bags(ids, bag_len)
    native_out = native_out.reshape(-1, width)
    upstream = torch.randn_like(native_out)
    native_grad, = torch.autograd.grad(native_out, model.input_weight, upstream)
    inputs = pack(model, ids, bag_len, torch.float32, False)
    fp32_weight = model.input_weight.detach().float().requires_grad_()
    fp32_upstream = upstream.float()
    stock_out = reduce(fp32_weight, inputs)
    stock_grad, = torch.autograd.grad(stock_out, fp32_weight, fp32_upstream)
    if args.device == "cuda":
        candidate_out = FixedReduction.apply(fp32_weight, *inputs, 32 if bag_len is None else 512)
        candidate_grad, = torch.autograd.grad(candidate_out, fp32_weight, fp32_upstream)
    else:
        candidate_out, candidate_grad = stock_out, stock_grad

    result = dict(input=args.input, width=width, slots=slots, vocab=vocab, seed=1234, synthetic=True,
                  hardware="a GPU" if args.device == "cuda" else "CPU", torch=torch.__version__,
                  candidate="Triton" if args.device == "cuda" else "stock CPU control",
                  public_pr=1799, reference_head="f91fe9f9", tolerances=TOLERANCES,
                  source_sha256={name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("embedding_head.py", "bench_input_packing.py",
                                              "bench_deterministic_reduction.py", Path(__file__).name)},
                  metrics={})
    with torch.no_grad():
        for name, native, stock, candidate in (("output", native_out, stock_out, candidate_out),
                                               ("gradient", native_grad, stock_grad, candidate_grad)):
            rounded_stock = stock.bfloat16()
            rounded_candidate = candidate.bfloat16()
            record = {
                "native_vs_stock_after_cast": compare(native, rounded_stock, name),
                "candidate_vs_stock_before_cast": compare(candidate, stock, name),
                "candidate_vs_native_after_cast": compare(rounded_candidate, native, name),
                "stock_rounding_vs_stock_fp32": compare(rounded_stock, stock, name),
                "candidate_after_cast_vs_stock_fp32": compare(rounded_candidate, stock, name),
            }
            result["metrics"][name] = record
            print(name, json.dumps(record), flush=True)
    result["native_control_bit_equal"] = all(
        v["native_vs_stock_after_cast"]["bit_equal"] for v in result["metrics"].values()
    )
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    if not result["native_control_bit_equal"]:
        raise RuntimeError("Stock control did not reproduce native BF16; inspect the JSON before attribution.")


if __name__ == "__main__":
    main()
