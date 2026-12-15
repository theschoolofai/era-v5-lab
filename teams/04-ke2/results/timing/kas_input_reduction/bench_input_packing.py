"""Profile the identity d_width input path from public lab PR #1799."""

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path

import torch
from torch.nn import functional as F

import embedding_head as reference


def pack(model, ids, bag_len, dtype, reuse):
    flat = ids.flatten()
    if bag_len is not None:
        counts = bag_len.flatten()
        slots = ids.shape[-1]
        real = (torch.arange(slots, device=ids.device) < counts[:, None]).flatten()
        if reuse:
            token_ix = real.nonzero(as_tuple=True)[0]
            flat = flat[token_ix]
            bag_ix = token_ix // slots
        else:
            flat = flat[real]
            bag_ix = torch.arange(counts.numel(), device=ids.device).repeat_interleave(counts)
    rows, lengths = model.rows[flat], model.lengths[flat]
    pos = torch.arange(rows.shape[-1], device=ids.device)
    valid = pos < lengths[:, None]
    cells = rows.long() * reference.MAX_POS + pos
    scales = lengths.to(dtype).rsqrt()
    sizes = lengths
    if bag_len is not None:
        scales = scales / counts.clamp(min=1).to(dtype)[bag_ix]
        sizes = torch.zeros_like(counts).index_add_(0, bag_ix, lengths)
    if reuse:
        byte_ix = valid.flatten().nonzero(as_tuple=True)[0]
        indices = cells.flatten()[byte_ix]
        scales = scales[byte_ix // rows.shape[-1]]
    else:
        indices = cells[valid]
        scales = scales.repeat_interleave(lengths)
    return indices, F.pad(sizes.cumsum(0), (1, 0)), scales


def reduce(lookup, args):
    indices, offsets, scales = args
    return F.embedding_bag(indices, lookup, offsets, mode="sum",
                           per_sample_weights=scales, include_last_offset=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", choices=["cpu", "cuda"], required=True)
    p.add_argument("--width", type=int, required=True)
    p.add_argument("--vocab", type=int, required=True)
    p.add_argument("--tokens", nargs="+", type=int, required=True)
    p.add_argument("--dtype", choices=["float32", "bfloat16"], required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--warmup", type=int, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    if any(n < 64 or n % 16 for n in a.tokens):
        p.error("--tokens must contain multiples of 16, at least 64")
    torch.manual_seed(a.seed)
    if a.device == "cpu":
        torch.set_num_threads(1)
    sync = torch.cuda.synchronize if a.device == "cuda" else lambda: None
    dtype = getattr(torch, a.dtype)
    rows = torch.randint(0, 256, (a.vocab, 32), dtype=torch.uint8)
    lengths = (torch.rand(a.vocab).square() * 32).long() + 1
    codec = reference.KASCodec.onehot8192().to(a.device)
    model = reference.KASInput(rows, lengths, a.width, codec, layout="d_width").to(a.device, dtype=dtype)
    assert model._bag_identity_codec()

    def measure(fn):
        for _ in range(a.warmup):
            fn()
        sync()
        samples = []
        for _ in range(a.steps):
            start = time.perf_counter()
            fn()
            sync()
            samples.append((time.perf_counter() - start) * 1000)
        return statistics.median(samples)

    records = []
    for n in a.tokens:
        for mode in ("forward", "bags16_mixed"):
            ids = torch.randint(a.vocab, (1, n), device=a.device)
            bag_len = None
            if mode != "forward":
                ids = ids.reshape(1, -1, 16)
                bag_len = torch.full(ids.shape[:-1], 16, device=a.device, dtype=torch.long)
                bag_len[0, 0] = 0
                bag_len[0, 1] = 1
                bag_len[0, -1] = 7
                ids = ids.masked_fill(torch.arange(16, device=a.device) >= bag_len[..., None], -100)

            def lookup():
                table, _, pos_major = model._lookup()
                assert not pos_major
                return table

            def actual():
                return model(ids) if bag_len is None else model.forward_bags(ids, bag_len)

            def split(reuse):
                table = lookup()
                packed = pack(model, ids, bag_len, table.dtype, reuse)
                return reduce(table, packed).reshape(-1, a.width).to(dtype)

            def backwards(fn, upstream):
                out = fn()
                return torch.autograd.grad(out, model.input_weight, upstream.reshape_as(out))[0]

            with torch.no_grad():
                left = pack(model, ids, bag_len, torch.float32, False)
                right = pack(model, ids, bag_len, torch.float32, True)
                assert all(torch.equal(x, y) for x, y in zip(left, right)), "packing parity failed"
                expected = actual().reshape(-1, a.width)
                assert torch.equal(expected, split(False))
                assert torch.equal(expected, split(True))
                upstream = torch.randn_like(expected)
                del expected
            base_grad = backwards(actual, upstream)
            candidate_grad = backwards(lambda: split(True), upstream)
            torch.testing.assert_close(candidate_grad, base_grad, rtol=2e-5, atol=2e-6)
            grad_bit_equal = torch.equal(candidate_grad, base_grad)
            del base_grad, candidate_grad
            with torch.no_grad():
                table = lookup()
                phases = {
                    "lookup_ms": measure(lookup),
                    "packing_baseline_ms": measure(lambda: pack(model, ids, bag_len, table.dtype, False)),
                    "packing_candidate_ms": measure(lambda: pack(model, ids, bag_len, table.dtype, True)),
                    "embedding_bag_ms": measure(lambda: reduce(table, left)),
                    "forward_actual_ms": measure(actual),
                    "forward_split_baseline_ms": measure(lambda: split(False)),
                    "forward_candidate_ms": measure(lambda: split(True)),
                }
                del table
            phases["fwd_bwd_actual_ms"] = measure(lambda: backwards(actual, upstream))
            phases["fwd_bwd_candidate_ms"] = measure(lambda: backwards(lambda: split(True), upstream))
            records.append(dict(mode=mode, slots=n, input_tokens=n if bag_len is None else int(bag_len.sum()),
                                packed_bytes=left[0].numel(), output_bit_equal=True,
                                gradient_bit_equal=grad_bit_equal, **phases))
            print(records[-1], flush=True)
    config = vars(a).copy()
    del config["output"]
    result = dict(torch=torch.__version__, hardware="a GPU" if a.device == "cuda" else "CPU",
                  config=config, synthetic=True, timer="synchronized wall time per call",
                  source_sha256={name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in
                                 [("reference", Path(reference.__file__)), ("benchmark", Path(__file__))]},
                  records=records)
    a.output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
