"""KASInput default layout: sha256 of outputs and gradients, to show the default path is bit-equal to class main (TSAI, #1799).

The layout PR refactored the default (width_d) forward and forward_bags (_lookup, pos_major, input_weight). This probe
builds the default-layout KASInput (no layout argument, so it runs on main's embedding_head.py too) from a fixed seed,
runs forward and forward_bags, backpropagates a fixed upstream gradient, and prints the sha256 of every output and every
parameter gradient. Run it on a checkout of class main and on this branch:

    python head_v5/kas_input_hash_probe.py --code-root <main>/teams/06-performance --device cpu --V 4096 --width 256 \
        --tokens 2048 --bag-size 16 --seed 0 --param-dtype float32 --random-codec-c 16 --json main.json
    python head_v5/kas_input_hash_probe.py --code-root . --device cpu --V 4096 --width 256 \
        --tokens 2048 --bag-size 16 --seed 0 --param-dtype float32 --random-codec-c 16 --json branch.json

Same hashes = same bits. Cases: codec onehot8192 (identity; forward_bags takes the identity fast path) and a random codec
with C = --random-codec-c (forward_bags takes the einsum path), each with the input residual off and on. Every value comes
from the command line and is written to the JSON (values_used). EXPERIMENTAL work (KASInput layout PR).
"""
import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import torch


def load_embedding_head(code_root):
    path = Path(code_root) / "head_v5" / "embedding_head.py"
    spec = importlib.util.spec_from_file_location("kas_probe_embedding_head", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module, hashlib.sha256(path.read_bytes()).hexdigest()


def tensor_sha(t):
    t = t.detach().to("cpu").contiguous()
    head = f"{t.dtype}|{tuple(t.shape)}|".encode()
    return hashlib.sha256(head + t.view(torch.uint8).numpy().tobytes()).hexdigest()


def build(eh, args, identity, residual, device, dtype):
    gen = torch.Generator().manual_seed(args.seed)
    rows = torch.randint(0, 256, (args.V, eh.MAX_POS), generator=gen, dtype=torch.uint8)
    lengths = torch.randint(1, eh.MAX_POS + 1, (args.V,), generator=gen)
    if identity:
        codec = eh.KASCodec.onehot8192()
    else:
        cg = torch.Generator().manual_seed(args.seed + 1)
        codec = eh.KASCodec(torch.randn(256, args.random_codec_c, generator=cg, dtype=torch.float64),
                            torch.linalg.qr(torch.randn(eh.MAX_POS, eh.MAX_POS, generator=cg, dtype=torch.float64))[0])
    torch.manual_seed(args.seed + 2)
    m = eh.KASInput(rows, lengths, args.width, codec, input_residual=residual)
    if residual:
        with torch.no_grad():                         # W2 is zero at init: give it values so the residual path is exercised
            m.res_w2.weight.normal_(0, 0.05, generator=torch.Generator().manual_seed(args.seed + 3))
    return m.to(device=device, dtype=dtype)


def run_case(eh, args, identity, residual, device, dtype):
    m = build(eh, args, identity, residual, device, dtype)
    gen = torch.Generator().manual_seed(args.seed + 4)
    ids = torch.randint(0, args.V, (1, args.tokens), generator=gen).to(device)
    n_bags = args.tokens // args.bag_size
    bags = torch.randint(0, args.V, (1, n_bags, args.bag_size), generator=gen).to(device)
    bag_len = torch.randint(0, args.bag_size + 1, (1, n_bags), generator=gen).to(device)
    out = {}
    for name, fn in (("forward", lambda: m(ids)), ("forward_bags", lambda: m.forward_bags(bags, bag_len))):
        m.zero_grad(set_to_none=True)
        y = fn()
        g = torch.randn(y.shape, generator=torch.Generator().manual_seed(args.seed + 5)).to(device=device, dtype=y.dtype)
        y.backward(g)
        out[f"{name}.output"] = tensor_sha(y)
        for pname, p in m.named_parameters():
            if p.grad is not None:
                out[f"{name}.grad.{pname}"] = tensor_sha(p.grad)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--code-root", required=True, help="a checkout's teams/06-performance (class main or this branch)")
    ap.add_argument("--device", required=True)
    ap.add_argument("--V", type=int, required=True)
    ap.add_argument("--width", type=int, required=True)
    ap.add_argument("--tokens", type=int, required=True)
    ap.add_argument("--bag-size", type=int, required=True)
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--param-dtype", choices=("float32", "bfloat16"), required=True)
    ap.add_argument("--random-codec-c", type=int, required=True, help="C of the random (non-identity) codec; D = C * 32")
    ap.add_argument("--json", help="also write the result to this JSON file")
    args = ap.parse_args()
    if args.tokens % args.bag_size:
        raise SystemExit("--tokens must be a multiple of --bag-size")
    torch.use_deterministic_algorithms(True)          # bit-reproducible kernels only; raises if one has no deterministic version
    eh, eh_sha = load_embedding_head(args.code_root)
    device, dtype = torch.device(args.device), getattr(torch, args.param_dtype)
    result = {}
    for identity in (True, False):
        for residual in (False, True):
            case = f"{'onehot8192' if identity else f'random_C{args.random_codec_c}'}.residual_{'on' if residual else 'off'}"
            result[case] = run_case(eh, args, identity, residual, device, dtype)
    print(f"head_v5/embedding_head.py sha256 {eh_sha}  torch {torch.__version__}  {args.device} {args.param_dtype}")
    for case, hashes in result.items():
        for key, h in hashes.items():
            print(f"{case:28s} {key:40s} {h}")
    combined = hashlib.sha256(json.dumps(result, sort_keys=True).encode()).hexdigest()
    print(f"all hashes combined: {combined}")
    if args.json:
        Path(args.json).write_text(json.dumps({
            "values_used": {k: v for k, v in vars(args).items() if k not in ("json", "code_root")},
            "embedding_head_sha256": eh_sha, "torch": torch.__version__, "python": platform.python_version(),
            "result": result, "combined": combined}, indent=1) + "\n")


if __name__ == "__main__":
    main()
