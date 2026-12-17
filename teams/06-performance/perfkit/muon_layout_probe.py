"""KASInput layout item 3 (Muon): the diagnosis and the default-layout check, for TSAI to rerun. EXPERIMENTAL work.

  python perfkit/muon_layout_probe.py diagnose [--code-root DIR] [--big]
      polar_muon_adamw, one fresh-state step on W [rows, cols] and on its stored transpose W.T (no flag), with the row
      equalization on (the optimizer as it is) and off (the same _muon_step with only that one line removed). Prints the
      step-norm ratio and the direction difference ||a/|a| - b/|b|||. --big adds the real shape [4096, 8192].
  python perfkit/muon_layout_probe.py hash [--code-root DIR]
      The default layout (no parameter carries logical_transpose): 3 steps of muon and polar_muon_adamw, loop and batched,
      weight decay 0.1, fixed seeds, then the sha256 of every final weight. Run it on class main and on this branch with
      --code-root pointing at each checkout's teams/06-performance: the same hashes mean the default path is bit-equal to main.

--code-root (default: this file's teams/06-performance) is where models/optim.py is imported from. CPU, fp32.
"""
import argparse
import hashlib
import inspect
import json
import sys
import textwrap
from pathlib import Path

import torch

EQUALIZE = "x = x * (target / row_norm).to(x.dtype)"


def load_optim(code_root):
    sys.path.insert(0, str(code_root))
    from models import optim
    src = Path(optim.__file__).read_bytes()
    return optim, hashlib.sha256(src).hexdigest()


def diagnose(optim, big):
    src = textwrap.dedent(inspect.getsource(optim.MuonAdamW._muon_step))
    if src.count(EQUALIZE) != 1:
        raise SystemExit("row equalization line not found exactly once in MuonAdamW._muon_step")
    namespace = dict(vars(optim))
    exec(src.replace("@staticmethod\n", "").replace(EQUALIZE, "pass  # row equalization off"), namespace)
    steps = {"on": optim.MuonAdamW._muon_step, "off": namespace["_muon_step"]}
    group = {"lr": 0.02, "momentum": 0.95, "beta2": 0.95, "ns_steps": 5, "weight_decay": 0.0}

    def update(step, w0, g):
        p = torch.nn.Parameter(w0.clone())
        with torch.no_grad():
            step(p, g, {}, dict(group))
        return p.detach() - w0

    rows = []
    for shape in [(16, 32)] + ([(4096, 8192)] if big else []):
        for seed in (0, 1, 2):
            gen = torch.Generator().manual_seed(seed)
            w0, g = torch.randn(shape, generator=gen), torch.randn(shape, generator=gen)
            for name, step in steps.items():
                a = update(step, w0, g)
                b = update(step, w0.T.contiguous(), g.T.contiguous()).T
                rows.append({"shape": list(shape), "seed": seed, "equalization": name,
                             "step_ratio": (b.norm() / a.norm()).item(),
                             "direction_diff": (a / a.norm() - b / b.norm()).norm().item()})
                r = rows[-1]
                print(f"[{shape[0]}, {shape[1]}] seed {seed} equalization {name:3s}: "
                      f"step ratio {r['step_ratio']:.5f}  direction diff {r['direction_diff']:.2e}", flush=True)
    return rows


def hash_default(optim):
    shapes = [(16, 32), (32, 16), (12, 7), (9, 9), (256, 512)]
    out = {}
    for kind in ("muon", "polar_muon_adamw"):
        for impl in ("loop", "batched"):
            gen = torch.Generator().manual_seed(17)
            params = [torch.nn.Parameter(torch.randn(s, generator=gen)) for s in shapes]
            if kind == "muon":
                opt = optim.Muon(params, lr=0.02, momentum=0.95, weight_decay=0.1, impl=impl)
            else:
                opt = optim.MuonAdamW([{"params": params, "kind": "muon", "lr": 0.02, "momentum": 0.95, "beta2": 0.95,
                                        "ns_steps": 5, "weight_decay": 0.1, "impl": impl}])
            for _ in range(3):
                for p in params:
                    p.grad = torch.randn(p.shape, generator=gen)
                opt.step()
            h = hashlib.sha256()
            for p in params:
                h.update(p.detach().contiguous().numpy().tobytes())
            out[f"{kind}/{impl}"] = h.hexdigest()
            print(f"{kind:17s} {impl:8s} sha256 {out[f'{kind}/{impl}']}", flush=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=("diagnose", "hash"))
    ap.add_argument("--code-root", default=str(Path(__file__).resolve().parents[1]))
    ap.add_argument("--big", action="store_true", help="diagnose: add the real shape [4096, 8192]")
    ap.add_argument("--json", help="also write the result to this JSON file")
    args = ap.parse_args()
    torch.set_num_threads(max(1, torch.get_num_threads()))
    optim, optim_sha = load_optim(args.code_root)
    print(f"models/optim.py sha256 {optim_sha}  torch {torch.__version__}  CPU fp32", flush=True)
    result = diagnose(optim, args.big) if args.mode == "diagnose" else hash_default(optim)
    if args.json:
        Path(args.json).write_text(json.dumps({"mode": args.mode, "optim_sha256": optim_sha,
                                               "torch": torch.__version__, "device": "CPU", "dtype": "float32",
                                               "result": result}, indent=2) + "\n")


if __name__ == "__main__":
    main()
