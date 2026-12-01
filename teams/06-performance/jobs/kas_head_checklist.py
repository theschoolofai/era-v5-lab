"""CUDA part of TSAI's kernel checklist for kernels/kas_head (kas_v10 and kas_stream), at TSAI's shape.

One head, V 131,072 (Team 4's p1536 table), the bench's seeded head and inputs (jobs/bench_kas_head.py Ctx).

  hashes        sha256 of v10.py, _common.py, stream.py and bench_kas_head.py, with the GPU, torch and triton versions,
                so a log names exactly the code it ran.
  determinism   every case runs in two separate Python processes; the sha256 of the loss and of every gradient (h,
                each MTP head's h, W_out, beta, unigram, tok_u, tok_c) must be equal between them. Every hash is printed
                in full for both processes, and written to --out (JSON). Cases: d 4096 at
                N 8191, 8192 and 8193 (partial token tiles), d 768 at N 8192; single head and main + 3 MTP heads.
  bad targets   kas_v10: a target of -1 or V that is not ignore_index must fail: ValueError with
                Config(check_targets=True), and a device-side assert by default (the process exits non-zero, nothing is
                silently read). kas_stream raises ValueError always (test_kas_stream.py).

    PYTHONPATH=. python jobs/kas_head_checklist.py --out results/kas_head/checklist_cuda.json
    PYTHONPATH=. python jobs/kas_head_checklist.py --child v10,4096,8193,1      # one case in this process

Exactness at N 8191 / 8193 is Team 4's referee (check_team6_arms.py --tokens), not this script.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve()
PERF = HERE.parents[1]
if str(PERF) not in sys.path:
    sys.path.insert(0, str(PERF))

FILES = ("kernels/kas_head/v10.py", "kernels/kas_head/_common.py", "kernels/kas_head/stream.py",
         "jobs/bench_kas_head.py", "jobs/kas_head_checklist.py", "correctness/test_kas_v10.py",
         "correctness/test_kas_v10_checklist.py", "correctness/test_kas_stream.py")
CASES = [(v, d, n, mtp) for v in ("v10", "stream") for mtp in (0, 1)
         for d, n in ((4096, 8191), (4096, 8192), (4096, 8193), (768, 8192))]
PARAMS = ("W_out", "beta", "unigram", "tok_u", "tok_c")


def file_hashes():
    return {f: hashlib.sha256((PERF / f).read_bytes()).hexdigest() for f in FILES}


def tensor_sha(t):
    return hashlib.sha256(t.detach().reshape(-1).contiguous().view(__import__("torch").uint8).cpu().numpy()
                          .tobytes()).hexdigest()


def environment():
    import platform

    import torch
    try:
        import triton
        tv = triton.__version__
    except ImportError:
        tv = None
    return {"gpu": torch.cuda.get_device_name() if torch.cuda.is_available() else None, "torch": torch.__version__,
            "cuda": torch.version.cuda, "triton": tv, "python": platform.python_version(),
            "git_sha": os.environ.get("KAS_GIT_SHA", ""), "time": time.strftime("%Y-%m-%d %H:%M:%S %z")}


def _ctx(d, n):
    import bench_kas_head as bench          # noqa: E402  (jobs/ is on sys.path below)
    from models.kas_v2 import load_kas_table
    rows, lengths = load_kas_table(131072)
    return bench, bench.Ctx(rows, lengths, d, n, 0, "cuda")


def child(spec):
    """One case: forward + backward once; print {loss, sha256 of loss and every gradient} as JSON."""
    import torch
    from kernels import kas_head
    version, d, n, mtp = spec.split(",")
    bench, ctx = _ctx(int(d), int(n))
    mod = kas_head.get(version)
    pairs = [(ctx.h, ctx.y, 1.0)] + ([(h, y, 1.0) for h, y in ctx.mtp(bench.MTP_DEPTHS)] if int(mtp) else [])
    loss = mod.kas_head_ce_multi(ctx.head, pairs, cfg=mod.Config(softcap=15.0))
    loss.backward()
    torch.cuda.synchronize()
    out = {"loss": float(loss), "sha_loss": tensor_sha(loss)}
    out.update({f"sha_h{k}": tensor_sha(h.grad) for k, (h, _, _) in enumerate(pairs)})
    out.update({f"sha_{p}": tensor_sha(getattr(ctx.head, p).grad) for p in PARAMS})
    print("RESULT " + json.dumps(out), flush=True)


def bad_target(spec):
    """version,mode,value: mode 'debug' must raise ValueError; mode 'device' must kill the process (device assert)."""
    import torch
    from kernels import kas_head
    version, mode, value = spec.split(",")
    bench, ctx = _ctx(768, 64)
    y = ctx.y.clone()
    y[5] = ctx.head.out_features if value == "V" else int(value)
    mod = kas_head.get(version)
    cfg = mod.Config(softcap=15.0, check_targets=mode == "debug")
    try:
        loss = mod.kas_head_ce_multi(ctx.head, [(ctx.h, y, 1.0)], cfg=cfg)
        loss.backward()
        torch.cuda.synchronize()
    except ValueError as e:
        print(f"RESULT ValueError: {e}", flush=True)
        return
    print(f"RESULT no error, loss {float(loss)}", flush=True)


def run(args, flag, spec):
    env = {**os.environ, "PYTHONPATH": f"{PERF}{os.pathsep}{os.environ.get('PYTHONPATH', '')}"}
    p = subprocess.run([sys.executable, str(HERE), flag, spec], capture_output=True, text=True, env=env,
                       timeout=args.timeout)
    res = next((ln[7:] for ln in p.stdout.splitlines() if ln.startswith("RESULT ")), None)
    return p.returncode, res, p.stderr[-2000:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", help="version,d,N,mtp: one case in this process")
    ap.add_argument("--bad", help="version,mode,value: one bad-target case in this process")
    ap.add_argument("--cases", default="", help="comma-free filter, e.g. 'v10' or 'stream'")
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    sys.path.insert(0, str(HERE.parent))
    if args.child:
        return child(args.child)
    if args.bad:
        return bad_target(args.bad)

    report = {"env": environment(), "sha256": file_hashes(), "determinism": [], "bad_targets": []}
    print("environment:", json.dumps(report["env"]))
    for f, h in report["sha256"].items():
        print(f"sha256 {h}  {f}")
    ok = True
    for v, d, n, mtp in CASES:
        if args.cases and args.cases not in v:
            continue
        spec = f"{v},{d},{n},{mtp}"
        runs = [run(args, "--child", spec) for _ in range(2)]
        res = [json.loads(r[1]) if r[1] else None for r in runs]
        same = all(r is not None for r in res) and res[0] == res[1]
        ok &= same
        row = {"version": v, "d": d, "N": n, "heads": 4 if mtp else 1, "equal": same,
               "loss": res[0]["loss"] if res[0] else None, "run1": res[0], "run2": res[1],
               "errors": [r[2] for r in runs if r[0] != 0]}
        report["determinism"].append(row)
        print(f"determinism {v:6s} d {d:4d} N {n:4d} heads {row['heads']}: "
              f"{'EQUAL' if same else 'DIFFERENT'} over 2 processes, loss {row['loss']}", flush=True)
        for key in (res[0] or {}):                # every hash in full, both processes (loss and each gradient)
            if key.startswith("sha_"):
                a, b = res[0][key], (res[1] or {}).get(key)
                print(f"  {key[4:]:8s} {a}  {'=' if a == b else '!='}  {b}", flush=True)
    for v in ("v10",):
        if args.cases and args.cases not in v:
            continue
        for mode in ("debug", "device"):
            for value in ("-1", "V"):
                rc, res, err = run(args, "--bad", f"{v},{mode},{value}")
                if mode == "debug":
                    good = rc == 0 and res is not None and res.startswith("ValueError")
                else:
                    good = rc != 0 and "assert" in err.lower()
                ok &= good
                report["bad_targets"].append({"version": v, "mode": mode, "target": value, "pass": good,
                                              "returncode": rc, "result": res, "stderr_tail": err[-400:]})
                print(f"bad target {v:6s} {mode:6s} y = {value:2s}: {'PASS' if good else 'FAIL'} "
                      f"(exit {rc}, {res or err.strip().splitlines()[-1] if err.strip() else res})", flush=True)
    report["pass"] = ok
    print("OVERALL", "PASS" if ok else "FAIL")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=1) + "\n")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
