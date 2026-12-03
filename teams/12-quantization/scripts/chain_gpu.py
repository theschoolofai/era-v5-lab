#!/usr/bin/env python3
"""G12 production readiness: the full GGUF quantization chain on our checkpoint, on one GPU, as one command.

    python teams/12-quantization/scripts/chain_gpu.py --checkpoint ./inputs/dryrun2-1234/model.safetensors \\
        --tokenizer ./inputs/tokenizer.json --work ./work --out ./out [--dry-run] \\
        --qe-args --llama-bin <llama.cpp>/build/bin --drop-router-bias --drop-head-bias

The dry run 2 checkpoint has a router bias and a head bias that Granite MoE Shared cannot hold: the export refuses it without the two
--drop-* flags (A1 then reports the difference, and A1 with the router bias zeroed checks the wiring). Pin one GPU with CUDA_VISIBLE_DEVICES=0.

What it does (it calls quantize_eval.py, which does the work; nothing is reimplemented):
  export (test A1) -> bf16 GGUF -> Q8_0, Q6_K, Q5_K_M, Q4_K_M -> score on the question set and generation tokens per second per format
  (llama-server with every layer on the GPU), then writes <out>/chain_summary.md next to quantize_eval.py's scores.json and runs.csv.
Quality comes from quantize_eval.py's question sets, not from eval_mini_v1.json: that file holds scores of other models, not questions.
Default (no --eval): the stand-in set, 100 MMLU + 100 GSM8K test items (public, no gated data). --eval takes any items file
(for example teams/12-quantization/prompts/eval_own_20.json). Team 9's minibench_v1 runner comes later.
W8A16 (vLLM) is not part of this script: it needs a CUDA GPU and its own run, and the summary lists it as "needs GPU run".

Hardware is reported by type only ("1 GPU, 15 GB"); the machine column of runs.csv and scores.json is rewritten the same way.
Without a GPU the script stops with exit code 3 ("needs GPU run"); --dry-run prints the commands and checks the inputs on any machine.
The numbers depend on the production model size and sequence length (set 5 Dec): --ctx and --eval are inputs, nothing is fixed here.
"""
from __future__ import annotations

import argparse, csv, json, os, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
FORMATS = ["bf16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M"]
NEEDS_GPU = 3


def gpu_type(run=subprocess.run, which=shutil.which, env=None) -> str | None:
    """'1 GPU, 15 GB' (count and memory only, no model name), or None when there is no NVIDIA GPU.
    CUDA_VISIBLE_DEVICES is honoured (nvidia-smi ignores it): only the devices the run can use are counted."""
    if not which("nvidia-smi"):
        return None
    out = run(["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"], capture_output=True, text=True).stdout
    mem = [int(x) for x in out.split() if x.isdigit()]
    vis = (os.environ if env is None else env).get("CUDA_VISIBLE_DEVICES")
    if vis is not None:
        ids = [int(i) for i in vis.split(",") if i.strip().isdigit()]
        mem = [mem[i] for i in ids if i < len(mem)]
    return f"{len(mem)} GPU, {round(max(mem) / 1024)} GB" if mem else None


def commands(a: argparse.Namespace) -> list[list[str]]:
    out = Path(a.out)
    qe = [sys.executable, str(HERE / "quantize_eval.py"), "--checkpoint", a.checkpoint, "--tokenizer", a.tokenizer,
          "--formats", ",".join(a.formats), "--work", a.work, "--runs-csv", str(out / "runs.csv"),
          "--scores-out", str(out / "scores.json"), "--ngl", "99", "--ctx", str(a.ctx), *a.qe_args]
    if a.eval:
        qe += ["--eval", a.eval]
    if a.tokenizer_sha256:
        qe += ["--tokenizer-sha256", a.tokenizer_sha256]
    return [qe]


def sanitize(out: Path, hardware: str) -> None:
    """Replace the machine column / field (written by quantize_eval.py) with the hardware type."""
    rows_path, scores_path = out / "runs.csv", out / "scores.json"
    if rows_path.exists():
        rows = list(csv.DictReader(open(rows_path, newline="", encoding="utf-8")))
        for r in rows:
            r["machine"] = hardware
        with open(rows_path, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["machine"])
            w.writeheader(); w.writerows(rows)
    if scores_path.exists():
        s = json.load(open(scores_path, encoding="utf-8"))
        s["machine"] = hardware
        s["checkpoint"] = Path(s.get("checkpoint") or "").name       # no local paths in what is published
        for f in s.get("formats", []):
            f["machine"] = hardware
            f["file"] = Path(f.get("file") or "").name
        json.dump(s, open(scores_path, "w", encoding="utf-8"), indent=1)


def summarize(out: Path, hardware: str, formats: list[str]) -> str:
    s = json.load(open(out / "scores.json", encoding="utf-8"))
    lines = [f"# Quantization chain, one GPU ({hardware})", "",
             f"Checkpoint tokenizer sha256 `{s.get('tokenizer_sha256')}`; eval `{s.get('eval_set')}`, {s.get('n_items')} items; context {s.get('context')}.", "",
             "| Format | File | Size (GB) | Score | Generation tokens/s | GGUF sha256 |", "|---|---|---|---|---|---|"]
    by = {f["format"]: f for f in s.get("formats", [])}
    for fmt in formats:
        f = by.get(fmt)
        if not f:
            lines.append(f"| {fmt} | not produced | | | | |"); continue
        lines.append(f"| {fmt} | {f.get('file')} | {f.get('size_gb')} | {f.get('score')} | {f.get('gen_tok_s')} | `{f.get('sha256')}` |")
    lines += ["", "| Format | Status |", "|---|---|", "| W8A16 (vLLM) | needs GPU run (CUDA, separate run) |", ""]
    return "\n".join(lines)


def main(argv=None, runner=subprocess.run, gpu=gpu_type) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokenizer-sha256")
    ap.add_argument("--eval", help="items JSON (question/choices/answer); default: quantize_eval.py's stand-in set, 100 MMLU + 100 GSM8K")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", default="out")
    ap.add_argument("--formats", type=lambda s: s.split(","), default=FORMATS)
    ap.add_argument("--ctx", type=int, default=4096, help="sequence length; set to the production value when it is known")
    ap.add_argument("--dry-run", action="store_true", help="print the commands and check the inputs; run nothing")
    ap.add_argument("--qe-args", nargs=argparse.REMAINDER, default=[], help="the rest of the line goes to quantize_eval.py")
    a = ap.parse_args(argv)
    if a.formats[0] != "bf16":
        print("--formats must start with bf16 (the baseline)", file=sys.stderr); return 2
    missing = [p for p in (a.checkpoint, a.tokenizer, a.eval) if p and not Path(p).exists()]
    for c in commands(a):
        print("$", " ".join(c), flush=True)
    if missing:
        print("missing inputs:", ", ".join(missing), file=sys.stderr); return 2
    if a.dry_run:
        print("dry run: inputs found, nothing executed"); return 0
    hw = gpu()
    if hw is None:
        print("no GPU found: needs GPU run", file=sys.stderr); return NEEDS_GPU
    Path(a.out).mkdir(parents=True, exist_ok=True)
    for c in commands(a):
        code = runner(c).returncode
        if code:
            print(f"stopped: exit code {code} from {Path(c[1]).name}", file=sys.stderr); return code
    sanitize(Path(a.out), hw)
    md = summarize(Path(a.out), hw, a.formats)
    (Path(a.out) / "chain_summary.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


if __name__ == "__main__":
    sys.exit(main())
