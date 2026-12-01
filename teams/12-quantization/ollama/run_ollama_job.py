#!/usr/bin/env python3
"""One command for the TSAI job: G5 checkpoint -> Ollama-ready GGUF release + what the GGUF version loses.

    python teams/12-quantization/ollama/run_ollama_job.py --checkpoint ./inputs/dryrun2-1234 \
        --tokenizer ./inputs/tokenizer.json --texts ./inputs/texts --llama-cpp ./work/llama.cpp-b11669 \
        --quantize llama-quantize --work ./work --out ./out/ollama-dryrun2 [--name era-v5-dryrun2] \
        (--ship-rows ship_rows.json | --skip-ship-check "dry run 2 (dryrun2-1234, step 1,221): not a release; no per-item benchmark scores")

Steps (stops at the first failure; offline: everything is staged beforehand):
  1. export_hf.py: the checkpoint -> Granite MoE Shared folder, test A1 on 16 prompts. Parts Granite cannot carry
     (router_bias, the KAS head bias) are dropped with --drop-router-bias / --drop-head-bias and recorded;
  2. measure_export_gaps.py: on the staged text, bits per byte of the checkpoint against the checkpoint without
     each dropped part, and the cost of llama.cpp's NFC-only tokenization (with the Gurmukhi vocabulary remap);
  3. package_ollama.py: BF16 + Q8_0 GGUF files with the remapped vocabulary, Modelfiles, README.md, release.json.
     The packager's release check is passed through (TSAI, #1140): --ship-rows for a checkpoint scored with eval_wide/,
     --skip-ship-check "<reason>" for a run with no per-item scores (one printable line, at most 200 characters;
     warned on stderr at the start, recorded in release.json and in the final JSON). One of them is required.
The GGUF files (hundreds of MB) go to <work>/release; ./out gets only the small files (under 1 MB).
"""
from __future__ import annotations

import argparse, json, shutil, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKENIZER_SHA = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"   # frozen p1536


def run(cmd: list[str], log: Path) -> None:
    print("$", " ".join(cmd), flush=True)
    with open(log, "w") as f:
        p = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT)
    if p.returncode:
        sys.exit(f"failed (exit {p.returncode}), see {log}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--checkpoint", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--tokenizer-sha256", default=TOKENIZER_SHA)
    ap.add_argument("--texts", required=True, type=Path)
    ap.add_argument("--llama-cpp", required=True, type=Path)
    ap.add_argument("--quantize", default="llama-quantize")
    ap.add_argument("--work", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--name", default="era-v5-dryrun2")
    ap.add_argument("--repo", default="theschoolofai/era-v5-dryrun2")
    ap.add_argument("--tokens", type=int, default=20000)
    ap.add_argument("--ship-rows", type=Path, help="ship_rows.json (eval_wide/ship_check.py), passed to package_ollama.py")
    ap.add_argument("--ship-results-dir", type=Path, help="with --ship-rows, passed on")
    ap.add_argument("--skip-ship-check", metavar="REASON", help="passed to package_ollama.py: no per-item scores, reason recorded")
    a = ap.parse_args()
    if not a.ship_rows and a.skip_ship_check is None:
        ap.error("pass --ship-rows <ship_rows.json> or --skip-ship-check \"<reason>\" (checked before the long steps start)")
    if a.ship_rows and a.skip_ship_check is not None or (a.skip_ship_check is not None and not a.skip_ship_check.strip()):
        ap.error("--ship-rows and --skip-ship-check exclude each other, and the reason may not be empty")
    if a.ship_results_dir and not a.ship_rows:
        ap.error("--ship-results-dir needs --ship-rows")
    if a.skip_ship_check is not None:
        if not a.skip_ship_check.strip().isprintable() or len(a.skip_ship_check.strip()) > 200:
            ap.error("--skip-ship-check: the reason must be one line of at most 200 characters")
        print(f"WARNING: the release check (ship rows) will be SKIPPED, reason: {a.skip_ship_check.strip()}", file=sys.stderr, flush=True)
    py = sys.executable
    for d in (a.work, a.out, a.out / "logs"):
        d.mkdir(parents=True, exist_ok=True)
    hf = a.work / "hf_export"
    run([py, str(HERE.parent / "scripts/export_hf.py"), "--checkpoint", str(a.checkpoint), "--out", str(hf),
         "--tokenizer", str(a.tokenizer), "--verify", "16", "--drop-router-bias", "--drop-head-bias"],
        a.out / "logs/export.log")
    run([py, str(HERE / "measure_export_gaps.py"), "--checkpoint", str(a.checkpoint), "--tokenizer", str(a.tokenizer),
         "--texts", str(a.texts), "--out", str(a.out / "gaps.json"), "--tokens", str(a.tokens)],
        a.out / "logs/gaps.log")
    release = a.work / "release"
    run([py, str(HERE / "package_ollama.py"), "--hf-dir", str(hf), "--tokenizer", str(a.tokenizer),
         "--tokenizer-sha256", a.tokenizer_sha256, "--llama-cpp", str(a.llama_cpp), "--convert-python", py,
         "--quantize", a.quantize, "--out", str(release), "--name", a.name, "--repo", a.repo,
         *(["--ship-rows", str(a.ship_rows)] if a.ship_rows else []),
         *(["--ship-results-dir", str(a.ship_results_dir)] if a.ship_results_dir else []),
         *(["--skip-ship-check", a.skip_ship_check] if a.skip_ship_check is not None else [])],
        a.out / "logs/package.log")
    for f in ("README.md", "release.json", *(p.name for p in release.glob("Modelfile.*"))):
        shutil.copy(release / f, a.out / f)
    shutil.copy(hf / "export_report.json", a.out / "export_report.json")
    print(json.dumps({"gguf_files": [p.name for p in release.glob("*.gguf")], "release": str(release),
                      "out": str(a.out), "ship_check": json.loads((release / "release.json").read_text())["ship_check"]},
                     indent=1))


if __name__ == "__main__":
    main()
