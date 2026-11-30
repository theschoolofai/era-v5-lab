#!/usr/bin/env python3
"""Assemble the private handoff folder for Team 10 (TSAI's decision of 29 Nov): the W8A16 folder and the Q8_0 GGUF of
Qwen2.5-Coder-1.5B, a sha256 manifest, the base model's licence file and a note on the calibration data and its licence.

    python make_handoff.py --w8a16 <verified W8A16 folder> --license <LICENSE of the base model> --out <new empty dir> \
        --results <results_vllm_w8a16 dir> --kaggle-user <your kaggle username> [--gguf <Q8_0.gguf> --gguf-info <build_info.json>]

Writes <out>/w8a16/ (hard links to the files; the licence added), <out>/gguf/ (the file and the licence), <out>/manifest.sha256
(one line per file: `<sha256>  <path>`, checkable with `shasum -a 256 -c manifest.sha256`), <out>/MANIFEST_NOTE.md and
<out>/dataset-metadata.json (the Kaggle CLI creates datasets private by default; check the visibility on the page). The W8A16 files are checked against the manifest of the run (W8A16_manifest.json) first.
Nothing is uploaded and no model file is changed or copied beyond a hard link.
"""
from __future__ import annotations

import argparse, hashlib, json, os, shutil, sys
from pathlib import Path

REV = "df3ce67c0e24480f20468b6ef2894622d69eb73b"
MODEL = "Qwen/Qwen2.5-Coder-1.5B"


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def link(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)                      # no extra disk space
    except OSError:
        shutil.copy2(src, dst)


def check_against_run(w8a16: Path, run_manifest: dict) -> None:
    want = run_manifest["files"]
    got = sorted(p.name for p in w8a16.iterdir() if p.is_file())
    if got != sorted(want):
        sys.exit(f"{w8a16}: files {got} differ from the run's manifest {sorted(want)}")
    for name, v in want.items():
        p = w8a16 / name
        if p.stat().st_size != v["bytes"] or sha256(p) != v["sha256"]:
            sys.exit(f"{p} does not match the run's manifest (size or sha256)")


def note(r: dict, gguf: dict | None, files: list[tuple[str, int, str]], kaggle_user: str, first_sha: str | None = None) -> str:
    q, t, c = r["quantize_meta"], r["torch"], r["check"]
    w8 = next(f for f in t["formats"] if f["format"] == "vllm_W8A16"); k = w8["ci95_by_prompt"]["k3"]
    cal = q["calibration"]
    lines = [
        "# Private handoff: Qwen2.5-Coder-1.5B W8A16 and Q8_0 GGUF (Team 12 to Team 10)", "",
        "**Status: private. Lab tests only. Not for any public hub or repository; releasing a model file is TSAI's decision (29 Nov 2026).** "
        "The weights are not committed to era-v5-lab; only this note and `manifest.sha256` are.", "",
    ]
    if gguf:
        lines += [f"**Read first: the Q8_0 GGUF in `gguf/` is a rebuild.** Its size ({gguf['bytes']:,} bytes) equals that of the Q8_0 file the rollout run scored (k3 0.0018), but that file was deleted after use and never hashed, so no hash of the scored original exists. "
                  "This file was built from the same revision with the same steps" + (f", twice, with the same sha256 (`{first_sha}`)" if first_sha else "") + ". Details below.", ""]
    lines += [
        "## Base model", "",
        f"- `{MODEL}` at revision `{REV}`, from Hugging Face. Licence: **Apache-2.0** (model card metadata); the base model's `LICENSE` file is in `w8a16/` and `gguf/`.", "",
        "## W8A16 folder (`w8a16/`, loads in vLLM as compressed-tensors)", "",
        f"- llm-compressor {q['versions']['llmcompressor']} GPTQ, scheme W8A16 (8-bit symmetric weights, group size {q['group_size']}), `lm_head` kept in bf16 (tied to the embedding); "
        f"{c['packed']} of {c['expected_linears']} decoder linears packed; {c['size_bytes'] / 1e9:.2f} GB ({c['size_vs_base']:.2f} of the bf16 size).",
        f"- **Calibration data: `{cal['dataset']}` (Hugging Face), {cal['samples']} documents x {cal['seq_len']} tokens, web text, not code. "
        "Licence of the data: ODC-By 1.0 (dataset card metadata).** No calibration text is included in the folder.",
        f"- Measured (G12 `rollout_vllm_w8a16.ipynb`, T4, vLLM {r['vllm']}, Marlin kernel): k3 {w8['k3']:.5f} (95% interval {k[0]:.5f} to {k[1]:.5f}) against the PyTorch bf16 reference, "
        f"{100 * w8['outside']:.2f}% of tokens outside [0.8, 1.2], top-1 agreement {100 * w8['top1_agreement']:.2f}%; Team 10's limit is k3 0.05. One seed, one recipe.",
        "- The files are exactly those the run measured: their sha256 equal the manifest written by the notebook at quantization time (checked when this handoff was assembled).", "",
    ]
    if gguf:
        lines += ["## Q8_0 GGUF (`gguf/`, single-stream llama.cpp runs)", "",
                  f"- Built from the same base model revision with llama.cpp `{gguf['llama_cpp_tag']}` (commit `{gguf['llama_cpp_commit']}`): `convert_hf_to_gguf.py --outtype bf16`, then `llama-quantize <bf16> <out> Q8_0` (no extra flags), "
                  f"notebook `q8_0_gguf_handoff.ipynb` version `{gguf['notebook_version']}`.",
                  f"- Size {gguf['bytes']:,} bytes, which equals the size recorded for the Q8_0 file that `rollout_mismatch.ipynb` scored (k3 0.0018, interval 0.0015 to 0.0023, "
                  f"{gguf['expected_bytes_from_rollout_run']:,} bytes). That scored file was deleted after use and was not hashed, so its sha256 cannot be compared with this one; "
                  "the equal size and the identical build steps are the evidence that this is the same file."
                  + (f" The file was built twice in two separate Kaggle runs and both builds have the same sha256 (`{first_sha}`), so the build is reproducible." if first_sha else ""), ""]
    lines += ["## Files and hashes", "", "| Path | Bytes | sha256 |", "|---|---:|---|"]
    lines += [f"| `{p}` | {b:,} | `{h}` |" for p, b, h in files]
    lines += ["", "`manifest.sha256` has one line per file of this table plus `MANIFEST_NOTE.md` itself. Check with `shasum -a 256 -c manifest.sha256` from the dataset root; "
              "the job should do so before loading.", "",
              f"Kaggle dataset (private, under the account `{kaggle_user}`): `{kaggle_user}/era-v5-g12-qwen25coder15b-w8a16-q8-0`.", ""]
    return "\n".join(lines)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--w8a16", required=True, type=Path); ap.add_argument("--license", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path); ap.add_argument("--results", required=True, type=Path)
    ap.add_argument("--kaggle-user", required=True)
    ap.add_argument("--first-build-sha256", default=None, help="sha256 of an earlier, separate build of the same GGUF; must equal the one in --gguf-info")
    ap.add_argument("--gguf", type=Path, default=None); ap.add_argument("--gguf-info", type=Path, default=None)
    a = ap.parse_args()
    if a.out.exists() and any(a.out.iterdir()):
        sys.exit(f"{a.out} is not empty: use a new folder")
    if bool(a.gguf) != bool(a.gguf_info):
        sys.exit("--gguf and --gguf-info go together")
    if not a.license.read_text().lstrip().startswith("Apache License") and "Apache License" not in a.license.read_text()[:400]:
        sys.exit(f"{a.license} does not look like the Apache-2.0 licence text")
    R = lambda n: json.loads((a.results / n).read_text())
    run_manifest = R("W8A16_manifest.json")
    check_against_run(a.w8a16, run_manifest)
    info = None
    if a.gguf:
        info = json.loads(a.gguf_info.read_text())
        if a.gguf.stat().st_size != info["bytes"] or sha256(a.gguf) != info["sha256"] or a.gguf.name != info["file"]:
            sys.exit(f"{a.gguf} does not match {a.gguf_info} (name, size or sha256)")
        if a.first_build_sha256 and a.first_build_sha256 != info["sha256"]:
            sys.exit("the earlier build has a different sha256: the build is not reproducible, do not hand it over")
        if info["bytes"] != info["expected_bytes_from_rollout_run"]:
            sys.exit("the GGUF size differs from the size the rollout run recorded: do not hand it over")
    a.out.mkdir(parents=True, exist_ok=True)
    for p in sorted(a.w8a16.iterdir()):
        link(p, a.out / "w8a16" / p.name)
    shutil.copy2(a.license, a.out / "w8a16" / "LICENSE")
    if a.gguf:
        link(a.gguf, a.out / "gguf" / a.gguf.name)
        shutil.copy2(a.license, a.out / "gguf" / "LICENSE")
    results = {"quantize_meta": R("quantize_meta.json"), "torch": R("torch_reference.json"), "check": R("check_W8A16.json"),
               "vllm": R("vllm_W8A16.json")["formats"][0]["vllm"]}
    data = [p for p in sorted(a.out.rglob("*")) if p.is_file()]
    files = [(str(p.relative_to(a.out)), p.stat().st_size, sha256(p)) for p in data]
    (a.out / "MANIFEST_NOTE.md").write_text(note(results, info, files, a.kaggle_user, a.first_build_sha256))
    # the note is part of the manifest, so its hash is added after it is written
    nfile = a.out / "MANIFEST_NOTE.md"
    files.append(("MANIFEST_NOTE.md", nfile.stat().st_size, sha256(nfile)))
    (a.out / "manifest.sha256").write_text("".join(f"{h}  {p}\n" for p, _, h in sorted(files)))
    (a.out / "dataset-metadata.json").write_text(json.dumps(
        {"title": "era-v5-g12-qwen25coder15b-w8a16-q8-0", "id": f"{a.kaggle_user}/era-v5-g12-qwen25coder15b-w8a16-q8-0",
         "licenses": [{"name": "Apache 2.0"}]}, indent=1) + "\n")
    print(f"wrote {len(files)} files to {a.out}; verify: cd {a.out} && shasum -a 256 -c manifest.sha256")
    return 0


if __name__ == "__main__":
    sys.exit(main())
