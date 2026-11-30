#!/usr/bin/env python3
"""One checkpoint to packaged files, with the hashes: the record that links every stage of the quantization chain.

    python chain.py init     --chain chain.json --model Qwen/Qwen2.5-Coder-1.5B --revision <40 hex>
    python chain.py fetch    --chain chain.json --dir <snapshot dir>        # hash the checkpoint files, check LFS files against Hugging Face
    python chain.py record   --chain chain.json --stage convert --tool "llama.cpp b11669 convert_hf_to_gguf.py --outtype bf16" \\
                             --input <file> [--input ...] [--input-as <name> <file> ...] --output <file> [--output ...] [--prefix Q8_0/] [--format bf16] [--release]
    python chain.py ingest   --chain chain.json --stage w8a16 --tool "llm-compressor 0.15.0 GPTQ W8A16" --input-sha <hex> \\
                             --manifest W8A16_manifest.json --prefix w8a16/ [--release]
    python chain.py attach   --chain chain.json --key <name> --json <scores.json>          # put a small scores file into chain.json
    python chain.py verify   --chain chain.json [--files <dir> [--only-present]] [--expect NAME=<hex> ...]
    python chain.py release  --chain chain.json --out release.json [--kept NAME ...] [--kept-in "where the kept files are"]

Each stage can run on its own, in its own session: `record` only needs the files of that stage, and appends one entry
{stage, tool, inputs, outputs} to chain.json (one JSON file, passed from session to session). `verify` is the check of the
whole chain: every input of every stage must be the output of an earlier stage or a file of the checkpoint, byte for byte
(sha256), and the checkpoint's large files must equal the sha256 that Hugging Face lists for that revision. With `--files` it
also hashes the files again. `release` writes the flat list of the files that are meant to be handed over; with `--kept` each file says whether it still exists as a
file (`kept`: true) or only as a hash because the stage deleted it after use (a GGUF scored and then deleted), and a name that is not in the chain is refused.
Standard library only; no weights are read except to hash them.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

HF_API = "https://huggingface.co/api/models/{model}/revision/{revision}?blobs=true"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def ref(path: Path, name: str | None = None) -> dict:
    return {"name": name or path.name, "bytes": path.stat().st_size, "sha256": sha256_file(path)}


def load(path: Path) -> dict:
    if not path.exists():
        sys.exit(f"{path}: no chain file; run `init` first")
    return json.loads(path.read_text())


def save(path: Path, chain: dict) -> None:
    path.write_text(json.dumps(chain, indent=1) + "\n")


def hf_listing(model: str, revision: str) -> dict[str, dict]:
    """{file: {size, lfs_sha256 or None}} of one Hugging Face revision."""
    with urllib.request.urlopen(HF_API.format(model=model, revision=revision), timeout=60) as r:
        d = json.load(r)
    if d.get("sha") != revision:
        sys.exit(f"Hugging Face answered revision {d.get('sha')}, not {revision}")
    return {s["rfilename"]: {"size": s.get("size"), "lfs_sha256": (s.get("lfs") or {}).get("sha256")} for s in d["siblings"]}


def init(chain_path: Path, model: str, revision: str) -> dict:
    if len(revision) != 40 or any(c not in "0123456789abcdef" for c in revision):
        sys.exit("--revision is the 40-hex commit of the checkpoint, not a branch name")
    chain = {"model": model, "revision": revision, "checkpoint": [], "stages": [], "scores": {}, "expect": {}}
    save(chain_path, chain)
    return chain


def fetch(chain: dict, snapshot: Path, listing: dict[str, dict]) -> dict:
    """Hash every file of the snapshot. A file Hugging Face stores in LFS must equal the sha256 and the size it lists."""
    files = []
    for p in sorted(x for x in snapshot.rglob("*") if x.is_file() and ".cache" not in x.parts):
        name = p.relative_to(snapshot).as_posix()
        r = ref(p, name)
        want = listing.get(name)
        r["hf_size"] = want["size"] if want else None
        r["hf_lfs_sha256"] = want["lfs_sha256"] if want else None
        if want and want["lfs_sha256"] and want["lfs_sha256"] != r["sha256"]:
            sys.exit(f"{name}: sha256 {r['sha256']} differs from the {want['lfs_sha256']} Hugging Face lists for revision {chain['revision']}")
        if want and want["size"] is not None and want["size"] != r["bytes"]:
            sys.exit(f"{name}: {r['bytes']} bytes, Hugging Face lists {want['size']}")
        files.append(r)
    if not any(f["hf_lfs_sha256"] for f in files):
        sys.exit("no LFS file in the snapshot: nothing ties it to the revision")
    chain["checkpoint"] = files
    return chain


def record(chain: dict, stage: str, tool: str, inputs: list[Path], outputs: list[Path], fmt: str | None, release: bool,
           notes: str | None = None, prefix: str = "", named_inputs: list[tuple[str, Path]] | None = None) -> dict:
    """`prefix` goes before the file name of every output (`Q8_0/` for the score files of one format, which all have the same names);
    `named_inputs` are (name, file) pairs for inputs whose file names repeat (the per-format `mmlu.samples.jsonl`), recorded under that name."""
    ins = [ref(p) for p in inputs] + [ref(p, name) for name, p in (named_inputs or [])]
    outs = [ref(p, prefix + p.name) for p in outputs]
    if not ins or not outs:
        sys.exit("a stage has at least one input and one output")
    entry = {"stage": stage, "tool": tool, "inputs": ins, "outputs": outs, "release": release}
    if fmt:
        entry["format"] = fmt
    if notes:
        entry["notes"] = notes
    chain["stages"].append(entry)
    return chain


def ingest_manifest(chain: dict, stage: str, tool: str, input_sha: str, manifest: dict, prefix: str, release: bool,
                    notes: str | None = None) -> dict:
    """A stage whose files are listed in a manifest written by the stage itself (the W8A16 notebook): {files: {name: {sha256, bytes}}}."""
    outs = [{"name": prefix + n, "bytes": v["bytes"], "sha256": v["sha256"]} for n, v in sorted(manifest["files"].items())]
    ckpt = next((f for f in chain["checkpoint"] if f["sha256"] == input_sha), None)
    if ckpt is None:
        sys.exit(f"--input-sha {input_sha} is not a file of the checkpoint")
    entry = {"stage": stage, "tool": tool, "inputs": [{"name": ckpt["name"], "bytes": ckpt["bytes"], "sha256": ckpt["sha256"]}], "outputs": outs,
             "release": release, "outputs_listed_by": "the stage's own manifest, not re-hashed here"}
    if notes:
        entry["notes"] = notes
    chain["stages"].append(entry)
    return chain


def attach(chain: dict, key: str, data: dict) -> dict:
    """Scores travel with the hashes: a small JSON (a table, a summary) under `scores[key]`; large per-item files are recorded as stage outputs instead."""
    if key in chain["scores"]:
        sys.exit(f"scores[{key}] exists already")
    chain["scores"][key] = data
    return chain


def problems(chain: dict, files_dir: Path | None = None, expect: dict[str, str] | None = None, only_present: bool = False) -> list[str]:
    out: list[str] = []
    known = {f["sha256"]: f"checkpoint {f['name']}" for f in chain["checkpoint"]}
    if not chain["checkpoint"]:
        out.append("no checkpoint files recorded (`fetch`)")
    for f in chain["checkpoint"]:
        if f.get("hf_lfs_sha256") and f["hf_lfs_sha256"] != f["sha256"]:
            out.append(f"checkpoint {f['name']}: sha256 differs from the one Hugging Face lists")
    seen_outputs: dict[str, str] = {}
    for i, s in enumerate(chain["stages"]):
        for r in s["inputs"]:
            if r["sha256"] not in known:
                out.append(f"stage {i} ({s['stage']}): input {r['name']} ({r['sha256'][:12]}) is not the output of an earlier stage or a checkpoint file")
        for r in s["outputs"]:
            # two files meant to be handed over (two GGUF formats) with the same bytes is a failed quantization; score files of two formats may
            # legitimately be identical (the same per-item outcomes), so only the release files are compared
            if s.get("release") and r["sha256"] in seen_outputs and r["name"] != seen_outputs[r["sha256"]]:
                out.append(f"stage {i} ({s['stage']}): output {r['name']} has the same sha256 as {seen_outputs[r['sha256']]}")
            if s.get("release"):
                seen_outputs[r["sha256"]] = r["name"]
            known[r["sha256"]] = f"{s['stage']} {r['name']}"
    if files_dir is not None:
        for s in chain["stages"]:
            if s.get("outputs_listed_by"):
                continue
            for r in s["outputs"]:
                p = files_dir / r["name"]
                if not p.exists():
                    if not only_present:           # a quantized GGUF is deleted after it is scored: its hash stays in the chain
                        out.append(f"{p} is missing")
                elif sha256_file(p) != r["sha256"]:
                    out.append(f"{p}: sha256 differs from chain.json")
    for name, want in (expect or {}).items():
        have = [r["sha256"] for s in chain["stages"] for r in s["outputs"] if r["name"] == name]
        if not have:
            out.append(f"--expect {name}: no such output")
        elif want not in have:
            out.append(f"--expect {name}: chain has {have[-1]}, expected {want}")
    return out


def release(chain: dict, kept: list[str] | None = None, kept_in: str | None = None) -> dict:
    names = {r["name"] for s in chain["stages"] if s.get("release") for r in s["outputs"]}
    unknown = sorted(set(kept or []) - names)
    if unknown:
        sys.exit(f"--kept names that are not release files of the chain: {unknown}")
    files = []
    for s in chain["stages"]:
        if not s.get("release"):
            continue
        for r in s["outputs"]:
            f = {"file": r["name"], "stage": s["stage"], "format": s.get("format"), "bytes": r["bytes"], "sha256": r["sha256"],
                 "built_from": [i["sha256"] for i in s["inputs"]], "tool": s["tool"]}
            if kept is not None:
                f["kept"] = r["name"] in kept
            files.append(f)
    out = {"model": chain["model"], "revision": chain["revision"],
            "checkpoint": [{"file": f["name"], "bytes": f["bytes"], "sha256": f["sha256"]} for f in chain["checkpoint"] if f.get("hf_lfs_sha256")],
            "files": files, "scores": chain.get("scores", {})}
    if kept is not None:
        out["kept_in"] = kept_in
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("init", "fetch", "record", "ingest", "attach", "verify", "release"):
        p = sub.add_parser(name); p.add_argument("--chain", required=True, type=Path)
        if name == "init":
            p.add_argument("--model", required=True); p.add_argument("--revision", required=True)
        if name == "fetch":
            p.add_argument("--dir", required=True, type=Path)
        if name == "record":
            p.add_argument("--stage", required=True); p.add_argument("--tool", required=True)
            p.add_argument("--input", action="append", type=Path, default=[]); p.add_argument("--input-as", action="append", nargs=2, metavar=("NAME", "FILE"), default=[])
            p.add_argument("--output", action="append", type=Path, required=True)
            p.add_argument("--format"); p.add_argument("--release", action="store_true"); p.add_argument("--notes"); p.add_argument("--prefix", default="")
        if name == "ingest":
            p.add_argument("--stage", required=True); p.add_argument("--tool", required=True); p.add_argument("--input-sha", required=True)
            p.add_argument("--manifest", required=True, type=Path); p.add_argument("--prefix", default=""); p.add_argument("--release", action="store_true")
            p.add_argument("--notes")
        if name == "attach":
            p.add_argument("--key", required=True); p.add_argument("--json", required=True, type=Path)
        if name == "verify":
            p.add_argument("--files", type=Path); p.add_argument("--only-present", action="store_true"); p.add_argument("--expect", action="append", default=[], metavar="NAME=SHA256")
        if name == "release":
            p.add_argument("--out", required=True, type=Path); p.add_argument("--kept", action="append"); p.add_argument("--kept-in")
    a = ap.parse_args()
    if a.cmd == "init":
        init(a.chain, a.model, a.revision); print("wrote", a.chain); return 0
    chain = load(a.chain)
    if a.cmd == "fetch":
        fetch(chain, a.dir, hf_listing(chain["model"], chain["revision"]))
    elif a.cmd == "record":
        record(chain, a.stage, a.tool, a.input, a.output, a.format, a.release, a.notes, a.prefix, [(n, Path(f)) for n, f in a.input_as])
    elif a.cmd == "ingest":
        ingest_manifest(chain, a.stage, a.tool, a.input_sha, json.loads(a.manifest.read_text()), a.prefix, a.release, a.notes)
    elif a.cmd == "attach":
        attach(chain, a.key, json.loads(a.json.read_text()))
    elif a.cmd == "verify":
        exp = dict(e.split("=", 1) for e in a.expect)
        bad = problems(chain, a.files, exp, a.only_present)
        for b in bad:
            print("FAIL:", b)
        print(f"{len(chain['stages'])} stages, {sum(len(s['outputs']) for s in chain['stages'])} outputs: " + ("the chain holds" if not bad else f"{len(bad)} problem(s)"))
        return 1 if bad else 0
    elif a.cmd == "release":
        bad = problems(chain)
        if bad:
            sys.exit("the chain does not verify, no release.json: " + "; ".join(bad))
        a.out.write_text(json.dumps(release(chain, a.kept, a.kept_in), indent=1) + "\n"); print("wrote", a.out); return 0
    save(a.chain, chain)
    print(f"{a.cmd}: ok, {a.chain} has {len(chain['stages'])} stage(s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
