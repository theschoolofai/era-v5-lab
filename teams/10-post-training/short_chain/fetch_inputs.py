#!/usr/bin/env python3
"""Download and hash the inputs of the short chain: the model, Dolly-15k and the WikiText-2 test split, each at a pinned revision.

    python fetch_inputs.py --model Qwen/Qwen2.5-Coder-0.5B --revision <40 hex> --dolly-revision <40 hex> \\
        --wikitext-revision <40 hex> --out <dir>

Writes <dir>/model/ (config, tokenizer, weights), <dir>/dolly.jsonl, <dir>/wikitext_test.jsonl ({"text": ...} per line, the rows of the
test split that have at least 100 characters) and <dir>/inputs_manifest.json: for every file its size and sha256, the revision it came
from and its licence. The model's large files are checked against the sha256 that Hugging Face lists for that revision, and the run
stops if they differ. Licences are read from the Hugging Face cards at download time and recorded, not typed in.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, urllib.request
from pathlib import Path

API = "https://huggingface.co/api/{kind}/{repo}/revision/{rev}?blobs=true"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def listing(kind: str, repo: str, rev: str) -> dict:
    with urllib.request.urlopen(API.format(kind=kind, repo=repo, rev=rev), timeout=60) as r:
        d = json.load(r)
    if d.get("sha") != rev:
        sys.exit(f"{repo}: Hugging Face answered revision {d.get('sha')}, not {rev}")
    return d


def licence_of(d: dict):
    return (d.get("cardData") or {}).get("license")


def wiki_texts(rows: list[str], min_chars: int = 100) -> list[str]:
    return [t for t in rows if len(t.strip()) >= min_chars]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--revision", required=True)
    ap.add_argument("--dolly-revision", required=True); ap.add_argument("--wikitext-revision", required=True)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    for r in (a.revision, a.dolly_revision, a.wikitext_revision):
        if len(r) != 40 or any(c not in "0123456789abcdef" for c in r):
            sys.exit(f"{r!r} is not a 40-hex revision")
    from huggingface_hub import hf_hub_download, snapshot_download
    out = a.out; out.mkdir(parents=True, exist_ok=True)
    manifest: dict = {"files": {}}

    md = listing("models", a.model, a.revision)
    snapshot_download(a.model, revision=a.revision, local_dir=str(out / "model"),
                      allow_patterns=["*.json", "*.safetensors", "*.txt"])
    lfs = {s["rfilename"]: (s.get("lfs") or {}).get("sha256") for s in md["siblings"]}
    sizes = {s["rfilename"]: s.get("size") for s in md["siblings"]}
    checked = 0
    for p in sorted((out / "model").rglob("*")):
        if not p.is_file() or ".cache" in p.parts:
            continue
        name = p.relative_to(out / "model").as_posix()
        sha = sha256_file(p)
        if lfs.get(name) and lfs[name] != sha:
            sys.exit(f"{name}: sha256 {sha} differs from the {lfs[name]} Hugging Face lists for {a.model}@{a.revision}")
        if sizes.get(name) is not None and sizes[name] != p.stat().st_size:
            sys.exit(f"{name}: {p.stat().st_size} bytes, Hugging Face lists {sizes[name]}")
        checked += bool(lfs.get(name))
        manifest["files"][f"model/{name}"] = {"bytes": p.stat().st_size, "sha256": sha, "hf_lfs_checked": bool(lfs.get(name))}
    if not checked:
        sys.exit("no LFS file was checked: the model folder has no weights")
    manifest["model"] = {"repo": a.model, "revision": a.revision, "licence": licence_of(md)}

    dd = listing("datasets", "databricks/databricks-dolly-15k", a.dolly_revision)
    src = hf_hub_download("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl", repo_type="dataset", revision=a.dolly_revision)
    (out / "dolly.jsonl").write_bytes(Path(src).read_bytes())
    manifest["files"]["dolly.jsonl"] = {"bytes": (out / "dolly.jsonl").stat().st_size, "sha256": sha256_file(out / "dolly.jsonl")}
    manifest["dolly"] = {"repo": "databricks/databricks-dolly-15k", "revision": a.dolly_revision, "licence": licence_of(dd)}

    wd = listing("datasets", "Salesforce/wikitext", a.wikitext_revision)
    pq = hf_hub_download("Salesforce/wikitext", "wikitext-2-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", revision=a.wikitext_revision)
    import pyarrow.parquet as pa
    texts = wiki_texts(pa.read_table(pq).column("text").to_pylist())
    (out / "wikitext_test.jsonl").write_text("".join(json.dumps({"text": t}) + "\n" for t in texts), encoding="utf-8")
    manifest["files"]["wikitext_test.jsonl"] = {"bytes": (out / "wikitext_test.jsonl").stat().st_size, "sha256": sha256_file(out / "wikitext_test.jsonl"),
                                                "rows": len(texts)}
    manifest["wikitext"] = {"repo": "Salesforce/wikitext (wikitext-2-raw-v1, test)", "revision": a.wikitext_revision, "licence": licence_of(wd)}

    (out / "inputs_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("model", "dolly", "wikitext")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
