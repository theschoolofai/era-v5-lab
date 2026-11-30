#!/usr/bin/env python3
"""Download the pinned GGUF files with hf_hub_download (unauthenticated) and record bytes and sha256 in <out>/files.json.
The first two are the files of Part A (A1-A3); the last two are the follow-ups (V1 variable-loop research model, N1 NVFP4).
    python download.py --out <model dir> [--only NAME ...]"""
import argparse, hashlib, json, os
from huggingface_hub import hf_hub_download
FILES = [
 ("ggml-org/Inkling-2-Mini-GGUF", "0bdc580634ceac4c4d921f452777bf44228de9af", "Inkling-2-Mini-IQ4_NL.gguf"),
 ("unsloth/Inkling-2-Mini-GGUF", "8078d149286eec7193795413b9e0643da6d11fa1", "dspark-Inkling-2-Mini-Q8_0.gguf"),
 ("ggml-org/TML-d24-varloop-research-GGUF", "7af7f5e17b57395455bd8a37d8cfefa98824ca6e", "TML-d24-varloop-research-IQ4_NL.gguf"),
 ("ggml-org/Inkling-2-Mini-GGUF", "0bdc580634ceac4c4d921f452777bf44228de9af", "Inkling-2-Mini-NVFP4.gguf"),
]
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""): h.update(b)
    return h.hexdigest()
ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True, help="model directory")
ap.add_argument("--only", nargs="*", default=None, help="file names to download (default: all four)")
a = ap.parse_args()
res = []
for repo, rev, fn in FILES:
    if a.only and fn not in a.only: continue
    p = hf_hub_download(repo, fn, revision=rev, local_dir=a.out)
    res.append(dict(repo=repo, revision=rev, file=fn, bytes=os.path.getsize(p), sha256=sha(p)))
    print(res[-1], flush=True)
os.makedirs(a.out, exist_ok=True)
json.dump(res, open(os.path.join(a.out, "files.json"), "w"), indent=1)
