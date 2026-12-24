"""acquired.py - a local input file of an RL builder must be a file of the acquisition receipt (review POST-011).

A builder given `--input data.parquet` used to read whatever was at that path. With ERA_ACQ_RECEIPT set (production: always), the file must be listed in the receipt
(teams/10-post-training/sft/acquisition.py) with the same size and sha256, and the receipt's commit is what the output records as the source revision. Without the variable the builder
runs as before and says so: the output's provenance then names no receipt. ERA_REQUIRE_ACQ=1 makes a missing receipt an error (the production launcher sets it).

  inputs(paths) -> {"receipt_sha256": hex|None, "files": [{"path", "dataset", "commit", "bytes", "sha256"}]}   (raises SystemExit on a file the receipt does not describe)
"""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def inputs(paths):
    paths = [Path(p) for p in paths if p]
    rp = os.environ.get("ERA_ACQ_RECEIPT")
    if not rp:
        if os.environ.get("ERA_REQUIRE_ACQ") == "1":
            raise SystemExit("ERA_REQUIRE_ACQ=1 but ERA_ACQ_RECEIPT is not set: a builder input must come with its acquisition receipt")
        return {"receipt_sha256": None, "files": [{"path": str(p), "bytes": p.stat().st_size, "sha256": None} for p in paths if p.is_file()]}
    import importlib.util
    spec = importlib.util.spec_from_file_location("era_acquisition", HERE.parent / "sft" / "acquisition.py")
    aq = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(aq)
    rec = aq.load(rp)
    index = {}
    for ds, e in rec["datasets"].items():
        for rel, v in e["files"].items():
            index.setdefault((v["size"], v["sha256"]), (ds, e["commit"], rel))
    out = []
    for p in paths:
        files = [q for q in ([p] if p.is_file() else sorted(x for x in p.rglob("*") if x.is_file()))]
        if not files:
            raise SystemExit(f"{p}: no input file")
        for f in files:
            key = (f.stat().st_size, _sha(f))
            if key not in index:
                raise SystemExit(f"{f}: not a file of the acquisition receipt {rp} (size or sha256 differs from every listed file)")
            ds, commit, rel = index[key]
            out.append({"path": str(f), "dataset": ds, "commit": commit, "receipt_path": rel, "bytes": key[0], "sha256": key[1]})
    import sys
    print(f"ACQUIRED receipt={_sha(rp)[:12]} files={len(out)} " + " ".join(sorted({f"{o['dataset']}@{o['commit'][:12]}" for o in out})), file=sys.stderr)
    return {"receipt_sha256": _sha(rp), "files": out}
