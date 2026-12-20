"""acquisition.py - the receipt that binds a LOCAL copy of a source to the exact bytes of a pinned Hub commit (review POST-011).

Without a receipt, G10_LOCAL_ROOT accepted any file at <root>/<dataset>/<path>: a missing file fell back to the network, an extra file could change a glob, a same-length edit went
unnoticed, and the output still claimed the pinned commit. With a receipt:
  - local mode needs G10_ACQ_RECEIPT; a dataset or file that is not in it is refused (never read from the Hub, never taken from the folder);
  - the file list of a glob comes from the RECEIPT, so a missing or extra local file cannot change the selection;
  - the size and sha256 of a file are checked, once per process, before its first row is read: a same-length modified file is refused;
  - the receipt's commit must equal the commit the converter pins, and a transformation (for example a trace scrub) is part of the receipt, so the output names it.

  acquisition.py make   --root R --dataset D --commit C40 --files a,b,c [--transform JSON] --out receipt.json   (adds to an existing receipt)
  acquisition.py verify --root R --receipt receipt.json
Receipt: {"schema": "era-acquisition/1", "datasets": {D: {"commit": C40, "files": {path: {"size": n, "sha256": hex}}, "transform": {...} | null}}}
"""
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

SCHEMA = "era-acquisition/1"
HEX40 = re.compile(r"[0-9a-f]{40}")
HEX64 = re.compile(r"[0-9a-f]{64}")


class AcquisitionRefused(SystemExit):
    pass


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def make(root, dataset, commit, files, transform=None, existing=None):
    if not HEX40.fullmatch(commit or ""):
        raise AcquisitionRefused("the commit must be 40 lowercase hex characters")
    rec = existing or {"schema": SCHEMA, "datasets": {}}
    entry = {"commit": commit, "files": {}, "transform": transform}
    for rel in files:
        f = Path(root) / dataset / rel
        if not f.is_file():
            raise AcquisitionRefused(f"{f} is not a file")
        entry["files"][rel] = {"size": f.stat().st_size, "sha256": sha256_file(f)}
    rec["datasets"][dataset] = entry
    return rec


def load(path):
    rec = json.loads(Path(path).read_text(encoding="utf-8"))
    if rec.get("schema") != SCHEMA or not isinstance(rec.get("datasets"), dict):
        raise AcquisitionRefused(f"{path} is not an {SCHEMA} receipt")
    for ds, e in rec["datasets"].items():
        if not HEX40.fullmatch(e.get("commit", "")) or not e.get("files"):
            raise AcquisitionRefused(f"{path}: {ds} needs a 40-hex commit and a file list")
        for rel, v in e["files"].items():
            if not (isinstance(v.get("size"), int) and HEX64.fullmatch(v.get("sha256", ""))):
                raise AcquisitionRefused(f"{path}: {ds}/{rel} needs a size and a sha256")
    return rec


def make_for_tree(root, commits: dict, out, transform=None):
    """A receipt over every file under <root>/<dataset>/ for each dataset in `commits` ({dataset: commit}). For tests and for staging runs whose folder is the whole truth."""
    rec = None
    for ds, commit in commits.items():
        base = Path(root) / ds
        files = sorted(p.relative_to(base).as_posix() for p in base.rglob("*") if p.is_file() and not p.name.endswith(".ok"))
        rec = make(root, ds, commit, files, transform, rec)
    Path(out).write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return out


_VERIFIED = {}


def verify_file(root, dataset, rel, entry):
    """Check one file against the receipt, once per process."""
    key = (str(root), dataset, rel)
    if key in _VERIFIED:
        return
    f = Path(root) / dataset / rel
    want = entry["files"][rel]
    if not f.is_file():
        raise AcquisitionRefused(f"local mode: {dataset}/{rel} is in the receipt but not in {root}; local mode never falls back to the network")
    if f.stat().st_size != want["size"] or sha256_file(f) != want["sha256"]:
        raise AcquisitionRefused(f"local mode: {dataset}/{rel} does not match the acquisition receipt (size or sha256): it is not the bytes of the pinned commit")
    _VERIFIED[key] = True


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("make")
    m.add_argument("--root", required=True)
    m.add_argument("--dataset", required=True)
    m.add_argument("--commit", required=True)
    m.add_argument("--files", required=True)
    m.add_argument("--transform")
    m.add_argument("--out", required=True)
    v = sub.add_parser("verify")
    v.add_argument("--root", required=True)
    v.add_argument("--receipt", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "make":
        out = Path(a.out)
        rec = make(a.root, a.dataset, a.commit, [x for x in a.files.split(",") if x], json.loads(a.transform) if a.transform else None, load(out) if out.exists() else None)
        out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        print(f"{a.out}: {a.dataset} {len(rec['datasets'][a.dataset]['files'])} files at {a.commit[:12]}")
        return 0
    rec = load(a.receipt)
    for ds, e in rec["datasets"].items():
        for rel in e["files"]:
            verify_file(a.root, ds, rel, e)
    print(f"ok: {sum(len(e['files']) for e in rec['datasets'].values())} files match {a.receipt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
