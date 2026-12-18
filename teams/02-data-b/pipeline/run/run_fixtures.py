"""Test fixtures for the run glue: a real sealed queue (the registry's admission.seal), a real verify sample (Data A's verify_sample.plan) and bundles.

These build the same objects make-queue builds, with tiny local content, so the tests exercise the real validators and not stand-ins.
"""
import hashlib
import io
import json
import sys
import tarfile
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "registry"))
sys.path.insert(0, str(HERE.parents[2] / "01-data-a" / "pipeline"))
import admission  # noqa: E402
import verify_sample  # noqa: E402

HEX = "a" * 64


def entry(pack, name, worker="shared", size=5, url_base="https://example.invalid"):
    return {"part": f"{pack}--{name}", "claim_file": name, "pack": pack, "worker": worker, "split": "train",
            "files": [{"name": name, "sha256": hashlib.sha256(name.encode()).hexdigest(), "url": f"{url_base}/{pack}/{name}", "bytes": size}]}


def materialization(pack, parts, supply_files=None, fraction=1.0):
    """The record make-queue --materialize puts in the sealed admission for `pack` (here: the queue is the selection)."""
    files = {(f.get("url"), f["sha256"]): int(f["bytes"]) for p in parts for f in p["files"]}
    sel_bytes = sum(files.values())
    n = supply_files or len(files)
    return {"unit": "stored source bytes", "cap_tokens_b": 1.0, "supply_tokens_b": 1.0 / fraction, "fraction": fraction, "supply_files": n, "supply_bytes": sel_bytes * n // max(1, len(files)),
            "limit_bytes": sel_bytes, "selected_files": len(files), "selected_bytes": sel_bytes, "overshoot_bytes": 0, "selection": "list order"}


def sealed_pack(pack, names=("one.parquet", "two.parquet"), worker="shared", inputs=None, url_base="https://example.invalid", materialize=True):
    """(queue_bytes, admission_bytes, sample_bytes) of a sealed queue of `pack`."""
    parts = [entry(pack, n, worker, url_base=url_base) for n in names]
    if materialize and "materialization" not in (inputs or {}):
        inputs = dict(inputs or {}, materialization={pack: materialization(pack, parts)})
    base = {"schema": admission.SCHEMA, "packs": {pack: {"dataset": pack, "cap_tokens_b": 1.0, "ceiling_tokens": None, "decision": "CORE"}},
            "parts": {}, "allocation": None, "inputs": {}, "parent": None, "pilot_ledger_id": None}
    base["digest"] = admission.manifest_digest(base)
    sealed = admission.seal(base, parts, allocation={"policy": "test"}, inputs=inputs)
    for p in parts:
        p["admission"] = sealed["digest"]
    queue = "".join(json.dumps(p, sort_keys=True) + "\n" for p in parts).encode()
    adm = (json.dumps(sealed, indent=1, sort_keys=True) + "\n").encode()
    with tempfile.TemporaryDirectory() as td:
        qpath = Path(td) / "queue.jsonl"
        qpath.write_bytes(queue)
        sample = (json.dumps(verify_sample.plan(qpath), indent=1) + "\n").encode()
    return queue, adm, sample


def write_bundle(path, packs, extra_members=None):
    """packs: {pack: (queue, admission, sample)} -> a control bundle tgz; PACKS.txt lists them in order."""
    with tarfile.open(path, "w:gz") as t:
        def add(name, data):
            i = tarfile.TarInfo(name)
            i.size = len(data)
            t.addfile(i, io.BytesIO(data))
        add("control/PACKS.txt", ("\n".join(packs) + ("\n" if packs else "")).encode())
        for p, (q, a, s) in packs.items():
            add(f"control/{p}/queue.jsonl", q)
            add(f"control/{p}/queue.jsonl.admission.json", a)
            add(f"control/{p}/verify_sample.json", s)
        for n, d in (extra_members or {}).items():
            add(n, d)
    return Path(path)
