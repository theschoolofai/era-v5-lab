#!/usr/bin/env python3
"""verify_release.py - the first thing a node runs, from a pinned copy (stdlib only). It refuses a node that holds anything but the intended release (FL-009).

The trust chain: the user data (written by the launcher) pins the sha256 of THIS file and of the run manifest. This file checks the manifest against that
pin and against its own digest, then checks every fetched archive against the identities the manifest holds. Nothing fetched is extracted or run before it passes.

  verify_release.py manifest --file M --trusted-sha256 S --region east|west
  verify_release.py archives --file M --code code.tgz --control control.tgz --dictionary dict.tgz --region east|west
  verify_release.py env --file M --region east|west                    # shell `export` lines for the identities the worker scripts read
  verify_release.py runtime --file M --requirements code/teams/01-data-a/pipeline/requirements_worker_top1m.lock.txt

Exit 0: all checks passed. Exit 1: a mismatch (the line says which). A node that exits 1 here must record the failure and shut down; it must not go on.
"""
import argparse
import hashlib
import json
import re
import shlex
import sys

SCHEMA = "era-run-manifest/1"
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def digest_of(m):
    body = {k: v for k, v in m.items() if k != "digest"}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8")).hexdigest()


def load(path, trusted=None):
    if trusted is not None and sha256_file(path) != trusted:
        raise SystemExit(f"FAIL manifest file sha256 {sha256_file(path)[:12]} is not the pinned {trusted[:12]}")
    m = json.load(open(path, encoding="utf-8"))
    if m.get("schema") != SCHEMA or m.get("digest") != digest_of(m):
        raise SystemExit("FAIL the manifest is not an era-run-manifest/1 with a matching digest")
    ids = m.get("identities") or {}
    for k in ("code_sha256", "dictionary_sha256", "dictionary_archive_sha256", "encoder_sha256", "byte_table_sha256", "cleaner_sha256", "requirements_sha256"):
        if not HEX64.fullmatch(str(ids.get(k) or "")):
            raise SystemExit(f"FAIL identity {k} is missing or not sha256")
    if not HEX40.fullmatch(m.get("code_commit") or ""):
        raise SystemExit("FAIL the manifest has no 40-hex code commit")
    return m


def need(label, got, want):
    if got != want:
        raise SystemExit(f"FAIL {label}: sha256 {got[:12]} is not the manifest's {want[:12]}")
    print(f"ok {label} {got[:12]}")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["manifest", "archives", "env", "runtime"])
    ap.add_argument("--file", required=True)
    ap.add_argument("--trusted-sha256")
    ap.add_argument("--region", choices=["east", "west"])
    ap.add_argument("--code")
    ap.add_argument("--control")
    ap.add_argument("--dictionary")
    ap.add_argument("--requirements")
    a = ap.parse_args(argv)
    m = load(a.file, a.trusted_sha256 if a.cmd == "manifest" else None)
    if a.cmd == "manifest":
        if a.region not in (m["control_sha256"] or {}):
            raise SystemExit(f"FAIL the manifest has no control bundle for {a.region}")
        print(f"ok manifest {m['digest'][:12]} run {m['run_id']} commit {m['code_commit'][:12]} packs {m['totals']['packs']}")
    elif a.cmd == "archives":
        need("code archive", sha256_file(a.code), m["identities"]["code_sha256"])
        need(f"control bundle {a.region}", sha256_file(a.control), m["control_sha256"][a.region])
        need("dictionary archive", sha256_file(a.dictionary), m["identities"]["dictionary_archive_sha256"])
    elif a.cmd == "runtime":
        need("runtime requirements file", sha256_file(a.requirements), m["identities"]["requirements_sha256"])
    else:
        i = m["identities"]
        for k, v in (("RUN", m["run_id"]), ("RUN_ID", m["run_id"]), ("SCRIPT_COMMIT", m["code_commit"]), ("DICTIONARY_SHA256", i["dictionary_sha256"]),
                     ("BYTE_TABLE_SHA256", i["byte_table_sha256"]), ("ENCODER_SHA256", i["encoder_sha256"]), ("CLEANER_SHA256", i["cleaner_sha256"]),
                     ("MANIFEST_DIGEST", m["digest"])):
            print(f"export {k}={shlex.quote(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
