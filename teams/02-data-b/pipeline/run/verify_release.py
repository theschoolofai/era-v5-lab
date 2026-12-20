#!/usr/bin/env python3
"""verify_release.py - the first thing a node runs, from a pinned copy (stdlib only). It refuses a node that holds anything but the intended release (FL-009).

The trust chain: the user data (written by the launcher) pins the sha256 of THIS file and of the run manifest. This file checks the manifest against that
pin and against its own digest, then checks every fetched archive against the identities the manifest holds. Nothing fetched is extracted or run before it passes.

  verify_release.py manifest --file M --trusted-sha256 S --region east|west
  verify_release.py archives --file M --code code.tgz --control control.tgz --dictionary dict.tgz --region east|west
  verify_release.py env --file M --region east|west                    # shell `export` lines for the identities the worker scripts read
  verify_release.py runtime --file M --requirements code/teams/01-data-a/pipeline/requirements_worker_top1m.lock.txt
  verify_release.py config --file M --root code                       # cfg/clean.json under RUN_OF_RECORD exists and is the manifest's clean_config_sha256
  verify_release.py imports --file M --root code --python VENV/bin/python   # the native shard reader (teams/06-performance dataio.loader) and the worker libraries import in the LOCKED worker environment
  verify_release.py stages --file M --root code --region east|west     # every stage file of every pack of the region renders: its cleaner config exists and matches

Exit 0: all checks passed. Exit 1: a mismatch (the line says which). A node that exits 1 here must record the failure and shut down; it must not go on.
"""
import argparse
import hashlib
import json
import re
import shlex
import sys
from pathlib import Path

SCHEMA = "era-run-manifest/1"
HEX64 = re.compile(r"[0-9a-f]{64}")
HEX40 = re.compile(r"[0-9a-f]{40}")
# the pinned cleaner configuration folder (cfg/clean.json), relative to the code root. NOT the run id: RUN_ID labels the run, RUN_OF_RECORD names this folder (review FL-001).
RUN_OF_RECORD = "teams/01-data-a/jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"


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
    for k in ("code_sha256", "dictionary_sha256", "dictionary_archive_sha256", "encoder_sha256", "byte_table_sha256", "cleaner_sha256", "clean_config_sha256", "requirements_sha256"):
        if not HEX64.fullmatch(str(ids.get(k) or "")):
            raise SystemExit(f"FAIL identity {k} is missing or not sha256")
    if not HEX40.fullmatch(m.get("code_commit") or ""):
        raise SystemExit("FAIL the manifest has no 40-hex code commit")
    return m


def need(label, got, want):
    if got != want:
        raise SystemExit(f"FAIL {label}: sha256 {got[:12]} is not the manifest's {want[:12]}")
    print(f"ok {label} {got[:12]}")


def check_config(m, root):
    """The pinned cleaner configuration exists under the code root and is the manifest's file (FL-001)."""
    f = Path(root) / RUN_OF_RECORD / "cfg" / "clean.json"
    if not f.is_file():
        raise SystemExit(f"FAIL the pinned cleaner configuration {f} does not exist")
    need("cleaner configuration cfg/clean.json", sha256_file(f), m["identities"]["clean_config_sha256"])
    return 0


def check_imports(root, python):
    """The worker imports teams/06-performance/dataio/loader.py through shard_writer.py. It must be IN the release archive and import in the worker's own (locked) environment, with the
    libraries the writer and the finisher use: found out before the first part, not after a paid hour (review a91c74fc)."""
    import subprocess
    root = Path(root).resolve()
    for need in ("teams/06-performance/dataio/loader.py", "teams/04-ke2/txt_pieces/txt_to_part.py", "teams/04-ke2/txt_pieces/txt_pieces.py"):
        if not (root / need).is_file():
            raise SystemExit(f"FAIL {need} is not in the release archive")
    code = ("import sys; sys.path[:0] = [sys.argv[1] + '/teams/06-performance']; import numpy, pyarrow, tokenizers; "
            "from dataio.loader import open_shard, MAGIC, VERSION, HEADER_BYTES; assert (MAGIC, VERSION, HEADER_BYTES) == (20261025, 2, 1024); "
            "sys.path[:0] = [sys.argv[1] + '/teams/04-ke2/txt_pieces', sys.argv[1] + '/teams/02-data-b/pipeline', sys.argv[1] + '/teams/02-data-b/registry']; "
            "import txt_to_part, txt_pieces; print('ok imports')")
    r = subprocess.run([python, "-I", "-c", code, str(root)], capture_output=True, text=True)
    if r.returncode != 0:
        raise SystemExit("FAIL the worker environment cannot import the native shard reader or its libraries: " + (r.stderr.strip().splitlines() or ["?"])[-1])
    print(r.stdout.strip())
    return 0


def rendered_by_start_workers(root):
    """The <NAME> placeholders start_workers.sh fills in when it renders a stage file on the node (read from the script itself)."""
    sw = Path(root) / "teams/02-data-b/pipeline/start_workers.sh"
    try:
        return set(re.findall(r'"<([A-Z][A-Z_0-9]+)>"', sw.read_text(encoding="utf-8")))
    except OSError:
        return set()


def check_stages(m, root, region):
    """Render every stage template of the region's packs the way start_workers.sh does (<RUN> is RUN_OF_RECORD) and check that every file the commands name
    that ends in clean.json exists and is the pinned one, and that no <...> value is left. Offline: nothing is acquired. (FL-001 acceptance)"""
    root = Path(root)
    check_config(m, root)
    bad = []
    packs = sorted(p for p, v in m["packs"].items() if region is None or v["region"] == region)
    for pack in packs:
        st = root / "teams/02-data-b/pipeline/stages_packs" / f"stages_top1m_{pack}.json"
        if not st.is_file():
            bad.append(f"{pack}: no stage file")
            continue
        text = st.read_text(encoding="utf-8").replace("<RUN>", RUN_OF_RECORD)
        left = sorted(set(re.findall(r"<([A-Z][A-Z_0-9]+)>", text)) - rendered_by_start_workers(root))     # Data 12 review: a placeholder nobody renders would fail later, on the node
        if left:
            bad.append(f"{pack}: unrendered placeholder(s) {left} in the stage file")
        spec = json.loads(text)
        for s in spec["stages"]:
            for arg in s["cmd"]:
                if arg.startswith("teams/") and arg.endswith(".py") and not (root / arg).is_file():
                    bad.append(f"{pack}: the stage entry point {arg} is not in the release archive")      # review ce28edf1: every referenced script must exist, not only the cleaner config
                elif arg.endswith("clean.json") and not (root / arg).is_file():
                    bad.append(f"{pack}: {arg} does not exist")
                elif arg.endswith("clean.json") and sha256_file(root / arg) != m["identities"]["clean_config_sha256"]:
                    bad.append(f"{pack}: {arg} is not the pinned cleaner configuration")
    if bad:
        raise SystemExit("FAIL " + "; ".join(bad[:10]) + (f" (+{len(bad) - 10} more)" if len(bad) > 10 else ""))
    print(f"ok stages {len(packs)} packs render with the pinned cleaner configuration")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["manifest", "archives", "env", "runtime", "config", "stages", "imports"])
    ap.add_argument("--file", required=True)
    ap.add_argument("--trusted-sha256")
    ap.add_argument("--region", choices=["east", "west"])
    ap.add_argument("--code")
    ap.add_argument("--control")
    ap.add_argument("--dictionary")
    ap.add_argument("--requirements")
    ap.add_argument("--root")
    ap.add_argument("--python")
    a = ap.parse_args(argv)
    m = load(a.file, a.trusted_sha256)       # the trusted digest pins EVERY subcommand, not only `manifest`
    if a.cmd == "manifest":
        if a.region not in (m["control_sha256"] or {}):
            raise SystemExit(f"FAIL the manifest has no control bundle for {a.region}")
        print(f"ok manifest {m['digest'][:12]} run {m['run_id']} commit {m['code_commit'][:12]} packs {m['totals']['packs']}")
    elif a.cmd == "archives":
        need("code archive", sha256_file(a.code), m["identities"]["code_sha256"])
        need(f"control bundle {a.region}", sha256_file(a.control), m["control_sha256"][a.region])
        need("dictionary archive", sha256_file(a.dictionary), m["identities"]["dictionary_archive_sha256"])
    elif a.cmd == "config":
        return check_config(m, a.root)
    elif a.cmd == "imports":
        return check_imports(a.root, a.python or sys.executable)
    elif a.cmd == "stages":
        return check_stages(m, a.root, a.region)
    elif a.cmd == "runtime":
        need("runtime requirements file", sha256_file(a.requirements), m["identities"]["requirements_sha256"])
    else:
        i = m["identities"]
        for k, v in (("RUN_ID", m["run_id"]), ("RUN_OF_RECORD", RUN_OF_RECORD), ("CLEAN_CONFIG_SHA256", i["clean_config_sha256"]), ("SCRIPT_COMMIT", m["code_commit"]), ("DICTIONARY_SHA256", i["dictionary_sha256"]),
                     ("BYTE_TABLE_SHA256", i["byte_table_sha256"]), ("ENCODER_SHA256", i["encoder_sha256"]), ("CLEANER_SHA256", i["cleaner_sha256"]),
                     ("MANIFEST_DIGEST", m["digest"])):
            print(f"export {k}={shlex.quote(v)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
