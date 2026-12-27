r"""Count-only F2 and canary evidence for the delivered RL math pool, tied to the parquet's sha256.

    python -s teams/01-data-a/post_training/tools/f2_evidence.py <build out dir> <evidence.json>

Reads the build's summary.json, checks that rl_math_pool_v1.parquet and rl_math_pool_v1_text.parquet (the audit
projection: doc_id, text = question + "\n\n" + answer) have the sha256 it records, then runs Team 9's formal tools on
the projection, unchanged, exactly as written in "commands" below (it stops unless F2 used the agreed full set,
fingerprints v2 2826a3b8…, and both tools checked every row):
  decontam_check.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2 --max-items 100000
  canary_scan.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2
and writes <evidence.json>: the two files' sha256, the commands, the tools' sha256, and from their output the set
sha256, docs checked, docs flagged (with doc_ids and benchmark item ids only, never text) and canary hits. It stops if
a tool fails, or if the docs they report checking are not the pool's rows.

Exit code (the evidence report is kept in every case where it is written):
  0  the report is written, F2 flagged 0 docs and the canary scan found 0 hits
  1  the report is written, and F2 flagged more than 0 docs or the canary scan found more than 0 hits (one line on
     stderr says which and how many; this is canary_scan.py's own convention of 1 on a hit)
  2  stopped, nothing written: a tool failed, the files are not the ones summary.json records, F2 did not use the
     agreed full set, the tools did not check the pool's rows, their output could not be read or does not agree with
     itself (flagged lines vs the summary count; canary_scan's exit code vs its counts), or any other error (missing
     input, wrong arguments, a file that cannot be written)
So a caller can tell "there are hits" (1, read the report) from "the check itself is broken" (2).
"""
import hashlib, json, re, subprocess, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
D = REPO / "teams" / "09-evaluation" / "decontam"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


F2_SET_SHA256 = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"  # fingerprints v2, full set


def stop(msg):
    """Print msg to stderr and exit 2: stopped, nothing written (exit 1 is reserved for F2 or canary hits)."""
    print(msg, file=sys.stderr)
    sys.exit(2)


def run(cmd, ok=(0,)):
    """The finished process; stops unless its exit code is in ok (decontam_check: 0; canary_scan: 0, or 1 on a hit)."""
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if r.returncode not in ok:
        stop(f"{' '.join(cmd)} failed ({r.returncode}): {r.stderr[-500:]}")
    return r


def parse_f2(stderr, stdout):
    m = re.search(r"set_sha256 ([0-9a-f]{64}) \((.+?)\)", stderr)
    d = re.search(r"docs (\d+) flagged (\d+) .*?by benchmark (\{.*\})", stderr)
    if not (m and d):
        stop("could not read decontam_check's summary line")
    flagged = [json.loads(line) for line in stdout.splitlines() if line.strip()]
    if len(flagged) != int(d.group(2)):
        stop(f"decontam_check printed {len(flagged)} flagged doc(s), its summary says {d.group(2)}")
    return {"set_sha256": m.group(1), "scope": m.group(2), "docs": int(d.group(1)), "flagged": int(d.group(2)),
            "by_benchmark": json.loads(d.group(3).replace("'", '"')),
            "flagged_docs": [{"doc_id": f["doc_id"],
                              "item_ids": [h["item"] for h in f.get("hits", [])]}
                             for f in flagged]}


def parse_canary(stderr, stdout):
    c = re.search(r"canaries (\d+) from (.+)", stderr)
    d = re.search(r"docs (\d+) with_canary (\d+) hits (\d+)", stderr)
    if not (c and d):
        stop("could not read canary_scan's summary lines")
    return {"canaries": int(c.group(1)), "canary_sources": [s.strip() for s in c.group(2).split(",")],
            "docs": int(d.group(1)), "docs_with_canary": int(d.group(2)), "hits": int(d.group(3)),
            "hit_doc_ids": [json.loads(line).get("doc_id") for line in stdout.splitlines() if line.strip()]}


def main(argv=None):
    out_dir, evidence = (Path(x) for x in (argv or sys.argv[1:]))
    s = json.loads((out_dir / "summary.json").read_text())
    pool, proj = out_dir / "rl_math_pool_v1.parquet", out_dir / "rl_math_pool_v1_text.parquet"
    if sha256(pool) != s["parquet_sha256"] or sha256(proj) != s["audit_text_parquet_sha256"]:
        stop(f"{out_dir}: the files are not the ones summary.json records")
    fingerprints = str(REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    f2_cmd = [sys.executable, "-s", str(D / "decontam_check.py"), str(proj), "--fingerprints", fingerprints,
              "--max-items", "100000"]
    canary_cmd = [sys.executable, "-s", str(D / "canary_scan.py"), str(proj), "--fingerprints", fingerprints]
    f2 = run(f2_cmd)
    canary = run(canary_cmd, ok=(0, 1))
    f2r, cr = parse_f2(f2.stderr, f2.stdout), parse_canary(canary.stderr, canary.stdout)
    canary_hit = bool(cr["hits"] or cr["docs_with_canary"])
    if canary_hit != (canary.returncode == 1):  # canary_scan exits 1 exactly when it reports a hit
        stop(f"canary_scan exited {canary.returncode} but reports {cr['hits']} hit(s) in {cr['docs_with_canary']} doc(s)")
    if f2r["docs"] != s["rows"] or cr["docs"] != s["rows"]:
        stop(f"the tools checked {f2r['docs']} and {cr['docs']} docs, the pool has {s['rows']}")
    if f2r["scope"] != "full set" or f2r["set_sha256"] != F2_SET_SHA256:
        stop(f"F2 ran with {f2r['scope']} {f2r['set_sha256']}, not the agreed full set {F2_SET_SHA256}")
    rel = lambda p: str(Path(p).resolve().relative_to(REPO)) if REPO in Path(p).resolve().parents else Path(p).name
    ev = {
        "pack_id": s["pack_id"], "rows": s["rows"],
        "parquet": {"file": pool.name, "sha256": s["parquet_sha256"]},
        "audit_projection": {"file": proj.name, "sha256": s["audit_text_parquet_sha256"],
                             "columns": ["doc_id", "text"], "text": "question + \"\\n\\n\" + answer"},
        "commands": [
            "python -s teams/09-evaluation/decontam/decontam_check.py <out>/rl_math_pool_v1_text.parquet --fingerprints teams/09-evaluation/fingerprints/v2 --max-items 100000",
            "python -s teams/09-evaluation/decontam/canary_scan.py <out>/rl_math_pool_v1_text.parquet --fingerprints teams/09-evaluation/fingerprints/v2",
        ],
        "tools_sha256": {rel(p): sha256(p) for p in (D / "decontam_check.py", D / "canary_scan.py", D / "fpset.py")},
        "f2": f2r, "canary": cr,
        "drop_list_sha256": s.get("drop_list_sha256"), "f2_set_sha256_in_build": s.get("f2_set_sha256"),
    }
    evidence.write_text(json.dumps(ev, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"rows": ev["rows"], "f2_flagged": f2r["flagged"], "set": f2r["set_sha256"][:8],
                      "canary_hits": cr["hits"], "parquet": s["parquet_sha256"][:8]}))
    if f2r["flagged"] or canary_hit:
        print(f"HITS: F2 flagged {f2r['flagged']} docs, canary scan found {cr['hits']} hits "
              f"({cr['docs_with_canary']} docs); the report is written to {evidence}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    try:
        code = main()
    except Exception as e:  # a crash means "stopped" (2), never "hits" (1)
        stop(f"stopped: {type(e).__name__}: {e}")
    sys.exit(code)
