r"""Check a projection (doc_id, text) against Team 9's fingerprint set v3 (#909, merged); ids and counts only.

    python -s teams/01-data-a/post_training/tools/v3_check.py <export of #909> <commit> <projection.parquet> <out.json>

<export of #909>: a folder with teams/09-evaluation/decontam/ and teams/09-evaluation/fingerprints/v3/ at <commit>,
#909's merge commit b9419514 or a later main (for example `git archive <commit> teams/09-evaluation | tar -x -C
<folder>`, or the repository root itself when it is checked out at <commit>). Runs that folder's
decontam_check.py, unchanged, with --fingerprints <folder>/teams/09-evaluation/fingerprints/v3 --max-items 100000 on
the projection; stops unless the set's set_sha256 is V3_SET_SHA256, the scope is the full set and every doc was
checked. Writes the flagged doc_ids with their benchmark item ids, counts per benchmark, the projection's sha256, the
set sha256, the commit and the tool's sha256. v3 is not the pinned F2 set (spec_v1/f2_rule.py keeps v2); this is a
supplementary check, as the Kaggle MATH check is.
"""
import hashlib, json, re, subprocess, sys
from collections import Counter
from pathlib import Path

# v3 as merged (#909 at b9419514): 35 benchmarks. Before the merge it was 3f14c40a… (32 benchmarks); the merge added
# INCLUDE, IndicSentiment and IndicXParaphrase and left the other 32 byte-identical.
V3_SET_SHA256 = "db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def parse(stderr, stdout):
    m = re.search(r"fingerprints (\S+) set_sha256 ([0-9a-f]{64}) \((.+?)\)", stderr)
    d = re.search(r"docs (\d+) flagged (\d+) ", stderr)
    if not (m and d):
        sys.exit("could not read decontam_check's summary lines")
    flagged = [json.loads(x) for x in stdout.splitlines() if x.strip()]
    if len(flagged) != int(d.group(2)):
        sys.exit(f"{len(flagged)} flagged lines, the summary says {d.group(2)}")
    docs = sorted(({"doc_id": f["doc_id"], "item_ids": [h["item"] for h in f["hits"]]} for f in flagged),
                  key=lambda x: x["doc_id"])
    per = Counter(b for x in docs for b in {i.split(":")[0] for i in x["item_ids"]})
    return {"version": m.group(1), "set_sha256": m.group(2), "scope": m.group(3), "docs": int(d.group(1)),
            "flagged": int(d.group(2)), "docs_per_benchmark": dict(sorted(per.items())), "flagged_docs": docs}


def check_result(res, rows):
    """Stops unless the run used the pinned v3 set, the full set, and checked every one of the projection's rows."""
    wrong = []
    if res["set_sha256"] != V3_SET_SHA256:
        wrong.append(f"set_sha256 {res['set_sha256']} is not the pinned {V3_SET_SHA256}")
    if res["scope"] != "full set":
        wrong.append(f"scope is {res['scope']!r}, not the full set")
    if res["docs"] != rows:
        wrong.append(f"checked {res['docs']} of {rows} docs")
    if wrong:
        sys.exit(f"refused ({res['version']}): " + "; ".join(wrong))


def main(argv=None):
    export, commit, proj, out = (argv or sys.argv[1:])
    # Resolved here: the checker runs with cwd=export, where a relative path would point somewhere else.
    export, proj, out = Path(export).resolve(), Path(proj).resolve(), Path(out).resolve()
    tool = export / "teams" / "09-evaluation" / "decontam" / "decontam_check.py"
    fps = export / "teams" / "09-evaluation" / "fingerprints" / "v3"
    r = subprocess.run([sys.executable, "-s", str(tool), str(proj), "--fingerprints", str(fps), "--max-items", "100000"],
                       capture_output=True, text=True, cwd=export)
    if r.returncode != 0:
        sys.exit(f"decontam_check failed ({r.returncode}): {r.stderr[-500:]}")
    res = parse(r.stderr, r.stdout)
    import pyarrow.parquet as pq
    rows = pq.read_metadata(proj).num_rows
    check_result(res, rows)
    rec ={"what": "supplementary check against Team 9's fingerprint set v3 (#909, merged); not the pinned F2 set",
           "fingerprints": {"pr": 909, "commit": commit, **{k: res[k] for k in ("version", "set_sha256", "scope")}},
           "command": "python -s <export of #909>/teams/09-evaluation/decontam/decontam_check.py <projection> "
                      "--fingerprints <export of #909>/teams/09-evaluation/fingerprints/v3 --max-items 100000",
           "decontam_check_sha256": sha256(tool),
           "projection": {"file": proj.name, "sha256": sha256(proj), "rows": rows},
           **{k: res[k] for k in ("docs", "flagged", "docs_per_benchmark", "flagged_docs")}}
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"docs": res["docs"], "flagged": res["flagged"], "per_benchmark": res["docs_per_benchmark"]}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
