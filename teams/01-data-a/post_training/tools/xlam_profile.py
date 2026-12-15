r"""Count-only profile of Salesforce/xlam-function-calling-60k (Team 10's sft-xlam), with F2 and canaries.

    python -s teams/01-data-a/post_training/tools/xlam_profile.py <work dir> <out.json>

Reads xlam_function_calling_60k.json at revision 26d14ebf (gated, cc-by-4.0; the Hugging Face token comes from the
environment) with hf_hub_download and records its sha256. Per row:
  - fields: the actual field names of every row are counted, and a per-row generator/model column is looked for
    (any field other than id, query, answers, tools); the generator statement is written only if there is none;
  - answers and tools are JSON strings: parse failures are counted (not valid JSON, or not a list of objects);
    tools per row and calls per answer are counted from the parsed lists;
  - frozen p1536 tokens (content only, no template) of query, tools and answers separately and of the whole row text
    (the projection text below).
A projection parquet in <work dir> (doc_id = "xlam:<id>", text = tools + "\n\n" + query + "\n\n" + answers) is run
through Team 9's decontam_check.py (fingerprints v2 full set, stops unless it is the agreed set and every doc was
checked) and canary_scan.py. Writes <out.json>: revision, file sha256, counts, the tools' commands and results
(doc_ids and benchmark item ids only). No row text leaves <work dir>.
"""
import hashlib, json, re, subprocess, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[3]
D = REPO / "teams" / "09-evaluation" / "decontam"
REPO_ID, REV = "Salesforce/xlam-function-calling-60k", "26d14ebfe18b1f7b524bd39b404b50af5dc97866"
FILE = "xlam_function_calling_60k.json"
FILE_SHA256 = "4ef5c6f0dc552f2231f93f5853a9ef431e9e806d7aa514d0f6b615606ce576c6"  # the file at REV
F2_SET_SHA256 = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"  # fingerprints v2, full set
TOK = {"path": Path.home() / "Workspace/era-v5-data/tokenizers/p1536-sample-v0/tokenizer.json",
       "sha256": "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"}
EXPECTED_FIELDS = ("id", "query", "answers", "tools")
GENERATOR = ("mixed generators: Mixtral-8x22B-Instruct (Apache-2.0) and DeepSeek-V2-Chat (DeepSeek Model License), "
             "no per-row column")


def count_list(s):
    """Number of items of a JSON string holding a list of objects; None if it is not one."""
    try:
        v = json.loads(s)
    except (TypeError, ValueError):
        return None
    return len(v) if isinstance(v, list) and all(isinstance(x, dict) for x in v) else None


def parse_row(row):
    """(tools per row, calls per answer, extra field names) for one row; a count is None when that string does not
    parse as a list of objects."""
    return count_list(row.get("tools")), count_list(row.get("answers")), sorted(set(row) - set(EXPECTED_FIELDS))


def projection_text(row):
    return row["tools"] + "\n\n" + row["query"] + "\n\n" + row["answers"]


def stats(xs):
    xs = sorted(xs)
    q = lambda f: xs[min(len(xs) - 1, int(f * len(xs)))] if xs else 0
    return {"n": len(xs), "total": sum(xs), "mean": round(sum(xs) / len(xs), 1) if xs else 0,
            "min": xs[0] if xs else 0, "p50": q(0.5), "p90": q(0.9), "p99": q(0.99), "max": xs[-1] if xs else 0}


def run(cmd, ok=(0,)):
    """The finished process; stops unless its exit code is in ok (decontam_check: 0; canary_scan: 0, or 1 on a hit)."""
    r = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO)
    if r.returncode not in ok:
        sys.exit(f"{' '.join(cmd)} failed ({r.returncode}): {r.stderr[-500:]}")
    return r


def checker_commands(projection):
    fingerprints = str(REPO / "teams" / "09-evaluation" / "fingerprints" / "v2")
    return ([sys.executable, "-s", str(D / "decontam_check.py"), str(projection), "--fingerprints", fingerprints,
             "--max-items", "100000"],
            [sys.executable, "-s", str(D / "canary_scan.py"), str(projection), "--fingerprints", fingerprints])


def read_summaries(f2_err, f2_out, can_err, can_out, n_docs):
    """(f2, canary) records from decontam_check's and canary_scan's output: ids and counts only. Stops unless both
    summary lines are there, both tools checked n_docs docs, F2 used the agreed full set, and the flagged lines
    match the flagged count."""
    m = re.search(r"set_sha256 ([0-9a-f]{64}) \((.+?)\)", f2_err)
    d = re.search(r"docs (\d+) flagged (\d+) .*?by benchmark (\{.*\})", f2_err)
    cd = re.search(r"docs (\d+) with_canary (\d+) hits (\d+)", can_err)
    if not (m and d and cd) or int(d.group(1)) != n_docs or int(cd.group(1)) != n_docs:
        sys.exit("could not read the tools' summary lines, or they checked another number of docs")
    if m.group(2) != "full set" or m.group(1) != F2_SET_SHA256:
        sys.exit(f"F2 ran with {m.group(2)} {m.group(1)}, not the agreed full set {F2_SET_SHA256}")
    flagged = [json.loads(x) for x in f2_out.splitlines() if x.strip()]
    if len(flagged) != int(d.group(2)):
        sys.exit(f"{len(flagged)} flagged lines, the summary says {d.group(2)}")
    hits = [json.loads(x) for x in can_out.splitlines() if x.strip()]
    if len(hits) != int(cd.group(3)):
        sys.exit(f"{len(hits)} canary lines, the summary says {cd.group(3)} hits")
    f2 = {"docs": int(d.group(1)), "set_sha256": m.group(1), "scope": m.group(2), "flagged": int(d.group(2)),
          "by_benchmark": json.loads(d.group(3).replace("'", '"')),
          "flagged_docs": [{"doc_id": x["doc_id"], "item_ids": [h["item"] for h in x.get("hits", [])]} for x in flagged]}
    canary = {"docs": int(cd.group(1)), "docs_with_canary": int(cd.group(2)), "hits": int(cd.group(3)),
              "hit_doc_ids": sorted({h["doc_id"] for h in hits})}      # the canary strings are not copied
    return f2, canary


def ntok(tok, texts):
    return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)]


def main(argv=None):
    work, out = (Path(x) for x in (argv or sys.argv[1:]))
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer
    import pyarrow as pa
    import pyarrow.parquet as pq
    if hashlib.sha256(TOK["path"].read_bytes()).hexdigest() != TOK["sha256"]:
        sys.exit("not the frozen p1536 tokenizer")
    tok = Tokenizer.from_file(str(TOK["path"]))
    work.mkdir(parents=True, exist_ok=True)
    p = Path(hf_hub_download(REPO_ID, FILE, repo_type="dataset", revision=REV, local_dir=str(work / "raw")))
    raw = p.read_bytes()
    file_sha = hashlib.sha256(raw).hexdigest()
    if file_sha != FILE_SHA256:
        sys.exit(f"{p}: sha256 {file_sha} is not the pinned {FILE_SHA256}")
    rows = json.loads(raw)
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        sys.exit("the file is not a JSON list of objects")
    bad_types = sum(not all(isinstance(r.get(k), t) for k, t in
                            (("id", int), ("query", str), ("answers", str), ("tools", str))) for r in rows)
    if bad_types:
        sys.exit(f"{bad_types} rows lack id (int) or query/answers/tools (str)")
    field_sets = Counter(tuple(sorted(r)) for r in rows)
    parsed = [parse_row(r) for r in rows]
    extra = sorted({f for _, _, e in parsed for f in e})
    n_tools = [t for t, _, _ in parsed if t is not None]
    n_calls = [a for _, a, _ in parsed if a is not None]
    ids = [r["id"] for r in rows]
    tools_t, query_t, answers_t = (ntok(tok, [r[k] for r in rows]) for k in ("tools", "query", "answers"))
    texts = [projection_text(r) for r in rows]
    whole_t = ntok(tok, texts)
    proj_ids = [f"xlam:{i}" for i in ids]
    proj = work / "xlam_rows_text.parquet"
    pq.write_table(pa.table({"doc_id": proj_ids, "text": texts}), proj, compression="zstd")
    f2_cmd, can_cmd = checker_commands(proj)
    f2 = run(f2_cmd)
    can = run(can_cmd, ok=(0, 1))
    f2r, canr = read_summaries(f2.stderr, f2.stdout, can.stderr, can.stdout, len(rows))
    rec = {"repo": REPO_ID, "revision": REV, "license": "cc-by-4.0", "file": {FILE: file_sha, "bytes": len(raw)},
           "fields": {"row_field_sets": {",".join(k): v for k, v in field_sets.items()},
                      "extra_fields_beyond_id_query_answers_tools": extra,
                      "per_row_generator_column": bool(extra)},
           "generator": GENERATOR if not extra else f"per-row fields present: {extra}; statement not written",
           "rows": len(rows), "unique_ids": len(set(ids)), "duplicate_ids": len(ids) - len(set(ids)),
           "parse_failures": {"tools": len(rows) - len(n_tools), "answers": len(rows) - len(n_calls),
                              "rule": "not valid JSON, or not a list of objects"},
           "tools_per_row": stats(n_tools), "calls_per_answer": stats(n_calls),
           "rows_with_zero_calls": sum(a == 0 for a in n_calls), "rows_with_zero_tools": sum(t == 0 for t in n_tools),
           "p1536_tokens": {"query": stats(query_t), "tools": stats(tools_t), "answers": stats(answers_t),
                            "whole_row": stats(whole_t)},
           "rows_at_or_over_8192_tokens": sum(t >= 8192 for t in whole_t),
           "projection": {"file": proj.name, "sha256": hashlib.sha256(proj.read_bytes()).hexdigest(),
                          "text": "tools + \"\\n\\n\" + query + \"\\n\\n\" + answers"}}
    rec["f2"] = {"command": "python -s teams/09-evaluation/decontam/decontam_check.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2 --max-items 100000",
                 **f2r}
    rec["canary"] = {"command": "python -s teams/09-evaluation/decontam/canary_scan.py <projection> --fingerprints teams/09-evaluation/fingerprints/v2",
                     **canr}
    rec["tokenizer_sha256"] = TOK["sha256"]
    out.write_text(json.dumps(rec, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"rows": rec["rows"], "parse_failures": rec["parse_failures"], "extra_fields": extra,
                      "f2_flagged": rec["f2"]["flagged"], "canary_hits": rec["canary"]["hits"],
                      "projection": str(proj)}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
