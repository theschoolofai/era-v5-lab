r"""H3's FLORES+ check: it fails if FLORES+ text is in an H3 input (TSAI's review of theschoolofai/era-v5-lab#1044).

FLORES+ (FLORES-200) is an evaluation set. H3's tests read its devtest split (the harm check's planted cases and E5d's
FLORES+ test sheets), so this check makes sure that none of FLORES+, dev or devtest, has reached the data H3 runs on.
It runs G9's decontam_check.py with the FLORES-200 fingerprints only (--benchmarks flores200: dev and devtest, in the
10 pack languages and English) on every Parquet part that h3.py reads for the same inputs (h3.find_parts: train/ and
heldout/ of TSAI's cleaned output, or a raw <pack>/Part_N/ layout). It reads no FLORES+ file, since the fingerprints
are hashes, and decontam_check.py never prints document text.

A flagged document in a train part fails the check. A flagged held-out document is reported, but held-out documents
are not training data. FLORES+'s English comes from Wikinews, Wikivoyage and Wikibooks, so a real copy of such a page
is flagged too. Either way, stop, and report the IDs and offsets to G9 and TSAI, never the text (eval_firewall.md,
section 5).

The allow-list (h3_flores_allow.csv) holds the documents TSAI has ruled on: a flagged document passes only when every
FLORES+ item it matches is listed with its doc_id. The three listed now are source wiki pages of FLORES English
sentences that G9 rated "translation-source"; TSAI ruled that they be removed from the training inputs through the
corpus-v2 skip list (proposed in theschoolofai/era-v5-lab#1058) and allowed only in this check
(theschoolofai/era-v5-lab#1044, 30 Nov). The list does not make a document safe to
train on. Any other hit, including another FLORES+ item in a listed document, still fails.

HOW TO RUN IT
=============
pyarrow, and G9's fingerprints (teams/09-evaluation/fingerprints/v2). From the repository root, before h3.py runs on
those inputs:

    python3 -I teams/01-data-a/dedup/h3_flores_check.py --config teams/01-data-a/jobs/2026-11-18-h3-e5c/h3.json \
        --out out/h3_flores_check
    python3 -I teams/01-data-a/dedup/h3_flores_check.py --inputs out/tokenizer_sample_v0_clean --out out/h3_flores_check

--config        an h3.py config. Its "inputs" folder, relative to the repository root, is checked.
--inputs        or the folder itself, laid out as for h3.py (relative to the current folder, or absolute)
--fingerprints  G9's fingerprint set (default teams/09-evaluation/fingerprints/v2)
--allow         the allow-list (default h3_flores_allow.csv next to this script); --no-allow checks without it
--out           inside out/: flores_check.jsonl, one line per flagged document (split, part, doc_id, whether it is
                allowed, the FLORES+ items and the offset of the first match; no text), and flores_check.json (the
                set's sha256, the allow-list's sha256, every part's sha256, documents, flagged and allowed documents,
                and the status)

Exit 0: no train document flagged but allowed ones (status clean, allowed or heldout_flagged). 1: at least one train
document flagged that is not allowed (FLORES+ text in a training input). 2: the check could not run (no parts, a part
without doc_id or text, a bad allow-list, or decontam_check.py failed).

No Python loop runs over rows or documents here. The loop runs over the parts (one decontam_check.py run each, so a
hit names its part) and over the flagged documents that decontam_check.py prints. decontam_check.py is G9's code.
"""
import sys
sys.dont_write_bytecode = True

import argparse, json, platform, re, subprocess, time  # noqa: E401,E402
from pathlib import Path  # noqa: E402

import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
import h3  # noqa: E402  (find_parts and sha256_file; h3.py loads torch only if it is installed)

REPO = Path(__file__).resolve().parents[3]   # teams/01-data-a/dedup/h3_flores_check.py -> the repository root
G9 = Path(__file__).resolve().parents[2] / "09-evaluation"
DECONTAM = G9 / "decontam" / "decontam_check.py"
FINGERPRINTS = G9 / "fingerprints" / "v2"
BENCHMARK = "flores200"
ALLOW = Path(__file__).resolve().parent / "h3_flores_allow.csv"
ALLOW_COLUMNS = ["doc_id", "item", "part", "g9_verdict", "decision"]
COLUMNS = {"doc_id", "text"}                       # what decontam_check.py reads from a Parquet part
SET_LINE = re.compile(r"^fingerprints (\S+) set_sha256 ([0-9a-f]{64}) \((.*)\)$")
DOCS_LINE = re.compile(r"^docs (\d+) flagged (\d+) ")


def fail(message):
    """Stop with exit 2, so that exit 1 always means a flagged train document."""
    print(f"ERROR: {message}", file=sys.stderr, flush=True)
    sys.exit(2)


def out_dir(path):
    out = REPO / path
    if Path(path).is_absolute() or not out.resolve().is_relative_to((REPO / "out").resolve()):
        fail(f"--out must be inside out/ in the repository root, not {path!r}")
    return out


def shown(path):
    """A path as the outputs show it: relative to the repository root when it is inside it, else its name."""
    path = Path(path).resolve()
    return path.relative_to(REPO.resolve()).as_posix() if path.is_relative_to(REPO.resolve()) else path.name


def load_allow(path):
    """The allow-list: ({(doc_id, FLORES+ item)}, its summary). Exit 2 on a file with other columns, a row without a
    doc_id or an item, or a row twice."""
    import pyarrow.csv as pacsv
    try:
        t = pacsv.read_csv(path, convert_options=pacsv.ConvertOptions(
            column_types={c: pa.string() for c in ALLOW_COLUMNS}, strings_can_be_null=True))
    except (OSError, pa.ArrowInvalid) as e:
        fail(f"--allow {shown(path)}: not a CSV file that can be read ({e})")
    if t.column_names != ALLOW_COLUMNS:
        fail(f"--allow {shown(path)}: columns {t.column_names}, not {ALLOW_COLUMNS}")
    rows = t.select(["doc_id", "item"]).to_pylist()             # the allow-list's rows (a few)
    keys = {(r["doc_id"], r["item"]) for r in rows}
    if len(keys) != t.num_rows or any(not d or not i for d, i in keys):
        fail(f"--allow {shown(path)}: every row needs a doc_id and a FLORES+ item, and each pair once")
    return keys, {"file": shown(path), "sha256": h3.sha256_file(path), "entries": t.num_rows}


def run_part(path, fingerprints):
    """decontam_check.py on one part with the FLORES-200 fingerprints: ({version, set_sha256, scope, docs, flagged,
    hits}, None), or (None, the reason it failed). -E -s as with -I, but with the script's folder on sys.path (it
    imports fpset)."""
    cmd = [sys.executable, "-B", "-E", "-s", str(DECONTAM), str(path), "--benchmarks", BENCHMARK,
           "--fingerprints", str(fingerprints)]
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8")
    err = p.stderr.splitlines()
    head = next((m for m in map(SET_LINE.match, err) if m), None)
    tail = next((m for m in map(DOCS_LINE.match, reversed(err)) if m), None)
    if p.returncode != 0 or head is None or tail is None:
        return None, f"decontam_check.py exit {p.returncode}: {err[-1] if err else 'no output'}"
    hits = [json.loads(line) for line in p.stdout.splitlines() if line.strip()]   # the flagged documents
    return {"version": head[1], "set_sha256": head[2], "scope": head[3], "docs": int(tail[1]),
            "flagged": int(tail[2]), "hits": hits}, None


def check(inputs, fingerprints, out, allow=None):
    t0 = time.perf_counter()
    keys, seen = (allow[0] if allow else set()), set()
    report = {"status": "error", "benchmark": BENCHMARK, "inputs": shown(inputs), "fingerprints": None,
              "allow": None if allow is None else dict(allow[1]), "parts": [], "errors": []}
    try:
        parts = h3.find_parts(inputs)                            # h3.py's parts; it exits when there are none
    except SystemExit as e:
        parts, report["errors"] = [], [str(e).removeprefix("ERROR: ").replace(str(inputs), shown(inputs))]
    missing = [rel for split, rel, path in parts if not COLUMNS <= set(pq.read_schema(path).names)]   # the parts
    if missing:
        report["errors"] = [f"{rel}: no {' or '.join(sorted(COLUMNS))} column" for rel in missing]
    t_hash = t_check = 0.0
    lines = []
    for split, rel, path in ([] if report["errors"] else parts):  # the parts
        t = time.perf_counter()
        digest = h3.sha256_file(path)
        t_hash += time.perf_counter() - t
        t = time.perf_counter()
        r, err = run_part(path, fingerprints)
        t_check += time.perf_counter() - t
        if err:
            report["errors"].append(f"{rel}: {err}")
            break
        fp = {k: r[k] for k in ("version", "set_sha256", "scope")}
        if report["fingerprints"] not in (None, fp):
            report["errors"].append(f"{rel}: a different fingerprint set ({fp['set_sha256'][:16]})")
            break
        report["fingerprints"] = fp
        hits = []
        for h in r["hits"]:                                      # the flagged documents
            items = [x["item"] for x in h["hits"]]
            ok = h["n_items"] == len(items) > 0 and all((h["doc_id"], i) in keys for i in items)   # every item listed
            seen |= {(h["doc_id"], i) for i in items} & keys
            hits.append({"split": split, "part": rel, "allowed": ok, **h})
        report["parts"].append({"split": split, "part": rel, "sha256": digest, "docs": r["docs"],
                                "flagged": r["flagged"], "allowed": sum(h["allowed"] for h in hits)})
        lines += [json.dumps(h, ensure_ascii=False) for h in hits]
    flagged = {s: sum(p["flagged"] for p in report["parts"] if p["split"] == s) for s in h3.SPLITS}
    allowed = {s: sum(p["allowed"] for p in report["parts"] if p["split"] == s) for s in h3.SPLITS}
    if not report["errors"]:
        left = {s: flagged[s] - allowed[s] for s in h3.SPLITS}
        report["status"] = ("flagged" if left["train"] else "heldout_flagged" if left["heldout"] else
                            "allowed" if sum(allowed.values()) else "clean")
    if report["allow"] is not None:                              # listed pairs this run did not see
        report["allow"]["unused"] = sorted(f"{d} {i}" for d, i in keys - seen)
    report.update({"docs": sum(p["docs"] for p in report["parts"]), "flagged": flagged, "allowed": allowed,
                   "stages_seconds": {"hash": round(t_hash, 3), "check": round(t_check, 3)},
                   "wall_seconds": round(time.perf_counter() - t0, 3),
                   "versions": {"python": platform.python_version(), "pyarrow": pa.__version__}})
    (out / "flores_check.jsonl").write_text("".join(x + "\n" for x in lines), encoding="utf-8")
    (out / "flores_check.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for p in report["parts"]:                                    # the parts
        print(f"{p['split']}/{p['part']}: {p['docs']} documents, {p['flagged']} flagged"
              + (f" ({p['allowed']} allowed)" if p["allowed"] else ""), flush=True)
    fp, al = report["fingerprints"] or {}, report["allow"]
    print(f"flores check: {report['status']}; {report['docs']} documents in {len(report['parts'])} parts; flagged "
          f"train {flagged['train']} ({allowed['train']} allowed), heldout {flagged['heldout']} ({allowed['heldout']} "
          f"allowed); allow-list " + ("not used" if al is None else f"{al['file']} ({al['entries']} entries, "
                                      f"{len(al.get('unused', []))} unused)")
          + f"; fingerprints {fp.get('version')} set_sha256 {fp.get('set_sha256')} ({fp.get('scope')})"
          + (f"; {'; '.join(report['errors'])}" if report["errors"] else "")
          + f" ({report['wall_seconds']} s); {shown(out)}", flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--config", help="an h3.py config, whose inputs folder is checked")
    src.add_argument("--inputs", help="the inputs folder, laid out as for h3.py")
    ap.add_argument("--fingerprints", default=str(FINGERPRINTS), help="G9's fingerprint set")
    ap.add_argument("--allow", default=str(ALLOW), help="the allow-list of documents TSAI has ruled on")
    ap.add_argument("--no-allow", action="store_true", help="check without the allow-list")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    out = out_dir(args.out)
    allow = None if args.no_allow else load_allow(Path(args.allow) if Path(args.allow).is_absolute()
                                                   else Path.cwd() / args.allow)
    if args.config:
        try:
            cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            fail(f"--config {args.config}: {e}")
        inputs = REPO / cfg.get("inputs", h3.DEFAULTS["inputs"])
    else:
        inputs = Path(args.inputs) if Path(args.inputs).is_absolute() else Path.cwd() / args.inputs
    out.mkdir(parents=True, exist_ok=True)
    report = check(inputs, Path(args.fingerprints), out, allow)
    return {"clean": 0, "allowed": 0, "heldout_flagged": 0, "flagged": 1}.get(report["status"], 2)


if __name__ == "__main__":
    sys.exit(main())
