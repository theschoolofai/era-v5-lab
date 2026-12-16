"""Rejoin the questions that OpenCodeReasoning-2 withholds.

The Hub copy stores question "-" on every row. The row names its question by (dataset, split, index), where index is the row position in
one of four public question sets: TACO, APPS, CodeContests and open-r1/codeforces. NVIDIA's README gives the rejoin recipe and this file
follows it: a CodeContests or APPS or TACO question is the text field, and a codeforces question is the description plus the input and
output formats, the examples and the note. Only the train splits are read: TACO test, APPS test and CodeContests valid are benchmark splits
and never train (EXCLUDED_SPLITS; their rows are refused and counted).

`question_id` is not a hash. It is an opaque id that maps one to one to (dataset, split, index); it is not the md5, sha1 or sha256 of the
question text, the problem name or the key. So a row cannot be checked by recomputing a hash. Two other per-row facts are shared by the
OpenCodeReasoning-2 row and the source row, and they are checked on every row:

  * the platform: OCR2 `source` equals the platform of the source row (a TACO source label, the host of an APPS url, a CodeContests source
    enum, the codeforces site);
  * the difficulty label: OCR2 `difficulty` equals the source difficulty (TACO and APPS labels, the codeforces rating, the CodeContests
    cf_rating or its difficulty enum).

A row that fails either check is refused and counted; a disagreeing row is dropped and never repaired. A row with neither field to check
is refused too. This catches a wrong pairing on a single row only part of the time, because a wrong question often shares the platform and
difficulty. So the mapping as a whole is guarded as well:

  * the lookup is built only when every source split has its expected row count, and only with nvidia/OpenCodeReasoning-2 pinned, so the
    agreement below is always measured; `Questions.load` refuses a lookup without the agreement table;
  * `build` measures, for every (dataset, split), how many OpenCodeReasoning-2 rows agree with their source row on the checkable fields. A split
    under AGREEMENT_FLOOR (99.5%) is marked unused in the lookup header and every one of its rows is refused; so is a split with no checkable field;
  * `Questions.question_for` stops the whole run when the share of refused rows for one (dataset, split) goes over 1 - AGREEMENT_FLOOR after
    GATE_MIN_ROWS checked rows. A wrong revision, split or file order makes that share large at once.

Usage:
  python ocr2_questions.py build --revisions-json pins.json --out ocr2_questions.jsonl.gz --report agreement.json
  G10_OCR2_QUESTIONS=ocr2_questions.jsonl.gz python convert.py --set sft-code-opencodereasoning-2 ...

`pins.json` maps the four source repos and nvidia/OpenCodeReasoning-2 to a 40-hex commit sha. Files are read from $G10_LOCAL_ROOT/<repo>/<path> when present
(a downloaded copy), otherwise from the Hub at the pinned sha by ranged column reads (only the needed columns are fetched).
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import importlib.util
import io
import json
import os
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
FORMAT = 1
AGREEMENT_FLOOR = 0.995
GATE_MIN_ROWS = 200
GATE_SHARE = 1 - AGREEMENT_FLOOR
OCR2_REPO = "nvidia/OpenCodeReasoning-2"
OCR2_FILES = "glob:train/"      # the python and the cpp shards

# OCR2 `dataset` name -> source repo
REPO = {
    "taco": "BAAI/TACO",
    "apps": "codeparrot/apps",
    "code_contests": "deepmind/code_contests",
    "open-r1/codeforces": "open-r1/codeforces",
}
# Eval firewall: the benchmark test and validation splits never train (docs/eligibility_ledger.md lists them as excluded for OCR-2). Their
# questions are not read into the lookup, `build` refuses a source table that names one, and `question_for` refuses their rows even from a
# lookup built before this rule, without counting them toward the bulk-mismatch gate.
EXCLUDED_SPLITS = ("taco|test", "apps|test", "code_contests|valid")
# repo -> split -> (file spec as in convert.expand_paths, expected row count at the pinned sha)
SOURCES = {
    "BAAI/TACO": {"train": ("glob:ALL/train-", 25443)},
    "codeparrot/apps": {"train": ("train.jsonl", 5000)},
    "deepmind/code_contests": {"train": ("glob:data/train-", 13328)},
    "open-r1/codeforces": {"train": ("glob:data/train-", 9556)},
}
# the columns each repo needs (parquet repos only; APPS is jsonl)
COLUMNS = {
    "BAAI/TACO": ["question", "source", "difficulty"],
    "deepmind/code_contests": ["description", "source", "difficulty", "cf_rating"],
    "open-r1/codeforces": ["description", "input_format", "output_format", "examples", "note", "rating"],
}
CODE_CONTESTS_SOURCE = {0: "unknown", 1: "codechef", 2: "codeforces", 3: "hackerearth", 4: "codejam", 5: "atcoder", 6: "aizu"}


class Mismatch(ValueError):
    """One row's question cannot be rejoined safely: the row is refused and counted."""


class Excluded(Mismatch):
    """The row names a benchmark test or validation split (EXCLUDED_SPLITS): refused and counted, never a sign of a wrong mapping."""


class MappingError(RuntimeError):
    """Too many rows of one (dataset, split) disagree with their source row: the mapping is wrong, stop the run."""


def host_platform(url: str) -> str:
    """`https://www.codewars.com/kata/x` -> codewars, `https://open.kattis.com/p` -> kattis, `https://atcoder.jp/c` -> atcoder."""
    labels = urllib.parse.urlparse(url or "").netloc.lower().split(".")
    return labels[-2] if len(labels) >= 2 else ""


def codeforces_question(row: dict) -> str | None:
    """The README recipe for open-r1/codeforces."""
    if not row.get("description"):
        return None
    question = row["description"]
    if row.get("input_format"):
        question += "\n\nInput\n\n" + row["input_format"]
    if row.get("output_format"):
        question += "\n\nOutput\n\n" + row["output_format"]
    if row.get("examples"):
        question += "\n\nExamples"
        for example in row["examples"]:
            if example.get("input") is not None:
                question += "\n\nInput\n\n" + example["input"]
            if example.get("output") is not None:
                question += "\n\nOutput\n\n" + example["output"]
    if row.get("note"):
        question += "\n\nNote\n\n" + row["note"]
    return question


def entry_of(dataset: str, row: dict) -> tuple[str | None, str, list[str]]:
    """(question or None, platform, accepted difficulty labels) for one source row."""
    if dataset == "taco":
        return row["question"], row["source"], [row["difficulty"]]
    if dataset == "apps":
        return row["question"], host_platform(row["url"]), [row["difficulty"]]
    if dataset == "code_contests":
        accepted = sorted({str(row["cf_rating"]), str(row["difficulty"])})
        return (row["description"] or None), CODE_CONTESTS_SOURCE.get(row["source"], "unknown"), accepted
    if dataset == "open-r1/codeforces":
        return codeforces_question(row), "codeforces", [str(row["rating"])]
    raise ValueError(f"unknown dataset {dataset}")


def key_of(dataset: str, split: str, index) -> str:
    return f"{dataset}|{split}|{int(index)}"


# ---- the lookup file --------------------------------------------------------------------------------------------------------------------

def _body_digest(lines: list[str]) -> str:
    h = hashlib.sha256()
    for line in lines:
        h.update(line.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def write_lookup(path: Path, entries: dict[str, tuple], revisions: dict[str, str], counts: dict[str, int], agreement: dict | None = None) -> str:
    """Header line (format, pinned revisions, row counts, sha256 of the body) then one line per question. Returns the body sha256."""
    lines = [json.dumps({"k": k, "q": q, "p": p, "d": d}, ensure_ascii=False, sort_keys=True) for k, (q, p, d) in entries.items()]
    digest = _body_digest(lines)
    meta = {"format": FORMAT, "revisions": revisions, "counts": counts, "agreement": agreement, "floor": AGREEMENT_FLOOR, "body_sha256": digest}
    with open(path, "wb") as raw, gzip.GzipFile(filename="", fileobj=raw, mode="wb", mtime=0) as out:
        out.write((json.dumps(meta, sort_keys=True) + "\n").encode("utf-8"))
        for line in lines:
            out.write(line.encode("utf-8") + b"\n")
    return digest


class Questions:
    """The loaded lookup. `question_for(row)` returns the question text or raises Mismatch; a mapping that fails in bulk raises MappingError."""

    def __init__(self, entries: dict[str, tuple], meta: dict):
        self.entries = entries
        self.meta = meta
        agreement = meta.get("agreement")
        # None: the lookup was not measured against OpenCodeReasoning-2 (only a test opens one, see load); otherwise the splits that reach the floor
        self.usable = None if agreement is None else {b for b, a in agreement.items() if a["usable"]}
        self.checked: dict[str, int] = {}
        self.refused: dict[str, int] = {}
        self.excluded: dict[str, int] = {}

    @classmethod
    def load(cls, path, unmeasured_ok: bool = False) -> "Questions":
        """A lookup with no agreement table (built without the OpenCodeReasoning-2 pin) is refused: its 99.5% floor was never measured.
        `unmeasured_ok=True` is for tests of the per-row checks only."""
        with gzip.open(path, "rt", encoding="utf-8") as f:
            meta = json.loads(f.readline())
            if meta.get("format") != FORMAT:
                raise ValueError(f"{path}: lookup format {meta.get('format')!r}, expected {FORMAT}")
            if meta.get("agreement") is None and not unmeasured_ok:
                raise ValueError(f"{path}: the lookup has no agreement table, so the {AGREEMENT_FLOOR:.1%} floor was never measured; "
                                 f"rebuild it with {OCR2_REPO} pinned in --revisions-json")
            lines = [line.rstrip("\n") for line in f]
        if _body_digest(lines) != meta["body_sha256"]:
            raise ValueError(f"{path}: the body does not match the sha256 in its header (the file was changed or is incomplete)")
        entries = {}
        for line in lines:
            e = json.loads(line)
            entries[e["k"]] = (e["q"], e["p"], e["d"])
        return cls(entries, meta)

    def question_for(self, row: dict) -> str:
        dataset, split = row["dataset"], row["split"]
        bucket = f"{dataset}|{split}"
        if bucket in EXCLUDED_SPLITS:
            self.excluded[bucket] = self.excluded.get(bucket, 0) + 1
            raise Excluded("eval firewall: a benchmark test or validation split never trains")
        self.checked[bucket] = self.checked.get(bucket, 0) + 1
        try:
            question = self._check(row, dataset, split)
        except Mismatch:
            self.refused[bucket] = self.refused.get(bucket, 0) + 1
            n, bad = self.checked[bucket], self.refused[bucket]
            if n >= GATE_MIN_ROWS and bad / n > GATE_SHARE:
                raise MappingError(f"{bad} of {n} rows of {bucket} disagree with their source row on platform or difficulty "
                                   f"(over {GATE_SHARE:.1%}): the source revision, split or row order is wrong") from None
            raise
        return question

    def _check(self, row: dict, dataset: str, split: str) -> str:
        if self.usable is not None and f"{dataset}|{split}" not in self.usable:
            raise Mismatch("this split is unused: its field agreement is under the floor or it has no checkable field")
        entry = self.entries.get(key_of(dataset, split, row["index"]))
        if entry is None:
            raise Mismatch("no source question at this (dataset, split, index)")
        question, platform, difficulties = entry
        if question is None:
            raise Mismatch("the source question is empty")
        if not platform and not any(difficulties):
            raise Mismatch("the source row has no field to check against")
        if row["source"] != platform:
            raise Mismatch("platform differs from the source row")
        if row["difficulty"] not in difficulties:
            raise Mismatch("difficulty differs from the source row")
        return question


# ---- building the lookup ----------------------------------------------------------------------------------------------------------------

def _convert():
    name = "g10_convert_for_ocr2_questions"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, HERE / "convert.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _parquet_columns(convert, repo: str, path: str, columns: list[str], buffer_size: int = 4 << 20) -> list[dict]:
    import pyarrow.parquet as pq

    local = convert.local_path(repo, path)
    if local is not None:
        return pq.ParquetFile(str(local)).read(columns=columns).to_pylist()
    url = f"https://huggingface.co/datasets/{repo}/resolve/{convert.hub_revision(repo)}/{urllib.parse.quote(path)}"
    pf = pq.ParquetFile(io.BufferedReader(convert._RangeFile(url), buffer_size=buffer_size))
    return pf.read(columns=columns).to_pylist()


def source_rows(convert, repo: str, spec: str):
    """Rows of one source split in file order (the order the index counts in)."""
    for path in convert.expand_paths(repo, spec):
        if path.endswith(".jsonl"):
            yield from convert.hf_file_rows(repo, path, 0, 10**12)
        else:
            yield from _parquet_columns(convert, repo, path, COLUMNS[repo])


OCR2_COLUMNS = ["dataset", "split", "index", "source", "difficulty"]


def _count_agreement(entries: dict[str, tuple], rows, stats: dict[str, list[int]] | None = None) -> dict[str, list[int]]:
    """Add [rows, rows that agree] per (dataset, split) to `stats`. A row agrees when its source row exists, has a question, has a field to check
    and matches on platform and difficulty."""
    stats = {} if stats is None else stats
    for r in rows:
        if f"{r['dataset']}|{r['split']}" in EXCLUDED_SPLITS:      # refused by question_for whatever their agreement
            continue
        counts = stats.setdefault(f"{r['dataset']}|{r['split']}", [0, 0])
        counts[0] += 1
        entry = entries.get(key_of(r["dataset"], r["split"], r["index"]))
        if entry is not None and entry[0] is not None and (entry[1] or any(entry[2])) and r["source"] == entry[1] and r["difficulty"] in entry[2]:
            counts[1] += 1
    return stats


def _agreement_table(stats: dict[str, list[int]]) -> dict[str, dict]:
    """Per (dataset, split): rows, rows that agree, the rate, and whether the split reaches the floor."""
    return {b: {"rows": n, "agree": a, "rate": round(a / n, 6), "usable": n > 0 and a / n >= AGREEMENT_FLOOR} for b, (n, a) in sorted(stats.items())}


def measure_agreement(entries: dict[str, tuple], rows) -> dict[str, dict]:
    return _agreement_table(_count_agreement(entries, rows))


def measure_ocr2(convert, entries: dict[str, tuple], workers: int = 8, log=None) -> dict[str, dict]:
    """measure_agreement over every OpenCodeReasoning-2 shard (python and cpp) at the pinned revision, `workers` shards at a time. Only five small
    columns are fetched and each shard is reduced to counts as it is read."""
    from concurrent.futures import ThreadPoolExecutor

    paths = convert.expand_paths(OCR2_REPO, OCR2_FILES)

    def one(path: str):
        return _count_agreement(entries, _parquet_columns(convert, OCR2_REPO, path, OCR2_COLUMNS, buffer_size=1 << 20))

    total: dict[str, list[int]] = {}
    with ThreadPoolExecutor(workers) as pool:
        for i, part in enumerate(pool.map(one, paths), 1):
            for bucket, (n, a) in part.items():
                t = total.setdefault(bucket, [0, 0])
                t[0] += n
                t[1] += a
            if log:
                log(f"{OCR2_REPO}: {i}/{len(paths)} shards")
    return _agreement_table(total)


def build(out: Path, revisions: dict[str, str], sources: dict | None = None, convert=None, ocr2_rows_fn=None, log=None) -> dict:
    """Read every source split at its pinned revision, check its row count, measure agreement with OpenCodeReasoning-2 (when `ocr2_rows_fn` or the
    pinned OCR2 revision is given) and write the lookup. Returns the header."""
    convert = convert or _convert()
    sources = sources or SOURCES
    missing = [r for r in sources if r not in revisions]
    if missing:
        raise SystemExit(f"no pinned revision for {missing}")
    if ocr2_rows_fn is None and OCR2_REPO not in revisions:
        raise SystemExit(f"no pinned revision for {OCR2_REPO}: without it the {AGREEMENT_FLOOR:.1%} agreement floor cannot be measured, "
                         "so no lookup is built")
    by_repo = {v: k for k, v in REPO.items()}
    named = sorted(f"{by_repo[repo]}|{split}" for repo, splits in sources.items() for split in splits
                   if f"{by_repo[repo]}|{split}" in EXCLUDED_SPLITS)
    if named:
        raise SystemExit(f"{named}: benchmark test or validation splits never train (EXCLUDED_SPLITS); remove them from the source table")
    for repo in sources:
        convert.REVISIONS[repo] = revisions[repo]
        convert.hub_revision(repo)            # refuses anything that is not a 40-hex sha
    entries: dict[str, tuple] = {}
    counts: dict[str, int] = {}
    for repo, splits in sources.items():
        dataset = by_repo[repo]
        for split, (spec, expected) in splits.items():
            n = 0
            for i, row in enumerate(source_rows(convert, repo, spec)):
                entries[key_of(dataset, split, i)] = entry_of(dataset, row)
                n = i + 1
            if n != expected:
                raise SystemExit(f"{repo} {split}: read {n} rows, expected {expected}: the copy or the revision is not the pinned one")
            counts[f"{dataset}|{split}"] = n
            if log:
                log(f"{repo} {split}: {n} rows")
    agreement = None
    pins = {r: revisions[r] for r in sources}
    if ocr2_rows_fn is None and OCR2_REPO in revisions:
        convert.REVISIONS[OCR2_REPO] = revisions[OCR2_REPO]
        convert.hub_revision(OCR2_REPO)
        pins[OCR2_REPO] = revisions[OCR2_REPO]
        agreement = measure_ocr2(convert, entries, log=log)
    elif ocr2_rows_fn is not None:
        agreement = measure_agreement(entries, ocr2_rows_fn())
    digest = write_lookup(out, entries, pins, counts, agreement)
    return {"rows": len(entries), "counts": counts, "agreement": agreement, "body_sha256": digest}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="build the lookup from the four pinned source repos")
    b.add_argument("--revisions-json", required=True, help="JSON object: source repo -> 40-hex commit sha")
    b.add_argument("--out", required=True)
    b.add_argument("--report", help="write the per-split agreement table to this JSON file")
    args = ap.parse_args(argv)
    data = json.loads(Path(args.revisions_json).read_text())
    data = data.get("datasets", data)         # a flat repo -> sha map, or the {"datasets": {repo: {"sha": ...}}} pins file
    revisions = {repo: (v["sha"] if isinstance(v, dict) else v) for repo, v in data.items()}
    info = build(Path(args.out), revisions, log=lambda m: print(m, file=sys.stderr, flush=True))
    if args.report:
        Path(args.report).write_text(json.dumps(info["agreement"], indent=2, sort_keys=True) + "\n")
    print(json.dumps(info, indent=2))
    if info["agreement"] and not all(a["usable"] for a in info["agreement"].values()):
        print("some splits are under the agreement floor and are unused", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
