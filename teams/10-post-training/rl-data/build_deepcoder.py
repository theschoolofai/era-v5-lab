"""Build the DeepCoder PrimeIntellect Python stdin/stdout pilot from a pinned shard."""

from __future__ import annotations

import argparse
import hashlib
import json
from itertools import islice
from pathlib import Path

import stdio_check

DATASET = "agentica-org/DeepCoder-Preview-Dataset"
REVISION = "780aeec7b7716e34f0b9e02bb624fc6ad8384725"
SHARD = "train-00000-of-00005.parquet"
SHARD_SHA256 = "a1efc9d5e9eb6a9977576b08e5349758c8b139131ea5d13ef5c390f2a21db538"
# All five primeintellect training shards at REVISION (LFS sha256 from the Hub file list). The pilot used only the first.
# taco/ and lcbv5/ are not listed on purpose: taco is its own set, lcbv5 and the test split stay out.
SHARD_SHA256S = {
    "train-00000-of-00005.parquet": SHARD_SHA256,
    "train-00001-of-00005.parquet": "2a645ca9e77976f49699ad9c25d79a697203e8811b0887ae256e7301d3e72681",
    "train-00002-of-00005.parquet": "2bd0cc7207fa0aad722cc21a275afd777ab1debb318c4b9a9eccb18f7fee32f0",
    "train-00003-of-00005.parquet": "4503d28636d63dab88e4a07a54b4a8257c9ad2e1663e8cdcb1216e2306550427",
    "train-00004-of-00005.parquet": "b1148bc2f0939843d500e43668e643c619a67f17797358a1ddf8e33c9782a545",
}
SET_ID = "rl-code-deepcoder"
FINGERPRINT_SHA256 = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"
WRONG = "```python\npass\n```"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def convert_row(row: dict, index: int, shard: str = SHARD) -> dict | None:
    """Accept Python script problems with complete, bounded stdin/stdout tests."""
    problem = row.get("problem")
    if not isinstance(problem, str) or "using the programming language python" not in problem.lower():
        return None
    try:
        tests = json.loads(row["tests"])
    except (KeyError, TypeError, ValueError):
        return None
    if not isinstance(tests, list) or not 1 <= len(tests) <= stdio_check.MAX_TESTS:
        return None
    if not all(
        isinstance(case, dict)
        and case.get("type") == "stdin_stdout"
        and isinstance(case.get("input"), str)
        and isinstance(case.get("output"), str)
        and len(case["output"]) <= stdio_check.MAX_OUTPUT_CHARS
        for case in tests
    ):
        return None
    if not any(case["output"].strip() for case in tests):
        return None

    reference = next(
        (solution for solution in (row.get("solutions") or [])
         if isinstance(solution, str) and stdio_check.extract_code(solution)[0] is not None),
        None,
    )
    if reference is None:
        return None
    return {
        "id": f"deepcoder/primeintellect/{shard[:-8]}/{index}",
        "kind": "stdio",
        "statement": problem,
        "tests": [{"input": case["input"], "output": case["output"]} for case in tests],
        "reference": reference,
        "time_limit_s": 4,
        "source": f"{DATASET}@{REVISION}/primeintellect/{shard}#{index}",
        "licence": "MIT",
        "generator": "none (human competition problems and execution tests)",
        "licence_table_set": SET_ID,
    }


def write_tasks(path: Path, tasks: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for task in tasks:
            f.write(json.dumps(task, ensure_ascii=False) + "\n")


def dedupe_by_statement(tasks: list[dict]) -> list[dict]:
    """Keep the first task of each identical problem text (the same problem can sit in more than one shard)."""
    seen, out = set(), []
    for task in tasks:
        key = hashlib.sha256(" ".join(task["statement"].split()).encode("utf-8")).hexdigest()
        if key not in seen:
            seen.add(key)
            out.append(task)
    return out


def prepare(shards: list[Path], scan_rows: int, output: Path) -> None:
    """Convert rows of the pinned shards. scan_rows 0 means every row of every shard (the full set)."""
    import pyarrow.parquet as pq

    tasks = []
    scanned = 0
    for shard in sorted(shards, key=lambda p: p.name):
        if SHARD_SHA256S.get(shard.name) is None or sha256_file(shard) != SHARD_SHA256S[shard.name]:
            raise ValueError(f"{shard.name} is not a pinned PrimeIntellect train shard")
        with pq.ParquetFile(shard) as source:
            batches = source.iter_batches(batch_size=64, columns=["problem", "tests", "solutions"])
            rows = (row for batch in batches for row in batch.to_pylist())
            for index, row in enumerate(islice(rows, scan_rows or None)):
                scanned += 1
                task = convert_row(row, index, shard.name)
                if task is not None:
                    tasks.append(task)
    if not tasks:
        raise ValueError("no supported tasks in the scanned rows")
    before = len(tasks)
    tasks = dedupe_by_statement(tasks)
    write_tasks(output, tasks)
    print(f"Prepared {len(tasks)} of {scanned} source rows ({before - len(tasks)} repeated problems dropped).")


def _score_clean(clean_path: Path) -> tuple[list[dict], list[dict], list[dict]]:
    if stdio_check.RUNNER_KIND != "docker":
        raise ValueError("DeepCoder references must be scored with the Docker runner")

    tasks = []
    results = []
    skipped = []
    with clean_path.open(encoding="utf-8") as f:
        for line in f:
            task = json.loads(line)
            reference = task.pop("reference")
            gold = stdio_check.score(task, reference)
            if gold["reason"].startswith("runner exited"):
                raise RuntimeError(f"Docker runner failed for {task['id']}: {gold['reason']}")
            if gold["reward"] != 1:
                skipped.append({"id": task["id"], "reason": gold["reason"]})
                continue
            wrong = stdio_check.score(task, WRONG)
            if wrong["reward"] != 0 or wrong["reason"] != "wrong answer on a test":
                raise RuntimeError(f"negative control failed for {task['id']}: {wrong['reason']}")
            tasks.append(task)
            results.append({"id": task["id"], "correct": gold["reward"], "wrong": wrong["reward"],
                            "tests": gold["total"]})

    return tasks, results, skipped


def validate(record_path: Path, output: Path, manifest_path: Path) -> None:
    """Gold-check clean tasks, then export training records and text-free evidence."""
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if (
        record.get("set") != SET_ID
        or record.get("ok") is not True
        or record.get("scope") != "full set"
        or record.get("set_sha256") != FINGERPRINT_SHA256
        or record.get("checks", {}).get("clean_file_flags_0") is not True
        or record.get("rows_canary") != 0
        or len(record.get("clean", [])) != 1
    ):
        raise ValueError("expected a successful full Team 9 v2 decontamination record")
    clean = record["clean"][0]
    clean_path = record_path.parent / clean["name"]
    if sha256_file(clean_path) != clean["sha256"]:
        raise ValueError("clean tasks do not match the decontamination record")
    tasks, results, skipped = _score_clean(clean_path)

    if not tasks:
        raise ValueError("no clean reference passed the verifier")
    write_tasks(output, tasks)
    manifest = {
        "dataset": DATASET,
        "revision": REVISION,
        "shard": f"primeintellect/{SHARD}",
        "shard_sha256": SHARD_SHA256,
        "fingerprint_set_sha256": FINGERPRINT_SHA256,
        "candidate_sha256": record["inputs"][0]["sha256"],
        "candidates_screened": record["rows_in"],
        "flagged": record["rows_flagged"],
        "canary": record["rows_canary"],
        "clean": record["rows_kept"],
        "clean_sha256": clean["sha256"],
        "skipped_after_scoring": skipped,
        "verified_tasks": results,
        "pack_sha256": sha256_file(output),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(tasks)} of {record['rows_kept']} clean tasks.")


def candidate_shards(candidates: Path) -> list[str]:
    """The pinned shard names that the candidates' `source` fields name (prepare writes `<DATASET>@<REVISION>/primeintellect/<shard>#<row>`)."""
    prefix = f"{DATASET}@{REVISION}/primeintellect/"
    names = set()
    with candidates.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            source = json.loads(line).get("source")
            name = source[len(prefix):].split("#", 1)[0] if isinstance(source, str) and source.startswith(prefix) else None
            if name not in SHARD_SHA256S:
                raise ValueError(f"candidate source {source!r} is not a pinned PrimeIntellect train shard at {REVISION[:8]}")
            names.add(name)
    if not names:
        raise ValueError("no candidates")
    return sorted(names)


def verify_without_decontamination(candidates: Path, output: Path, manifest_path: Path) -> None:
    """Gold-check the candidates directly. TSAI decided on 15 and 16 Dec 2026 that no decontamination filter runs, so there is no Team 9 record.
    The manifest lists the shards the candidates come from (read from each task's `source`), not every pinned shard; a candidate whose source is
    not a pinned PrimeIntellect shard at REVISION is refused, so the candidate file is tied to the shards it names."""
    shards = candidate_shards(candidates)
    tasks, results, skipped = _score_clean(candidates)
    if not tasks:
        raise ValueError("no candidate reference passed the verifier")
    write_tasks(output, tasks)
    manifest = {
        "dataset": DATASET, "revision": REVISION, "shards": shards, "shard_sha256s": {name: SHARD_SHA256S[name] for name in shards},
        "decontamination": "skipped by TSAI decision (no decontamination filter, 15 and 16 Dec 2026)",
        "candidate_sha256": sha256_file(candidates), "candidates_screened": len(tasks) + len(skipped),
        "skipped_after_scoring": skipped, "verified_tasks": results, "pack_sha256": sha256_file(output),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Verified {len(tasks)} of {len(tasks) + len(skipped)} candidates (no decontamination).")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare_parser = commands.add_parser("prepare")
    prepare_parser.add_argument("--shard", type=Path, required=True, action="append",
                                help="a pinned train shard; repeat it for several shards")
    prepare_parser.add_argument("--scan-rows", type=int, default=20, help="rows per shard; 0 reads every row")
    prepare_parser.add_argument("--out", type=Path, required=True)
    validate_parser = commands.add_parser("verify")
    validate_parser.add_argument("--record", type=Path, help="Team 9 decontamination record")
    validate_parser.add_argument("--candidates", type=Path, help="candidates.jsonl from prepare; verifies without decontamination (TSAI decision)")
    validate_parser.add_argument("--out", type=Path, required=True)
    validate_parser.add_argument("--manifest", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        if args.scan_rows < 0:
            parser.error("--scan-rows must not be negative")
        prepare(args.shard, args.scan_rows, args.out)
    else:
        if bool(args.record) == bool(args.candidates):
            parser.error("give exactly one of --record or --candidates")
        if args.candidates:
            verify_without_decontamination(args.candidates, args.out, args.manifest)
        else:
            validate(args.record, args.out, args.manifest)


if __name__ == "__main__":
    main()
