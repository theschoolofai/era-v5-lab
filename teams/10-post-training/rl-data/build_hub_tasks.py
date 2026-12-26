"""RL task records from three Hub sets: codeparrot/apps, nebius/SWE-rebench, nebius/SWE-rebench-V2 (15 Dec 2026).

Same idea as build.py: one JSONL record per task, with source, licence, generator and the licence-table set id on every record. Nothing here runs code,
starts Docker or trains. A task becomes usable only after the step that follows it: stdio tasks go through stdio_check.py; SWE candidates are a discovery list,
exactly like swe-envs/import_pool.py (a row becomes an environment only after make_env.py rebuilds it and verify.py --check passes it).

  python build_hub_tasks.py --source apps --input train.jsonl --out out/apps_tasks.jsonl
  python build_hub_tasks.py --source swe_rebench --input data/filtered-00000-of-00001.parquet --out out/swe_rebench.jsonl
  python build_hub_tasks.py --source swe_rebench_v2 --hf-file 400 --revisions-json pins.json --out out/swe_rebench_v2.jsonl

Rules (the licence table rows rl-code-apps, rl-code-swe-rebench and rl-code-swe-rebench-v2; the swe-envs rules of 4 Nov):
  apps            stdio problems only (no fn_name: call-based problems need another harness), at least --min-tests tests (default 3, as build.py), tests are
                  strings; at most --max-tests kept. The train split only (the licence table). APPS problems are contest problems: many are on
                  Codeforces and AtCoder, which overlap code_contests and Team 9's benchmarks, so --exclude-urls takes a file of problem urls to drop and the
                  run must still go through the decontamination check.
  swe_rebench     import_pool.keep_row: created before 2023-01-01, repo not in benchmark_repos.txt (only with --benchmark-repo-filter: off by default since
                  TSAI's 16 Dec 2026 no-decontamination decision; the manifest records which), permissive repo licence, non-empty FAIL_TO_PASS and
  swe_rebench_v2  PASS_TO_PASS, no AI-tool marker in the issue. V2 is read for Python rows only (make_env.py builds Python repos); another language is a counted skip.
                  Only the human parts are kept (issue text, gold patch, test patch, tests). The dataset's install recipes, Docker image names, LLM labels
                  and (V2) pr_description and interface text are NOT copied: environments are rebuilt by us.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


pool = _load("g10_import_pool_for_hub_tasks", TEAM / "swe-envs" / "import_pool.py")   # keep_row, spdx, benchmark_repos: the swe-envs rules, not copied

SOURCES = {
    "apps": {"dataset": "codeparrot/apps", "licence": "MIT", "licence_table_set": "rl-code-apps", "file": "train.jsonl",
             "generator": "none (human problems; the stored solutions are human submissions; tests are the dataset's own)"},
    "swe_rebench": {"dataset": "nebius/SWE-rebench", "licence": "CC-BY-4.0", "licence_table_set": "rl-code-swe-rebench", "file": "data/filtered-00000-of-00001.parquet",
                    "generator": "none (issue, patch and tests are human; install recipes and LLM labels in the dataset are not used)"},
    "swe_rebench_v2": {"dataset": "nebius/SWE-rebench-V2", "licence": "CC-BY-4.0", "licence_table_set": "rl-code-swe-rebench-v2", "file": "data/train-00000-of-00001.parquet",
                       "generator": "none (issue, patch and tests are human; install recipes, LLM metadata, pr_description and interface text are not used)"},
    "afm_rl_code": {"dataset": "PersonalAILab/AFM-CodeAgent-RL-Dataset", "licence": "Apache-2.0", "licence_table_set": "rl-code-afm-codeagent", "file": "CodeAgentRLDataset.parquet",
                    "generator": "none (Skywork-OR1 code problems with tests; only the data_source 'skywork' rows are read; LiveCodeBench, math and DAPO rows are counted skips)"},
    "swe_gym": {"dataset": "SWE-Gym/SWE-Gym", "licence": "MIT", "licence_table_set": "rl-code-swe-gym", "file": "data/train-00000-of-00001.parquet",
                "generator": "none (real GitHub issues, human patches and tests; the dataset has no licence column, so the repo licence comes from SWE_GYM_REPO_LICENCE)"},
}
# SWE-Gym rows carry no licence field. These are the upstream licences of its 11 repos (each repo's LICENSE file); a repo not listed here is a counted skip.
SWE_GYM_REPO_LICENCE = {
    "pandas-dev/pandas": "BSD-3-Clause", "Project-MONAI/MONAI": "Apache-2.0", "getmoto/moto": "Apache-2.0", "python/mypy": "MIT",
    "iterative/dvc": "Apache-2.0", "dask/dask": "BSD-3-Clause", "modin-project/modin": "Apache-2.0", "pydantic/pydantic": "MIT",
    "conan-io/conan": "MIT", "facebookresearch/hydra": "MIT", "bokeh/bokeh": "BSD-3-Clause",
}
PYTHON_LANGUAGES = frozenset({"py", "python"})


class Skip(Exception):
    pass


# ------------------------------------------------------------------------------------------------ APPS
def apps_judge(url: str | None) -> str:
    host = (url or "").split("//", 1)[-1].split("/", 1)[0].lower()
    return host[4:] if host.startswith("www.") else (host or "unknown")


def apps_task(row: dict, max_tests: int = 20, min_tests: int = 3, exclude_urls: frozenset = frozenset()) -> dict:
    meta = SOURCES["apps"]
    if row.get("url") in exclude_urls:
        raise Skip("problem url is on the exclusion list")
    if not isinstance(row.get("question"), str) or not row["question"].strip():
        raise Skip("empty statement")
    try:
        io_ = json.loads(row["input_output"]) if isinstance(row.get("input_output"), str) else row.get("input_output")
    except ValueError:
        raise Skip("input_output is not JSON") from None
    if not isinstance(io_, dict):
        raise Skip("no input_output")
    if io_.get("fn_name"):
        raise Skip("call-based problem (fn_name), not stdio")
    ins, outs = io_.get("inputs"), io_.get("outputs")
    if not isinstance(ins, list) or not isinstance(outs, list) or len(ins) != len(outs):
        raise Skip("inputs and outputs do not pair up")
    tests = [{"input": i, "output": o} for i, o in zip(ins, outs)]
    if not all(isinstance(t["input"], str) and isinstance(t["output"], str) for t in tests):
        raise Skip("a test input or output is not a string")
    if len(tests) < min_tests:
        raise Skip(f"fewer than {min_tests} tests")
    judge = apps_judge(row.get("url"))
    return {"id": f"apps-{row['id']}", "kind": "stdio", "statement": row["question"], "tests": tests[:max_tests], "time_limit_s": 4,
            "difficulty": row.get("difficulty"), "judge": judge, "source": f"{meta['dataset']} ({row.get('url') or 'no url'})", "licence": meta["licence"],
            "generator": meta["generator"], "licence_table_set": meta["licence_table_set"]}


# ------------------------------------------------------------------------------------------------ AFM-CodeAgent-RL (Skywork-OR1 code slice)
_AFM_TAIL = "The code you answered should be implemented in such way"


def afm_code_task(row: dict, max_tests: int = 20, min_tests: int = 3) -> dict:
    import ast
    meta = SOURCES["afm_rl_code"]
    if row.get("data_source") != "skywork":
        raise Skip(f"data_source {row.get('data_source')!r} is not the Skywork code slice")
    prompt, rm = row.get("prompt"), row.get("reward_model")
    prompt = ast.literal_eval(prompt) if isinstance(prompt, str) else prompt
    rm = ast.literal_eval(rm) if isinstance(rm, str) else rm
    gt = json.loads(rm["ground_truth"]) if isinstance(rm["ground_truth"], str) else rm["ground_truth"]
    if gt.get("fn_name"):
        raise Skip("call-based problem (fn_name), not stdio")
    text = prompt[0]["content"]
    if "\n\nTask: " not in text:
        raise Skip("no Task marker in the prompt")
    statement = text.split("\n\nTask: ", 1)[1].split(_AFM_TAIL, 1)[0].strip()
    ins, outs = gt.get("inputs"), gt.get("outputs")
    if not statement or not isinstance(ins, list) or not isinstance(outs, list) or len(ins) != len(outs):
        raise Skip("statement or tests missing, or inputs and outputs do not pair up")
    tests = [{"input": i, "output": o} for i, o in zip(ins, outs)]
    if not all(isinstance(t["input"], str) and isinstance(t["output"], str) for t in tests):
        raise Skip("a test input or output is not a string")
    if len(tests) < min_tests:
        raise Skip(f"fewer than {min_tests} tests")
    index = (row.get("extra_info") or {}).get("index") if isinstance(row.get("extra_info"), dict) else None
    if index is None:
        raise Skip("no row index")
    return {"id": f"afm-{index}", "kind": "stdio", "statement": statement, "tests": tests[:max_tests], "time_limit_s": 4, "source": f"{meta['dataset']} ({index})",
            "licence": meta["licence"], "generator": meta["generator"], "licence_table_set": meta["licence_table_set"]}


# ------------------------------------------------------------------------------------------------ SWE-rebench (V1 and V2)
def swe_candidate(row: dict, source: str, bench: set[str]) -> dict:
    meta = SOURCES[source]
    if source == "swe_rebench_v2":
        lang = (row.get("language") or "").lower()
        if lang not in PYTHON_LANGUAGES:
            raise Skip(f"language {lang or 'unknown'!r}: make_env.py builds Python repos only")
    if source == "swe_gym":
        row = {**row, "FAIL_TO_PASS": _test_list(row.get("FAIL_TO_PASS")), "PASS_TO_PASS": _test_list(row.get("PASS_TO_PASS"))}
        if row.get("repo") not in SWE_GYM_REPO_LICENCE:
            raise Skip(f"repo {row.get('repo')!r} has no recorded licence")
        licence_name = SWE_GYM_REPO_LICENCE[row["repo"]]
    else:
        licence_name = row.get("license_name") if source == "swe_rebench" else row.get("license")
    ok, why = pool.keep_row({**row, "license_name": _licence_for_pool(licence_name)}, bench)
    if not ok:
        raise Skip(why)
    for k in ("instance_id", "base_commit", "problem_statement", "patch", "test_patch"):
        if not isinstance(row.get(k), str) or not row[k].strip():
            raise Skip(f"empty {k}")
    return {"id": row["instance_id"], "kind": "swe_candidate", "repo": row["repo"], "base_commit": row["base_commit"], "created_at": str(row["created_at"]),
            "language": "python", "problem_statement": row["problem_statement"], "patch": row["patch"], "test_patch": row["test_patch"],
            "FAIL_TO_PASS": list(row["FAIL_TO_PASS"]), "PASS_TO_PASS": list(row["PASS_TO_PASS"]), "repo_licence": pool.spdx(licence_name) or _spdx_direct(licence_name),
            "source": f"{meta['dataset']} ({row['instance_id']})", "licence": meta["licence"], "generator": meta["generator"], "licence_table_set": meta["licence_table_set"]}


def _test_list(value):
    """SWE-Gym stores FAIL_TO_PASS and PASS_TO_PASS as the text of a Python list; the other sources store real lists."""
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except ValueError:
            import ast
            try:
                value = ast.literal_eval(value)
            except (ValueError, SyntaxError):
                raise Skip("test list is not a list") from None
    if not isinstance(value, (list, tuple)) or not all(isinstance(v, str) for v in value):
        raise Skip("test list is not a list of names")
    return list(value)


def _spdx_direct(name):
    n = (name or "").strip()
    return n if n in pool.PERMISSIVE_SPDX else None


def _licence_for_pool(name):
    """import_pool.keep_row maps licence NAMES (V1 style) to SPDX; V2 writes SPDX ids directly: map an SPDX id back to a name pool.spdx accepts."""
    d = _spdx_direct(name)
    return {"MIT": "MIT License", "BSD-2-Clause": "bsd-2-clause", "BSD-3-Clause": "bsd-3-clause", "Apache-2.0": "apache-2.0", "ISC": "isc license",
            "Unlicense": "the unlicense", "CC0-1.0": "creative commons zero v1.0 universal"}.get(d, name) if d else name


# ------------------------------------------------------------------------------------------------ driver
def build(source: str, rows: Iterable[dict], *, max_tests: int = 20, min_tests: int = 3, exclude_urls: frozenset = frozenset(), limit: int | None = None,
          bench: set[str] | None = None) -> tuple[list[dict], dict]:
    bench = pool.benchmark_repos() if bench is None else bench
    out, skipped, scanned, ids = [], Counter(), 0, set()
    for row in rows:
        if limit is not None and len(out) >= limit:
            break
        scanned += 1
        try:
            rec = (apps_task(row, max_tests, min_tests, exclude_urls) if source == "apps" else
                   afm_code_task(row, max_tests, min_tests) if source == "afm_rl_code" else swe_candidate(row, source, bench))
            if rec["id"] in ids:
                raise Skip("duplicate task id")
        except Skip as exc:
            skipped[str(exc)] += 1
            continue
        except (KeyError, TypeError, ValueError, SyntaxError, AttributeError, IndexError) as exc:
            skipped[f"row shape: {type(exc).__name__} {str(exc)[:60]}"] += 1
            continue
        ids.add(rec["id"])
        out.append(rec)
    manifest = {"source": source, "dataset": SOURCES[source]["dataset"], "licence_table_set": SOURCES[source]["licence_table_set"], "rows_scanned": scanned,
                "tasks": len(out), "skipped": dict(sorted(skipped.items()))}
    # what was filtered, so a built pack says whether benchmark repos or listed problem urls were dropped (the keys are the same either way otherwise)
    if source == "apps":
        manifest["exclude_urls"] = {"on": bool(exclude_urls), "urls": len(exclude_urls), "sha256": _list_sha(exclude_urls)}
    elif source != "afm_rl_code":
        manifest["benchmark_repo_filter"] = {"on": bool(bench), "repos": len(bench), "sha256": _list_sha(bench)}
    return out, manifest


def _list_sha(items) -> str | None:
    """sha256 of the sorted list, one item per line; None for an empty list (the filter was off)."""
    return hashlib.sha256("\n".join(sorted(items)).encode("utf-8")).hexdigest() if items else None


def read_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq
        for batch in pq.ParquetFile(path).iter_batches(batch_size=256):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", required=True, choices=sorted(SOURCES))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="local .parquet or .jsonl")
    src.add_argument("--hf-file", type=int, metavar="N", help="read the first N rows of the set's file at the pinned revision (--revisions-json)")
    ap.add_argument("--revisions-json", type=Path)
    ap.add_argument("--max-tests", type=int, default=20)
    ap.add_argument("--min-tests", type=int, default=3)
    ap.add_argument("--exclude-urls", type=Path, help="apps: one problem url per line to drop")
    ap.add_argument("--limit", type=int)
    ap.add_argument("--benchmark-repo-filter", action="store_true",
                    help="drop SWE repos listed in swe-envs/benchmark_repos.txt. Off by default: TSAI decided on 16 Dec 2026 that no decontamination filter runs")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    meta = SOURCES[a.source]
    if a.input:
        rows, revision = read_rows(a.input), "local file"
    else:
        conv = _load("g10_convert_for_hub_tasks", TEAM / "sft" / "convert.py")
        if a.revisions_json:
            conv.REVISIONS.update({r: v["sha"] for r, v in json.loads(a.revisions_json.read_text(encoding="utf-8"))["datasets"].items() if v.get("sha")})
        revision = conv.hub_revision(meta["dataset"])
        rows = conv.hf_file_rows(meta["dataset"], meta["file"], 0, a.hf_file)
    excl = frozenset(l.strip() for l in a.exclude_urls.read_text(encoding="utf-8").splitlines() if l.strip()) if a.exclude_urls else frozenset()
    recs, manifest = build(a.source, rows, max_tests=a.max_tests, min_tests=a.min_tests, exclude_urls=excl, limit=a.limit,
                           bench=None if a.benchmark_repo_filter else set())
    manifest["revision"] = revision
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in recs), encoding="utf-8")
    Path(str(a.out) + ".manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(manifest, ensure_ascii=False))
    return 0 if recs else 1


if __name__ == "__main__":
    raise SystemExit(main())
