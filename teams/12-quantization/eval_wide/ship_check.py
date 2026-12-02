#!/usr/bin/env python3
"""Release check: recompute each format's ship-table row from the per-item files (G12; TSAI's follow-up on #1104).

    python ship_check.py <results folder> [--base bf16] [--out <results folder>/ship_rows.json]

<results folder> holds one folder per format (bf16, Q8_0, ...) with <task>.samples.jsonl per task, as run_wide_gguf.py
writes them: eval_wide/results/raw/<model>/ or e2e/results/<model>/. For every format it
  1. reads the per-item files (sha256 of each file is recorded) and recomputes, per task, the difference to the base, its
     95% interval and McNemar's exact p with paired.py's statistics (not reimplemented here);
  2. reads the format's guard result: <format>/guard.json (the run that scored each task) or, when that file is absent,
     the last run in <results folder>/logs/test_llamacpp_lm_<format>.log. The guard must have run with check 4 not in
     warn mode, check 3 at its limit of 0.05 and no warning raised. A guard-prompt override (EVAL_GUARD_CONTEXT /
     EVAL_GUARD_ANSWER) is labelled in the row, not excluded: it relaxes no check (guard_status.py, #857). A check-3
     miss is a "fail" whatever the mode (TSAI, #998);
  3. applies docs/bitwidth_proposal.md (limits in the constant block below, pinned to the document by a test) and writes
     ship_rows.json: format, per-task numbers, guard, verdict, reasons, the rule and limits used, and the sha256 of every
     file read. MMLU and ARC-C are required, and every gated task must be scored on its full split (14,042, 1,172 and
     900 items).
Verdicts: "pass"; "fail" (a limit, the p rule, or a guard check that failed); "not-eligible" (no guard record, check 4 in
warn mode, another check-3 limit or a warning raised, a required task not scored, or a task not on its full split: the
number may not enter the ship table; "rule_verdict" still shows what the numbers alone say). Exit 0 if it ran, 2 on
missing or inconsistent inputs (no base, mismatched doc_ids, duplicate rows, a value that is not 0/1). A verdict "fail"
is not an error.

package_ollama.py --ship-rows reads this file and refuses a format whose row is not "pass"; the packager runs this check
by default (TSAI, #1140) and can skip it only with an explicit --skip-ship-check "<reason>", which release.json records.
Standard library only (paired.py's statistics are loaded from eval_wide/paired.py and eval_mini/paired.py).
"""
from __future__ import annotations

import argparse, hashlib, importlib.util, json, os, sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = next((p for p in HERE.parents if (p / ".git").exists()), None)   # the git repository this script is in


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod        # dataclass-free modules need no registration, but keeps tracebacks readable
    spec.loader.exec_module(mod)
    return mod


paired = _load("_ship_check_paired", HERE / "paired.py")
guard_status = _load("_ship_check_guard_status", HERE / "guard_status.py")
stats = paired.stats
PRIMARY = paired.PRIMARY            # task -> primary metric, as paired.py reads it

# ---- the rule: docs/bitwidth_proposal.md, version 2 (27 Nov 2026, updated 30 Nov) -------------------------------------
# One block. test_ship_check.py parses the proposal and fails if any number here differs from it.
RULE_VERSION = "bitwidth_proposal v2 (27 Nov 2026, updated 30 Nov)"
LIMITS_POINTS = {                       # largest drop that passes, in points of the paired difference (format minus base)
    "arc_challenge": 2,
    "mmlu": 3,
    "belebele_kan_Knda": 3, "belebele_hin_Deva": 3, "belebele_tel_Telu": 3,
    "belebele_tam_Taml": 3, "belebele_ben_Beng": 3,        # per language
}
P_FAIL = 0.01                           # a drop with McNemar p below this fails (p equal to it passes)
CHECK3_LIMIT = guard_status.DEFAULT_CACHE_TOL      # 0.05 nats; check 3 may not be loosened
REQUIRED_TASKS = ("mmlu", "arc_challenge")    # the proposal's decision rests on them: not scored, not eligible
FULL_ITEMS = {                          # "full MMLU (14,042 items), ARC-C (1,172) and Belebele (900 per language)"
    "mmlu": 14042, "arc_challenge": 1172,
    "belebele_kan_Knda": 900, "belebele_hin_Deva": 900, "belebele_tel_Telu": 900,
    "belebele_tam_Taml": 900, "belebele_ben_Beng": 900,
}                                       # a gated task scored on fewer items is not eligible for the ship table
# Tasks in PRIMARY that are not in LIMITS (MILU) are controls: reported, never gated ("MILU stays a control").
# ----------------------------------------------------------------------------------------------------------------------

SCHEMA = "ship_rows/1"
FORMAT_ORDER = ("Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M", "Q3_K_M", "Q2_K")
GUARD_LOG = "test_llamacpp_lm_{fmt}.log"
OUT_NAME = "ship_rows.json"


class InputError(Exception):
    """Missing or inconsistent inputs: exit code 2."""


def rule_block() -> dict:
    return {"version": RULE_VERSION, "source": "teams/12-quantization/docs/bitwidth_proposal.md",
            "limits_points": dict(LIMITS_POINTS), "p_fail_below": P_FAIL, "p_rule_applies_to": "drops on every gated task",
            "check3_limit": CHECK3_LIMIT,
            "guard_mode_required": "check 4 not in warn mode, check 3 limit 0.05, no warning raised "
                                   "(a guard-prompt override is labelled, not excluded)",
            "required_tasks": list(REQUIRED_TASKS), "full_items": dict(FULL_ITEMS)}


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def rel(path: Path, root: Path) -> str:
    return path.relative_to(root).as_posix()


def read_samples(path: Path, task: str, metric: str) -> tuple[dict[str, float], str]:
    """{doc_id: 0/1} of one per-item file and its sha256. A duplicate doc_id, a missing metric or a value that is not 0/1
    is an input error (paired.load would silently keep the last duplicate)."""
    data = path.read_bytes()
    out: dict[str, float] = {}
    for n, line in enumerate(data.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            r = json.loads(line)
            doc, value = r["doc_id"], float(r[metric])
        except (ValueError, KeyError, TypeError) as e:
            raise InputError(f"{path}: line {n}: no doc_id or no {metric} ({e!r})")
        if value not in (0.0, 1.0):
            raise InputError(f"{path}: line {n}: {metric} is {value}, not 0 or 1 (doc_id {doc})")
        if doc in out:
            raise InputError(f"{path}: duplicate row for doc_id {doc!r} (line {n})")
        out[doc] = value
    if not out:
        raise InputError(f"{path}: no rows")
    return out, sha256_bytes(data)


def load_format(fmt_dir: Path, root: Path) -> tuple[dict[str, dict[str, float]], dict[str, str]]:
    tasks, files = {}, {}
    for task, metric in PRIMARY.items():
        f = fmt_dir / f"{task}.samples.jsonl"
        if f.exists():
            tasks[task], files[rel(f, root)] = read_samples(f, task, metric)
    return tasks, files


def format_dirs(root: Path) -> dict[str, Path]:
    """Folders directly under root that hold per-item files (logs, notebooks, nested runs are skipped)."""
    found: dict[str, Path] = {}
    for p in sorted(root.iterdir()):
        if p.is_dir() and any((p / f"{t}.samples.jsonl").exists() for t in PRIMARY):
            if p.name.lower() in {k.lower() for k in found}:
                raise InputError(f"two folders for format {p.name!r} (names differ only in case)")
            found[p.name] = p
    return found


# ---- guard ---------------------------------------------------------------------------------------------------------
def _scoring_run(guard: dict, task: str) -> dict | None:
    return next((r for r in reversed(guard.get("runs", [])) if task in r.get("tasks_scored", [])), None)


def guard_from_json(path: Path, tasks: list[str], root: Path) -> dict:
    data = path.read_bytes()
    try:
        guard = json.loads(data)
    except ValueError as e:
        raise InputError(f"{path}: not valid JSON ({e})")
    info = {"source": rel(path, root), "mode": "strict", "result": "PASS", "check3_max_diff": None, "reasons": [],
            "files": {rel(path, root): sha256_bytes(data)}}
    for task in tasks:
        run = _scoring_run(guard, task)
        label, in_table = guard_status.task_label(guard, task)
        if run is None:
            info["mode"] = "missing"
            info["reasons"].append(f"{task}: no guard record in guard.json")
            continue
        if not in_table or run.get("warnings"):
            info["mode"] = "relaxed" if info["mode"] != "missing" else "missing"
            info["reasons"].append(f"{task}: guard ran in {label if label != 'default' else 'a relaxed mode'}")
        elif label != "default":
            info.setdefault("labels", []).append(f"{task}: {label}")       # labelled, not excluded
        if run.get("result") != "PASS":
            info["result"] = "FAIL"
            info["reasons"].append(f"{task}: guard result {run.get('result')}")
        diff = run.get("cache_diff")
        if diff is not None:
            info["check3_max_diff"] = max(diff, info["check3_max_diff"] or 0.0)
            if diff > CHECK3_LIMIT:
                info["result"] = "FAIL"
                info["check3_failed"] = True
                info["reasons"].append(f"{task}: check 3 difference {diff} above {CHECK3_LIMIT}")
    return info


def guard_from_log(path: Path, root: Path) -> dict:
    data = path.read_bytes()
    text = data.decode("utf-8", errors="replace")
    run = guard_status.parse_guard_log(text, {})
    info = {"source": rel(path, root), "mode": "strict", "result": run["result"], "check3_max_diff": run["cache_diff"],
            "reasons": [], "files": {rel(path, root): sha256_bytes(data)}}
    if run["cache_diff"] is None:
        info.update(mode="missing", result=None)
        info["reasons"].append("the log holds no guard result")
        return info
    markers = [m for m in ("warn only", "check 3 limit") if m in run["line"]]
    if "guard prompt" in run["line"]:
        info["labels"] = ["guard prompt override (EVAL_GUARD_CONTEXT)"]      # labelled, not excluded: it relaxes no check
    if markers or run["warnings"]:
        info["mode"] = "relaxed"
        info["reasons"].append("the log's guard ran in warn mode or with another check-3 limit: " + (", ".join(markers) or "warning raised"))
    if run["result"] != "PASS":
        info["reasons"].append("guard result FAIL in the last run of the log")
    if run["cache_diff"] > CHECK3_LIMIT:
        info["result"] = "FAIL"
        info["check3_failed"] = True
        info["reasons"].append(f"check 3 difference {run['cache_diff']} above {CHECK3_LIMIT}")
    return info


def guard_for(fmt: str, fmt_dir: Path, tasks: list[str], logs_dir: Path, root: Path) -> dict:
    """The guard record of one format: guard.json (it names the run that scored each task), else the log."""
    gj = fmt_dir / "guard.json"
    if gj.exists():
        return guard_from_json(gj, tasks, root)
    log = logs_dir / GUARD_LOG.format(fmt=fmt)
    if log.exists():
        return guard_from_log(log, root)
    return {"source": None, "mode": "missing", "result": None, "check3_max_diff": None, "files": {},
            "reasons": [f"no guard record (no {fmt}/guard.json and no {GUARD_LOG.format(fmt=fmt)})"]}


def eligibility(guard: dict) -> tuple[str, list[str]]:
    """('eligible' | 'not-eligible' | 'fail', reasons) from a guard record."""
    if guard.get("check3_failed"):          # check 3 fails the format in any mode (TSAI, #998)
        return "fail", [f"guard check 3 failed (limit {CHECK3_LIMIT}), whatever the mode"] + guard["reasons"]
    if guard["mode"] != "strict":
        return "not-eligible", ["not eligible for the ship table: " + r for r in guard["reasons"]]
    if guard["result"] != "PASS" or guard["reasons"]:
        return "fail", ["guard check failed"] + guard["reasons"]
    return "eligible", []


# ---- the rule ------------------------------------------------------------------------------------------------------
def compare_task(task: str, base: dict[str, float], other: dict[str, float], fmt: str) -> dict:
    r = stats.compare(base, other, binary=True)
    if r["missing"] or r["n"] != len(base) or r["n"] != len(other):
        raise InputError(f"{fmt}/{task}: doc_ids do not match the base ({len(base)} in the base, {len(other)} in {fmt}, "
                         f"{r['n']} in common)")
    limit = LIMITS_POINTS.get(task)
    b, c, n = r["b"], r["c"], r["n"]
    # exact: a drop equal to the limit passes. (b - c) / n * 100 > limit, in integers.
    over_limit = limit is not None and (b - c) * 100 > limit * n
    significant_drop = limit is not None and c < b and r["p"] < P_FAIL
    reasons = []
    if over_limit:
        reasons.append(f"{task}: drop {100 * r['diff']:+.2f} points is past the -{limit} limit")
    if significant_drop:
        reasons.append(f"{task}: McNemar p {r['p']:.4g} < {P_FAIL} (difference {100 * r['diff']:+.2f} points)")
    return {"n": n, "base_pct": 100 * r["base"], "format_pct": 100 * r["fmt"], "diff_points": 100 * r["diff"],
            "ci_low_points": 100 * r["lo"], "ci_high_points": 100 * r["hi"], "b": b, "c": c, "mcnemar_p": r["p"],
            "limit_points": None if limit is None else -limit, "gated": limit is not None,
            "within_limit": not over_limit, "p_ok": not significant_drop}, reasons


def build(results: Path, base_name: str = "bf16") -> dict:
    """The ship_rows document for a results folder (paths in it are relative to the folder)."""
    results = results.resolve()
    if not results.is_dir():
        raise InputError(f"{results}: not a folder")
    logs_dir = results / "logs"
    dirs = format_dirs(results)
    base_key = next((k for k in dirs if k.lower() == base_name.lower()), None)
    if base_key is None:
        raise InputError(f"no base format {base_name!r} with per-item files in {results} (found: {', '.join(dirs) or 'none'})")
    base_tasks, base_files = load_format(dirs[base_key], results)
    base_guard = guard_for(base_key, dirs[base_key], sorted(base_tasks), logs_dir, results)
    base_state, base_reasons = eligibility(base_guard)
    base_problems = [f"required task {t} was not scored for the base" for t in REQUIRED_TASKS if t not in base_tasks]
    base_problems += [f"{t}: scored on {len(v)} of {FULL_ITEMS[t]} items" for t, v in base_tasks.items()
                      if t in FULL_ITEMS and len(v) != FULL_ITEMS[t]]
    if base_state == "eligible" and base_problems:
        base_state = "not-eligible"
    base_reasons = base_reasons + [f"not eligible for the ship table: {x}" for x in base_problems]
    base_verdict = {"eligible": "pass", "not-eligible": "not-eligible", "fail": "fail"}[base_state]
    rows = [{"format": base_key, "role": "base", "verdict": base_verdict, "rule_verdict": None,
             "reasons": (["the reference format"] + base_reasons) if base_state != "eligible" else ["the reference format"],
             "guard": base_guard, "tasks": {t: {"n": len(v), "base_pct": 100 * sum(v.values()) / len(v)}
                                            for t, v in base_tasks.items()},
             "files": dict(base_files)}]
    order = {f.lower(): i for i, f in enumerate(FORMAT_ORDER)}
    for fmt in sorted((k for k in dirs if k != base_key), key=lambda k: (order.get(k.lower(), len(order)), k)):
        tasks, files = load_format(dirs[fmt], results)
        extra = sorted(set(tasks) - set(base_tasks))
        if extra:
            raise InputError(f"{fmt} has per-item files for {', '.join(extra)}, which the base {base_key} does not")
        numbers, rule_reasons, missing = {}, [], []
        for task in base_tasks:
            if task not in tasks:
                missing.append(task)
                continue
            numbers[task], why = compare_task(task, base_tasks[task], tasks[task], fmt)
            rule_reasons += why
        guard = guard_for(fmt, dirs[fmt], sorted(tasks), logs_dir, results)
        state, g_reasons = eligibility(guard)
        problems = [f"{t} was scored for the base but not for {fmt}" for t in missing if t in LIMITS_POINTS]
        problems += [f"required task {t} was not scored for {fmt}" for t in REQUIRED_TASKS if t not in tasks and t in base_tasks]
        problems += [f"{t}: scored on {v['n']} of {FULL_ITEMS[t]} items" for t, v in numbers.items()
                     if t in FULL_ITEMS and v["n"] != FULL_ITEMS[t]]
        reasons = list(g_reasons)
        if base_state != "eligible":
            reasons.append("the base format does not allow a ship row (" + "; ".join(base_reasons) + ")")
        reasons += [f"not eligible for the ship table: {x}" for x in problems]
        rule_verdict = None if any(t not in tasks or t not in base_tasks for t in REQUIRED_TASKS) else (
            "fail" if rule_reasons else "pass")
        if guard.get("check3_failed") or base_guard.get("check3_failed"):
            verdict = "fail"
        elif state == "not-eligible" or base_state == "not-eligible" or problems:
            verdict = "not-eligible"
        elif state == "fail" or base_state == "fail" or rule_reasons:
            verdict = "fail"
        else:
            verdict = "pass"
        if verdict == "fail":
            reasons += rule_reasons
        elif verdict == "not-eligible" and rule_reasons:
            reasons += [f"numbers alone would fail: {r}" for r in rule_reasons]
        if verdict == "pass":
            reasons = ["every gated task is inside its limit and not significant at p < " + str(P_FAIL)]
        rows.append({"format": fmt, "role": "quantized", "verdict": verdict, "rule_verdict": rule_verdict,
                     "reasons": reasons, "guard": guard, "tasks": numbers,
                     "files": {**files, **guard["files"]}})
    return {"schema": SCHEMA, "rule": rule_block(), "base": base_key, "base_files": base_files,
            "results": results.name, "rows": rows}


def results_ref(results: Path, out: Path) -> dict:
    """Where the results folder is, without an absolute path: relative to the output file if the file sits in or under
    the folder, else relative to the repository root if the folder is inside the repository, else not recorded."""
    results, out = results.resolve(), out.resolve()
    if results == out.parent or results in out.parents:
        return {"results_dir_from_this_file": Path(os.path.relpath(results, out.parent)).as_posix()}
    if REPO_ROOT is not None and REPO_ROOT in results.parents:
        return {"results_dir_from_repo_root": results.relative_to(REPO_ROOT).as_posix()}
    return {}


def write(doc: dict, out: Path, results: Path) -> None:
    doc = {**doc, **results_ref(results, out)}
    out.write_text(json.dumps(doc, indent=1) + "\n", encoding="utf-8")


def summary(doc: dict) -> str:
    lines = [f"{doc['base']} reference; rule {doc['rule']['version']}"]
    for r in doc["rows"]:
        if r["role"] == "base":
            lines.append(f"  {r['format']:8} {r['verdict']}  (base)")
            continue
        t = r["tasks"].get("mmlu")
        m = f"mmlu {t['diff_points']:+.2f} (p {t['mcnemar_p']:.3g})" if t else "mmlu not scored"
        lines.append(f"  {r['format']:8} {r['verdict']:13} {m}" + (f"  [{r['reasons'][0]}]" if r["verdict"] != "pass" else ""))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="folder with one sub-folder per format, each with <task>.samples.jsonl")
    ap.add_argument("--base", default="bf16")
    ap.add_argument("--out", type=Path, help=f"default <results>/{OUT_NAME}")
    a = ap.parse_args(argv)
    try:
        doc = build(a.results, a.base)
    except InputError as e:
        print(f"ship_check: {e}", file=sys.stderr)
        return 2
    out = a.out or a.results / OUT_NAME
    write(doc, out, a.results)
    print(summary(doc))
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
