#!/usr/bin/env python3
"""Release check: recompute each format's ship-table row from the per-item files (G12; TSAI's follow-up on #1104).

    python ship_check.py <results folder> [--base bf16] [--out <results folder>/ship_rows.json] [--gguf-sha256-from <chain.json>]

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
  4. ties the rows to the bytes and the model (TSAI, #1140 follow-up): per format the sha256 of the GGUF that was SCORED, from
     the e2e chain (<results folder>/chain.json is read when it exists, or the file given with --gguf-sha256-from, which must
     lie inside the results folder; its score stages must list the very per-item files hashed here) or from
     <format>/summary.json (run_meta.gguf_sha256, when the run wrote it); two sources that disagree are an error. Older runs have
     only gguf_bytes (run_wide_gguf.py itself writes only gguf_bytes today, so only an e2e chain.json gives a scored sha256):
     their rows say scored_gguf null, and nothing is invented. The model name and revision come from the chain
     and from every run_meta (model, model_revision); results of two models in one folder are an error; no name anywhere gives
     "model_identity": null. package_ollama.py compares them with the GGUFs it builds and with its own --model-id / --name.
  5. notes, never a verdict: a gated task of a passing row that dropped (95% interval entirely below zero) with McNemar p below
     0.05 gets the note "interval excludes zero" (row "notes"; a gain gets none). Every task also has "interval_excludes_zero"
     (true when the interval lies on either side of zero). As TSAI asked on #1081 and Soma Korada suggested in the G12 chat
     (1 Dec 05:35Z) for #1140.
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

SCHEMA = "ship_rows/2"          # /2: scored_gguf per row, model_identity, identity_files, gguf_sha256_from, notes (/1 files are refused)
P_NOTE = 0.05                           # a passing gated task that dropped, with McNemar p below this, gets the "interval excludes zero" note
CHAIN_NAME = "chain.json"
SUMMARY_NAME = "summary.json"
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
    summary = fmt_dir / SUMMARY_NAME
    if tasks and summary.exists():
        files[rel(summary, root)] = sha256_bytes(summary.read_bytes())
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


# ---- the bytes and the model --------------------------------------------------------------------------------------------
def _hex64(value, where: str) -> str:
    if not isinstance(value, str) or len(value) != 64 or any(c not in "0123456789abcdef" for c in value):
        raise InputError(f"{where}: {value!r} is not a lower-case sha256 (64 hex digits)")
    return value


def _read_json(path: Path) -> dict:
    try:
        doc = json.loads(path.read_bytes())
    except (OSError, ValueError) as e:
        raise InputError(f"{path}: not valid JSON ({e})")
    if not isinstance(doc, dict):
        raise InputError(f"{path}: not a JSON object")
    return doc


def chain_file(results: Path, given: Path | str | None) -> Path | None:
    """The chain.json to read: the one named (it must be a file inside the results folder, so that a recomputation finds it
    again), else <results>/chain.json if there is one."""
    if given is not None:
        p = Path(given)
        p = (p if p.is_absolute() or p.exists() else results / p).resolve()
        if not p.is_file():
            raise InputError(f"--gguf-sha256-from {given}: no such file")
        if results not in p.parents:
            raise InputError(f"--gguf-sha256-from {given}: the file must be inside the results folder {results.name}/ "
                             "(copy it there), so that the recorded hash can be checked again")
        return p
    auto = results / CHAIN_NAME
    return auto if auto.is_file() else None


def chain_scored(chain: dict, dirs: dict[str, Path], samples: dict[str, dict[str, str]], where: str) -> dict[str, dict]:
    """{format folder: {file, bytes, sha256}} of the GGUF each "score" stage of the chain scored. The stage must list the very
    per-item files hashed here (<folder>/<task>.samples.jsonl with the same sha256): a chain of another run is an error."""
    by_lower = {k.lower(): k for k in dirs}
    out: dict[str, dict] = {}
    for i, st in enumerate(chain.get("stages") or []):
        if not isinstance(st, dict) or st.get("stage") != "score" or not isinstance(st.get("format"), str):
            continue
        fmt = by_lower.get(st["format"].lower())
        if fmt is None:
            continue
        ins = [r for r in st.get("inputs") or [] if isinstance(r, dict)]
        if len(ins) != 1 or not str(ins[0].get("name", "")).endswith(".gguf"):
            raise InputError(f"{where}: score stage {i} ({st['format']}) must have exactly one GGUF input")
        ref = {"file": ins[0]["name"], "bytes": ins[0].get("bytes"),
               "sha256": _hex64(ins[0].get("sha256"), f"{where}: score stage {i} ({st['format']}) input")}
        listed = {r.get("name"): r.get("sha256") for r in st.get("outputs") or [] if isinstance(r, dict)}
        tied = 0
        for relname, have in samples.get(fmt, {}).items():
            if relname in listed:
                tied += 1
                if listed[relname] != have:
                    raise InputError(f"{where}: score stage {i} ({st['format']}) lists {relname} with another sha256 than the "
                                     "file in the results folder: this chain belongs to other per-item files")
        if not tied:
            raise InputError(f"{where}: score stage {i} ({st['format']}) lists none of the per-item files of {fmt}/: "
                             "this chain does not belong to this results folder")
        if tied != len(samples.get(fmt, {})):
            raise InputError(f"{where}: score stage {i} ({st['format']}) lists {tied} of the {len(samples.get(fmt, {}))} per-item "
                             f"files of {fmt}/: a file it does not list was not scored on this GGUF")
        if fmt in out and out[fmt]["sha256"] != ref["sha256"]:
            raise InputError(f"{where}: two score stages for {fmt} name different GGUFs")
        out[fmt] = ref
    return out


def scored_and_identity(results: Path, dirs: dict[str, Path], file_hashes: dict[str, dict[str, str]],
                        chain_from: Path | str | None) -> tuple[dict[str, dict | None], dict | None, dict[str, str], str | None]:
    """(scored GGUF per format folder or None, model_identity or None, identity_files, chain path relative to the folder or None)."""
    chain_path = chain_file(results, chain_from)
    chain = _read_json(chain_path) if chain_path else {}
    where = rel(chain_path, results) if chain_path else ""
    identity_files = {where: sha256_bytes(chain_path.read_bytes())} if chain_path else {}
    samples = {fmt: {r: h for r, h in files.items() if r.endswith(".samples.jsonl")} for fmt, files in file_hashes.items()}
    scored: dict[str, dict | None] = {fmt: None for fmt in dirs}
    for fmt, ref in (chain_scored(chain, dirs, samples, where) if chain_path else {}).items():
        scored[fmt] = {**ref, "from": where}
    names: dict[str, list[str]] = {}        # value -> every file that says it
    revisions: dict[str, list[str]] = {}
    if isinstance(chain.get("model"), str):
        names.setdefault(chain["model"], []).append(where)
    if isinstance(chain.get("revision"), str):
        revisions.setdefault(chain["revision"], []).append(where)
    for fmt, d in dirs.items():
        sj = d / SUMMARY_NAME
        if not sj.is_file() or not file_hashes[fmt]:
            continue
        label = rel(sj, results)
        meta = _read_json(sj).get("run_meta")
        meta = meta if isinstance(meta, dict) else {}
        if isinstance(meta.get("model"), str):
            names.setdefault(meta["model"], []).append(label)
        if isinstance(meta.get("model_revision"), str):
            revisions.setdefault(meta["model_revision"], []).append(label)
        sha = meta.get("gguf_sha256")
        if sha is not None:
            sha = _hex64(sha, f"{label}: run_meta.gguf_sha256")
            have = scored[fmt]
            if have and have["sha256"] != sha:
                raise InputError(f"{fmt}: {label} gguf_sha256 {sha[:12]} differs from {have['from']} ({have['sha256'][:12]})")
            if not have:
                scored[fmt] = {"file": meta.get("gguf"), "bytes": meta.get("gguf_bytes"), "sha256": sha, "from": label}
        have = scored[fmt]
        if have and have["bytes"] is not None and meta.get("gguf_bytes") is not None and have["bytes"] != meta["gguf_bytes"]:
            raise InputError(f"{fmt}: {have['from']} says {have['bytes']} bytes, {label} says gguf_bytes {meta['gguf_bytes']}")
    for what, found in (("model names", names), ("model revisions", revisions)):
        if len(found) > 1:
            raise InputError(f"the results name more than one of {what}: " + "; ".join(f"{v!r} ({', '.join(w)})" for v, w in found.items()))
    identity = None
    if names:
        identity = {"name": next(iter(names)), "revision": next(iter(revisions), None),
                    "from": sorted({w for ws in (*names.values(), *revisions.values()) for w in ws})}
    return scored, identity, identity_files, where or None


def interval_excludes_zero(r: dict) -> bool:
    return r["ci_low_points"] > 0 or r["ci_high_points"] < 0


def note_for(task: str, r: dict) -> str:
    return (f"{task}: interval excludes zero ({r['diff_points']:+.2f} points, 95% interval {r['ci_low_points']:+.2f} to "
            f"{r['ci_high_points']:+.2f}, McNemar p {r['mcnemar_p']:.3g}); the verdict is unchanged")


def build(results: Path, base_name: str = "bf16", gguf_sha256_from: Path | str | None = None) -> dict:
    """The ship_rows document for a results folder (paths in it are relative to the folder)."""
    results = results.resolve()
    if not results.is_dir():
        raise InputError(f"{results}: not a folder")
    logs_dir = results / "logs"
    dirs = format_dirs(results)
    base_key = next((k for k in dirs if k.lower() == base_name.lower()), None)
    if base_key is None:
        raise InputError(f"no base format {base_name!r} with per-item files in {results} (found: {', '.join(dirs) or 'none'})")
    loaded = {k: load_format(d, results) for k, d in dirs.items()}
    scored, identity, identity_files, chain_rel = scored_and_identity(results, dirs, {k: v[1] for k, v in loaded.items()},
                                                                       gguf_sha256_from)
    base_tasks, base_files = loaded[base_key]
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
             "scored_gguf": scored[base_key], "notes": [],
             "reasons": (["the reference format"] + base_reasons) if base_state != "eligible" else ["the reference format"],
             "guard": base_guard, "tasks": {t: {"n": len(v), "base_pct": 100 * sum(v.values()) / len(v)}
                                            for t, v in base_tasks.items()},
             "files": dict(base_files)}]
    order = {f.lower(): i for i, f in enumerate(FORMAT_ORDER)}
    for fmt in sorted((k for k in dirs if k != base_key), key=lambda k: (order.get(k.lower(), len(order)), k)):
        tasks, files = loaded[fmt]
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
        for r in numbers.values():
            r["interval_excludes_zero"] = interval_excludes_zero(r)
        notes = [note_for(t, r) for t, r in numbers.items()
                 if verdict == "pass" and r["gated"] and r["mcnemar_p"] < P_NOTE and r["ci_high_points"] < 0]
        rows.append({"format": fmt, "role": "quantized", "verdict": verdict, "rule_verdict": rule_verdict,
                     "scored_gguf": scored[fmt], "reasons": reasons, "notes": notes, "guard": guard, "tasks": numbers,
                     "files": {**files, **guard["files"]}})
    return {"schema": SCHEMA, "rule": rule_block(), "base": base_key, "base_files": base_files,
            "model_identity": identity, "identity_files": identity_files, "gguf_sha256_from": chain_rel,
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
        lines += [f"           note: {n}" for n in r["notes"]]
    ident = doc["model_identity"]
    lines.append("model: " + (f"{ident['name']} @ {ident['revision'] or 'no revision'}" if ident else "not named in the results (model_identity null)"))
    known = [r["format"] for r in doc["rows"] if r["scored_gguf"]]
    lines.append("scored GGUF sha256 recorded for: " + (", ".join(known) if known else "no format (the check ties to the format name only)"))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="folder with one sub-folder per format, each with <task>.samples.jsonl")
    ap.add_argument("--base", default="bf16")
    ap.add_argument("--out", type=Path, help=f"default <results>/{OUT_NAME}")
    ap.add_argument("--gguf-sha256-from", type=Path, metavar="CHAIN_JSON",
                    help=f"e2e chain.json that names the scored GGUF of each format (inside the results folder; default: <results>/{CHAIN_NAME} if present)")
    a = ap.parse_args(argv)
    try:
        doc = build(a.results, a.base, a.gguf_sha256_from)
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
