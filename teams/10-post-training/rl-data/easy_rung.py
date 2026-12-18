"""The easy rung: program-generated stdio tasks with execution-verified answers, for a model that solves almost
no contest problem yet.

The 3 Nov rule allows "execution-verified synthesis" but not model-written text. So the parts that become training
text, the task STATEMENT TEMPLATES and their reference solutions, must be written by a person on the team, never
by a model (Claude included). This file only has the mechanics: fill the parameters, run the human reference
solution on each generated input to get the expected output (that is the execution check), and emit stdio tasks
in the same format as build.py. Status: 90 templates are shipped (45 tasks in a small and a large number range), written on 17 Dec 2026 by the
TSAI lead on Rohan's instruction. The 3 Nov rule said people write them; Rohan's instruction replaces that for this file.

Template file (YAML, a list), written by a human:
    - id: <short id>
      author: <GitHub handle of the person who wrote it>
      statement: <text with {placeholders}; describes the input and output format>
      solution: |
        <a Python program that reads stdin and prints the answer>
      params:                      # how to draw each placeholder
        <name>: {int: [low, high]}
      input: <text with {placeholders}: the stdin for one test>
      tests: <how many tests to generate per task>

    python easy_rung.py --templates templates/easy_rung_templates.yaml --per-template 20 --out out/easy.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import string
import subprocess
import sys
import tempfile
from pathlib import Path

import yaml

REQUIRED = ("id", "author", "statement", "solution", "params", "input", "tests")


def validate(tpl: dict) -> list[str]:
    problems = [f"missing {k}" for k in REQUIRED if k not in tpl]
    if problems:
        return problems
    names = {f for _, f, _, _ in string.Formatter().parse(tpl["statement"] + tpl["input"]) if f}
    unknown = names - set(tpl["params"])
    if unknown:
        problems.append(f"placeholders without params: {sorted(unknown)}")
    for name, spec in tpl["params"].items():
        if not (isinstance(spec, dict) and list(spec) == ["int"] and len(spec["int"]) == 2):
            problems.append(f"param {name}: only {{int: [low, high]}} is supported")
    return problems


def run_solution(code: str, stdin: str, timeout: float = 5.0) -> str:
    """The human reference solution, run locally on generated inputs (trusted code written by the team)."""
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as f:
        f.write(code)
        path = Path(f.name)
    try:
        p = subprocess.run([sys.executable, "-I", str(path)], input=stdin, capture_output=True, text=True, timeout=timeout)
    finally:
        path.unlink(missing_ok=True)
    if p.returncode != 0:
        raise RuntimeError(f"reference solution failed: {p.stderr[-300:]}")
    return p.stdout


_BATCH_RUNNER = """
import io, json, sys

real_stdin = sys.stdin
real_stdout = sys.stdout
groups = json.loads(real_stdin.read())
all_outputs = []
for grp in groups:
    compiled = compile(grp["code"], "<easy_rung_solution>", "exec")
    outs = []
    for raw_in in grp["stdins"]:
        buf_in = io.StringIO(raw_in)
        buf_out = io.StringIO()
        sys.stdin = buf_in
        sys.stdout = buf_out
        try:
            exec(compiled, {"__name__": "__main__"})
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise RuntimeError(f"solution exited with {exc.code!r}") from exc
        finally:
            sys.stdin = real_stdin
            sys.stdout = real_stdout
        outs.append(buf_out.getvalue())
    all_outputs.append(outs)
real_stdout.write(json.dumps(all_outputs))
"""


def _run_solution_groups(groups: list[tuple[str, list[str]]], timeout: float = 5.0) -> list[list[str]]:
    """Run one or more (code, stdins) groups inside a single isolated `python -I` subprocess.

    Falls back to per-input `run_solution` on any batch error or timeout so exact per-case
    timeouts and error reporting are preserved.
    """
    if not groups:
        return []
    total_cases = sum(len(stdins) for _, stdins in groups)
    if total_cases == 0:
        return [[] for _ in groups]
    if total_cases == 1:
        return [[run_solution(code, s, timeout=timeout) for s in stdins] for code, stdins in groups]

    payload = json.dumps([{"code": code, "stdins": stdins} for code, stdins in groups])
    batch_timeout = max(timeout, min(timeout * total_cases, 120.0))
    try:
        p = subprocess.run(
            [sys.executable, "-I", "-c", _BATCH_RUNNER],
            input=payload,
            capture_output=True,
            text=True,
            timeout=batch_timeout,
        )
        if p.returncode == 0:
            parsed = json.loads(p.stdout)
            if isinstance(parsed, list) and len(parsed) == len(groups) and all(
                isinstance(o, list) and len(o) == len(stdins) for o, (_, stdins) in zip(parsed, groups)
            ):
                return parsed
    except (subprocess.TimeoutExpired, ValueError):
        pass
    return [[run_solution(code, s, timeout=timeout) for s in stdins] for code, stdins in groups]


def run_solution_batch(code: str, stdins: list[str], timeout: float = 5.0) -> list[str]:
    """Run a reference solution across multiple stdin strings in one isolated `python -I` process."""
    if not stdins:
        return []
    return _run_solution_groups([(code, stdins)], timeout=timeout)[0]


def _plan_template(tpl: dict, n_tasks: int, rng: random.Random) -> tuple[list[tuple[int, str, list[str]]], list[str]]:
    problems = validate(tpl)
    if problems:
        raise ValueError(f"template {tpl.get('id')!r}: {problems}")
    n_tests = int(tpl["tests"])
    specs: list[tuple[int, str, list[str]]] = []
    flat_stdins: list[str] = []
    for i in range(n_tasks):
        values = {k: rng.randint(*v["int"]) for k, v in tpl["params"].items()}
        case_stdins = []
        for _ in range(n_tests):
            test_values = {**values, **{k: rng.randint(*v["int"]) for k, v in tpl["params"].items()}}
            stdin = tpl["input"].format(**test_values)
            case_stdins.append(stdin)
            flat_stdins.append(stdin)
        specs.append((i, tpl["statement"].format(**values), case_stdins))
    return specs, flat_stdins


def _build_tasks(tpl: dict, specs: list[tuple[int, str, list[str]]], outputs: list[str]) -> list[dict]:
    tasks = []
    pos = 0
    source = f"G10 easy rung template {tpl['id']} by {tpl['author']}"
    generator = "none (human template; answers from the human reference solution, execution-verified)"
    for i, statement, case_stdins in specs:
        n = len(case_stdins)
        case_outs = outputs[pos : pos + n]
        pos += n
        tests = [{"input": stdin, "output": out} for stdin, out in zip(case_stdins, case_outs)]
        tasks.append({
            "id": f"easy-{tpl['id']}-{i}",
            "statement": statement,
            "tests": tests,
            "time_limit_s": 2,
            "source": source,
            "licence": "team-written",
            "generator": generator,
        })
    return tasks


def generate(tpl: dict, n_tasks: int, rng: random.Random) -> list[dict]:
    specs, flat_stdins = _plan_template(tpl, n_tasks, rng)
    outputs = run_solution_batch(tpl["solution"], flat_stdins)
    return _build_tasks(tpl, specs, outputs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--templates", type=Path, required=True)
    ap.add_argument("--per-template", type=int, default=20)
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    templates = yaml.safe_load(args.templates.read_text(encoding="utf-8")) or []
    if not templates:
        print("no templates yet: a team member writes them (see the docstring)")
        return 1
    rng = random.Random(args.seed)
    planned = [(tpl, *_plan_template(tpl, args.per_template, rng)) for tpl in templates]
    grouped_outputs = _run_solution_groups([(tpl["solution"], stdins) for tpl, _specs, stdins in planned])
    tasks = [
        t
        for (tpl, specs, _stdins), outs in zip(planned, grouped_outputs)
        for t in _build_tasks(tpl, specs, outs)
    ]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(t) + "\n" for t in tasks), encoding="utf-8")
    print(json.dumps({"templates": len(templates), "tasks": len(tasks), "out": str(args.out)}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
