"""Pass-rate filter: keep the tasks a given model sometimes solves.

GRPO learns only from groups whose rewards differ. A task the model never solves (or always solves) adds no
signal, only cost (DAPO's dynamic sampling drops such groups, arXiv 2503.14476). So before RL, sample k answers
per task from the starting model and keep tasks with 0 < pass rate < 1. Rerun it for each new starting model.

    python filter.py --tasks out/tasks.jsonl --server http://127.0.0.1:8080 --k 8 --model-name M --model-id <checkpoint hash> --out out/manifest.json

The sampler is any OpenAI-compatible chat endpoint. The manifest lists every task with its pass rate and the keep decision, plus the model
and sampling settings; it holds ids and numbers, not task text.

What the run guarantees:
  * Before any sampling: task ids are unique, k > 0, and every task has a known `kind` with its required fields. A violation is a SCHEMA
    error and the run is refused with the list; nothing is scored as 0 because of a bad record.
  * Task kinds (KINDS): math (problem, answer; math_check), stdio (statement, tests; stdio_check), function (pyfunc_asserts and pyfunc_check;
    pyfunc_check). The function kinds are QUARANTINED (their checking shares an interpreter with the candidate) and are refused.
  * Four error classes, kept apart: schema (above), service (HTTP, timeout, malformed reply from the sampler), dependency (a module the scorer
    needs is missing), grader (the scorer crashed). Only a scored wrong answer is a 0. Service and dependency errors are retried with a bounded
    policy (RetryPolicy); a sample that still has an error leaves its task UNRESOLVED. If any task is UNRESOLVED the manifest is still written
    (published: false, with the list) and the exit code is 2.
  * `--checkpoint` is a jsonl file, one line per successful sample, appended and fsynced. A line is reused on restart only when its whole key
    matches: sha256 of the task, the model name and id, the grader and environment version, the sampling parameters, the prompt and the sample
    number. Errors are never written. A torn last line is ignored.
  * pass_rate is solved / k and lies in [0, 1]. Jobs are generated lazily with a bounded number in flight.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import importlib.util
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Iterator

import math_check
import pyfunc_check
import stdio_check

PROMPT_SUFFIX = ("\n\nWrite a Python 3 program that reads the input from standard input and prints the answer to "
                 "standard output. Reply with the complete program in one ```python block.")
MATH_SUFFIX = "\n\nReason step by step, then give the final answer in \\boxed{}."
FUNCTION_SUFFIX = "\n\nReply with the complete Python solution in one ```python block."

SCHEMA, SERVICE, DEPENDENCY, GRADER = "schema", "service", "dependency", "grader"
UNRESOLVED = "unresolved"


from task_schema import SchemaError, decide_counts, validate_record  # noqa: E402  (the one task contract)


class ServiceError(RuntimeError):
    """The sampler failed: HTTP error, timeout, or an unusable reply."""


@dataclass(frozen=True)
class RetryPolicy:
    max_attempts: int = 3
    base_delay_s: float = 1.0
    factor: float = 2.0
    max_delay_s: float = 30.0

    def delay(self, attempt: int) -> float:
        return min(self.max_delay_s, self.base_delay_s * self.factor ** (attempt - 1))


def _nonempty_str(t, f):
    return isinstance(t.get(f), str) and bool(t[f].strip())


def _nonempty_list(t, f):
    return isinstance(t.get(f), list) and len(t[f]) > 0


def _math_prompt(t):
    return t["problem"] + MATH_SUFFIX


def _stdio_prompt(t):
    return t["statement"] + PROMPT_SUFFIX


def _function_prompt(t):
    extra = f"\n\nStarting code:\n```python\n{t['starter_code']}\n```" if t.get("starter_code") else ""
    return t["statement"] + extra + FUNCTION_SUFFIX


def _math_preflight(t):
    if importlib.util.find_spec("math_verify") is None:
        raise pyfunc_check.DependencyError(["math_verify"])


def _function_preflight(t):
    pyfunc_check.check_dependencies(t)


@dataclass(frozen=True)
class Kind:
    name: str
    fields: tuple
    prompt: Callable
    score: Callable
    grader_files: tuple
    preflight: Callable | None = None


KINDS: dict[str, Kind] = {
    "math": Kind("math", ("problem:s", "answer:s"), _math_prompt, math_check.score, ("math_check.py",), _math_preflight),
    "stdio": Kind("stdio", ("statement:s", "tests:l"), _stdio_prompt, stdio_check.score, ("stdio_check.py",)),
    "function": Kind("function", ("statement:s",), _function_prompt, pyfunc_check.score, ("pyfunc_check.py", "stdio_check.py"), _function_preflight),
}
TASK_KIND = {"math": "math", "stdio": "stdio", "pyfunc_asserts": "function", "pyfunc_check": "function"}
EXTRA_FIELDS = {"pyfunc_asserts": ("tests:l",), "pyfunc_check": ("starter_code:s", "entry_point:s", "test:s")}


def kind_of(task: dict) -> Kind:
    k = task.get("kind")
    if k not in TASK_KIND:
        raise SchemaError(f"task {task.get('id')!r}: unknown or missing kind {k!r}")
    return KINDS[TASK_KIND[k]]


def validate_task(task: dict) -> Kind:
    return KINDS[validate_record(task)]


def validate_run(tasks: list[dict], k) -> None:
    """Raise SchemaError listing every problem. Called before any sampling."""
    problems = []
    if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
        problems.append(f"k must be a positive integer, got {k!r}")
    seen, dupes = set(), set()
    for t in tasks:
        tid = t.get("id") if isinstance(t, dict) else None
        if tid in seen:
            dupes.add(tid)
        seen.add(tid)
        try:
            validate_task(t)
        except SchemaError as e:
            problems.append(str(e))
    if dupes:
        problems.append("duplicate task ids: " + ", ".join(sorted(map(str, dupes))[:20]))
    if problems:
        raise SchemaError("; ".join(problems[:50]) + (f" (+{len(problems) - 50} more)" if len(problems) > 50 else ""))


def chat_sampler(server: str, temperature: float, max_tokens: int) -> Callable[[str, int], str]:
    """The OpenAI-compatible sampler. Besides the text it keeps, per thread, what the server reported (token usage, finish reason, truncation, latency) for `sample.usage()`,
    so the attempt receipt can record it. A reply without a usage block leaves `usage_known` false: unknown is never zero."""
    import threading
    local = threading.local()

    def sample(prompt: str, seed: int) -> str:
        body = {"messages": [{"role": "user", "content": prompt}], "temperature": temperature, "top_p": 0.95,
                "max_tokens": max_tokens, "seed": seed}
        req = urllib.request.Request(server.rstrip("/") + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        local.usage = None
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=600) as r:
                doc = json.load(r)
            text = doc["choices"][0]["message"]["content"]
            u = doc.get("usage") or {}
            fin = doc["choices"][0].get("finish_reason")
            local.usage = {"prompt_tokens": u.get("prompt_tokens"), "completion_tokens": u.get("completion_tokens"), "finish_reason": fin, "truncated": fin == "length",
                           "latency_s": round(time.monotonic() - t0, 3), "served_model": doc.get("model")}
        except (urllib.error.URLError, TimeoutError, OSError, ValueError, KeyError, IndexError, TypeError) as e:
            raise ServiceError(f"{type(e).__name__}: {e}") from e
        if not isinstance(text, str):
            raise ServiceError("reply has no text")
        return text
    sample.usage = lambda: getattr(local, "usage", None)
    return sample


def decide(passes: list[int]) -> str:
    if not passes:
        raise SchemaError("no samples")
    return decide_counts(len(passes), sum(passes), len(passes), min_k=1)    # k = 1 is a diagnostic run: the release validator refuses it


def _canon(obj) -> bytes:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()


def task_hash(task: dict) -> str:
    return hashlib.sha256(_canon(task)).hexdigest()


def grader_version(kind: Kind) -> str:
    """Hash of the scorer files, the sandbox image and the Python version, plus math-verify's version when it is installed."""
    h = hashlib.sha256()
    here = Path(__file__).resolve().parent
    for f in kind.grader_files:
        h.update((here / f).read_bytes())
    h.update(stdio_check.IMAGE.encode())
    h.update(sys.version.encode())
    try:
        from importlib.metadata import version
        h.update(version("math-verify").encode())
    except Exception:  # noqa: BLE001
        h.update(b"no-math-verify")
    return h.hexdigest()[:16]


def sample_key(task: dict, kind: Kind, prompt: str, seed: int, ident: dict, sampling: dict, grader: str) -> str:
    return hashlib.sha256(_canon({"task": task_hash(task), "model": ident, "grader": grader, "sampling": sampling,
                                  "prompt": hashlib.sha256(prompt.encode()).hexdigest(), "seed": seed})).hexdigest()


class Checkpoint:
    """Append-only jsonl of successful samples; fsynced per line. Keys are whole-run keys (see the module docstring)."""

    def __init__(self, path: Path | None):
        self.path, self.done, self.torn = path, {}, 0
        self._f = None
        if path is None:
            return
        if path.exists():
            with open(path, "rb") as f:
                for raw in f:
                    try:
                        rec = json.loads(raw)
                        if rec["reward"] in (0, 1) and isinstance(rec["key"], str):
                            self.done[rec["key"]] = rec["reward"]
                            continue
                    except (ValueError, KeyError, TypeError):
                        pass
                    self.torn += 1
            # a torn last line has no newline: start the next record on a new line
            with open(path, "rb") as f:
                f.seek(0, 2)
                size = f.tell()
                if size:
                    f.seek(size - 1)
                    needs_nl = f.read(1) != b"\n"
                else:
                    needs_nl = False
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            needs_nl = False
        self._f = open(path, "ab")
        if needs_nl:
            self._f.write(b"\n")

    def add(self, key: str, task_id: str, seed: int, reward: int) -> None:
        self.done[key] = reward
        if self._f:
            self._f.write(_canon({"key": key, "task_id": task_id, "seed": seed, "reward": reward}) + b"\n")
            self._f.flush()
            os.fsync(self._f.fileno())

    def close(self):
        if self._f:
            self._f.close()


def _with_retry(fn, policy: RetryPolicy, retry_on: tuple, sleep: Callable[[float], None]):
    attempt = 1
    while True:
        try:
            return fn()
        except retry_on:
            if attempt >= policy.max_attempts:
                raise
            sleep(policy.delay(attempt))
            attempt += 1


def _timed_out(e: BaseException) -> bool:
    """A timeout however it arrives: raised directly, as the cause of a ServiceError, or (a connect timeout) as the reason of the URLError that is that cause."""
    for x in (e, e.__cause__, getattr(e.__cause__, "reason", None)):
        if isinstance(x, TimeoutError):
            return True
    return False


def run_filter(tasks: list[dict], sample: Callable[[str, int], str], k: int, score: Callable[[dict, str], dict] | None = None,
               workers: int = 4, *, checkpoint: Path | None = None, ident: dict | None = None, sampling: dict | None = None,
               retry: RetryPolicy = RetryPolicy(), sleep: Callable[[float], None] = time.sleep, allow_quarantined: bool = False,
               on_row: Callable[[dict], None] | None = None, max_in_flight: int | None = None, rollout_log=None) -> list[dict]:
    """Rows in task order. Raises SchemaError (before any sampling) for a bad run; errors per sample leave a task UNRESOLVED."""
    validate_run(tasks, k)
    if not allow_quarantined:
        for t in tasks:
            pyfunc_check.refuse_if_quarantined(t["kind"])
    ident, sampling = ident or {}, sampling or {}
    kinds = {t["id"]: validate_task(t) for t in tasks}
    graders = {name: grader_version(kd) for name, kd in KINDS.items()}
    ck = Checkpoint(checkpoint)
    state = {t["id"]: {"rewards": {}, "errors": {}} for t in tasks}  # per task: seed -> reward, seed -> (class, detail)
    pre_errors: dict[str, tuple[str, str]] = {}
    for t in tasks:  # capability check, before sampling
        kd = kinds[t["id"]]
        if score is None and kd.preflight:
            try:
                kd.preflight(t)
            except pyfunc_check.DependencyError as e:
                pre_errors[t["id"]] = (DEPENDENCY, str(e))

    def jobs() -> Iterator[tuple[dict, int]]:
        for t in tasks:
            if t["id"] in pre_errors:
                continue
            for s in range(k):
                yield t, s

    def one(job):
        t, s = job
        kd = kinds[t["id"]]
        prompt = kd.prompt(t)
        key = sample_key(t, kd, prompt, 1000 + s, ident, sampling, graders[TASK_KIND[t["kind"]]])
        if key in ck.done:
            return t["id"], s, key, ck.done[key], None, True
        if checkpoint is not None and rollout_log is not None and (journalled := rollout_log.verdict(key)) is not None:
            return t["id"], s, key, journalled, None, False      # graded before a crash, checkpoint line lost: reuse the journalled verdict (no second call, no second grade); the checkpoint line is written now. Only with a checkpoint: a run without one re-samples by design

        model_id, sampling_sha = ident.get("model_id", "unknown"), hashlib.sha256(_canon(sampling)).hexdigest()

        def physical():
            """ONE physical inference call: journalled BEFORE it is made (the ordinal is allocated durably, in one step) and again when it ends, so a retry is a new row and a timed-out call is still counted."""
            cid = None
            if rollout_log is not None:
                if not ident.get("run"):
                    raise ServiceError("an accounted run needs ident['run']: an unlabelled execution cannot spend")
                cid = rollout_log.dispatch_next(key, run=ident["run"], task_id=t["id"], seed=1000 + s, model_id=model_id, sampling_sha256=sampling_sha)
            try:
                text = sample(prompt, 1000 + s)
            except Exception as e:  # noqa: BLE001
                if rollout_log is not None:
                    u = (getattr(sample, "usage", None) or (lambda: None))() or {}
                    rollout_log.result(cid, outcome="timeout" if _timed_out(e) else "service_error", usage=u, error=f"{type(e).__name__}: {e}")
                raise
            u = (getattr(sample, "usage", None) or (lambda: None))() or {}
            if rollout_log is not None:
                served = u.get("served_model")
                if served is None and not ident.get("deployment_proven"):
                    rollout_log.result(cid, outcome="model_mismatch", usage=u, error="the server did not report its model and no deployment proof is configured")
                    raise ServiceError("the server reported no model and ident['deployment_proven'] is not set: a label alone does not establish checkpoint content")
                if served is not None and model_id != "unknown" and served != model_id:
                    rollout_log.result(cid, outcome="model_mismatch", usage=u, error=f"served {served!r}, configured {model_id!r}")
                    raise ServiceError(f"the server answered with model {served!r}, not the configured {model_id!r}")
                rollout_log.result(cid, outcome="generated", usage=u)
            return text

        def grade_receipt(outcome, reward=None, cpu=None, wall=None):
            if rollout_log is not None:
                rollout_log.grade(key, outcome=outcome, reward=reward, verifier_cpu_s=cpu, verifier_wall_s=wall, task_id=t["id"])
        try:
            text = _with_retry(physical, retry, (Exception,), sleep)
        except Exception as e:  # noqa: BLE001
            return t["id"], s, key, None, (SERVICE, f"{type(e).__name__}: {e}"), False
        if not isinstance(text, str):
            return t["id"], s, key, None, (SERVICE, "sampler returned no text"), False
        scorer = score or kd.score
        t_wall = time.monotonic()
        try:
            res = _with_retry(lambda: scorer(t, text), retry, (pyfunc_check.DependencyError, ModuleNotFoundError), sleep)
            reward = res["reward"]
            if isinstance(reward, bool) or reward not in (0, 1):
                raise ValueError(f"reward {reward!r} is not 0 or 1")
            reward = int(reward)
        except (pyfunc_check.DependencyError, ModuleNotFoundError) as e:
            grade_receipt("dependency_error", wall=round(time.monotonic() - t_wall, 3))
            return t["id"], s, key, None, (DEPENDENCY, f"{type(e).__name__}: {e}"), False
        except Exception as e:  # noqa: BLE001
            grade_receipt("grader_error", wall=round(time.monotonic() - t_wall, 3))
            return t["id"], s, key, None, (GRADER, f"{type(e).__name__}: {e}"), False
        grade_receipt("ok", reward=reward, cpu=res.get("cpu_s"), wall=round(time.monotonic() - t_wall, 3))      # CPU only when the grader reports it: this process's own CPU is not the verifier's
        return t["id"], s, key, reward, None, False

    by_id = {t["id"]: t for t in tasks}
    remaining = {t["id"]: (0 if t["id"] in pre_errors else k) for t in tasks}
    rows: dict[str, dict] = {}

    def finish(tid: str):
        t, st = by_id[tid], state[tid]
        errs = dict(st["errors"])
        if tid in pre_errors:
            errs[-1] = pre_errors[tid]
        solved = sum(st["rewards"].values())
        row = {"id": tid, "source": t.get("source"), "licence": t.get("licence"), "generator": t.get("generator"),
               "rating": t.get("rating"), "kind": t["kind"], "k": k, "scored": len(st["rewards"]), "solved": solved}
        if errs:
            classes = sorted({c for c, _ in errs.values()})
            row.update(pass_rate=None, decision=UNRESOLVED, error_classes=classes,
                       error_samples=len(errs), error_example=next(iter(errs.values()))[1][:200])
        else:
            row.update(pass_rate=round(solved / k, 3), decision=decide(list(st["rewards"].values())))
            assert 0.0 <= row["pass_rate"] <= 1.0
        if rollout_log is not None:
            rollout_log.decision(tid, row["decision"])
        rows[tid] = row
        if on_row:
            on_row(row)

    for tid in pre_errors:
        finish(tid)
    cap = max_in_flight or workers * 4
    try:
        with cf.ThreadPoolExecutor(workers) as ex:
            it, pending = jobs(), set()
            exhausted = False
            while pending or not exhausted:
                while not exhausted and len(pending) < cap:
                    job = next(it, None)
                    if job is None:
                        exhausted = True
                        break
                    pending.add(ex.submit(one, job))
                if not pending:
                    break
                done, pending = cf.wait(pending, return_when=cf.FIRST_COMPLETED)
                for fut in done:
                    tid, s, key, reward, err, cached = fut.result()
                    if err:
                        state[tid]["errors"][s] = err
                    else:
                        state[tid]["rewards"][s] = reward
                        if not cached:
                            ck.add(key, tid, 1000 + s, reward)
                    remaining[tid] -= 1
                    if remaining[tid] == 0:
                        finish(tid)
    finally:
        ck.close()
    return [rows[t["id"]] for t in tasks]


def _unresolved(rows: Iterable[dict]) -> list[dict]:
    return [r for r in rows if r["decision"] == UNRESOLVED]


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", type=Path, required=True)
    ap.add_argument("--server", default="http://127.0.0.1:8080")
    ap.add_argument("--model-name", default="unknown", help="recorded in the manifest and in every checkpoint key")
    ap.add_argument("--run", default=None, help="the run label every rollout receipt carries (required with --rollout-log)")
    ap.add_argument("--deployment-proven", action="store_true", help="the operator has proven that this endpoint serves --model-id even though it does not report its model")
    ap.add_argument("--model-id", default="unknown", help="checkpoint identity (a hash or tag of the weights); part of every checkpoint key")
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--max-tokens", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--checkpoint", type=Path, default=None, help="per-sample jsonl; reused on restart under the same complete key")
    ap.add_argument("--rollout-log", type=Path, default=None, help="durable attempt receipts (usage, finish reason, latency, outcome, verifier CPU), one line per attempt; needs a real --model-id")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    tasks = [json.loads(l) for l in args.tasks.read_text(encoding="utf-8").splitlines() if l.strip()]
    tasks = tasks[: args.limit or None]
    sampling = {"temperature": args.temperature, "top_p": 0.95, "max_tokens": args.max_tokens, "k": args.k, "seed_base": 1000}
    ident = {"model_name": args.model_name, "model_id": args.model_id, "run": args.run, "deployment_proven": args.deployment_proven}
    if args.rollout_log and (not args.run or args.model_id == "unknown"):
        print("refused: an accounted run (--rollout-log) needs --run and a real --model-id")
        return 2
    if args.rollout_log and not args.checkpoint:
        print("refused: an accounted run needs --checkpoint too: without it a second invocation re-sends every sample and spends again")
        return 2
    rows_path = args.out.with_name(args.out.name + ".rows.jsonl")
    rows_path.parent.mkdir(parents=True, exist_ok=True)
    rows_f = open(rows_path, "a", encoding="utf-8")

    def on_row(row):
        rows_f.write(json.dumps(row) + "\n")
        rows_f.flush()
        os.fsync(rows_f.fileno())

    t0 = time.time()
    try:
        rows = run_filter(tasks, chat_sampler(args.server, args.temperature, args.max_tokens), args.k, workers=args.workers,
                          checkpoint=args.checkpoint, ident=ident, sampling=sampling, on_row=on_row,
                          rollout_log=__import__('rollout_log').RolloutLog(args.rollout_log) if args.rollout_log else None)
    except (SchemaError, pyfunc_check.QuarantinedKindError) as e:
        print(f"refused: {e}", file=sys.stderr)
        return 2
    finally:
        rows_f.close()
    bad = _unresolved(rows)
    counts = {d: sum(r["decision"] == d for r in rows) for d in ("keep", "too_hard", "too_easy", UNRESOLVED)}
    manifest = {"model": args.model_name, "model_id": args.model_id, "k": args.k, "temperature": args.temperature, "tasks": len(rows),
                **counts, "published": not bad, "unresolved_ids": [r["id"] for r in bad],
                "minutes": round((time.time() - t0) / 60, 1), "rows": rows}
    _write_atomic(args.out, json.dumps(manifest, indent=1))
    print(json.dumps({k: v for k, v in manifest.items() if k not in ("rows", "unresolved_ids")}))
    if bad:
        print(f"NOT PUBLISHED: {len(bad)} task(s) UNRESOLVED: " + ", ".join(r["id"] for r in bad[:50]), file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
