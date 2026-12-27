"""Long-lived CPU scorer. Only verifier outcomes cross the reply pipe."""
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
import os
from pathlib import Path
import sys
_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent.parent / "rl-data"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))
import subprocess
import tempfile


def opened_verifier(private):
    # Both the staging path and its working copy are root-only and tested by the verifier.
    os.environ["G10_STDIO_RUNNER"] = "local"
    os.environ["G10_STDIO_SECRET_PATHS"] = private
    import stdio_check
    stdio_check.preflight_isolation()
    return stdio_check


def fixture():
    task = {"id": "fixture", "tests": [{"input": "7\n", "output": "8\n"}]}
    candidates = ["print(int(input()) + 1)", "print(0)", "pass"]
    return task, [f"```python\n{code}\n```" for code in candidates]


def known_answers(verifier):
    task, candidates = fixture()
    got = [verifier.score(task, text)["reward"] for text in candidates]
    if got != [1, 0, 0]:
        raise RuntimeError("isolated verifier known-answer check failed")


def worker_init():
    import stdio_check
    n = multiprocessing.current_process()._identity[-1] - 1
    stdio_check.set_uid_range(61500 + n * 400, 400)


def score(pair):
    import stdio_check
    uid, text = pair
    task = TASKS.get(uid)
    if task is None:
        raise ValueError("missing verifier task")
    result = stdio_check.score(task, text)
    extractable = stdio_check.extract_code(text)[0] is not None
    if result["reward"]:
        reason = "pass"
    elif not extractable:
        reason = "parse"
    elif "timeout" in result["reason"].casefold():
        reason = "timeout"
    elif result["reason"] == "wrong answer on a test":
        reason = "wrong"
    else:
        reason = "runtime"
    return result["reward"], reason, extractable


if __name__ == "__main__":
    tests, private = sys.argv[1:3]
    verifier = opened_verifier(private)
    known_answers(verifier)
    if tests == "--preflight":
        task, candidates = fixture()
        with tempfile.TemporaryDirectory(prefix="s15-verifier-fixture-") as scratch:
            path = Path(scratch) / "tests.jsonl"
            path.write_text(json.dumps(task) + "\n")
            payload = json.dumps([["fixture", text] for text in candidates] * 8) + "\n"
            child = subprocess.run([sys.executable, __file__, str(path), scratch], input=payload,
                                   text=True, capture_output=True, check=True, timeout=120)
            ready, outcomes = child.stdout.splitlines()
            if ready != "READY" or [row[0] for row in json.loads(outcomes)] != [1, 0, 0] * 8:
                raise RuntimeError("parallel isolated scorer known-answer check failed")
        print("ISOLATED_VERIFIER_PASS good=1 wrong=0 stub=0 workers=8")
    else:
        with Path(tests).open() as stream:
            TASKS = {task["id"]: task for task in map(json.loads, stream)}
        with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("fork"),
                                 initializer=worker_init) as pool:
            print("READY", flush=True)
            for line in sys.stdin:
                result = list(pool.map(score, json.loads(line), chunksize=1))
                print(json.dumps(result), flush=True)
