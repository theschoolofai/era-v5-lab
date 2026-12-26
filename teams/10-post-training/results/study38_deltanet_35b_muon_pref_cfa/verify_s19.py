"""Pinned Study 15 verifier with finer labels for already-failed completions."""

from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path
import sys
_HERE = Path(__file__).resolve().parent
for _p in (_HERE, _HERE.parent.parent / "rl-data"):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

from verify_service import known_answers, opened_verifier, worker_init


def score(pair):
    import stdio_check

    uid, text = pair
    result = stdio_check.score(TASKS[uid], text)
    code, _ = stdio_check.extract_code(text)
    answer, reason = result["reward"], result["reason"]
    if answer:
        category = "pass"
    elif code is None:
        category = "no_code"
    elif "timeout" in reason.casefold():
        category = "timeout"
    elif reason == "wrong answer on a test":
        category = "wrong"
    else:
        try:
            compile(code, "<completion>", "exec")
        except (SyntaxError, ValueError):
            category = "syntax"
        else:
            category = "runtime"
    return answer, category, code is not None


if __name__ == "__main__":
    tests, private = sys.argv[1:3]
    known_answers(opened_verifier(private))
    with Path(tests).open() as stream:
        TASKS = {task["id"]: task for task in map(json.loads, stream)}
    with ProcessPoolExecutor(max_workers=8, mp_context=multiprocessing.get_context("fork"),
                             initializer=worker_init) as pool:
        print("READY", flush=True)
        for line in sys.stdin:
            print(json.dumps(list(pool.map(score, json.loads(line), chunksize=1))), flush=True)
