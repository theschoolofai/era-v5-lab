"""One scorer process for code RL tasks (stdio, pyfunc_asserts, pyfunc_check): reads requests on stdin, writes results on stdout, one JSON per line.

    python score_worker.py <uid_start> <uid_span> [--allow-quarantined]
    request  {"task": {...rl-data task record...}, "text": "<completion>"}
    reply    stdio_check.score(task, text) or pyfunc_check.score(task, text) by task["kind"],
             or {"worker_error": "..."} when scoring itself raised

Quarantined kinds (pyfunc_asserts, pyfunc_check) are refused unless --allow-quarantined is passed, matching
filter.py and pyfunc_check.refuse_if_quarantined.

Why a separate process: the trainer holds tens of GB (model, optimizer, sampler). Every program run is a fork, and a
fork copies the parent's page tables, so forking from the trainer costs far more than the program it starts. This
process is started before the models load and stays small, so its forks are cheap. It is as trusted as the trainer:
expected outputs live in its memory and never reach the sandboxed program, exactly as in stdio_check.score.
Each worker gets its own slice of the sandbox uid range (stdio_check.set_uid_range).
"""
import importlib.util
import json
import sys
from pathlib import Path

PYFUNC_KINDS = frozenset({"pyfunc_asserts", "pyfunc_check"})


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main() -> int:
    here = Path(__file__).resolve().parent
    sc = _load("g10_stdio_check_worker", here / "stdio_check.py")
    sc.set_uid_range(int(sys.argv[1]), int(sys.argv[2]))
    extra = sys.argv[3:]
    if extra and extra != ["--allow-quarantined"]:
        raise SystemExit(f"unexpected arguments: {extra!r} (only --allow-quarantined is supported)")
    allow_quarantined = "--allow-quarantined" in extra
    pc = None
    out = sys.stdout
    sys.stdout = sys.stderr  # nothing but replies may reach the reply pipe
    for line in sys.stdin:
        try:
            req = json.loads(line)
            task = req["task"]
            kind = task.get("kind")
            if kind in PYFUNC_KINDS:
                if pc is None:
                    pc = _load("g10_pyfunc_check_worker", here / "pyfunc_check.py")
                if not allow_quarantined:
                    pc.refuse_if_quarantined(kind)
                res = pc.score(task, req["text"])
            else:
                res = sc.score(task, req["text"])
        except Exception as e:  # noqa: BLE001  (reported to the trainer, which stops)
            res = {"worker_error": repr(e)[:500]}
        out.write(json.dumps(res) + "\n")
        out.flush()
    return 0


if __name__ == "__main__":
    sys.exit(main())
