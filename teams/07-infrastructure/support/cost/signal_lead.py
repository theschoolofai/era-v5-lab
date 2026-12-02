"""Does the save on a time-cap warning fit inside the --signal lead? (TSAI, review of #1091)

In simple words: Slurm sends SIGUSR1 `lead` seconds before the time limit (`#SBATCH --signal=B:USR1@300` in
slurm/mainrun.sbatch). In that time the trainer finishes its step, saves, uploads and commits. If that takes
longer, SIGKILL comes first and the work since the last commit is lost (2,888 steps in the 30 Nov drill without
the line). 300 s was chosen on a 2 GiB checkpoint; the full model is far larger. This check takes the measured
save time of the LARGEST committed checkpoint, adds the upload delay and the time before the save starts, and
fails above `--max-share` (default 0.7) of the lead, leaving 30% for a slow day.

    # from a run's events (V5_EVENTS_DIR): commit_latency_s of the largest checkpoint.committed
    python support/cost/signal_lead.py --events <events dir> --before-save-s 51.5 --sbatch slurm/mainrun.sbatch
    # or numbers measured elsewhere (support/tools/bench_save.py, a dry run)
    python support/cost/signal_lead.py --save-s 95 --upload-delay-s 30 --before-save-s 52 --lead-s 300

commit_latency_s runs from the start of the background upload to the commit (write, upload, verify, manifest,
latest.json). The save stall before it (stall_s) is added too. --before-save-s is what runs after the warning but
before the save starts: the rest of the step and, if one is due, the evaluation (6.1 s + 45.4 s in dry run 2).
Exit 0 pass, 1 fail, 2 no input. --before-save-s is required (Suresh, review of #1162).

A PASS is evidence only for the checkpoint size it measured: rerun on the main run's first full-size save
(runbook section 14, main-run checklist).
"""
import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from common.events import read_all  # noqa: E402

SIGNAL_RE = re.compile(r"^#SBATCH\s+--signal=(?:[BR]+:)?[A-Z0-9]+@(\d+)\s*$", re.M)


def lead_from_sbatch(path: str) -> int:
    found = SIGNAL_RE.findall(open(path).read())
    if len(found) != 1:
        raise ValueError(f"{path}: expected one '#SBATCH --signal=...@<seconds>' line, found {len(found)}")
    return int(found[0])


def largest_commit(events: list) -> dict:
    commits = [e for e in events if e.get("event") == "checkpoint.committed" and "commit_latency_s" in e]
    if not commits:
        raise ValueError("no checkpoint.committed event with commit_latency_s")
    return max(commits, key=lambda e: (e.get("bytes", 0), e["commit_latency_s"]))


def check(save_s: float, lead_s: float, upload_delay_s: float = 0.0, before_save_s: float = 0.0,
          max_share: float = 0.7) -> dict:
    need = before_save_s + save_s + upload_delay_s
    return {"pass": need <= max_share * lead_s, "need_s": round(need, 2), "lead_s": lead_s,
            "share": round(need / lead_s, 3), "max_share": max_share, "save_s": save_s,
            "upload_delay_s": upload_delay_s, "before_save_s": before_save_s}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--events", help="V5_EVENTS_DIR of a run: uses its largest checkpoint.committed")
    src.add_argument("--save-s", type=float, help="measured save + commit time of the largest checkpoint")
    lead = ap.add_mutually_exclusive_group(required=True)
    lead.add_argument("--sbatch", help="read the lead from the script's '#SBATCH --signal=...@N' line")
    lead.add_argument("--lead-s", type=float)
    ap.add_argument("--upload-delay-s", type=float, default=0.0, help="extra upload time not in the measurement")
    ap.add_argument("--before-save-s", type=float, required=True,
                    help="rest of the step + a due evaluation (required: leaving it out made the check easier to pass)")
    ap.add_argument("--max-share", type=float, default=0.7)
    a = ap.parse_args(argv)
    try:
        lead_s = a.lead_s if a.lead_s is not None else lead_from_sbatch(a.sbatch)
        if a.events:
            c = largest_commit(read_all(a.events))
            save_s, src_txt = c.get("stall_s", 0.0) + c["commit_latency_s"], f"step {c.get('step')}, {c.get('bytes')} bytes"
        else:
            save_s, src_txt = a.save_s, "--save-s"
    except (OSError, ValueError) as e:
        print(f"signal_lead: {e}", file=sys.stderr)
        return 2
    if not lead_s > 0:
        print("signal_lead: lead must be > 0", file=sys.stderr)
        return 2
    r = check(save_s, lead_s, a.upload_delay_s, a.before_save_s, a.max_share)
    r["save_from"] = src_txt
    print(f"{'PASS' if r['pass'] else 'FAIL'} signal lead: need {r['need_s']} s of {lead_s:g} s "
          f"({r['share']:.0%}, limit {a.max_share:.0%}) = before save {a.before_save_s:g} + save {save_s:g} "
          f"({src_txt}) + upload delay {a.upload_delay_s:g}")
    print(json.dumps(r))
    return 0 if r["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
