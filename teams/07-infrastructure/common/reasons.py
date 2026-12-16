"""Every code and cause our system can report, in plain words, with what to do next (monitoring guide).

In simple words: a number like 78 or a word like "IntegrityError" means nothing at 4 a.m. This table is the
one place that says, for each of them: what happened, what the system already did by itself, and what a person
does now. The job wrapper copies the answer into the Slurm job comment and the job log, the alert watcher puts
it in every page, and `python metrics/explain.py <code>` prints it.

Each entry:
    title    short label, shown in `squeue` / `scontrol show job` comments
    severity high (act now) | medium (today) | low (weekly) | none (nothing to do)
    meaning  what happened
    auto     what the system already did, without anyone
    you_do   what a person does now ("nothing" is a valid answer)
    alert    the metric in metrics/catalog.yaml that fires for it, if any
"""
import glob
import json
import os
import time

EXIT_DONE, EXIT_RETRY, EXIT_FATAL = 0, 75, 78

ROLLBACK = ("roll back: sbatch --export=ALL,TRAIN_EXTRA=\"--from-step <last good step> --skip <N> "
            "--branch <new name>\" slurm/mainrun.sbatch (last good step: python ckpt/ckpt.py list --run <run>)")

# ------------------------------------------------------------------ exit codes of a training job (ADR 0001 §6)
EXIT_CODES = {
    0: dict(title="DONE", severity="none", meaning="Training finished and the final checkpoint is committed.",
            auto="Slurm marks the job COMPLETED.", you_do="nothing"),
    75: dict(title="RETRY", severity="none",
             meaning="The job stopped in a safe state (it just saved, or there was nothing to save) and asks to run "
                     "again. Also used for one-off crashes.",
             auto="Slurm requeues the job (RequeueExit=75); it restarts from latest.json, on another node if needed.",
             you_do="nothing, unless it repeats: then see Q-05 (interruptions) and the cause in the job comment"),
    78: dict(title="HELD", severity="high",
             meaning="The job stopped and must NOT be retried: retrying would burn GPU hours for nothing (NaN, loss "
                     "spike, failed restore checks, changed environment, or a crash loop).",
             auto="Slurm holds the job (RequeueExitHold=78; squeue shows SPECIAL_EXIT / JobHeldUser). Nothing bad "
                  "was saved.",
             you_do="read the cause in the job comment (scontrol show job <id> | grep Comment) and follow its "
                    "entry here; then `scontrol release <id>` or submit the fix", alert="Q-02"),
}

# What a raw exit code from the trainer usually means before the wrapper maps it to 75 (or 78 after a loop).
RAW_EXIT = {
    1: "Python error (an uncaught exception, often a NCCL error raised by TORCH_NCCL_ASYNC_ERROR_HANDLING)",
    2: "the trainer refused its command line (argparse's error, e.g. \"Use a fresh output directory\"): the same "
       "command is refused on every attempt, so fix the command or the run's folder",
    124: "a command timed out",
    134: "abort (SIGABRT), often NCCL or CUDA aborting the process",
    137: "killed with SIGKILL: out of memory (kernel OOM killer), kill -9, or Slurm after KillWait",
    139: "segmentation fault (SIGSEGV): a crash in native code (CUDA, NCCL, a custom kernel)",
    143: "SIGTERM not handled by the trainer",
}

# ------------------------------------------------------------------ causes (the `cause` field of events)
CAUSES = {
    # job ends (job.ended / job.requeued / job.held, from queue/job_queue.py)
    "done": dict(title="finished", severity="none", meaning="Training reached its last step.",
                 auto="final checkpoint committed", you_do="nothing"),
    "saved_and_stopped": dict(
        title="saved and stopped", severity="none",
        meaning="A stop signal arrived (preemption, spot notice, health drain or an operator), the job saved, "
                "and stopped.",
        auto="emergency checkpoint committed; Slurm requeues the job, it restarts from that checkpoint (≈0 work lost)",
        you_do="nothing"),
    "time_cap": dict(
        title="time cap reached: held", severity="high",
        meaning="The trainer reached run.max_time_min (the wall time of all attempts of the run) before run.steps, "
                "with a checkpoint store (#2052). Its last step is committed; summary.json says INCOMPLETE_NOT_A_RESULT.",
        auto="final checkpoint committed; job held, not recorded as done",
        you_do="if the run should go on, raise run.max_time_min in the arm and `scontrol release <id>` (it resumes from "
               "the last commit); if the cut was meant, record the run as incomplete; tell Team 05",
        alert="Q-02"),
    "hang_watchdog": dict(
        title="hang: watchdog restart", severity="medium",
        meaning="No training step finished within WATCHDOG_S: a frozen rank, a deadlock or a data wait.",
        auto="all Python stacks dumped to the job log; exit 75; Slurm restarts from the last checkpoint; the job "
             "wrapper and the supervisor hold the job (78) after HANGLOOP_N in a row with no new commit (hang_loop)",
        you_do="read the stack dump in the job log (which rank, which call). Two in an hour pages (H-14)",
        alert="H-14"),
    "heartbeat_stale": dict(
        title="hang: heartbeat kill", severity="medium",
        meaning="The trainer's heartbeat file was not touched within --heartbeat-s: a stopped process (SIGSTOP) or "
                "native code holding the GIL, which the in-process watchdog cannot see.",
        auto="the supervisor sent SIGKILL to the trainer's process group and restarted it from the last checkpoint; "
             "HANGLOOP_N in a row with no new commit hold the job (78, hang_loop), in the supervisor and in the job "
             "wrapper",
        you_do="look at the node (py-spy dump, dmesg, a stopped process); two in an hour pages (H-14)",
        alert="H-14"),
    "crash": dict(
        title="crash: automatic retry", severity="low",
        meaning="The trainer died without saying why (see trainer_exit: 1 Python error, 137 killed/OOM, "
                "139 segfault).",
        auto="the wrapper turned it into 75: Slurm restarts from the last checkpoint; work since that commit is lost",
        you_do="nothing for one crash; look at the job log if it repeats (3 in 30 min, or 3 in a row with no new "
               "commit, hold the job)"),
    "crash_loop": dict(
        title="crash loop: held", severity="high",
        meaning="The job crashed 3 times within 30 minutes, or 3 times in a row with no new checkpoint committed in "
                "between (attempts more than 15 minutes apart never fit 3 in 30 minutes). It is not a one-off fault.",
        auto="job held so it stops burning GPU hours; after a release the count of crashes in a row starts again",
        you_do="read the last job log for the real error, fix it, then `scontrol release <id>`", alert="Q-04"),
    "hang_loop": dict(
        title="hang loop: held", severity="high",
        meaning="The trainer hung HANGLOOP_N times in a row (3 by default; cause hang_watchdog or heartbeat_stale) "
                "and no new checkpoint was committed in between. A requeue would only hang the same way.",
        auto="job held (78) so it stops burning GPU hours; after a release the count starts again",
        you_do="read the stack dumps in the last job logs (which rank, which call); if it hangs before the first "
               "commit, compare the initial evaluation and step-0 save time with --watchdog-s; fix it, then "
               "`scontrol release <id>`", alert="Q-02"),
    "commit_loop": dict(
        title="commit loop: held", severity="high",
        meaning="COMMITLOOP_N checkpoint commits in a row failed (3 by default: a store write error, a checksum "
                "mismatch, UploadTimeout or a full local disk) and no new checkpoint was committed in between. "
                "Every step since the last commit is unprotected, and the next save would fail the same way.",
        auto="job held (78) before the next save; checkpoint.commit_loop names the count and the last committed step; "
             "after a release the count starts again. COMMITLOOP_N=0 turns the hold off",
        you_do="read the checkpoint.failed causes in the events (store permissions, a full or read-only mount, "
               "nvme_full on the node); fix the store or the disk, then start the run again (Slurm: "
               "`scontrol release <id>`; Spot: `spot/spot_launch.py launch`); the run restores from the last "
               "committed step"),
    "CommitLoopError": dict(
        title="commit loop: held (ckpt.CommitLoopError)", severity="high",
        meaning="The checkpointer raised CommitLoopError: COMMITLOOP_N commits in a row failed, so the save that "
                "would have followed was refused and the trainer exited 78 with cause commit_loop (see commit_loop).",
        auto="job held (78); the exit note carries the count and the last committed step",
        you_do="as for commit_loop: read the checkpoint.failed causes, fix the store or the disk, then start the run "
               "again (Slurm: `scontrol release <id>`; Spot: `spot/spot_launch.py launch`)"),
    "unknown_fatal": dict(
        title="stopped as fatal, no reason given", severity="high",
        meaning="The trainer exited 78 but left no exit note (a trainer that does not call write_exit_note).",
        auto="job held", you_do="read the end of the job log for the FATAL line; then follow that cause here",
        alert="Q-02"),
    # trainer, fatal (exit 78)
    "nonfinite": dict(
        title="NaN: held", severity="high",
        meaning="The loss (or the state) became NaN/Inf. Nothing was saved after it.",
        auto="no checkpoint written; job held", you_do=ROLLBACK + ", skipping the batches around the bad step",
        alert="CK-07"),
    "loss_spike": dict(
        title="loss spike: held", severity="high",
        meaning="The loss stayed above 1.5 × its recent median for 3 steps: the model is diverging, even without NaN.",
        auto="no checkpoint written during the spike; job held", you_do=ROLLBACK + "; tell Team 05", alert="H-24"),
    "StrictLoadError": dict(
        title="model keys differ: held", severity="high",
        meaning="The model code has different tensor names, shapes or dtypes than the checkpoint (the V4 misload).",
        auto="restore refused; every key that differs is listed in the job log",
        you_do="fix the model code or the checkpoint mapping; never resume by ignoring keys", alert="CK-06"),
    "FrozenChangedError": dict(
        title="frozen tensor changed: held", severity="high",
        meaning="A tensor that must never train (e.g. the KE2 Kronecker tables) changed since the last checkpoint. "
                "Training touched it: a missing requires_grad=False, or an optimizer that includes it.",
        auto="nothing saved (the previous checkpoint is still good); job held",
        you_do="find which code trains the named tensor (the job log lists it), fix it, then roll back to the last "
               "checkpoint: " + ROLLBACK, alert="CK-06"),
    "DataManifestError": dict(
        title="other data: held", severity="high",
        meaning="The data loader's shard list differs from the one this checkpoint was trained on. Resuming "
                "would continue on other data without anyone noticing.",
        auto="restore refused before any step; nothing was lost",
        you_do="point the loader back at the run's shard list, or, if new data is intended, start a new branch "
               "and tell Teams 01/02", alert="CK-06"),
    "EnvMismatchError": dict(
        title="environment changed: held", severity="high",
        meaning="The software, code or config differs from the checkpoint (image digest, torch/CUDA/NCCL, code and "
                "config sha256, tokenizer and dictionary sha256, OMP_NUM_THREADS, embedding policy).",
        auto="restore refused; the differences are listed in the job log",
        # #1943: on the main run mainrun.sbatch holds TRAIN_EXTRA and lists --allow-env-change as unsupported, and
        # train_week2.py takes --resume-allow-change only with --smoke, so the text names the steps that work there.
        you_do="go back to the image, code and config of the checkpoint (the job log lists what differs) and "
               "resubmit, or start a new RUN_ID from step 0. The main run has no override: mainrun.sbatch refuses "
               "TRAIN_EXTRA and --allow-env-change, and train_week2.py takes --resume-allow-change only with "
               "--smoke. Whether an approved change may continue is TSAI's call (#1943). Team 7's test trainer "
               "still takes TRAIN_EXTRA=--allow-env-change (logged)", alert="CK-06"),
    "PinMissingError": dict(
        title="tokenizer or dictionary hash not set: held", severity="high",
        meaning="A production run (V5_PRODUCTION=1) started with TOKENIZER_SHA or DICTIONARY_SHA unset, so its "
                "checkpoints could not be checked against the tokenizer later (#1524).",
        auto="save and restore refused before the claim; nothing written",
        you_do="set TOKENIZER_SHA and DICTIONARY_SHA to the full pinned sha256 values in the launch, then "
               "resubmit", alert="CK-06"),
    "PinFormatError": dict(
        title="tokenizer or dictionary hash malformed: held", severity="high",
        meaning="A production run (V5_PRODUCTION=1) set TOKENIZER_SHA or DICTIONARY_SHA to something that is not a "
                "full sha256 (64 lowercase hex characters), e.g. the 8-character short form (#1697).",
        auto="save and restore refused before the claim; nothing written",
        you_do="use the full pinned value (not a short form) and resubmit", alert="CK-06"),
    "CheckpointError": dict(
        title="no usable checkpoint: held", severity="high",
        meaning="Every committed checkpoint failed its checks, or the requested step does not exist.",
        auto="restore refused", you_do="python ckpt/ckpt.py list/verify --run <run>; check S3 and CK-04/CK-05",
        alert="CK-06"),
    "CapReached": dict(
        title="data cap reached: held", severity="high",
        meaning="Team 06's mixture loader stopped: the next batch would read a pack or dataset past its cap "
                "(caps.max_source_passes or max_dataset_epochs). A retry stops at the same batch (#1872).",
        auto="no checkpoint written for that batch; job held",
        you_do="if the run should go on, raise the cap or fix the mixture config (a resume with other caps needs "
               "caps.allow_change_on_resume: true), then `scontrol release <id>`; tell Teams 05 and 06",
        alert="Q-02"),
    "ShareOutOfBounds": dict(
        title="batch mix out of bounds: held", severity="high",
        meaning="A batch's lane or always-on share is outside its per-batch bound, and the mixture config says "
                "bounds.on_violation: error. A retry builds the same batch (#1872).",
        auto="no checkpoint written for that batch; job held",
        you_do="fix the mixture config's bounds or weights, then `scontrol release <id>`; tell Teams 05 and 06",
        alert="Q-02"),
    "BatchShapeError": dict(
        title="batch shape changed: held", severity="high",
        meaning="A batch from Team 06's mixture loader is not run.batch_size x model.block_size. The trainer checks "
                "every stage of the loader's schedule at start (#2054), so a batch left its stage's shape; a retry "
                "gets the same batch.",
        auto="no checkpoint written for that batch; job held",
        you_do="compare the loader's stage config with the run's batch_size and block_size, fix the mixture config, "
               "then `scontrol release <id>`; tell Teams 05 and 06",
        alert="Q-02"),
    # checkpoint and restore events
    "nvme_full": dict(
        title="save skipped: disk full", severity="high",
        meaning="The node's NVMe has less free space than 1.2 × this node's checkpoint share.",
        auto="save skipped (training continues, but nothing new is protected)",
        you_do="free NVMe space (old restore folders, data cache) or drain the node", alert="CK-03"),
    "IntegrityError": dict(
        title="checksum mismatch", severity="high",
        meaning="A checkpoint file does not match its sha256: damaged on disk, network or S3.",
        auto="the damaged checkpoint is never used; a restore falls back to the previous commit",
        you_do="pin the last good checkpoint (ckpt.py pin); find the hop that corrupts data", alert="CK-04"),
    "RestoreCheckError": dict(
        title="restore check failed", severity="high",
        meaning="The restored state is not the saved state (digest, probe loss, next batch or frozen hashes differ).",
        auto="the job fell back to the previous commit",
        you_do="compare the two printed values in the job log; do not continue on that checkpoint", alert="CK-05"),
    "UploadTimeout": dict(
        title="upload timeout", severity="medium",
        meaning="A rank did not finish its S3 upload in time.", auto="save not committed; training continues",
        you_do="check S3 errors and upload throughput (CK-11)", alert="CK-03"),
    "previous_upload_stuck": dict(
        title="save skipped: the previous upload is stuck", severity="medium",
        meaning="A store call of the previous upload did not return for upload_timeout_s, so save() gave that upload "
                "up (UploadTimeout) and every rank skipped this save (#1935).",
        auto="save skipped: after an interval save training continues; after the final save the job exits 75",
        you_do="check S3 errors and upload throughput (CK-11), as for UploadTimeout", alert="CK-03"),
    "FencedError": dict(
        title="another attempt owns the run: stopped", severity="medium",
        meaning="A newer attempt of this run claimed latest.json (a higher epoch), so this attempt may not commit. "
                "Two attempts were alive at once: usually a node that lost its network, so Slurm started a new "
                "job while the old one kept running.",
        auto="this attempt's commit was refused and it stopped; the pointer and the newer attempt are untouched",
        you_do="nothing for the run; find out why the old attempt was still alive (node network, slurmd) and "
               "drain that node if it repeats", alert=None),
    "ReshardError": dict(
        title="cannot resume at this size: held", severity="high",
        meaning="The checkpoint was saved by a data loader that keeps a separate position per rank. At another "
                "world size those positions do not map to the new ranks, so data would repeat or be skipped.",
        auto="restore refused before any step; nothing was lost",
        you_do="resubmit at the saved world size (the job log names it), or fix the loader to keep one global "
               "ledger offset (ckpt/loader_contract.py)", alert="CK-06"),
    "startup_check_failed": dict(
        title="startup check failed", severity="high",
        meaning="mainrun.sbatch stopped the job before any training started: a setting is missing or not allowed, "
                "or the checkpoint store could not be read or is in a state the trainer cannot start from. The exact "
                "reason is in the job comment and the event detail.",
        auto="job held (exit 78); nothing was started and nothing was written to the checkpoint store",
        you_do="read the reason in `squeue -o \"%.10i %k\"` or the job log, fix it, then `scontrol release <id>`",
        alert="Q-02"),
    "crash_ledger_unavailable": dict(
        title="crash count not stored", severity="medium",
        meaning="The crash was retried, but the crash count could not be written to the run's S3 folder, so "
                "the 3-in-30-min crash-loop cap is not counting.",
        auto="job requeued as a normal crash",
        you_do="check S3 access from the batch node (the same fault usually also fails checkpoint uploads)",
        alert="CK-03"),
    "hang_ledger_unavailable": dict(
        title="hang count not stored", severity="medium",
        meaning="The hang was retried, but the hang count in the run's S3 folder could not be read or written in "
                "time (or another attempt wrote it at the same moment), so the hang-loop hold is not counting.",
        auto="job requeued as a normal hang",
        you_do="check S3 access from the batch node (the same fault usually also fails checkpoint uploads)",
        alert="CK-03"),
}

# ------------------------------------------------------------------ node drain reasons (sinfo -R shows "v5:<names>")
DRAIN = {
    "spot_notice": ("the cloud will reclaim this spot instance in 2 minutes.",
                    "node drained, jobs saved and moved to the spare", "nothing; the instance goes away by itself"),
    "gpu_inventory": ("Fewer GPUs visible than expected, or nvidia-smi could not run (driver broken or GPU hung).",
                      "node drained, jobs saved and moved", "reboot the instance; if still wrong, replace it"),
    "ecc_uncorrectable": ("A GPU memory error lost data.", "node drained, jobs saved and moved",
                          "replace the instance (stop/start moves it to new hardware)"),
    "remapped_rows": ("GPU memory row remap failed (or is pending a reset).", "node drained on failure",
                      "failure: replace; pending: reset the GPU / reboot"),
    "xid": ("The GPU driver logged a fatal Xid error (79 off the bus, 95 uncontained memory error, …), "
            "or Xid 94 (contained ECC) twice on one GPU within 24 h.",
            "node drained, jobs saved and moved", "replace the instance; the Xid code is in the health report"),
    "dcgm_diag": ("NVIDIA's diagnostic failed.", "node drained", "replace the instance"),
    "dcgm_health": ("DCGM's background health watch reports a GPU failure (PCIe, memory, NVLink, thermal or power).",
                    "node drained; its jobs saved and moved", "run `health_check.py --mode full`; replace if it fails again"),
    "gpu_temperature": ("A GPU is at its slowdown temperature.", "node drained", "check cooling; replace if repeated"),
    "nvme_free": ("Local disk too full for the next checkpoint.", "node drained",
                  "clean /nvme, then `scontrol update nodename=<n> state=resume`"),
    "clock_offset": ("The node clock is off by more than 100 ms.", "node drained",
                     "fix chrony (the cloud's time service), then resume the node"),
    "nccl_collectives": ("The collective test did not finish (hang, crash or timeout).", "node drained",
                         "run health_check.py --mode full on it; read the NCCL flight-recorder dump; replace if it fails again"),
    "nccl_all_reduce": ("All-reduce (data-parallel gradients) gave a wrong value or was too slow.", "node drained",
                        "run health_check.py --mode full on it; replace if it fails again"),
    "nccl_reduce_scatter": ("Reduce-scatter (ZeRO/FSDP gradients) gave a wrong value or was too slow.",
                            "node drained", "run health_check.py --mode full on it; replace if it fails again"),
    "nccl_all_gather": ("All-gather (ZeRO-3/FSDP weights) gave a wrong value or was too slow.", "node drained",
                        "run health_check.py --mode full on it; replace if it fails again"),
    "nccl_all_to_all": ("All-to-all (MoE expert exchange) gave a wrong value or was too slow.", "node drained",
                        "run health_check.py --mode full on it; replace if it fails again"),
    "nvlink": ("An NVLink link between GPUs is inactive: no error, but all-reduce runs at about half speed.",
               "node drained", "reset the GPUs or reboot; replace the instance if the link stays down"),
    "drill_force_fail": ("A drill forced this node to fail (test only).", "node drained",
                         "remove /var/lib/v5-health/force_fail and resume the node"),
}

# ------------------------------------------------------------------ Slurm states and pending reasons you will see
SLURM = {
    "SPECIAL_EXIT": "held after exit 78 (RequeueExitHold). Read the job Comment for the cause.",
    "JobHeldUser": "held after exit 78, or by `scontrol hold`. Read the job Comment for the cause.",
    "BeginTime": "requeued; Slurm waits for the old launch credential to expire (≈ 50 s). Normal after a restart.",
    "Resources": "waiting for free nodes. For the main run: Q-01 pages after 10 min (not enough healthy nodes).",
    "Priority": "higher-priority jobs are ahead. Normal for team jobs.",
    "AssocGrpCPUMinutesLimit": "the account's budget (GrpTRESMins) is used up. Talk to the lead (Q-15).",
    "AssocGrpGRESMinutes": "the account's GPU-minute budget is used up. Talk to the lead (Q-15).",
    "AssocGrpGRES": "the team already uses its GPU share (GrpTRES=gres/gpu). It starts when its own jobs free GPUs.",
    "QOSMaxGRESPerJob": "the job asks for more GPUs than its QOS allows per job. Ask for fewer, or use another QOS.",
    "QOSMaxWallDurationPerJobLimit": "--time is above the QOS MaxWall. Ask for less; long runs requeue themselves.",
    "QOSMaxSubmitJobPerUserLimit": "the user has the most jobs this QOS lets one user queue. Wait or cancel some.",
    "QOSMaxJobsPerUserLimit": "the user already runs the most jobs this QOS allows at once. It starts when one ends.",
    "AssocGrpNodeLimit": "the team already holds its 2 nodes (GrpTRES=node=2). It starts when one frees up.",
    "ReqNodeNotAvail": "the nodes asked for are drained or down. Check `sinfo -R`.",
    "PREEMPTED": "a team job gave its node to the main run; it saved and is back in the queue.",
    "NODE_FAIL": "the node stopped answering (SlurmdTimeout 30 s); the job is requeued by Slurm.",
    "REQUEUED": "the job is back in the queue and restarts from its last checkpoint.",
}


def lookup(cause: str) -> dict:
    """The entry for a cause, with a safe default so the wrapper never fails on an unknown word."""
    if cause in CAUSES:
        return CAUSES[cause]
    return dict(title=cause, severity="medium", meaning=f"unlisted cause '{cause}'", auto="see the job log",
                you_do="read the job log; add this cause to common/reasons.py")


# ------------------------------------------------------------------ the trainer tells the wrapper why it stopped
# Any trainer (ours, or Team 05's real one) calls write_exit_note() just before it exits. The job wrapper reads
# the notes after srun returns. Without a note the wrapper still works, but can only report the bare exit code.

def _runs_dir(run_id: str = None) -> str:
    return os.path.join(os.environ.get("V5_RUNS_DIR", "/var/log/v5/runs"), run_id or os.environ.get("RUN_ID", "run"))


def write_exit_note(code: int, cause: str, step: int = None, detail: str = "", rank: int = 0) -> None:
    try:
        d = _runs_dir()
        os.makedirs(d, exist_ok=True)
        name = f"exit-{os.environ.get('SLURM_JOB_ID', 'local')}-{os.environ.get('SLURM_RESTART_COUNT', '0')}-r{rank}.json"
        with open(os.path.join(d, name), "w") as f:
            json.dump({"time": time.time(), "code": code, "cause": cause, "step": step, "detail": detail[:500]}, f)
    except OSError:
        pass  # a note is a courtesy; it must never change how the trainer exits


def read_exit_notes(run_id: str = None) -> list:
    pat = os.path.join(_runs_dir(run_id), f"exit-{os.environ.get('SLURM_JOB_ID', 'local')}-"
                                          f"{os.environ.get('SLURM_RESTART_COUNT', '0')}-r*.json")
    out = []
    for p in glob.glob(pat):
        try:
            out.append(json.load(open(p)))
        except (OSError, ValueError):
            pass
    # the most serious note wins: a fatal cause, then a hang, then anything else
    out.sort(key=lambda n: (n.get("code") != EXIT_FATAL, n.get("cause") != "hang_watchdog", n.get("time", 0)))
    return out
