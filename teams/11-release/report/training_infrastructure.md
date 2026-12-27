# Run report: Training Infrastructure (first draft)

**Date:** 15 Dec 2026
**Owner of this section:** Infrastructure
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Training Infrastructure

Training a large model costs money for every hour of GPU time, and machines fail during long runs.
The Infrastructure team built the system that schedules the training job, saves it, restarts it and checks its machines.
Its aim is that the run never loses work that it has already paid for.
This section records what the team built, how it tested it and what waits for the main run.

### Running the job

The team built two ways to run and restart the training job.
On a cluster, Slurm schedules the job, and it can restart the job by itself after a failure ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
The main run does not use Slurm, by TSAI's decision.
It runs on a cloud node that a launch script starts, and the same script starts a new node when the run stops ([#1341](https://github.com/theschoolofai/era-v5-lab/pull/1341)).
On a machine without Slurm, a supervisor program restarts the trainer in the same way ([#1954](https://github.com/theschoolofai/era-v5-lab/pull/1954)).

The team tested its Slurm setup first in a Docker copy of the cluster, with the same settings.
So the team could debug the scheduler without paying for GPU time.
On a cluster, a launch script starts the cluster in a fixed order ([#338](https://github.com/theschoolofai/era-v5-lab/pull/338)).
It checks each step before it goes on, and it stops at the first step that fails.
It names that step and the reason, and every step is safe to run twice.
Slurm's job accounting keeps a record of every job ([#956](https://github.com/theschoolofai/era-v5-lab/pull/956)).

The job says what should happen next through its exit code.
Exit code 75 means that the job saved its state, or crashed once, and the job starts again by itself.
Exit code 78 means that the job holds for a person, because a retry would waste GPU time.
If the job fails, the whole job restarts from the last complete checkpoint.
Only the whole job restarts, never a part of it.

### Saving a checkpoint

A checkpoint is a saved copy of the training.
The run saves a checkpoint at fixed intervals.
The interval is [number: waiting for TSAI].
The checkpoint plan uses the Performance team's timing of a full-size save ([#745](https://github.com/theschoolofai/era-v5-lab/pull/745)).

Each save writes its files first and checks them in the store ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
It writes its manifest last, and only then moves the pointer to the newest checkpoint.
So a restart can never pick a save that is only half written.

Each new attempt of the job claims the run with a higher number before it reads anything.
The pointer accepts a new checkpoint only from the attempt with the newest claim.
So an old copy of the job cannot move the pointer back, and two copies never write into the same folder.
At every launch, a probe checks that the store refuses such a stale write.
A store that does not refuse it stops the launch.

The manifest records the hashes of the tokenizer and of the dictionary that made the training data ([#1524](https://github.com/theschoolofai/era-v5-lab/pull/1524)).
A production run refuses to start when either hash is missing or is not a full SHA-256 hash ([#1697](https://github.com/theschoolofai/era-v5-lab/pull/1697)).

A rollback to an earlier checkpoint starts its own branch of the run, so new saves never overwrite the old ones.
The Architecture team drafted this, and the Infrastructure team made it survive a crash ([#1694](https://github.com/theschoolofai/era-v5-lab/pull/1694), [#1744](https://github.com/theschoolofai/era-v5-lab/pull/1744)).
After a rollback, a restart never returns to the abandoned branch.
Every restore reports the active rollback, the same on every process ([#1755](https://github.com/theschoolofai/era-v5-lab/pull/1755)).

The checkpoints live on a shared file system or on any S3-compatible store.
A read from the store that fails now stops the job, instead of looking like a missing file ([#1260](https://github.com/theschoolofai/era-v5-lab/pull/1260)).
Before this fix, such an error could start the run again from step 0, or delete saved checkpoints.
The team's settings keep the checkpoints that Evaluation scores ([#739](https://github.com/theschoolofai/era-v5-lab/pull/739)).
They also keep a save that is still being written, and a restore skips a checkpoint whose manifest is missing ([#1851](https://github.com/theschoolofai/era-v5-lab/pull/1851)).

### Restoring and restarting

Before the run continues from a checkpoint, five checks compare the restored state with the saved one ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)):

- a fingerprint of every tensor, such as the weights and the optimizer state;
- every value that is not a tensor, such as the learning rate of each optimizer group ([#899](https://github.com/theschoolofai/era-v5-lab/pull/899));
- the loss on one fixed batch, computed in fp32, which must be equal bit for bit ([#1443](https://github.com/theschoolofai/era-v5-lab/pull/1443));
- the hash of the next batch of training data;
- the hashes of the tensors that never train.

The loss is compared only when the restore runs on the same kind of device as the save.
On another kind of device, this check is skipped, and the other checks still guard the state.
If a check fails, the job holds for a person instead of training on a wrong state.

The data loader saves its position in the training data with each checkpoint.
A written contract lists what any team's data loader must do to restart at the right batch ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
The Performance team's loader passed this contract on a CPU, with test shards ([#949](https://github.com/theschoolofai/era-v5-lab/pull/949), [#1002](https://github.com/theschoolofai/era-v5-lab/pull/1002)).
The Architecture team's trainer reads its batches from that loader ([#1006](https://github.com/theschoolofai/era-v5-lab/pull/1006)).
A loader error in the middle of a run holds the job with its cause, instead of a crash and a retry ([#1905](https://github.com/theschoolofai/era-v5-lab/pull/1905)).

A run can also stop making progress without a crash.
A watchdog ends a job that stops making progress, and the job restarts from the last complete checkpoint ([#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080)).
A second guard ends a trainer whose heartbeat file stops changing, with all of its processes ([#1161](https://github.com/theschoolofai/era-v5-lab/pull/1161), [#1188](https://github.com/theschoolofai/era-v5-lab/pull/1188)).
A job that hangs again and again without a new checkpoint holds for a person ([#1107](https://github.com/theschoolofai/era-v5-lab/pull/1107)).
The Evaluation team extended this hold to a step that hangs on every attempt ([#1941](https://github.com/theschoolofai/era-v5-lab/pull/1941)).

On a cluster, Slurm ends a job at its time limit.
Before that, Slurm sends the job a signal, so it saves first ([#950](https://github.com/theschoolofai/era-v5-lab/pull/950)).
A check confirms that the largest checkpoint can save in the time that the signal leaves ([#1162](https://github.com/theschoolofai/era-v5-lab/pull/1162)).
A wait for the store no longer blocks the job when a store call does not return ([#1946](https://github.com/theschoolofai/era-v5-lab/pull/1946)).
An alert fires for a save that started and never finished ([#1978](https://github.com/theschoolofai/era-v5-lab/pull/1978)).

### Starting the run on cloud machines

A launch script starts the run on a spot machine, a cheaper cloud machine that the provider can take back at short notice ([#1341](https://github.com/theschoolofai/era-v5-lab/pull/1341)).
It reads the checkpoint store first, and it decides whether the run starts fresh or resumes, with the same rule as the restore.
It refuses to start a second machine while a machine of the same run is alive.
It has a dry run that prints the exact request and starts nothing, and a real launch needs an explicit confirmation ([#1493](https://github.com/theschoolofai/era-v5-lab/pull/1493)).
Its supervise mode waits for each machine to end.
After a save (exit code 75), it starts the next machine.
It stops when the run is done, and it holds for a person on exit code 78 or on a crash that repeats.
A program on the machine turns the provider's notice of a take-back into a save before the machine stops.

A pause and resume test kills a training job at a chosen step and starts it again with the same command ([#1473](https://github.com/theschoolofai/era-v5-lab/pull/1473)).
With a kill and no notice, the run restores the last checkpoint.
It trains the lost steps again on the same batches, with the same loss bit for bit.
With a notice, the job saves first, and no step is lost.

The checkpoint code passed its tests on an emulated S3 store, and with the optimizer state split across processes ([#1367](https://github.com/theschoolofai/era-v5-lab/pull/1367), [#1388](https://github.com/theschoolofai/era-v5-lab/pull/1388), [#1401](https://github.com/theschoolofai/era-v5-lab/pull/1401)).
On a shared folder, a checkpoint of split optimizer state restores on more or fewer processes than the run that saved it.
On two GPUs, a kill and a resume matched a run that never stopped, bit for bit.
A save writes its files in parallel.

The team wrote the build of the training image and of a CPU image for the data workers ([#1377](https://github.com/theschoolofai/era-v5-lab/pull/1377), [#1408](https://github.com/theschoolofai/era-v5-lab/pull/1408)).
It also wrote the backup and retention policy for shards, manifests and checkpoints as code, with a dry run ([#1374](https://github.com/theschoolofai/era-v5-lab/pull/1374)).
Its tests run on every change, on an emulated store ([#1404](https://github.com/theschoolofai/era-v5-lab/pull/1404), [#1447](https://github.com/theschoolofai/era-v5-lab/pull/1447)).

### Checking the machines

Most failures in large training runs come from broken hardware.
A health check tests each machine before it gets a job, and again at fixed times while the job runs ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
It tests the GPUs, their memory errors, the links between them and four collective operations across GPUs.
On a cluster, a machine that fails is drained: it gets no new job, and its job saves and moves to a healthy machine.
On a single cloud node, a failed check holds the run, and the launch script starts the run again on a new node.

The team wrote the procedure and the pass criteria for the health checks and for a failure test ([#982](https://github.com/theschoolofai/era-v5-lab/pull/982), [#1001](https://github.com/theschoolofai/era-v5-lab/pull/1001)).
Its runbook covers failed machines, stuck communication between GPUs and damaged checkpoints ([#510](https://github.com/theschoolofai/era-v5-lab/pull/510), [#654](https://github.com/theschoolofai/era-v5-lab/pull/654)).

### Telling a person what to do

Every exit code, alert and drained machine maps to plain words ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
They say what happened, what the system did and what a person should do.
One command explains any code or alert, and another lists every job and drained machine.
Each alert has a level.
A HIGH alert calls a person at once, a MEDIUM alert waits for the morning, and a LOW alert waits for the weekly review.

The Evaluation team made two alerts work on the main run.
The trainer now sends the step events that the checkpoint-age alert reads ([#1900](https://github.com/theschoolofai/era-v5-lab/pull/1900)).
The alerts on the time and the node-hours since the last checkpoint stay fast on a run of months, with the same values ([#1964](https://github.com/theschoolofai/era-v5-lab/pull/1964)).
The team also wrote a feed of system metrics for the Monitoring team's private dashboard ([#992](https://github.com/theschoolofai/era-v5-lab/pull/992), [#997](https://github.com/theschoolofai/era-v5-lab/pull/997)).

### Cost

The team counts cost in node-hours: one GPU machine for one hour ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
A node-hour is lost when GPUs wait, or when the run must redo work since the last checkpoint.
The price of a node-hour is an input at run time, and the repository holds no price.
The team measured the cost of a restart and the work lost at a time limit ([#900](https://github.com/theschoolofai/era-v5-lab/pull/900), [#1091](https://github.com/theschoolofai/era-v5-lab/pull/1091)).
It also estimated the storage and the CPU time that the training data needs ([#1050](https://github.com/theschoolofai/era-v5-lab/pull/1050)).
These results are [number: waiting for TSAI].

### How the team tested it

The team ran its drills in the Docker copy of the Slurm cluster.
They ran with checkpoints on a shared folder and on an S3-compatible store ([#150](https://github.com/theschoolofai/era-v5-lab/pull/150)).
[number: waiting for TSAI] drills passed.

TSAI ran the first dry run, a short test of the whole training setup before the main run.
The full run finished, the checkpoint is good, and a restore from the checkpoint matched bit for bit ([#620](https://github.com/theschoolofai/era-v5-lab/pull/620), [#573](https://github.com/theschoolofai/era-v5-lab/pull/573), [#633](https://github.com/theschoolofai/era-v5-lab/pull/633)).

The Infrastructure team tests the restart path on a small test model:

- **A kill at a random step.** The test stops the run at a random step and restarts it from the last complete checkpoint ([#899](https://github.com/theschoolofai/era-v5-lab/pull/899), [#1020](https://github.com/theschoolofai/era-v5-lab/pull/1020)).
  The steps after that checkpoint run again.
  The restarted run reads the same batches, and each loss equals the loss of a run that never stopped, bit for bit.
  It passes on a CPU and on one GPU, with the optimizer of the main run, whose state is saved and restored.
- **Another number of processes.** A checkpoint of the small test model restores on fewer or more processes than the run that saved it ([#899](https://github.com/theschoolofai/era-v5-lab/pull/899), [#1002](https://github.com/theschoolofai/era-v5-lab/pull/1002)).
- **A hang.** A watchdog ends a job that stops making progress, and the job restarts from the last complete checkpoint ([#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080)).
  A second test stops the trainer's process on one GPU, and the heartbeat guard ends it and restarts it ([#1211](https://github.com/theschoolofai/era-v5-lab/pull/1211)).

The Post-training team's trainer restarts through the same checkpoint code, and its kill and restart test passed on one GPU ([#1151](https://github.com/theschoolofai/era-v5-lab/pull/1151)).

For the second dry run, Infrastructure wrote the job request for a planned stop and restart ([#738](https://github.com/theschoolofai/era-v5-lab/pull/738), [#743](https://github.com/theschoolofai/era-v5-lab/pull/743), [#756](https://github.com/theschoolofai/era-v5-lab/pull/756)).
It also wrote a script that checks the restart ([#828](https://github.com/theschoolofai/era-v5-lab/pull/828)).
The second dry run ran without the planned stop.
The team then pointed the same checks at the main run, and rehearsed their commands with the main trainer on one GPU ([#1134](https://github.com/theschoolofai/era-v5-lab/pull/1134)).
In the rehearsal, the trainer restored at the step that the pointer named, and the redone steps matched bit for bit.

### What this section cannot tell

The main run has not started, so no part of this section is a result of the main run.
Most tests used a small test model, on a CPU or on one GPU.
Restores on another number of processes were tested on small test models, on a shared folder.
TSAI ruled on 30 Nov 2026 that any failure restarts the whole job, so the multi-GPU health and failure jobs did not run.
The health checks rest on their procedure and pass criteria, not on results of those jobs.
The time to save a checkpoint of the main run's size is not measured yet.
The check that a save fits in the warning before a stop runs again on the first full-size save ([#1162](https://github.com/theschoolofai/era-v5-lab/pull/1162), [#1186](https://github.com/theschoolofai/era-v5-lab/pull/1186)).
The launch path does not start the Monitoring team's alarms on the training rows yet.
[text: waiting for TSAI. The limits that apply to the main run go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Infrastructure writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The Infrastructure lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

Release drafted this text from the team's merged pull requests, because no text came by the due date of 12 Dec 2026.
Parts of it repeat text that the Infrastructure lead already approved.
These are the restart tests of the model card ([#1135](https://github.com/theschoolofai/era-v5-lab/pull/1135)) and the Infrastructure lines of the Gate 4 update ([comment on #705](https://github.com/theschoolofai/era-v5-lab/pull/705#issuecomment-7234579117)).
The Infrastructure lead reviewed the draft on 15 Dec 2026 ([review](https://github.com/theschoolofai/era-v5-lab/pull/2043#issuecomment-7723688533)), and Team 7 gave a second read on the checkpoint sentences ([comment](https://github.com/theschoolofai/era-v5-lab/pull/2043#issuecomment-7726468526)).
Their points are in this version.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening | Infrastructure | `teams/07-infrastructure/README.md` | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Running the job | Infrastructure | `teams/07-infrastructure/adr/0002-job-queue-slurm.md`, [#150](https://github.com/theschoolofai/era-v5-lab/pull/150), [#338](https://github.com/theschoolofai/era-v5-lab/pull/338), [#956](https://github.com/theschoolofai/era-v5-lab/pull/956), [#1341](https://github.com/theschoolofai/era-v5-lab/pull/1341), [#1954](https://github.com/theschoolofai/era-v5-lab/pull/1954). The opening is the Infrastructure lead's text ([review](https://github.com/theschoolofai/era-v5-lab/pull/2043#issuecomment-7723688533)). The restart rule repeats the model card text ([#1135](https://github.com/theschoolofai/era-v5-lab/pull/1135)) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Saving a checkpoint | Infrastructure, with Architecture | `teams/07-infrastructure/adr/0001-checkpoint-format-and-commit.md`, [#150](https://github.com/theschoolofai/era-v5-lab/pull/150), [#739](https://github.com/theschoolofai/era-v5-lab/pull/739), [#745](https://github.com/theschoolofai/era-v5-lab/pull/745), [#1260](https://github.com/theschoolofai/era-v5-lab/pull/1260), [#1524](https://github.com/theschoolofai/era-v5-lab/pull/1524), [#1694](https://github.com/theschoolofai/era-v5-lab/pull/1694), [#1697](https://github.com/theschoolofai/era-v5-lab/pull/1697), [#1744](https://github.com/theschoolofai/era-v5-lab/pull/1744), [#1755](https://github.com/theschoolofai/era-v5-lab/pull/1755), [#1851](https://github.com/theschoolofai/era-v5-lab/pull/1851) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Restoring and restarting | Infrastructure, with Performance, Architecture, Data A and Evaluation | `teams/07-infrastructure/ckpt/loader_contract.py`, [#150](https://github.com/theschoolofai/era-v5-lab/pull/150), [#899](https://github.com/theschoolofai/era-v5-lab/pull/899), [#949](https://github.com/theschoolofai/era-v5-lab/pull/949), [#950](https://github.com/theschoolofai/era-v5-lab/pull/950), [#1002](https://github.com/theschoolofai/era-v5-lab/pull/1002), [#1006](https://github.com/theschoolofai/era-v5-lab/pull/1006), [#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080), [#1107](https://github.com/theschoolofai/era-v5-lab/pull/1107), [#1161](https://github.com/theschoolofai/era-v5-lab/pull/1161), [#1162](https://github.com/theschoolofai/era-v5-lab/pull/1162), [#1188](https://github.com/theschoolofai/era-v5-lab/pull/1188), [#1443](https://github.com/theschoolofai/era-v5-lab/pull/1443), [#1905](https://github.com/theschoolofai/era-v5-lab/pull/1905), [#1941](https://github.com/theschoolofai/era-v5-lab/pull/1941), [#1946](https://github.com/theschoolofai/era-v5-lab/pull/1946), [#1978](https://github.com/theschoolofai/era-v5-lab/pull/1978) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Starting the run on cloud machines | Infrastructure | The Infrastructure lead's text ([review](https://github.com/theschoolofai/era-v5-lab/pull/2043#issuecomment-7723688533)), with the Team 7 second read ([comment](https://github.com/theschoolofai/era-v5-lab/pull/2043#issuecomment-7726468526)): [#1341](https://github.com/theschoolofai/era-v5-lab/pull/1341), [#1367](https://github.com/theschoolofai/era-v5-lab/pull/1367), [#1374](https://github.com/theschoolofai/era-v5-lab/pull/1374), [#1377](https://github.com/theschoolofai/era-v5-lab/pull/1377), [#1388](https://github.com/theschoolofai/era-v5-lab/pull/1388), [#1401](https://github.com/theschoolofai/era-v5-lab/pull/1401), [#1404](https://github.com/theschoolofai/era-v5-lab/pull/1404), [#1408](https://github.com/theschoolofai/era-v5-lab/pull/1408), [#1447](https://github.com/theschoolofai/era-v5-lab/pull/1447), [#1473](https://github.com/theschoolofai/era-v5-lab/pull/1473), [#1493](https://github.com/theschoolofai/era-v5-lab/pull/1493) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Checking the machines | Infrastructure | `teams/07-infrastructure/adr/0003-node-health-checks.md`, `teams/07-infrastructure/health/lab5_procedure.md`, [#150](https://github.com/theschoolofai/era-v5-lab/pull/150), [#510](https://github.com/theschoolofai/era-v5-lab/pull/510), [#654](https://github.com/theschoolofai/era-v5-lab/pull/654), [#982](https://github.com/theschoolofai/era-v5-lab/pull/982), [#1001](https://github.com/theschoolofai/era-v5-lab/pull/1001). The runbook line repeats the Gate 4 update. The single-node line is the Infrastructure lead's text | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Telling a person what to do | Infrastructure, with Evaluation and Monitoring | `teams/07-infrastructure/adr/0004-cost-model-and-alerting.md`, `teams/07-infrastructure/support/docs/codes_and_actions.md`, [#150](https://github.com/theschoolofai/era-v5-lab/pull/150), [#992](https://github.com/theschoolofai/era-v5-lab/pull/992), [#997](https://github.com/theschoolofai/era-v5-lab/pull/997), [#1900](https://github.com/theschoolofai/era-v5-lab/pull/1900), [#1964](https://github.com/theschoolofai/era-v5-lab/pull/1964) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| Cost | Infrastructure | `teams/07-infrastructure/adr/0004-cost-model-and-alerting.md`, `teams/07-infrastructure/docs/restart_cost_lab5.md`, `teams/07-infrastructure/docs/data_capacity_lab5.md`, [#900](https://github.com/theschoolofai/era-v5-lab/pull/900), [#1050](https://github.com/theschoolofai/era-v5-lab/pull/1050), [#1091](https://github.com/theschoolofai/era-v5-lab/pull/1091) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| How the team tested it | Infrastructure, with Post-training | `teams/07-infrastructure/results/lab5_evidence.md`, `teams/11-release/updates/gate3.md`, [#573](https://github.com/theschoolofai/era-v5-lab/pull/573), [#620](https://github.com/theschoolofai/era-v5-lab/pull/620), [#633](https://github.com/theschoolofai/era-v5-lab/pull/633), [#738](https://github.com/theschoolofai/era-v5-lab/pull/738), [#743](https://github.com/theschoolofai/era-v5-lab/pull/743), [#756](https://github.com/theschoolofai/era-v5-lab/pull/756), [#828](https://github.com/theschoolofai/era-v5-lab/pull/828), [#899](https://github.com/theschoolofai/era-v5-lab/pull/899), [#1002](https://github.com/theschoolofai/era-v5-lab/pull/1002), [#1020](https://github.com/theschoolofai/era-v5-lab/pull/1020), [#1080](https://github.com/theschoolofai/era-v5-lab/pull/1080), [#1134](https://github.com/theschoolofai/era-v5-lab/pull/1134), [#1151](https://github.com/theschoolofai/era-v5-lab/pull/1151), [#1211](https://github.com/theschoolofai/era-v5-lab/pull/1211). The restart tests repeat the model card text ([#1135](https://github.com/theschoolofai/era-v5-lab/pull/1135)) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |
| What this section cannot tell | Infrastructure | `teams/07-infrastructure/results/lab5_evidence.md` (TSAI's ruling of 30 Nov 2026), [#1162](https://github.com/theschoolofai/era-v5-lab/pull/1162), [#1186](https://github.com/theschoolofai/era-v5-lab/pull/1186), [#2061](https://github.com/theschoolofai/era-v5-lab/issues/2061) | Infrastructure: yes ([approval of `0a00e562`](https://github.com/theschoolofai/era-v5-lab/pull/2043#pullrequestreview-6396632627)) |

`--numbers` notes: `75` and `78` are exit codes, names of outcomes, not measurements. Step `0` names the start of a run. `256` is part of the name SHA-256. `four` and `five` count parts of the code, `7` is the number in the name Team 7, and `two` is a plain English word. None is a result. Every measured number in the text reads `[number: waiting for TSAI]`.

- [x] The text names teams only, and no person
- [x] The text states no model design detail
- [x] Every unapproved number is written as `[number: waiting for TSAI]`
- [x] `python teams/11-release/style/check_style.py teams/11-release/report/training_infrastructure.md --numbers` passes with 0 errors
- [x] The Infrastructure lead gave an OK in a pull request comment
- [ ] TSAI approved this pull request
