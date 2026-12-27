# Checkpoint Store Gap Analysis, Pre-Restore Resolution & Verification Guide

Companion document to `runbook.md` (Team 07 Infrastructure, v2) and tailored to our current training setup (`gutenberg32k_419m_dp_1200.py` + `restore_and_verify.py` on Kaggle 2-GPU DataParallel) and `checkpoint_engine.py`.

## 1. Does Our Current Checkpoint Store Address All Issues in `runbook.md`?

**Short answer:** `checkpoint_engine.py` implements **much more of the `runbook.md` architecture** than a plain rolling `.pt` file—specifically **CAS fencing (`latest.json` with `epoch`), `commits.jsonl`, `MANIFEST.json` written last, SHA-256 checks, `HealthGuards` (`NonFiniteError` / `LossSpikeError`), and background staging**. However, it still has **several specific gaps and implementation bugs** relative to `runbook.md` and your current 2-GPU Kaggle resume loop.

### A. What `checkpoint_engine.py` Already Covers Well

* **COMPLETE Commit Order (`runbook.md` §2):** Writes shard data first, verifies SHA-256 on the shared store, writes `MANIFEST.json` last with `flush()` + `os.fsync()`, updates `latest.json` via CAS, and appends to `commits.jsonl`.

* **Fencing via CAS (`runbook.md` §3 Step 1, §7):** `SharedStore.cas_write_latest` checks `expected_epoch` under a lock before updating `latest.json`, raising `FencedError` if another epoch took over.

* **Candidate Ordering Without Directory Listing (`runbook.md` §2, §3 Step 2):** `SharedStore.candidates_newest_first()` reads `latest.json` first, then walks `commits.jsonl` newest-to-oldest.

* **Checksum Verification on Restore & Local Copy (`runbook.md` §3 Steps 3 & 5):** Verifies file existence, byte size, and SHA-256 on both source and staged local copy.

* **Core Health Guards (`runbook.md` §1, §7, §12.3):** `HealthGuards.check_finite` raises `NonFiniteError`, and `HealthGuards.observe_loss` tracks a rolling median window (`spike_ratio`, `spike_steps`) and raises `LossSpikeError`.

* **Background Save + Host Snapshot (`runbook.md` §8, §12.1):** Snapshots `bytes(payload_bytes)` and runs file write/commit in a background thread (`_bg_thread`), surfacing async failures via `_bg_error` / `on_event`.

### B. The 2 Missing Resume Points Already Identified (From Our Session)

1. **Dynamic Target Step & Resume Loop Wiring (`start_step`** $\rightarrow$ **`TARGET_STEP`):**

   * Our notebook loop hardcoded `TARGET_STEP = 650` instead of computing `TARGET_STEP = start_step + NUM_STEPS`, and hit `NameError` / `TypeError` when `dataloader` or `loss_fn(model, batch)` wasn't wired cleanly into the loop's scope.

2. **Deterministic Data Position & LR Scheduler Alignment on Resume:**

   * Starting a fresh `iter(dataloader)` without restoring data position/ledger offset or verifying `next_batch_hash` risks replaying or skipping batches unpredictably, and any LR scheduler state must stay aligned with the restored step alongside `muon_opt` and `adamw_opt`.

### C. Gaps & Bugs Found in `checkpoint_engine.py` vs. `runbook.md`

| Area / Issue in `checkpoint_engine.py` | `runbook.md` Ref | What Is Missing or Buggy Right Now |
| ----- | ----- | ----- |
| **Hardcoded `data_manifest_id` on Save** | §3 Step 7, §7 | `_write_seal_upload_commit` hardcodes `data_manifest_id="default-ledger-v1"` instead of using a passed/configured manifest ID, which can cause avoidable `DataManifestError` mismatches if your run uses a specific dataset/ledger ID. |
| **No-Op / Incomplete `model_meta` Strict Check** | §3 Step 6, §7 | In `claim_and_restore`, `manifest_keys = manifest.frozen_hashes` and `_ = manifest_keys, model_meta` are placeholders—tensor names, shapes, and dtypes in `model_meta` are not actually validated (`StrictLoadError` is defined but never raised). |
| **Proof Failure Raises `CheckpointError` Instead of Retrying/Fallback** | §3 Step 8, §12.1 | Inside the candidate loop, a failed `verify_proofs_fn` raises `CheckpointError` (exit `78`), which is re-raised immediately in the `except CheckpointError` / `except Exception` handling rather than falling back cleanly to the next candidate commit (`RestoreCheckError` / CK-05). |
| **`code_sha256` / `git_sha` Not in `EnvSpec`** | §3 Step 4, §7 | `EnvSpec` checks `image_digest`, `torch_version`, `cuda_version`, `nccl_version`, `config_sha256`, `tokenizer_hash`, `embedding_policy_id`, `omp_num_threads`, and `deepspeed_config_sha256`, but omits `code_sha256` and `git_sha`. |
| **No Retention / Pruning or `pins.json` Enforcement** | §2, §12.3 | `protected_every_n` is computed in `save()`, and `protected` is written to `commits.jsonl`, but there is no retention pruner (`--keep`, `--protect-every`, `pins.json`) to delete old unpinned checkpoints when disk space gets tight. |
| **Single Shared Folder vs. Per-Rank / `DataParallel` Shards** | §2, §10.4 | `_write_seal_upload_commit` writes `shard_rank{self.rank:05d}.bin` directly into `self.store.run_dir / step_dir_rel`. On a 20 GB Kaggle disk with multi-GB checkpoints, keeping multiple unpruned step folders can still fill `/kaggle/working` if `nvme_cache_dir` and `store.root` share the same filesystem. |
| **No Rollback (`--from-step`, `--skip`, `--branch`) or Telemetry Emitters** | §3, §6, §10.4, §11 | No built-in rollback/skip helper or structured `restore.done` / `restore.failed` / `restore.fatal` event payload helpers (`verify_s`, `download_s`, `load_s`, `checks_s`, `restore_s`). |
| **Spin-Lock Edge Case on Crash** | §3 Step 1 | `cas_write_latest` uses a `.active` lockfile; if a process is `SIGKILL`ed mid-lock, a stale `.active` file could block subsequent lock acquisition unless cleaned or handled safely. |

## 2. Why Checkpoint Restore Is Required, How to Resolve Root Causes, and How to Prepare

### Why Checkpoint Restore Is Required

Training runs stop for two distinct classes of reasons (`runbook.md` §1 & §10):

1. **Clean / Expected Interruptions (Exit `75`):** Session time limits, manual stops, preemptions, or node health drains. Work since the last committed checkpoint is re-run bit-equally without losing progress.

2. **Failures & Anomalies (Crash or Exit `78`):**

   * **Storage / I/O exhaustion:** Disk hitting 100% (`iostream` error during `torch.save`, as occurred when `state.db` + `.tmp` saturated `/kaggle/working`).

   * **Runtime / Process crashes:** OOM, `SIGKILL`, `NCCL` collective timeout, or step watchdog hang.

   * **Numerical or Checkpoint Corruption:** `NaN` / loss spike (`CK-07`), SHA-256 mismatch (`CK-04`), or Four-Proof mismatch (`CK-05`).

**Core Rule (`runbook.md` §1 & §7):** Diagnose the stop cause before resuming. If the root cause (full disk, undefined variable/loss helper, bad batch, or spiked loss step) is still present, resuming will fail again or trigger a crash loop.

### Step-by-Step Pre-Restore Resolution Checklist

Before triggering a restore, execute these checks in order:

1. **Inspect Disk Space & Clean Incomplete Artifacts**

   * Verify available space in `/kaggle/working` and remove aborted `.tmp` files or large non-essential files (`state.db`) so plenty of room exists for checkpoint writes:

     ```bash
     df -h /kaggle/working && ls -lh /kaggle/working
     rm -f /kaggle/working/*.tmp /kaggle/working/state.db
     ```

2. **Verify Candidate Checkpoints Are COMPLETE**

   * With `SharedStore` / `ckpt.py`: confirm `MANIFEST.json` exists and the step is referenced by `latest.json` or `commits.jsonl`, with matching file sizes and SHA-256 hashes.

   * With our current Kaggle rolling checkpoints: confirm `transformer_420m_dp_1200_gpu0_rolling.pt` and `gpu1_rolling.pt` are present and correspond to the restored step (e.g., step `400`).

3. **Fix Any Code / Runtime / Numerical Root Cause**

   * **Missing globals / wrong `loss_fn` signature:** Ensure `dataloader` is instantiated and `loss_fn(model, batch)` accepts `(model, batch)` before starting the loop.

   * **Loss spike / `NaN`:** Do **not** continue past a spiked step; roll back to the last healthy checkpoint step $K$ *before* the loss began rising and skip bad batches (`--from-step K --skip 5 --branch b1`, `runbook.md` §6).

   * **Bad checkpoint (`CK-04` / `CK-05`):** Pin the last known-good step and fall back to an earlier verified commit (`runbook.md` §12).

4. **Pin Safe Fallback Steps Before Cleanup**

   * Keep any known-good step pinned/protected (`protected=True` / `pins.json`) so pruning cannot remove your recovery baseline.

## 3. The Checkpoint Restore Process & How to Verify It Worked

### A. Exact Order of Operations During Restore (`runbook.md` §3 & `checkpoint_engine.py`)

1. **Claim / Fence:** Read `latest.json` and atomically write `epoch + 1` via `cas_write_latest` (`FencedError` if epoch changed concurrently).

2. **Select Candidates:** Order candidates from `latest.json` first, then `commits.jsonl` newest-to-oldest (`candidates_newest_first()`).

3. **Verify Source Checksums:** Confirm each file in `MANIFEST.json` exists, matches byte size, and matches SHA-256.

4. **Check Environment:** Compare `manifest.env` against `asdict(env_spec)` (`EnvMismatchError` unless `allow_env_change=True`).

5. **Stage & Re-Verify Locally:** Copy files to `nvme_cache_dir` and re-check SHA-256 on the local copy.

6. **Validate Schema, Data Manifest & Resharding:** Check `model_meta` keys/shapes/dtypes (`StrictLoadError`), `data_manifest_id` (`DataManifestError`), and `world_size` / `ledger_offset` compatibility (`ReshardError`).

7. **Load State & Verify Four Proofs:** Run `load_fn`, verify `verify_proofs_fn(manifest)` (state digest, probe-loss bits, next-batch hash, frozen hashes), and confirm `current_frozen_hashes_fn() == manifest.frozen_hashes` (`FrozenChangedError` if altered).

8. **Resume Training Loop:** Set `start_step = manifest.step`, compute `TARGET_STEP = start_step + NUM_STEPS`, and continue training.

### B. How to Check That Restore Worked (`runbook.md` §3 & §10.4)

| Verification Check | What to Look For | Pass Condition |
|---|---|---|
| **1. Exact Step & Key Match** | Restore log / `run_restore_and_verify()` output | Restored step matches expected checkpoint (e.g., `400`), with zero missing/unexpected model keys |
| **2. All Four Proofs Pass** | `verify_four_proofs` / `restore.done` event | State digest, probe-loss bits, next-batch hash, and frozen fingerprints match; no `restore.failed` on the winning step |
| **3. Topology & Environment** | `env_spec` check & device setup | Matches expected GPU topology/environment without unintended `EnvMismatchError` or `ReshardError` |
| **4. Loss Curve Continuity** | First logged steps after restore (`start_step + 1`, etc.) | Loss continues smoothly from the prior curve (around `~28.72` at step 400) rather than jumping back to initial random loss |
| **5. Clean Checkpoint Write at Target** | Checkpoint output & disk check at `TARGET_STEP` | Save completes cleanly without `iostream` / `.tmp` errors, leaving healthy free space in `/kaggle/working` |

### C. Quick Audit Commands

```bash
# Check Kaggle working directory usage, checkpoints, and any leftover .tmp files
df -h /kaggle/working && ls -lh /kaggle/working
```