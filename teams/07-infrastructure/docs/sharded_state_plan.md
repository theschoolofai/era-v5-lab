# Plan: checkpoints for sharded state (FSDP2 or ZeRO-3) — T07 R3

> **In simple words.** When the model is too big for one GPU, each GPU holds only a slice of the weights and
> of the optimizer state. A checkpoint must save each slice from the GPU that holds it, never gather the whole
> model in one place, and be able to load back on a different number of GPUs (a Spot node is lost, we restart
> on fewer). PyTorch's FSDP2 with DCP does all of this. DeepSpeed ZeRO-3 does not do the last part, so it is
> not our production path.

## 1. What runs today (tested)

| State layout | How it is saved | Load at another world size | Evidence |
|---|---|---|---|
| Replicated (DDP) | `get_state_dict` → DCP, one copy written | yes | T1, T2, T37, T38 (CPU, 1 and 2 ranks) |
| FSDP2 (`fully_shard`, DTensor) | DCP writes each rank's own slice, no gather | yes (DCP reshards on load) | T14, T17 (CPU, 2 and 3 ranks: digest same at any sharding); T16 save + reshard 2 → 1 needs 2 CUDA GPUs |
| EP experts + ZeRO-1 Muon/AdamW (review repo `v5/dist/ckpt_view.py`, `zero_save="sharded"`) | experts as `DTensor` `Shard(0)`; owner-only optimizer state under its own keys | yes | review repo gate `tests/gates/test_x38_ckpt_gloo.py` (not in the review repo; TSAI's side) |
| DeepSpeed ZeRO-1/2/3 (`ckpt/ds_ckpt.py`, optional backend) | DeepSpeed's own per-rank pieces + our manifest | **no**: held with exit 78 (T20); convert offline | T18–T22, 2 ranks on CPU, 8/8 pass (`results/r3_checkpoints/zero_export_2rank.log`) |

The checks a restore runs (state digest, bit-equal probe loss, next-batch id, frozen hashes) are computed from
each rank's local slice plus its offset, then summed across ranks (`fingerprints`, `_fingerprint_piece`). So the
digest is the same at any sharding, with no gather (T14, T17).

## 2. Decision

1. **Production sharded state = FSDP2 + DCP** through the existing `Checkpointer.save` / `restore`. No new
   function names. `get_state_dict(model, optim)` already gives DTensors under FSDP2, and DCP writes each
   slice once.
2. **DeepSpeed ZeRO-3 stays an optional backend**, for comparison runs only. Its checkpoint is tied to the
   world size it was saved at (T20). A Spot loss that leaves fewer nodes would hold the run until someone
   converts the checkpoint, so it does not meet R1/R2.
3. **Never gather the full state on one rank** at save time. Each rank writes about `state_bytes / W`. The
   one place that does build full weights is `export_safetensors` (once, at the end, on a CPU host). See §4.
4. **Multi-node: HSDP** (shard inside a node, replicate across nodes). DCP writes a replicated slice only
   once, so the bytes per save stay `state_bytes`, not `state_bytes × nodes`.
5. **Parallel save (this PR)** applies as-is: each rank writes `V5_SAVE_THREADS` files at once
   (`__<rank>_<i>.distcp`), uploads them in parallel, and rank 0 verifies all of them in parallel. Files per
   checkpoint = `W × V5_SAVE_THREADS` + `.metadata` + one `extra_rank<r>.json` and one `sums_rank<r>.json`
   per rank.

## 3. Size and time, as a function of the config

Production size is set at the 5 Dec briefing, so these are formulas. Put in the numbers when they arrive.

- `P` parameters, mixed precision with fp32 master weights and AdamW (2 fp32 moments): state ≈ `P × 12` bytes
  (weights 4 + moments 8). With Muon on the matrices (1 fp32 momentum): ≈ `P × 8` bytes for those.
- Per rank at world `W` under FSDP2: `state / W`. That is the local NVMe need per save (×
  `nvme_headroom` 1.2, × saves kept locally `keep_local` 2), and it is what `last_rank_bytes` checks before
  each save.
- Upload time per save ≈ `state / (W × per-rank upload rate)`. All ranks upload at once, and with
  `V5_SAVE_THREADS` > 1 each rank is no longer limited to one stream. Measure the rate on the real store with
  `python ckpt/bench_parallel_save.py --mb <per-rank MiB> --threads 1 8 --remote s3://<bucket>/bench`.

## 4. Gaps and what closes each one

| Gap | Closes it | Owner | When |
|---|---|---|---|
| T16 (FSDP2 save, resume, reshard 2 → 1) only runs on 2 CUDA GPUs; last GPU run predates parallel save | `V5_DEVICE=cuda python -m pytest -q support/tests/test_ckpt.py -k t16`, **needs GPU run** | TSAI (or Team 7 on a 2-GPU notebook) | before training |
| Production model under FSDP2 not tested with our checkpointer (needs Team 05 model at production config) | same test with the production model factory; config as input | Team 07 + Team 05 | after 5 Dec briefing |
| `export_safetensors` loads the whole model into one process: needs host RAM ≈ weights (fp32) | at production size, run it on a large-memory CPU host, or stream tensor by tensor from DCP (`torch.distributed.checkpoint.format_utils`) | Team 07 | before the first eval export |
| ZeRO-1 `LogicalView` gate test is not in the review repo | ask TSAI to add `tests/gates/test_x38_ckpt_gloo.py`, or confirm it runs on their side | Team 07 asks | review PR |
| Restore download is still one file at a time per rank | same thread pool as the upload, in `_restore_one` | Team 07 | follow-up PR |

## 5. Dtypes

The checkpoint stores each tensor in the dtype training holds it in. No casts at save. fp32 master weights and
optimizer moments stay fp32, and bf16 buffers stay bf16. The digest is taken over the raw bits of each
tensor in its own dtype (`_fingerprint_piece`), and the manifest records each key's dtype (`keys`). So a silent
cast at save or restore changes the digest and fails the restore check.
