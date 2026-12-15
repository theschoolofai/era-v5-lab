# Mask-aware shards for SFT, RL and DPO data (spec v1, proposal)

Status: proposal from Team 10 for review by Teams 1, 5, 6 and 7. It adds a loss-mask sidecar and a writer to the shard plan in
[post_training_shard_plan.md](post_training_shard_plan.md) (which says "a private sidecar keyed by document ID stores the token-aligned
loss mask" and stops there). Nothing here changes a file that exists today. Every statement about another team's code names the file and
was read on lab main `67fc56b4`; where something could not be read, it says so.

## 1. Why the shard plan is not enough yet

The plan says to use Team 1's shard contract for SFT, RL and DPO data. Reading the code of that contract and of its two readers shows
five things in the way. They are facts about the current code, not opinions.

| # | What the code does | Where | What it means for post-training data |
|---|---|---|---|
| 1 | The shard writer leaves out any document that holds a special id other than the final EOS (`special` is a left-out reason). | `01-data-a/shards/shard_writer.py` (the `special` branch), `verify_shards.special_ids` | Every chat row holds `<\|im_start\|>` and `<\|im_end\|>`. Run through this writer, every SFT document would be left out. |
| 2 | The writer encodes text (a parquet text column, `encode_batch_fast`). | `shard_writer.py` | SFT records are already ids (`sft-record-v1`: `input_ids`, `loss_mask`, `turns`). Text would have to be rendered and encoded a second time, and could differ from the record. |
| 3 | A shard has `.bin`, `.idx.npy`, `.docs.parquet`, manifest. No per-token mask. | `01-data-a/shards/shard_format_v1.md` | The mask cannot be stored in a shard today. |
| 4 | `MixtureLoader` makes every real token a target and refuses SFT records. | `06-performance/dataio/mixture/config.py` (`refuse_sft_records`) | The pretraining loader cannot read SFT data. This is deliberate and tested. |
| 5 | The Trainer batch has one `mask`: "True = a real token". The same field is the attention mask of the inputs. | `06-performance/dataio/mixture/TRAINER_BATCH_FORMAT.md` section 1, `TrainerBatch` in `mixture/loader.py` | SFT needs the prompt attended to but not trained on. With one `mask` those two cannot be told apart. Putting the prompt at `mask = False` would hide it from attention too. |

Point 5 is taken from the batch-format note and from `TrainerBatch`; the Trainer it describes (`v5/train.py`) is not in this repo, so I did not read how
it uses `mask`. Team 5 should confirm. The other trainer path in the repo is different: `05-architecture/harness/week2/data.py` builds targets `y` filled with
`-100` and `doc_ids` / `pos_ids` per row, and `week2/model.py` (`packed_sdpa`, `eager_attention`) blocks attention between documents. That path can carry a
loss mask as `-100` labels without touching attention. The main-run script accepts only the week2 trainer (section 4); Teams 5 and 7 are asked to confirm which path the post-training stage uses (section 9).

Two producers make `sft-record-v1` rows today. `convert.py` persists them (`native_codec.write_records`); the bench trainer is the only reader of those
(`sft/README.md`, "Training from persisted records"). The G5 job's slice makes rows of the same schema through `sft_rows.NativeRetok` (plus the G5 fields
`prompt_len`, `n_tokens`, `n_trained`) and `sft_g5.py` reads those. This spec's writer reads the records `convert.py` persists (section 6), which is the
route that has the stored, validated records; rows made by `NativeRetok` have the same schema and could be fed to it unchanged, but that is not asked here.

## 2. Design: Team 1's three files stay as they are, one sidecar is added

A post-training shard is a normal Team 1 shard (`<shard_id>.bin`, `.idx.npy`, `.docs.parquet`, `.json`) plus one file:

| File | Content |
|---|---|
| `<shard_id>.mask.bin` | the loss mask, one bit per token of the `.bin`, in the same order |

Why one bit per token and not spans: a loader that reads a window of tokens `[a, b)` reads bits `[a, b)` with no search, the same way it reads
the `.bin`. The cost is 1/32 of the `.bin` (1 bit against 32), about 3.1 percent. Spans would be smaller but need a lookup per window.

### `.mask.bin` layout

- Header: 1,024 bytes, 256 little-endian int32, like the `.bin`. Slot 0 magic `20261026`, slot 1 version `1`, slot 2 token count (equal to the `.bin`'s),
  slots 3 to 10 the sha256 of the `.bin` payload (so a mask cannot be paired with the wrong tokens), the rest zero.
- Body: `ceil(token_count / 8)` bytes. Token `i` is bit `i % 8` (least significant bit first) of byte `i // 8`. Bits past the token count are zero.
  1 = the token is a training target, 0 = it is context.
- Rule 1: the first token of every document has bit 0 (nothing precedes it). This is the same rule as `sft/pack_layout.py`.
- Rule 2: the mask of a document equals the record's `loss_mask` (`mask[i] = 1` means token `i` is a target, as in the record and in `pack_layout`), with
  nothing else changed. The writer does not recompute it from text.

### `.docs.parquet`: columns added (Team 1 allows added columns by name)

`record_id`, `set_id`, `content_sha256` (of the source record), `effort`, `n_trained` (sum of the mask over the document), `role`
(`sft`, `rl_prompt`, `dpo_chosen`, `dpo_rejected`), `pair_id` (null unless DPO). Readers read columns by name, so these break no existing reader (Team 1's
format note says so; the readers named there were checked by Team 1, not by me).

### Manifest additions

`role` (`sft`, `rl_prompts`, `dpo_pairs`), `record_schema` (`sft-record-v1`), `dictionary_sha256` and `encoder_sha256` (from the record's
provenance), `mask_sha256`, `allowed_special_ids` (the chat markers and the EOS, as ids, taken from the dictionary), and the release
manifest of the plan above.

## 3. Roles

- **SFT:** one record is one document. Bits come from the record's `loss_mask`. The document ends with one EOS: the record's own when its last id is the EOS id, otherwise the writer appends it with mask bit 0 (Team 1's rule: each document is its tokens followed by one EOS). `validate_record` does not require the EOS, so the writer does not assume it; an EOS inside a document is refused.
- **RL prompt pools:** the document is the serving prefix (it ends where the answer starts, the "open assistant turn" of the plan). All mask bits are 0:
  nothing in a prompt is trained (so the zero-target refusal of the SFT readers does not apply to this role, section 6.4). The verifier references stay in the private sidecars of the plan, keyed by problem id, never in the shard.
- **DPO:** a pair is two documents next to each other, `dpo_chosen` then `dpo_rejected`, with the same `pair_id` and the same prefix. The mask of each
  covers its completion. The two documents may share a pack: `doc_ids` already blocks attention between documents (section 5), so one cannot see the other.
  What the container must keep is that the two stay adjacent in one shard and addressable by `pair_id`.

DPO records do not exist yet in the repo as data (only the record format, `adapters/preference_record.py`, and a loss). This section is the container
only; it does not decide which preference sets are used. That is the open G10-I decision.

## 4. What the reader must do

A reader of a post-training shard returns, per document, `tokens`, `loss_mask` and the document boundaries from `.idx.npy`. Checks on open:
magic and version of both files, equal token counts, the `.bin` sha256 in the mask header equals the payload's, the manifest's tokenizer and dictionary
digests equal the consuming run's, and every id below the dictionary's size (1,287,967 for the final dictionary, never the padded head).

Packing: `sft/pack_layout.py` already turns documents into `input_ids`, `loss_mask`, `doc_ids`, `pos_ids`, `cu_seqlens`. Its rows are exactly what the reader
returns, so the reader feeds `layout` directly.

**The seam that is not Team 10's to close alone.** The Trainer's batch has no field that separates "trained" from "present". Two ways to close it, for Team 5 and
Team 6 to choose:

1. Add `loss_mask` to the batch: `mask` stays "a real token" (and the attention mask), `loss_mask` says which targets count. The loss is the mean over
   `mask & loss_mask`. For MTP, depth `j` counts a target at `t + 1 + j` only if `doc_ids` agree (the existing rule) and `loss_mask[t + 1 + j]` is 1.
2. Pass the SFT target as `-100` labels, the way `MixtureLoader` pieces and `week2/data.py` already carry `targets` / `y` with -100, and have the adapter keep
   those out of the loss, not out of attention. The week2 path needs no new field for this.

**Working assumption until Teams 5 and 7 say otherwise: way 2.** The main-run script accepts only the week2 trainer (`07-infrastructure/slurm/mainrun.sbatch`:
`V5_TRAINER must be week2 or sim`), and that path already takes `-100` targets and `doc_ids`, so it needs no new batch field. The reader therefore returns the
mask as a labels array with `-100` where the bit is 0, as well as the bits themselves. Way 1 stays open for the `Trainer` of the batch note.

Until a trainer path is confirmed, the shards can be written and verified, and the bench trainer can read the records they come from. No trainer reads the shards yet; that needs the reader of section 4 on the confirmed path.

## 5. Packing rules the shard must not break

- A document is never split across shards (Team 1's rule, unchanged).
- The first token of a document never trains and a document's last token never predicts the next document's first (`pack_layout.shifted_labels`).
- A DPO pair's two documents are scored separately; their loss is computed per completion. Attention between them is already blocked by `doc_ids`, as for any two
  documents in a pack. A pair is never split across shards, and the reader keeps the two addressable by `pair_id`.

## 6. The writer (the part Team 10 builds)

A new script `sft/shard_writer_post.py` (name proposed), one part in, one set of shard files out:

1. Input: the `sft-record-v1` files that `convert.py` persists, read with `native_codec.read_records(path, expect_codec=...)`, which already validates ids, turn boundaries, the mask and
   `content_sha256`.
2. Output: `.bin` through Team 6's `write_shard` (as Team 1's writer does), `.idx.npy`, `.mask.bin`, `.docs.parquet`, manifest last.
3. **Failure model.** Every file is written to `.tmp` and renamed; the manifest is renamed last, so a shard without a manifest is not a shard. A restart
   with the same command keeps the parts whose shards match their manifests and rewrites the rest. A crashed write leaves nothing a reader can open.
4. **Counts reconcile.** `records in = documents written + left out`, each left-out record listed by id with a reason (too long for a shard, bad record,
   disallowed special id, and for the `sft` role a record with no target: the SFT readers refuse `zero_targets`, so a record with an all-zero mask is left out,
   not written). The zero-target rule does not apply to the `rl_prompt` role, whose mask is all zero by design; for `dpo_chosen` and `dpo_rejected` each
   side needs at least one target. Zero silently dropped rows is a check, not a hope.
5. **Parity check, always on.** After writing, re-read every shard and compare each document's ids and mask bits with the source record. The reader that
   passes this is the reader the training job uses.
6. No benchmark text and no row text in any report: counts, ids and hashes only (the eval firewall).

## 7. Verifier change for Team 1's `verify_shards.py`

`verify_shards.py` names a special id inside a document as a fault. For `role` other than pretraining it should accept exactly the ids in the manifest's
`allowed_special_ids` and nothing else. This is a small, opt-in change (a flag), and it keeps every pretraining check as it is. Team 10 will propose it as a
PR to Team 1's folder, with a test that supplies a chat row to the pretraining mode and sees it refused.

## 8. Acceptance

A release of post-training shards is accepted when: the verifier passes with the role flag; the parity check of section 6 passes on every document; token and mask
counts reconcile with the records; a negative test shows that a mask paired with the wrong `.bin` is refused and that the pretraining loader refuses a
post-training manifest; and a bench-trainer smoke reads the shards and gives the same loss as it gives from the records.

## 9. Open points

- Team 5 and Team 7: please confirm the working assumption of section 4 (week2 path, `-100` labels) for the post-training stage, or say which path runs it. If the
  `Trainer` of the batch note is used, does it use `mask` for attention as the note says, and which fix do they prefer?
- Team 6: does `MixtureLoader` take a `role` and a mask sidecar, or does post-training get its own small loader? Section 4 works with either.
- Team 1: is a `--role` flag on the verifier acceptable, or should post-training use a copy?
- Team 7: the writer's restart behaviour (section 6.3) and the shard-set layout under the store prefixes of the plan.
- TSAI: whether DPO pairs belong in this container or in a separate set. Nothing is built for DPO until the G10-I data decision is made.

## 10. What is not done

No code in this change. The writer, the reader, the verifier flag and the trainer field are separate pieces, listed in sections 4, 6 and 7. The size and fill of the real
SFT mix are not measured here.
