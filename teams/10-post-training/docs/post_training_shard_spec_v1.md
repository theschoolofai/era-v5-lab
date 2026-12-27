# Mask-aware shards for SFT, RL and DPO data (spec v1, proposal)

Status: proposal from Team 10 for review by Teams 1, 5, 6 and 7. It adds a loss-mask sidecar and a writer to the shard plan in
[post_training_shard_plan.md](post_training_shard_plan.md) (which says "a private sidecar keyed by document ID stores the token-aligned
loss mask" and stops there). Nothing here changes a file that exists today. Every statement about another team's code names the file and
was read on lab main `67fc56b4`, and the points raised in review by Teams 1, 5 and 10 were re-read on lab main `6cd13c82`; where something could not be read, it says so.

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
loss mask as `-100` labels without touching attention, but `train_week2.py` also derives the model's `valid` from those labels, which is wrong for SFT (section 4). The main-run script accepts only the week2 trainer (section 4); Teams 5 and 7 are asked to confirm which path the post-training stage uses (section 9).

Two producers make `sft-record-v1` rows today. `convert.py` persists them (`native_codec.write_records`); the bench trainer is the only reader of those
(`sft/README.md`, "Training from persisted records"). The G5 job's slice makes rows of the same schema through `sft_rows.NativeRetok` (plus the G5 fields
`prompt_len`, `n_tokens`, `n_trained`) and `sft_g5.py` reads those. This spec's writer reads the records `convert.py` persists (section 6), which is the
route that has the stored, validated records; rows made by `NativeRetok` have the same schema and could be fed to it unchanged, but that is not asked here.

## 2. Design: Team 1's three files stay as they are, one sidecar is added

A post-training shard is a normal Team 1 shard (`<shard_id>.bin`, `.idx.npy`, `.docs.parquet`, `.json`) plus one file:

| File | Content |
|---|---|
| `<shard_id>.mask` | the loss mask, one bit per token of the `.bin`, in the same order |

Why one bit per token and not spans: a loader that reads a window of tokens `[a, b)` reads bits `[a, b)` with no search, the same way it reads
the `.bin`. The cost is 1/32 of the `.bin` (1 bit against 32), about 3.1 percent. Spans would be smaller but need a lookup per window.

### `.mask` layout

The file name does not end in `.bin` on purpose. Team 1's strict reader takes every `*.bin` under a folder, recursively, as a shard (`01-data-a/shards/read_shards_strict.py:101`), so a `<shard_id>.mask.bin` would be read as a shard, fail on its magic (`20261026`, not `20261025`), and make a folder of post-training shards fail that reader. Any other reader that finds shards by `*.bin` has the same problem.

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

The manifest is Team 1's manifest (`shards/shard_format_v1.md`) plus the fields below. The writer writes both: `schema_version` `shard-v1`, `format`,
`token_dtype`, `payload_uri`, `payload_sha256` and `payload_bytes` (the whole `.bin`, header included, 1,024 bytes plus 4 per token), `index_uri`,
`index_sha256`, `doc_count` and `eos_token_id`, computed from the files; and the nine descriptive fields `pack_id`, `dataset_version`, `language`,
`script`, `domain`, `capability_lane`, `split`, `programming_language` and `translation_provenance`, which the caller states (`write_shard(...,
description={...})`) and which are `null` when it states nothing: the writer does not guess what a mixed set's language or lane is. TSAI's
`adapters/run_checks.py` SHARD-03 and DATA-06 read these fields; they test only that the keys are present, so `null` passes (SHARD-01 reads the file hashes and the payload size, not these fields). What the nine mean for
a post-training shard was settled on #2101, #2328 and #2330 (below). Team 1's `audit/check_shard.py` also needs the cleaning and decontamination fields of a
pretraining shard, so it is not used in its pretraining mode on these shards; its `--role` path (section 7) applies only to a legacy tokenizer shard (a manifest with no `dictionary_sha256`), with `--specials-from`. The reader refuses a manifest that has `schema_version` but disagrees with itself or the files, and reads one
without it as before. Code and tests: #2328.

**One source set and one split per production shard (decided on #2101, #2328 and #2330).** A production shard holds the records of exactly one source set
and one split. The source set is the shard's `pack_id`: the cutter (`sft/post_shard_cut.py`) groups by the record's `set` and `split`, starts a new shard when either
changes, leaves out a record that has no `set` (reason `bad_set`), refuses a `pack_id` the caller states for a by-set cut (the set is the pack), and refuses a record `split` label that disagrees with the cut's
(`eval` is read as `validation`). The release manifest says which set each shard came from: besides the totals it carries `one_set_per_shard`, the table `set_descriptions`, `sets`, and
for every shard its `set`, `split`, `pack_id` and `description`, so a reader can attribute a shard to its source without opening it. A mixed-sets cut (`--mixed-sets`) is a choice
the caller makes explicitly, not the default, and it is for a rehearsal only: a production reconcile (`post_plan.py reconcile --mode production`) refuses it (`one_set_per_shard` is not true), and
`--require-set-descriptions` refuses it on a rerun as on a fresh cut (#2330).

**What a production cut is held to (decided on #2330 and #2333).** The production rules are checked by `post_validate.shard_release` and the cutter, and a rehearsal keeps the old reading.
(1) A folder is one split: the trainer reads a folder as one role, train or eval, and refuses a shard of the other split, so a folder with both is INVALID in every mode. The plan states the split of
its shard set (`train` or `validation`; a production check refuses a plan without it) and every shard carries it. (2) A `train` cut and a `validation` cut of one plan must not share a document id or a
source `content_sha256`; both are INVALID when they do (the trainer's `check_shards_disjoint` would refuse them at training time). (3) The release's `set_descriptions` states every planned source set
as an object of the nine fields, also a set whose records were all left out and so has no shard (`--require-set-descriptions` holds for a fresh cut and for a rerun of an existing one); a null or partial
row is not a description, and each shard's manifest and release entry must say what its set's row says. A set row may state its own `split`, but a `null` there is refused when the cut asks for a split:
it would clear the request. (4) The `.docs.parquet` has every column the trainer reads (`record_id`, `set_id`, `role`, `pair_id`, `n_trained`, `content_sha256`, `effort`).

**Roles are not capability lanes.** `role` says how the trainer uses a document (SFT target, RL prompt, DPO side). `capability_lane`, `domain`, `language`, `script`,
`programming_language`, `dataset_version` and `translation_provenance` describe the data and come from what the caller states about that source set (`--set-descriptions`);
nothing derives them from `role`, and the writer and the cutter never invent a value to fill a field. A field nobody stated is `null`.

**What the checks prove.** TSAI's `adapters/run_checks.py` checks differ in what they read: SHARD-01 checks the file hashes and the payload size against the manifest;
SHARD-03 and DATA-06 check that the descriptive keys are present. A `null` value therefore passes SHARD-03 and DATA-06, and that does not establish that the shard is
ready for production: whether a shard's descriptive fields are the true ones is a separate question that the per-set table of the cutter and the pipeline (`--set-descriptions`, and `--require-set-descriptions` to refuse a set the table does not state) answer, not these checks. (Independent validation by Data A confirmed the distinction.)

**Header slots 3-10 of the `.bin`** hold the `dictionary_sha256` for a dictionary shard (a manifest with a `dictionary_sha256`) and the `tokenizer_sha256` for a tokenizer-only shard.
This is Team 1's rule (`audit/check_dictionary_shard.py`, `shard_format_v1.md`) and the post-training verifier of section 7 checks it. The writer stamps it through `header_pin(dictionary_sha256, tokenizer_sha256)` in `sft/post_shard.py` (the approved #2101), and `open_shard` refuses a shard whose header holds anything else, so the writer, the reader and the verifier of section 7 agree. The `.mask` header is different: its slots 3-10 bind the mask to the `.bin` payload (above).

**The pretraining loader must refuse these shards.** A reader of pretraining shards (Team 6's `dataio/mixture/shards.py::read_shard`) has to refuse, after its schema check, a
manifest that has a `role` or a `mask_uri` / `mask_sha256`, by name and independent of the header pin: the header pin is the tokenizer's or the dictionary's hash, so a post-training shard
passes it, and without this rule a pretraining run would read prompt tokens and masked tokens as ordinary text. The guard is Team 6's code (offered on #2328, now #2379: approved by Data A and by Team 6's reviewer at `9a960de2`, not merged yet); the writer
cannot supply it.

The fields of this module:

`role` (`sft`, `rl_prompt`, `dpo_chosen`, `dpo_rejected`: the same four values as the `role` column and as `ROLES` in `sft/post_shard.py` and in Team 1's `audit/post_training_role.py`), `record_schema` (`sft-record-v1`), `dictionary_sha256` and `encoder_sha256` (from the record's
provenance), `mask_sha256`, `allowed_special_ids` (the chat markers and the EOS, as ids, taken from the dictionary; a verifier checks this list against the dictionary, it does not trust it, section 7), and the release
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

Packing: `sft/pack_layout.py` (it comes with #2027 and is not on main yet) turns documents into `input_ids`, `loss_mask`, `doc_ids`, `pos_ids`, `cu_seqlens`. Its rows are exactly what the reader
returns, so the reader feeds `layout` directly.

**The seam that is not Team 10's to close alone.** The Trainer's batch has no field that separates "trained" from "present". Two ways to close it, for Team 5 and
Team 6 to choose:

1. Add `loss_mask` to the batch: `mask` stays "a real token" (and the attention mask), `loss_mask` says which targets count. The loss is the mean over
   `mask & loss_mask`. For MTP, depth `j` counts a target at `t + 1 + j` only if `doc_ids` agree (the existing rule) and `loss_mask[t + 1 + j]` is 1.
2. Pass the SFT target as `-100` labels, the way `MixtureLoader` pieces and `week2/data.py` already carry `targets` / `y` with -100, and have the adapter keep
   those out of the loss, not out of attention. The week2 path needs no new field for this.

**Working assumption until Teams 5 and 7 say otherwise: way 2, with the model's `valid` taken from the real tokens and never from the labels.** The reader
returns the mask as a labels array with `-100` where the bit is 0, as well as the bits themselves. Way 1 stays open for the `Trainer` of the batch note.

Why the condition on `valid` (found by Team 5's review, checked on lab main `6cd13c82`): in `05-architecture/harness/train_week2.py` the model's `valid` is
`targets != -100` (lines 79 and 132, and `model(tx, ty != -100, ...)` at 1538-1539). In the week2 model `MoE.forward` multiplies the routed gates and every shared
expert by it (`week2/model.py:372` and `:385`). So a prompt token labelled `-100` there would get no MoE output in any layer, its hidden state (which later
tokens attend to) would be wrong, and it would drop out of the router's load counts. In pretraining `-100` only marks padding, so this does not show. For post-training,
a trainer must take `valid` from the real tokens (the attention mask, or `doc_ids > 0` in a pack) and carry only the loss in the labels. `train_week2.py` does not
do this today and must not be used for SFT as it is.

**First trainer: `capstone/sft_g5.py`.** It already keeps the two apart: `valid` is the batch's attention mask and the loss mask arrives as `IGNORE` labels
(`sft_g5.py:155-159`), on Team 5's week2 `LanguageModel`. It runs right-padded rows only and passes no `segments`, so it does not pack. The week2 model already takes
packed rows through `segments = (doc_ids, pos_ids)` (`model.py:203`, `packed_sdpa`), so reading a pack there looks like passing the layout's `doc_ids` and
`pos_ids` into `G5ForBench`, with no change to Team 5's model. That is not built or run; a CPU test of packed against unpacked loss on a tiny model would confirm it.
`sft_g5` trains no MTP head; the MTP rule above matters only if post-training moves to `train_week2.py`, where the second-next target is already kept inside one
document (`:1542-1547`) and would also need `loss_mask[t + 2]`. The Team 5 lead's OK on this choice is pending.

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
2. Output: `.bin` through Team 6's `write_shard` (as Team 1's writer does), `.idx.npy`, `.mask`, `.docs.parquet`, manifest last.
3. **Failure model.** Every file is written to `.tmp` and renamed; the manifest is renamed last, so a shard without a manifest is not a shard. A restart
   with the same command keeps the parts whose shards match their manifests and rewrites the rest. A crashed write leaves nothing a reader can open.
4. **Counts reconcile.** `records in = documents written + left out`, each left-out record listed by id, source row index and reason (a repeated id leaves out the later copy only, so the parity check compares by position) (too long for a shard, bad record,
   disallowed special id, and for the `sft` role a record with no target: the SFT readers refuse `zero_targets`, so a record with an all-zero mask is left out,
   not written). The zero-target rule does not apply to the `rl_prompt` role, whose mask is all zero by design; for `dpo_chosen` and `dpo_rejected` each
   side needs at least one target. Zero silently dropped rows is a check, not a hope.
5. **Parity check, always on.** After writing, re-read every shard and compare each document's ids and mask bits with the source record. The reader that
   passes this is the reader the training job uses.
6. No benchmark text and no row text in any report: counts, ids and hashes only (the eval firewall).

## 7. Verifier changes in Team 1's folder

Three Team 1 checkers fault a chat row for the same reason, a special id inside a document (named in Team 1's review):

- `shards/verify_shards.py` (names a special id inside a document as a fault);
- `audit/check_shard.py` ("an EOS at the end of every document and no other special id");
- `audit/check_dictionary_shard.py` (the same checks, with the special ids taken from the dictionary).

Decision (Data A lead, #2088): one opt-in flag `--role` in each checker, backed by one shared set of checks (`audit/post_training_role.py`, approved at #2359), not three copies that drift.
The flag is off by default:

- **Flag off:** every pretraining check stays as it is, and a manifest that has a `role` is refused with one row that says so (a manifest with no `role` is
  pretraining), so a post-training shard fails for that reason and not on its special ids.
- **Flag on (`--role`):** the checker accepts special ids inside a document only if they are in the allowed list, and it **derives that list itself** from the
  dictionary's tokenizer, not from the file it checks. It then checks that the manifest's `allowed_special_ids` equals the derived list. A verifier that took its
  allow-list from the file it checks would pass a manifest that lists an extra id.
- **Which special tokens are allowed (Team 1's follow-up on `aaac921b`):** `check_dictionary_shard.py` takes every special added token of the dictionary's tokenizer plus the EOS,
  so a flag that derived its list "the same way" would allow every special token inside a document, not only the chat markers. The list is therefore fixed by
  string, and only the ids are resolved from the dictionary: `<|im_start|>`, `<|im_end|>`, `<|think|>`, `<|/think|>`, `<|tool_call|>`, `<|/tool_call|>`,
  `<|tool_result|>`, `<|/tool_result|>` (the eight of `sft/sft_mix_proposal.md`, line 23), plus the EOS. The same list serves all three roles for now; a role could
  only narrow it. The ids printed beside those names in that file (129994, 130816, 130823, 130824, 130773, 130825, 130774, 130826, EOS 130822) are the ones of the frozen
  p1536 tokenizer, so a check must not hard-code them: it resolves them from the dictionary the manifest names. In `check_shard.py` all of them except `<|im_start|>` lie in the
  reserved block `SPECIAL_LO`..vocab (130,725 to 131,071, line 50), so with the flag on that checker lets exactly these ids through inside a document and nothing else in the block.

**Two paths, kept apart.** The legacy tokenizer path (`check_shard.py`, and `check_dictionary_shard.py` on a manifest with no `dictionary_sha256`) pins the p1536 tokenizer: the header
slots, the vocabulary and the frozen `tokenizer_sha256`. The dictionary-aware path (`check_dictionary_shard.py` on a manifest with a `dictionary_sha256`) takes the vocabulary, the EOS and the
header pin from the dictionary (the one given with `--dictionary`, or the frozen indic3 entry), and requires both the manifest's `tokenizer_sha256` and the `tokenizer.json` given to be the dictionary's own
`tokenizer_p1536.json`, so another tokenizer cannot supply the allow-list. `--role` needs `--dictionary` or `--specials-from`, because the allow-list is derived from a tokenizer.

Status: the flag is implemented and approved as #2359 (Team 10's PR to Team 1's folder), with a test that supplies a chat row to the pretraining mode and sees it refused. Without the flag
the three checkers are not run on post-training shards. The writer's header pin (section 2) and this verifier's agree.

## 8. Acceptance

A release of post-training shards is accepted when: the checkers of section 7 that apply to the shards' type pass with the role flag and refuse the same shards without it (a legacy tokenizer shard, a manifest with no `dictionary_sha256`: `verify_shards.py --role` with `--tokenizer`, `check_shard.py --role` and `check_dictionary_shard.py --role`; a dictionary shard, a manifest with a `dictionary_sha256`: `check_dictionary_shard.py --role` with `--dictionary`, because `verify_shards.py --role` takes `--tokenizer` and refuses `--dictionary`, so it is not a gate for these shards); `read_shards_strict.py` reads a folder of them (the `.mask` name does not end in `.bin`); the parity check of section 6 passes on every document; token and mask
counts reconcile with the records; a negative test shows that a mask paired with the wrong `.bin` is refused and that the pretraining loader refuses a
post-training manifest; and a bench-trainer smoke reads the shards and gives the same loss as it gives from the records.

**Required behaviour and the implementations under review.** Sections 2 to 8 state what a production release requires. The code that meets it is not all merged: the loader guard is #2379 (approved by Data A and by Team 6's reviewer at `9a960de2`, not merged yet), and the cutter's description checks (#2330) and the shard stage (#2333) are still under review, so where one of them differs from this text, this text is the requirement and the PR is what is checked against it.

## 9. Open points

- Team 5 and Team 7: a Team 5 member's review prefers separate "real token" and "trained" fields and found the `valid` condition of section 4. Please confirm, as lead, that the first trainer is `capstone/sft_g5.py` with `valid` from the real tokens, or say which path runs post-training. If the
  `Trainer` of the batch note (`v5/train.py`, not in this repo) is used, does it use `mask` for attention as the note says?
- Team 6: does `MixtureLoader` take a `role` and a mask sidecar, or does post-training get its own small loader? Section 4 works with either.
- Team 1: a Team 1 member prefers a flag, off by default, to a copy (review above). The Data A lead decides, for all three checkers of section 7.
- Team 7: the writer's restart behaviour (section 6.3) and the shard-set layout under the store prefixes of the plan.
- TSAI: whether DPO pairs belong in this container or in a separate set. Nothing is built for DPO until the G10-I data decision is made.

## 10. What is not done

No code in this change. The writer (`sft/post_shard.py`, #2101) is a separate PR, and so is the verifier flag (#2359); a command-line wrapper, the reader on the trainer and the packed `sft_g5.py` wiring are not built (sections 4, 6 and 7). The size and fill of the real
SFT mix are not measured here.
