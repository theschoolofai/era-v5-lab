# D1 status: the main run's trainer arguments (`mainrun.args`)

**This is a status page, not the D1 answer. D1 stays open.** It lists what each argument waits on. It approves no values. The
reviewed `mainrun.args` follows in its own PR. Owner: @deepjyotisaha.

Checked against main `962d5bbc`, PR states as of 18 Dec 2026. The first version was checked against `e4eb028a` (15 Dec).

## What D1 is

The main run reads its trainer arguments from one text file, `mainrun.args`. `mainrun.sbatch` reads it through
`V5_TRAIN_ARGS_FILE`: one `--option=value` per line, or a switch on its own. It holds the job before training if an option
is missing, repeated, abbreviated or not on its allowlist. Team 7's main-run checklist
(`teams/07-infrastructure/docs/mainrun_command_checklist.md`, row D1) asks Team 5 for this file, reviewed. Team 7 checks the
form. Team 5 chooses the values, many of which come from other teams or TSAI.

The checklist keeps the main run no-go until Team 5 answers D1, D2, D5 and D6. This page tracks D1: every
argument the main run needs, with its value where one is known, and otherwise what it waits on.

## What changed since 15 Dec

| Change | Effect on D1 |
|---|---|
| #1866 merged | The launcher accepts `--mixture-config`, `--leak-check` and `--duplicate-rows`. `--train-data` is no longer required: the file sets exactly one of `--train-data` and `--mixture-config` |
| #2086 and #2093 merged (#2047) | Above 131,072 ids the trainer refuses held-out text it would encode with `--tokenizer`. A dictionary run passes `--heldout-shards`, which needs `--mixture-config` |
| #2276 (approved, not merged) | Adds `--heldout-shards` to the launcher's allowlist. Without it, a dictionary run's `mainrun.args` holds at launch |
| #2133 merged (#2118) | `validate()` requires `run.head_chunk` above 131,072 ids |
| #2303 (approved by Team 7, not merged) | The launcher passes `--checkpoint-cache-dir /nvme/ckpt` on every attempt and owns the option (D5, #2017). Once it merges, `mainrun.args` must not set it: the launcher holds the job if it does |
| Issue 1877 closed | `mainrun.sbatch:82` starts only `week2` (`train_week2.py`), so this page assumes that trainer |
| #2285 (open, issue 2055) | TSAI ruled that each of the dictionary's 85,488 repeated ids counts as its first id. #2285 builds this in the head, the trainer's rows, the held-out scores and the unigram counts |

## Required by the launcher (12 options)

`mainrun.sbatch` on main requires each once, with a value.

| Option | What it sets | Main-run value | Waits on |
|---|---|---|---|
| `--config` | Model and training config | The main-run config. `configs/config_v1.yaml` still leaves `model.n_layer`, `d_model`, `n_head`, `d_ff`, `data.seq_len` and `precision` empty, and its `tokenizer.vocab_size` is 131,072 | **TSAI:** model size, context length and precision (Gate 4). #2040 (open) sets `vocab_size` to the dictionary's 1,287,967. See "Config values" below |
| `--runtime` | Harness runtime contract | `configs/runtime.yaml` | **TSAI:** it says `status: pending` and `approved: false`. The checklist asks for `approval.status: agreed`, a reference and `evaluation.approved` |
| `--resolution` | Baseline overrides | A reviewed resolution file | Follows `--config`. No main-run resolution file is on main |
| `--tokenizer-release` | The pinned tokenizer hash | A release for the final dictionary | **Gap.** `TOKENIZER_RELEASES` on main has only `v0`, `frozen-c3` and `frozen-p1536`. Team 5 adds the entry once the dictionary's `tokenizer.json` hash is pinned (TSAI, #1510) |
| `--tokenizer` | Tokenizer file | The dictionary's `tokenizer.json` | #1510 (Team 4, open) and its pinned hash |
| `--byte-table` | Byte table | The dictionary's plain byte-table folder | #1510. Goes with `--duplicate-rows` below |
| `--heldout-data` | Held-out text | heldout_v1 (1,059 documents, 15 slices), unless Data A names a newer set | Data A |
| `--heldout-sources` | Per-document source and slice sidecar | heldout_v1's sidecar | Data A |
| `--heldout-sha256` | Official held-out hash file | heldout_v1's hash file | Data A |
| `--heldout-report` | Data-owner provenance JSON | heldout_v1's report | Data A |
| `--eval-batch-tokens` | Tokens per held-out scoring batch | A value measured on the main-run config and GPU. The trainer has no default | **Team 5**, once the config and GPU are known |
| `--seed` | Reproducibility seed | `1234` (`run.seed` in `config_v1.yaml`, G5 week-1 gate, 24 Oct) | Confirmed by the Team 5 lead (18 Dec); dry runs 1 and 2 used it |

## The data source and its partners

A dictionary-size main run uses Team 6's mixture loader. These options go with it.

| Option | On the allowlist? | Main-run value | Waits on |
|---|---|---|---|
| `--mixture-config` | Yes (#1866) | Team 6's `MixtureLoader` stage config for the final corpus | Data A, Data B and Team 6. TSAI: no data runs yet |
| `--leak-check` | Yes (#1866) | Data A's `leak_summary.json` covering the loader's shards. The trainer refuses `--mixture-config` without it | #2260 (Team 1, open) builds it for a frozen view |
| `--duplicate-rows` | Yes (#1866) | The dictionary's `duplicate_rows.tsv`, needed when `--byte-table` is the plain folder | #1510 |
| `--heldout-shards` | **No:** #2276 (approved, not merged) adds it | The held-out set written as validation shards by the training shards' encoder and dictionary | #2107 (Team 1, approved) writes them; the real run waits for the data go-ahead. #2276 waits for TSAI's merge |
| `--train-data` | Yes | Not used: the file sets exactly one of `--train-data` and `--mixture-config` | n/a |

#2262 (Team 1, approved, not merged) makes the launcher hold when `TOKENIZER_SHA` or `DICTIONARY_SHA` differs from the stage config's shard
pins, so those two environment values must match the files above.

## Other trainer options

| Option | On the allowlist? | Main run | Waits on |
|---|---|---|---|
| `--exposure-budget`, `--paid-launch` | **No** | V5-PK-004: a paid run refuses to start without an exposure budget. It can be declared with `--paid-launch` or `AXIOM_PAID_LAUNCH=1` | **Open question for Team 7 and TSAI:** is the main run a paid launch? If yes, the allowlist needs at least `--exposure-budget` |
| `--expert-load-every` | Yes | Dry run 2 used `50` | Team 5 |
| `--lr` | Yes | Unset: the config's learning rate | Team 5, with the config |
| `--logger-factory` | Yes | The main run's logger | D6 (TSAI) |
| `--consolidate-step-checks` / `--no-consolidate-step-checks` | Yes | One of the two | Team 5 |

**Options that keep their defaults.** The allowlist leaves out these trainer options, so the main run takes the trainer's
defaults: Team 7's loss-spike guard (`--spike-ratio` 1.5, `--spike-steps` 3, `--spike-window` 100),
`--final-checkpoint-timeout-s` (600), `--router-drift-every` (off), `--route-window` (off), `--weight-snapshots` (off),
`--local-retain` (0) and `--reserve-gib` (3). If Team 5 wants another value for one of them, the allowlist has to accept it
first, as with `--exposure-budget`.

## Config values (not options, but part of D1)

These go in the file `--config` names. The checklist asks Team 5 to confirm them, and after the first checkpoint each is part
of the run's identity.

| Value | Main run | Waits on |
|---|---|---|
| `n_layer`, `d_model`, `n_head`, `d_ff`, `seq_len`, `precision` | Not chosen | TSAI, Gate 4 |
| `tokenizer.vocab_size` | 1,287,967 (the final dictionary) | #2040 (open) |
| `run.head_chunk` | Required above 131,072 ids (#2133): a number of positions, or `auto` with `run.head_chunk_budget_mb` (#2077). Unset, the head scores a whole microbatch at once, about 84 GB at 2,048 positions | Team 5, with the size and GPU. It cannot be combined with MTP or TST (#1919), so MTP at this size is TSAI's call |
| `model.moe.dispatch` | `loop` today; `per_expert` once #2105 merges, if chosen | TSAI. @shivman suggests `per_expert` after one run on the training GPU (#2105). Needed before the first checkpoint |
| Router arm | A4b+A7 is Team 5's recommendation (#1093) | TSAI (issue 1902) |
| Repeated ids | Each counts as its first id | #2285 (open) |
| Unigram prior counts at the dictionary size | Not on main | Issue 1989: TSAI to name the shards for the counts file |

## What blocks D1

| Decision or input | Owner |
|---|---|
| Model size, context length, precision; config and runtime approval | TSAI |
| The dictionary's `tokenizer.json` pin, and its release entry | TSAI, Team 4 (#1510), then Team 5 |
| The final corpus's stage config and leak summary | Data A, Data B, Team 6 (#2260) |
| The held-out shards' real run | Data A (#2107), after TSAI's data go-ahead |
| `loop` or `per_expert`; router arm | TSAI |
| Whether the main run is a paid launch (`--exposure-budget`) | Team 7, TSAI |
| Node paths and logger (D6) | TSAI |

Values Team 5 can give now: `--seed 1234` (confirmed) and `--expert-load-every`. `--eval-batch-tokens` and
`run.head_chunk` need the model size and the GPU.

## Next steps

1. Ask Team 7 and TSAI whether the main run is a paid launch. If it is, ask Team 7 to add `--exposure-budget` to the
   allowlist, and choose `--paid-launch` or `AXIOM_PAID_LAUNCH=1`.
2. Fill in each value as its decision lands, linked to it, and recheck this page against main.
3. Check every value against the trainer on main: each path exists, its hash matches, and the config passes `validate`.
4. Commit the reviewed `mainrun.args` for the Team 5 lead's review, and record the D1 answer on Team 7's checklist.
