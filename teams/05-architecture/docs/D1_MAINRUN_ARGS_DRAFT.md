# D1: the main run's reviewed trainer arguments (`mainrun.args`)

**Status: draft, in progress (owner @deepjyotisaha). No values are proposed for approval yet. Team 5 lead review needed.**

Checked against main `e4eb028a` (15 Dec 2026).

Team 7's main-run checklist (`teams/07-infrastructure/docs/mainrun_command_checklist.md`, row D1) asks Team 5 for one reviewed
argument file. `mainrun.sbatch` reads it through `V5_TRAIN_ARGS_FILE`, one `--option=value` per line, and holds the job
before training if anything is missing, repeated, abbreviated or not on its allowlist. Team 7 checks the form; Team 5 chooses
the values.

## What the launcher on main requires today, and the values so far

Dry run 2 (`jobs/2026-11-22-dryrun2.md`) is the last full command Team 5 recorded for `train_week2.py`, so it is the starting point.
The main-run column says what changes and who decides it.

| Option | What it sets | Dry run 2 | Main run | Status |
|---|---|---|---|---|
| `--config` | Model and training config | `configs/arms/dryrun2.yaml` (T2, 8 layers, width 512, context 2,048) | The main-run config: model size, context length, precision and output head, plus `approval.status: agreed`, a reference and `evaluation.approved` | **Open, TSAI.** `configs/config_v1.yaml` on main leaves `model.n_layer`, `d_model`, `n_head`, `d_ff`, `data.seq_len`, `precision` and the head empty; TSAI decides the size at Gate 4, once the corpus-v1 token count is known (`docs/model_size_working.md`). `configs/runtime.yaml`: `status: pending`, `approved: false`. **The config must also set `run.head_chunk`** (a number of positions, or `auto`, #2077) once the vocabulary is the dictionary's: dry run 2's arm leaves it out, and the head then needs about 84 GB for one 2,048-position microbatch at 1,287,967 ids. `validate()` on main does not yet catch this (#2118) |
| `--runtime` | Harness runtime contract | `configs/runtime.yaml` | Same file, once approved | Open (follows `--config`) |
| `--resolution` | Baseline overrides | `./inputs/resolution.yaml` (staged by TSAI) | A reviewed resolution file | Open: no main-run resolution file on main; follows the config |
| `--tokenizer-release` | Pinned tokenizer hash and byte policy | `frozen-p1536` | The final dictionary (1,287,967 ids, #1510) | **Gap 1 below:** no release on main names the dictionary's tokenizer |
| `--tokenizer` | Tokenizer file | `tokenizer_p1536.json` (sha256 `e6b93a93…`) | The dictionary's `tokenizer.json` (#1510 export) | Open: needs the file #1510 (Team 4, open) exports, and its hash |
| `--byte-table` | Byte table | `teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz` | The dictionary's plain byte table folder (#1510), which also needs `--duplicate-rows` (#1867, merged) | Open: needs the folder #1510 exports; `--duplicate-rows` is Gap 2 |
| `--train-data` | Training JSONL | `./inputs/train.jsonl` (sample-v0 text) | Team 6's mixture loader (`--mixture-config`) instead | Gap 2 |
| `--heldout-data` | Held-out text scored at each evaluation | `./inputs/heldout_v1.jsonl` (1,059 documents, 15 slices, sha256 `21c6e4b2…`) | heldout_v1, unless Data A names a newer set | Open, Data A |
| `--heldout-sources` | Per-document source and slice sidecar | `./inputs/heldout_v1_sources.jsonl` | Same set's sidecar | Open, Data A |
| `--heldout-sha256` | Official held-out hash file | `./inputs/heldout_v1.sha256` | Same set's hash file | Open, Data A |
| `--heldout-report` | Data-owner provenance JSON | `./inputs/heldout_report.json` | Same set's report | Open, Data A |
| `--eval-batch-tokens` | Tokens per held-out scoring batch | Not in that command (no default since #1535) | A measured value for the main-run config and GPU | Open, Team 5 |
| `--seed` | Reproducibility seed | `1234` | `1234`: `run.seed` in `configs/config_v1.yaml` (G5 week-1 gate, 24 Oct) | Recorded; confirm it stays |

Optional on main: `--lr`, `--logger-factory`, `--expert-load-every` (dry run 2: `50`), `--consolidate-step-checks` /
`--no-consolidate-step-checks`.

## Gaps between the trainer and the launcher's allowlist

These trainer options exist on main or in open PRs, but `mainrun.sbatch` on main refuses them:

| Option | Where | Why the main run may need it |
|---|---|---|
| *(Gap 1)* a tokenizer release for the final dictionary | `week2/artifacts.py` `TOKENIZER_RELEASES` (v0, frozen-c3, frozen-p1536) | The trainer refuses any tokenizer whose sha256 is not the selected release's ("Tokenizer identity mismatch"). #1867's end-to-end test patches this pin for its stand-in file, so no real dictionary run has passed the check. Team 5 adds the entry once Team 4 publishes the hash of the `tokenizer.json` that #1510 exports, and says whether it normalizes text (`NORMALIZING_TOKENIZER_SHAS`) |
| *(Gap 2)* `--mixture-config`, `--leak-check`, `--duplicate-rows` | trainer on main | Team 6's mixture loader instead of one JSONL; #1866 (open) allows them and makes `--train-data` optional |
| `--exposure-budget`, `--paid-launch` | trainer on main (V5-PK-004) | A paid run refuses to start without an exposure budget |
| `--heldout-shards` | #2093 (open) | Scores the held-out set as the dictionary encoder's shards when the vocabulary is above 131,072 (#2047) |
| `model.moe.dispatch: per_expert` | config value, #2105 (open) | Not an option: it would sit in the config the run uses |
| `run.head_chunk` | config value; check in #2118 (open) | Not an option, but required above 131,072 ids: unset, the KAS head scores a whole microbatch at once (about 84 GB at 2,048 positions). It cannot be combined with MTP or TST (#1919), so MTP at the dictionary size is TSAI's call |

## Next steps

1. Collect each open value from its owner (above) and record it here, linked to the decision. Ask Team 4 for the dictionary `tokenizer.json` hash (Gap 1, #1510).
2. List which gap options the main run needs, and ask Team 7 to add them to the allowlist (with #1866).
3. Check every value against the trainer on main (each path exists, its hash matches, the config passes `validate`).
4. Commit the reviewed `mainrun.args` for the Team 5 lead's review, and record the D1 answer on Team 7's checklist.

Open decisions that block final values: model size, context length and precision (TSAI, Gate 4), which trainer the main run uses (week2 or the production trainer),
and the node paths (D6, TSAI).
