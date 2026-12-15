# D1: the main run's reviewed trainer arguments (`mainrun.args`)

**Status: draft, in progress (owner @deepjyotisaha). No values are proposed for approval yet. Team 5 lead review needed.**

Checked against main `e4eb028a` (15 Dec 2026).

Team 7's main-run checklist (`teams/07-infrastructure/docs/mainrun_command_checklist.md`, row D1) asks Team 5 for one reviewed
argument file. `mainrun.sbatch` reads it through `V5_TRAIN_ARGS_FILE`, one `--option=value` per line, and holds the job
before training if anything is missing, repeated, abbreviated or not on its allowlist. Team 7 checks the form; Team 5 chooses
the values.

## What the launcher on main requires today

| Option | What it sets | Value source | Status |
|---|---|---|---|
| `--config` | The model and training config | Team 5 lead; must have `approval.status: agreed`, a reference, `evaluation.approved` and bf16 | Open: `configs/runtime.yaml` on main still says `status: pending`, `approved: false` |
| `--runtime` | Harness runtime contract | Team 5 | Open |
| `--resolution` | Baseline overrides | Team 5 | Open |
| `--tokenizer-release` | Pinned tokenizer hash and byte policy | Team 2 release | Open |
| `--tokenizer` | Tokenizer file | Team 2 release | Open |
| `--byte-table` | Byte table, or the final dictionary folder (#1510) | Team 2 / KE2 release | Open |
| `--train-data` | Training JSONL | Data teams | Open; see the gap below |
| `--heldout-data` | Held-out text scored at each evaluation | Data A | Open |
| `--heldout-sources` | Per-document source and slice sidecar | Data A | Open |
| `--heldout-sha256` | Official held-out hash file | Data A | Open |
| `--heldout-report` | Data-owner provenance JSON | Data A | Open |
| `--eval-batch-tokens` | Tokens per held-out scoring batch (no default, #1535) | Team 5 | Open |
| `--seed` | Reproducibility seed | Team 5 lead | Open |

Optional on main: `--lr`, `--logger-factory`, `--expert-load-every`, `--consolidate-step-checks` / `--no-consolidate-step-checks`.

## Gaps between the trainer and the launcher's allowlist

These trainer options exist on main or in open PRs, but `mainrun.sbatch` on main refuses them:

| Option | Where | Why the main run may need it |
|---|---|---|
| `--mixture-config`, `--leak-check`, `--duplicate-rows` | trainer on main | Team 6's mixture loader instead of one JSONL; #1866 (open) allows them and makes `--train-data` optional |
| `--exposure-budget`, `--paid-launch` | trainer on main (V5-PK-004) | A paid run refuses to start without an exposure budget |
| `--heldout-shards` | #2093 (open) | Scores the held-out set as the dictionary encoder's shards when the vocabulary is above 131,072 (#2047) |
| `model.moe.dispatch: per_expert` | config value, #2105 (open) | Not an option: it would sit in the config the run uses |

## Next steps

1. Collect each value with its owner and record it here, linked to the decision.
2. List which gap options the main run needs, and ask Team 7 to add them to the allowlist (with #1866).
3. Check every value against the trainer on main (each path exists, its hash matches, the config passes `validate`).
4. Commit the reviewed `mainrun.args` for the Team 5 lead's review, and record the D1 answer on Team 7's checklist.

Open decisions that block final values: model size and context length (config v1), which trainer the main run uses (week2 or the production trainer),
and the node paths (D6, TSAI).
