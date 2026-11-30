Sourav Dhar · GitHub @sourav-dhar · Team 12 rotation, for Team 5

# harness_loop.patch

**Base commit: `1712677c401dbc0f0700a33c95fc368abb72626b`** (upstream main, "data-b: Lab 5 task 3 + lead 6: romanised cap and code-mix labels on the 18 Indic shards (#1041)", 30 Nov 2026).

The patch is a personal research artifact. It is **not part of the harness**: nothing under `harness/`, `configs/` or `tests/` is changed by the pull request that carries this folder, `config_v1.yaml` and `data.seq_len` are untouched, and the Team 5 lead has ruled that the block on main stays one stream and that this work is not taken into the trainer. The patch stays here as text so that anyone can reproduce the numbers in `README.md`.

## What it changes (4 files, 312 insertions, 10 deletions)

| file | change |
|---|---|
| `harness/week2/model.py` | `unit_rms`, `depth_mix` (attention over depth), `MessageGate`, `LoopStats`; `GQA.forward(kv=...)` for separate K and V inputs; `Block.forward_ar` and `Block.forward_scaled`; `LanguageModel` builds the attention-residual queries and loop gates only when a switch is on; per-pass expert-load telemetry |
| `harness/week2/config.py` | two new keys in the lead-model allow-list, `model.attn_res_block` and `model.layer_loop`, and their validation (the exact messages are tested) |
| `harness/week2/evaluation.py` | `exit_nll_by_pass`: held-out loss if the model stops after pass k (an eval-mode probe) |
| `harness/train_week2.py` | starts and logs the loop telemetry and the early-exit probe |

With both keys absent the model, the trainer output and the checkpoint keys are identical to the base commit (checked bit for bit, live: `tests/looped_switches_off_check.py`).

## Apply it (in a scratch copy, never in the repository)

```
LOOPED=$(pwd)/teams/05-architecture/lab5/looped              # from the root of a checkout of this branch
mkdir /tmp/looped-scratch && git archive 1712677c401dbc0f0700a33c95fc368abb72626b teams | tar -x -C /tmp/looped-scratch
cd /tmp/looped-scratch
git apply --check "$LOOPED/harness_loop.patch" && git apply "$LOOPED/harness_loop.patch"
mkdir -p teams/05-architecture/configs/arms/looped && cp "$LOOPED"/arms/*.yaml teams/05-architecture/configs/arms/looped/
```

`bash teams/05-architecture/lab5/looped/run_checks.sh` does all of this in a temporary folder and then runs the 30 checks (`--planted` adds the 29 planted bugs). It needs `git`, and a Python with torch, numpy, pyyaml and pytest.

The arm files are in `arms/` and not in `configs/arms/` on purpose, so that nothing lands next to config v1. The loader only resolves arms inside `configs/arms/` (`config.py`: "Arm inheritance must stay inside the lead G5 configs/arms tree"), and each arm says `inherit: ../dryrun2.yaml`, so they resolve after the copy into `configs/arms/looped/` shown above.

## History

The patch was first made against `5efdecae`. The four harness files are identical at `5efdecae` and `1712677c` (`git diff 5efdecae 1712677c -- teams/05-architecture/harness` is empty), so the same patch applies at both; it was regenerated at `1712677c` and `git apply --check` passes on a plain `git archive` of that commit.

## Files that are not the patch

| file | what it is |
|---|---|
| `arms/*.yaml` | the four arm files (AR, IM, IL, SM); R is `dryrun2.yaml` itself |
| `tests/looped_*_check.py` | the 30 checks, named so that `pytest teams/05-architecture` does not collect them |
| `run_checks.sh`, `planted_bugs.py`, `planted_bugs_results.txt` | the runner, the 29 planted bugs and the recorded result |
| `screen/mps_patch.diff` | a local patch used only to run the early screen on a Mac GPU, not proposed |

## Design choices

**The reference forward.** `tests/looped_arms_check.py` holds an independent forward, written as a literal transcription of llama.cpp's `inkling2-loop.cpp:76-123` and `inkling2.cpp:298-442` (and SMELT eqs. 8 and 9 for SM) with explicit lists and loops, that does not call the model's own mix or gate code. With the gates opened (queries and gate matrices set to random values), the patched model's logits match it to rtol 1e-5, atol 1e-6 for AR, IM, IL, SM, also with a KAS head. This is a transcription checked against a small model; it was not run against the llama.cpp binary on the Team 5 shapes, and Inkling's own layer internals (relative-position bias, sinks, short convolutions, softcapped experts) are not ported: Team 5 keeps GQA, RoPE and SwiGLU MoE.

**The gate-init choice.** The release post says the gate "initially blocks the entire message, which makes each loop start the same as in a non-looping model, and increases the gain on the message over time". The official transformers 5.24.1 init (`models/inkling2_loop`, see Sources in `README.md`) does not do that: `_init_weights` does not special-case the gate, so its three linear layers get the generic normal(0, 0.02) and a randomly initialised model does not start closed (that init is for random-weight tests). I followed the post: the gain and forget matrices start at 0 and the down projection keeps `nn.Linear`'s default, so the gate outputs its input exactly and every pass starts as the non-looping AR model (checked: logits and loss of a fresh IM equal AR's bit for bit). Consequence, and a lab rule 6 item: at init the 32 `down.weight` and message-query tensors (4 looped layers x 4 inputs x 2) have an exactly zero gradient; after one Muon step none of any arm has a zero or missing gradient (`test_gradient_coverage_at_init_and_after_one_step`). I could not determine from the sources how Thinking Machines trained the gate, when looping is switched on, or how the variable-loop model samples pass counts.

**Optimizer.** New 1D parameters (queries, norms) go to AdamW and 2D matrices (gate down, gain, forget) to Muon by tensor shape, with no weight decay on the Muon group; message queries are four 1D vectors per looped layer because Muon refuses parameters above 2D. The router bias is counted over all passes and updated once per step.

## How it was checked

**Checks, planted bugs and run_checks.** `bash teams/05-architecture/lab5/looped/run_checks.sh` builds a scratch copy of the base commit with `git archive`, applies the patch, copies the arms and the checks in and runs them: **30 passed, 50 subtests passed in 7.6 s (CPU, torch 2.15.0 on macOS, `-p no:cacheprovider`), nothing skipped**. The switches-off check is live, as in #1084: the base commit's harness and the patched harness each run the same script in a fresh interpreter (four small models: state_dict signature, initial-weight, logits and per-gradient hashes, loss as float hex; and four Muon trainer steps) and the outputs must be identical, so it is bit for bit on any machine and has no stored hashes; one switch turned on must change the result (it does), and old checkpoint keys must load with `strict=True`. The other checks cover the config allow-list and the exact validation messages, parameter counts, routing by shape (1D to AdamW, 2D to Muon, nothing above 2D), layer applications per arm, closed gates equal AR, one pass equals the base, SM equals an unrolled deeper R, causality, fp32 gates under autocast, router bias counted per pass and updated once, pooled expert load, packed rows not leaking across documents, and Team 7's strict resume (kill and resume bit equal, a commit after step 1, an IM checkpoint refused by R and back). `run_checks.sh --planted` plants one bug at a time in a throwaway copy and records whether a check fails (it rewrites `planted_bugs_results.txt` in this folder when it finishes): **29 of 29 caught, and the unmodified copy passes before the first bug and again after the last restore** (`planted_bugs_results.txt`: the classic loop that restarts from the previous pass, a bank that includes the prelude, the coda reading pass 0, forget left at its init, a dead gate, the gate after the norm, un-normalised blocks, softmax over channels, a block boundary off by one, a missing fp32 cast, segments dropped in later passes or in the coda, the router bias updated once per pass, the loop switched on with the aux loss, a one-block core accepted, and others). Not planted: a pure rescaling of a depth-mix output, because the norms that follow every mix remove the scale.

**Full suite.** `pytest teams/05-architecture` on this branch, with nothing patched: 485 tests collected, the same count as the base commit; 473 passed, 12 skipped, 88 subtests passed, 0 failed, the same as `1712677c` without this folder. The four router tests that were red on main after #919 and #892 are the ones #1084 fixed; #1084 merged before the base commit, so none fails at it. No test of this folder is collected: the checks are named `looped_*_check.py`.
