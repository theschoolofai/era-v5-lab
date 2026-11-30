# SFT decontamination rerun with fingerprints v3: scope decision (v1, 30 Nov 2026)

Team 10 (Post-training) lead decision on Team 9's question in `#1017` (`teams/09-evaluation/results/g10_sft_v3_delta.md` §3, "the 34-set rerun scope"). Public text names teams only.

## Decision

**One pass, 19 sets, with the v3 set exactly as it merges in `#909`.** At this decision #909 is approved by TSAI, not yet merged, and its README gives `set_sha256` `db85c9a0…` (35 benchmarks). The scope widens Team 9's 29 Nov list in two places:

1. **The 3 low-priority sets join the same pass** instead of a second one. They add about 0.77M rows to 13.3M, and the runner and command are the same.
2. **The 5 Indic sets are added.** Team 9's "no rerun" list was written before v3 gained Indic benchmarks: INCLUDE `ta/ml/te` (`e788e51f`) and IndicSentiment and IndicXParaphrase (`b2033519`). Team 10's Indic SFT sets were never checked against them.

| Group | Sets | Why (from `g10_sft_v3_delta.md` §3 unless noted) |
|---|---|---|
| Math (must) | `sft-math-nemotron-math-v2`, `sft-rl-math-openmathreasoning`, `sft-math-nemotron-proofs`, `sft-math-nemotron-sft-math-v4`, `sft-stem-code-openthoughts3`, `sft-math-openr1-math-raw`, `sft-math-openr1-math` | v2 has no MATH; v2 flagged these only through other benchmarks |
| Code, SWE (should) | `sft-code-swe-zero-openhands`, `sft-code-nemotron-cascade-swe`, `sft-code-nemotron-terminal`, `sft-code-swe-rebench-openhands` | v3 adds HumanEval, MBPP and their `+` variants |
| Code (low priority, same pass) | `sft-code-nemotron-opencode`, `sft-code-nemotron-cuda`, `sft-code-commitpackft` | low v2 exposure (0.09–0.14%); cheap to include |
| Indic (added here) | `sft-indic-aya-dataset`, `sft-indic-aya-collection`, `sft-indic-indic-align-dolly-t`, `sft-indic-indic-align-oasst-t`, `sft-safety-indicguard` | v3 adds INCLUDE (ta, ml, te), IndicSentiment and IndicXParaphrase. `indic-align-dolly-t` is also Team 9's clean-sheet control (0 flags on v2) |

The other sets in `sft/decontam_report.md` stay on v2. The v3 section of the report lists them as "not rerun on v3" with the benchmarks v2 cannot see (`blind_list_patch.md` in `#1017`).

## `sft-code-opencodereasoning-2`: its 69,690 held rows

The rows are held because the `open-r1/codeforces` revision was not established. Team 9 has established it: `fbe3f6e903ee854eec2e69e9d96d0306cde59baf`, `test` split.

Team 9's access list allows the Codeforces test read only for **Team 10's OCR-2 pack job, run by TSAI** (`jobs/2026-11-17-ocr2-pack-v1-p1536.md`, `#565`). The held rows are therefore released through an amendment to that TSAI job, not in Team 10's local pass. That job also rebuilds the set's coverage columns (`0* / 40* / 9113*`) in a clean pass instead of patching them.

## How it runs

- **Who:** Team 10 runs the 19-set pass on its own machine, on the same inputs as the v2 run in `sft/decontam_report.md` (same rows and `doc_id`s), so the v2 and v3 removals can be compared row for row. Only ids and counts are committed.
- **When:** after `#909` merges, so v3 is on `main`. The pass does not wait for Team 1's F2 pin. That pin governs F2 acceptance of pre-training data, while this pass is a stricter check on Team 10's SFT sets.
- **Command:** `g10_sft_v3_delta.md` §4, per set:
  ```bash
  python teams/10-post-training/sft/decontam_run.py --set <set> --input <source> \
    --fingerprints teams/09-evaluation/fingerprints/v3
  python teams/10-post-training/sft/decontam_report.py --records <records-dir> --expect-sha <v3 set_sha256 as merged>
  ```
  `--expect-sha` takes the `set_sha256` at #909's merge commit. Without it the report refuses the run, because it defaults to v2's `2826a3b8…`.
- **Output:** a v3 section in `sft/decontam_report.md` with the set sha, the rows removed per set and per benchmark, and the not-rerun list. Removed rows leave the SFT mix, and `sft/sft_mix_proposal.md` shares are recomputed from what is left.
- **Check:** every rerun set reports 0 v3 hits after removal. As Team 9 expects, `sft-indic-indic-align-dolly-t` is reported either way, with whatever it finds.

## What this does not decide

- Whether a removed row can come back: no, benchmark data never trains.
- Team 1's F2 pin move: that is Team 1's decision, after `v3_harm_test.md`.
- The SFT mix shares: TSAI decides them from the recomputed counts.
