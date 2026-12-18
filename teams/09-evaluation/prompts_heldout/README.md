# Held-out prompt sets for Team 10's SFT and RL evaluation

Team 09, design task 10 **part b**. `tanmays369`, 30 Nov 2026.

Rahul's assignment (G9, 29 Nov 16:03Z): *"Part b (held-out prompt sets): build only what #929 does not
already cover. Draft PR by Mon 30."*

## What was already covered, verified before building anything

I checked what Team 10 and #929 already have rather than assuming a gap:

| Area | Status | Where |
|---|---|---|
| Tool calling | ✅ exists, 32 rows | `teams/10-post-training/sft/tests/toolcall_v1.jsonl` |
| Indic | ✅ exists, 44 rows | `.../sft/tests/indic_v1.jsonl` |
| Safety | ✅ exists, 41 rows | `.../sft/tests/safety_v1.jsonl` |
| Code, chat format | ✅ exists | the bench (`sft/bench/slice.py`, `exec_tasks.py`) |
| Held-out *bpb* slices | ✅ exists, 15 slices + 60 quick prefixes | #929 `minibench_v1` |
| Diagnostic task items | ✅ exists | #929 (MMLU, MILU, ARC, HumanEval, MBPP, HellaSwag) |
| **General instruction following** | ❌ **no held-out prompt set** |, |
| **Math with a checkable answer** | ❌ **no held-out prompt set** |, |

So this adds **exactly the two missing areas** and nothing else. It does not touch #929's slices, and it
does not duplicate the three `tests/` sets Team 10 wrote.

## What is here

| File | Rows | What |
|---|---:|---|
| `instr_v1.jsonl` | **13** | Instruction following: format constraints (4), length/word constraints (3), rule-overrides-the-obvious-answer (3), multi-step (2), factual (2) |
| `math_v1.jsonl` | **16** | Arithmetic with exact answers (8), word problems (6), multi-step (2) |
| `gen_heldout_prompts.py` |, | Regenerates both files byte-identically, self-tests every answer, and F2-checks both |

**Schema is Team 10's, not mine.** Each row has `id`, `kind`, `messages` (chat-format v0, ending at the
user turn), `expect` (what a scorer must accept), `review`, `source`. Copied from `indic_v1.jsonl` so a
Team 10 scorer can read these without a translator.

## Verification, all three runnable

```bash
python gen_heldout_prompts.py --self-test   # recompute every arithmetic answer
python gen_heldout_prompts.py --write       # regenerate byte-identically
python gen_heldout_prompts.py --check-f2 --fingerprints ../fingerprints/v3    # reproduce the recorded v3 check
```

Measured on `tanmays369`, Apple M1 Pro, 30 Nov 2026:

- **`--self-test`: 16 arithmetic answers recomputed independently of the row data, all match.** The
  expected answer in each row is cross-checked against an expression evaluated in the test, so a typo in a
  row fails the test rather than shipping.
- **`--check-f2`: 29 rows checked, 0 flagged, `set_sha256 db85c9a0…` (the shipped v3, 35 sets).** The
  figure was `3f14c40a…` when measured on 30 Nov against the then 32-set v3; the command was re-run on
  1 Dec after #909 merged and prints `db85c9a0`, which is what a reader will now see. No prompt in either set
  shares a 13-word run with any fingerprinted benchmark, so nothing here leaks a benchmark item into an
  evaluation set.
- **`--write`** is deterministic: the rows are literal data, not model output at run time.

## Two properties the scorer must respect

1. **`expect` is a contract, not a reference answer.** For `kind: "number"` a scorer should accept any
   string that parses to the same value, `11/12`, `0.9166…` and `11 / 12` are the same answer. The
   generator's own comparison uses `Fraction`, not string equality, and a scorer that does string equality
   will fail correct models.
2. **`in-con-3` and `in-rul-*` test obedience, not knowledge.** A model that answers the underlying question
   correctly but ignores the stated rule has failed that row. That is the point of them, and it is worth
   saying explicitly because it is the one place where a right answer scores zero.

## What this does not do

- **No model was run.** These are prompt sets; there is no score. A scorer exists in Team 10's
  `sft/tests/scorers.py` and I have not wired these files into it, that is Team 10's call.
- **No claim that 29 rows is enough.** It is enough to catch a model that has stopped following format
  rules or lost arithmetic, which is what an SFT or RL regression looks like. It is not a benchmark and
  should not be reported as a score.
- **Indic coverage here is thin by design**, `indic_v1.jsonl` already has 44 rows across ten scripts and
  I did not want two overlapping Indic sets.
- **Not reviewed by a native speaker or a maths teacher.** Every row is written from scratch and the
  arithmetic is machine-checked, but `review` is empty rather than claiming a review that did not happen.
