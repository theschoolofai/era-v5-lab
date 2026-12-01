# How a fingerprint set hides a leak: the v2 → v3 delta, measured

Team 09, **design task 5 (leaks) and task 1 (F2 refresh)** — `tanmays369`, 29 Nov 2026. Owner per Rahul's list of
28 Nov 07:03.

Design task 5 asks one question: *"say how a new unit list could hide a leak."* This answers it with a measurement
rather than an argument, on a real consumer of the set.

> **Superseded in part, 1 Dec.** This note proposes a rerun scope. **#1148** carries the later, narrower measurement
> on 600 real rows, and `results/math_asy_negative.md` there records that dropping MATH's `[asy]` blocks does not
> change the flags. **TSAI's #1151 ruling also says the v3 pin is not the pin for the final 19-set rerun**, so the
> scope below is history rather than the current plan. Kept for the mechanism, which has not changed.

**The case.** Team 10's SFT decontamination is complete and enforced, but it ran against **fingerprints v2**. v2 has
20 benchmarks; **v3 has 32**. Twelve benchmarks exist in one and not the other, so a set cleaned with v2 was never
checked against them — and the tool prints `by benchmark {}` for both "clean" and "never looked". This document
measures what that costs and scopes the rerun.

**Scope note, so ownership is clear:** design 10 (Team 10 prompt sets and F2 check) is **Mahesh's**, not mine. This
document does not claim it. It is the evidence design 5 owes, applied to the data design 10 is about.

**Short answer:** the gap is real and measured — **not** hypothetical. It is concentrated in math, and v2 was blind to it
by construction.

---

## 1. The gap, measured rather than argued

400 real rows — 200 from `openai/gsm8k` (main/train) and 200 from `EleutherAI/hendrycks_math` (algebra/train) — run
through the same checker at the same settings, once per set.

| | v2 (`2826a3b8…`) | v3 (`3f14c40a…`) |
|---|---:|---:|
| Documents flagged | **5 (1.25 %)** | **31 (7.75 %)** |
| By benchmark | `gsm8k` 1, `mmlu` 4 | `math` **26**, `mmlu_pro` 3, `gsm8k` 1, `mmlu` 4 |
| Documents only v3 flags | — | **26** |
| Documents only v2 flags | — | **0** (v3 is a strict superset) |

**v2 cannot find a MATH copy, because `math` is not in v2 at all.** 26 of the 31 v3 flags are MATH, and several are
not borderline:

| Document | MATH item | Coverage | Runs shared |
|---|---|---:|---:|
| `math:118` | `math:test:958` | **0.512** | 107 |
| `math:191` and `math:74` | `math:test:538`, `math:test:909` | **0.626** | 233 |
| `math:51` | `math:test:958` | 0.502 | 105 |
| `math:79` | `math:test:969` | 0.247 | 24 |

A 0.626 coverage at 233 shared 13-word runs is not shared phrasing. That is the same problem text.

**Method and reproduction** (Apple M1 Pro, Python 3.12.9, 29 Nov, ~15 s per set):

```bash
# fetch the two parquets from the datasets-server, write doc_id+text JSONL, then:
python teams/09-evaluation/decontam/decontam_check.py realmath.jsonl \
  --id-field doc_id --fingerprints teams/09-evaluation/fingerprints/v2   # 5 flagged, 1.25%
python teams/09-evaluation/decontam/decontam_check.py realmath.jsonl \
  --id-field doc_id --fingerprints teams/09-evaluation/fingerprints/v3   # 31 flagged, 7.75%
```

**Caveat, stated plainly:** 400 rows is a sample of two public sets, chosen because they are the closest available proxy
for the math SFT sets in Team 10's mix. It is **not** a measurement of those sets. It establishes that the mechanism
exists and that it fires at a high rate on real math data — not the exact count for any Team 10 set.

---

## 2. What v2 already caught in Team 10's actual mix

From `teams/10-post-training/sft/decontam_report.md` (34 sets, 18,376,709 rows in, **464,365 removed, 2.53 %**), the
documents flagged per benchmark, summed over all 34 sets:

| Benchmark | Documents flagged | In v3? |
|---|---:|---|
| `codeforces` | 197,131 | yes (also v2) |
| `livecodebench` | 165,940 | yes (also v2) |
| `hle` | 76,411 | yes (also v2) |
| `swe_bench_live` | 54,818 | yes (also v2) |
| `aime_2024` / `aime_2025` | 31,323 / 26,737 | yes (also v2) |
| `swe_bench_verified` | 12,912 | yes (also v2) |
| `mmlu` | 7,407 | yes (also v2) |
| `swe_bench_pro` | 3,077 | yes (also v2) |
| `gpqa_diamond` | 1,881 | yes (also v2) |
| `bfcl_v3` | 1,052 | yes (also v2) |
| `heldout_g5_v1` | 695 | yes (also v2) |
| `milu` | 645 | yes (also v2) |
| `gsm8k` | 241 | yes (also v2) |
| everything else | <150 each | yes (also v2) |

**So v2 was not idle.** It removed 45.47 % of `sft-code-codeforces-cots` (20,796 of 45,734) and 112,753 documents from
`sft-code-opencodereasoning`. The Codeforces leak into SFT is handled.

**What v2 could not do is check any of these 12, because they do not exist in v2:**

`math`, `humaneval`, `humanevalplus`, `mbpp`, `mbppplus`, `arc_challenge`, `arc_easy`, `belebele`, `mmlu_pro`, `musr`,
`truthfulqa`, `bbh`

---

## 3. Which of the 34 sets need a v3 rerun, and why

Ranked by how much of the set is in a domain v2 is blind to. "Math/code/reasoning share" is a reading of each set's
name and source, **not** a measured property — the point is the ordering, and the top of the list is unambiguous.

### Must rerun — 7 sets, 12.2 M rows

| Set | Rows | Why v2 is blind here |
|---|---:|---|
| `sft-math-nemotron-math-v2` | 7,079,896 | a MATH set; v2 has no MATH. v2 already flagged 60,665 here by proxy (`hle`, `aime`), which is the signal that the domain is contaminated |
| `sft-rl-math-openmathreasoning` | 3,200,855 | same. 65,402 flagged by proxy |
| `sft-math-nemotron-proofs` | 920,831 | proof text; MATH items include solutions, and only v3 has MATH |
| `sft-math-nemotron-sft-math-v4` | 542,117 | the set at the centre of the 8,526-row overlap question; MATH coverage decides it |
| `sft-stem-code-openthoughts3` | 450,599 | STEM+coding; v2 flagged 213 `aime_2024`, 2,335 `hle`, 24 `gpqa` — a math-heavy set being caught only by proxy |
| `sft-math-openr1-math-raw` | 321,100 | the name says it; v2 flagged 2,494 by proxy |
| `sft-math-openr1-math` | 224,882 | same, 1,803 by proxy |

### Should rerun — 4 sets, 1.1 M rows

| Set | Rows | Why |
|---|---:|---|
| `sft-code-swe-zero-openhands` | 317,039 | v2 caught 22,167 through `swe_bench_live`/`swe_bench_verified`; v3 adds `humaneval`, `mbpp` and their `+` variants, which are function-level and would hit test-writing data |
| `sft-code-nemotron-cascade-swe` | 210,582 | same, 18,248 caught on v2 |
| `sft-code-nemotron-terminal` | 31,928 | same, 9,901 caught (31.01 %) |
| `sft-code-swe-rebench-openhands` | 27,516 | same, 4,864 caught |

### Low priority — 3 sets

`sft-code-nemotron-opencode` (67,086), `sft-code-nemotron-cuda` (2,273), `sft-code-commitpackft` (702,062). Real code,
but commit messages and CUDA kernels, not benchmark solutions. v2 flagged 0.14 %, 0.09 % and 0.14 % — low exposure.

### No rerun needed — the rest

`aya_dataset`, `aya_collection`, `indic-align-dolly-t`, `indic-align-oasst-t`, `dolly-15k`, `oasst2`, `xlam-60k`, the
three `science-*` sets, `nemotron-if-v1/v2`, the two `agentic-*` sets, `bespoke-stratos-17k`. Either the domain has no
overlap with the 12 v3-only benchmarks, or v2's rate was so low (<0.1 %) that the missing sets cannot plausibly move it.

**`sft-indic-indic-align-dolly-t` is the counter-example worth naming**: 10,541 rows, **exactly 0 flags on v2**, the
only set with a clean sheet. It is translated Indic instructions with no math or code content, so I expect v3 to leave
it at 0 — and that expectation is exactly why it should be in the rerun, since it is the one set where "v2 found
nothing" could mean "v2 could not look".

---

## 4. The exact command

Team 10 already has the runner. Nothing new is needed:

```bash
python teams/10-post-training/sft/decontam_run.py \
  --set <set-name> --input <source.parquet> \
  --fingerprints teams/09-evaluation/fingerprints/v3
python teams/10-post-training/sft/decontam_report.py \
  --records <records-dir> --expect-sha 3f14c40a1505b1337a49bf4b4abe1e68ea4054bc43896f920931b6ce57e8da4b
```

`decontam_report.py` defaults `expect_sha` to `PINNED_SET_SHA256` (v2, `2826a3b8…`). Passing `--expect-sha` with the
v3 value is the one change required; if it is omitted the report refuses the run, which is the guard working.

### Two things to settle before the rerun

1. **`sft-code-opencodereasoning-2` has 69,690 rows held** because "the `open-r1/codeforces` revision is not
   established". It is: **`fbe3f6e903ee854eec2e69e9d96d0306cde59baf`**, split `test`. Release those rows into the same
   pass rather than scanning the set twice.
2. **That set's coverage columns are marked `0* / 40* / 9113*`** — the asterisk says its coverage was not computed the
   same way as the other rows. If it is rerun, it needs a clean pass rather than a patch.

---

## 5. What this means for design task 5

The rule the task asks for, stated once: **a leak is invisible whenever the benchmark has no set.** It is not that the
old set was wrong or that the run was careless — it is that absence of evidence is printed the same way as evidence of
absence. The defence is three things, and only the third is new:

1. **Name the set and its `set_sha256` in every report** — Team 10 already does.
2. **Refuse a set that does not match the pin** — `decontam_report.py` already does.
3. **Record what the set could not have found.** That is the missing piece: every decontamination report should carry
   the list of benchmarks its set does *not* contain, so a reader can see the blind spot instead of inferring it from a
   zero. v2's blind list is the 12 names in §2.

That is a one-line addition to a report template and it costs nothing.

## 6. What this does not claim

- **No count is predicted for any Team 10 set.** The 7.75 % is two public sets, not their mix.
- **This does not say v2 was wrong.** v2 removed 464,365 documents and caught the Codeforces leak at 45 %. It did what
  it could see.
- **A rerun removes more rows, and that has a cost.** The removed rows are unavailable for SFT, so the mix shares in
  `sft_mix_proposal.md` would shift. That trade is Team 10's to make, and this note only says what triggers it.
- **Two different `mmlu_pro` numbers appear in this work and they are about different samples.** Be explicit about
  which is meant:
  - **3 documents** in the **400-row public sample** of §1 (200 GSM8K + 200 hendrycks_math). New in v3, and **not**
    explained by MATH — a separate small delta I have not characterised.
  - **24 rows** in **Team 1's `rl-math-omr-aops-v1` pool**, part of the 608 v3 hits they removed (584 MATH + 24
    MMLU-Pro). That is their pool, measured by their `v3_check.py`, not this sample.
