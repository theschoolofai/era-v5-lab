# How a fingerprint set hides a leak, and what it looks like when it does

Team 09, **design task 5 (leaks)** — `tanmays369`, written 28 Nov 2026, updated **29 Nov 2026** against v3.
Repo state: written against `main`; **v3 merged on 1 Dec** in #909 (`b9419514`) and is the current set, `set_sha256 db85c9a0`. The "proposed, not adopted" wording below is kept where it records what was true on 29 Nov.

> **This document changed shape between 28 and 29 Nov.** The 28 Nov version was a coverage audit that found
> **19 of 20 reported benchmarks had no fingerprint**. That gap is **closed by v3**, which merged on 1 Dec in #909: every
> benchmark in `known_failures.md` is either fingerprinted (`active`) or recorded as `skip` with a reason. So this
> document is no longer a list of what is missing — it is the **mechanism** write-up, which is what design task 5
> actually asks for: *"say how a new unit list could hide a leak."*
>
> The 28 Nov audit is kept in §4 as the worked example, because it is the cleanest case anyone in the lab has of
> the failure mode: a real, 61 %-of-items blind spot that no report would have shown.

## 1. The mechanism, stated once

**A leak is invisible whenever the benchmark has no set.**

The checker prints `by benchmark {}` for two entirely different situations: a document set that is clean, and a
document set that was never checked against that benchmark. A reader looking at `flagged 0` cannot tell which one
they are looking at. That is not a bug in the tool — there is nothing to report if there is no set — but it means a
decontamination report is only as honest as its statement of what its set could and could not see.

**Three defences, and the lab has two of them:**

| Defence | Who does it | Status |
|---|---|---|
| 1. Name the set and its `set_sha256` in every report | Team 10 (`sft/decontam_report.md`), Team 1 (`spec_v1/f2_rule.py`) | ✅ done |
| 2. Refuse a set that does not match the pin, so nothing switches silently | `decontam_report.py` (`expect_sha`), `f2_rule.py` (`SET_SHA256`), `fpset.DEFAULT_VERSION` | ✅ done |
| 3. **Record what the set could not have found** | — | ❌ **nobody** |

Defence 3 is one line in a report template. Every decontamination report should carry the list of benchmarks its
set does **not** contain, so the blind spot is in the report rather than inferred from a zero. v2's blind list is:

`math, humaneval, humanevalplus, mbpp, mbppplus, arc_challenge, arc_easy, belebele, mmlu_pro, musr, truthfulqa, bbh`

## 2. What the omission actually costs — measured, 29 Nov

Not argued. Same checker, same settings, same 400 real rows (200 `openai/gsm8k` main/train, 200
`EleutherAI/hendrycks_math` algebra/train), run once per set:

| | v2 (`2826a3b8…`) | v3 (`3f14c40a…`, 32 sets) |
|---|---:|---:|
| Flagged | **5 (1.25 %)** | **31 (7.75 %)** |
| By benchmark | `gsm8k` 1, `mmlu` 4 | `math` **26**, `mmlu_pro` 3, `gsm8k` 1, `mmlu` 4 |

*This section was measured on 29 Nov against the 32-set `3f14c40a`. v3 shipped as **35 sets, `db85c9a0`**, so the
counts here are a lower bound: the three sets added later can only find more, not fewer. The 29 Nov figures are kept
as measured rather than recomputed.*

*Sample: the 400 rows of §2 — 200 `openai/gsm8k` (main/train) and 200 `EleutherAI/hendrycks_math` (algebra/train).
The 3 `mmlu_pro` hits here are in **that sample**, on those 400 rows.*

**26 documents only v3 flags. 0 only v2** — v3 is a strict superset. Several are not borderline:

| Document | MATH item | Coverage | Shared runs |
|---|---|---:|---:|
| `math:191`, `math:74` | `math:test:538`, `math:test:909` | **0.626** | 233 |
| `math:118` | `math:test:958` | 0.512 | 107 |
| `math:51` | `math:test:958` | 0.502 | 105 |

0.626 coverage at 233 shared 13-word runs is the same problem text. **v2 could not find any of it, because `math`
is not in v2.** That is the mechanism with a number attached.

Full scoping of the Team 10 rerun is in [`g10_sft_v3_delta.md`](g10_sft_v3_delta.md).

## 3. Background: what F2 contained on 28 Nov (verified)

`fingerprints/v2/MANIFEST.json`, `set_sha256 2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a`,
normaliser `g9-v2`, **20 sets**:

```
aime_2024 (30)      aime_2025 (30)        bfcl_v3 (4,441)      codeforces (468)
flores200 (22,099)  gaia (466)            gpqa_diamond (546)   gsm8k (1,319)
heldout_g5_v1 (1,059)  hle (2,500)        in22_conv (1,503)    in22_gen (1,024)
livecodebench (1,055)  longbench_v2 (503) milu (79,608)        mmlu (14,042)
swe_bench_live (1,272) swe_bench_pro (731) swe_bench_verified (500) terminal_bench_2 (89)
```

## 4. The worked example: the 28 Nov coverage audit

### 4.1 Tier A and Tier B (`eval_schedule.md` lines 42–44)

| Tier | Task | Items | In F2? |
|---|---|---:|---|
| A | `mmlu` 0-shot, first 10 per subject | 570 | ✅ `mmlu` |
| A | `milu_Hindi`, `milu_Telugu`, `milu_Tamil`, `milu_Bengali` 5-shot | 400 | ✅ `milu` |
| B | `arc_challenge` 0-shot, first 500 | 500 | ❌ **no** |
| B | `hellaswag` 0-shot, first 400 | 400 | ❌ **no** |
| B | `leaderboard_mmlu_pro` 5-shot, 300 spec items | 300 | ❌ **no** (`mmlu` ≠ `mmlu_pro`) |
| B | `belebele_hin/tel/tam` 5-shot, 100 each | 300 | ❌ **no** |

**So 1,500 of the 2,470 items in Tiers A+B (61%) have no fingerprint.** Tier B carries the label
"diagnostic, not cleared for contamination" — that label is honest, but Lab 5 promotes Tier B items into the
mini-benchmark and the peer table, where a contaminated score would be read as a real result.

### 4.2 The Lab 5 mini-benchmark (design task 1) and peer table (design task 7)

| Requested component | Benchmarks it implies | Fingerprinted? |
|---|---|---|
| small code set | HumanEval, MBPP, a live code set | ❌ HumanEval, MBPP missing (`livecodebench` is covered) |
| small arithmetic set | GSM8K / MATH | ⚠️ `gsm8k` covered; `math` (MATH500) **missing** |
| Indic items | MILU / IN22 / Belebele | ⚠️ `milu`, `in22_*` covered; **`belebele` missing** |
| peer: knowledge/reasoning | MMLU, MMLU-Pro, BBH, GPQA | ⚠️ `mmlu`, `gpqa_diamond` covered; **`mmlu_pro`, `bbh` missing** |
| peer: long context | RULER-style | ❌ **missing** |
| peer: tool calling | BFCL / τ-bench | ⚠️ `bfcl_v3` covered; **`tau2_bench` missing** |
| peer: Indic | MILU, IndicGenBench, IN22, Belebele | ⚠️ **`indicgenbench`, `belebele` missing** |
| peer: safety/refusal | a safety set | ❌ **missing** (WildGuardMix is excluded, not fingerprinted) |

### 4.3 The 19 missing

`aider_polyglot`, `arc_challenge`, `arc_easy`, `bbh`, `belebele`, `browsecomp`, `hellaswag`, `humaneval`,
`humaneval_plus`, `indicgenbench`, `mbpp`, `mbpp_plus`, `musr`, `osworld`, `ruler`, `tau2_bench`,
`truthfulqa`, `webarena`, `workarena`.

## 5. What the refresh proposed (28 Nov plan, merged 1 Dec)

Priority is (a) how much it is scored, (b) how public the items are, (c) how easy the reader is.

| Priority | Set | Why | Effort |
|---|---|---|---|
| **P0** | `arc_challenge`, `hellaswag` | scored on every 10th commit; easy HF readers | low |
| **P0** | `leaderboard_mmlu_pro` | scored on every 10th commit | low |
| **P0** | `humaneval`, `mbpp` (+`_plus`) | the mini-benchmark's code set; the classic leak target | low |
| **P1** | `belebele` | in Tier B *and* the peer table | low |
| **P1** | `math` (MATH500) | peer table + arithmetic set | low |
| **P1** | `bbh` | peer table, 23 subtasks | medium |
| **P2** | `ruler` | long-context claim; has generated variants | medium |
| **P2** | `indicgenbench` | Indic peer comparison | medium |
| **P2** | `truthfulqa`, `musr` | reported historically | low |
| **P3** | `aider_polyglot`, `tau2_bench`, `webarena`, `workarena`, `browsecomp`, `osworld` | licence unclear or agentic harnesses; the brief allows them as labelled diagnostics | high |

**Why not all of them now:** six of the P3 sets have unclear licences (already marked ⚠️ in `benchmarks_v1.md`)
and the agentic ones need a harness-specific item extractor. Adding them badly is worse than labelling them.

## 6. The three sub-mechanisms, with numbers

This is the part of the task that is an argument, not a table.

The fingerprint works by cutting text into runs of *words* and hashing them. Two properties follow, and both are
exploitable by a new unit list:

**6.1 A different segmentation breaks the match.** `decontam/README.md` documents three run lengths: 13 words
for prose, 20 tokens for code, and the whole text for anything 8–12 words. If a new benchmark tokenises
differently — a new Indic language, a code set in a language the registry has no `code` template for, or a
multiple-choice set whose options are stored separately — the item is cut differently from the training text and
**the hash never matches**. The leak is invisible, and the check reports 0 flagged, which reads as "clean"
rather than "not checked".

*Concrete case already in the set:* MILU recall on a question-without-options copy is **77.5%** (recorded in
`decontam/README.md`), and BFCL v3 has **728 of 4,441 items (16%) with no fingerprint at all** because they are
under 8 words. A new set built the same way would inherit the same blind spot.

**6.2 A new normaliser silently changes every hash.** `set_sha256` pins the *files*, not the *behaviour*. The
`g9-v2` change (dropping ZWJ/ZWNJ from the match key) altered recall materially: on the same items, removing a
ZWJ went from 1,110 misses under `spec-v1` to 73 under `g9-v2`, but replacing a ZWNJ with a space went from 963
misses to 842 — i.e. **the fix moved the blind spot rather than removing it**. A further "improvement" to the
unit list would move it somewhere new, and nothing in the report would show which class of copy is now missed.

**6.3 The structural risk: coverage is asserted, not measured.** Right now the check prints
`flagged 0 (0.00%) by benchmark {}` — an empty dict when nothing matches. On a shard from a language with no
fingerprinted benchmark, that line is identical to a genuinely clean shard. **A leak cannot be distinguished from
a gap.**

### 6.4 Recommendation (one line each)

1. **Report coverage, not just hits.** Every scan should print which benchmarks were *in scope* for that text's
   language/script, so `by benchmark {}` cannot be mistaken for "checked everything".
2. **Pin a recall probe per set.** On every rebuild, plant N known items from each benchmark into clean text and
   assert the expected recall, the way the build already does for FLORES/MILU. A set whose recall drops below its
   recorded floor should fail the build, not ship.
3. **Record the miss classes in the manifest.** The `contamination-resistant` flag the brief asks for (design
   task 8) should come from this: paraphrase, translation, ZWNJ→space, <8-word items, and any set with no
   fingerprint.

## 7. Status

Everything this document planned is **written and merged in #909**.

| Item | Status | Evidence |
|---|---|---|
| The coverage audit (the worked example in §4) | ✅ done | became the 12-item `known_failures.md` list |
| F2 refresh, all 12 sets | ✅ **merged in #909, 1 Dec** | v3: **35 sets**, `set_sha256 db85c9a0`, 195,406 items, 12,807,619 item n-grams, 223 MB. The 32-set and `3f14c40a` figures elsewhere in this file are the 29 Nov values, before the last three sets were added |
| The leak mechanism write-up (§1, §6) | ✅ done | this file |
| Measured proof that the mechanism fires (§2) | ✅ done 29 Nov | 1.25 % → 7.75 % on 400 real math rows |
| Scoping the consumer rerun | ✅ done 29 Nov | `g10_sft_v3_delta.md` |
| Defence 3 (record the blind list in every report) | ⬜ **recommended, not adopted** | a one-line addition to a report template; needs the report owners' agreement |

**Still waiting on the lead:** this review is open, and #909 is open. The 28 Nov version asked whether the peer table includes RULER and
IndicGenBench; both are resolved — `ruler` and `oneruler` are `skip` (synthetic) and `indicgenbench` is `planned`,
with Flores-IN covered by `flores200`. See `decontam/README.md`.
