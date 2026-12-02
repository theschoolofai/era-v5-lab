# v3 harm test — the check Team 1's own rule requires before the pin can move

Team 09, `tanmays369`, 29 Nov 2026. For Team 1, who own the F2 pin.

## Why this exists

`teams/01-data-a/spec_v1/f2_rule.py` pins the set and refuses any other:

```python
SET = "v2"
SET_SHA256 = "2826a3b883210c653979103c09ce1c79e40fc4f7034b54027f2836482370d22a"
```

Its docstring states the migration rule:

> *"A future set needs its own harm test, then both SET and SET_SHA256 changed here. The v2 migration evidence is
> results/spec_v1/f2/v2_validation.json."*

That is the correct guard, and it means **v3 cannot be adopted until someone runs the equivalent test.** Nobody had
run it. This is that test, as far as it can be run from outside Team 1's workspace, plus a precise statement of what
remains.

## What the v2 test measured, so this can be compared to it

From `results/spec_v1/f2/README.md` (v2, validated 11 Nov):

- **31/31 supported packs PASS**, on **4,162 own-pack gold documents**
- **18/18 Indic packs PASS**, on **2,193 Indic gold documents**
- **One** non-Indic gold document dropped by F2 — in FineWeb-Edu
- The harm allowance is `max(1, floor(gold_count / 100))` per pack — **1 % of the gold set, never less than 1**

The question a harm test answers: *does the new set drop clean, real training documents that the old set kept?*

## What I could not do, stated first

**I could not run Team 1's exact harness.** `run_f2.py` takes deduped Parquet folders, and the `gold/*_gold.csv`
doc_ids are keys in **that** deduped corpus. I checked: the gold ids do not appear in the raw week-2 packs at all
(141 gold ids for `code-python`, 0 matches against 55,143 raw rows). So the gold join needs the deduped output, which
lives in Team 1's workspace and not in the repo.

**So this is not the official v2-equivalent run.** It answers the same question on documents I do have.

## What I did instead

2,000 documents drawn at random (seed `20261129`, 400 per pack) from the raw week-2 packs of five packs spanning the
domains that matter — `code-python`, `code-cpp`, `math-finemath`, `en-fineweb-edu`, `ind-hi-fw2`. Same checker, same
settings, full set each time:

```bash
python teams/09-evaluation/decontam/decontam_check.py clean_sample.jsonl \
  --id-field doc_id --fingerprints teams/09-evaluation/fingerprints/v2   # 3 flagged (0.15 %)
python teams/09-evaluation/decontam/decontam_check.py clean_sample.jsonl \
  --id-field doc_id --fingerprints teams/09-evaluation/fingerprints/v3   # 6 flagged (0.30 %)
```

| | v2 (`2826a3b8…`) | v3 (`3f14c40a…`) |
|---|---:|---:|
| Documents flagged | **3 (0.15 %)** | **6 (0.30 %)** |
| By benchmark | `hle` 1, `milu` 1, `heldout_g5_v1` 1 | the same, **plus `math` 3** |
| Flagged by v2 and not v3 | — | **0** |
| Flagged by v3 and not v2 | **3** | — |

**All three new flags are MATH, all in `math-finemath`, all low coverage:**

| Document | MATH item | Coverage | Runs shared |
|---|---|---:|---:|
| `math-finemath:8cf33644…` | `math:test:3528` | 1.9 % | 2 |
| `math-finemath:d6ba3585…` | `math:test:2835` | 0.4 % | 1 |
| `math-finemath:f3b5a5a6…` | `math:test:3507`, `2677`, `3443` | 7.2 %, 2.3 %, 0.7 % | 7, 7, 1 |

**Verdict against the rule:** the allowance for a 400-document sample is `max(1, floor(0.01 × 400))` = **4**.
Three documents were added, all in one pack. **3 ≤ 4, so this PASSES** — but with one document of margin on this
sample, which is thin and should be said plainly.

**The character of the three matters more than the count.** At 0.4–7.2 % coverage these are shared *runs of words*,
not shared problems — LaTeX scaffolding and common mathematical phrasing. Compare the real catches: Team 1's own
RL math pool had documents at much higher coverage, and the 38-pack baseline found a Miller–Rabin test at 7.8 % that
is idiom rather than leakage. A gate that removes a document at 0.4 % coverage is removing it for `\begin{cases}`.

## What this means for the pin

**It supports adopting v3, with a caveat, and the caveat is Team 1's to weigh:**

1. **v3 is a strict superset of v2's behaviour on these documents** — everything v2 flags, v3 flags. Nothing that was
   clean under v2 becomes safe by moving to v3.
2. **The only added harm is MATH boilerplate in `math-finemath`, 3 documents in 400** — within the 1 % rule, at the
   margin.
3. **The benefit is large and measured elsewhere:** on 400 real math rows v2 flagged 1.25 % and v3 flagged 7.75 %,
   with 26 documents only v3 finds and several at **0.62 coverage** — real problem text (`g10_sft_v3_delta.md`).
   And in production, Team 1's own `rl-math-omr-aops-v1` dropped **608 rows** on v3 that v2 could not see
   (`evidence/rl_math_pool_v1_v3_check.json`).
4. **The trade is: 3 boilerplate documents in 2,000 against 608 real benchmark copies in one pool.** That is not a
   close call, but the decision is Team 1's because the pin is theirs.

## What Team 1 needs to run for the official result

The full v2-equivalent is theirs, and it is mechanical:

```bash
# on the deduped corpus, with the gold sets by doc_id
python -I teams/01-data-a/harmtest/harm_test.py \
  --pack <deduped pack>.parquet \
  --gold teams/01-data-a/gold/<pack_id>_gold.csv \
  --rules teams/01-data-a/spec_v1/f2_rule.py --rule F2 --timeout 300
```

with `SET`/`SET_SHA256` temporarily pointed at v3 and the fingerprints copied in. Then 31/31 and 18/18 should pass
the same way they did for v2, and `results/spec_v1/f2/v3_validation.json` records it.

**I have not changed `SET` or `SET_SHA256`** and I have not touched `run_f2.py`. Changing a pinned set is Team 1's
call, and doing it from here would be exactly the kind of edit that looks helpful and is not.

## Reproduction

Machine: `tanmays369`, Apple M1 Pro 32 GB, macOS 26.6.2, Python 3.12.9, 29 Nov 2026. ~24 s per set on 2,000
documents. The sample is drawn from the raw week-2 packs Aneesha posted (`Cap1-packs`, the 38-pack upload), 400
per pack, seed `20261129`. No document text is in this file: ids, item ids, coverage and offsets only.
