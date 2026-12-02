# KE2 plan and results: spelling, new words and rare words (Lab 5, design tasks 00 and 3)

Status: 2 Dec 2026, results in; the dense twin on the same text as the KAS checkpoints added at 11:00 IST.
Owner: Team 4 (`subramanyanaik`). Due: Wed 2 Dec, 07:00 IST.
Data request: [data_request_teams_1_2.md](data_request_teams_1_2.md) (sent 28 Nov), with the answers (G1 #947, #961,
#972; G2 #923, #969, #978, #1013, #1042, #1086) and what we decided together at its end.

## Answer in short

On Team 5's 49M model after 30M tokens (free-GPU screen size):

1. **New units from bytes (T1): negative.** A new unit added from its bytes does not reach the top 10 after 10
   examples in context, on any of the 8 task 4 checkpoints (top-10 at most 0.1%, top-100 at most 0.7% of 857 units).
   The examples do move it up: English names go from a median rank of about 19,000 to 2,000-7,000. Indic names and
   rare words stay in the lower half of the 131,929 ids.
2. **Vocabulary dropout (T1, T2): no gain at this size.** 0%, 5% and 10% are within the spread between the two seeds
   on both tests; 20% is the worst arm on both seeds in spelling (mean 11.6% exact) and in bits per byte (#1200).
3. **Spelling, KAS vs dense (T2): level at this size.** Same text, same command, two seeds each: unseen words
   spelled exactly after a 1M-token fine-tune, KAS base 17.4% (19.4% and 15.4%) vs dense 19.4% (17.2% and 21.6%);
   letters right 52.1% vs 51.7%. The seed spread is larger than the difference.
4. **Bits per byte, KAS vs dense: KAS clearly better.** Same text and seeds: at 30M tokens dense reaches 1.2985 and
   1.2937, KAS base 1.2181 and 1.2484 (dense +0.063 on the mean), although dense has 43M more parameters. Dense is
   behind every KAS arm, 20% dropout included (1.2925 and 1.2737).
5. **32-byte limit (T3):** 9.8% of the 3,000 most common Tamil words can never be one unit; 0.9-2.5% for the other
   languages measured.

The old setup's results (100M tokens, GPT-2 units: 97% of new words in the top 10, spelling 79% vs 32%) do not
appear at 30M tokens on the Lab 5 model. Whether they appear with more training is the open question (section 9).

## Evidence for every number

All paths are under `teams/04-ke2/new-units/`. `python make_results.py results` rebuilds `results/results.md` from
the JSON files below.

| Number | File | Made by | Hashes |
|---|---|---|---|
| T1 top-1/10/100, median ranks, "beats first piece" (8 KAS checkpoints) | `results/task4_ckpts/t1_<arm>-<seed>.json` (+ `.log`) | `kas_new_units.py`, command in `results/notebooks/ke2_task3_tests_kaggle.ipynb` | checkpoints: `sha256` in `results/task4_ckpts/task3_tests_manifest.json` (checked against #1200's dataset `SHA256SUMS`); units `e94f5382…2505`; table `21072027…168a`; tokenizer `e6b93a93…a64b` (in each JSON) |
| T2 spelling, KAS arms | `results/task4_ckpts/t2_<arm>-<seed>.json` (`after.unseen` = [exact, letters]) | `kas_spell_ft.py --tok-dropout <arm's rate>`, same notebook | as above |
| T2 spelling, dense twin | `results/dense200/t2_dense-<seed>.json` | `kas_spell_ft.py`, `results/notebooks/ke2_task3_dense200_kaggle.ipynb` | checkpoints `493a645e…` (1234), `e706c84c…` (1235) in `results/dense200/dense200_manifest.json` |
| Dense bpb 10M/20M/30M | `results/dense200/dense-<seed>/metrics.jsonl` (`val/bpb`), summary in `dense200_manifest.json` | `train_week2.py`, command in `results/dense200/command_dense-<seed>.txt` | text `557d6a1f…`, held-out `21c6e4b2…`, config in `results/dense200/configs/`, model sha in `dense-<seed>/summary.json` |
| KAS bpb 10M/20M/30M | #1200 `teams/04-ke2/results/arch49m/kaggle_seed<seed>/screen.json` | design task 4 | as recorded there |
| 32-byte counts (T3) | `units_lab5_v1.json` → `cap_32_bytes` (`top3000_over_32_bytes` per language), from Team 2's `ke2_words_v1.csv` | `python build_units.py` (prints the counts) | source sha256 `7e603e4b…` recorded in the same file |
| Unit counts per set | `units_lab5_v1.json` (`sets`, `available`) | `python build_units.py` | sha256 printed by the script |

## 1. What we want

Longer units (Team 3, task 000) mean a larger dictionary, more rare units and more units never seen in training.
The model must still:

1. learn a new unit from a few examples in context, with no retraining;
2. spell words it never saw;
3. handle names and code identifiers, in Latin and Indic scripts;
4. keep its loss fair on rare units.

KE2 is built for this: every unit's input row and output score come from its bytes, so a new unit is never a hole.

## 2. Models

All tests use Team 5's 49M-class model from #1098 (`u49m.yaml`: 6 layers, width 384, 8 + 1 experts top-2, KAS v2
input and head, Muon for 2D matrices and AdamW for 1D, fp32 on free GPUs), 3,663 steps = 30M p1536 tokens of Team 3's
public stand-in text, heldout_v1 bits per byte at 10M, 20M and 30M.

| Checkpoint | Trained by | Text sha256 | bpb at 30M (s1234; s1235) | Used for |
|---|---|---|---|---|
| base (vocabulary dropout 5%) | design task 4 (#1200) | `557d6a1f…` (200 MB build) | 1.2181; 1.2484 | T1, T2 |
| drop00 (0%) | design task 4 (#1200) | `557d6a1f…` | 1.2304; 1.2505 | T1, T2 |
| drop10 (10%) | design task 4 (#1200) | `557d6a1f…` | 1.2316; 1.2528 | T1, T2 |
| drop20 (20%) | design task 4 (#1200) | `557d6a1f…` | 1.2925; 1.2737 | T1, T2 |
| **dense twin** (`u49m_screen_dense.yaml`, seeds 1234 and 1235) | **us** (one Kaggle session, two GPUs) | `557d6a1f…` | **1.2985; 1.2937** | T2 (dense side), bpb |
| A0d, first dense twin (seed 1234; superseded) | us | `de461e3f…` (250 MB build, as the #1098 screen) | 1.2959 | not compared (other text) |

The 8 task 4 checkpoints come from the private Kaggle dataset of #1200 (sha256 of each file in its `SHA256SUMS`,
checked before the tests). They were trained with the fold head, which has the same `state_dict` as Team 5's
`KASHead`; all 8 share one model config (#1200's `manifest.json`, model block checked identical), embedded in the
tests notebook.

The dense twin is the only training task 3 adds: 103.6M parameters (the dense head alone is 50.3M) against 60.3M for
the KAS model; Team 5's harness pairs the dense head with its KE2 (V1) input, so the twin changes the head and the
input together. It repeats #1200's `base` command exactly (training code at #1200 bda52de7, whose files match the
hashes base-1234 recorded; Kaggle's torch 2.11.0+cu130; the text rebuilt with #1200's command and checked by sha256;
the runtime file from #1200's own function, sha256 `d4c5ee4c…` as base-1234's; `--tokenizer-release frozen-p1536`,
`--smoke --smoke-steps 3663`), with only the config changed. Its resolved config differs from base-1234's only in
`model.head_mode` (checked on both seeds); text, held-out set, bpb policy and document count are equal. The two seeds
trained at once, one per GPU (7,460 s and 8,090 s).

The first dense twin, A0d, trained on the 250 MB build of the text that the #1098 screen used (`de461e3f…`), not the
200 MB build of the KAS checkpoints, because #1098's `public_text.py` documents and defaults to `--total-mb 200` while
its screen ran 250 (recorded only in its `train_public.source.json`). Its results stay in `results/dense_twin/` and
are not compared with the KAS arms.

## 3. Tests

| # | Test | Units | Measure | Status |
|---|---|---|---|---|
| T1 | New unit from context: add each unit as one new token (row and score from its bytes, unigram and correction 0, no gradient step), show "I am using<unit>." N = 0, 1, 2, 5, 10 times, then predict it after "I am using" | `units_lab5_v1.json` (857 units, section 4) | top-1, top-10, top-100, median rank (tie-aware), beats its first piece at N = 10 | **done** on 8 checkpoints (section 5) |
| T2 | Spelling after a short fine-tune (1M tokens of "\n<word> = w o r d.", Team 5's optimizer, learning rates x 0.1, the arm's own vocabulary dropout), KAS vs dense | 500 unseen single-unit English words of p1536 (seed 0 split of 23,777); 200 seen | exact, letters, before and after | **done** on 8 KAS checkpoints + A0d (section 5) |
| T3 | The 32-byte limit: share of words that can never be one unit | Team 2's top-3,000 words per language | share over 32 bytes | done (section 6) |
| Test 4 | The 64-byte limit's cost | none | parameters, tokens/s, memory | dropped for Lab 5: Team 3's units are capped at 32 bytes |

Scripts in this folder:

- `build_units.py` builds `units_lab5_v1.json` from the teams' files in this repository (fixed rule, seed 0);
- `kas_new_units.py` runs T1 on any Team 5 KAS checkpoint (from `train_week2.py` or `run_units.py`);
- `kas_spell_ft.py` runs T2 on a KAS or dense checkpoint, in the checkpoint's precision (`--tok-dropout` sets the
  fine-tune's vocabulary dropout per arm);
- `make_results.py` turns the outputs into the tables below;
- `test_kas_new_units.py` (5 tests, CPU): existing ids unchanged, a new unit with an existing unit's bytes scores the
  same, the new score equals the codec formula, batched equals one at a time, `run_units.py` checkpoints load, units
  over 32 bytes are rejected.

```
python build_units.py                       # writes units_lab5_v1.json; prints its sha256
python kas_new_units.py --config <resolved config> --checkpoint <ckpt.pt> --table <raw_table_P32.npz> \
    --tokenizer <p1536 tokenizer.json> --units units_lab5_v1.json --out t1.json
python kas_spell_ft.py --config <resolved config> --checkpoint <ckpt.pt> --table <raw_table_P32.npz> \
    --tokenizer <p1536 tokenizer.json> [--tok-dropout 0.05] --out t2.json
python make_results.py results/
python -m pytest test_kas_new_units.py -q
```

Both runs are Kaggle notebooks in `results/notebooks/` (our scripts embedded with their sha256):
`ke2_task3_dense200_kaggle.ipynb` (the dense twin: #1200's base command with the dense config, both seeds, every
input checked by sha256 before training, then T2 as for the KAS checkpoints: 2 h 36 min on two GPUs),
`ke2_task3_dense_twin_kaggle.ipynb` (A0d, superseded) and `ke2_task3_tests_kaggle.ipynb` (T1 and T2 on the task 4 dataset, two checkpoints
at a time on two GPUs: 48 min for all 8; T1 about 14 s and T2 about 10 min per checkpoint).

## 4. Units (`units_lab5_v1.json`)

A new unit is " " + a word or name, at most 32 bytes in UTF-8, not one p1536 unit. Up to 120 per set, sorted and
then shuffled with seed 0. The file records the sha256 of the p1536 table and of every source file.

| Set | Source | Units (available) |
|---|---|---|
| `en_names` | Team 1 R4 `names_en.csv` (people and places) | 120 (7,302) |
| `hi_rare`, `mr_rare`, `bn_rare` | Team 2 `ke2_words_v1.csv`, count 1 to 10 | 120 each (175, 128, 146) |
| `ta_rare`, `sa_rare` | the same | 66, 71 (all available) |
| `hi_names`, `sa_names` | Team 2 R4 `ke2_names_hi_sa_mr_v1.csv` (people and places) | 120 each (3,408, 963) |

Marathi names wait for a Marathi reader (Team 2, #1013); Bengali (#969), Telugu (#978) and Tamil (#1086) names are
not merged yet. Code
identifiers (R3) are held-out documents shared by link, not a word list; they are left out of v1.

## 5. Results (2 Dec)

Raw outputs: `results/task4_ckpts/` (T1 and T2 JSON and logs per checkpoint, the embedded config, the run manifest)
`results/dense200/` (the dense twin: manifests, metrics, summaries, T2, commands, configs, the run manifest) and
`results/dense_twin/` (A0d, superseded).

### T2: spelling after a 1M-token fine-tune

| Checkpoint | Head | Fine-tune dropout | Unseen exact | Unseen letters | Seen exact |
|---|---|---|---|---|---|
| dense-1234 | dense | – | 17.2% | 49.8% | 15.5% |
| dense-1235 | dense | – | 21.6% | 53.6% | 18.0% |
| base-1234 | KAS | 5% | 19.4% | 54.6% | 18.5% |
| base-1235 | KAS | 5% | 15.4% | 49.6% | 17.5% |
| drop00-1234 | KAS | 0% | 24.4% | 56.2% | 26.5% |
| drop00-1235 | KAS | 0% | 12.8% | 47.1% | 13.5% |
| drop10-1234 | KAS | 10% | 18.8% | 51.9% | 21.0% |
| drop10-1235 | KAS | 10% | 19.2% | 54.6% | 20.0% |
| drop20-1234 | KAS | 20% | 9.4% | 44.0% | 8.5% |
| drop20-1235 | KAS | 20% | 13.8% | 49.5% | 14.5% |

Mean of two seeds, unseen exact: dense 19.4%, base 17.4%, drop00 18.6%, drop10 19.0%, drop20 11.6%. Before the
fine-tune every model spells 0% exactly. The two seeds of one arm differ by up to 11.6 points (drop00), more than the
arms differ, except drop20. (A0d, on the other text: 17.0% unseen exact.)

### Bits per byte (heldout_v1), same text and seeds

| Model | 10M | 20M | 30M (s1234; s1235) | mean at 30M |
|---|---|---|---|---|
| dense twin | 1.4950; 1.4956 | 1.4070; 1.3963 | 1.2985; 1.2937 | 1.2961 |
| KAS base (5%) | 1.4666; 1.4653 | 1.3672; 1.3779 | 1.2181; 1.2484 | 1.2333 |
| KAS drop00 | 1.4672; 1.4639 | 1.3827; 1.3825 | 1.2304; 1.2505 | 1.2405 |
| KAS drop10 | 1.4724; 1.4694 | 1.3812; 1.3776 | 1.2316; 1.2528 | 1.2422 |
| KAS drop20 | 1.4816; 1.4786 | 1.4000; 1.3894 | 1.2925; 1.2737 | 1.2831 |

KAS numbers from #1200. Dense is behind KAS base by about 0.03 at 10M on both seeds and by 0.063 on the mean at
30M, with 43M more parameters.

### T1: new units from bytes

Share of the 857 units in the top 10 / top 100 after 10 examples, and units that beat their own first piece at
N = 10 (seed 1234; seed 1235):

| Arm | top-10 at N = 10 | top-100 at N = 10 | beats first piece at N = 10 |
|---|---|---|---|
| base | 0.1%; 0.0% | 0.7%; 0.1% | 42; 25 of 857 |
| drop00 | 0.0%; 0.0% | 0.2%; 0.0% | 36; 35 |
| drop10 | 0.0%; 0.0% | 0.1%; 0.0% | 30; 28 |
| drop20 | 0.0%; 0.0% | 0.1%; 0.1% | 33; 30 |

Top-1 is 0% for every set, arm, seed and N. Median rank of the new unit, N = 0 → N = 10 (seed 1234; seed 1235),
out of 131,929 ids:

| Set | base | drop00 | drop10 | drop20 |
|---|---|---|---|---|
| en_names | 22,798 → 2,065; 19,839 → 5,952 | 18,205 → 3,236; 16,585 → 6,344 | 21,605 → 4,300; 18,501 → 4,540 | 18,936 → 6,742; 18,313 → 5,091 |
| hi_names | 112,627 → 66,686; 116,530 → 99,840 | 123,390 → 85,028; 121,280 → 91,575 | 114,549 → 90,652; 103,778 → 62,358 | 111,855 → 81,330; 118,203 → 111,302 |
| sa_names | 118,470 → 55,460; 118,332 → 95,018 | 129,321 → 82,518; 123,376 → 88,499 | 121,126 → 83,919; 107,092 → 50,247 | 116,321 → 66,755; 124,254 → 117,070 |
| hi_rare | 119,001 → 43,244; 119,976 → 90,525 | 129,684 → 80,259; 124,392 → 91,575 | 122,642 → 79,550; 108,205 → 43,806 | 116,779 → 56,036; 125,411 → 119,249 |
| mr_rare | 119,021 → 47,429; 119,726 → 85,303 | 129,554 → 75,763; 123,820 → 80,911 | 122,972 → 74,501; 107,663 → 43,088 | 117,445 → 56,610; 124,928 → 116,878 |
| bn_rare | 104,080 → 57,394; 117,495 → 93,650 | 118,881 → 71,194; 112,713 → 73,348 | 113,076 → 64,844; 113,100 → 79,780 | 111,283 → 82,216; 120,872 → 92,627 |
| ta_rare | 110,609 → 65,393; 102,741 → 57,520 | 99,643 → 59,245; 115,457 → 72,874 | 115,798 → 99,433; 104,714 → 72,320 | 112,510 → 87,942; 109,789 → 91,957 |
| sa_rare | 119,258 → 43,728; 118,413 → 79,395 | 129,323 → 81,499; 123,093 → 73,920 | 122,225 → 70,584; 105,879 → 39,685 | 116,900 → 58,895; 124,124 → 115,555 |

Reading: the examples always help (every rank falls from N = 0 to N = 10), most for English names; but a new unit
built from its bytes scores below most trained units, and the gap is largest for Indic units in an English prompt.
Vocabulary dropout, meant to train exactly this, does not change it at 30M tokens.

## 6. The 32-byte limit (T3)

| Language | top-3,000 words over 32 bytes | top-3,000 words already one p1536 unit |
|---|---|---|
| Hindi | 26 (0.9%) | 1,910 |
| Marathi | 76 (2.5%) | 1,722 |
| Bengali | 67 (2.2%) | 1,033 |
| Tamil | **295 (9.8%)** | 1,071 |
| Sanskrit | 51 (1.7%) | 323 |

Indic letters take 3 bytes, so a long word passes 32 bytes after about 10 letters. Under the cap these words can
never be one unit, so they always cost more than one position. Tamil is hit hardest.

## 7. Limits

- Two seeds per model: the seed spread in T2 (up to 11.6 points) is larger than KAS vs dense, so spelling is level,
  not a ranking.
- The dense twin trained under Kaggle's torch 2.11 like the KAS arms; T2 ran for all of them in #1098's checkout with
  Team 5's pinned torch 2.5.1.
- 30M tokens, 49M-class model, fp32 on T4s: the old setup's effects (100M tokens) may need more training.
- T1 has no control yet: the same probe on existing rare units would show how much of the gap is the prompt and how
  much is the byte-built score.
- The probe prompt is English for every set, so the Indic sets measure copying a new unit in an English frame, not
  use in a Kannada or Hindi sentence.
- T2 words are English single-unit words only; Indic spelling is not measured.
- The KAS head was measured 1.82x slower than dense in a bring-up on one GPU (Team 6, #856); speed is not settled here.

## 8. Training tricks

| Trick | Evidence | Decision |
|---|---|---|
| Byte-built input and output (KAS v2 head) | old setup: 97% of new words in the top 10, spelling 79% vs 32%; Lab 5 at 30M tokens: 0.063 bpb better than a dense head with 43M more parameters (two seeds, same text), but no gain in T1 and spelling level with dense (section 5) | stays (decided 21 Nov): the bpb gain holds; its new-word and spelling claims are not shown at 30M tokens |
| Vocabulary dropout | old setup: helps new words; Lab 5 at 30M tokens: 0/5/10% equal within seeds, 20% worst on both tests and on bpb | keep 5% or 0%; do not raise it |
| n-gram memory on the input (n = 2, 3, 4; hashed table 65,536 x 64) | design task 4 (#1200): worse than base at both seeds, +0.012 to +0.023 bpb at 20M tokens, at 0.90-0.99x its tokens/s | rejected at this scale (task 4); not tested on new words |
| 64-byte limit | old setup: +6.4% parameters, about 2.5% fewer tokens/s | not for V5: Team 3's units are capped at 32 bytes |
| Spelling text in the mix | T2: every model spells 0% before the fine-tune, 12-24% after 1M tokens of spelling text | propose a small spelling share to Teams 1 and 2, if the full run should spell |

## 9. Open

- A T1 control on existing rare units, and T1 with an Indic prompt.
- T1 and T2 on a longer-trained checkpoint (the main run's early checkpoints) to see whether the old setup's effects
  return with more tokens.

## 10. Compute

Inputs are frozen (units file sha256, the p1536 table and tokenizer sha256, the resolved configs, each checkpoint's
sha256). The base and dropout arms come from design task 4; we added the dense twin (2 h 36 min on two GPUs for both seeds,
including T2) and, before the text difference was found, A0d (one GPU, 2 h 41 min). The tests used 48 min on two GPUs for 8 checkpoints. Every test records its wall time
and peak GPU memory, and the scripts were checked on random weights before any checkpoint existed.
