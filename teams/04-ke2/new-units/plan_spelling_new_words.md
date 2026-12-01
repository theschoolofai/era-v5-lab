# KE2 plan: spelling, new words and rare words (Lab 5, design tasks 00 and 3)

Status: 1 Dec 2026. Owner: Team 4 (`subramanyanaik`). Due: Wed 2 Dec, 07:00 IST.
Data request: [data_request_teams_1_2.md](data_request_teams_1_2.md) (sent 28 Nov). Answers: G1 #947, #961, #972;
G2 #923, #969, #978, #1013, #1042, #1086.

## 1. What we want

Longer units (Team 3, task 000) mean a larger dictionary, more rare units and more units never seen in training.
The model must still:

1. learn a new unit from a few examples in context, with no retraining;
2. spell words it never saw;
3. handle names and code identifiers, in Latin and Indic scripts;
4. keep its loss fair on rare units.

KE2 is built for this: every unit's input row and output score come from its bytes, so a new unit is never a hole.

## 2. Models: no training of our own except one dense run

All tests use Team 5's 49M-class model from #1098 (`u49m.yaml`: 6 layers, width 384, 8 + 1 experts top-2, KAS v2
input and head, Muon for 2D matrices and AdamW for 1D, fp32 on free GPUs), trained under TSAI's free-GPU screen
rules (30M tokens of Team 3's public stand-in text, heldout_v1 bits per byte at 10M, 20M, 30M).

| Checkpoint | Who trains it | Used for |
|---|---|---|
| Base, vocabulary dropout 5% (the KASHead default), seeds 1234 and 1235 | design task 4 | T1, T2 (KAS side) |
| Vocabulary dropout 0%, 10%, 20%, seeds 1234 and 1235 | design task 4 | T1: the dropout question |
| A0 (p1536, gather head), one seed | task 000 screen (#1098) | cross-check of T1 on the base |
| **Dense twin**: `u49m_p1536_dense.yaml` on the screen settings, seed 1234 | **us**, one free-GPU run (about 3 h on one T4) | T2 (dense side) |

The dense twin is the only training we add. Team 5's harness pairs the dense head with its KE2 (V1) input, so the
twin changes the head and the input together; it has 103.6M parameters (the dense head alone is 50.3M), against
60.3M for the KAS model. Both numbers are from the configs, built on CPU.

## 3. Tests

| # | Test | Units | Measure | Status |
|---|---|---|---|---|
| T1 | New unit from context: add each unit as one new token (row and score from its bytes, unigram and correction 0, no gradient step), show "I am using<unit>." N = 0, 1, 2, 5, 10 times, then predict it after "I am using" | `units_lab5_v1.json` (below) | top-1, top-10, top-100, median rank (tie-aware), beats its first piece at N = 10 | script ready and checked; waits for the task 4 checkpoints |
| T2 | Spelling after a short fine-tune (1M tokens of "\n<word> = w o r d.", Team 5's optimizer, learning rates x 0.1), KAS vs dense | 500 unseen single-unit English words of p1536 (seed 0 split of 23,777) | exact, letters, before and after | script ready and checked; waits for the base and the dense twin |
| T3 | The 32-byte limit: share of words that can never be one unit | Team 2's top-3,000 words per language | share over 32 bytes | done (section 5) |
| T4 | The 64-byte limit's cost | — | parameters, tokens/s, memory | done on the old setup; dropped for Lab 5: Team 3's units are capped at 32 bytes |

Scripts in this folder:

- `build_units.py` builds `units_lab5_v1.json` from the teams' files in this repository (fixed rule, seed 0);
- `kas_new_units.py` runs T1 on any Team 5 KAS checkpoint;
- `kas_spell_ft.py` runs T2 on a KAS or dense checkpoint, in the checkpoint's precision;
- `test_kas_new_units.py`: existing ids unchanged, a new unit with an existing unit's bytes scores the same, the new
  score equals the codec formula, batched equals one at a time, units over 32 bytes are rejected.

```
python build_units.py                       # writes units_lab5_v1.json; prints its sha256
python kas_new_units.py --config <resolved config> --checkpoint <ckpt.pt> --table <raw_table_P32.npz> \
    --tokenizer <p1536 tokenizer.json> --units units_lab5_v1.json --out t1.json
python kas_spell_ft.py --config <resolved config> --checkpoint <ckpt.pt> --table <raw_table_P32.npz> \
    --tokenizer <p1536 tokenizer.json> --out t2.json
python -m pytest test_kas_new_units.py -q
```

Checked on the 49M shape with random weights on one small laptop GPU (checks only, no claim): T1 on all 857 units,
121 s, strict checkpoint load, every new unit ranked mid-table as random weights should; T2 with 40,960 tokens and 20
words per side, KAS and dense, 59 s each, 2.2 GB peak GPU memory. T1 at batch 40 needs about 5.7 GB of GPU memory.

## 4. Units (`units_lab5_v1.json`)

A new unit is " " + a word or name, at most 32 bytes in UTF-8, not one p1536 unit. Up to 120 per set, sorted and
then shuffled with seed 0. The file records the sha256 of the p1536 table and of every source file.

| Set | Source | Units (available) |
|---|---|---|
| `en_names` | Team 1 R4 `names_en.csv` (people and places) | 120 (7,302) |
| `hi_rare`, `mr_rare`, `bn_rare` | Team 2 `ke2_words_v1.csv`, count 1 to 10 | 120 each (175, 128, 146) |
| `ta_rare`, `sa_rare` | the same | 66, 71 (all available) |
| `hi_names`, `sa_names` | Team 2 R4 `ke2_names_hi_sa_mr_v1.csv` (people and places) | 120 each (3,408, 963) |

Marathi names wait for a Marathi reader (Team 2, #1013), and Tamil names (#1086) are not merged yet. Code
identifiers (R3) are held-out documents shared by link, not a word list; they are left out of v1.

## 5. The 32-byte limit (T3)

| Language | top-3,000 words over 32 bytes | top-3,000 words already one p1536 unit |
|---|---|---|
| Hindi | 26 (0.9%) | 1,910 |
| Marathi | 76 (2.5%) | 1,722 |
| Bengali | 67 (2.2%) | 1,033 |
| Tamil | **295 (9.8%)** | 1,071 |
| Sanskrit | 51 (1.7%) | 323 |

Indic letters take 3 bytes, so a long word passes 32 bytes after about 10 letters. Under the cap these words can
never be one unit, so they always cost more than one position. Tamil is hit hardest. All 200 words of each
language's long-word list are over 32 bytes, as that list was built.

## 6. Training tricks

| Trick | Evidence | Decision |
|---|---|---|
| Byte-built input and output (KAS v2 head) | TSAI 21 Nov: 97% of new words in the top 10; spelling 79% vs 32% (KAS vs dense), old setup | in use (decided 21 Nov) |
| Vocabulary dropout | old setup: after 2 examples, 88% of new words in the top 10 with 5% dropout, 32% with none; costs about 0.009 bpb at 10% | the task 4 dropout arms (0, 5, 10, 20%, two seeds) decide it on the Lab 5 model |
| 64-byte limit | old setup: +6.4% parameters, about 2.5% fewer tokens/s | not for V5: Team 3's units are capped at 32 bytes |
| Spelling text in the mix | none yet | propose only if T2 on the Lab 5 model shows a gap |

## 7. What the small test cannot tell us

30M tokens, 49M-class model, one text (Team 3's public stand-in), free GPUs in fp32. It cannot show how the results
move with model size, with the full training mix or with bf16. The dense twin has one seed. The probe prompt is
English for every set, so the Indic sets measure copying a new unit in an English frame, not use in a Kannada or
Hindi sentence. The KAS head was measured 1.82x slower than dense in a bring-up on one GPU (Team 6, #856); the
head-speed task (5J) is working on it, so speed is not settled here.

## 8. Compute rules (Lab 5)

Inputs are frozen (units file sha256, the p1536 table and tokenizer sha256, the resolved configs). Nothing is
trained twice: the dropout arms and the base come from task 4, A0 from the task 000 screen, and we add only the dense
twin. Every test records its wall time and peak GPU memory, and the scripts were proven on random weights before any
checkpoint exists.

## 9. Open (1 Dec)

- Ready and waiting for checkpoints: T1 and T2 run on any Team 5 checkpoint, from `train_week2.py` or from
  `run_units.py` (its fixed `tok_keep` row mask is folded into `tok_u`: same logits, tested).
- Task 4 checkpoints: base and vocabulary dropout 0/5/10/20%, seeds 1234 and 1235, shared as a private Kaggle
  dataset (Kaggle user name sent). The A0 screen checkpoint (#1098), kept for the cross-check.
- The dense twin A0d: one Kaggle T4 run on the screen settings (about 3 h), then T2 on base vs A0d. The notebook
  clones #1098's head, rebuilds the training text and stops if its sha256 differs from the screen's; a 3-step local
  dry run of it passed.
- Results go into sections 3 and 6 of this file before Wed 2 Dec, 07:00 IST.
