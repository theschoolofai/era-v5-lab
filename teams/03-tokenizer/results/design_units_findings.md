# Design tasks 1-4: findings (G3, 28 Nov brief; v2, replaces the #887 version)

Numbers: [`design_units.md`](design_units.md) and `design_units.json`; plots `design_units_{curve,sets,matched}.png`; all
made by [`../harness/design_units.py`](../harness/design_units.py) (steps `prep`, `train`, `eval`, `rate`, `report`,
`freeze`; commands in its docstring). Run on a private Kaggle CPU kernel (4 cores, 30 GB RAM), script sha256
`5cae0bdd83347728…`. The committed script adds only the #939 compatibility block, a docstring fix and the Task 00
report table; no step's numbers change.

**Data.** Training text: sample v0 `train/` (6.0 GB, 38 packs; sha256 of `SHA256SUMS` `0b7da767…`), exact duplicates
and held-out docs removed, fixed random order, nested 10 MB / 100 MB / 1 GB sets. Held-out text: all 14,459 `heldout/`
docs of the same packs, never in training. **Domains are the brief's 12**; the other 11 packs are extra rows, not in
the mean. Mean = plain average of the 12 domains' bytes per token.

**Caveat.** Our lists are trained on the same packs they are tested on (train vs held-out split); p1536 was trained on
corpus60 (#414). This flatters our lists somewhat. #939 repeats the method on public FineWeb text as a check.

## What changed from #887 (v1)

| v1 (#887) | v2 (this) | Why |
|---|---|---|
| 12 grouped domains (en-synthetic, te-kn, ...) | the brief's 12 domains | the brief names them |
| lists kept p1536's normalizer | no normalizer in our lists | p1536's NFC + v1 fixes change 419 of 14,459 docs, so decode(encode(x)) ≠ x for them |
| lossless after normalizing | lossless on the raw text, n/N | the brief: "on every held-out document" |
| no unseen-unit share | counted from each list's own training text | brief task 2 |
| one number rule | 4 rules trained and compared | brief task 2: "say what you do with numbers and why" |
| SuperBPE split broke `x45` | "names" rule keeps names whole | brief: "keep names like x45 or E.UFL whole" |
| 1 GB t180k→200k not done | done (30 GB RAM) | brief task 1 / 3 |
| rate measured with 3 lists at once | one list at a time, best of 3 | brief: "tokens per second per core" |
| no frozen list | frozen candidates with sha256 | brief task 3: "freeze it before the full run" |

## Headline

| Unit list (≤32 B units) | Ids | Mean bytes/token | Times fewer tokens than p1536 | Logits per byte vs p1536 | Names kept whole | Lossless (raw) |
|---|---:|---:|---:|---:|---:|---:|
| p1536 (frozen) | 131,072 | 5.84 | 1.00x | 1.00x | 0.0% | 14,040 / 14,459 |
| o200k_base | 200,019 | 5.33 | – | – | 0.0% | 14,459 / 14,459 |
| Sarvam-1 | 68,096 | 5.24 | – | – | 0.0% | 14,426 / 14,459 |
| UW OLMo2 SuperBPE t180k (released) | 200,005 | 3.93 | – | – | 1.5% | 14,459 / 14,459 |
| plain BPE, 1 GB | 131,072 | 6.27 | 1.03x | 0.97x | 0.0% | 14,459 / 14,459 |
| **SuperBPE "names", 1 GB, t80k** | 131,003 | **6.75** | **1.22x** | **0.82x** | **20.6%** | 14,459 / 14,459 |
| **SuperBPE "names", 1 GB, t80k** | 199,910 | **7.21** | **1.29x** | 1.19x | 25.3% | 14,459 / 14,459 |
| SuperBPE "names", 1 GB, t180k | 198,467 | 7.22 | 1.25x | 1.21x | 16.5% | 14,459 / 14,459 |
| SuperBPE "names", 1 GB, t80k | 962,539 | 8.66 | 1.48x | 4.95x | 34.5% | 14,459 / 14,459 |

1. **The 2–3x fewer tokens of task 00 is not reached by merges alone.** At p1536's size the best list gives 1.22x
   fewer tokens; 1.29x at 200k ids, 1.48x at 1M (≤32 B). #924 finds the same on public text (1.37x–1.55x with SuperBPE
   on top of p1536). More needs model-side gains (Team 4) or far more unit-training text.
2. **At p1536's size, SuperBPE "names" is cheaper and shorter.** 131k ids, 1.22x fewer tokens, so 0.82x the logits per
   byte. It gains most in English web (+27% bytes/token), code (+17–26%), math (+30%), Hindi (+27%) and Sanskrit (+28%).
   **It is slightly worse than p1536 on Tamil (−0.4%), Telugu (−1%), Kannada (−0.7%) and Malayalam (−4.5%)**; at 200k
   ids every one of the 23 domains beats p1536.
3. **t80k beats t180k at 200k ids** (1.29x vs 1.25x, names 25.3% vs 16.5%): more stage-2 merges help more than more
   stage-1 merges. The paper's t180k choice was for English; on our mix t80k is better.
4. **The released SuperBPE lists are English-only.** UW t180k: 6.41 bytes/token on English web (p1536 4.70) but 2.8–3.4
   on Hindi, Marathi, Tamil, Bengali and Sanskrit (p1536 6.0–10.2); 17.9% of its held-out tokens are byte fallback.

## Task 1: tables, curves, caps, names

- **Tables:** tokens per word and bytes per token per domain, for p1536, o200k (bigger outside vocabulary), Sarvam-1,
  the released SuperBPE lists and ours: `design_units.md` §Task 1.
- **Curve** (`design_units_curve.png`), mean bytes per token at 1k / 10k / 100k / 1M merges, 1 GB:
  plain 2.53 / 4.05 / 6.06 / 7.64; SuperBPE t80k 2.53 / 4.05 / 6.50 / 8.84 (8.66 at ≤32 B). Each smaller list is a
  prefix of the bigger one (a prefix of a BPE is a BPE).
- **Caps:** a 64-byte cap costs at most 0.1% (1M merges); a 32-byte cap ≤0.4% up to 200k ids, 1.4–2.0% at 1M. Without
  a cap the 1 GB SuperBPE list has a 1,583-byte unit and plain BPE a 576-byte one (runs of repeated characters). **The
  frozen candidates use 32 bytes**: KE2's `L_max` is 32 and the cost there is ≤0.4%.
- **Split rules for SuperBPE stage 2** (100 MB, t80k→100k): upstream 6.128, "marks" 6.361 (+3.8%), "names" 6.361.
  The upstream rule `[^\s\p{L}\p{N}]{2,}` treats Indic vowel signs and virama (`\p{M}`) as punctuation, so "है।" splits
  as "ह" + "ै।". "marks" puts `\p{M}` with letters. "names" also keeps digits that follow a letter in the chunk.
- **Names kept whole** (4,313 names like `x45`, `fp16`, `E.UFL`, `uint32_t` from held-out text; share encoded as one
  unit with a leading space): p1536, o200k, Sarvam-1 and every plain BPE 0% (their split rules cut letters from
  digits); released SuperBPE 1.5–2.0%; upstream and marks rules 1.3%; **"names" 14.6% at 100k ids, 20.6% at 131k,
  25.3% at 200k, 34.5% at 1M.**

## Task 2: lossless, unseen units, numbers

- **Lossless:** decode(encode(x)) == x on **14,459 / 14,459** held-out docs for all 79 of our lists (brief and extra
  domains). p1536: 14,040 / 14,459. The 419 failures are all its normalizer (NFC plus the Malayalam chillu and
  Bengali/Gurmukhi nukta fixes); after normalizing, 14,459. Sarvam-1: 14,426. TheAdmin's rule (29 Nov): p1536's
  joins stay frozen and stored text stays NFC, so p1536 is checked against its normalized text (14,459 / 14,459). Our
  lists have no normalizer and pass on the raw text, so they need no such rule.
- **Unseen units** (share of held-out tokens whose id never occurs when the list encodes its own training text, i.e.
  ids whose embedding is never trained): p1536 0.61% (its #719 counts; 9,702 zero-count ids); plain 1 GB 131k 0.0000%
  (101 zero-count ids); SuperBPE 1 GB 131k 0.0001% (647), 200k 0.0004% (1,317), 1M 0.0085% (20,295).
  **What we do with them:**
  1. Nothing is ever out of vocabulary: the alphabet is the 256 bytes, so any text encodes. Byte fallback (tokens that
     are part of one character): 0.36% of held-out tokens at 131k, 0.27% at 200k.
  2. Learn the list on more text than it is scored on, and freeze it (task 3): unseen falls 10 MB → 1 GB.
  3. For the model, #924's proposal: a unit seen fewer than *m* times in the model's training stream is written as its
     p1536 spelling, so the model never has to predict a unit it never saw; p1536 is the escape at inference, no
     escape token. Our unseen share is against the unit list's own 1 GB; #924's (1.1–4.1%) is against a smaller model
     text and is the one Team 4 needs.
- **Numbers** (plain BPE, 100 MB, 100k merges; only the digit rule changes):

  | Rule | Mean bytes/token | Tokens per number, Math | `1234567` |
  |---|---:|---:|---|
  | blocks of 3, left to right (p1536) | 5.943 | 1.123 | 123·456·7 |
  | blocks of 3, right to left | 5.942 | 1.123 | 1·234·567 |
  | single digits | 5.842 | 1.79 | 1·2·3·4·5·6·7 |
  | whole numbers | 5.951 | 1.095 | 12345·67 |

  **Decision: blocks of 3.** Single digits cost 1.7% overall and 60% more tokens per number. Whole numbers gain only
  0.1% and make thousands of rare number units (a 7-digit number still splits, as `12345·67`). Right to left costs
  nothing (5.942 vs 5.943) and keeps place value (`1·234·567`, as the UW SuperBPE does), so **it is the better rule for
  a new list**; the frozen candidates keep p1536's left-to-right rule so stage 1 matches p1536. Tamil digits (`௨௦௨௬`)
  fall back to bytes in every tokenizer measured.

## Task 3: how much text, freezing, encoder rate

- **Text** (`design_units_sets.png`), plain BPE, mean bytes per token at 100k merges: 10 MB 5.672, 100 MB 5.943
  (+4.8%), 1 GB 6.056 (+1.9%). SuperBPE at 1M: 100 MB 8.331, 1 GB 8.837 (+6.1%); Hindi 13.73 → 14.52, Tamil 13.24 →
  14.62. **100 MB is enough for 100k plain units; big lists and SuperBPE keep gaining at 1 GB**, mostly in Indic.
  10 MB cannot even fill 115k merges (no pair seen twice after 114,845).
- **Training cost:** plain BPE 6 s / 56 s / 652 s (4 cores). SuperBPE stage 2 on 1 GB: t180k→200k 1,612 s, peak 20.1
  GB; **t80k→1M did not fit in 26 GB** and ran on half of the 1 GB (every other doc, so every pack keeps its share;
  500.6 MB) in 2,665 s, peak 14.8 GB. #939 fixes the plain-BPE memory by streaming; stage 2 at 1M on the full 1 GB needs
  a bigger machine.
- **Frozen candidates** (SuperBPE "names", 1 GB, t80k, ≤32 B, learned on the deduplicated sample; `freeze` step):

  | File | Ids | sha256 |
  |---|---:|---|
  | `g3_units_1GB_names_100k_32B.tokenizer.json` | 100,210 | `7da004605bc8827abf1946a9cd24735b3624efcd85b97263c713b6478908e658` |
  | `g3_units_1GB_names_131k_32B.tokenizer.json` | 131,003 | `6597c2e2320d8ac9bbb35facf217a647ac95e0c19785709e064d896260481fe1` |
  | `g3_units_1GB_names_200k_32B.tokenizer.json` | 199,910 | `1945067bd30a70c1a36ca54ec33851ede551b77ccb6ed2bbbfe3f61cf3854e58` |

  **Proposal for TSAI (three sizes, as asked on 29 Nov):**

  | Size | Ids | Fewer tokens than p1536 | Unseen units (held-out) | Logits per byte vs p1536 | Names kept whole | sha256 |
  |---|---:|---:|---:|---:|---:|---|
  | 100k | 100,210 | 1.18x | 0.0001% | 0.65x | 14.6% | `7da00460…` |
  | 131k | 131,003 | 1.22x | 0.0001% | 0.82x | 20.6% | `6597c2e2…` |
  | 200k | 199,910 | 1.29x | 0.0004% | 1.19x | 25.3% | `1945067b…` |

  Details in `design_units_{100256,131072,200005}_frozen.json`. The files (4.6–9.8 MB) are built from the private
  sample, so they are not committed; their sha256 above is the record. Files (open link, with `SHA256SUMS`):
  https://www.kaggle.com/datasets/sohiyiy/g3-units-frozen-v1. Check every download against the sha256 above, which is the record (TSAI, 29 Nov); kept open while any
  team depends on them. The dataset holds only the three tokenizer files and their `_frozen.json`, no sample text; the
  private kernels and datasets used for the run were deleted on 29 Nov. They are candidates; TSAI decides whether one
  replaces p1536.
- **Encoder rate** (tokens per second on one core: `rate` step, one list at a time, RAYON_NUM_THREADS=1, best of 3,
  200 KB of each brief domain; Kaggle CPU): p1536 0.30M, plain 1 GB 131k 0.27M, SuperBPE 131k 0.24M, SuperBPE 1M
  0.18M; Sarvam-1 0.62M, released SuperBPE 0.51M, o200k (tiktoken) 1.72M. On an Apple M-series core the same step
  gives about 2–2.4x these (p1536 0.72M, o200k 3.58M). **Our 131k lists encode at 80–90% of p1536's rate** (1M: 60%); at 0.24M
  tokens/s/core, 1T tokens is about 1,160 core-hours.
- **One-file export:** stage 1 then stage 2 as one `tokenizer.json` (like the released SuperBPE) gives 0.04–0.06% more
  tokens than the exact two-stage encoder; all numbers above are for the one-file form, the one a pipeline would use.

## Task 4: published lists against ours at the same size

`design_units_matched.png`; mean bytes per token at each published list's size:

| Published list | Ids | Published | Ours, plain 1 GB | Ours, SuperBPE 1 GB |
|---|---:|---:|---:|---:|
| Sarvam-1 | 68,096 | 5.24 | 5.70 | – |
| o200k first 100k | 100,256 | 4.85 | 6.05 | 6.49 |
| SuperBPE 128k (released) | 128,001 | 3.85 | 6.25 | 6.73 |
| p1536 | 131,072 | 5.84 | 6.27 | 6.75 |
| o200k_base | 200,019 | 5.33 | 6.60 | 7.21 |
| UW OLMo2 SuperBPE t180k | 200,005 | 3.93 | 6.60 | 7.21 |

**No published list beats merges learned from our own corpus at the same size** on the 12-domain mean; ours give the released
SuperBPE lists' size 62–83% more bytes per token, because they have almost no Indic units. They do win on English web (UW t180k 6.41 vs
ours 6.33 at 200k), because they were trained on 10 GB of English. (Caveat above: our lists see the same packs.)

## Task 00 (with Team 4, #924)

G3's half is in #924 (Rajiv): SuperBPE on top of the frozen p1536 merges, scoring cost, unseen-unit backoff, the
shared table. From this run, for that table: the "names" rule (same compression as "marks", 20–35% of names whole
against 1%) and the sample-v0 rows in `design_units.md` §Task 00.

## Not done

- SuperBPE stage 2 at 1M merges on the full 1 GB (needs more than 26 GB; ran on half).
- Our unit lists on FLORES: #939 (public FineWeb lists). `flores_task5.py` takes any `tokenizer.json`, so the frozen
  candidates above can be scored the same way.
