# Indic supply gap, open Sanskrit texts, romanised Indic and Indic RL prompts: p1536 token counts

Team 3, 17 Dec 2026. Measurements with the frozen p1536 tokenizer
(`teams/03-tokenizer/release/tokenizer.json`, sha256 `e6b93a93…25a64b`, `tokenizers==0.23.3`, no special tokens).
Lab inputs are on `main` (commit `962d5bbc`). Outside sources are named with their licence and revision.

## 0. Sources for the Indic supply gap

The gap is Data A's (`teams/01-data-a/mix/first_1t_supply_gap.md` and `first_1t_supply_gap/lanes.csv`, inputs checked
4 Dec): in the first 1T tokens, the fixed Indic split leaves 16.52B unfilled at three total reads (first pass plus two
repeats; policy maximum is four): sa 6.62B, or 5.81B, gu 3.61B, ml 0.47B. Sanskrit's only pack in Data A's source table,
`ind-sa-fw2` (FineWeb-2), holds 0.059B (`first_1t_supply_gap/sources.csv`). Data A's candidate list (`candidates.csv`) sizes Sangraha, IndicCorpV2
and HPLT for these languages; it has no Indic Wikipedia, Wikisource or classical-text rows. Data B lists Wikipedia and
Wikisource as In (`teams/02-data-b/indic_sources_v1.md`, N2 and N3).

| Source | Licence | Lang | p1536 tokens | How measured | 3 reads ÷ 3-read gap |
|---|---|---|---:|---|---:|
| Wikisource 20231201 (`wikimedia/wikisource`) | CC BY-SA 3.0 / GFDL | sa | ≤ 0.021B | estimate (a) | ≤ 1.0% |
| Wikipedia 20231101 (`wikimedia/wikipedia`) | CC BY-SA 3.0 / GFDL | sa | ≤ 0.011B | estimate (a) | ≤ 0.5% |
| DCS via `ambuda-org/dcs` @ `7622c22f` (Mahabharata, Ramayana and 12 shorter texts) | CC BY 4.0 (repo README) | sa | 0.0038B (3,770,018) | counted, `dcs_size.py` (b) | 0.17% |
| Lalita Sahasranama stotram, sa.wikisource page "श्री ललितासहस्रनामस्तोत्रम्" | CC BY-SA | sa | about 9K (inside the Wikisource sa count) | estimate (c): 2,872 words | ~0% |
| Sri Rudram (Namakam), sa.wikisource "तैत्तिरीयसंहिता(विस्वरः)/काण्डम् ४/प्रपाठकः ५" | CC BY-SA | sa | about 8K (inside the Wikisource sa count) | estimate (c): 2,576 words | ~0% |
| Rigveda, VedaWeb `rigveda/versions/aufrecht.csv` @ `d3eb8af7` | CC BY-NC-SA 4.0: **Out** | sa | 0.0005B (499,008 Devanagari; 600,485 accented IAST) | counted, `vedaweb_size.py` | (Out) |
| Wikisource | CC BY-SA 3.0 / GFDL | ml | ≤ 0.0065B | estimate (a) | ≤ 4.1% |
| Wikipedia | CC BY-SA 3.0 / GFDL | ml | ≤ 0.048B | estimate (a) | ≤ 30.5% |
| Wikisource / Wikipedia | CC BY-SA 3.0 / GFDL | or | ≤ 0.002B / ≤ 0.0082B | estimate (a) | ≤ 0.1% / ≤ 0.4% |
| Wikisource / Wikipedia | CC BY-SA 3.0 / GFDL | gu | ≤ 0.0003B / ≤ 0.015B | estimate (a) | ~0% / ≤ 1.2% |

(a) Hugging Face dataset-viewer size API (`/size`, 17 Dec 2026), `num_bytes_memory` of the config (all columns, so an
upper bound on text bytes), times p1536 tokens per text byte measured in section 1 (sa 0.160 from FineWeb-2 train; or
0.110, gu 0.125, ml 0.097 from the FineWeb-2 test slices). Bytes: Wikisource sa 132,394,900, or 18,535,382, gu 2,430,315,
ml 66,869,994; Wikipedia sa 69,775,413, or 75,183,938, gu 119,727,168, ml 494,926,562. Not deduplicated against the
`fw2` packs, and no benchmark check yet (Data B section 1.2: decontaminate against Itihasa for Sanskrit).
(b) DCS ships parsed text: word forms with sandhi split, in SLP1. `dcs_size.py` turns the first column into Devanagari
words joined by spaces, so the count is for split words, not the running text.
(c) Word counts from the sa.wikisource API (17 Dec 2026) times 3.26 p1536 tokens per word (Sanskrit, section 1). The
Wikisource Taittiriya Samhita text is without accent marks (विस्वरः).

Other sources checked: GRETIL says its archived files are "intended for reference purposes only" (gretil.sub.uni-goettingen.de/gretinfobk.htm), so no licence for training; the
`mywhatever.com/sanskrit` pages on sanskritdocuments.org are CC BY-NC-SA 3.0 (Out). The largest Sanskrit candidate
on `main` is Sangraha verified `san` (Data A `B1-058`, about 1.8B, preliminary: "could reduce the three-read gap by up to
5.4B before overlap and cleaning"). Data A also lists IndicCorpV2 sa (0.5B) and HPLT sa (0.2B), and Data B lists FinePDFs
sa (1.60 GB, ODC-By, In, row E4); we have not measured those in p1536 tokens.

**Reading.** Every open classical, scriptural or wiki Sanskrit text we measured or estimated adds up to under 2% of the Sanskrit gap
at three reads. Classical and
scriptural texts are valuable for quality, but they are megabytes, not billions of tokens. For Malayalam, Wikipedia and
Wikisource could cover up to about a third of the gap; for Gujarati about 1.3% and for Odia about 0.5%.

## 0b. Using a small, high-quality Sanskrit set (it cannot fill the gap)

What the course taught, and what follows for these texts:

| Course source | What it says | Where a small Sanskrit set fits |
|---|---|---|
| Session 3 article, sections 3 and 10 | "A small reserve of the best data is held back and used during the learning-rate cooldown"; OLMo 2 moved grade-school maths "from 24 percent to 67 percent using a reserve that is tiny beside the full run". "The anneal corpus must be planned before training begins." Section 3: annealing uses "a smaller reserve of high-quality documents, usually concentrated in code, mathematics, reasoning, or target languages". | Hold DCS + classical Wikisource sa back from the general pool and use them in V5's final phase, which includes the anneal (Session 20 article: 3.8T, "settle, long context, drop positional signal, anneal"). OLMo 2's example is maths; no result for Sanskrit is claimed here. |
| Session 3 article, DeepSeekMath loop | "converts a small trusted seed into a domain-scale corpus. The same pattern applies when no ready-made high-quality corpus exists for a language or domain." | Use the measured classical set as the trusted seed for a classifier that picks the best Sanskrit from Sangraha / FinePDFs / web. This is the route that can add volume. |
| Session 17 article, "How much data" | LIMA (1,000 examples), LIMO and s1 (about 1,000 samples on a strong base) "show that a small set can bring out a skill the base model already has." Production recipes "still use millions of samples". | About 1,000 Sanskrit SFT items written from these texts. G10's licence table has no Sanskrit SFT set today (`teams/10-post-training/licences/licence_table.md`, only `ind-sa-fw2`). |
| Session 20 article, section 4 (training recipe) | "A source repeats at most 3x; a whole dataset at most 4x over all stages." | If anneal reads count toward that cap, the set gives about 11M tokens at three reads (DCS), up to about 75M with Wikisource sa; at the four-read ceiling Data A uses, about 15M / 100M. |

Two checks before any of this:
- Itihasa (Data B decontamination list) is 93,000 shlokas from the Ramayana and Mahabharata
  (github.com/rahular/itihasa README). DCS holds the same two epics (3.53M of its 3.77M tokens), so they need G9's
  decontamination before training, or should stay out of training.
- Lalita Sahasranama and Sri Rudram sit inside the Wikisource sa dump. To use them as an eval, drop those pages from any
  Wikisource pack (train or eval, not both).

What it cannot replace: the 8% native-Indic share is volume. By the Session 17 article, a small set brings out a skill the
base already has; it does not create one, so the base still needs Sanskrit pretraining tokens. The classical set is
under 2% of the 6.62B gap even at three reads.

## 1. Romanised vs native script (`roman_cost.py` → `roman_cost_v2.json`)

**Text.** G5's held-out set `teams/05-architecture/heldout_v1/data/heldout_v1.jsonl` (sha256 `21c6e4b2…12bb`):
the FineWeb-2 **test** slices, about 0.25 MB per language. That set has no Sanskrit, so Sanskrit uses FineWeb-2
`san_Deva` **train**, the first ~1 MB after exact dedup (`sa_text.py`, the same text as #924's text C). It is not a
held-out split: p1536 may have seen some of it, so its native-script cost can be a little low.

**Method.** Each text is romanised with rule-based ISO 15919 (`indic_transliteration` 2.7.4, `sanscript`, plus small
fixes for Malayalam chillus, Odia/Assamese *wa* and the nukta). "Plain Latin" removes the diacritics (NFD, combining
marks dropped), a rough stand-in for how people type; real users also drop vowels and spell freely, so this is an
approximation. Words are the whitespace-split words of the same text, so all three columns share one denominator.
Dandas stay as punctuation. Indic letters left after romanisation: under 0.5% of Indic characters in every slice.

| lang | docs | words | native tok/word | plain Latin tok/word | plain Latin ÷ native | ISO 15919 tok/word | ISO ÷ native |
|---|---:|---:|---:|---:|---:|---:|---:|
| hi | 34 | 19,170 | 1.53 | 2.07 | 1.35 | 3.12 | 2.03 |
| mr | 38 | 14,101 | 1.91 | 2.71 | 1.42 | 4.43 | 2.32 |
| bn | 27 | 15,260 | 1.99 | 2.58 | 1.30 | 4.22 | 2.12 |
| gu | 31 | 16,407 | 1.91 | 2.37 | 1.24 | 3.88 | 2.03 |
| or | 53 | 12,795 | 1.93 | 2.58 | 1.34 | 4.22 | 2.18 |
| kn | 38 | 11,736 | 2.41 | 3.10 | 1.29 | 4.47 | 1.86 |
| te | 21 | 12,075 | 2.35 | 3.05 | 1.30 | 4.57 | 1.94 |
| ta | 37 | 10,632 | 2.29 | 3.17 | 1.38 | 5.33 | 2.33 |
| ml | 30 | 9,476 | 2.57 | 3.49 | 1.36 | 5.42 | 2.11 |
| sa (FineWeb-2 train) | 92 | 49,360 | 3.26 | 3.06 | 0.94 | 4.26 | 1.31 |
| pa | 27 | 20,175 | 1.60 | 2.05 | 1.28 | 3.09 | 1.93 |
| as | 20 | 15,416 | 1.96 | 2.58 | 1.32 | 3.93 | 2.00 |

English (C4 validation slice of the same file): 1.27 tokens per word.

**Reading.** For the nine mix languages in the held-out set, plain-Latin romanised text costs 1.24x to 1.42x the
native-script tokens; with ISO diacritics, 1.86x to 2.33x. Sanskrit is the exception: plain Latin costs 0.94x, because
native Sanskrit already costs 3.26 tokens per word. Corpus v1 holds 10 romanised Indic documents, 10,921 tokens
(0.0015%; `teams/02-data-b/romanised/romanised_cap_corpus_v1.md`).

## 2. Team 10's Indic RL prompts (`rl_cost.py` → `rl_cost_v1.json`)

Items from Team 10's person-written templates (`teams/10-post-training/rl/indic/templates/indic_templates.yaml`,
sha256 `e5d04f6b…`), made with their generator: 45 templates, 8,266 items, 6,066 train-eligible.

| lang | templates | items | train items | mean prompt tokens | median | min–max |
|---|---:|---:|---:|---:|---:|---:|
| hi | 6 | 1,200 | 1,000 | 43.4 | 40 | 35–53 |
| mr | 37 | 6,666 | 4,666 | 46.1 | 45 | 23–93 |
| ta | 2 | 400 | 400 | 50.0 | 50 | 47–53 |

Four mr templates give fewer than 200 items (13, 7, 19, 27). The templates cover 3 of the 10 Indic languages in
`teams/02-data-b/mix/indic_share_v2.md`.

## Rerun

```bash
pip install tokenizers==0.23.3 indic_transliteration==2.7.4 pyyaml huggingface_hub pyarrow
python3 teams/03-tokenizer/indic_supply/sa_text.py sa_textC.jsonl
python3 -I teams/03-tokenizer/indic_supply/roman_cost.py teams/05-architecture/heldout_v1/data/heldout_v1.jsonl \
  teams/03-tokenizer/release/tokenizer.json roman_cost_v2.json --extra sa:fw2train=sa_textC.jsonl
python3 teams/10-post-training/rl/indic/generate.py --templates teams/10-post-training/rl/indic/templates/indic_templates.yaml \
  --per-template 200 --seed 1234 --allow-fewer --out indic_items.jsonl
python3 -I teams/03-tokenizer/indic_supply/rl_cost.py indic_items.jsonl teams/03-tokenizer/release/tokenizer.json \
  teams/10-post-training/rl/indic/templates/indic_templates.yaml rl_cost_v1.json
python3 -I teams/03-tokenizer/indic_supply/dcs_size.py <clone of ambuda-org/dcs> teams/03-tokenizer/release/tokenizer.json dcs_size_v1.json
python3 -I teams/03-tokenizer/indic_supply/vedaweb_size.py <vedaweb-data>/rigveda/versions/aufrecht.csv teams/03-tokenizer/release/tokenizer.json
```

`sa_textC.jsonl` sha256 `90a03008…3d65` (92 documents; FineWeb-2 is not pinned to a revision here, so check the sha256). `indic_items.jsonl` sha256 `574359d5…`.
