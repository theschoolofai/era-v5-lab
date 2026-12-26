# sa_wordsplit v0: a small Sanskrit word-splitting eval

Offered to Team 9 by Team 3 (`rjvim`), 20 Dec 2026. Drafted with AI (Claude) and checked by script; the
gold words are the printed edition's own, not ours (see "Gold").

## Why

The lab's Sanskrit evals are IndicGenBench CrossSum-IN (499 items), Flores-IN xx→en (1,012) and XorQA-IN
(537); MILU and XQuAD-IN have no Sanskrit (`benchmarks_v1.md`, Indic coverage table, at `ee0f072`).
None of them asks the model to split joined Sanskrit words (sandhi), which is the first step of reading
Sanskrit. Before building this we searched era-v5-lab PRs and issues (sanskrit, sandhi, samasa,
segmentation, compound split, lalita, rudram) and the G9 and CAP chats on 20 Dec: there is no Sanskrit
word-splitting eval.

## What is here

| File | What |
|---|---|
| `source/ts_4_5_3-11_sa_wikisource_rev398350.txt` | The source text (5,798 characters, sha256 `021377d3…9a35`), see "Source" |
| `build_sa_wordsplit.py` | Builds `sa_wordsplit_v0.jsonl` from the source; `--check` rebuilds and compares |
| `sa_wordsplit_v0.jsonl` | 105 rows: 103 test items + 2 fixed few-shot examples (`role: shot`) |
| `score_sa_wordsplit.py` | `prompts` (one few-shot prompt per test item), `score <predictions.jsonl>`, `baseline` |
| `test_sa_wordsplit.py` | 14 tests: file = build, join rules, normalisation, scorer limits, first-line scoring, UTF-8 output, baselines |

Each row: `id`, `anuvaka`, `input` (the joined text the model sees), `gold_words` (the edition's words),
`n_words`, `n_input_tokens`, `role`, `source`.

## Source

Taittirīya Saṃhitā 4.5.3–4.5.11, i.e. anuvākas 3–11 of Śrī Rudram (Śatarudrīya). Text from the
word-divided edition on Sanskrit Wikisource, page `तैत्तिरीयसंहिता(विस्वरः)/काण्डम् ४/प्रपाठकः ५`,
revision 398350 (21 Aug 2023). Licence: CC BY-SA 4.0 (sa.wikisource.org site licence, read from its API on
20 Dec 2026), so this folder's data is CC BY-SA 4.0 with that attribution. The page prints the
prapāṭhaka twice; the two copies are identical (checked character by character).

**Why anuvākas 3–11 only.** The Digital Corpus of Sanskrit (DCS, `OliverHellwig/sanskrit` at
`8aeed5a1`, CC BY 4.0) has TS 4.5.1 and 4.5.2 with word analyses, and no other TS 4.5 file; its Vedic Prose
Corpus TS file holds only the prose parts. Anuvākas 1–2 could be in a training mix that uses DCS, so they
are left out. We have not checked the lab's training shards for Rudram: it is widely printed on the web,
so the joined text itself may be in `ind-sa-fw2`. The task is to split it, not to recall it.

Two edits to the source, both in the builder: one stray `0` before `नमः` in 4.5.6 is removed, and the
edition's section numbers (`1`, `2`, ...) are dropped. Where a section number falls inside a sentence the
edition's word form at that point is kept as printed (e.g. `रथेभ्यः रथपतिभ्यश्`).

## Gold, and how the input is made

The edition already writes the words apart: `नमस् ते`, `धन्वाविभ्यश् च`, `नमो ऽसिमद्भ्यो`. Those words are
the gold. The input is the same words written the ordinary way, joined by four rules (`render()`):

1. a word starting with avagraha joins the previous word: `नमो ऽसिमद्भ्यो` → `नमोऽसिमद्भ्यो`
2. final `म्` before a consonant becomes anusvara and keeps its space: `विश्वम् पुष्टम्` → `विश्वं पुष्टं`
3. any other word ending in a virama joins the next word, a following vowel becomes its sign:
   `नमस् ते` → `नमस्ते`, `शम् असद्` → `शमसद्`; 3b: `न्` after a short vowel doubles before a vowel
   (`अस्मिन् अनातुरम्` → `अस्मिन्ननातुरम्`, once in the text)
4. otherwise one space

So the hidden word boundaries are the ones where a final consonant was joined on. **Limit:** the
edition does not split vowel joins (`परिचरायारण्यानाम्`, `दशोदीचीर्`) or compounds (`सभापतिभ्यश्`), so
v0 does not test those; a model that splits them loses precision.

Counts (test items only): 103 items, 893 gold words, 168 hidden words (words that the input does not show
on their own), 58 items with at least one join; the other 45 test that the model does not split what is
already split. Long chains are cut at 16 words before a namas word; one chain with no namas word to cut
before stays whole, so the longest item (`sa-ws-4.5.11-13`) has 23 words.

## Scoring

Only the first non-empty line of a model output is scored, without a leading `Words:` label: a base model
goes on to write the next `Text:` line, which would otherwise count as extra words. Words are aligned in
order (difflib) after normalising word-final sounds, so the edition form and the pause
form count the same: `नमस्`=`नमः`, `वधीर्`=`वधीः`, `पतिम्`=`पतिं`, `तद्`=`तत्`, `ऽसि…`=`असि…`. A final
`-ो` before a word starting with `ऽ` or `अ` also counts as `-ः` (`नमो ऽस्यद्भ्यो` = `नमः अस्यद्भ्यो`; 5 hidden
words), applied the same way to gold, input and output. Elsewhere visible forms are not merged
(`नमो नमः` ≠ `नमः नमः`).

| Metric | Meaning |
|---|---|
| `hidden_word_recall` | **main number**: share of the 168 hidden words the model gives back |
| `word_precision` / `word_recall` / `word_f1` | over all words, micro-averaged |
| `exact_match` | share of items whose word list equals the gold |

Reference points, measured with `score_sa_wordsplit.py` (copy and gold on 20 Dec, regex on 21 Dec 2026):

| Output | hidden_word_recall | word_f1 | exact_match |
|---|---:|---:|---:|
| copy the input (`baseline`) | 0.0 | 0.855 | 0.437 |
| regex: a space after every virama before a consonant (`baseline --regex`) | 0.417 | 0.502 | 0.0 |
| gold words | 1.0 | 1.0 | 1.0 |

The regex baseline uses no Sanskrit knowledge (suggested by Keshava, Team 2). A model shows real splitting
only if it beats both baselines: hidden recall above 0.417 and word F1 above 0.855. No model has been
scored yet. Prompts are 2-shot (`prompts`), with the shots taken from 4.5.3 and never
scored.

```bash
python score_sa_wordsplit.py prompts > prompts.jsonl
# run the model on each prompt, write {"id": ..., "output": ...} per line
python score_sa_wordsplit.py score predictions.jsonl
python -m pytest teams/09-evaluation/sa_wordsplit -q     # 14 passed
```

## Not in v0

- **Lalitā Sahasranāma.** The Wikisource stotram page (rev 38076) marks parts of names with dashes, but
  the same dash also separates whole names, and it has spelling slips in the names (e.g. `चिदग्रि` for
  `चिदग्नि`, `चर्तुबाहू` for `चतुर्बाहु`). It can't serve as gold as it stands. A v1 could take compound
  members from Bhāskararāya's commentary (also on Wikisource) with a Sanskrit reader checking each item.
- Compound and vowel-join splitting (see Limit above).

## Other limits

- The gold text itself, the word-divided Wikisource page, is public on the web, so a model may have seen
  the split text and not only the joined text. A high score can partly be recall.
- This is a standalone eval: it is not in `benchmarks_v1.md` or the harness, so it is not part of the
  release scores unless TSAI adds it.
