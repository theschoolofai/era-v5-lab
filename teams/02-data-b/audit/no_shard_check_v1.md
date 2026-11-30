# The Indic packs with no shard yet: ml, or, ta (Lab 5, Team 2 task 5)

Lab 5 brief, Team 2 task 5: "Check the three Indic languages that have no shard yet (ml, or, ta)."
Four packs: `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`, `ind-ta-sangraha-s` (Tamil's `ind-ta-sangraha-v` has a shard).
All four are staged for corpus v1. Data: the sample-v0 raw parts (train and heldout). Counts only, no text.

## In short

- **The text is in the right script.** 99.5% to 100% of the documents are at least half in the pack's script, and
  94% to 99.5% at least 90% (train and heldout). The rest is mostly Latin (English) text: D1 would drop 4 (ml), 5 (or),
  0 (ta-fw2) and 5 (ta-sangraha-s) train documents. One Odia document is mostly Devanagari; no other document is
  mostly another Indic script.
- **Clean, as far as these checks see:** every document is NFC, no exact duplicates, no text shared between train and
  heldout. Joiners are rare: ZWNJ 4 times in 2 Odia documents, ZWJ once in one Malayalam heldout document.
- **No pack rule reaches them.** The corpus-v1 cleaner (`clean.py`, sha256 `b9e78f73...`, #948) has no rule for these
  packs, and **F1 does not cover them** (confirmed below). They pass with the universal rules only (TSAI ruling below). If F1 covered them, its Indic
  path would mask 230 (ml), 260 (or), 49 (ta-fw2) and 4 (ta-sangraha-s) phone numbers; it finds no private e-mail.
- **Gold:** only `ind-ta-fw2` has one (218 documents). Re-run today, Data B's filters (D1, A1, G1) pass on it:
  0 changed, 0 dropped, joiners kept. ml, or and ta-sangraha-s have one reader each, so no gold set.
- **Language ID:** main's `lang_label_check.py` does not run on these languages (below). A stop-word check
  (Data B's own lists, not yet reviewed by a native reader) confirms 71% (ml), 95% (or), 89% (ta-fw2) and 88% (ta-sangraha-s) of the documents.
- **TSAI ruling (review of #1037, 29 Nov):** for corpus-v1 these packs pass with the universal rules only and are marked "not testable" in the evidence, as for packs with no gold set. Before corpus-v2, each needs a pack rule or a written reason why none is needed.

## 1. Documents, script share, joiners (train split; heldout in the CSV)

Script share: letters and combining signs of the pack's script / all letters, counted as D1 counts them
(`filters/medicine.md`), on the NFC form. X = 0.90 (`same_script_min_share` of `lang_label_config.json`) and
X = 0.50 (D1's keep line). D1 drop = under 0.30 with another script largest. Judged = 20 letters or more.

| Pack | Docs | Characters | Judged | >= 0.90 own script | >= 0.50 | D1 flag | D1 drop | Largest other script | ZWJ (docs) | ZWNJ (docs) | Not NFC | Stop words >= 3 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|---:|
| ind-ml-fw2 | 18,976 | 50,790,651 | 18,976 | 94.03% | 99.66% | 61 | 4 | Latin 63 | 0 | 0 | 0 | 70.85% |
| ind-or-fw2 | 33,684 | 51,901,839 | 33,684 | 95.79% | 99.73% | 85 | 5 | Latin 80, Devanagari 1 | 0 | 4 (2) | 0 | 94.92% |
| ind-ta-fw2 | 6,766 | 17,078,178 | 6,766 | 95.73% | 99.63% | 25 | 0 | Latin 21, Other 1 | 0 | 0 | 0 | 89.14% |
| ind-ta-sangraha-s | 4,336 | 16,959,868 | 4,304 | 99.54% | 99.88% | 0 | 5 | Latin 5 | 0 | 0 | 0 | 87.66% |

Heldout: 185, 328, 58 and 36 documents; the same picture (one ZWJ in one `ind-ml-fw2` document).

p1536 tokens (Team 1's 19 Nov rehearsal on the same parts, text uncleaned): ml 18,822 docs / 13,560,007 tokens;
or 33,683 / 15,326,730; ta-fw2 6,760 / 4,369,657; ta-sangraha-s 4,334 / 4,658,285 (`../supply/supply_v1.md`).

## 2. Language check

`lang_label_check.py` with `lang_label_config.json` **does not run on these packs**:
- the config lists 10 packs (hi, mr, sa, bn), and `lang_script` has no ml, or or ta;
- `lang_id.SCRIPT_RANGES` holds only Devanagari and Bengali, so `lang_id.judge(text, "ml", ...)` stops with
  `KeyError: 'ml'` (the same for `or` and `ta`);
- the IndicLID-FTN model it needs is not on this machine.

In these three scripts the script mostly names the language *(Data B's reading: Sanskrit, Saurashtra or Santali written in
them would not be seen)*. As a second signal, the CSV has a stop-word check: a document with 3 or more hits from a short
list of common function words is "confirmed". The lists are Data B's, in `no_shard_check_v1.py`, and need a native reader's
OK. The lower Malayalam rate may come from the list, since Malayalam joins many function words to the word before.
**Fewer hits does not mean another language.**

## 3. Gold, F1, harm

| Pack | Gold set on main | F1 in `clean.py` scope | Any `clean.py` rule | F1 Indic path, if it ran (train + heldout) | Data B medicines (`rules_status.md`, 2 Nov) |
|---|---|---|---|---|---|
| ind-ml-fw2 | none (1 reader) | no | no | 144 docs changed, 230 `<PHONE>`, 0 dropped | 3 written, 0 ready |
| ind-or-fw2 | none (1 reader) | no | no | 180 docs changed, 260 `<PHONE>`, 0 dropped | 11 written, 0 ready |
| ind-ta-fw2 | **218 documents** (2 readers) | no | no | 34 docs changed, 49 `<PHONE>`, 0 dropped | 8 written, 0 ready |
| ind-ta-sangraha-s | none (1 reader) | no | no | 2 docs changed, 4 `<PHONE>`, 0 dropped | 9 written, 0 ready |

- **F1 confirmed.** `teams/01-data-a/spec_v1_1/clean.py` line 258: the scope of `f1_rule.py` lists 18 Indic packs, not
  these four. The rule's own Indic path (`f1_rule.py` line 417) takes any `ind-*` pack, but `build_clean.py` line 168
  scopes F1 to the packs of the family rules, and no Indic medicine names these packs. README_clean.md line 7 lists them
  (with `cadj-notebooks` and `cadj-stackexchange`) as "Packs with no rules" that "pass through unchanged"; under TSAI's
  ruling of 29 Nov they pass with the universal rules only and are marked "not testable".
- **Harm.** On main, `filters/harm_<pack>.md` says "gold set empty, not testable" for all four; the `ind-ta-fw2` file is
  older than its gold set. Re-run today (`run_harm.py`, medicine.md sha256 `099e41a7ce39`) on the 500-document pack and
  its 218 gold documents: D1, A1, G1 and all in order: **0 changed, 0 dropped, PASS**; joiner and normal-form audits
  PASS. Data A's cleaner harm test gives `ind-ta-fw2` PASS too, but only because no pack rule runs on it.
  For the other three the re-run repeats main's "information only" counts (G1 changes 19, 4 and 1 of 500).

## 4. What this means *(Data B's proposals)*

1. `ind-ta-fw2` can now be cleaned the normal way: it has gold, and Data B's filters pass on it. Its 8 written Tamil
   medicines and the shared F1 can be harm-tested on that gold set and added to the sheet.
2. `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-sangraha-s`: "not testable" for corpus-v1 (TSAI ruling above). Before corpus-v2,
   a second reader (then gold and a harm-tested rule) or a written reason why no rule is needed.
3. Until then they pass into corpus v1 with the universal rules only (TSAI ruling), so with no F1: F1's scope in
   `clean.py` lists 18 Indic packs, not these four. Team 1's rehearsal also wrote shards for them.

## 5. How the numbers were made

```
cd teams/02-data-b/audit
ARROW_DEFAULT_MEMORY_POOL=system python3 -I -B no_shard_check_v1.py --raw <sample-v0 root> --repo ../../.. --out no_shard_check_v1.csv
```
Run 29 Nov 2026 on main `4464cddb`, pyarrow from `/usr/local/bin/python3`, wall time 23 s. Last lines:
```
| ind-ta-sangraha-s | 0 | no | no | no | 2 docs fixed, 0 dropped; train <PHONE>:4, heldout none | gold set empty, not testable. |
train/heldout documents with the same text: ind-ml-fw2 0, ind-or-fw2 0, ind-ta-fw2 0, ind-ta-sangraha-s 0
wrote no_shard_check_v1.csv
```
Rerun 30 Nov 2026 on main `a485a151` (wall time 20 s): the CSV is byte-identical (`cmp`).

Harm re-run (wall time 2 s; output not committed, last line `result: PASS` for `ind-ta-fw2`):
```
cd teams/02-data-b/filters
python3 -I -B run_harm.py --packs-dir <week-1 packs> --out-dir <scratch> --packs ind-ml-fw2 ind-or-fw2 ind-ta-fw2 ind-ta-sangraha-s
```
Language-check coverage (wall time under 1 s): `lang_id.load_config()` and `lang_id.judge("x", lang, None, cfg)` for
`ml`, `or`, `ta`; output `KeyError 'ml'`, `KeyError 'or'`, `KeyError 'ta'`.

## 6. Open

- Before corpus-v2: a pack rule or a written reason for each of the four packs (TSAI ruling, review of #1037).
- Gold for Malayalam, Odia and translated Tamil: each pack has one reader (`gold/gold_coverage.csv`).
- A native reader's OK for the stop-word lists.
