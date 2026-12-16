# Language labels of script-sharing packs (Week-3 task 5)

**Status: 24 Nov.** The Sanskrit reader check is done (9 rows, two readers; both flags confirmed, section 3.3), and the
Bengali rows are read (3 rows, one reader; one document is Assamese, section 3.3).
**Pending:** the Marathi (4) and Hindi (4) rows of `lang_label_review_sample.csv`, with their readers.
**v3 (26 Nov, #675):** the Sanskrit marker words are extended from grammar tables (section 3.4). The counts below are
from the v3 run: 1 more document flagged (Jain Prakrit in a Hindi pack), 1 fewer uncertain; the rest is unchanged.
**v4 (27 Nov):** sandhi spellings and a few more forms from the review of #842 (section 3.5); no count changes.

Task (Week-3 work order, task 5): "Check the language labels of script-sharing pairs (Hindi and Marathi, for example).
Flag each filter that drops over 20%." Owner: @keshavamurali. Scope as agreed with the lead (16 Nov): labels that are
wrong within one script, which D1 (script share) cannot see. Main check Devanagari (Hindi, Marathi, Sanskrit), plus
Assamese in the Bengali packs.

Every number and label below comes from a rule in the code (settings in `lang_label_config.json`) or from people: the
week-1 readers' `labels.csv`, the gold sets, the lead's shard audit, and the readers' check in section 3.3. So the check
re-runs unchanged on the full corpus.

## In short

- **No disagreement detected; this does not prove the labels are right.** 205,244 documents agree with their pack's
  language: 99.36% of the 206,571 judged documents, 97.77% of all 209,926. Not judged: 3,138 `short` and 217
  `other_script`. The marker words are consulted only when IndicLID disagrees with the pack, so a language that IndicLID
  absorbs into Hindi or Bengali cannot be flagged. The check catches 0 of the 6 same-script documents readers marked D1,
  and in `ind-sa-fw2` the 6 rows where IndicLID says Sanskrit but the v2 marker words said Hindi (4) or Marathi (2) all
  come out `agree` (with the v3 words, the markers have no vote on them). Counted the other way round (section 3.6,
  #674), documents where IndicLID agrees but the markers name another language: 4 of the 5,000 labelled, none marked D1,
  and 0 of the 6 same-script D1 documents. Of the judged documents that do not agree: 1,211 are `short_disagree` (too short to trust
  IndicLID, so unresolved), 113 uncertain, 3 flagged.
  2 of the flagged are in `ind-bn-sangraha-v`, where the marker words name Sanskrit in Bengali script; a Sanskrit
  reader confirms both (section 3.3). The third (v3) is in `ind-hi-sangraha-v`: not Hindi, but Jain Prakrit, which
  both signals call Sanskrit, as neither has a Prakrit class (section 3.4). 113 are uncertain; no pack has more than 0.3% uncertain. Of 7
  uncertain ones where IndicLID said Sanskrit, both Sanskrit readers find none Sanskrit alone (mixed pages or Hindi).
  Of 3 uncertain ones in `ind-bn-sangraha-v` where IndicLID said Assamese, the Bengali reader finds 1 Assamese.
- **No filter drops over 20%.** clean.py does not record which filter dropped a document, so the lead's shard audit
  (#523, `audit_v1.csv`) gives drop rates per pack. The highest is 9.82% (`ind-hi-sangraha-s`), so no single filter in
  any pack can be over 20%. Four packs have no shard (ml, or, ta-fw2, ta-sangraha-s); they were not cleaned, so their
  "drops" are not drops.
- **The check catches none of the 6 same-script documents readers marked D1** (rule in section 3.1). The lead's summary
  of why (17 Nov): IndicLID has no Kumaoni class and reads Vedic Sanskrit as Hindi. A finding about the tool, not
  something to tune away.
- **It flags none** of the 1,590 gold documents or the 4,987 reader-labelled documents without D1.

## 1. Data

| Set | What | Used for |
|---|---|---|
| CAP-1 packs | The tokenizer-sample parts (Part_1 and Heldout) of the 10 packs: 209,926 documents. The same files as the p1536 shards' raw input: all 44 Indic parts match the hashes in `teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json`, and #523 found every shard document in its raw part | the large run |
| Reader labels | `diagnosis/submissions/<pack>/*/labels.csv` of the 10 packs, on the 500-document diagnosis packs: 12,050 reader rows, 5,000 documents, 13 marked D1 | recall (D1 rows) and false flags (all other rows) |
| Gold | `gold/<pack>_gold.csv`: 1,590 documents, clean by definition | false flags |

Packs: `ind-hi-fw2`, `ind-hi-hplt`, `ind-hi-indiccorp`, `ind-hi-sangraha-s`, `ind-hi-sangraha-v`, `ind-mr-fw2`,
`ind-mr-sangraha-v`, `ind-sa-fw2`, `ind-bn-fw2`, `ind-bn-sangraha-v`.

## 2. Method

Each document gets two signals that do not depend on each other (`lang_id.py`):

1. **IndicLID-FTN**, AI4Bharat's fastText model for native-script text. Each paragraph is labelled on its own, with
   other scripts taken out, and the paragraphs vote, weighted by their letters. The model's own score is about 1.0 for
   almost every input, so the vote share is used as the confidence instead.
2. **Marker words**: frequent words of one language of the script and not of the others, for example आहे, आणि and मध्ये
   for Marathi against है, और and में for Hindi. The lists are in `lang_label_config.json`.

| Verdict | When |
|---|---|
| `short` | under 20 letters of the pack's script (as in D1): not judged |
| `other_script` | under half the letters in the pack's script: D1's case, not this check's |
| `agree` | IndicLID says the pack's language |
| `mislabelled` | IndicLID says another language with a vote share of 0.6 or more, **and** the marker words say the same language (both signals, as agreed with the lead) |
| `uncertain` | IndicLID disagrees, but the vote is split or the marker words do not confirm it |
| `short_disagree` | an `uncertain` document under 100 letters: too short to trust IndicLID |

Every document also gets `sign_letters`: counts of the letters that tell languages of one script apart (Assamese ৰ ৱ
against Bengali র, Marathi ळ, the avagraha ऽ ঽ, Vedic accents). They are evidence for readers, not part of the verdict.

IndicLID labels plain Hindi as Maithili (`mai_Deva`), so Maithili counts as Hindi; Hindi against its close dialects is
out of scope (lead, 16 Nov).

**v1 and v2.** v1 was fixed before any data was scored. Running it on the CAP-1 packs and debugging the code on its
flags showed four faults in the logic, fixed in v2 (17 Nov). No threshold was tuned on the labelled set; the vote share
(0.6) and the marker limits (3 hits, 2 times the next language) are v1's. The readers' check (section 3.3) confirms or
rejects these fixes.

| v1 fault | Effect on v1's results | v2 |
|---|---|---|
| Sanskrit endings (ः, म्) as markers | 3 documents in Hindi packs flagged as Sanskrit, with markers from those endings | endings removed; only Sanskrit words count |
| Repeated lines outvote the prose | repeated table lines decided the vote | a repeated paragraph counts once |
| IndicLID gives Bodo, Kashmiri or Dogri labels in Hindi packs | 1,278 uncertain in `ind-hi-indiccorp`, median 37 letters | such a label is no evidence on its own: the marker words decide; and a short disagreement is `short_disagree` |
| Sanskrit in Bengali script has no IndicLID class; its marker hits were split with Assamese, which also writes ৰ | the marker vote returned unknown | Sanskrit in Bengali script is a language of the check, and is compared together with Assamese as one marker group |

## 3. Results

### 3.1 What readers labelled (diagnosis packs)

| | Documents | Flagged `mislabelled` | `uncertain` |
|---|---|---|---|
| Gold | 1,590 | 0 | 0 |
| Reader-labelled, not D1 | 4,987 | 0 | 0 |
| Marked D1 by a reader | 13 | 0 | 0 |
| of which same-script (rule below) | 6 | 0 | 0 |

**Same-script rule:** a D1 document counts as same-script when at least 90% of its letters are in the pack's script
(`same_script_min_share`), so the readers' "wrong language" cannot be another script. The other 7 have 43% to 90% of
their letters in the pack's script, the mixed-script pages that D1 itself is for.

| Pack | Document | Readers who marked D1 | Pack's script | This check | IndicLID | Vote share | Marker words | Sign letters |
|---|---|---|---|---|---|---|---|---|
| ind-hi-hplt | ea08837da929d92e | 4 | 100% | agree | hin_Deva | 1.00 | hi | |
| ind-hi-sangraha-v | 086a0ded5e57ab37 | 1 | 100% | agree | hin_Deva | 0.62 | hi | mr ळ 1; sa ऽ 1 |
| ind-hi-sangraha-v | 4456ad657bbe6741 | 1 | 100% | agree | hin_Deva | 0.68 | hi | Vedic accents 18 |
| ind-hi-sangraha-v | e9d916f88e246a48 | 1 | 100% | agree | hin_Deva | 0.76 | hi | |
| ind-sa-fw2 | 7625ac472b005f22 | 1 | 95% | agree | san_Deva | 0.79 | unknown | |
| ind-bn-sangraha-v | 7160f28b914f8629 | 1 | 100% | agree | ben_Beng | 0.97 | unknown | as ৰ 2; bn র 53 |

The language each reader saw is in their notes, in `diagnosis/submissions/<pack>/<reader>/labels.csv`. The rule only
says the document is in the pack's script; it does not say a reader named another language for it, so some of the 6
may be marked D1 for another reason. With so few positives, recall cannot be measured. As the lead asked, the readers
check about 20 flags from the large run instead (section 3.3).

### 3.2 CAP-1 packs (the inputs of the p1536 shards)

| Pack | Docs | Judged | Agree | Mislabelled | Uncertain | Short, disagree | What IndicLID says on uncertain |
|---|---|---|---|---|---|---|---|
| ind-hi-fw2 | 14,393 | 14,313 | 99.99% | 0 | 1 | 0 | sa 1 |
| ind-hi-hplt | 8,840 | 8,821 | 100.00% | 0 | 0 | 0 | |
| ind-hi-indiccorp | 111,930 | 109,038 | 98.99% | 0 | 30 | 1,066 | ne 11, brx 11, mr 3, kas 3, sa 2 |
| ind-hi-sangraha-s | 8,368 | 8,113 | 97.93% | 0 | 23 | 145 | sa 16, ne 3, kas 3, brx 1 |
| ind-hi-sangraha-v | 14,831 | 14,808 | 99.72% | 1 (Sanskrit; reader: Jain Prakrit) | 40 | 0 | sa 38, doi 1, ne 1 |
| ind-mr-fw2 | 11,555 | 11,542 | 99.98% | 0 | 2 | 0 | hi 1, kok 1 |
| ind-mr-sangraha-v | 12,299 | 12,291 | 99.89% | 0 | 13 | 0 | hi 10, kok 2, sa 1 |
| ind-sa-fw2 | 5,963 | 5,945 | 100.00% | 0 | 0 | 0 | |
| ind-bn-fw2 | 11,317 | 11,279 | 100.00% | 0 | 0 | 0 | |
| ind-bn-sangraha-v | 10,430 | 10,421 | 99.94% | 2 (Sanskrit, Bengali script) | 4 | 0 | as 4 |
| **All** | **209,926** | **206,571** | **99.36%** | **3** | **113** | **1,211** | |

Not judged: 3,138 `short` (2,881 of them in `ind-hi-indiccorp`) and 217 `other_script`. Full tables:
`lang_label_tables.md`. Flagged IDs: `lang_label_mislabelled_ids.csv`.

The largest uncertain groups are "IndicLID: Sanskrit" in the Hindi packs (57) and "IndicLID: Hindi" in the Marathi packs
(11). In 36 of the 57, the marker words say Hindi (43 of 58 with the v2 words); in the rest they are too few to decide. In the Marathi packs the marker
words mostly say Marathi. So the two signals disagree, and which one is right is for the readers (section 3.3).

### 3.3 Reader check

`lang_label_review_sample.csv` lists 20 documents, picked by the `sample` step with a fixed seed: both `mislabelled`
ones, then `uncertain` ones spread over the packs. The `reader` column says who reads each one (by rule: Sanskrit when
Sanskrit is the pack's or the found language, otherwise the pack's language): 9 Sanskrit, 4 Marathi, 4 Hindi, 3 Bengali.
Readers fill `reader_says_lang` and `reader_note`. This section is updated as they come back.

**Sanskrit rows (20 Nov), two readers.** Reader 1 is @keshavamurali, who wrote this tool, reading from a sheet that
showed only the doc ID and text (no pack, no verdicts). Reader 2 is @riteshverma, who read the documents and checked each
answer against the text. Answers are copied word for word into
`lang_label_review_sample.csv` (`reader_*` and `reader2_*` columns).

| doc_id | pack | tool verdict | tool found | markers | reader 1 | reader 1 note | reader 2 | reader 2 note |
|---|---|---|---|---|---|---|---|---|
| `142fb046694e60a8` | ind-bn-sangraha-v | mislabelled | sa_Beng | sa_Beng | not read | reader does not read Bengali script | sa | Sanskrit in Bengali script: Varaha Purana ch. 7-8 verses, OCR noise, no Bengali prose |
| `f16cdf5da3420ff9` | ind-bn-sangraha-v | mislabelled | sa_Beng | sa_Beng | not read | reader does not read Bengali script | sa | Sanskrit in Bengali script: Sanskrit dictionary entries (Shabdakalpadruma style), a few vernacular glosses, OCR noise |
| `1b10d275569b1b07` | ind-hi-fw2 | uncertain | sa | hi | mixed | Sanskrit with Hindi translation | mixed | sa+hi: news article, each paragraph in Sanskrit then its Hindi original, about half each |
| `5d72213f39cd2ebf` | ind-hi-sangraha-s | uncertain | sa | unknown | hi | mostly meaningless. Just group of words. | hi | broken machine-translated Hindi dictionary etymology, no Sanskrit, very short |
| `bacb55d31f5b0653` | ind-hi-sangraha-v | uncertain | sa | hi | mixed | Mix of Sanskrit, Prakrit and Hindi | mixed | hi+sa+Prakrit: Hindi commentary on Jain karma theory with Sanskrit and Prakrit quotations |
| `13b7aafd962fdc0d` | ind-hi-sangraha-v | uncertain | sa | hi | mixed | Hindi, Sanskrit and Prakrit | mixed | sa+hi+Prakrit: Prakrit gathas with Sanskrit chhaya and commentary, then Hindi translation |
| `9f2118ef7416b3b3` | ind-hi-sangraha-s | uncertain | sa | unknown | hi | Hindi | hi | machine-translated Hindi title of a US court case, no Sanskrit, very short |
| `012f90897ae4728a` | ind-hi-sangraha-v | uncertain | sa | hi | mixed | Hindi with Apabhramsha bhasha | mixed | hi+Apabhramsha+sa: Hindi prose on poet Pushpadanta, long Apabhramsha footnotes, a few Sanskrit lines |
| `cce99d56f83fa14d` | ind-mr-sangraha-v | uncertain | sa | mr | mixed | Mix of Sanskrit, Prakrit or Apabhamsha and Hindi | mr | Marathi notes on Sanskrit metres, many Sanskrit metre names and quoted sutras |

- **The 2 flags:** reader 2 reads both as Sanskrit in Bengali script, as the tool found (`sa_Beng`). Reader 1 does not
  read Bengali script. So both flags are confirmed by one reader.
- **The 7 uncertain documents:** both readers read all 7 and agree on 6. They differ on `cce99d56f83fa14d`
  (reader 1 `mixed`, reader 2 `mr`). Neither reader calls any of the 7 Sanskrit alone, though IndicLID's vote said
  Sanskrit for all 7; the tool flagged none of them, because the marker words did not agree.
- Reader 2's notes: the IndicLID-Sanskrit documents in the Hindi packs are mostly mixed pages or broken
  machine-translated Hindi, not Sanskrit labelled as Hindi. Two (`5d72213f39cd2ebf`, `9f2118ef7416b3b3`) are short
  garbled Hindi that IndicLID called Sanskrit with a full vote. Requiring the marker words to agree kept them out of
  the flags.
- Both readers name Prakrit or Apabhramsha in Jain texts, which IndicLID has no class for (section 5).

**Bengali rows (24 Nov), one reader.** @sourav-dhar read the 3 rows from the raw text of the tokenizer-sample part (the
check's input). Answers are copied word for word into `lang_label_review_sample.csv` (`reader_*` columns, #793).

| doc_id | pack | tool verdict | tool found | vote share | markers | reader | reader note |
|---|---|---|---|---|---|---|---|
| `d116a11a80d694c6` | ind-bn-sangraha-v | uncertain | as | 0.5 | unknown | bn | Bengali verse in sadhu bhasha: a devotional yoga poem (the thousand-petalled lotus, the mind as a bee drinking its nectar), lines jumbled, OCR noise; Bengali grammar throughout, no Assamese forms |
| `9faa1216d9932ee4` | ind-bn-sangraha-v | uncertain | as | 0.508 | as | as | Assamese: Bible, 1 Thessalonians 5:1-12, Assamese grammar throughout, with verse numbers and cross-references, OCR noise; no Bengali |
| `80dd3165318f9018` | ind-bn-sangraha-v | uncertain | as | 0.5587 | unknown | mixed | Brajabuli+bn: Vaishnava songs by Govindadas on Radha's pride (mana), in Brajabuli, with Bengali raga headings and footnotes of variant readings; no Assamese |

- **One of the 3 is Assamese.** `9faa1216d9932ee4` is an Assamese Bible passage in the Bengali pack. IndicLID and the
  marker words both said Assamese; the tool kept it `uncertain` only because the vote share (0.508) is under 0.6. The
  pack has 4 uncertain documents, all "IndicLID: Assamese" (section 3.2); 3 were read.
- **The other two are not Assamese:** a Bengali verse in sadhu bhasha, and Vaishnava songs in Brajabuli with Bengali
  headings. Both have a few ৰ, which is no evidence on its own (Assamese writes those same words with it); the grammar
  decides.
- Brajabuli, the literary language of the Vaishnava songs, has no IndicLID class, like Prakrit and Apabhramsha
  (section 5). As the Sanskrit readers did for those, the reader marks it `mixed`.
- **Pending:** the Marathi (4) and Hindi (4) rows of `lang_label_review_sample.csv`, with their readers.

### 3.4 Sanskrit markers from grammar (v3, #675)

The v2 Sanskrit marker list has 21 prose words. In `ind-sa-fw2`, 62 reader rows (31 documents), mostly verse and stotras,
got no marker vote. v3 adds Sanskrit forms built from grammar tables, not picked from the corpus:

1. **Sanskrit side, from grammar** (`sa_paradigms.py`):
   - full declensions of tad, yad, etad, kim, sarva, anya, idam, asmad, yushmad;
   - 20 common thematic roots in present, imperfect, optative, imperative and future;
   - 7 atmanepada stems and 10 passive stems;
   - hand tables for अस्, कृ, दा, ज्ञा, श्रु;
   - a few perfect forms, absolutives, infinitives and indeclinables;
   - the anusvara spelling of every final म्.

   1,983 forms.
2. **Safety filter, from data** (`sa_marker_build.py`):
   - a form found in 2 or more of the 3,500 Hindi and Marathi diagnosis documents is dropped (74, for example ते, सा,
     ये, यदि, तथा);
   - plus a hand exclusion list with a reason each (`लिखत`, a Hindi noun).

   1,908 forms are kept, in `sa_marker_words.txt`.
3. The 21 v2 words stay unchanged. Thresholds and the rest of the method are as in v2.

The tables were drafted with AI (Claude) and reviewed by @keshavamurali. A second Sanskrit reader is asked to check them
(#675).

| | v2 | v3 |
|---|---|---|
| `ind-sa-fw2` reader rows with no marker vote | 62 (31 documents) | 20 |
| of those 62, now a Sanskrit vote | | 48 (24 documents) |
| `ind-sa-fw2` rows where the markers said Hindi or Marathi | 6 | 0 (no vote now) |
| Reader and gold scores (`lang_label_eval_summary.csv`) | | unchanged: no gold document flagged, D1 found 0 of 6 |
| CAP-1 packs: mislabelled / uncertain | 2 / 114 | 3 / 113 |
| Hindi-pack uncertain where IndicLID says Sanskrit: markers say Hindi | 43 of 58 | 36 of 57 |

The 20 rows still without a vote:
- 14 are left from the 62. Their documents are very short, mixed with Hindi (readers marked D3), or have a reader's
  D1. One is Vedic text whose `ळ` counts as a Marathi marker letter.
- 6 are the rows above, where the v2 markers said Hindi or Marathi.

The one new flag, `037a63321c3b687c` in `ind-hi-sangraha-v`:
- IndicLID says Sanskrit (0.91), and the markers now do too: 3 hits, all v3 forms that Prakrit spells the same way.
- Reader (@keshavamurali): **Jain Prakrit** (Ardhamagadhi prayers) with a line of Hindi. So the flag is right that
  the document is not Hindi, but the language it names is wrong.
- IndicLID has no Prakrit class, the same limit as the Kumaoni and Prakrit pages in section 3.1.

One more case: `b7d0ec485aed0bd6` (`ind-sa-fw2`; one reader D1, the other D3, mixed) now has a Sanskrit marker vote
(sa 70, hi 32; v2 a tie). Its verdict stays `agree`.

### 3.5 Sandhi spellings and review additions (v4)

From @riteshverma's review of #842:

1. **Sandhi spellings, by rule** in `sa_paradigms.py`:
   - a final -aḥ also as -o: ततो, नमो, सो, 247 forms. The r-stems पुनः and अन्तः (punar, antar) take -र् instead:
     पुनर्, अन्तर् (review on #855);
   - a final त् also as द्: तद्, आसीद्, 72 forms;
   - सः and एषः also as स and एष.
2. **More forms:**
   - the enclitics वाम् and एनम्, एनाम्, एनौ, एनान् …;
   - common words: एवम्, नमः, स्वयम्, कश्चित्, किञ्चित्, भवान्, भो, इत्यादि, उक्तम्.
3. **A hand KEEP list with reasons** in `sa_marker_build.py`. It holds करोति, खलु and कथं: every Hindi or Marathi
   document that contains them also has other Sanskrit marker hits, so they are quotes.
   - Not kept: किल, कदा, उत, चैव and वै. They also occur in Hindi or Marathi documents with no other Sanskrit hits
     (कदा in 4 such Hindi documents).

2,334 forms, 2,246 kept.

| | v3 | v4 |
|---|---|---|
| `ind-sa-fw2` reader rows with no marker vote | 20 | 18 |
| CAP-1 packs: flags, uncertain, every other count | | unchanged |
| Reader and gold scores | | unchanged |

The 18 rows (9 documents) left without a vote:
- they are short, mostly Hindi (sa against hi below 2:1), or have a reader's D1;
- or they are the Vedic text whose `ळ` counts as Marathi;
- or the markers gave Hindi or Marathi in v2.

Sandhi spellings do not change these. The marker-word list has likely reached its limit for this check.

**ASCII `:` as a visarga (#576), not added.**
- In the diagnosis packs, a `:` right after a Devanagari letter occurs in 88 of the 500 Sanskrit documents.
- It also occurs in 97 to 169 of 500 per Hindi or Marathi pack, where it is ordinary punctuation.
- Mapping it to ः changed no marker vote in any of the 4,000 Devanagari documents, so the check stays without it.

### 3.6 Hidden disagreements (#674)

The check reads the marker words only when IndicLID disagrees with the pack. `hidden` counts the other case: IndicLID
agrees with the pack, but the marker words name another language, outside the pack language's marker group
(`hidden_disagreement`). The marker vote already needs `marker_min_hits` and `marker_min_ratio`, so a named language
is a decided vote. Counts and IDs only: `lang_label_hidden_by_pack.csv`, `lang_label_hidden_ids.csv`.

On what readers labelled (`lang_label_labelled.csv`, v4 marker words, 5,000 documents in 10 packs):

| Pack | Documents | Hidden disagreements | Marked D1 | Same-script D1 | In gold | Markers say |
|---|---|---|---|---|---|---|
| ind-sa-fw2 | 500 | 0 | 0 | 0 | 0 | |
| ind-bn-sangraha-v | 500 | 4 | 0 | 0 | 1 | as 4 |
| the other 8 labelled packs | 4,000 | 0 | 0 | 0 | 0 | |

- **`ind-sa-fw2`: 0.** The 6 rows of the issue (IndicLID Sanskrit, the v2 markers Hindi 4 and Marathi 2) have no marker
  vote with the v3 and v4 words (section 3.4), so they no longer disagree. All 1,000 reader rows of the pack: markers
  `sa` 978, no vote 18, not judged 4.
- **`ind-bn-sangraha-v`: 4 documents** (8 reader rows), IndicLID `ben_Beng` at vote share 1.0, markers Assamese, from the
  letter ৰ (5 to 44 per document, against 130 to 433 র). No reader marked any of them D1, and `80199b73dc4150b0` is a
  gold document. As flags they would be 4 false flags by the readers' labels.
- **The 6 same-script D1 documents (section 3.1): 0 caught.** Their marker words say the pack's language (3) or have no
  vote (3), so this rule cannot find them either.

So the recall limit of section 5, as a number on the labelled set: the rule finds 0 of the 6 same-script D1 documents
and 4 documents readers did not mark D1. The marker words cannot see what IndicLID absorbs either.

**The CAP-1 packs are not counted here.** The per-document results of the run stay in its work folder (section 6). Run
`hidden --work-dir <the run step's work dir>` there; it fills `run_hidden` in the same CSV.

## 4. Filters that drop over 20%

From the lead's shard audit (#523, `audit_v1.csv`; `docs_raw` is the Part_1 part only):

| Pack | Raw | Dropped | Drop rate |
|---|---|---|---|
| ind-hi-sangraha-s | 8,280 | 813 | 9.82% (highest) |
| ind-te-sangraha-s | 4,782 | 363 | 7.59% |
| ind-te-fw2 | 5,997 | 327 | 5.45% |
| ind-bn-fw2 | 11,205 | 501 | 4.47% |
| ind-hi-hplt | 8,745 | 359 | 4.11% |
| ind-sa-fw2 | 5,908 | 241 | 4.08% |
| the other 12 cleaned packs | | | 3.42% or less |
| ind-ml-fw2, ind-or-fw2, ind-ta-fw2, ind-ta-sangraha-s | | | no shard: not cleaned |

**0 of 18 cleaned packs drop over 20%**, so no filter does. A filter's drops in a pack are at most the pack's drops. This
holds for every Indic pack, not only the script-sharing ones. All rows: `lang_label_filter_flags.csv`.

The step also reads a per-filter table (`pack, filter, docs_in, docs_dropped`) and, given the dropped doc IDs, counts
how many dropped documents this check found mislabelled. That stays unused until clean.py records the filter of each
drop.

## 5. Limits

- **IndicLID's label list** has no class for Kumaoni or other Pahari languages, nor for Sanskrit outside Devanagari, nor for
  Prakrit or Apabhramsha (found by both Sanskrit readers in Jain texts, section 3.3), nor for Brajabuli (found by the
  Bengali reader in Vaishnava songs, section 3.3).
  Hindi against its dialects (Maithili, Bhojpuri, Awadhi, Kumaoni) cannot be checked with it.
- **Short documents:** IndicLID is unreliable under about 100 letters. These are `short_disagree`, not flags.
- **Mixed documents** get one label per document; paragraph votes make them `uncertain`, not split.
- **Packs outside the 10 are not checked.** The Telugu reader in #618 (`rotation_varshith2000.md`) found Hindi
  (Devanagari) runs in `85c371eab86e00d1`, labelled `te`, in shard `ind-te-sangraha-v-train-000000`: five D3 rows,
  which the reader puts at about 15% of the document. This is mixing across scripts, not a script-sharing pair, so
  it is outside this check and the tool has not judged it. It shows that mixed-language documents reach the shards
  with a single label; a cross-script check per paragraph would be the follow-up.
- **The marker lists are ours**, written for this check and not yet validated by readers of each language. The Sanskrit
  list has whole words only since v2, so inflected Sanskrit has few of them. Lists of frequent forms from the Marathi
  and Sanskrit readers would make the marker signal theirs.
- **The same-script rule** (90% in the pack's script) counts documents a reader may have marked D1 for another reason.
  A D1 sub-code for "same script, other language" in the readers' labels would replace it.
- **Few positives:** 6 same-script documents by the rule. Recall is unknown.
  **Pending:** the Marathi and Hindi reader rows (section 3.3).
- The CAP-1 run includes the Heldout parts (about 1% of each pack); the shard audit's counts are Part_1 only.

## 6. How to run it

From `teams/02-data-b/audit`, with the IndicLID environment of `../romanised` (see its README, Part 2):

```bash
PY=../romanised/.venv-lid/bin/python
$PY -m unittest test_lang_label_check                       # 33 tests, made-up text, no model needed
$PY sa_marker_build.py                                      # v3: Sanskrit words from sa_paradigms.py (diagnosis packs)
$PY lang_label_check.py evaluate                            # reader labels and gold
$PY lang_label_check.py run --cap1-dir <Cap1-packs folder> --work-dir <scratch folder>   # about 11 minutes
$PY lang_label_check.py flag                                # audit_v1.csv, drop_threshold 0.20
$PY lang_label_check.py sample --work-dir <scratch folder>
$PY lang_label_check.py hidden [--work-dir <scratch folder>]    # #674, section 3.6; no model needed
$PY lang_label_check.py report
```

All settings, including `drop_threshold` and `same_script_min_share`, are in `lang_label_config.json`. Only counts,
labels and doc IDs are committed, never document text. The per-document results of the run stay in the work folder.

## 7. Files

| File | What |
|---|---|
| `lang_id.py` | the check for one document: both signals, the verdict and the sign letters |
| `lang_label_check.py` | the steps: evaluate, run, flag, sample, hidden, report |
| `lang_label_config.json` | languages, IndicLID labels, marker words, sign letters, thresholds, paths; the v2 changes are listed in it |
| `test_lang_label_check.py` | unit tests |
| `lang_label_labelled.csv`, `lang_label_eval_summary.csv`, `lang_label_d1_docs.csv` | section 3.1; one row per reader row (the readers' labels kept), and one per D1 document |
| `lang_label_by_pack.csv`, `lang_label_mislabelled_ids.csv` | section 3.2 |
| `lang_label_review_sample.csv` | section 3.3, for the readers |
| `lang_label_hidden_by_pack.csv`, `lang_label_hidden_ids.csv` | section 3.6 (#674) |
| `lang_label_filter_flags.csv` | section 4 |
| `lang_label_tables.md` | all tables, generated |
| `sa_paradigms.py` | v3: the Sanskrit grammar tables (pronouns, verbs, indeclinables) |
| `sa_marker_build.py`, `sa_marker_words.txt`, `sa_marker_words.csv` | v3: the Hindi/Marathi filter, the kept words (`markers.sa.words_file`), and every form with its counts and decision |

## 8. Lab 5 task 0: language truth (in progress)

The same check, extended for Lab 5 task 0 to every Indic pack and validation shard. The purity table (tools only) is in
8.1, the validation sets (d2) in 8.2, the readers' labels and the rule in 8.3. bn, te, the rest of ml and or's `both` rows come in a follow-up.

**What changed (v5, `_v5_changes` in the config)**

- **Every Indic pack and script.** gu, kn, ml, or, ta and te are added (`SCRIPT_RANGES`, `lang_script`, both
  models' label maps), so all 22 CAP-1 packs are checked. These six have no other language of their script in the
  check yet, so their purity questions are English-heavy text, other scripts and mixed text.
- **A second model, GlotLID v4** (`lid2_model`; source, revision, size, sha256 and licence in the config). It votes on
  the same paragraphs the same way and is reported in the `lid2_*` columns; it does not change the verdict.
  Maithili, Bodo, Dogri, Nepali and Konkani show as their own GlotLID rows; the 16 Nov rule (IndicLID's `mai` counts
  as Hindi) stays for IndicLID's column only (@shankarpandala, 28 Nov).
- **Per document:** `latin_share` (Latin letters over letters and combining signs, counted as `script_share` is) and
  `part` (Part_1 or Heldout).
- **#842 (@tanmays369):** `marker_vote` names a language only when that language reaches `marker_min_hits` on its own
  hits; the xfail markers in `test_marker_vote_group_total.py` are dropped.
- **Bengali marker words** from @sourav-dhar's list (#1012, `bn_marker_words.txt`). A missing words file is now an error,
  so this change merges after #1012.

**New tools**

| File | What it does |
|---|---|
| `reading_sheets.py` | Task 0 (c): one reading sheet per language, 50 random and 50 flagged documents (flagged by rule, and still flagged on the excerpt the reader sees), shuffled; the reader's sheet has no model output. A private key (not committed until the labels come back) holds each row's pack, part, reasons, both models' votes on the whole document and on the excerpt, and the SHA-256 of the excerpt. |
| `marker_candidates.py` | Task 0 (b): draft stop-word candidates for a language (frequent in every pack, by rule); the reader keeps or drops each word, and `words` writes the kept ones as a `words_file`. |
| `lid_compare.py` | IndicLID and GlotLID side by side per pack (agreement, cross-table). |
| `heldout_check.py` | Task 0 (d2): the check on a JSONL validation set, by default Team 5's heldout_v1 (Indic FineWeb-2 slices). |
| `*_marker_candidates.csv` | The ta, te, kn and ml candidates: words and document shares only. |

**How to run**

```bash
PY=../romanised/.venv-lid/bin/python     # fasttext, pyarrow (and openpyxl for the .xlsx sheets)
$PY lang_label_check.py --out-dir <dir> run --cap1-dir <Cap1-packs> --work-dir <work dir> [--packs <list>]
$PY reading_sheets.py --cap1-dir <Cap1-packs> --work-dir <work dir> --out-dir <private folder> --langs hi,bn,...
$PY lang_label_check.py --out-dir <dir> purity --work-dir <work dir>
$PY heldout_check.py                      # Team 5's heldout_v1 (d2)
$PY marker_candidates.py candidates --lang ta --cap1-dir <Cap1-packs>
$PY -m unittest test_lang_label_check test_lid2 test_task0 test_marker_vote_group_total
```

The run on all 22 packs (345,890 documents, both models) takes about 15 minutes on four processes.

### 8.1 Purity (tools only, 30 Nov)

`$PY lang_label_check.py purity --work-dir <work dir>` -> `lang_label_purity.csv` (per pack and part, then per
language). Each document gets one class, so the five add up to `docs`:

- `short`: under `min_letters` letters of the pack's script; `other_script`: under half its letters are;
- `both_say_pack`: IndicLID and GlotLID both say the pack's language;
- `both_say_other`: both name the same other language (candidates only: the full mislabelled rule also needs the
  marker words, `mislabelled_full_rule`, or a reader);
- `models_split`: anything else.

Not a class: `latin_heavy`, at least `sheets.latin_heavy_share` (0.25) of the letters are Latin (English-heavy or
romanised candidates; the readers set this line). `clean` = `both_say_pack` and not `latin_heavy`; `clean_pct` is
over all documents. These are the tools' numbers; the reading sheets (#1060) check them.

By language, Part_1 and Heldout together (345,890 documents; 336,886 clean,
97.40%):

| lang | docs | short | other_script | both_say_other | models_split | both_say_pack | latin_heavy | clean | clean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| hi | 158,362 | 3,133 | 136 | 47 | 1,718 | 153,328 | 1,136 | 152,346 | 96.20 |
| mr | 23,854 | 3 | 18 | 1 | 18 | 23,814 | 258 | 23,578 | 98.84 |
| sa | 5,963 | 0 | 18 | 0 | 0 | 5,945 | 375 | 5,588 | 93.71 |
| bn | 21,747 | 2 | 45 | 1 | 7 | 21,692 | 243 | 21,494 | 98.84 |
| gu | 23,357 | 0 | 126 | 0 | 0 | 23,231 | 343 | 23,003 | 98.48 |
| kn | 21,800 | 112 | 37 | 0 | 30 | 21,621 | 315 | 21,387 | 98.11 |
| ml | 19,161 | 0 | 66 | 0 | 0 | 19,095 | 327 | 18,834 | 98.29 |
| or | 34,012 | 0 | 91 | 0 | 0 | 33,921 | 468 | 33,537 | 98.60 |
| ta | 18,057 | 45 | 45 | 0 | 2 | 17,965 | 191 | 17,824 | 98.71 |
| te | 19,577 | 23 | 35 | 0 | 0 | 19,519 | 259 | 19,295 | 98.56 |

By pack:

| pack | docs | short | other_script | both_say_other | models_split | both_say_pack | latin_heavy | clean | clean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `ind-hi-fw2` | 14,393 | 0 | 80 | 1 | 9 | 14,303 | 464 | 13,919 | 96.71 |
| `ind-hi-hplt` | 8,840 | 0 | 19 | 0 | 1 | 8,820 | 285 | 8,554 | 96.76 |
| `ind-hi-indiccorp` | 111,930 | 2,881 | 11 | 8 | 1,492 | 107,538 | 110 | 107,446 | 95.99 |
| `ind-hi-sangraha-s` | 8,368 | 251 | 4 | 21 | 167 | 7,925 | 22 | 7,917 | 94.61 |
| `ind-hi-sangraha-v` | 14,831 | 1 | 22 | 17 | 49 | 14,742 | 255 | 14,510 | 97.84 |
| `ind-mr-fw2` | 11,555 | 0 | 13 | 0 | 3 | 11,539 | 147 | 11,405 | 98.70 |
| `ind-mr-sangraha-v` | 12,299 | 3 | 5 | 1 | 15 | 12,275 | 111 | 12,173 | 98.98 |
| `ind-sa-fw2` | 5,963 | 0 | 18 | 0 | 0 | 5,945 | 375 | 5,588 | 93.71 |
| `ind-bn-fw2` | 11,317 | 0 | 38 | 0 | 0 | 11,279 | 99 | 11,217 | 99.12 |
| `ind-bn-sangraha-v` | 10,430 | 2 | 7 | 1 | 7 | 10,413 | 144 | 10,277 | 98.53 |
| `ind-gu-fw2` | 23,357 | 0 | 126 | 0 | 0 | 23,231 | 343 | 23,003 | 98.48 |
| `ind-kn-fw2` | 7,916 | 0 | 32 | 0 | 1 | 7,883 | 134 | 7,780 | 98.28 |
| `ind-kn-sangraha-s` | 5,244 | 72 | 0 | 0 | 28 | 5,144 | 6 | 5,143 | 98.07 |
| `ind-kn-sangraha-v` | 8,640 | 40 | 5 | 0 | 1 | 8,594 | 175 | 8,464 | 97.96 |
| `ind-ml-fw2` | 19,161 | 0 | 66 | 0 | 0 | 19,095 | 327 | 18,834 | 98.29 |
| `ind-or-fw2` | 34,012 | 0 | 91 | 0 | 0 | 33,921 | 468 | 33,537 | 98.60 |
| `ind-ta-fw2` | 6,824 | 0 | 27 | 0 | 0 | 6,797 | 95 | 6,726 | 98.56 |
| `ind-ta-sangraha-s` | 4,372 | 43 | 0 | 0 | 2 | 4,327 | 8 | 4,325 | 98.92 |
| `ind-ta-sangraha-v` | 6,861 | 2 | 18 | 0 | 0 | 6,841 | 88 | 6,773 | 98.72 |
| `ind-te-fw2` | 6,056 | 0 | 29 | 0 | 0 | 6,027 | 156 | 5,898 | 97.39 |
| `ind-te-sangraha-s` | 4,829 | 21 | 0 | 0 | 0 | 4,808 | 2 | 4,806 | 99.52 |
| `ind-te-sangraha-v` | 8,692 | 2 | 6 | 0 | 0 | 8,684 | 101 | 8,591 | 98.84 |

`both_say_other` is 49: the 47 named in the 30 Nov post (40 Sanskrit, 6 Marathi, 1 Assamese) plus 2 where both
models give a label outside the check's languages (one Dogri, one Kashmiri, both in hi packs). Their IDs and both
models' labels are in `lang_label_both_say_other_ids.csv` (no text). Their verdicts: 29 `short_disagree` (too few
letters to trust a disagreement), 19 `uncertain` (the marker words do not back the models) and 1 `mislabelled`. The
other 2 `mislabelled` documents (bn-sangraha-v) are Sanskrit in Bengali script by the as / sa_Beng marker group:
IndicLID says Assamese, the marker words Sanskrit, GlotLID Bengali. Readers decide them. Heldout alone:
`level` = lang, `part` = Heldout in the CSV (3,346 documents).

### 8.2 Validation sets (d2)

**Team 5's `heldout_v1`** (`teams/05-architecture/heldout_v1/data/heldout_v1.jsonl`, sha256 `21c6e4b2…12bb`, as in
its manifest). `heldout_check.py` judges the 356 documents of its 11 FineWeb-2 test slices (`fw2-<lang>-test-NNN`)
against the slice's language, with both models; the 703 English, maths, science and code documents are skipped.
Punjabi (Gurmukhi) was added to the check for its `pa` slice (no CAP-1 pack is Punjabi).
-> `heldout_v1_lang.csv` (one row per document: IDs, codes and shares only) and `heldout_v1_purity.csv`.

| slice | docs | other_script | both_say_other | models_split | both_say_pack | latin_heavy | clean_pct |
|---|---:|---:|---:|---:|---:|---:|---:|
| as | 20 | 0 | 0 | 0 | 20 | 0 | 100.00 |
| bn | 27 | 0 | 0 | 0 | 27 | 1 | 96.30 |
| gu | 31 | 0 | 0 | 0 | 31 | 0 | 100.00 |
| hi | 34 | 1 | 0 | 0 | 33 | 1 | 97.06 |
| kn | 38 | 0 | 0 | 0 | 38 | 2 | 94.74 |
| ml | 30 | 1 | 0 | 0 | 29 | 1 | 96.67 |
| mr | 38 | 0 | 0 | 0 | 38 | 0 | 100.00 |
| or | 53 | 0 | 0 | 0 | 53 | 0 | 100.00 |
| pa | 27 | 1 | 0 | 0 | 26 | 1 | 96.30 |
| ta | 37 | 0 | 0 | 0 | 37 | 0 | 100.00 |
| te | 21 | 0 | 0 | 0 | 21 | 0 | 100.00 |
| all | 356 | 3 | 0 | 0 | 353 | 6 | 98.31 |

Every judged document (353 of 356) is in its slice's language by both models; no slice has a document that both
models call another language, and none is split. The 3 `other_script` documents (hi, ml, pa) are more than half
Latin letters, and with 3 more Latin-heavy ones (1 bn, 2 kn) they are the 6 under `clean`: 350 of 356 (98.31%).

**Our packs' Heldout parts** (the input of Data A's validation shards) are the `part` = Heldout rows of
`lang_label_purity.csv`: 3,249 of 3,346 clean (97.10%), against 97.40% for Part_1; 0 documents that both models
call another language (Part_1: 49); Latin-heavy 1.29% (Part_1: 1.13%); short 37 (Part_1: 3,281). Train and
validation show the same picture, with no fault only in one of them. Data A's shards themselves are checked when
their paths are out; Team 9's sets (#929) after that.

### 8.3 Readers' labels (task 0 c), the rule, and the stop words

**Returns on #1060** (by Tue 1 Dec, 9 PM IST, plus te, the rest of ml and or's confirmed rows that came that
night: added on 2 Dec) (`reader_tables.py`; the returned files and the sheet keys stay private,
only IDs, codes and counts are committed). A row is used when its row and doc_id match the key and its language is
one code; the tools are run again on the excerpt the reader saw, with today's config, and the excerpt's SHA-256 is
checked against the key.

| Sheet | Reader | Method | Rows used | Random rows in the pack's language (95% CI) |
|---|---|---|---:|---|
| hi | @riteshverma | machine-assisted, reader-checked | 100 | 50/50 (92.9 to 100) |
| hi | @mittalutkarsh (second reader) | human | 50 (rows 1 to 50) | 22/22 (85.1 to 100) |
| sa | @rjvim | machine-assisted, reader-checked | 100 | 49/50 (89.5 to 99.6) |
| kn | @keshavamurali | human | 100 | 50/50 (92.9 to 100) |
| ta | @truesrini | human | 100 | 50/50 (92.9 to 100) |
| ml | @umeshnmenon | machine-assisted, reader-checked | 100 | 49/49 (92.7 to 100) |
| or | @nitinranjansharma | human | 98 | 50/50 (92.9 to 100) |
| te | @oddjoker91 | human | 100 | 50/50 (92.9 to 100) |

- **Not reader-checked:** bn (@sourav-dhar could not read in time and asked for tools only), mr and gu (no
  reader). Per the lead (#1060, 1 Dec), these are reported with the tools only (8.1).
- **or:** 49 rows used `both` as the language; @nitinranjansharma confirmed on #1060 that `both` means Odia mixed
  with English, so they were converted as proposed there (`mostly_english` no: `or` + `en`; yes: `en` + `or`). Two
  rows stay out: row 6 (`mostly_english` unclear) and row 39 (empty).
- **ml:** @umeshnmenon said he asked ChatGPT for the language shares, so his sheet is marked machine-assisted,
  reader-checked, like @riteshverma's and @rjvim's (config `readers.method`), and left out of the line fits.
- **Two readers, same rows** (`task0_reader_agreement.csv`): on hi rows 1 to 50, @mittalutkarsh and @riteshverma agree
  on the language in 50 of 50, on mixed_with in 49, on mostly_english and romanised in 50.

**What the readers show** (`task0_reader_summary.csv`, `task0_confusion.csv`):

- **Purity.** Every human reader puts all, or all but one, of the random rows in the pack's language, at or above the
  tools' own share (both models say the pack's language on 95 to 100% of the same rows). The packs are as pure as the
  tools said, or purer: the tools' misses are mostly labels outside the check: IndicLID's `other:brx_Deva` on 8 of
  @riteshverma's 90 Hindi rows and `other:sat_Olch` on 6 of the 90 Kannada rows, and GlotLID's Tulu
  (`other:tcy_Knda`) on 9 Kannada rows.
- **Flagged rows.** Readers put about 80 to 90% of the flagged rows in the pack's language anyway (hi, kn, ta, sa,
  or); in te 54% and ml 34%, where many flagged rows are mostly English. The flags find the odd documents, but most
  flagged documents are fine.
- **Tools vs reader** (rows the reader puts in an Indic language): IndicLID names the reader's language on 79 to 100%
  of rows, GlotLID on 78 to 100%, the marker words on 93 to 100% of the rows where they vote.
- **Hindi dialects.** @riteshverma names Bhojpuri (3), Rajasthani (2) and Braj (1) where the models say Hindi: out
  of scope by the 16 Nov rule (dialects count as Hindi).

**The English line** (`task0_english_line.csv`, human sheets only, 447 rows). The flag line of 0.25 Latin letters
catches nearly every mostly-English document (recall 98%) but only 24% of what it flags is mostly English to a
reader. The best F1 is at 0.5 (precision 50%, recall 77%). Even there, much of the Latin text is romanised Indic or
English menus around Indic text, so the tools alone should not relabel these documents as English.

**The rule** (`lang_label_check.py rule`, thresholds in `rule` of the config; `task0_rule_check.csv` checks it on the
readers' rows):

| Action | When | Readers agree |
|---|---|---|
| relabel to X | both models name the same other language X of the check | 4 of 4 |
| keep_latin_heavy (kept, tagged) | at least 0.5 of the letters are Latin | human readers: 34 of 66 mostly English, 31 in the pack's language |
| keep | everything else | 357 of 375 (95.2%) in the pack's language |

Nothing is dropped on language alone: on rows the check calls `other_script`, readers put about half in the pack's
language (54 of 112). On all 345,890 documents (`lang_label_rule_by_pack.csv`; IDs in `lang_label_rule_ids.csv`): 47
relabelled (40 sa, 6 mr in hi packs and 1 sa in mr; 1 as in bn), 616 kept as Latin-heavy, the rest kept. Every pack
keeps at least 99.75% of its documents.

**Stop words** (task 0 b). The ta (@truesrini, 64 words), kn (@keshavamurali, 59 words) and ml (@umeshnmenon, 53
words) reviews are in `ta_marker_words.txt`, `kn_marker_words.txt` and `ml_marker_words.txt`, wired in as
`markers.ta`, `markers.kn` and `markers.ml`. The six kn and ta packs
were run again with them (39,857 documents): no verdict changes, and the marker words now vote for the pack's
language on 20,623 of 21,800 kn documents (94.6%) and 17,210 of 18,057 ta documents (95.3%; before, they had no
words and voted `unknown`). On the readers' rows the kn and ta marker words name the reader's language on every
row where they vote (61 kn, 66 ta), and the ml words on 56 of 57. The ml pack was run again with its words too
(19,161 documents): no verdict changes, and the marker words vote Malayalam on 18,096 (94.4%). The te review is
not back.

### 8.4 Task 0 (d), (d2), (e): per pack, train vs validation, code-mixed and romanised text

Made by `lang_label_check.py task0 --work-dir <run docs>` and `lang_label_check.py thresholds`.

**(d) Per pack** (`task0_pack_report.csv`). Each document gets one class, in this order, and the class decides the
action (the rule of 8.3, `lang_label_check.rule_action`):

| Class | When | Action |
|---|---|---|
| another_language | both models name the same other language X of the check | relabel to X |
| english_heavy | at least `rule.latin_heavy_share` (0.5) of the letters are Latin | keep, tagged `keep_latin_heavy` |
| short | too few letters of the pack's script to judge | keep |
| other_script | under half the letters are in the pack's script (and under 0.5 Latin) | keep |
| models_split | the two models do not both say the pack's language | keep |
| mixed_en | both say the pack's language, at least `rule.mixed_latin_share` (0.05) Latin letters | keep |
| claimed | both say the pack's language, less Latin | keep |

Over all 345,890 documents: 89.80% claimed, 8.53% mixed_en (so 98.33% in the claimed language), 0.94% short,
0.51% split, 0.18% English-heavy, 0.02% other script, 0.01% another language (the 47). Per pack the claimed
language (claimed + mixed_en) runs from 94.71% (`ind-hi-sangraha-s`) to 99.91% (`ind-te-sangraha-v`). The CSV has
every class's count and share per pack, the action counts, and, where a sheet came back, the readers' share of
random rows in the pack's language and mixed with English (the other languages are "not reader-checked").

**mixed_en is an upper bound.** The 0.05 line is the readers' best F1 for "a sentence or more of English"
(`task0_mixed_line.csv`, human sheets: precision 85%, recall 96%; it was 0.02 on the sheets back by 9 PM, and moved
to 0.05 with te and or's converted rows), but it also counts English menus, dates and site names. The readers' own
share of random rows is hi 0%, te 6%, or 6%, sa 10%, ta 14%, kn 16% (ml 4%, machine-assisted), against up to 25%
from the tools (`ind-hi-hplt`; the other fw2 and sangraha-v packs 4.5 to 18.5%, the sangraha-s packs under 1%).

**(d2) Validation.** Every validation document has a label: Team 5's `heldout_v1` in `heldout_v1_lang.csv` (8.2),
and our packs' Heldout parts, the input of Data A's validation shards, in `task0_heldout_labels.csv` (3,346
documents: pack, doc_id, claimed language, class, action and the resulting label, with both models' and the marker
words' votes). `task0_train_vs_validation.csv` puts Part_1 next to Heldout for every pack and class, with a
two-proportion z-test: 4 of 154 differ at p < `rule.train_validation_p` (0.01), close to what chance gives at
that line. All four are small counts in the small sangraha-s Heldout parts: `ind-hi-sangraha-s` short 7 of 88
(train 238 of 8,280) and English-heavy 1 of 88 (train 8 of 8,280), and `ind-ta-sangraha-s` short 2 of 36 (train 36
of 4,336) and so claimed 33 of 36 (train 4,265 of 4,336). No fault shows up in validation that is not in train; the 47 relabels are all in Part_1. Data A's shards
themselves are checked when their paths are out (Team 9's sets after that).

**(e) Code-mixed and romanised text.**

- **Code-mixed with English** (an Indic document with English sentences): kept in its pack and counted as
  `mixed_en`; it is the pack's language by both models, and the readers put it there too. The share is reported per
  pack, with the readers' estimate beside it.
- **Mostly English** (at least 0.5 Latin letters): kept and tagged `keep_latin_heavy`, not moved. Human readers call
  34 of 66 such rows mostly English and 31 the pack's language; romanised Indic and English menus around Indic text
  look the same to a Latin count.
- **Romanised Indic** (an Indian language in Latin letters): readers marked 18 rows (sa 6, te 4, kn 3, ml 2, ta 2,
  hi 1), at Latin shares of 0.10 to 0.95, 10 of them at 0.5 or more. The two models vote on the pack's script only, so they
  cannot see romanised text; it lands in `english_heavy` or `mixed_en` and is tagged, not relabelled. Romanised text
  is capped by task 3 (#1041), which labels it on the shards.
- **Another Indic language inside a document** (readers' `mixed_with`: ml 31, te 25, hi 17, kn 12, sa 6, ta 5, or 5): the
  document keeps its main language; only a document both models put in another language is relabelled.

**Thresholds** (`task0_thresholds.json`): every threshold task 0 uses, its value, what it decides and where it comes
from (15 entries), plus the two models' files and the SHA-256 of every marker-word file. It is written from
`lang_label_config.json`, which the code reads, and `test_task0` checks the two agree, so a rerun with the same
config and models repeats every table here.
