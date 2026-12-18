# Run report: Training Data: Indian-language and Code-adjacent Text (first draft)

**Date:** 11 Dec 2026
**Owner of this section:** Data B, with Evaluation for "Indian-language share and the romanised cap"
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. Each part ends with the files on `main` that its text
cites. The review record after the section is for the pull request only.

---

## Training Data: Indian-language and Code-adjacent Text

### Sources and language checks

Data B (the team for Indian-language and code-adjacent data) listed the public sources of its lanes. The
Indian-language lane draws on FineWeb-2, Sangraha, IndicCorp v2 and HPLT. The Hindi HPLT pack is not in corpus v1.
The code-adjacent lane draws on CommitPackFT, a public set of Kaggle notebooks, and Stack Exchange posts.

**The source list.** The source list has one row per pack. Each row gives the dataset, a pinned revision, the files,
the size, the licence and whether the dataset is gated. Its file lists name every file with its size. They also give
its sha256 where the source publishes one. A downloader works from these lists, and anyone can check a downloaded file
against them. Data B made the list from the dataset hosts' records and downloaded nothing to make it.

**Licences.** Data B checked each candidate Indian-language source against the lab's licence rule of mid-November
2026 (#461). That rule allowed permissive licences, CC-BY-SA with attribution, and text from gpt-oss. It left out
non-commercial, no-derivatives and unlicensed sources. It also left out text from closed models and from Llama models.
Data B marked each source In or Out, with the reason. For example, it marked XL-Sum and Samanantar Out because their
licences are non-commercial. On 28 Nov 2026, TSAI ruled that non-commercial (NC), no-derivatives (ND) and unstated
licences are allowed for all data. The In and Out marks in Data B's source file still follow the earlier rule.
Post-training (the team that keeps the lab's licence table) has the final say on each licence.

**Languages that corpus v1 lacked.** Corpus v1 had little or no text in some scheduled languages whose scripts the
tokenizer covers. At TSAI's request of 2 Dec 2026, Data B listed sources for these languages. Punjabi and Assamese
came first, then Nepali, Maithili, Konkani, Dogri, Bodo and Manipuri. Data B estimated their tokens from the hosts'
records and a small sample, without a download. It then asked TSAI to approve the packs in groups, by name and size.
TSAI approved the first group, the Punjabi and Assamese packs, on 6 Dec 2026 (#1223). Data B held back the
small-language packs with many Latin letters until a reader checks them. It also held back the unverified part of
Sangraha, which its makers did not check.

**Supply and caps.** Data B gave the unique tokens of each Indian language, before any repeats, from Data A's
estimates (#959). The Indian-language supply staged for corpus v1 is [number: waiting for TSAI] tokens. At the read limit
that TSAI set, this is short of the Indian-language share of a Stage 1 of [number: waiting for TSAI] tokens. Data B then set a cap for each source for the first
[number: waiting for TSAI] tokens of training. Each lane gets the share that TSAI set. Inside a lane, every source is
read the same number of times, up to the read limit. A cap does not move a shortfall to another source: the file
reports it. A source that TSAI has not approved for download gets no tokens.

**Language labels.** Some Indian languages share a script. Hindi, Marathi and Sanskrit share Devanagari, and Bengali
and Assamese share the Bengali script. A pack can then hold text in another language of its script, and a script
check cannot see it. Data B built a check with two signals that do not depend on each other. The first signal is a
language-identification model for Indian scripts. The second is a list of marker words for the languages that share a
script. A second model joined the check later. The check covers every Indian-language pack of the tokenizer sample
and the held-out documents.

Native readers then read random and flagged documents of each language. Their sheets did not show the tools' output.
Some readers used a machine to help and then checked its answers, and Data B marks their sheets so. Readers put all, or all but one, of the random documents of each language in the pack's language. The packs were as
pure as the tools said, or purer. Data B then set a rule. The check relabels a document only when both models name
the same other language. It keeps a document that is mostly Latin letters, with a tag. It never drops a document on
language alone. The training and held-out parts show the same picture. Readers also chose the marker words for
Kannada, Tamil and Malayalam. Bengali, Marathi and Gujarati had no reader in time, so the tools alone report them.

**Translated text.** The synthetic part of Sangraha is text that a model translated from English. Native readers rated
samples of it for Kannada, Tamil and Telugu on TSAI's rubric. A second reader rated some of the same documents,
to check that the readers agree. No language reached both the quality bar that Data B proposed (#216) and TSAI's
agreement bar, as of 15 Nov 2026. Hindi had no ratings. On 28 Nov 2026, TSAI ruled that the translated Sangraha packs
count inside the Indian-language share (`mix/indic_share_v2.md`, `supply/supply_v1.md`).

Evidence on `main`:

- `teams/02-data-b/supply/source_list_v1.md`: the source list of the Indic and code-adjacent lanes, with pinned
  revisions, files, sizes and licences.
- `teams/02-data-b/supply/new_langs_v1.md`: sources for the scheduled languages that corpus v1 lacked (#1223).
- `teams/02-data-b/supply/supply_v1.md`: unique tokens per Indian language.
- `teams/02-data-b/supply/caps_1t_v1.md`: the per-source caps for the first [number: waiting for TSAI] tokens (#1406).
- `teams/02-data-b/indic_sources_v1.md`: new Indic sources and the licence decision for each, under the rule of
  mid-November 2026.
- `teams/10-post-training/licences/licence_table.md`: TSAI's ruling of 28 Nov 2026 on NC, ND and unstated licences.
- `teams/02-data-b/audit/lang_label_check.md`: the language labels of packs that share a script, with reader checks.
- `teams/02-data-b/translation/quality_v1.md` and `agreement_v1.md`: native readers rate the translated text.

### Cleaning rules and reader checks

Data B wrote cleaning rules for defects such as hidden characters and words cut before a vowel sign. Data A's
pipeline runs the Data B rules of its cleaning spec, each only on the packs where readers found its defect. Some
rules stay out of the spec, and the later rules for invisible spaces wait for readers (see Limitations).

Data B and Data A tested each rule on the gold set of the packs that it acts on. A gold set holds documents that two
readers marked clean, so a rule that changes or drops one of them harms good text. No Data B rule acts on the
Malayalam, Odia and two Tamil packs. These packs had no shard yet, and TSAI ruled that they pass into corpus v1 with
the universal rules only (#1037). In the harm check of cleaner v1.5, one
rule, `DB-C6-001`, changes some gold documents of one Telugu pack.

At Gate 3, native readers checked samples of most of the cleaned Indic shards. Data B compared the reported defects
with the raw text and found that most were already present in the source. The audit found rules that harmed
valid text. One removed Sanskrit verse numbers, and [#767](https://github.com/theschoolofai/era-v5-lab/pull/767)
fixed it. Another deleted a valid list from a Bengali tutorial. TSAI switched that rule off in cleaner v1.5, the
cleaner that the data run pins ([#1590](https://github.com/theschoolofai/era-v5-lab/pull/1590), 7 Dec 2026).

Evidence on `main`:

- `teams/02-data-b/indic_rules/README.md` and `rules_status.md`: the Indic rules handed to Data A for cleaning spec v1,
  and the status of each medicine.
- `teams/02-data-b/filters/README.md`, `filters/medicine.md` and `filters/harm_*.md`: the Indic-aware filters, with a
  harm result for each pack on its own gold set.
- `teams/02-data-b/gold/` and `teams/02-data-b/readers.md`: the gold sets per pack and language, and the readers.
- `teams/02-data-b/audit/gate3_indic.md`: the Data B summary of the Indic shards at Gate 3.
- `teams/02-data-b/audit/day_D4_*.md`, `day_D5_*.md` and `day_D6_*.md`: the daily reader audits of the sample shards
  (#568).
- `teams/02-data-b/audit/rotation_*.md`: the rotation members' checks.
- #1590: cleaner v1.5 switched off the Data B rule `DB-C5-007`, which deleted a valid Bengali bullet list.
- `teams/01-data-a/spec_v1_5/clean.py`: the cleaner that the data run pins, with the packs of each rule (`SCOPE`) and
  the rules switched off (`DISABLED_RULES`).
- `teams/01-data-a/jobs/logs/2026-12-07-v15-preflight/harm_summary_v1_5.csv`: the harm check of cleaner v1.5 on each
  pack's gold set.

### Script safety

Indian scripts carry meaning in small marks that a cleaning step can break without anyone noticing.
The zero width joiner (ZWJ) and the zero width non-joiner (ZWNJ) are invisible characters that decide how a consonant cluster looks.
A joiner after a virama gives a half form or a visible virama, so removing it changes the written word.
The visarga and the nukta are also part of the spelling.
Data B tested the Indian-language cleaning rules of the first spec against these marks, and counted the marks in the first token shards.

#### Rules on the marks

Each Indian-language rule must leave the text in Unicode normalisation form C (NFC), and must not apply the stronger NFKC form.
Rules that add a ZWJ by design stayed out of the first cleaning spec, because TSAI kept the joiner check of Gate 2 for it.
TSAI also ruled on 5 Nov 2026 that a visarga used as a colon is clean text.
So no rule converts between a visarga and a colon, in either direction.
TSAI's review on [#240](https://github.com/theschoolofai/era-v5-lab/pull/240) took out every rule that made this change ([rules README](../../02-data-b/indic_rules/README.md)).
Neither kind of rule is in cleaner v1.5, the cleaner that the run of record pins.
In some other rules, Data B took the visarga out of the signs that the rule deletes or joins to the word before.

#### Tests on every rule

Data B's tests run each Indian-language rule of the first spec on made-up text in the rule's own language.
A rule fails if a word that it keeps loses or gains a joiner, or if a text that it fixes is no longer NFC.
It also fails if the number of nukta signs changes, or if a second run changes the text again.
All [number: waiting for TSAI] rules of the first spec passed on 6 Nov 2026 ([rule tests](../../02-data-b/indic_rules/test_indic_rules.py)).
Data B also tried the tests on made-up rules, some broken on purpose, and the tests caught each broken one.
Most rules found nothing to fix in the made-up text, so for those rules the tests show little.

#### Counts in the first token shards

For Gate 3, Data B compared the first Indian-language token shards with the raw text that they came from.
The shard text was decoded with the frozen tokenizer p1536 for this comparison.
Cleaning removed no ZWJ or ZWNJ from the text that it kept ([Gate 3 summary](../../02-data-b/audit/gate3_indic.md), [#523](https://github.com/theschoolofai/era-v5-lab/pull/523)).
The ZWJ that were missing went out with a link line at the end of a page, which a rule removes on purpose.
A second count, made with separate code, gave the same result ([#653](https://github.com/theschoolofai/era-v5-lab/pull/653)).
Cleaning also kept every visarga in the kept text ([#576](https://github.com/theschoolofai/era-v5-lab/pull/576)).
An earlier cleaning run of a sample had turned the visarga into an ASCII colon ([#566](https://github.com/theschoolofai/era-v5-lab/pull/566)).
The shards came from a later run without that step.

#### The cleaner of the main run

Data A traced each change to a joiner by the cleaner, one rule at a time ([trace](../../01-data-a/jobs/logs/2026-12-05-raw-byte-chars/README.md)).
The trace ran cleaner v1.3 on every document with a joiner in the Indian-language and code-adjacent packs of tokenizer sample v0 ([#1463](https://github.com/theschoolofai/era-v5-lab/pull/1463)).
No rule removed a joiner on its own, and no rule added one.
The Indian-language rules of cleaner v1.5 are the same code as in the traced cleaner, v1.3 ([trace](../../01-data-a/jobs/logs/2026-12-05-raw-byte-chars/README.md), the table of cleaners).
Cleaner v1.5 also switches off Data B's rule `DB-C5-007` ([#1590](https://github.com/theschoolofai/era-v5-lab/pull/1590)).

#### Reader checks

Rotation members checked single shards for script damage, by code point or by reading ([Gate 3 summary](../../02-data-b/audit/gate3_indic.md), section 3).
They found no damage to joiners.
In the reader audit, the only rows about missing joiners were words that the raw text already wrote without a joiner.

#### Name lists for KE2

The service that supplied the Hindi, Sanskrit and Marathi names for KE2 dropped every joiner from them.
Data B read each name again from the Wikidata API, which keeps the joiners, and put them back ([#1409](https://github.com/theschoolofai/era-v5-lab/pull/1409)).
No other character changed.
The Marathi names still wait for a Marathi reader, and the lab does not use them until one has checked them ([name lists](../../02-data-b/mix/ke2_names_misspell_hi_sa_mr_v1.md)).

#### Limits

The shard counts cover the sample shards of Gate 3, not the shards of the main run.
Most Indian-language packs held few or no joiners in the sample, so the counts test joiners mainly in Hindi text.
A joiner that leaves with removed text is counted, not judged. Readers judged removed text only in the documents that they read.
The packs added after sample v0 were measured only in part by the trace.
Cleaner v1.5 has no Data B rule that removes the zero width space from Hindi text.

Evidence on `main`:

- `teams/02-data-b/filters/README.md`: the tests check that no filter adds or removes a ZWJ or ZWNJ, and that the
  code uses NFC only, never NFKC.
- `teams/02-data-b/indic_rules/README.md`: the kinds of harm each rule is checked for, among them a text that is no
  longer NFC.
- `teams/02-data-b/audit/rotation_*.md`: the rotation members' code-point checks of script damage, with a reader check.
- `teams/02-data-b/mix/ke2_names_misspell_hi_sa_mr_v1.md`: the KE2 name lists, and the Marathi rows that wait for a reader.
- #1409: restores the ZWJ and ZWNJ that a query service dropped from the KE2 name lists.

### Indian-language share and the romanised cap

**The 8% share.** TSAI decided on 16 Nov 2026 that Indian-language text in its own script is a fixed 8% of every
training batch. Gate 3 confirmed it on 21 Nov 2026. The lab has no data selector, so the share holds in each batch, not only on average.

**The split across languages.** Data B split the 8% across the Indian languages of corpus v1. Each language gets a
floor of [number: waiting for TSAI] points of the 8%. The rest is shared in proportion to each language's tokens in
the cleaned training shards. Data B proposed the floor on 16 Nov 2026, on the sample shards, where a split by tokens
alone mostly counted packs, not languages. The floor keeps every language with clean text in every batch, even a
language with only one pack.

TSAI ruled on the split on 28 Nov 2026. The translated Sangraha packs count inside the 8%. The floor
stays, as Data B wrote it. Only the packs staged for corpus v1 count. Data B then ran the split again on the corpus v1 training shards,
on 30 Nov 2026. Every shard file matched the sha256 in its manifest. Hindi gets the largest share, and the other
languages are close to each other in size. The split counts training shards only, because it is for training
batches.

**Romanised text and its cap.** Romanised text is an Indian language written in Latin letters. TSAI capped it at 1% of
the tokens of each language. The cap is a ceiling, not a target, and no romanised text is created to reach it. TSAI
also set the rules for the cap:

- The cap applies to the training corpus, and it is measured in tokens.
- A document counts as romanised when most of its words are romanised. A native-script article with one romanised
  heading stays a native document.
- When a language is over the cap, the cap drops whole romanised documents, chosen at random with a fixed seed.
  The cap itself transliterates nothing and cuts no passage out of a document.

**The detector.** To find romanised passages, Data B compared a list of romanised words with IndicLID. IndicLID is a
published language-identification model for Indian languages. Data B tested both against
reader labels and against the gold sets. Both readers of every gold document marked it clean, so any flag on one is a
false alarm. Data B scored the tools on whether a document contains romanised text, which is what the readers marked.
At that level, the word list flagged no gold document, and IndicLID flagged some. So Data B chose the word list, as
TSAI's rule asks. Every setting of IndicLID that Data B tried flagged at least one gold document. At the cap's own
level, a document that is mostly romanised, neither tool flagged a gold document.

**The cap on corpus v1.** Data B ran the detector over every Indian-language training shard of corpus v1. It found
[number: waiting for TSAI] romanised documents. No language came near the cap, so the cap dropped no document. Few
romanised documents are expected. Each pack is a one-language part of its source, chosen by language labels upstream.
Before the cap, the cleaner also removes romanised lines from the Hindi packs and the Sanskrit FineWeb-2 pack.
The cap guards against sources that the lab adds later.

The same run labels every document. The labels are native, code-mixed with English, mostly English, other text in
Latin letters, and romanised. The labels drop nothing: they record each document's class, with ids and counts only.
Documents labelled code-mixed hold [number: waiting for TSAI] of the Indian-language tokens. Data B set the threshold
for this label; TSAI has no rule for code-mixed text.

**What the checks do not show.** The word list misses romanised words that are not on it, so the romanised counts are
a lower bound. Its recall on the readers' labels is [number: waiting for TSAI]. The readers marked any romanised text,
not mostly romanised documents, and neither tool found a mostly romanised test document. So the detector's recall at
the cap's level is not measured. The code-mixing count sees only English in Latin letters. It does not count English words written in an Indian script.

Evidence on `main`:

- Claim table, already approved at Gate 3: "Indian-language text in its own script is 8% of every training batch."
- `teams/02-data-b/mix/indic_share_v1.md`: TSAI's decision of 16 Nov 2026 applied to the mix.
- `teams/02-data-b/mix/indic_share_v2.md` and `indic_share_v2.csv`: the split of that share across languages on
  corpus v1.
- `teams/02-data-b/romanised/romanised_policy_v1.md`: how romanised Indian-language text is measured, and TSAI's cap.
- `teams/02-data-b/romanised/eval_v2.md`: the romanised detector tested against reader labels.
- `teams/02-data-b/romanised/eval_v2_indiclid_variants.md`: every IndicLID setting that Data B tried, on the same test.
- `teams/01-data-a/spec_v1_5/clean.py`: the cleaner rules that remove romanised lines (`DB-D2-002`, `DB-D2-003`).
- `teams/02-data-b/romanised/romanised_cap_v3.md` and `romanised_cap_corpus_v1.md`: the cap and code-mixing on the
  corpus v1 Indic shards.

### Code-adjacent text

**The sources.** Each code-adjacent source is one pack: commit messages from CommitPackFT, Kaggle notebooks, and Stack
Exchange posts from the StarCoder2 extra data. The source list pins each one to a revision, with its files, size and
licence. The commit files are JSON Lines, not Parquet.

**What readers found.** In week 1, readers labelled samples of each pack with a shared list of data problems. Commit
messages are mostly clean. Their main problem is the e-mail addresses of commit authors, in author and sign-off lines.
Long licence headers also repeat in many commits. Many notebooks hold text that is not part of the work, such as
headers, links and leftover template text. Every post has format markers left in its text. Some posts also hold HTML
tags, carry a thread from another question, or repeat in other posts.

**The gold set.** Only the commits pack has a gold set: documents that two readers marked clean (#233). Data A's harm
tests of the cleaner use it. The notebooks and the posts have no gold set, so no harm test covers them.

**Cleaning.** The data pipeline pins Data A's cleaner v1.5 (#1590). It gives the code-adjacent packs no rules of
their own. Shared rules run on every pack. One replaces e-mail addresses with a placeholder, but keeps reserved example
domains. Another replaces secret keys, such as GitHub tokens and private keys. On the commits, a further shared rule
masks e-mail addresses and never drops a document. TSAI ruled on 29 Nov 2026 that, for corpus v1, packs with no rule
of their own pass with the universal rules only (#1037).

**Limits.** No cleaning rule removes the licence headers, the notebook template text or the format markers of the
posts. Before corpus v2, TSAI's ruling asks for a pack rule for each such pack, or a written reason why none is needed.
Data B's caps of 4 Dec 2026 show the lane short of its share of the first [number: waiting for TSAI] tokens (#1406).
At the read limit, its packs give [number: waiting for TSAI] of the [number: waiting for TSAI] tokens it needs. The
source registry that TSAI added on 7 Dec 2026 holds the notebooks and the posts: a held source does not train (#1594).
It admits the commits as a pilot, which trains only up to a size ceiling.

Evidence on `main`:

- `teams/02-data-b/model_card/training_data.md`: the problems Data B found in the code-adjacent text.
- `teams/02-data-b/model_card/data_cleaning.md`: how Data B cleaned the code-adjacent text.
- `teams/02-data-b/supply/source_list_v1.md`: the code-adjacent sources.
- `teams/02-data-b/supply/non_parquet_v1.md`: the source rows that are not Parquet, with their largest file.
- `teams/02-data-b/gold/cadj-commits_gold.csv`: the gold set of the commits pack.
- `teams/01-data-a/spec_v1_5/clean.py` and `teams/02-data-b/pipeline/pins_v1.json`: the cleaner that the data pipeline
  pins (#1590). It has no rules of its own for the code-adjacent packs, and its shared rules mask e-mail addresses and
  secret keys.
- `teams/01-data-a/spec_v1_3/sheets/specv1_3.md`, section "Combined validation": Data A's harm test uses the gold set of
  the commits pack.
- `teams/02-data-b/supply/new_sources_v1.md`: TSAI's ruling of 29 Nov 2026 on the packs with no rule of their own
  (#1037).
- `teams/02-data-b/supply/caps_1t_v1.md`: the caps of the code-adjacent lane, and its shortfall (#1406).
- `teams/02-data-b/registry/source_registry_v1.csv`: TSAI's source registry, with the notebooks and the posts on hold
  and the commits a pilot (#1594).

### Limitations

The checks in this section have limits. Data B records each one below, with the file that shows it.

**Readers for the new languages.** No Data B member reads Punjabi, Assamese, Nepali, Maithili, Konkani, Dogri, Bodo
or Manipuri. Data B's plan asks the class for one native reader per new language, who reads 50 random documents of
each pack (`supply/new_langs_v1.md`, section 4). TSAI's go for the Punjabi and Assamese packs keeps this check open
([#1223](https://github.com/theschoolofai/era-v5-lab/pull/1223#issuecomment-7454073523)). Until it is done, a pack is
marked "not reader-checked". Data B's language-ID check does not map Maithili, Dogri, Bodo or Manipuri. For these
languages, a reader is the only language check.

**Packs with no gold set.** Data B tests a cleaning rule for harm on a gold set, and a gold set needs two readers. The
Malayalam, Odia and translated Tamil packs have one reader each, so they have no gold set (`gold/gold_coverage.csv`).
TSAI ruled that these packs and Tamil FineWeb-2 pass into corpus v1 with the universal rules only, marked "not
testable" (`audit/no_shard_check_v1.md`, [#1037](https://github.com/theschoolofai/era-v5-lab/pull/1037)). Tamil
FineWeb-2 has a gold set, but no Data B rule acts on it. In cleaner v1.5, which the data run uses, only the shared
rules run on these four packs. Before corpus v2, each pack needs a pack rule or a written reason why it needs none.
The stop-word lists that the no-shard check uses for these languages still wait for a native reader's check.
Readers have since reviewed the Tamil and Malayalam marker words for the language-label check
(`audit/lang_label_check.md`). Odia has no marker words.

**Rules that wait for readers.** Data B wrote two rules for invisible spaces in Indian-language text (#1529). The first
removes stray zero width spaces. The second removes the narrow no-break space before the Nepali danda, the full stop
of Devanagari. TSAI decided that the first rule goes into the cleaner only for packs whose second-reader check has
passed. The Nepali rule waits for a Nepali reader. Both rules move in together, in one later pin move. As of
10 Dec 2026, packs in Punjabi, Bodo, Dogri, Nepali, Konkani and Maithili still have no reader for these rules. Until
the rules move in, the data run uses cleaner v1.5, which has neither rule.

**Copies across sources.** The sources of the new languages draw on the same web and news sites. So a document can be
in more than one pack (`supply/new_langs_v1.md`). Data B's stream does not run the cross-part dedup stages
(`pipeline/stream_v1.md`), and MinHash is off for the run of record
([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)). So copies across packs may stay in the data run.

**A quality score that is only a proposal.** Data B proposed a quality score for Indian-language text. It combines
language identification, script purity, perplexity under a small model and the share of boilerplate lines. Data B
scored it on the sample only. It is not a pipeline stage, and nothing in the pipeline calls it
(`quality/indic_quality_v1.md`). No Bengali reader has read the documents that it removes in Bengali. The score also
cannot catch fluent machine-translated text.

**Checks on samples.** Data B ran these checks on samples, not on the parts of the data run. The samples are
sample v0, the diagnosis packs and Hub samples of the new sources.

Evidence on `main`:

- `teams/02-data-b/supply/new_langs_v1.md`, section 4: the native-reader plan for the new languages.
- `teams/02-data-b/audit/no_shard_check_v1.md`: the stop-word lists still need a native reader's check.
- `teams/02-data-b/quality/indic_quality_v1.md`: a proposed quality score, not a pipeline stage.
- `teams/02-data-b/pipeline/stream_v1.md`: the stages that Data B's stream runs per part, and the cross-part stages it
  leaves to Data A and TSAI.
- #1529: the cleaner issue with Data B's two rules for invisible spaces, which wait for readers. TSAI's decision of
  10 Dec 2026 is in its comments.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the report. It holds only yes or no and links to public pull requests.
Each part was written as a pull request to the branch of [#1837](https://github.com/theschoolofai/era-v5-lab/pull/1837),
and reviewed there against `main`. Release's review of #1837 came in a follow-up pull request.

| Part | Owner team | Written and reviewed in | Lead OK |
|---|---|---|---|
| Sources and language checks | Data B | a pull request to the branch of #1837 | Data B: yes |
| Cleaning rules and reader checks | Data B | a pull request to the branch of #1837 | Data B: yes |
| Script safety | Data B | a pull request to the branch of #1837 | Data B: yes |
| Indian-language share and the romanised cap | Data B, Evaluation | a pull request to the branch of #1837 | Data B: yes. Evaluation: yes on the detector and limits paragraphs; the OK on the final text is pending |
| Code-adjacent text | Data B | #1837 | Data B: yes |
| Limitations | Data B | a pull request to the branch of #1837 | Data B: yes |

- [ ] Team leads reviewed the draft text.
- [ ] Release checked the text and evidence.
- [ ] TSAI approved the text and any reported numbers.
