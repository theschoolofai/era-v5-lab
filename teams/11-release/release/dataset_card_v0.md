# ERA V5 Lab: dataset card (draft v0)

**Date:** 1 Dec 2026
**Owner of this file:** Release, with Data A and Data B

This is the draft of the dataset card, the card for the training data that the lab may release. Capstone Lab 5 asks
for it, beside the Hugging Face uploads (design task 4). The School of AI (TSAI) decides whether the lab releases the
data, and which parts. Today, every source in Stage 0 of the licence table, the foundation data for pre-training, is
marked "TSAI reserves".

Data A is the team that cleans training text, removes duplicates and prepares training files. It writes its own data
card for corpus v1, `teams/01-data-a/data_card_v1.md` ([#975](https://github.com/theschoolofai/era-v5-lab/pull/975), merged on 30 Nov 2026).
It gives the sources, the cleaning, the steps that the main run skips and the checks in full. This card does not repeat them. It
links to them, and adds what a reader of a released dataset needs.

## What the data is

The data is the text that the lab trains its base model on. Data A and Data B (the team for Indian-language and code-adjacent data) take it from public collections. They
clean it and write it as tokenised training files, called shards. The main run skips duplicate removal and the
benchmark check (How the data was made). [text: waiting for Data A, the size and the token count of corpus v1]

## Sources and licences

Each source keeps its own licence. The full list, with the licence of each pack and where it was read, is Data B's
source list, `teams/02-data-b/supply/source_list_v1.csv`. Lab rule 1 allows non-commercial (NC), no-derivatives (ND) and unstated licences, and keeps the licence and its source for every set.
The table that builds the training files records both for each set ([#966](https://github.com/theschoolofai/era-v5-lab/pull/966)).

| Kind of text | Source | Licence |
|---|---|---|
| English web text | [FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) | ODC-By v1.0 |
| English web text | [DCLM baseline](https://huggingface.co/datasets/mlfoundations/dclm-baseline-1.0-parquet) | CC-BY-4.0, with the terms of Common Crawl. Its card says that it is meant for research. The licence table records this as a statement of intent, not a licence term |
| Maths | [FineMath](https://huggingface.co/datasets/HuggingFaceTB/finemath) | ODC-By v1.0 |
| Maths | [MegaMath](https://huggingface.co/datasets/IFM/MegaMath), the web part | ODC-By v1.0 |
| Science | [FinePDFs](https://huggingface.co/datasets/HuggingFaceFW/finepdfs) | ODC-By v1.0 |
| Code | [StarCoderData](https://huggingface.co/datasets/bigcode/starcoderdata) | The licence of each file, from The Stack. Attribution is required |
| Commit messages | [CommitPackFT](https://huggingface.co/datasets/bigcode/commitpackft) | MIT, with the licence of each repository. Attribution is required |
| Notebooks | [issues-kaggle-notebooks](https://huggingface.co/datasets/HuggingFaceTB/issues-kaggle-notebooks) | Apache-2.0 |
| Question-and-answer posts | [StarCoder2 extra data](https://huggingface.co/datasets/bigcode/starcoder2data-extras) | CC-BY-SA-4.0 |
| Indian languages, French, German and Spanish | [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) | ODC-By v1.0 |
| Indian languages | [Sangraha](https://huggingface.co/datasets/ai4bharat/sangraha) | CC-BY-4.0 |
| Indian languages | [IndicCorp v2](https://huggingface.co/datasets/ai4bharat/IndicCorpV2) | CC-BY-4.0 |
| Educational text from PDF files | [FinePDFs-Edu](https://huggingface.co/datasets/HuggingFaceFW/finepdfs-edu) | ODC-By v1.0 |
| Text rewritten by a model | [FinePhrase](https://huggingface.co/datasets/HuggingFaceFW/finephrase) | ODC-By v1.0 |
| Text written by a model | [Cosmopedia v2, from the SmolLM corpus](https://huggingface.co/datasets/HuggingFaceTB/smollm-corpus) | ODC-By v1.0 |
| Long documents | [Dolma 3 longmino pool](https://huggingface.co/datasets/allenai/dolma3_longmino_pool) | ODC-By v1.0. Its card says that it is meant for research and educational use |
| Long documents | [Dolma 3 longmino mix](https://huggingface.co/datasets/allenai/dolma3_longmino_mix-100B-1125) | ODC-By v1.0. Its card says that it is meant for research and educational use |
| Science | [peS2o](https://huggingface.co/datasets/allenai/peS2o) | ODC-By v1.0 |
| Maths | [OpenWebMath](https://huggingface.co/datasets/open-web-math/open-web-math) | ODC-By v1.0, with the terms of Common Crawl |
| Maths rewritten by a model | [Swallow-Math v2](https://huggingface.co/datasets/tokyotech-llm/swallow-math-v2) | Apache-2.0 |
| Code | [The Stack v3](https://huggingface.co/datasets/HuggingFaceCode/stack-v3-train) | ODC-By v1.0 for the collection. The licence of each file also applies |
| Code rewritten by a model | [Swallow-Code v2](https://huggingface.co/datasets/tokyotech-llm/swallow-code-v2) | Apache-2.0 |
| Code | [OpenCoder annealing corpus](https://huggingface.co/datasets/OpenCoder-LLM/opc-annealing-corpus) | ODC-By v1.0 |
| Code questions and answers written by a model | [Ling-Coder SyntheticQA](https://huggingface.co/datasets/inclusionAI/Ling-Coder-SyntheticQA) | Apache-2.0 |
| Code reasoning | [Code-Reasoning](https://huggingface.co/datasets/IFM/Code-Reasoning) | Apache-2.0 |
| Science, maths and code, written by a model | [Nemotron pre-training specialized v1](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1) | Per subset: CC-BY-4.0, CC-BY-SA-4.0, GFDL and other terms |
| Code, written by a model | [Nemotron pre-training specialized v1.1](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.1) | CC-BY-4.0 |
| English, written by a model | [Nemotron pre-training specialized v1.2](https://huggingface.co/datasets/nvidia/Nemotron-Pretraining-Specialized-v1.2) | CC-BY-4.0 and CC-BY-2.0, per subset |

The main run reads the sources of Data B's source registry that are ready, active and admitted to a pack
(`teams/02-data-b/registry/source_registry_v1.csv`), each with a cap in
`teams/02-data-b/supply/source_list_v1_caps_10t.csv`. TSAI's decision of 15 Dec 2026 to use all datasets
added most of them ([#2124](https://github.com/theschoolofai/era-v5-lab/pull/2124)). A source that leaves that list
leaves this table. The registry keeps the licence of each set as its source gives it. The licence of each part of a
source also applies, such as each file of The Stack v3. The caps file still caps the Hindi part of HPLT
(`ind-hi-hplt`). Data B's registry marks HPLT not active, and TSAI left it out of this run
([#2343](https://github.com/theschoolofai/era-v5-lab/pull/2343)).
[text: waiting for Data A and TSAI, the sources that the main run selected]

Three gated sources appear by pack code only (TSAI, 6 Dec 2026): `code-nemotron-code-v2`,
`code-nemotron-cc-code` and `math-nemotron-cc-math`. Their access terms, the NVIDIA Data Agreement for Model Training,
are not accepted. TSAI decides.

Two sources carry share-alike terms: the question-and-answer posts, and the subsets of Nemotron pre-training
specialized v1 under CC-BY-SA-4.0 or GFDL. A release that includes them keeps those terms.

## Languages

- English, French, German and Spanish.
- Code in C++, Go, Java, JavaScript and TypeScript, Python and Rust, and the other programming languages of The Stack v3.
- Bengali, Gujarati, Hindi, Kannada, Malayalam, Marathi, Odia, Sanskrit, Tamil and Telugu.
- Assamese, Bodo, Dogri, Konkani, Maithili, Nepali and Punjabi.

Manipuri's two packs are on hold under [#1223](https://github.com/theschoolofai/era-v5-lab/pull/1223),
so this run leaves them out ([#2361](https://github.com/theschoolofai/era-v5-lab/pull/2361)).

## How the data was made

- **Cleaning and duplicates:** the model card, section Data cleaning. The code is in `teams/01-data-a/pipeline/`.
  The main run skips duplicate removal ([#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582)). Exact copies, near copies and translations can stay in the data,
  including copies shared by the training and held-out splits.
- **Indian-language share:** Indian-language text in its own script is 8% of every training batch. The machine-translated
  part of Sangraha counts inside the 8% ([TSAI comment on #460](https://github.com/theschoolofai/era-v5-lab/pull/460#issuecomment-6909024067), [TSAI review on #1038](https://github.com/theschoolofai/era-v5-lab/pull/1038#pullrequestreview-6103930883)).
- **Benchmark check:** the pipeline can check the text against Evaluation's benchmark fingerprints before tokenisation
  (the model card, section Data cleaning). The 41 sample-v0 shards of Gate 3 were checked against set v2: 19
  benchmarks and Team 5's held-out set ([#641](https://github.com/theschoolofai/era-v5-lab/pull/641)). The main run skips this check by TSAI's decision
  ([#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392)), so the overlap of its data with the benchmarks was not measured.
- **Format:** the shards follow `teams/01-data-a/shards/shard_format_v1.md`. The sample shards are tokenised with the
  frozen tokenizer p1536, sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b`.
  [text: waiting for TSAI, the tokenizer of the main run]

## Personal data

The model card, section Personal data, says what the cleaner masks, what it drops and what it could not check.
Data A and Data B gave their OK on that section ([#922](https://github.com/theschoolofai/era-v5-lab/pull/922)).

## Known limits

- Cleaning removes some problems, not all. Passing a test of the cleaner does not mean that every document is correct.
- The synthetic part of Sangraha is machine-translated text.
- Several newer sources are text that a model wrote or rewrote. They are Cosmopedia v2, FinePhrase, Swallow-Code v2,
  Swallow-Math v2, Ling-Coder SyntheticQA, the Nemotron pre-training specialized sets and the synthetic subsets of
  the OpenCoder annealing corpus.
- The Malayalam and Odia text and part of the Tamil text have no gold set, so no Data B cleaning rule was tested on them.
- No Data B member reads Assamese, Bodo, Dogri, Konkani, Maithili, Manipuri, Nepali or Punjabi. Until a native reader
  checks a pack in these languages, Data B marks it "not reader-checked".
- The shared masks for e-mail addresses and for secrets run on all the Indian-language text. The rule for
  Indian-language text, which also masks phone numbers, does not run on all of it. It leaves out the eight languages
  above, Malayalam, Odia and part of the Tamil text. No rule masks street addresses in the Indian-language text.
- The e-mail mask keeps addresses at reserved example domains, such as `example.com`, and GitHub's no-reply addresses
  ([#1449](https://github.com/theschoolofai/era-v5-lab/pull/1449)).
- Romanised Indian-language text, written in Latin letters, is capped at 1% of the tokens of each language.
- The language check cannot find a language that its model has no class for.
- Cleaning coverage varies by source; some packs pass through without scoped cleaning rules.
- The main run skips duplicate removal and benchmark filtering. Copies and benchmark items can still be in the data,
  and so can personal data and secrets that cleaning missed.
- Refer to Data A's corpus-v1 data card ([#975](https://github.com/theschoolofai/era-v5-lab/pull/975)) for the details.

## Credit and citation

Credit each source as its licence asks. The model card, section Licence and attribution, gives the credits.
[text: waiting for TSAI, how to cite the dataset]

## The header for Hugging Face

The page on Hugging Face reads a header at the top of the card. Its licence is `other`, because the sources have
different licences.

```
---
license: other
language: [en, as, bn, brx, de, doi, es, fr, gom, gu, hi, kn, mai, ml, mr, ne, or, pa, sa, ta, te]
task_categories: [text-generation]
pretty_name: "[waiting for TSAI, the name]"
---
```

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it. The lead of each owner team
gives an OK on its section in a pull request comment (`lead OK`).

| Section | Owner team | Source | Lead OK |
|---|---|---|---|
| What the data is | Data A, Data B | Data A's data card ([#975](https://github.com/theschoolofai/era-v5-lab/pull/975)); the main-run sentence: [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582) | Data A: yes; production counts are pending ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259321292)). Data B: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259084106)). The main-run sentence of 9 Dec 2026: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)) and the Data B lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7627033728)) |
| Sources and licences | Data A, Data B, Post-training | `source_list_v1.csv`; the Stage 0 table of `licence_table.md`; [#966](https://github.com/theschoolofai/era-v5-lab/pull/966); HPLT: [comment on #866](https://github.com/theschoolofai/era-v5-lab/pull/866#issuecomment-7241405764) | Data A: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259321292)). Its note on the five sources not staged left the card on 17 Dec 2026, with the paragraph on the November batch job. Data B: yes for the Indian-language rows ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259084106)). Post-training: no. The lines of 9 Dec 2026 on the November batch job and the main run's sources: Data A pending. The sources of 17 Dec 2026, after [#2124](https://github.com/theschoolofai/era-v5-lab/pull/2124) (16 rows, the gated pack codes and the share-alike line): Data A: yes ([review on #2269](https://github.com/theschoolofai/era-v5-lab/pull/2269#pullrequestreview-6412545021)). Data B: yes ([review on #2269](https://github.com/theschoolofai/era-v5-lab/pull/2269#pullrequestreview-6408723245)). The Nemotron-CC, HPLT and chandassu rows taken out on 17 Dec 2026: Data B: yes (the same review). The HPLT sentence of 20 Dec 2026 replaces the one of 18 Dec 2026. It follows [#2343](https://github.com/theschoolofai/era-v5-lab/pull/2343) and the model card ([comment on #2310](https://github.com/theschoolofai/era-v5-lab/pull/2310#issuecomment-7885707557)). Data A pending; Data B pending |
| Languages | Data A, Data B, Tokenizer | The sources above; `source_list_v1_caps_10t.csv` | The 11 languages of 18 Dec 2026 (the list, the header and two source rows): Tokenizer pending. Data A: yes ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6412584751)). Data B: yes ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6408723544)). On 20 Dec 2026, Manipuri left the list and the header, because TSAI left its two packs out of the run ([#2361](https://github.com/theschoolofai/era-v5-lab/pull/2361)). A sentence under the list says so. Data A pending; Data B pending. The Stack v3 line of 17 Dec 2026: Data A pending. Data A: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259321292)). Data B: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259084106)). Tokenizer: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7260645641)) |
| How the data was made | Data A, Data B, Evaluation | The model card ([#922](https://github.com/theschoolofai/era-v5-lab/pull/922)); `updates/gate3.md`; [#641](https://github.com/theschoolofai/era-v5-lab/pull/641); the main-run lines: `teams/01-data-a/data_card_v1.md`, [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582) | Data A: yes; the final checks wait for production evidence ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259321292)). Data B: yes ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259084106)). Its line on the 8%: yes, with the two TSAI sources and one style edit, a full stop for the semicolon ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7260013365)). #1038 merged on 30 Nov 2026. Evaluation: yes, with two edits to the Benchmark check line. TSAI then fixed the count to "19 benchmarks and Team 5's held-out set" ([TSAI review on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#pullrequestreview-6104375986)). The edits ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7260653367)). The main-run lines of 9 Dec 2026: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)) and the Data B lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7627033728)). Evaluation pending. The tokenizer line of 9 Dec 2026: TSAI decides |
| Personal data | Data A, Data B | The model card, section Personal data ([#922](https://github.com/theschoolofai/era-v5-lab/pull/922)) | Data A: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7247129176)). Data B: yes ([comment on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7259075850)) |
| Known limits | Data A, Data B | The sources above; the main-run item: [#1392](https://github.com/theschoolofai/era-v5-lab/pull/1392), [#1582](https://github.com/theschoolofai/era-v5-lab/pull/1582); the item of 17 Dec 2026 on text written by a model: the source cards. The item of 18 Dec 2026 on readers: `training_data_indian_language_and_code_adjacent_text.md`, Limitations. The items of 19 Dec 2026 on the masks: `teams/01-data-a/spec_v1_5/clean.py`; TSAI's decision in [#1449](https://github.com/theschoolofai/era-v5-lab/pull/1449) | The item of 18 Dec 2026 on readers: Data B: yes ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6408723544)). The first item of 19 Dec 2026 on the masks replaces the one on Malayalam, Odia and Tamil. It follows the review of the Data A lead ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6412584751)). Data B: yes, for both items of 19 Dec 2026 ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6424123037)). After that review, the words on street addresses changed, because the rule for Indian-language text does not mask them. For those words: Data A: yes ([review on #2317](https://github.com/theschoolofai/era-v5-lab/pull/2317#pullrequestreview-6425993251)); Data B pending. The item of 17 Dec 2026: Data A pending; Data B pending. Data A: yes, its three items, and yes to the two wording edits ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7261275657)) that TSAI asked for ([TSAI review on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#pullrequestreview-6104169130)). The Data A text: ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259321292)). Data B: yes, its items as corrected ([comment on #1024](https://github.com/theschoolofai/era-v5-lab/pull/1024#issuecomment-7259299744)). The main-run item of 9 Dec 2026: yes, from the Data A lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7557772794)) and the Data B lead ([comment on #1721](https://github.com/theschoolofai/era-v5-lab/pull/1721#issuecomment-7627033728)) |
| Credit and citation | TSAI | The model card, section Licence and attribution | TSAI: no |
| The header for Hugging Face | Release, TSAI | The languages above | Release: yes. TSAI names the dataset |

Style edits by Release on 1 Dec 2026 (style rule 10): six short forms are spelled out at first use. TSAI, Data A,
Data B, NC and ND use the words of the model card. Stage 0 uses the words of the licence table.

- [ ] `check_style.py --numbers` gives 0 errors
- [ ] Every lead OK is in
- [ ] TSAI approved on: [DD Mon YYYY]
