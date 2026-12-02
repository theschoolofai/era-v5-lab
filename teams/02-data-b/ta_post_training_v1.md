# Tamil post-training data: instruction data and RL prompts (Task 8 / lead 7, Tamil line)

Answers Team 10's Indic ask (#882) for Tamil. Licences and origins were read from the public dataset cards on 1 Dec 2026 (Aya Dataset, IndicAlign, Tamil Alpaca and the Global-MMLU file list were re-checked against the pages). Row counts and script shares were measured on 30 Nov 2026 with ta_counts_purity.py and ta_counts_purity_v3.py (commands in section 5). Cells marked "pending" were not measured yet (none remain in the tables); Wiki_Chat and IndoWordNet are marked "not measured". No document text is in this file.

## 1. Instruction data for Tamil

| Source | What it is | Tamil rows measured | Licence | Who wrote the text | Risk for our use | Verdict |
|---|---|---|---|---|---|---|
| Aya Dataset | human-written prompt and completion pairs, 65 languages (Tamil is marked mid-resource) | 14,133 of 202,362 read (train; the card says 202,364; the test split has 0 Tamil) | Apache-2.0 | people (crowd-written, some re-edited) | few; the card warns of some mislabelled language rows | use first |
| Aya Collection | instruction templates over existing datasets, plus translated sets, with Tamil subsets | not measured (very large) | Apache-2.0 | templates by fluent speakers over existing data | templated and translated text | second source, measure before use |
| IndicAlign: Dolly_T | machine-translated Dolly conversations | 15,011 | CC-BY-4.0 | machine translation | translationese; every row also has a romanised copy | use the Tamil-script column only |
| IndicAlign: OpenAssistant_T | machine-translated OpenAssistant conversations | 19,909 | CC-BY-4.0 | machine translation | same as above | same as above |
| IndicAlign: WikiHow | machine-translated how-to articles | 20,313 | CC-BY-4.0 | machine translation | translationese; every row also has a romanised copy | use the Tamil-script column only |
| IndicAlign: Indic_ShareLlama | first user prompts from a public chat-sharing set, with responses from a model (Llama2-70B-Chat per the card), translated | 21,171 | CC-BY-4.0 | model-written responses; machine translation | prompt source licence unclear; model licence; every row also has a romanised copy | ask TSAI before use; Tamil-script column only |
| IndicAlign: Wiki_Conv | short conversations on Wikipedia passages created with a model (Llama2-70B-Chat per the card), translated | 141,435 read (the card says 144k) | CC-BY-4.0 | model-written, then machine-translated | upstream model licence; every row also has a romanised copy | candidate for volume; ask TSAI about the model-written part |
| IndicAlign: Wiki_Chat | long chats simulated between a user model and an assistant model (card says 202k rows) | not measured (very slow to read) | CC-BY-4.0 | model-written | upstream model licence | skip for now |
| IndicAlign: Anudesh | crowd-written prompts; responses from a model (Llama2-70B-Chat per the card); no language column | 1,942 of 36,820 rows (found by script share) | CC-BY-4.0 | people for prompts, a model for responses | model-written responses; upstream model licence | ask TSAI before use |
| IndicAlign: IndoWordNet | word-net based pairs, sorted by language | not measured: the first 300,000 rows are all Hindi, Tamil not reached | CC-BY-4.0 | automatic | none measured | skip for now |
| Tamil Alpaca | Tamil translation of Alpaca-cleaned (the card does not state the translation method); a larger version adds a subset of OpenOrca | 51,876 pairs (small version, per the card); the larger version is 100k to 1M | GPL-3.0 | translation of model-written English | copyleft licence on data; upstream English is model-generated | do not use without a TSAI ruling |
| Indic-Instruct-Data v0.1 | English and Hindi only | none | mixed | not applicable | no Tamil | skip |

Rows in IndicAlign are conversations, not single prompt and answer pairs. HHRLHF_T and Toxic_Matrix are safety and toxic-prompt sets and are left out.

## 2. RL prompts with checkable answers for Tamil

| Source | Tamil? | Note |
|---|---|---|
| MGSM (translated grade-school math) | no | ten languages, Tamil is not one of them (Bengali and Telugu are) |
| Global-MMLU | no | 42 languages; the file list has Telugu, Bengali, Hindi, Nepali and Sinhala but no Tamil split |
| A recent paper on Sinhala and Tamil math word problems | yes, written natively by fluent speakers | an evaluation set; release and licence not checked, so not usable until confirmed |
| Existing Tamil math or code RL sets | none found beyond the exam set below; #1039 flagged only that set for Tamil | so the prompts must be written |
| Tamil exam multiple-choice set (516 questions, flagged in #1039) | yes | exam-style and likely a benchmark, so out of v0 |
| Person-written Tamil templates already in indic_templates.yaml | yes: 2 (ta_appalam_sub, ta_pen_mult), both F1, both signed off and set to train | the only Tamil RL source that is usable now |

Finding: there is no ready Tamil set with checkable answers that we can license and use, apart from the 2 person-written templates above. Tamil RL prompts have to be written.

Tamil coverage by family (from rl/indic_prompts_v0.md): F1 has 2 templates; F6 (time and units), F3 (calendar), F4 (Indic digits) and F5 (short passage span) have none.

What must be written (by a native Tamil writer, never by a model, per TSAI's rule): three Tamil templates that use the mechanics already signed off for Hindi, in ta_templates_draft.yaml: ta_f1_change (two-step rupees), ta_f6_minutes (hours and minutes to minutes) and ta_f6_centimetres (metres and centimetres to centimetres). Only the prompt wording is new; the numbers and the answer check are code, and generate.py --check passes on the mechanics. A second Tamil reader in Team 2 then checks the wording and five generated items. Status: the wording is written by the template author and generate.py --check passes on all three (15 items generated, seed 4). Eligibility stays eval until a second Tamil reader in Team 2 checks the wording and five generated items per template.

What must be translated or written for instruction data: nothing, if the first sources in section 1 give enough rows. Coding and maths reasoning in Tamil have no source and must be written.

## 3. Language purity (as in task 0)

Script share was measured on a random sample of up to 1,000 Tamil rows per source (seed 4). A row counts as Tamil script when at least 90% of its letters are Tamil. A row counts as English-heavy when at least 25% of its letters are Latin.

| Source | Sample | At least 90% Tamil script | English-heavy | Too short |
|---|---|---|---|---|
| Aya Dataset | 1,000 | 978 | 6 | 0 |
| IndicAlign: Dolly_T | 1,000 | 996 | 2 | 0 |
| IndicAlign: OpenAssistant_T | 1,000 | 987 | 2 | 0 |
| IndicAlign: Anudesh | 1,000 | 895 | 26 | 0 |
| IndicAlign: WikiHow | 1,000 | 998 | 0 | 0 |
| IndicAlign: Indic_ShareLlama | 1,000 | 991 | 2 | 0 |
| IndicAlign: Wiki_Conv | 1,000 | 999 | 0 | 0 |

Script share is only part of task 0. The language-ID part (two models plus stop words) is not run on these instruction sources; the task 0 check from #1061 was run on the pretraining packs, and its Tamil result is below. Anudesh rows were found by script share, so they are Tamil by construction, and the 895 shows how many are nearly pure Tamil.

Task 0 result for the three Tamil pretraining packs (from audit/task0_pack_report.csv, merged with #1061 and #1178; method and thresholds in lang_label_check.md section 8 and task0_thresholds.json). These are packs, not the instruction sources above.

| Pack | Documents | In the claimed language | In another language | English-heavy | Short | Other script |
|---|---|---|---|---|---|---|
| ind-ta-fw2 | 6,824 | 99.59% | 0.00% | 0.32% | 0.00% | 0.09% |
| ind-ta-sangraha-s | 4,372 | 98.95% | 0.00% | 0.14% | 0.87% | 0.00% |
| ind-ta-sangraha-v | 6,861 | 99.71% | 0.00% | 0.19% | 0.00% | 0.10% |

A Tamil reader checked 50 random rows per pack: 50 of 50 read as Tamil. To get the same two-model language-ID numbers for the instruction sources, run the task 0 check on a sample of rows from each; that is left as a follow-up.

## 4. Open points for TSAI

1. May the machine-translated and model-written parts of IndicAlign be used? Their upstream licences are not clear from the cards.
2. Is a GPL-3.0 dataset acceptable at all? The recommendation here is no.
3. Romanised Tamil copies exist for every row in Dolly_T, OpenAssistant_T, WikiHow, Indic_ShareLlama and Wiki_Conv. They are left out here because of the 1% romanised cap.

## 5. Commands

```
pip install datasets
python ta_counts_purity.py                      # Aya Dataset and a first IndicAlign pass
python ta_counts_purity_v3.py Dolly_T OpenAssistant_T
python ta_counts_purity_v3.py WikiHow
python ta_counts_purity_v3.py Indic_ShareLlama Wiki_Conv
python ta_counts_purity_v3.py Anudesh
```

The scripts print counts and shares only and write a CSV of counts. Counts marked "lower bound" in the printed output stopped at 300,000 rows scanned.
