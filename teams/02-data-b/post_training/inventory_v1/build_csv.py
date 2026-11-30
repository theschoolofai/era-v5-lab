"""Write indic_inventory_v1.csv: one row per source x language (te ta kn mr gu ml or pa as).

Usage: python3 -I build_csv.py <downloads_dir> <out.csv>
Every count below was read on 2026-11-29 (UTC) from the Hub API, datasets-server /size, /statistics or
/first-rows, or from Parquet footers and column scans (scripts in this folder). Run order and commands: ../indic_inventory_v1.md, Commands.
The revision column is filled from the Hub API files in <downloads_dir>/api/.
"""
import csv
import json
import os
import sys

L9 = ["te", "ta", "kn", "mr", "gu", "ml", "or", "pa", "as"]
COLS = ["language", "source", "subset", "part", "kind", "rows", "count_method", "written_by",
        "generator_or_translator", "licence", "licence_where", "revision", "rl_fit", "script_snapshot",
        "status", "must_write_or_translate", "checked_utc"]
ROWS = []


def add(lang, source, subset, part, kind, rows, method, written, gen, lic, where, rl, snap, status, must=""):
    ROWS.append(dict(language=lang, source=source, subset=subset, part=part, kind=kind, rows=rows,
                     count_method=method, written_by=written, generator_or_translator=gen, licence=lic,
                     licence_where=where, rl_fit=rl, script_snapshot=snap, status=status,
                     must_write_or_translate=must, checked_utc="2026-11-29"))


# ---- SFT: aya_dataset (train split; test split is eval) ----
AYA = {"te": (8439, 6634, 1805, "6,387/6,634 orig and 1,730/1,805 re; 65 Latin-dominant"),
       "ta": (14133, 7945, 6188, "7,855/7,945 orig and 6,135/6,188 re; 8 Latin-dominant"),
       "kn": (334, 126, 208, "126/126 orig and 208/208 re"),
       "mr": (3545, 2513, 1032, "2,492/2,513 orig and 1,021/1,032 re (Deva: hi/mr not separated)"),
       "gu": (3989, 3100, 889, "3,092/3,100 orig and 887/889 re"),
       "ml": (1749, 772, 977, "771/772 orig and 977/977 re"),
       "pa": (6385, 5018, 1367, "5,000/5,018 orig and 1,366/1,367 re")}
for lg in L9:
    if lg in AYA:
        n, o, r, s = AYA[lg]
        add(lg, "CohereLabs/aya_dataset", f"train ({o:,} original-annotations + {r:,} re-annotations)", "sft",
            "human-written", n, "/statistics + col-scan (language_code x annotation_type)", "Aya annotators",
            "none (re-annotations are human edits of machine output, per #970)", "apache-2.0", "HF tag",
            "none (free answers)", "script-pure (>=0.8): " + s,
            "in licence table: sft-indic-aya-dataset (TSAI reserves)")
    else:
        add(lg, "CohereLabs/aya_dataset", "train", "sft", "human-written", 0,
            "/statistics (no language code for this language)", "", "", "apache-2.0", "HF tag", "", "",
            "absent", "native instructions to be written")
add("te", "CohereLabs/aya_dataset", "test split", "eval-only", "human-written (held out)", 250,
    "col-scan language_code", "Aya annotators", "none", "apache-2.0", "HF tag", "", "", "exclude: held-out test split")

# ---- SFT: aya_collection (language split a3af2fde4b; all splits summed) ----
TEMPL = {"te": [("Telugu-news-articles", 467090), ("Telugu-poems", 5115), ("Telugu-jokes", 929),
                ("TeluguRiddles", 844), ("Telugu-food-recipes", 441)],
         "ta": [("Thirukkural-instruct", 3990), ("TamilStories", 1202)]}
for lg, subs in TEMPL.items():
    for name, n in subs:
        add(lg, "CohereLabs/aya_collection_language_split", name, "sft", "human-templated (web text + speaker templates)",
            n, "/statistics dataset_name (train; no val/test rows)", "source authors; templates by fluent speakers",
            "none", "apache-2.0 tag; upstream Apache 2.0 per #399", "HF tag + teams/12-quantization/docs/aya_licence_check.md",
            "none", "news rows: 82/82 Telu-pure in first rows" if name == "Telugu-news-articles" else "",
            "in licence table: sft-indic-aya-collection (TSAI reserves)",
            "two tasks on web-scraped news (headline to article, article to headline): cap it" if name == "Telugu-news-articles" else "")
for lg, n in {"te": 729, "ta": 5114, "mr": 1521, "ml": 2190}.items():
    add(lg, "CohereLabs/aya_collection_language_split", "Xlel_wd-inst", "sft", "human-templated (Wikipedia/Wikidata event linking)",
        n, "/statistics (train+validation+test)", "templates", "none", "apache-2.0 tag; source licence not reviewed",
        "HF tag", "none", "", "excluded in licence table (sft-indic-aya-collection-other); outside #399's 12")
BENCH = {"te": (1156, 1517), "ta": (1156, 0), "kn": (1156, 0), "mr": (1156, 1001), "gu": (1156, 1001),
         "ml": (1156, 1001), "pa": (1155, 1001)}
for lg, (s, p) in BENCH.items():
    add(lg, "CohereLabs/aya_collection_language_split",
        f"IndicSentiment-inst {s:,} + IndicXParaphrase-inst {p:,}", "sft", "benchmark items (templated)", s + p,
        "/statistics dataset_name", "", "none", "MIT per #399", "#399", "none", "",
        "exclude: benchmark (#970 section 4); today in sft-indic-aya-collection and read by Team 10's sft/convert.py")
for lg in ["te", "ta", "kn", "mr", "gu", "ml"]:
    add(lg, "CohereLabs/aya_collection_language_split", "19 translated (T) datasets", "sft",
        "translated (English sources, some model-made e.g. SODA)", 4120142,
        "/statistics (train+validation+test; kn/gu test by col-scan)", "English sources", "NLLB-3.3B (CC-BY-NC-4.0)",
        "apache-2.0", "HF tag", "none", "",
        "excluded in licence table (sft-indic-aya-collection-other); includes benchmark-derived sets")
add("pa", "CohereLabs/aya_collection_language_split", "panjabi config", "sft", "", 0,
    "/size: panjabi config holds only Aya-Dataset and the two benchmark subsets (8,541 rows)", "", "", "apache-2.0",
    "HF tag", "", "", "no translated or templated Punjabi")
for lg in ["or", "as"]:
    add(lg, "CohereLabs/aya_collection_language_split", "", "sft", "", 0, "config list (no Odia / Assamese config)",
        "", "", "apache-2.0", "HF tag", "", "", "absent")

# ---- SFT: indic-align (032b6a9070) ----
DOLLY = {"te": 14992, "ta": 14997, "kn": 14992, "mr": 14996, "gu": 14994, "ml": 15000, "or": 14993, "pa": 14990,
         "as": 14992}
ANU = {"te": "2,567 Telu-dominant", "kn": "2,073 Knda-dominant", "ta": "1,947 Taml-dominant",
       "ml": "109 Mlym-dominant", "gu": "48 Gujr-dominant", "or": "27 Orya-dominant", "pa": "8 Guru-dominant",
       "mr": "part of 13,154 Deva-dominant (hi/mr not separated)", "as": "part of 2,800 Beng-dominant (bn/as not separated)"}
for lg in L9:
    add(lg, "ai4bharat/indic-align", "OpenAssistant_T (native-script column)", "sft", "translated (human source: oasst1)",
        19909, "footer rows; column has no nulls and similar bytes in every language", "oasst1 volunteers",
        "IndicTrans2 (MIT)", "cc-by-4.0 tag; oasst1 apache-2.0", "HF tag; licence table", "none", "",
        "in licence table: sft-indic-indic-align-oasst-t (TSAI reserves)",
        "same 19,909 conversations in every language: convert.py takes one language per doc_id")
    add(lg, "ai4bharat/indic-align", "Dolly_T (native-script column)", "sft", "translated (human source: dolly-15k)",
        15011, "col-scan: 15,011 non-empty", "Databricks employees", "IndicTrans2 (MIT)",
        "cc-by-4.0 tag; dolly cc-by-sa-3.0", "HF tag; licence table", "none",
        f"script-pure (>=0.8): {DOLLY[lg]:,}/15,011", "allowed in licence table (CC-BY-SA, attribution)",
        "same 15,011 prompts in every language")
    add(lg, "ai4bharat/indic-align", "WikiHow", "sft", "translated (human source: wikiHow)", 20313,
        "footer rows; no nulls", "wikiHow authors", "IndicTrans2", "cc-by-4.0 tag", "HF tag", "none", "",
        "flag: wikiHow behind the HellaSwag exclusion (DMCA, 28 Nov); excluded (sft-indic-indic-align)")
    add(lg, "ai4bharat/indic-align", "Anudesh (no language column)", "sft", "human prompts, model responses",
        ANU[lg], "col-scan of all 36,820 rows: dominant script of the conversation", "crowd prompts",
        "Llama-2-70B (Llama 2 Community Licence)", "cc-by-4.0 tag", "HF tag; arXiv 2403.06350", "none", "",
        "excluded in licence table (Llama, 30 Oct); re-look under 28 Nov rule is TSAI's call")
    add(lg, "ai4bharat/indic-align", "Indic_ShareLlama 21,171 / Wiki_Conv 141,435 / Wiki_Chat 198,254", "sft",
        "model-generated", 360860, "footer rows (Wiki_Chat: 32 files, nulls checked in 1)",
        "ShareGPT / crowd prompts; Wikipedia", "Llama-2-70B-Chat; Wiki_Chat also Mixtral-8x7B (arXiv 2403.06350)",
        "cc-by-4.0 tag", "HF tag", "none", "", "excluded in licence table (Llama, 30 Oct); re-look is TSAI's call")

# ---- SFT / math: other multi-language sets ----
UPD = {"te": (681923, 200031), "ta": (681791, 200034), "kn": (681418, 200032), "mr": (681007, 200024),
       "gu": (681795, 200026), "ml": (682116, 200033), "or": (677734, 200023), "pa": (681055, 200033),
       "as": (674999, 199988)}
RAG = {"te": 3276885, "ta": 946544, "kn": 1114088, "mr": 200000, "gu": 354824, "ml": 1371674, "or": 268239,
       "pa": 689306, "as": 333705}
SAND = {"te": 3717946, "ta": 3864105, "kn": 3542319, "mr": 3790978, "gu": 2943139, "ml": 2812335, "or": 437511,
        "pa": 1209859, "as": 184621}
SAMA = {"te": 4946035, "ta": 5264867, "kn": 4093524, "mr": 3627480, "gu": 3067790, "ml": 5924426, "or": 998228,
        "pa": 2980383, "as": 141227}
for lg in L9:
    tot, math = UPD[lg]
    add(lg, "microsoft/Updesh_beta", "17 configs (all but math)", "sft", "model-generated", tot - math, "/size",
        "", "Qwen3-235B-A22B; Llama-3.1-405B translation (licence table)", "Microsoft Research License (non-commercial, no redistribution)",
        "HF card licence_name; licence table", "none", "", "excluded in licence table (licence)")
    add(lg, "microsoft/Updesh_beta", "math", "math", "model-generated", math, "/size", "",
        "Qwen3-235B-A22B (licence table)", "Microsoft Research License", "HF card; licence table",
        "not RL: model-written (TSAI 3 Nov)", "", "excluded in licence table (licence)", "human-written word problems")
    add(lg, "ai4bharat/Indic-Rag-Suite", lg, "sft", "model-generated (Wikipedia paragraph + model Q/A/reasoning)",
        RAG[lg], "/size", "Wikipedia (paragraph)", "Llama-3.3-70B (model_name column; card)", "mit", "HF tag",
        "none", "te: 84/100 Telu-pure in first rows" if lg == "te" else "", "record only (model-made)")
    add(lg, "LingoIITGN/PI-Indic-Align", lg, "sft", "model-generated then translated (persona-instruction pairs, no responses)",
        49949, "/size", "", "GPT-4o-mini (English); NLLB-200 3.3B (translation)", "cc-by-4.0", "HF tag; card",
        "none", "te: 100/100 Telu-pure in first rows" if lg == "te" else "", "record only (closed-model origin; no answers)")
    add(lg, "SandLogicTechnologies/Indic_Chat_Dataset", lg, "sft", "aggregate of 53 Hub datasets", SAND[lg], "/size",
        "mixed", "not stated per row", "card: 'Open Source' (no tag)", "card", "none", "",
        "skip: aggregate (take sources directly)")
    add(lg, "ai4bharat/samanantar", lg, "sft", "parallel sentences (existing corpora + web-mined)", SAMA[lg], "/size",
        "human-written sentences, machine-aligned", "alignment models (no generated text)", "CC-BY-NC-4.0",
        "card Licensing Information", "none", "", "record only: translation pairs, not chat")
    add(lg, "ai4bharat/BPCC", "BPCC-H Wiki + Daily (human translations)", "sft", "human-translated sentence pairs", "Gap",
        "gated: not counted", "human translators", "none", "CC-BY-4.0 (licence table row for ta)", "licence table",
        "none", "", "ta: in licence table (sft-indic-bpcc-human-ta, TSAI reserves); others not in table",
        "translation pairs, not chat")
    add(lg, "Divyanshu/indicxnli", "train", "sft", "machine-translated (XNLI/MNLI)", 392702, "/size", "",
        "machine translation (system not named on card)", "cc0-1.0", "HF tag", "3-way label: checkable, but model text",
        "", "record only; its validation/test are IndicXNLI benchmark (eval-only)")
for lg, (tr, te_) in {"te": (3460, 411), "ta": (3403, 415), "pa": (3520, 371)}.items():
    add(lg, "CohereLabs/tiny-aya-l2-thinker-multilingual-reasoning", f"train {tr:,} (+ test {te_:,})", "math",
        "model traces, machine-translated", tr, "/size", "prompts from AM-DeepSeek-R1-0528-Distilled",
        "gpt-oss-120b traces; command-a-translate and DeepSeek-V3 translation", "cc-by-nc-4.0", "HF tag; card",
        "not RL", "", "record only: machine-translated reasoning (S17 section 9 says avoid)")
for lg in ["kn", "ml", "mr", "gu", "ta", "pa"]:
    add(lg, "oss-codes/Coding-Conversational-Dataset-Indic", f"{lg}/ folder (jsonl per topic)", "code",
        "unknown (ShareGPT-style)", "Gap", "file listing only (about 480 files per language folder)", "unknown",
        "unknown (card empty)", "mit", "HF tag", "none", "",
        "excluded in licence table (generator unknown)", "code explanations in the language")
for lg in ["te", "or", "as"]:
    add(lg, "oss-codes/Coding-Conversational-Dataset-Indic", "", "code", "", 0, "file listing (no folder)", "", "",
        "mit", "HF tag", "", "", "absent", "code explanations in the language")
add("all", "l3cube-pune/indic-squad", "train, 10 languages mixed (no language column)", "sft",
    "machine-translated SQuAD", 1185160, "/size (all languages)", "", "translation system not named on card",
    "cc-by-4.0", "HF tag", "span QA but model text: not RL", "first 100 rows are bn (Beng-pure 100)",
    "record only; per-language rows Gap")

# ---- language-specific SFT sets ----
S = [
    ("te", "Telugu-LLM-Labs/telugu_alpaca_yahma_cleaned_filtered_romanized", "train", "translated (model source: Alpaca)", 28910,
     "translator not stated (card has only a licence line)", "cc-by-4.0", "39/39 Telu-pure (telugu_* columns)", "record only: translator unknown; drop the romanised columns"),
    ("te", "Telugu-LLM-Labs/telugu_teknium_GPTeacher_general_instruct_filtered_romanized", "train", "translated (model source: GPTeacher, GPT-4)", 43614,
     "translator not stated", "mit", "49/49 Telu-pure", "record only"),
    ("te", "saillab/alpaca-telugu-cleaned", "train 41,601 + test 10,401", "translated (model source: Alpaca)", 52002,
     "Google Translate (card)", "card text: CC BY-NC (no tag)", "83/87 Telu-pure", "record only: closed translator and closed origin"),
    ("te", "narendarcodes/Telugu-MultiTask-Instruct-77K", "train", "aggregate, model-rephrased", 40000,
     "Adaption pipeline (model not named); card says 77,653 rows, viewer 40,000", "cc-by-sa-3.0", "25/30 Telu-pure",
     "skip: aggregate; includes TyDi QA (benchmark) and aya Telugu rows"),
    ("te", "SuryaKrishna02/aya-telugu-news-articles", "train", "human-templated (upstream of aya Telugu-news-articles)", 467090,
     "none", "apache-2.0", "", "same rows as aya Telugu-news-articles: do not count twice"),
    ("ta", "abhinand/tamil-alpaca", "train", "translated (model source: Alpaca)", 51876,
     "translator not stated on card", "gpl-3.0", "34/34 Taml-pure", "record only (close to licence-table row sft-indic-tamil-alpaca-orca, excluded)"),
    ("mr", "smallstepai/marathi-instruction-tuning-alpaca", "train", "translated (model source: Alpaca)", 48898,
     "not stated (no card text)", "none stated", "50/92 Deva-pure, 9 Latin-dominant", "record only: translator unknown"),
    ("mr", "Telugu-LLM-Labs/marathi_alpaca_yahma_cleaned_filtered", "train", "translated (model source: Alpaca)", 28910,
     "not stated", "none stated", "51/51 Deva-pure (marathi_* columns)", "record only"),
    ("mr", "amitagh/marathi-orca-v05", "train", "translated (model source: OpenOrca GPT-4)", 100000,
     "not stated", "mit", "42/43 Deva-pure (mar_* columns)", "record only: closed-model origin"),
    ("gu", "Tensoic/Alpaca-Gujarati", "train", "translated (model source: Alpaca)", 51978,
     "not stated", "none stated", "99/100 Gujr-pure", "record only"),
    ("gu", "Tensoic/GPTeacher-Gujarati", "train", "translated (model source: GPTeacher)", 43778,
     "not stated (no card)", "none stated", "96/96 Gujr-pure", "record only"),
    ("gu", "thejagstudio/global-gujarati-instruct-tune", "train", "aggregate (indic-align guj_Gujr)", 539114,
     "as indic-align subsets", "other", "36/36 Gujr-pure", "skip: repackages indic-align (incl. Llama subsets)"),
    ("ml", "VishnuPJ/Alpaca_Instruct_Malayalam", "train", "translated (model source: Alpaca)", 52002,
     "not stated", "apache-2.0", "99/100 Mlym-pure", "record only"),
    ("ml", "Tensoic/GPTeacher-Malayalam", "train", "translated (model source: GPTeacher)", 43698,
     "not stated (no card)", "none stated", "79/79 Mlym-pure", "record only"),
    ("ml", "HydraIndicLM/malayalam_alpaca_dolly_67k", "train", "translated (Alpaca + Dolly)", 67017,
     "not stated (no card text)", "none stated", "83/89 Mlym-pure", "record only"),
    ("or", "OdiaGenAI/Odia_Alpaca_instructions_52k", "train", "translated (model source: Alpaca)", 49384,
     "not stated in card", "cc-by-nc-sa-4.0", "62/62 Orya-pure (Odia columns)", "record only"),
    ("or", "OdiaGenAI/dolly-odia-15k", "train", "translated (human source: Dolly)", 15005,
     "not stated in card", "cc-by-nc-sa-4.0", "69/71 Orya-pure", "record only: same Dolly source as indic-align Dolly_T"),
    ("or", "OdiaGenAI/gpt-teacher-instruct-odia-18k", "train", "translated (model source: GPTeacher)", 18194,
     "not stated", "tag cc-by-sa-4.0; card text CC BY-NC-SA 4.0 (conflict)", "81/82 Orya-pure", "record only"),
    ("or", "OdiaGenAI/odia_context_qa_98k", "train", "unknown (context QA)", 98027,
     "not stated", "cc-by-nc-sa-4.0", "100/100 Orya-pure", "record only: how it was made is not stated"),
    ("or", "OdiaGenAI/hardcode_odia_qa_105", "train", "assistant identity Q&A (writer not stated)", 105,
     "not stated", "cc-by-nc-4.0", "100/100 Orya-pure (Odia columns)", "record only: identity prompts name another assistant"),
    ("or", "OdiaGenAI/odia_domain_knowledge_503", "train", "English text about Odisha", 503,
     "not stated", "cc-by-nc-4.0", "0/100 Orya; 100 Latin-dominant", "skip: English"),
    ("pa", "HydraIndicLM/punjabi_alpaca_52K", "train", "translated (model source: Alpaca)", 52002,
     "not stated", "card text: CC BY-NC-SA 4.0 (no tag)", "99/100 Guru-pure", "record only"),
    ("pa", "saillab/alpaca-punjabi-cleaned", "train 41,601 + test 10,401", "translated (model source: Alpaca)", 52002,
     "Google Translate (card)", "card text: CC BY-NC (no tag)", "97/100 Guru-pure", "record only"),
    ("pa", "DebasishDhal99/punjabi-instruction-dataset", "test", "templated benchmark data (IndicQuestionGeneration, IndicHeadlineGeneration)", 245165,
     "none (SQuAD-derived QA)", "none stated; sources CC-BY-NC-4.0", "78/100 Guru-pure", "exclude: built from IndicNLG benchmark sets"),
    ("as", "QCRI/MultiNativQA", "assamese_in train 1,131 (dev 157, test 545)", "native QA (human-checked answers)", 1131,
     "GPT-4 / GPT-4o for query expansion only (#970 row 13)", "cc-by-nc-sa-4.0", "100/100 Beng-pure (question+answer)",
     "candidate: train split only; Beng script, Assamese by task 0 tool"),
    ("as", "sankhyahrick/AssameseQA", "train 1,892 + test 334", "about 50% author-written, 50% from IndicQA (card)", 1892,
     "none", "cc-by-4.0", "54/55 Beng-pure", "candidate (manual half only); IndicQA half is a benchmark"),
    ("as", "Telugu-LLM-Labs/assamese_alpaca_yahma_cleaned_filtered", "train", "translated (model source: Alpaca)", 28910,
     "not stated", "none stated", "50/50 Beng-pure (assamese_* columns)", "record only"),
    ("as", "ananddey/assamese-sft-dataset-v1", "train 58,833 + validation 3,096", "aggregate (indic-align, alpaca and others)", 61929,
     "per source", "apache-2.0", "27/29 Beng-pure", "skip: aggregate"),
    ("as", "axom-ai/axomai-assamese-sft-corpus", "gated (manual)", "not checked", "Gap",
     "not stated", "other: proprietary; companies may not use or fine-tune on it without a commercial agreement (card)", "", "record only: proprietary licence, manual gating; TSAI's call under the 28 Nov rule"),
]
for lg, src, sub, kind, n, gen, lic, snap, status in S:
    add(lg, src, sub, "sft", kind, n, "/size" if isinstance(n, int) else "gated: not counted", "", gen, lic,
        "HF tag / card", "none", snap, status)
for lg, src in [("kn", "Cognitive-Lab/Kannada-Instruct-dataset"), ("kn", "Tensoic/gpt-teacher_kn"), ("kn", "Tensoic/airoboros-3.2_kn")]:
    add(lg, src, "gated (auto)", "sft", "translated (model source)", "Gap", "gated: viewer refused", "",
        "translator not stated", {"Cognitive-Lab/Kannada-Instruct-dataset": "mit", "Tensoic/gpt-teacher_kn": "apache-2.0",
                                   "Tensoic/airoboros-3.2_kn": "cc-by-4.0"}[src], "HF tag", "none", "", "record only")
for lg, src in [("te", "InfoBayAI/Telugu-Non-STEM-Textbook-Dataset"), ("kn", "InfoBayAI/Kannada-STEM-Textbook-Dataset")]:
    add(lg, src, "gated (auto)", "long", "textbook text (sample only, per card)", "Gap", "gated", "textbook authors",
        "none", "cc-by-4.0 tag; card: research and educational use, sample only", "HF tag; card", "none", "",
        "record only: card says the full set is commercial")

# ---- math (language-specific) ----
add("ta", "Vishal0407/GSM8K_TAMIL", "train", "math", "translated GSM8K (train + test: 8,792)", 8792, "/size", "GSM8K crowdworkers",
    "translator not stated", "mit", "HF tag", "not RL: model text; includes GSM8K test", "100/100 Taml-pure",
    "exclude: includes the GSM8K test problems")
add("or", "tripathysagar/odia-gsm8k", "train 7,473 + test 1,319", "math", "translated GSM8K", 8792, "/size",
    "GSM8K crowdworkers", "Cursor subagents, Composer 2.5-fast (card)", "apache-2.0", "HF tag",
    "not RL: model text", "100/100 Orya-pure (odia_* columns)", "train split SFT only if TSAI agrees; test = benchmark")
add("kn", "anirudhlakhotia/kannada-math-qa", "train", "math", "MATH problems (English) with Kannada query/response", 1000,
    "/size", "MATH authors", "not stated", "none stated", "HF tag", "not RL", "18/100 Knda-pure",
    "exclude: MATH is a benchmark (rl-math-hendrycks excluded 21 Nov)")
add("te", "Emulated-Inc/multilingual-grade-school-math-training-pool", "pool.jsonl", "math", "GSM8K translations",
    1, "card table (Telugu row)", "", "per source", "cc-by-4.0", "HF tag", "", "", "effectively none (1 Telugu row)")
add("mr", "sohamnilvaze/marathi_reasoning_benchmark", "train", "eval-only", "benchmark (reasoning MCQ)", 104, "/size",
    "not stated", "not stated", "cc-by-4.0", "HF tag", "", "99/100 Deva-pure", "exclude: benchmark")
add("or", "Piyushdash94/odia_reasoning_benchmark", "train", "eval-only", "benchmark (reasoning)", 127, "/size",
    "not stated", "not stated", "cc-by-4.0", "HF tag", "", "74/100 Orya-pure", "exclude: benchmark")
add("ta", "snegha24/Tamil_tnpscExam", "train", "eval-only", "exam MCQ (TNPSC papers; INCLUDE columns)", 516, "/size",
    "exam setters", "none", "row field: open; source PDFs on exam-prep sites", "first-rows", "choice answer, but general knowledge",
    "100/100 Taml-pure", "exclude: INCLUDE-style exam items (benchmark-like), facts out of v0 families")
add("ml", "roshansk23/Malayalam_KPSC_MCQ_Datasets", "train", "eval-only", "exam MCQ (Kerala PSC paper; INCLUDE columns)", 371,
    "/size", "exam setters", "none", "apache-2.0 tag; row field: open", "HF tag; first-rows",
    "choice answer, but general knowledge", "86/100 Mlym-pure", "exclude: as above")

# ---- RL: Team 10 templates (main 4464cddb) ----
for lg in L9:
    if lg == "ta":
        add(lg, "teams/10-post-training/rl/indic/templates/indic_templates.yaml", "ta_appalam_sub, ta_pen_mult (F1)", "rl",
            "human-written templates", 2, "file on main 4464cddb", "ranjani-cse", "none", "repo", "lab repo", "F1",
            "", "train (team2_reviewer truesrini, #781)", "F2-F6 templates")
    elif lg == "te":
        add(lg, "teams/10-post-training/rl/indic/templates/indic_templates.yaml", "none; seed te_passage_who (F5) is eval-only, model-written",
            "rl", "human-written templates", 0, "file on main 4464cddb; indic_prompts_v0.md section 5", "", "", "repo", "lab repo",
            "F1, F3, F5 list te", "", "gap: te_f1_change and te_f6_minutes mechanics ready, Telugu author asked",
            "F1, F6 now; then F3, F5")
    else:
        fam = {"kn": "F1, F5 list kn", "mr": "F2 lists mr"}.get(lg, "no family lists this language yet")
        add(lg, "teams/10-post-training/rl/indic/templates/indic_templates.yaml", "none", "rl", "human-written templates", 0,
            "file on main 4464cddb", "", "", "repo", "lab repo", fam, "", "gap", "F1 and F6 first (integer answers)")
add("as", "sankhyahrick/AssameseQA", "author-written half (about 50% of rows, per card)", "rl",
    "author-written passages + span answers", "Gap (half per card)", "card", "dataset author", "none", "cc-by-4.0",
    "HF tag", "F5-like (span)", "", "candidate if the two halves can be told apart; ask TSAI / Team 9")

# ---- long context: corpus-v1 shards of 30 Nov (shard-v1, p1536), ../long_docs_v1.py ----
# Native = staged packs that are not sangraha-s; the translated sangraha-s packs are listed apart.
LONG = {"te": (219, 2923643, 8), "ta": (222, 2873689, 11), "kn": (110, 1322903, 9), "mr": (236, 3043547, 7),
        "gu": (250, 3315113, 12), "ml": (331, 4452413, 16), "or": (92, 1177440, 13)}
LONG_T = {"te": (143, 1749540, 0), "kn": (215, 2770591, 1), "ta": (185, 2443423, 3)}
SHARDS = "ERA corpus-v1 shards (shard-v1, p1536, train; 30 Nov)"
for lg in L9:
    if lg in LONG:
        d, t, o = LONG[lg]
        add(lg, SHARDS, f"native staged packs: docs 8,192-32,768 tokens ({t:,} tokens); {o} over 32,768", "long",
            "raw native text (no Q&A)", d, "long_docs_v1.py on idx.npy (staged, not sangraha-s)", "web authors", "none",
            "per pack (licence table Stage 0)", "pack_table", "none", "", "raw passages only",
            "long-document Q&A to be written by readers")
        if lg in LONG_T:
            d, t, o = LONG_T[lg]
            add(lg, SHARDS, f"translated sangraha-s: docs 8,192-32,768 tokens ({t:,} tokens); {o} over 32,768", "long",
                "raw machine-translated text (no Q&A)", d, "long_docs_v1.py on idx.npy (sangraha-s)",
                "machine translation (Sangraha synthetic)", "none", "per pack (licence table Stage 0)", "pack_table",
                "none", "", "not native: machine-translated", "long-document Q&A to be written by readers")
    else:
        add(lg, SHARDS, "no pack for this language in corpus v1", "long", "", 0, "long_docs_v1.py", "", "", "", "",
            "", "", "gap", "long documents and Q&A")

# ---- eval-only benchmarks (never train) ----
B14 = ["te", "ta", "kn", "mr", "gu", "ml", "or", "pa", "as"]
EVAL = [
    ("ai4bharat/indic-gsm8k", "math", 1319, B14, "GSM8K test, LLM-translated (part human-corrected)", "apache-2.0"),
    ("ai4bharat/indic-math-500", "math", 500, B14, "MATH-500, LLM-translated", "apache-2.0"),
    ("ai4bharat/indic-jee-bench", "math", 515, B14, "JEEBench, LLM-translated", "mit"),
    ("ai4bharat/indic-aime-2026", "math", 30, B14, "AIME 2026, LLM-translated", "cc-by-nc-sa-4.0"),
    ("ai4bharat/indic-frontier-math", "math", 12, B14, "FrontierMath samples, LLM-translated", "apache-2.0"),
    ("ai4bharat/indic-humaneval", "code", 164, B14, "HumanEval, LLM-translated", "apache-2.0"),
    ("ai4bharat/indic-mbpp", "code", 500, B14, "MBPP test, LLM-translated", "apache-2.0"),
    ("sarvamai/gsm8k-indic", "math", 1319, ["te", "ta", "kn", "mr", "gu", "ml", "or", "pa"], "GSM8K test, translated (method not stated)", "none stated"),
    ("CohereLabs/global-mgsm", "math", 250, ["te", "ta", "kn", "gu"], "MGSM (te: MGSM-Rev2; ta/kn/gu: low-resource translations)", "per source"),
    ("juletxara/mgsm", "math", 250, ["te"], "MGSM test (+8 train exemplars)", "cc-by-sa-4.0"),
    ("ai4bharat/IndicQA", "sft", "Gap", ["te", "ta", "kn", "mr", "gu", "ml", "or", "pa", "as"], "IndicXTREME QA (expert-written)", "cc-by-4.0"),
    ("ai4bharat/IndicSentiment", "sft", "Gap", ["te", "ta", "kn", "mr", "ml", "or", "as"], "IndicXTREME sentiment", "none stated"),
    ("ai4bharat/MILU", "sft", "Gap", ["te", "ta", "kn", "mr", "gu", "ml", "or", "pa"], "MILU (gated)", "cc-by-4.0"),
    ("CohereLabs/include-base-44", "sft", "Gap", ["te", "ta", "ml"], "INCLUDE exam benchmark", "apache-2.0"),
]
IFE = {"as": 257, "gu": 377, "kn": 340, "ml": 384, "mr": 350, "or": 366, "pa": 405, "ta": 430, "te": 375}
for src, part, n, langs, what, lic in EVAL:
    for lg in langs:
        add(lg, src, what, "eval-only", "benchmark", n, "/size" if n != "Gap" else "not counted", "", "", lic, "HF tag",
            "", "", "exclude: benchmark (eval only)")
for lg, n in IFE.items():
    add(lg, "ai4bharat/IndicIFEval", f"trans 490 + ground {n}", "eval-only", "benchmark", 490 + n, "/size", "", "",
        "cc-by-4.0", "HF tag", "", "", "exclude: benchmark (S17 lists it for evaluation)")


def main():
    d, outp = sys.argv[1], sys.argv[2]
    rev = {}
    for f in os.listdir(os.path.join(d, "api")):
        j = json.load(open(os.path.join(d, "api", f), encoding="utf-8"))
        if isinstance(j, dict) and j.get("id"):
            rev[j["id"]] = (j.get("sha") or "")[:10]
    rev["teams/10-post-training/rl/indic/templates/indic_templates.yaml"] = "4464cddb"
    with open(outp, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        for r in ROWS:
            r["revision"] = rev.get(r["source"], "")
            w.writerow(r)
    print(len(ROWS), "rows;", "sources without revision:",
          sorted({r["source"] for r in ROWS if not r["revision"]}))


if __name__ == "__main__":
    main()
