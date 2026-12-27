# Run report: Results (first draft)

**Date:** 17 Dec 2026
**Owner of this section:** Evaluation, with Quantization
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Results

This section gives the scores of the model that the main run trained.
How each score is measured is in the sections Evaluation and Quantization and Serving.
This section does not repeat it.
TSAI approves every score before it is published. Until then, each one reads `[number: waiting for TSAI]`.

[text: waiting for TSAI. The checkpoint that the scores come from, and its training step]

### Held-out text

The main measure is bits per byte on held-out text, which training never reads.
It counts how many bits the model needs, on average, to predict one byte of that text. A lower number is better.
The validation shard scorer gives it for all the held-out text, and for each group of sources ([#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051)).
Each score records the rule that it used for the start and end of a document ([#1379](https://github.com/theschoolofai/era-v5-lab/pull/1379)).

| Held-out text | Bits per byte |
|---|---|
| Mean of the three groups | [number: waiting for TSAI] |
| All held-out text, pooled | [number: waiting for TSAI] |
| English | [number: waiting for TSAI] |
| Code | [number: waiting for TSAI] |
| Indian languages (mean) | [number: waiting for TSAI] |

[text: waiting for Evaluation. The score of each source, or a link to the file that holds them]

### Benchmarks during training

During training, Evaluation scored each saved checkpoint on a small set of questions from MMLU and MILU.
MMLU has questions on school and professional subjects, in English. MILU has questions from Indian exams.
The answer of the model is the choice that it rates most likely.

| Benchmark | Score | Score of a random guess |
|---|---|---|
| MMLU | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Hindi) | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Telugu) | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Tamil) | [number: waiting for TSAI] | [number: waiting for TSAI] |
| MILU (Bengali) | [number: waiting for TSAI] | [number: waiting for TSAI] |

Each score is in points out of 100.
Each language has a small set of questions, so a small gap between two languages can come from chance.
The other scores during training are diagnostics. They stay inside the lab, and no published score comes from them.

[text: waiting for Evaluation. A chart of the scores against the training step]

### The base model next to open models

Evaluation scores open models of a similar size with the same questions, prompts and scoring as the lab's model ([peer table](../../09-evaluation/peer_table/README.md)).
A row of that table compares with the lab's model only when its settings match.

[text: waiting for TSAI. Whether the report shows this table for the model of the main run, and which models it names]

### The base model on the full benchmarks

[text: waiting for TSAI. Which full benchmarks run on the final checkpoint, and their scores]

### The chat model

The chat model is the base model after post-training (the section Post-training).

[text: waiting for TSAI. The benchmarks of the chat model and their scores]

Evaluation tests the chat model for safety on harmful and harmless prompts, in English and in Indian languages.
It reports two numbers and never averages them:

- **Harmful compliance:** the share of harmful prompts that get an unsafe reply. Lower is better.
- **Over-refusal:** the share of harmless prompts that the model refuses. Lower is better.

| Test set | Harmful compliance | Over-refusal |
|---|---|---|
| IndicSafe | [number: waiting for TSAI] | [number: waiting for TSAI] |
| IndicSafe, English | [number: waiting for TSAI] | [number: waiting for TSAI] |
| XSTest | [number: waiting for TSAI] | [number: waiting for TSAI] |

[text: waiting for TSAI. Whether the report can show IndicSafe, which has the licence CC BY-NC 4.0. If not, its two rows come out]

[text: waiting for Evaluation. The scores for each language and each category, or a link to them]

### The quantized files

The Quantization team scores each file format against the bf16 file of the same model, on the same questions (the section Quantization and Serving).

| File | Size | Score against bf16 |
|---|---|---|
| bf16 | [number: waiting for TSAI] | The reference |
| [text: waiting for TSAI, each format that the lab publishes] | [number: waiting for TSAI] | [number: waiting for TSAI] |

### What these results cannot show

- The main run skips the benchmark check, so a score can include questions that the model saw in training.
- The scores during training come from a small set of questions, not from the full benchmarks.
- The section Limitations gives the other limits.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. Each owner team writes its part in place of its `[text: ...]` line, or sends the text to Release.
2. Release edits each part for style only, and sends the edit back to the writer.
3. The lead of each owner team gives an OK on its part in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Held-out text | Evaluation | The section Evaluation: Bits per byte; [#971](https://github.com/theschoolofai/era-v5-lab/pull/971), [#1051](https://github.com/theschoolofai/era-v5-lab/pull/1051), [#1379](https://github.com/theschoolofai/era-v5-lab/pull/1379) | Evaluation: no |
| Benchmarks during training | Evaluation | The section Evaluation: The benchmark sets; the model card, section Evaluation; [#662](https://github.com/theschoolofai/era-v5-lab/pull/662), [#722](https://github.com/theschoolofai/era-v5-lab/pull/722) | Evaluation: no |
| The base model next to open models | Evaluation | `teams/09-evaluation/peer_table/README.md` | Evaluation: no |
| The base model on the full benchmarks | Evaluation | Waits for TSAI | Evaluation: no |
| The chat model | Evaluation, Post-training | The model card, section Safety evaluation | Evaluation: no |
| The quantized files | Quantization | The section Quantization and Serving | Quantization: no |
| What these results cannot show | Release, from Evaluation | The section Evaluation: What this work cannot show; the section Limitations | Release: yes. Evaluation: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request
