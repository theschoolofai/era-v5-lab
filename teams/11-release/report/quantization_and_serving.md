# Run report: Quantization and Serving (first draft)

**Date:** 15 Dec 2026
**Owner of this section:** Quantization
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## Quantization and Serving

A trained model stores its weights in the format bf16.
Quantization stores the weights with fewer bits, so the file is smaller and runs on ordinary machines.
The cost is a small change in the answers of the model.
The Quantization team makes the files that people download and run, and measures what each file loses.

How the lab runs a KE2 model outside the lab code is in the Quantization team's part of the section KE2, proposed in [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000).
That part covers the export to a standard Hugging Face model, the tokenizer in the served file, and the Ollama package.
How the export writes the KE2 layers is [text: waiting for TSAI].
This section does not repeat that part.

### Choosing a file format before the main run

llama.cpp is a common program that runs a model on an ordinary computer.
It reads GGUF files, and each GGUF format stores the weights with a different number of bits.
Q8_0 uses the most bits of the quantized formats that the team tested, and Q4_K_M uses fewer.

The team chose its formats before the main run, on public models ([bit-width proposal](../../12-quantization/docs/bitwidth_proposal.md)).
It scored each format against the bf16 file of the same model, on the same questions.
The tasks were MMLU, ARC-Challenge and, in Indian languages, Belebele.
A format fails a task when its drop is larger than the task's limit.
It also fails when a paired test says that the drop is not chance.
The limits are [number: waiting for TSAI].
The team does not raise a limit to make a format pass.

The result, on every public model that the team scored:

- Q8_0 passed every task. The team proposes it as the format to ship, with bf16 kept as the reference.
- Q6_K passed on every model where it was scored, and is the candidate when the file must be smaller. It must pass on the lab's own model first.
- Q5_K_M passed on some models and failed MMLU on others. A format that depends on the model cannot be the default.
- Q4_K_M failed MMLU on every model. On the Indian-language model, it also lost points in every Belebele language.

The drops for each model and format are [number: waiting for TSAI].
The file sizes, as a share of the bf16 file, are [number: waiting for TSAI].
TSAI decides the format that ships. [text: waiting for TSAI, the decision on the format]

### From a checkpoint to a served file

The team wrote one job, `quantize_eval.py`, that takes a lab checkpoint to GGUF files and their scores, with no manual step ([README](../../12-quantization/README.md)).
The job needs the run's sequence length as an input, with no default ([#1570](https://github.com/theschoolofai/era-v5-lab/pull/1570)).
It runs these steps:

1. It exports the checkpoint, and stops if the exported model and the lab code give different scores.
2. It converts the export to a bf16 GGUF file with the frozen tokenizer. It compares the answers of llama.cpp on that file with the answers of the lab code, and reports the result.
3. On request, it checks that llama.cpp gives the token IDs of the lab tokenizer on held-out text, and reports the result.
4. It writes each quantized format and scores it.

The job keeps the router of each layer at full precision and the output layer at Q8_0.
It checks both in every file, and stops if either has fewer bits than Q8_0.
The router is the part that sends each token to its experts.
For each file, the job records its hash, its size and its scores, and the hashes of the checkpoint and the tokenizer.

### Serving with vLLM

vLLM is a server that answers many requests at once on a GPU.
The team wrote a plan for serving the model with vLLM ([serving plan](../../12-quantization/docs/serving_plan.md)).
For the first served checkpoint, it chose these settings:

- Prefix caching is on, so the server does not recompute a start of a prompt that it has already seen.
- The server does not use FP8 weights, which have fewer bits than bf16, until they are scored against bf16 on the same server.
- Expert parallelism is off, because the whole model fits on one GPU at the sizes tested.

### Results on the model of the main run

The size of each file is [number: waiting for TSAI].
The speed of each file is [number: waiting for TSAI].
The score of each file against bf16 is [number: waiting for TSAI].
[text: waiting for TSAI, the files that the lab publishes]

### What is open

Fixes merged on 15 Dec 2026 prepare the job for the dictionary of the main run:

- The scoring step refuses a tokenizer larger than p1536, because its text test would score a dictionary model on the wrong IDs ([#2066](https://github.com/theschoolofai/era-v5-lab/pull/2066)).
- The export now holds each table once, at the size of the final dictionary, so the export fits in memory ([#2067](https://github.com/theschoolofai/era-v5-lab/pull/2067)).

Scoring a dictionary model needs prompts given as the token IDs of the lab's encoder.
That test is [text: waiting for TSAI].

### What this section cannot tell

The choice of format comes from public models, not from the model of the main run.
Each score comes from one run of each test.
The Ollama test in the Quantization team's part of the section KE2, proposed in [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000), used a stand-in with random weights, not a trained model.
Its answers show that the files run, not how good the model is.
The job has not run on a trained checkpoint of the main run yet.

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. The Quantization team checks the text, or sends changes.
2. Release edits for style only, and sends the edit back.
3. The Quantization lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening, and the link to the KE2 part | Quantization | [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000) | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| Choosing a file format before the main run | Quantization | `teams/12-quantization/docs/bitwidth_proposal.md` (version 2, updated 30 Nov 2026), `teams/12-quantization/eval_wide/results/RESULTS.md` | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| From a checkpoint to a served file | Quantization | `teams/12-quantization/README.md` (Week 3) | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| Serving with vLLM | Quantization | `teams/12-quantization/docs/serving_plan.md` | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| Results on the model of the main run | Quantization | Waits for the main run | Quantization: yes, placeholder only ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| What is open | Quantization | [#2066](https://github.com/theschoolofai/era-v5-lab/pull/2066), [#2067](https://github.com/theschoolofai/era-v5-lab/pull/2067) | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |
| What this section cannot tell | Quantization | `teams/12-quantization/ollama/smoke_standin.md`, [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000) | Quantization: yes ([comment on #2135](https://github.com/theschoolofai/era-v5-lab/pull/2135#issuecomment-7741590084)) |

- [x] The text names teams only, and no person
- [x] The text states no model design detail
- [x] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [x] A team member commented on this pull request
- [ ] TSAI approved this pull request
