# Run report: KE2 (first draft)

**Date:** 9 Dec 2026
**Owner of this section:** KE2
**Outline:** `report/report_outline.md`

The text between the horizontal lines below is the section. The review record after it is for the pull request only.

---

## KE2

[text: waiting for TSAI. What KE2 is, and how the model uses it, go here once TSAI publishes the model design]

### What the KE2 team did

KE2 is the lab team that tests its embedding method on the lab's tokenizer.
TSAI reviews the work of the lab at fixed review points, called gates.
TSAI took the decisions on KE2 at the gates, and the results of the team were part of the evidence.

- At Gate 2, TSAI accepted the KE2 team's check of the tokenizer candidate C3 ([#372](https://github.com/theschoolofai/era-v5-lab/pull/372)).
- At Gate 3, TSAI chose the KE2 output head for the model, in place of the dense untied head ([#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702)).
  The output head is the last part of the model, which scores each token as the next token.
  A dense untied head is the standard output head.
- The KE2 team gave Architecture reference values for the KE2 layers ([#765](https://github.com/theschoolofai/era-v5-lab/pull/765)).
  With these values, the training code can be checked against the KE2 team's own version.
- Architecture added the KE2 output head to the training code on 24 Nov 2026 ([#717](https://github.com/theschoolofai/era-v5-lab/pull/717)).
  The second dry run used this head.

C3 and p1536 are names of tokenizer candidates. The lab froze p1536 for training.

### How the team checked its work

The KE2 team checked its code against references that do the same maths in float64 (double precision).
Its checks of speed and correctness are in the section Training Speed and Correctness.

The team also studied the frozen tokenizer p1536 ([#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448)).
Some token IDs hold only part of a character, so their bytes are not valid text on their own.
The team listed these IDs.
It also counted, for each language, the words that the tokenizer splits inside a character.
Such a word needs more tokens than a word that the tokenizer keeps whole.
The counts are [number: waiting for TSAI].

### A converter for the data pipeline

IndicCorpV2 is a source of Indian-language text that comes as plain text files.
The KE2 team wrote a converter for these files, with its tests ([#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511)).
TSAI ruled what a document is in these files, and the converter follows the rulings.
The converter reads one byte range of a file and writes each line that the range owns as one document.
It reads its own output back and compares it with the input before it marks the work as done.
[text: waiting for TSAI, whether the data of the main run uses this converter]

### Experiments for Capstone Lab 5

For Capstone Lab 5, the KE2 team ran small experiments on [text: waiting for TSAI, the design changes that the team tested] ([#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205)).
It also wrote [text: waiting for TSAI, a step of the growth tests] for the Architecture team ([#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431)).
TSAI keeps the list of new results, because unpublished work stays internal.
[text: waiting for TSAI, the results that TSAI publishes]

### Running a KE2 model outside the lab code

This part is written by the Quantization team, which makes the files that people download and run.
Standard tools such as Hugging Face Transformers, llama.cpp and Ollama have no KE2 layers.
The team listed the parts of the model that these tools cannot run, with KE2 among them ([#185](https://github.com/theschoolofai/era-v5-lab/pull/185), [#424](https://github.com/theschoolofai/era-v5-lab/pull/424)).

**Export.**
The team wrote an export that turns a lab checkpoint with KE2 layers into a standard Hugging Face model ([#762](https://github.com/theschoolofai/era-v5-lab/pull/762), [#777](https://github.com/theschoolofai/era-v5-lab/pull/777), [#780](https://github.com/theschoolofai/era-v5-lab/pull/780)).
[text: waiting for TSAI, how the export writes the KE2 layers]

The export refuses a part that the target format cannot hold exactly, unless the user asks to drop it.
Some parts are dropped without asking, because the served model does not need them.
They are the multi-token prediction head and a router bias that never picks an expert, such as an all-zero one.
The export records every part it drops.
A second target format keeps more of the model exactly ([#838](https://github.com/theschoolofai/era-v5-lab/pull/838)).
In a test, the exported output layer gave the same scores as the KE2 output head of the training code ([#1890](https://github.com/theschoolofai/era-v5-lab/pull/1890)).
The tolerance of that test is [number: waiting for TSAI].

**The tokenizer in the served file.**
llama.cpp and Ollama read the tokenizer from the model file, which is a GGUF file.
The team put the frozen tokenizer into GGUF files and compared their token IDs with the lab tokenizer ([#427](https://github.com/theschoolofai/era-v5-lab/pull/427), [#467](https://github.com/theschoolofai/era-v5-lab/pull/467), [#646](https://github.com/theschoolofai/era-v5-lab/pull/646)).
A GGUF file cannot hold every step of the lab tokenizer, so some plain-text prompts get other token IDs.
The share of such prompts per language is [number: waiting for TSAI].
With the Tokenizer team, the team wrote an encoder that gives the IDs of the lab tokenizer ([#1476](https://github.com/theschoolofai/era-v5-lab/pull/1476)).
Its round-trip report names the cause of each difference.
In the dictionary of the main run, some rows repeat the text of an earlier row.
llama.cpp refuses to load a file with repeated texts.
The team's check finds these rows, and tests a map of each repeated ID to the first ID with that text ([#1859](https://github.com/theschoolofai/era-v5-lab/pull/1859)).

**Ollama.**
The team packaged the model for Ollama as it ships, so that people can pull it from Hugging Face and run it ([#834](https://github.com/theschoolofai/era-v5-lab/pull/834)).
The test used a stand-in checkpoint with the shape of the second dry run and random weights.
On it, Ollama read every prompt as the same token IDs as llama.cpp.
It gave the same text as llama.cpp on all but a few prompts.
Those few were one Punjabi prompt, where random weights give nearly equal scores, so a near-tie can go either way.

**What this part cannot tell.**
Every test above used stand-in checkpoints or small heads, not a trained checkpoint of the main run.
The size, speed and quality of the quantized files go in the section Quantization and Serving, after the main run.

### What this section cannot tell

This section states no part of the KE2 design, and no result that TSAI has not approved.
The small experiments used much smaller models and much less text than the main run.
[text: waiting for TSAI. The limits that apply to the published design go here]

---

## Review record (remove this section before publishing)

This record is public, like the rest of the pull request. Put only public facts in it: yes or no, and links to
public pull requests. Never link to the CAP chat.

How to fill it:

1. KE2 writes the section, or sends the text to Release.
2. Release edits for style only, and sends the edit back.
3. The KE2 lead gives an OK in a pull request comment.
4. Write `[number: waiting for TSAI]` for any number that TSAI has not approved.
5. Run `python teams/11-release/style/check_style.py <this file> --numbers` and clear every error.
6. TSAI approves and merges this pull request.

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Opening: what KE2 is, and how the model uses it | KE2 | Waits until TSAI publishes the model design ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)) | KE2: no |
| What the KE2 team did | KE2 | `updates/gate2.md`, `updates/gate3.md`, `updates/gate4.md`, `teams/04-ke2/gate3.md`, [#372](https://github.com/theschoolofai/era-v5-lab/pull/372), [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702), [#717](https://github.com/theschoolofai/era-v5-lab/pull/717), [#765](https://github.com/theschoolofai/era-v5-lab/pull/765) | KE2: no |
| How the team checked its work | KE2 | `teams/04-ke2/raw_bytes/README.md`, [#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448) | KE2: no |
| A converter for the data pipeline | KE2 | `teams/04-ke2/txt_pieces/README.md`, [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511) | KE2: no |
| Experiments for Capstone Lab 5 | KE2 | [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205), [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) | KE2: no |
| Not in the text yet: the KE2 team's tool for the dictionary of the main run | KE2 | [#1515](https://github.com/theschoolofai/era-v5-lab/pull/1515). It describes part of the model design, so it waits for TSAI | KE2: no |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request

Parts written by another team (kept in their own table, so that this record and [#1980](https://github.com/theschoolofai/era-v5-lab/pull/1980) do not overlap):

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Running a KE2 model outside the lab code | Quantization, with KE2 for the wording on KE2 | `teams/12-quantization/docs/unsupported_parts.md`, `teams/12-quantization/ollama/`, [#185](https://github.com/theschoolofai/era-v5-lab/pull/185), [#424](https://github.com/theschoolofai/era-v5-lab/pull/424), [#427](https://github.com/theschoolofai/era-v5-lab/pull/427), [#467](https://github.com/theschoolofai/era-v5-lab/pull/467), [#646](https://github.com/theschoolofai/era-v5-lab/pull/646), [#762](https://github.com/theschoolofai/era-v5-lab/pull/762), [#777](https://github.com/theschoolofai/era-v5-lab/pull/777), [#780](https://github.com/theschoolofai/era-v5-lab/pull/780), [#834](https://github.com/theschoolofai/era-v5-lab/pull/834), [#838](https://github.com/theschoolofai/era-v5-lab/pull/838), [#1476](https://github.com/theschoolofai/era-v5-lab/pull/1476), [#1859](https://github.com/theschoolofai/era-v5-lab/pull/1859), [#1890](https://github.com/theschoolofai/era-v5-lab/pull/1890) | Quantization: no; KE2: no |
