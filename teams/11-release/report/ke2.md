# Run report: KE2 (first draft)

**Date:** 14 Dec 2026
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
This part lists its other checks.
The part Where each claim comes from links each claim to its pull requests, and says what their tests check.

#### A proof, with a test for each step

The KE2 team wrote a proof about [text: waiting for TSAI, what the proof shows] in its first week ([#99](https://github.com/theschoolofai/era-v5-lab/pull/99)).
Tests check each lemma and theorem of the proof on strings built to reach every case.
Another test checks the main theorem on every token of the tokenizer that the lab used at the time.
That test needs the files of that tokenizer, so it is skipped without them.

#### The same token IDs on a GPU, in every run

For Gate 2, the KE2 team ran a check on a GPU ([#268](https://github.com/theschoolofai/era-v5-lab/pull/268), merged through [#349](https://github.com/theschoolofai/era-v5-lab/pull/349)).
It checked that [text: waiting for TSAI, the input side of the model] maps every token ID back to itself.
It ran the check in fresh processes, at several batch sizes, in float32 with TF32 off.
TF32 is a GPU setting that computes float32 matrix products with fewer bits.
In every run, every ID came back as itself, the same as a float64 reference on a CPU.
The float scores repeated bit for bit within one batch size, but not across batch sizes.
So the team compares scores across batch sizes or machines with a tolerance, and token IDs exactly.
This check used the tokenizer of the lab at Gate 2, before the lab froze p1536.

#### Other teams' copies of the KE2 output head

The Performance team copied the Architecture team's version of the KE2 output head into its own code.
The KE2 team checked that copy against the reference values that it gave Architecture ([#1007](https://github.com/theschoolofai/era-v5-lab/pull/1007)).
The check covers every token ID of p1536, on a CPU and on a GPU.
It compares the scores, the dropout and every gradient with a float64 reference.
It also runs with faults put in on purpose, such as swapped bytes, and each fault makes it fail.
The check pins the copied file by its hash.
If the file changes, the check ends STALE instead of PASS, so an old pass cannot stand for new code ([#1059](https://github.com/theschoolofai/era-v5-lab/pull/1059)).

#### A second form of the output head

For Capstone Lab 5, the KE2 team wrote [text: waiting for TSAI, a second form of the output head] ([#1069](https://github.com/theschoolofai/era-v5-lab/pull/1069)).
On every token ID of p1536, it gave the same scores and gradients as the head in training, within the tolerance of each check.
TSAI's review asked for more checks, and the team added them ([#1070](https://github.com/theschoolofai/era-v5-lab/pull/1070)).
Over two optimiser steps, the parameters and the scores of both forms stay equal within a tolerance.
The saved state of each form loads into the other, and every loaded tensor is equal.

#### Bytes that are not whole characters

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

### What the KE2 team gave the other teams

Much of the KE2 team's work went into the code and the tests of other teams.
This part lists those pieces in one place.
The checks of each piece are in How the team checked its work, and in the section Training Speed and Correctness.

| Team | What the KE2 team gave | Pull requests |
|---|---|---|
| Architecture | The handoff of the reference version of the KE2 output head, with the questions that its integration raised | [#694](https://github.com/theschoolofai/era-v5-lab/pull/694) |
| Architecture | Reference values for the KE2 layers: inputs, outputs and gradients from the team's float64 code, with tolerances. The training code is checked against them | [#765](https://github.com/theschoolofai/era-v5-lab/pull/765) |
| Architecture | Switches in the training code for the team's design experiments, each off by default. With every switch absent, the model is the same as before, byte for byte | [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196) |
| Architecture | A step for the growth tests. It grows the number of experts by copying each parent expert, and carries the optimiser state of the copies. A separate step adds seeded noise to the router rows of the new experts. The section Growth reports the tests | [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) |
| Performance | The check of the Performance team's copy of the KE2 output head against the reference values above | [#1007](https://github.com/theschoolofai/era-v5-lab/pull/1007), [#1059](https://github.com/theschoolofai/era-v5-lab/pull/1059) |
| Performance | The referee that each faster version of the KE2 output head had to pass before its time counted | [#1130](https://github.com/theschoolofai/era-v5-lab/pull/1130), [#1139](https://github.com/theschoolofai/era-v5-lab/pull/1139), [#1163](https://github.com/theschoolofai/era-v5-lab/pull/1163), [#1174](https://github.com/theschoolofai/era-v5-lab/pull/1174), [#1191](https://github.com/theschoolofai/era-v5-lab/pull/1191), [#1210](https://github.com/theschoolofai/era-v5-lab/pull/1210), [#1266](https://github.com/theschoolofai/era-v5-lab/pull/1266) |
| Infrastructure | An option in the restart test, so that it can run a model from another team's code. The KE2 team then ran the test on a small model with the KE2 output head | [#1197](https://github.com/theschoolofai/era-v5-lab/pull/1197) |
| Tokenizer | The KE2 half of a joint task on a longer list of units on top of p1536. The Tokenizer team's shared table ([#924](https://github.com/theschoolofai/era-v5-lab/pull/924)) left the KE2 columns blank, and they are still blank. The KE2 team's measurements for them, the cost of scoring the longer list and a short screen of the units, are in [#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098) | [#924](https://github.com/theschoolofai/era-v5-lab/pull/924), [#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098) |
| Data A and Data B | The converter for the IndicCorpV2 text files. The hash of each converted piece is carried through the cleaning stage and the shard stage, so it can be checked after download | [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511) |
| Quantization | A note on exporting [text: waiting for TSAI, the input side of the model] as a standard table. A check covers every token ID | [#628](https://github.com/theschoolofai/era-v5-lab/pull/628) |

### How the team ran its small experiments

The part Experiments for Capstone Lab 5 reports the experiments.
This part gives the method of the screens: the short training runs that compare one change against a base.
It does not cover every experiment; the tests of the growth step, for example, have their own method in their pull requests.
The method is here so that a reader can judge the results of the screens when TSAI publishes them.
The Architecture team's rule for its own design tests is in the section Model Design.

**The compute.**
TSAI ruled that these experiments get no time on the lab's GPUs, and that each run stays short ([#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098), [#1113](https://github.com/theschoolofai/era-v5-lab/pull/1113)).
So the team ran them on GPUs that are free to use, outside the lab's cluster, in float32.
The training text was public stand-in text from the Tokenizer team, not the lab's training text.

**One change at a time.**
Each arm changes one setting of the same base model and keeps every other setting.
Every arm reads the same text in the same order for a given seed.
Where the budget allowed, each arm ran at a second seed.
The team then reads the difference between an arm and the base at the same seed, not the absolute scores.
The base itself moves between seeds, so a difference across seeds says little.

**A kill rule.**
At a fixed point in training, a run that is behind the base by more than a set margin stops.
The margin is [number: waiting for TSAI].
A stopped run is recorded as a negative result, and it has no final score.
The base and a few arms are exempt, so that their checkpoints survive for later tests ([#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205)).

**Records.**
Each arm runs in its own process, so a crash stops one arm only.
Each run's record names the commit of the code, the hashes of its inputs, the seed and the kind of GPU.
It also records the time per step, the peak memory and the share of the step spent in the optimiser.
Speeds measured on different GPUs are not compared; only the scores are.
The checkpoints stay outside the repository, and the record holds their hashes.
Before training, a test compares the parameter count of each arm with a formula.
Every arm also ran on a CPU for a few steps before the screen ([#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200)).

**The Lab 5 evidence list.**
The team keeps the Lab 5 evidence list ([#1113](https://github.com/theschoolofai/era-v5-lab/pull/1113)).
Each row names the task, the pull request, the command that ran and the number format it ran in.
It also names the check that TSAI asked for, and the status.
Every number in the list points to the file or the pull request that holds it.
A measurement that did not happen is marked not measured, with the reason.
Release's check reads the list and flags any commit hash that is neither on main nor the head of the cited pull request ([#1100](https://github.com/theschoolofai/era-v5-lab/pull/1100)).

### What the tokenizer study found for the data

The study of p1536 in How the team checked its work counted the words that the tokenizer splits inside a character ([#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448)).
This part gives what the study found beyond the counts, and what followed from it.

- Most split words come from a merge, not from a rare character.
  The tokenizer learnt a token that holds whole letters plus the first bytes of the next letter.
  The rest of that letter becomes a second token.
  Common words in several Indian languages are written this way.
  Characters that the tokenizer can write only as raw bytes are rare in most languages measured.
- Where a character has no merge at all, so that only byte tokens write it, it is mostly a text-quality problem, not a word.
  The cases are a zero-width space, a narrow no-break space, and Vedic accent signs in Sanskrit text.
  In English text, the case is quotes from old Windows text read with the wrong encoding.
  Whether the cleaner removes or maps these characters is for Data A and TSAI.
  The study only reports what the tokenizer does with them.
- The bytes of such a token are not text on their own.
  So text from generated token IDs must be decoded as one byte sequence, never one ID at a time.
  One such ID on its own gives a replacement character.
- The study gave the data run its own findings.
  The Hindi files of IndicCorpV2 are one file cut by byte count, and one cut falls inside a character.
  A reader that takes each file on its own loses that character and splits the line.
  A cut at an arbitrary byte offset often lands inside a character.
  It lands inside a line in almost every case measured.
  TSAI's rulings on the converter follow from this ([#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489)).
  A piece owns the lines that start inside it, and reads on to the end of its last line.
  The files of one pack are read as one stream.
  So no document is cut inside a character, wherever the piece was cut.

### Experiments for Capstone Lab 5

For Capstone Lab 5, the KE2 team ran small experiments on [text: waiting for TSAI, the design changes that the team tested] ([#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205)).
It also wrote a step for the growth tests for the Architecture team ([#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431)).
The Architecture rows of What the KE2 team gave the other teams, and the section Growth, describe that step.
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

### Where each claim comes from

Each row names the pull requests that hold the code and the results, and says in words what their tests check.
Some tests need files or a GPU that a machine may not have, and they are skipped without them.
The tests of the output head stay out of the public release copy until TSAI decides.
The parts What the KE2 team did and Experiments for Capstone Lab 5 report decisions and results.
Their sources are the pull requests that they cite.

| Claim | Pull requests | What the tests check | Tests in the public release copy |
|---|---|---|---|
| A proof, with a test for each step | [#99](https://github.com/theschoolofai/era-v5-lab/pull/99) | Each lemma and theorem of the proof, on strings built to reach every case. The main theorem on every token of the tokenizer of that time, when its files are present | Yes |
| The same token IDs on a GPU, in every run | [#268](https://github.com/theschoolofai/era-v5-lab/pull/268), merged through [#349](https://github.com/theschoolofai/era-v5-lab/pull/349) | On a CPU: the GPU code finds the same IDs as the float64 reference. A run passes only when every batch size matches it. On a GPU, when asked for: every token ID comes back as itself | Yes, without the records of the GPU runs |
| Other teams' copies of the KE2 output head | [#1007](https://github.com/theschoolofai/era-v5-lab/pull/1007), [#1059](https://github.com/theschoolofai/era-v5-lab/pull/1059) | The copy gives the scores, the dropout and the gradients of the float64 reference. Each planted fault makes the check fail, and a changed copy ends STALE | No, held back until TSAI decides |
| A second form of the output head | [#1069](https://github.com/theschoolofai/era-v5-lab/pull/1069), [#1070](https://github.com/theschoolofai/era-v5-lab/pull/1070) | Both forms give the same scores and gradients, and stay equal within a tolerance over two optimiser steps. The saved state of each form loads into the other, and a wrong second form fails the check | No, held back until TSAI decides |
| Bytes that are not whole characters | [#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448) | Which token IDs hold only part of a character, on hand-made byte strings and on the KE2 table of raw bytes. The counts per cause, with a stand-in tokenizer written by hand | Yes |
| A converter for the data pipeline | [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511) | Each non-empty line is one document, for any size of byte range and any cut between files. The written parts rebuild every file byte for byte, and bad input stops the work | Yes |

### What this section cannot tell

This section states no part of the KE2 design, and no result that TSAI has not approved.
The small experiments used much smaller models and much less text than the main run.
The screen of design task 4 and the dense twin of [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205) ran at two seeds, and the [#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098) screen at one.
No run had a confidence interval.
The screens ran in float32 on free GPUs, not in the number format of the main run.
They ran on public stand-in text, not the training text.
A run that the kill rule stopped has no final score.
The tokenizer study read a sample of each language's file, not the whole file, and the rarest causes rest on few occurrences.
It did not measure the sources that come as Parquet files.
The tokenizer is frozen, so these are findings for the decoder, the dictionary and the cleaner, not changes to the tokenizer.
The checks of the output head ran on p1536, not on the dictionary of the main run (see the section Tokenizer).
The GPU check of token IDs ran on one machine, with the tokenizer of the lab at Gate 2.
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
| Opening: what KE2 is, and how the model uses it | KE2 | Waits until TSAI publishes the model design ([TSAI review on #922](https://github.com/theschoolofai/era-v5-lab/pull/922#issuecomment-7257191448)) | KE2: yes, placeholder only ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |
| What the KE2 team did | KE2 | `updates/gate2.md`, `updates/gate3.md`, `updates/gate4.md`, `teams/04-ke2/gate3.md`, [#372](https://github.com/theschoolofai/era-v5-lab/pull/372), [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#702](https://github.com/theschoolofai/era-v5-lab/pull/702), [#717](https://github.com/theschoolofai/era-v5-lab/pull/717), [#765](https://github.com/theschoolofai/era-v5-lab/pull/765) | KE2: yes ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |
| How the team checked its work | KE2 | `teams/04-ke2/raw_bytes/README.md`, [#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448) | KE2: yes ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |
| A converter for the data pipeline | KE2 | `teams/04-ke2/txt_pieces/README.md`, [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511) | KE2: yes ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |
| Experiments for Capstone Lab 5 | KE2 | [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205), [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431) | KE2: yes ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |
| Not in the text yet: the KE2 team's tool for the dictionary of the main run | KE2 | [#1515](https://github.com/theschoolofai/era-v5-lab/pull/1515). It describes part of the model design, so it waits for TSAI | KE2: yes, it stays out of the text ([comment on #1741](https://github.com/theschoolofai/era-v5-lab/pull/1741#issuecomment-7558846105)) |

- [ ] The text names teams only, and no person
- [ ] The text states no model design detail
- [ ] Every number is approved by TSAI, or reads `[number: waiting for TSAI]`
- [ ] A team member commented on this pull request
- [ ] TSAI approved this pull request

Parts added in this pull request (kept in their own table, so that this record, [#1980](https://github.com/theschoolofai/era-v5-lab/pull/1980), [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000) and [#2041](https://github.com/theschoolofai/era-v5-lab/pull/2041) do not overlap):

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| What the KE2 team gave the other teams | KE2 | `teams/04-ke2/gate3.md`, `teams/04-ke2/lab5_evidence.md`, [#694](https://github.com/theschoolofai/era-v5-lab/pull/694), [#765](https://github.com/theschoolofai/era-v5-lab/pull/765), [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1423](https://github.com/theschoolofai/era-v5-lab/pull/1423), [#1431](https://github.com/theschoolofai/era-v5-lab/pull/1431), [#1007](https://github.com/theschoolofai/era-v5-lab/pull/1007), [#1059](https://github.com/theschoolofai/era-v5-lab/pull/1059), [#1130](https://github.com/theschoolofai/era-v5-lab/pull/1130), [#1139](https://github.com/theschoolofai/era-v5-lab/pull/1139), [#1163](https://github.com/theschoolofai/era-v5-lab/pull/1163), [#1174](https://github.com/theschoolofai/era-v5-lab/pull/1174), [#1191](https://github.com/theschoolofai/era-v5-lab/pull/1191), [#1210](https://github.com/theschoolofai/era-v5-lab/pull/1210), [#1266](https://github.com/theschoolofai/era-v5-lab/pull/1266), [#1197](https://github.com/theschoolofai/era-v5-lab/pull/1197), [#924](https://github.com/theschoolofai/era-v5-lab/pull/924), [#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098), [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489), [#1511](https://github.com/theschoolofai/era-v5-lab/pull/1511), [#628](https://github.com/theschoolofai/era-v5-lab/pull/628) | KE2: no |
| How the team ran its small experiments | KE2 | `teams/04-ke2/arch49m.md`, `teams/04-ke2/lab5_evidence.md`, [#1098](https://github.com/theschoolofai/era-v5-lab/pull/1098), [#1113](https://github.com/theschoolofai/era-v5-lab/pull/1113), [#1196](https://github.com/theschoolofai/era-v5-lab/pull/1196), [#1200](https://github.com/theschoolofai/era-v5-lab/pull/1200), [#1205](https://github.com/theschoolofai/era-v5-lab/pull/1205), [#1100](https://github.com/theschoolofai/era-v5-lab/pull/1100) | KE2: no |
| What the tokenizer study found for the data | KE2 | `teams/04-ke2/raw_bytes/README.md`, `teams/04-ke2/txt_pieces/README.md`, [#1444](https://github.com/theschoolofai/era-v5-lab/pull/1444), [#1448](https://github.com/theschoolofai/era-v5-lab/pull/1448), [#1462](https://github.com/theschoolofai/era-v5-lab/pull/1462), [#1489](https://github.com/theschoolofai/era-v5-lab/pull/1489) | KE2: no |
| What this section cannot tell: the limits of the parts above, added at its end | KE2 | the parts above | KE2: no |

Parts written by another team (kept in their own table, so that this record, [#1980](https://github.com/theschoolofai/era-v5-lab/pull/1980) and [#2042](https://github.com/theschoolofai/era-v5-lab/pull/2042) do not overlap):

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| Running a KE2 model outside the lab code | Quantization, with KE2 for the wording on KE2 | `teams/12-quantization/docs/unsupported_parts.md`, `teams/12-quantization/ollama/`, [#185](https://github.com/theschoolofai/era-v5-lab/pull/185), [#424](https://github.com/theschoolofai/era-v5-lab/pull/424), [#427](https://github.com/theschoolofai/era-v5-lab/pull/427), [#467](https://github.com/theschoolofai/era-v5-lab/pull/467), [#646](https://github.com/theschoolofai/era-v5-lab/pull/646), [#762](https://github.com/theschoolofai/era-v5-lab/pull/762), [#777](https://github.com/theschoolofai/era-v5-lab/pull/777), [#780](https://github.com/theschoolofai/era-v5-lab/pull/780), [#834](https://github.com/theschoolofai/era-v5-lab/pull/834), [#838](https://github.com/theschoolofai/era-v5-lab/pull/838), [#1476](https://github.com/theschoolofai/era-v5-lab/pull/1476), [#1859](https://github.com/theschoolofai/era-v5-lab/pull/1859), [#1890](https://github.com/theschoolofai/era-v5-lab/pull/1890) | Quantization: no; KE2: no |

Parts that KE2 added after this record (kept in their own table, so that this record, [#1980](https://github.com/theschoolofai/era-v5-lab/pull/1980), [#2000](https://github.com/theschoolofai/era-v5-lab/pull/2000) and [#2042](https://github.com/theschoolofai/era-v5-lab/pull/2042) do not overlap):

| Part | Owner team | Source | Lead OK |
|---|---|---|---|
| How the team checked its work: the checks added before Bytes that are not whole characters, and the part Where each claim comes from | KE2 | [#99](https://github.com/theschoolofai/era-v5-lab/pull/99), [#268](https://github.com/theschoolofai/era-v5-lab/pull/268) (merged through [#349](https://github.com/theschoolofai/era-v5-lab/pull/349)), [#1007](https://github.com/theschoolofai/era-v5-lab/pull/1007), [#1059](https://github.com/theschoolofai/era-v5-lab/pull/1059), [#1069](https://github.com/theschoolofai/era-v5-lab/pull/1069), [#1070](https://github.com/theschoolofai/era-v5-lab/pull/1070) | KE2: no |
