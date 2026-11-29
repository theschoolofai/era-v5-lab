# Sequence length and a review of pre-training speed-ups (Lab 5, Team 5)

**Brief item (Team 5, Tasks):** "Write a sequence-length strategy: the length at each stage of training, the batch size at each, and what changes when the length changes (memory, loader, evaluation). Also review published methods that speed up pre-training (for example Token Superposition Training, arXiv 2605.06546). Say which one you would test first, what it costs, and what it needs from the loader."
**Owner:** Deepjyoti Saha (@deepjyotisaha), Team 5. **PR:** #891. **Builds on:** Revant Gupta's #825 (`docs/long_context_plan.md`), Tanmay Sharma's design A1 (#906), Team 7's memory budget (#944), Data A's token supply (#959), Team 6's loader (#991), packed rows (#890); [credits](#credits-the-work-this-plan-builds-on).

> **Status, 29 Nov.** The plan is complete and asks TSAI for one short team-GPU run (`jobs/2026-11-30-seq-length-speed.md`, under 1 GPU hour). Two free-GPU runs follow on Mon 30 (the TST test and an indicative speed check on Kaggle); their results are added here when they land, marked **(Mon 30)**. This README is the canonical file; there is no copy in `docs/`.

---

## The plan in one screen

| Question | Answer | Where |
|---|---|---|
| Length during pre-training | **4,096 from the start** (proposed), one length stage, then the long-context stage (design task 5b). Fallback: 2,048 then 4,096 (80/20, Revant's method) | [Length plan](#the-length-plan-4096-from-the-start) |
| Why not 2,048 first, as #825 recommends | #825 chose 2,048 because, without packing, 4,096 cost 1.81&times; the positions and 3.62&times; the attention. **Packing (#890) removed that padding**, and for the main-run design (A1, #906) a token at 4,096 costs only **+7% to +14%** more compute (estimate). Qwen3, DeepSeek-V3 and OLMo 2 train at 4K for nearly all of pre-training | [Why](#why-4096-from-the-start) |
| Batch at each length | The batch size (tokens per step) is the recipe's (#893, still open for the main run); rows per step = batch tokens &divide; 4,096 | [What 4,096 needs](#what-4096-needs) |
| What changes at 4,096 | SDPA with the document mask; memory fits (#944); one loader stage; evaluation as now (long held-out examples are missing) | [What 4,096 needs](#what-4096-needs) |
| The check | Real tokens per second at 2,048 and 4,096 on the team GPU (**this PR's job request**); an indicative T4 check on Kaggle (Mon 30) | [The check](#the-check) |
| Speed-up method to test first | **TST in the paper's form** (bag of 4, plain average, first 30% of steps, 4&times; the tokens per step there), for the main run only if it is limited by compute, not data; output-only TST as the fallback | [Speed-ups](#speed-ups-tst-first) |
| What TST needs | A trainer change (packed rows with TST, refused today); 4&times; the data per step in its phase | [What TST needs](#what-tst-costs-and-needs) |
| Our own TST test | Kaggle, Mon 30: T4's control (82M) against TST, 1,221 steps, one seed **(Mon 30)** | [The TST test](#the-tst-test-mon-30) |

**Asked of TSAI on #891:** review the plan; approve and run the speed check (under 1 GPU hour); and say whether 4,096 from the start can be the main run's length if the check holds. Revant is asked to agree, since it changes #825's start.

---

## Words used here

| Word | Meaning |
|---|---|
| **Sequence length (L), window** | The number of token positions in one training row; `seq_len` / `model.block_size` |
| **Context length** | How many earlier tokens a token can use: at most L, and with packing only those of its own document piece |
| **Row, batch, step** | A row holds L positions; a batch is the rows of one step; a step is one update. Positions per step = rows &times; L |
| **Packing** | Several document pieces end to end in one row, positions restarting per piece, attention masked between pieces (#890) |
| **Stage 1** | Data A's name for the main pre-training run, 20T tokens planned (#959) |

## How the pieces fit

```mermaid
flowchart TB
    A["Data A (Team 1): shards of whole documents, not cut to any length"] --> L
    B["Data B (Team 2): Indic packs, the 8% split"] --> L
    T["Tokenizer p1536 (Team 3); byte table (Team 4)"] --> L
    L["Loader (Team 6, #991): mixes, cuts pieces of at most L, packs rows of L<br/>stages: [{from_batch, seq_len, rows}]<br/><b>T2 sets L = 4,096 and the rows</b>"] --> R
    R["Trainer (Team 5, #890, #1006): positions per piece, document mask, SDPA<br/><b>T2: TST review</b>"] --> C
    C["Checkpoints (Team 7): the loader's position too"] --> E
    E["Evaluation (G5 held-out, Team 9)"] --> X
    X["Stage C: long context (design task 5b)"]
```

---

## The length plan: 4,096 from the start

| Stage | L | Rows per step | Share of Stage 1 | Owner |
|---|---|---|---|---|
| **One stage** | **4,096** | batch tokens &divide; 4,096 (the batch is the recipe's, #893) | all of it | T2 (proposed) |
| C: long context | longer | | the end | design task 5b |
| *Fallback A* | *2,048, then 4,096* | *batch &divide; 2,048, then half* | *80%, then 20% (with the decay)* | *T2, if the check fails* |

Loader configuration (Team 6's `stages`): `[{from_batch: 0, seq_len: 4096, rows: N}]`, one entry. The fallback adds a second entry at 80% of the run.

### Why 4,096 from the start

**What #825 decided, and what has changed since:**

| #825's reason for starting at 2,048 (25 Nov) | Now |
|---|---|
| One document per row: 35% of positions are real text at 2,048, 19% at 4,096; 4,096 costs 1.81&times; the positions and 3.62&times; the attention pairs | **Packing:** 99.5% fill at 2,048, 99.8% at 4,096 (#890); about 1.01B positions per pass at either length (`seq_numbers.py`). #825 noted packing "could change the result materially" |
| The production size and layout were open | Design A1 (#906) gives a shape; Team 7's budget (#944) has 4k fitting with ZeRO-3 and recompute |
| #825 called 4K from the start "a credible alternative" | This plan takes it up |
| Week 3: extra context gave no gain on a small pretrained model (1.696 against 1.695) | Unchanged; weak evidence either way (a borrowed model, inference only, three documents) |

**The cost per token** (estimate, `python teams/05-architecture/lab5/sequence_length/seq_numbers.py`): training compute per token is about 6 &times; active parameters (the same at any length) plus attention, 3 &times; layers &times; 4 &times; L &times; attention width (half if the kernel skips the masked half).

| Model | At 2,048 | At 4,096 | A token at 4,096 |
|---|---|---|---|
| Design A1: 2.55B active, 32 layers, width 3,072 (#906) | 16.5 to 17.7 GFLOP | 17.7 to 20.1 GFLOP | **+7.3% to +13.6%** |
| Dry run 2's model: 44.2M active, 8 layers, width 512 | | | +16.0% to +27.5% |

Attention is a small share of a large mixture-of-experts model's compute, so the cost of 4,096 is small for A1. Memory per step does not grow (the same positions per step; SDPA does not store the scores).

**What other models do** (read in their papers):

| Model | Main pre-training length | Later long stage | Source |
|---|---|---|---|
| Qwen3 | 4,096, "over 30 trillion tokens", then "about 5T" more | 32,768 on "hundreds of billions of tokens" | arXiv 2505.09388, &sect;3.2 |
| DeepSeek-V3 | "maximum sequence length to 4K during pre-training", 14.8T tokens | 32K, then 128K, 1,000 steps each | arXiv 2412.19437, &sect;4.2, &sect;4.3 |
| OLMo 2 (7B to 32B) | 4,096 (Table 3) | none in the part read | arXiv 2501.00656, &sect;2.3 |
| Llama 3 405B | 4,096 for the first 252M tokens, then 8K for the 15.6T | 128K in six stages, "approximately 800B" tokens | arXiv 2407.21783, &sect;3.4.1, &sect;3.4.2 |

None switches from a short length to 4K partway through pre-training.

**The six options considered** (extra GPU time against all-2,048, from the estimate for A1):

| Option | Plan | Extra time | Verdict |
|---|---|---|---|
| A | 2,048 then 4,096, 80/20 by Revant's method | +1.5% to 2.7% | **The fallback** |
| B | 2,048 then 4,096, split from measurement only | after measuring | A blank in the plan until measured |
| C | 2,048 then 4,096, a fixed split | +0.7% to 4.1% | No source for the split |
| **D** | **4,096 throughout** | **+7% to 14%** | **Proposed** |
| E | 2,048 throughout | 0% | 28.4% of the text never trained with its full context |
| F | A short start at 2,048, then 4,096 | +6.5% to 14% | A switch to build for little saving |

**Text that gains from 4,096** (`seq_numbers.py`, #825's table over the 41 sample-v0 shards): 28.4% of content tokens lie past the first 2,048 tokens of their document and 16.8% past 4,096; science 80.8% and 71.1%; Indic 18.0% and 10.8%.

### What 4,096 needs

| Item | What | Owner |
|---|---|---|
| Attention | SDPA with the document mask (#890: 1.29&times; eager's speed, 29% less memory, T4) | Trainer, Team 5 |
| Memory | Fits for a model of A1's size with ZeRO-3 and full recompute: 44 GB per GPU at 4k, 50 GB at 8k, for 25B with Muon (#944, estimate) | Team 7 |
| Loader | One stage, `seq_len: 4096`; its position is saved in the checkpoint (#1006) | Team 6 |
| Batch | Tokens per step from the recipe (#893: open for the main run); rows = tokens &divide; 4,096 | T4, TSAI |
| Evaluation | Held-out bits per byte as now (the evaluator's limit is 4,096 tokens). Only 15 held-out documents reach 4,096, none in English, code or science: long held-out examples are a Team 9 question | G5, Team 9 |

### The check

The proposal rests on the cost estimate; two runs measure it.

| Run | Where | What | Reads | When |
|---|---|---|---|---|
| **The deciding check** | **Team GPU, bf16** (`jobs/2026-11-30-seq-length-speed.md`) | Dry run 2's model, packed rows: 4 &times; 2,048 against 2 &times; 4,096, 200 steps each, under 1 GPU hour | `speed_check.py`: R<sub>2</sub>, R<sub>4</sub>, the slowdown against the estimate (+16% to +27% for this model) | Once approved |
| An indicative check | Kaggle T4, fp32 | T4's 82M model: 2 &times; 2,048 against 1 &times; 4,096, about 200 steps each | The same script | **Mon 30** |

**Why the team GPU decides:** a T4 runs fp32 (no fast bf16) at about 3&times; dry run 2's step time on the team GPU, and #825's method asks for "the intended hardware and software stack". **Why dry run 2's model:** design A1 cannot run in today's one-process trainer (about 6B parameters at most, #944), so the run checks the estimate, which then gives A1's number.

**The rule:** measured slowdown at or below the estimate's top (+27%): the estimate holds; A1 is at +7% to +14%; **4,096 from the start**. Above it: scale A1's estimate by the same factor; still at or under 15%: 4,096 from the start; over: **the fallback**. The 15% line is this plan's proposal (the top of A1's estimate); TSAI may set another.

---

## Speed-ups: TST first

### Token Superposition Training (TST)

Peng, Gigant, Quesnelle (Nous Research), "Efficient Pre-Training with Token Superposition", arXiv 2605.06546 v2, 19 May 2026 (read from the PDF: method, Table 1, limits).

- **What it does.** For the first fraction r of the steps, every s neighbouring tokens are averaged into one input (a "bag"), and each position predicts the whole next bag with one head: the loss is the average of the s normal cross-entropy losses. Then normal training, with the same model. Each TST step reads s&times; the tokens for the same compute (the data window is s&times; longer).
- **Reported results (Table 1, one run each):**

| Model | Comparison | Baseline | TST |
|---|---|---|---|
| 270M dense, 20,000 steps | equal compute | loss 3.212 | **3.142** (s = 6, 30% of steps) |
| 3B dense | equal compute (247 GPU-hours) | 2.808 | **2.676** |
| 3B dense | equal loss | 443 GPU-hours | **247** (about 1.8&times; less) |
| 3B dense | equal data (105B tokens) | **2.640** (622 h) | 2.676 (247 h) |
| 10B MoE, 1B active | equal loss | 2.252 on 1.05T tokens, 12,311 h | 2.236 on 2T tokens, 4,768 h ("up to 2.5&times;") |

- **Robust settings:** s from 4 to 8, r from 0.2 to 0.4; a plain average works better at s = 4, a power-law weighting from s = 8.
- **The paper's own limit:** "TST effectively trades more data consumption for better loss at a given computational cost." The output-only variant beat the baseline without more data.

**Our trainer's TST differs** (`harness/week2/tst.py`, TSAI's recipe, off in dry run 2): it bags the same window (the same data per step, less compute) and uses power weights at s = 6. TSAI's result with it: dense only, one seed, +0.004 bits per byte at equal compute, no gain on KE2 ("unconfirmed on KE2"). So the paper's form has not been tested on our model.

### Two other methods

| | Sequence-length warm-up | Dataset decomposition |
|---|---|---|
| Source | Li, Zhang, He, NeurIPS 2022, arXiv 2108.06084 | Pouransari et al., NeurIPS 2024, arXiv 2405.13226 |
| What | Short windows growing to full length over the first steps | Documents cut into length buckets; short to long over training |
| Gain reported | GPT-2 117M and 1.5B: stable at 8&times; the batch and 4&times; the learning rate; up to 2.2&times; fewer tokens and 3.7&times; less time | Up to 6&times; faster to the baseline's best accuracy |
| For us | Small: with 4,096 from the start and a small attention share, there is little to save | Most of its gain is attention at 8k; packing already removes the padding |

### Recommendation

**Test TST in the paper's form first**: s = 4, plain average, the first 30% of steps, 4&times; the tokens per step there (equal compute per step). It has the largest reported gain, including on an MoE like ours, and our trainer already has most of the code. **Use it in the main run only if Stage 1 is limited by compute, not data:** Data A's #959 finds code, math and Indic short for a 20T Stage 1 at 4 reads, and TST in this form reads about 1.9&times; the tokens (0.3 &times; 4 + 0.7). **If data is the limit:** output-only TST, which needs no extra data.

### What TST costs and needs

- **From the trainer:** packed rows with TST. #890 refuses `run.pack` with `run.tst` today, because a bag can span two documents. Fix (Team 6's loader doc, section 8, option 1): a bag counts only if its inputs and targets share one document; about one bag lost per document boundary; the data is unchanged. Team 5's change, agreed with Team 6.
- **From the loader:** 4&times; the tokens per step in the TST phase: a first loader stage at 4 &times; L, or 4&times; the rows (Team 6's `stages` takes either).
- **From the data:** about 1.9&times; the tokens for the same steps.

### The TST test (Mon 30)

Kaggle, two T4s side by side: T4's control (dry run 2's model with 6 routed experts, 82.0M, 3 packed rows, #893) against the same with TST in the paper's form, 1,221 steps, one seed, held-out bits per byte at the same steps. TST counts as a gain only if it is lower by well over dry run 2's evaluation noise (about 0.1 bits per byte). **Result: (Mon 30).**

---

## Credits: the work this plan builds on

| PR | Author | What this plan uses |
|---|---|---|
| #825 | Revant Gupta (Team 5) | The context-length recommendation (2,048, then 4,096; 8,192 held), the document-length table over the 41 shards that every measured number here comes from, `context_length_profile.py`, and the method for deciding 4,096 (measure R2 and R4 on the intended hardware; the split formula; the distant-fact test). This plan takes up #825's own alternative, 4K from the start |
| #906 | Tanmay Sharma (Team 5) | Design A1 (29.7B total, 2.55B active, 32 layers, width 3,072, GQA 24/4, head dim 128): the shape behind the cost estimate for the main run |
| #944 | Suresh Mantha (Team 7) | The memory budget at 4k and 8k (44 GB and 50 GB per GPU for 25B with Muon, ZeRO-3 and recompute) and the one-process trainer's limit (about 6B parameters) |
| #959 | Tejaskumar Reddy J (Data A, Team 1) | The 20T Stage 1 budget and the unique-token supply (code, math and Indic short at 4 reads), which sets when TST's extra data use matters |
| #991 | Vaibhav (Team 6) | The mixture loader's length stages (`stages: [{from_batch, seq_len, rows}]`) and its loader doc, section 8: what TST needs from the loader, and the two fixes for packed rows with TST |
| #869 | TSAI | Dry run 2's record: the model, recipe and step times the speed check builds on; TSAI's TST recipe and evidence in `harness/week2/tst.py` |

Papers: Peng, Gigant and Quesnelle (TST, arXiv 2605.06546); Li, Zhang and He (sequence-length warm-up, arXiv 2108.06084); Pouransari et al. (dataset decomposition, arXiv 2405.13226); the Qwen3, DeepSeek-V3, OLMo 2 and Llama 3 reports (cited where used).

## Open with other teams

| Item | With | State |
|---|---|---|
| 4,096 from the start changes #825's 2,048 start | Revant, TSAI | Asked on #891 |
| Data A's shard format gives "8k now, 16k later" as its example length | Data A | Asked: a plan or an example? The shards work at any length |
| Packed rows with TST (the fix above) | Team 6 | Agree option 1 if TST goes ahead |
| Long held-out examples (only 15 documents reach 4,096) | Team 9 | Named |
| The main-run batch size | T4 (#893), TSAI | Open; this plan takes it as an input |

## TSAI's review (28 Nov) and what changed

| Point | Done |
|---|---|
| A command behind every quoted number | `seq_numbers.py` recomputes each from `results/context_length/document_lengths.csv` (#825's table); `tests/test_seq_length_numbers.py` checks them, and the cost estimates |
| Which file is canonical | This README |
| TST is a switch, off in dry run 2 | `harness/week2/tst.py` (`active(step, total, run)`); the trainer calls it once per step; `configs/arms/dryrun2.yaml` line 23, `tst: false`; `tests/test_week2_tst.py` and `tests/test_week2_dryrun2_arm.py::test_tst_never_active` |
| Measured numbers apart from estimates | Below |

| Number | Value | Measured or estimate |
|---|---|---|
| Padded positions per pass, one document per row | 2.86B at 2,048; 5.18B at 4,096 | Measured (#825's table) |
| Packed positions per pass | about 1.01B at either length; fill 99.5% / 99.8% (#890) | Measured |
| Text past 2,048 / 4,096 | 28.4% / 16.8% | Measured |
| A token at 4,096 against 2,048, A1 | +7.3% to +13.6% | **Estimate** (`seq_numbers.py`); checked by the job request |
| Memory at 4k for a 25B model | 44 GB per GPU (ZeRO-3, recompute) | Estimate (#944) |
| TST's gains | the paper's Table 1 | Reported by the paper, one run each |

## Reproduce

```
python teams/05-architecture/lab5/sequence_length/seq_numbers.py
python -m pytest -q teams/05-architecture/tests/test_seq_length_numbers.py
python teams/05-architecture/lab5/sequence_length/speed_check.py <2,048 run>/metrics.jsonl <4,096 run>/metrics.jsonl
```

## What this cannot tell

- Whether 4,096 trains a **better** model: the plan argues the cost is small and follows published practice; #825's distant-fact test (its step 4) is the way to show the gain.
- The main-run model's real speed: A1 cannot run in today's trainer; the check measures dry run 2's model and the estimate carries it to A1.
- TST at the main-run size, and whether Stage 1 is limited by compute or by data.

## Plan and dates

| Step | What | By |
|---|---|---|
| 1 | Plan, decisions, speed-check request (this PR) | Sun 29 Nov |
| 2 | TST test and indicative speed check on Kaggle | Mon 30 Nov |
| 3 | Results added here; #891 ready for review | Tue 1 Dec |
| 4 | The team-GPU speed check, once approved | TSAI |
