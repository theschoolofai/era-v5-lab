# Claim 2 on OLMoE-1B-7B: a cross-check with my own definitions (Team 10, TSAI's 2 Dec request)

**This is not the second-member reproduction.** TSAI asked Team 10 to verify four MoE RL claims (due Sat 5 Dec, 12:00 IST). They are a Team 10 member's local Study 7 results, and that member's PR will carry the command, pinned revision, seeds and standalone script. I wrote this probe before I knew that, from the claim text alone, so the definitions below are **my reading**, not the author's. The second-member reproduction will run that script. If its definitions differ, the numbers here are not comparable to the author's.

## The claim and my reading
Claim 2: reversing the row order and halving the micro-batch on the same teacher-forced forward reproduces 98.2% of the decode-versus-train log-prob gap; top-1 routing flips grow from 0.41% at layer 0 to 2.08% at layer 15.

- **decode:** HF `generate` with the KV cache, temperature 1, no top-k or top-p; log-probability of each sampled token from the raw logits (`output_logits`), in bf16.
- **train:** the same sequences (prompt and completion) in one teacher-forced forward, micro-batch 8 rows, in the sampled order.
- **variant:** the same forward with the rows reversed and the micro-batch halved (4).
- **gap** = mean |Δlogp| over completion tokens; **ratio** = (variant vs train gap) ÷ (decode vs train gap), also on the mean of squares; **floor** = train against train again.
- **top-1 flip at a layer:** a completion-input token whose argmax router expert differs between train and variant.

## Command and setting
```bash
python claim2_probe.py --model allenai/OLMoE-1B-7B-0924 --revision 6d84c48581ece794365f2b8e9cfb043c68ade9c5 --seed 1234 --n-prompts 16 --k 4 --max-new 64 --micro 8 --device cuda --out claim2.json
```
Run as `claim2_olmoe_kaggle_run.ipynb` (built by `build_notebook.py`): Kaggle, two 16 GB GPUs, torch 2.11.0+cu130, transformers 4.57.6, bfloat16, 674 s. `claim2_probe.py` sha256 `548b0533bc9b63d6559e2f3d94577ee9bb53608a4adf36798c8aecddedc0f291` (the notebook prints the same). Prompts: 16 short generic prompts written in the script, sha256 `ebe6bd03e57536e5042a5fe09ee68b8b8c537ed758cc35d5fc3a2f67061710e4`. No repository commit: this folder is new.

## Result (seed 1234, 3,893 completion tokens, 64 sequences)
| | Claim 2 | This run |
|---|---|---|
| gap decode vs train (mean abs) | – | 0.0288 |
| gap variant vs train (mean abs) | – | 0.0009 |
| floor (train vs train) | – | 0.0000 |
| ratio variant / decode | 98.2% | **3.2%** (mean abs), 2.3% (mean square) |
| top-1 flips, layer 0 | 0.41% | 0.00% |
| top-1 flips, layer 15 | 2.08% | 0.13% (largest of the 16 layers) |
| tokens outside [0.8, 1.2], decode vs train | – | 0.95% |

Per-layer top-1 flip rate (%), layers 0 to 15: 0.000, 0.000, 0.000, 0.000, 0.000, 0.026, 0.000, 0.051, 0.026, 0.026, 0.000, 0.000, 0.026, 0.026, 0.103, 0.128.

**Reading: under these definitions and this setup, claim 2 is not reproduced.** Reversing the rows and halving the micro-batch moved the log-probs about 31 times less than decode versus train does, and the flips stay at or below 0.13% in every layer.

## Limits
- My definitions, not the author's (above). A different reading of "the gap" or of the flips could give a different answer.
- A small setup: the base model, bf16, 16 prompts x 4 samples, completions up to 64 tokens, micro-batches of 8 and 4 rows, one seed. I did not test a larger micro-batch, longer sequences, another attention implementation or another logits dtype, so I do not know which setting, if any, explains the difference from the claim.
- 0.95% of tokens lie outside [0.8, 1.2] for decode versus train. That is close to the "about 1%" in claim 1, but claim 1 is about the gradient cosine, which this probe does not measure.

## Files
`claim2_probe.py` (the probe), `test_claim2_probe.py` (4 tests on a tiny random OLMoE; the end-to-end ones need `G10_P1536_TOKENIZER` set to the frozen `tokenizer.json`), `build_notebook.py`, `claim2_olmoe_kaggle_run.ipynb` (the executed run), `results.json` (the run's own output file), `SHA256SUMS`. Nothing under `rl-loop` is touched.
