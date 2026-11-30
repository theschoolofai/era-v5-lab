# Short chain: SFT (full, LoRA, DT) then RL on a small public model

TSAI, 30 Nov: run the SFT comparison and the DT-then-RL rehearsal on a small public model, with short runs that show the loop works
end to end (loss falls, checkpoints save and restore, the score files are written). This folder is the glue around Team 10's own
trainers (`sft/bench/train.py`, `rl-loop/train.py`); it changes neither.

| File | What |
|---|---|
| `fetch_inputs.py` | The model (weights checked against Hugging Face's sha256), Dolly-15k and the WikiText-2 test split, each at a pinned revision; `inputs_manifest.json` with every hash and the licence read from the card |
| `make_dolly_slice.py` | A small SFT slice in Qwen's chat template; loss on the assistant reply and its `<|im_end|>` only (from tokenizer offsets); hash split, no row in both splits |
| `eval_nll.py` | Held-out target NLL and WikiText-2 bits per byte (the forgetting check) of a saved model, fp32 |
| `run_short_chain.py` | SFT with full, LoRA and DT (same rows, same steps), eval, RL from the base model and from each arm in two legs (stop at half, resume from the saved state), and the report (`short_chain.json`, `short_chain.md`), every number read from the files |
| `make_note.py` | Team 10's results note from `short_chain.json`: findings computed from the report, then the generated report |
| `build_notebook.py` → `g10_short_chain.ipynb` | The Kaggle notebook (embeds the four scripts; clones the trainers from the week 5 branch and records the commit) |
| `test_*.py` | 21 tests, no GPU |

```bash
# locally, on any machine with torch 2.11 and transformers 4.57: a tiny run
python fetch_inputs.py --model Qwen/Qwen2.5-Coder-0.5B --revision 8123ea2e9354afb7ffcc6c8641d1b2f5ecf18301 \
    --dolly-revision bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a --wikitext-revision b08601e04326c79dfdd32d625aee71d232d685c3 --out inputs
python make_dolly_slice.py --dolly inputs/dolly.jsonl --tokenizer inputs/model/tokenizer.json --out-dir slice --n-train 2000 --n-eval 200
python run_short_chain.py --g10 <teams/10-post-training> --model inputs/model --tokenizer inputs/model/tokenizer.json --slice-dir slice \
    --out out --text inputs/wikitext_test.jsonl --device cuda --steps 150 --rl-steps 30
python -m pytest -q          # the tests
```

## Relation to other work

- saitej123/era-v5-lab#199 (Team 10 fork) compares full FT, LoRA and DT as the **RL** method from the Qwen2.5-0.5B base on real math; it has no SFT stage. This chain compares them as the **SFT** method and then runs RL from each SFT arm on the toy task, so it checks that the loop, the reload and the RL resume work. For the RL-method comparison, read saitej123/era-v5-lab#199.
- The notebook pins Team 10's trainers by commit (`G10_COMMIT`, recorded in the results), so a rerun uses the same code.

## What it shows and what it does not

- It shows that the harness runs end to end on a real model: the saved models reload bit for bit, the frozen weights do not change
  (LoRA, DT), the DT hard mask gives the same logits, and a stopped RL run resumes from its saved state at the right step.
- **No router freeze test:** the model is dense (the RL loop records `dense model: no router`). A MoE stand-in is needed for that check.
- **Public stand-in data:** general instructions, no code and no Indic share; the RL task is the toy verifiable task.
- **Apple MPS:** `dt/mask.py` uses float64 (`band_stats`), which MPS does not support, so the DT arm needs CUDA or CPU.
- Short runs, one seed: differences between arms are not claims about which method is better.
