# Private handoff: Qwen2.5-Coder-1.5B W8A16 and Q8_0 GGUF (Team 12 to Team 10)

**Status: private. Lab tests only. Not for any public hub or repository; releasing a model file is TSAI's decision (29 Nov 2026).** The weights are not committed to era-v5-lab; only this note and `manifest.sha256` are.

**Read first: the Q8_0 GGUF in `gguf/` is a rebuild.** Its size (1,646,572,512 bytes) equals that of the Q8_0 file the rollout run scored (k3 0.0018), but that file was deleted after use and never hashed, so no hash of the scored original exists. This file was built from the same revision with the same steps, twice, with the same sha256 (`408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f`). Details below.

## Base model

- `Qwen/Qwen2.5-Coder-1.5B` at revision `df3ce67c0e24480f20468b6ef2894622d69eb73b`, from Hugging Face. Licence: **Apache-2.0** (model card metadata); the base model's `LICENSE` file is in `w8a16/` and `gguf/`.

## W8A16 folder (`w8a16/`, loads in vLLM as compressed-tensors)

- llm-compressor 0.15.0 GPTQ, scheme W8A16 (8-bit symmetric weights, group size 128), `lm_head` kept in bf16 (tied to the embedding); 196 of 196 decoder linears packed; 1.80 GB (0.58 of the bf16 size).
- **Calibration data: `HuggingFaceFW/fineweb-edu/sample-10BT` (Hugging Face), 256 documents x 1024 tokens, web text, not code. Licence of the data: ODC-By 1.0 (dataset card metadata).** No calibration text is included in the folder.
- Measured (G12 `rollout_vllm_w8a16.ipynb`, T4, vLLM 0.33.0, Marlin kernel): k3 0.00123 (95% interval 0.00096 to 0.00151) against the PyTorch bf16 reference, 0.80% of tokens outside [0.8, 1.2], top-1 agreement 97.77%; Team 10's limit is k3 0.05. One seed, one recipe.
- The files are exactly those the run measured: their sha256 equal the manifest written by the notebook at quantization time (checked when this handoff was assembled).

## Q8_0 GGUF (`gguf/`, single-stream llama.cpp runs)

- Built from the same base model revision with llama.cpp `b11669` (commit `620d2225cc436ab0b001e3200e590e3b286ef9ab`): `convert_hf_to_gguf.py --outtype bf16`, then `llama-quantize <bf16> <out> Q8_0` (no extra flags), notebook `q8_0_gguf_handoff.ipynb` version `5273f99bdec5`.
- Size 1,646,572,512 bytes, which equals the size recorded for the Q8_0 file that `rollout_mismatch.ipynb` scored (k3 0.0018, interval 0.0015 to 0.0023, 1,646,572,512 bytes). That scored file was deleted after use and was not hashed, so its sha256 cannot be compared with this one; the equal size and the identical build steps are the evidence that this is the same file. The file was built twice in two separate Kaggle runs and both builds have the same sha256 (`408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f`), so the build is reproducible.

## Files and hashes

| Path | Bytes | sha256 |
|---|---:|---|
| `gguf/LICENSE` | 11,343 | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |
| `gguf/Qwen2.5-Coder-1.5B-Q8_0.gguf` | 1,646,572,512 | `408b008bce23ad9279c66194a6872d055400f3ad2138ccfac117edff8779f37f` |
| `w8a16/LICENSE` | 11,343 | `832dd9e00a68dd83b3c3fb9f5588dad7dcf337a0db50f7d9483f310cd292e92e` |
| `w8a16/chat_template.jinja` | 2,507 | `cd8e9439f0570856fd70470bf8889ebd8b5d1107207f67a5efb46e342330527f` |
| `w8a16/config.json` | 1,511 | `c8c34baea653fdcfec8a054c364dc715af909f258ee641d11a9b34489b6ae214` |
| `w8a16/generation_config.json` | 117 | `9000f1a5fbff76d39189a2abd3d7c93880d7a8a27f5027b0776fafac86f5aac5` |
| `w8a16/model.safetensors` | 1,797,790,344 | `b3e496844d0c97320e142dc6d4e3d3a338807bc6ea908ca02419f9de7e8e6547` |
| `w8a16/quantize_meta.json` | 615 | `c8c168f98f61916faa5b5b0d2da8a24cb7b8ec0624e64270a84e9081661fc679` |
| `w8a16/recipe.yaml` | 323 | `2bdbef911db2e849872903cb7f7b9f0d421387aaf60a15d5fd34c1aeac3620dc` |
| `w8a16/tokenizer.json` | 11,421,892 | `3fd169731d2cbde95e10bf356d66d5997fd885dd8dbb6fb4684da3f23b2585d8` |
| `w8a16/tokenizer_config.json` | 695 | `35c37fe281bb6e5ed2a6699349c8dc7191a79c4c829abbffab33133908f11daa` |

`manifest.sha256` has one line per file of this table plus `MANIFEST_NOTE.md` itself. Check with `shasum -a 256 -c manifest.sha256` from the dataset root; the job should do so before loading.

Kaggle dataset (private, under the account `somakorada`): `somakorada/era-v5-g12-qwen25coder15b-w8a16-q8-0`.
