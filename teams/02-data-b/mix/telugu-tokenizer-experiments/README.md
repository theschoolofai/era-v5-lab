# Design Task 4 · Telugu tokenizer experiments

Both comparisons train from random initialization on public FineWeb-2 Telugu text. The transformer body has 12 layers, width 384, six attention heads and a 256-token context. Seeds are 1010 and 2026. Each model makes one pass over its prepared stream. Training runs on Kaggle T4 GPUs with float16 autocast and a gradient scaler, which skipped 5 to 8 updates per run. Held-out bits per byte (BPB) uses the same 600 documents and 4,211,771 UTF-8 bytes within each comparison.

See the objectives for [experiment 1](exp1/OBJECTIVE.txt) and [experiment 2](exp2/OBJECTIVE.txt).

## 1. Frozen p1536 vs Hybrid128

1. Download the [frozen p1536 tokenizer](../../../03-tokenizer/release/README.md#1-get-it). Run `python3 exp1/rebuild_tokenizers.py /path/to/tokenizer.json /path/to/tokenizer-assets`. This checks the released tokenizer hash and reconstructs the exact Hybrid128 and Telugu32 assets. Telugu32 is required by the preparation notebook, but was only an auxiliary pilot arm.
2. Run [01_prepare_dataset.ipynb](exp1/01_prepare_dataset.ipynb) on CPU with internet access, with the three tokenizer JSONs attached as an input. It reads pinned public FineWeb-2 rows and produces the prepared token streams, evaluation segments and manifest.
3. Attach that notebook's output to [04_train_frozen_hybrid_100m_two_gpus.ipynb](exp1/04_train_frozen_hybrid_100m_two_gpus.ipynb) and select GPU T4 x2. It runs both tokenizers for seed 1010, then both for seed 2026.

[Full results](exp1/frozen-vs-hybrid128.json). Both arms use a 131,072-entry vocabulary and 71,682,816 model parameters. The 100M-target budget covers 110,041 complete training documents (884.8 MB) for frozen p1536 and 110,381 (887.8 MB) for Hybrid128, so the two arms do not see exactly the same text. Hybrid128 lowered BPB by 0.02% on seed 1010 and 0.31% on seed 2026, a 0.17% mean. With two seeds and that spread, the result is inconclusive.

## 2. Hybrid128 vs Vemana tokenizer

1. Attach the original CPU preparation output to [05_prepare_matched_vemana.ipynb](exp2/05_prepare_matched_vemana.ipynb) and enable internet. It validates the source manifest and downloads the pinned Vemana tokenizer from Hugging Face. It keeps the same 110,381 complete training documents for both arms and validates the original Hybrid128 token IDs.
2. Attach the matched-data output to [06_train_matched_vemana.ipynb](exp2/06_train_matched_vemana.ipynb) and select GPU T4 x2. Both models use the same raw input documents, 887,825,453 bytes in the same order. The native vocabularies produce different token counts, parameter counts and numbers of optimizer updates. Hybrid128 has 71.7M parameters and Vemana 33.6M, so this is not a comparison at equal model size. The experiment uses Vemana's tokenizer with a randomly initialized model.
3. Both arms are scored with common text boundaries that fit both tokenizers. The held-out bytes match experiment 1, but some segment boundaries differ, so compare BPB within each experiment.

[Full results](exp2/hybrid128-vs-vemana.json). The JSON files record per-seed scores, throughput, training seconds, peak allocated GPU memory, skipped updates and input fingerprints.
