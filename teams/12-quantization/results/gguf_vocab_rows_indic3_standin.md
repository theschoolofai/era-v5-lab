# GGUF vocabulary of the final dictionary: every id must decode to its row (stand-in, CPU)

Generated with `tokenizer/gguf_vocab_rows.py` on 2026-12-12 (CPU). The GGUF vocabulary test G12 offered and TSAI accepted on 9 Dec.

**Input.** A stand-in of the final dictionary in #1510's plain byte table format, because the real table is not public yet:
the frozen p1536 rows (ids 0 to 131,071, from `teams/03-tokenizer/release/tokenizer.json`), seeded unit rows of 1 to 32
bytes, 85,488 rows that repeat an earlier row's bytes, and the 12 forced placeholders of #1510's manifest last
(4 of them duplicates, as in the real dictionary): 1,287,967 rows, head padded to 1,288,064. Listing sha256
`0ca2356d59e59b89d0c60339cd68afb6265a3a0ce5568467316e50b83f33f292`. The GGUF is a one-layer llama with random weights whose vocabulary follows llama.cpp's
converter for a form-A tokenizer.json: one id per distinct string, every other id `[PAD<i>]` UNUSED
(`conversion/base.py`, get_vocab_base). GGUF sha256 `7b2bfa6ba06a311470724cf36f3ab1e58cb80b609f3469085b6a3de2cbcb3c8b`.

## Result

| Rows | Ids | Wrong as converted | of which empty | Wrong after the remap |
|---|---:|---:|---:|---:|
| p1536 base | 131,072 | 0 | 0 | 0 |
| units | 1,071,399 | 0 | 0 | 0 |
| duplicate rows | 85,484 | **85,484** | 85,484 | 0 |
| forced rows | 12 | **4** | 4 | 0 |
| head padding | 97 | not compared | | |

- **As converted, every duplicate row (and the 4 forced rows that repeat a dictionary row) decodes to nothing.** llama.cpp's
  detokenize returns no bytes for an UNUSED token of a BPE vocabulary (`src/llama-vocab.cpp`, token_to_piece). The forced
  rows are what the encoder writes for every masked `<EMAIL>`-style string, so generated text would lose them.
- **Writing the rows' real bytes into the GGUF does not work:** llama.cpp refuses a vocabulary with two ids of the same
  text and the process aborts: `llama-vocab.cpp:2544: GGML_ASSERT(id_to_token.size() == token_to_id.size()) failed` (`duplicate-texts`, exit status -6).
- **The fix is on the serving side:** a duplicate row has the same bytes as its first row, so mapping each duplicate id to
  `duplicate_rows.tsv`'s first id before llama.cpp's detokenize gives every row exactly (0 wrong), or the client decodes
  with the byte table (`decode_ids`). llama-server's own text output drops those pieces, so a client reads the ids.
- **Size is not a problem:** the 1,288,064-token vocabulary loads in 2.49 s, detokenizing every id takes
  2.3 s, and the model runs an id prompt with ids above 1,000,000 and a forced id (logits
  1,288,064 wide, all finite).

## What this does not prove
- The real table and the real KE2 tokenizer.json export were not available: the stand-in has the real p1536 rows and
  placeholders, synthetic units and duplicates. Rerun `check` on the real files when they are public.
- Text into llama.cpp (tokenization) is not tested: serving sends the encoder's ids.
- The KAS head is not covered: a dense head of 1,288,064 rows is a separate question.

## Commands
```
python tokenizer/gguf_vocab_rows.py stand-in --out <dir> --rows 1287967 --padded 1288064 --duplicates 85488
python tokenizer/gguf_vocab_rows.py check --gguf <dir>/converted.gguf --byte-table <dir>/byte_table --forced 12 --out <dir>
python tokenizer/gguf_vocab_rows.py duplicate-texts --out <dir>
python -m pytest -q tokenizer/test_gguf_vocab_rows.py      # 5 passed
```
Versions: llama-cpp-python 0.3.36, gguf 0.19.0, Python 3.12.
