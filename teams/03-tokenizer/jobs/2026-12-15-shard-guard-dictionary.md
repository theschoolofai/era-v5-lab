# The p1536 shard checks refuse a top-1M dictionary shard (15 Dec 2026)

`encoder_checks/corpus_checks.py` (`shard_docs`, which `dict_checks.py --sample-1pct` also uses) and
`harness/roundtrip_shards.py` (`open_shard`) took a shard as p1536 when its manifest's `tokenizer_sha256` was p1536's.
A dictionary shard keeps that sha256 (the p1536 file inside the dictionary package) and names its dictionary in
`dictionary_sha256` and `encoder_sha256` and in header slots 3-10 (Data A's `shards/shard_writer.py`, lines 276 and
676-677). Both now refuse such a shard, and a shard whose header slots 3-10 hold neither the tokenizer's sha256 nor
zeros (zeros: written before R5).

One laptop, CPU. Main is `33f1b039`.

## Tests

```bash
python3 -m pytest -q -p no:cacheprovider teams/03-tokenizer/encoder_checks/test_corpus_checks.py teams/03-tokenizer/encoder_checks/test_dict_checks.py teams/03-tokenizer/encoder_checks/test_encoder_checks.py teams/03-tokenizer/harness/test_roundtrip_shards.py
```

| Run | Result |
|---|---|
| this branch, in a checkout | 46 passed in 17.24 s |
| main's code with the new tests | 5 failed, 41 passed |
| main's three test files on main | 38 passed |

The 5 new tests that fail on main:

| Test | On main |
|---|---|
| `test_corpus_checks.py::test_a_dictionary_shard_is_refused` | DID NOT RAISE |
| `test_corpus_checks.py::test_a_header_pinned_to_another_sha256_is_refused` | DID NOT RAISE |
| `test_dict_checks.py::test_sample_1pct_refuses_a_dictionary_shard` | DID NOT RAISE: `sample_docs` decodes the shard with p1536 |
| `test_roundtrip_shards.py::test_a_dictionary_shard_is_refused` | the shard opens |
| `test_roundtrip_shards.py::test_a_header_pinned_to_another_sha256_is_refused` | the shard opens |

The synthetic dictionary shard has the documents `[100, 131075, 900000]` and `[1287966, 7]`. On main,
`dict_checks.sample_docs` returns the text of ids 100 and 7 only: the three ids above 131,071 are dropped without an
error. Three new tests pass on main and here, so good shards keep passing: a p1536 shard with the tokenizer's sha256 in
slots 3-10 (both tools) and one with zeros, before R5 (`roundtrip_shards.py`; the existing `corpus_checks.py` tests
already write zeros).

## Real shards: TSAI's sample-1pct (p1536)

The 80 shards of `sample-1pct-p1536-v1` (every file matches the folder's `SHA256SUMS`) all have zeros in slots 3-10. Both tools, with main's code and with this branch's:

```bash
python3 -I -B teams/03-tokenizer/encoder_checks/corpus_checks.py --sample-1pct <unzipped sample-1pct-p1536-v1> --out <out>/corpus
python3 -I -B teams/03-tokenizer/harness/roundtrip_shards.py <unzipped sample-1pct-p1536-v1>/shards --tokenizer teams/03-tokenizer/release/tokenizer.json --out <out>/roundtrip.md
```

| Tool | Main | This branch |
|---|---|---|
| `corpus_checks.py` (C1, every document) | PASS: 11,200 docs, 10,322,352 tokens; 33.1 s wall | PASS: the same; 30.4 s wall |
| `roundtrip_shards.py` (up to 1,000 docs per domain) | PASS: 4,471 docs, 80 shards, 6 domains, 0 skipped; 7.6 s wall | PASS: the same; 7.2 s wall |

The two reports' JSON are equal apart from the timings.

## Speed

The checks read 11 header words and two manifest fields per shard; no loop over documents or tokens was added. The
tokenizer's sha256 is now taken once per run instead of once per shard. No GPU code.
