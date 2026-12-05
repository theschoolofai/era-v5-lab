# sample_special.py: .txt and .json.gz readers, and loud failures (TSAI, 5 Dec 2026, 19:21 IST)

TSAI on #1450 (5 Dec 2026, 19:21 IST): give `sample_special.py` (#1474, #1477, #1482) `.txt` and `.json.gz` readers,
so one script serves every pack, and make it fail loudly on a line it cannot parse. The script's author agreed in G1
(5 Dec 2026) and asked for the file and line number of a failure, a non-zero exit, result format 4, and gzip around the
JSON-lines reader.

## What changes

All in `jobs/logs/2026-12-05-special-tags-reasoning-packs/`:

| File | Change |
|---|---|
| `sample_special.py` | `.txt` reader: one document per non-empty line (IndicCorpV2, TSAI in G1, 5 Dec 2026, 08:45 IST), the first `--docs` documents of each of 4 windows that start at 0, 1/4, 1/2 and 3/4 of the file and end where the next starts. `.json.gz` and `.jsonl.gz`: the JSON-lines reader through gzip. A line that is not JSON or not UTF-8, or a file of a format with no reader, fails its file: status `error`, with the line number (the byte offset in a `.txt`), no retry; `main` prints each failed file and exits 1. Result format 4; a `.txt` file's cache key also holds the window count |
| `test_sample_special.py` | 8 new tests, 13 in all: the `.txt` windows (spread over the file, a window that starts inside a line, no overlap), `.json.gz` read as its `.jsonl`, a line that is not JSON and a `.txt` line that is not UTF-8 failing with their line and exit 1, a format with no reader failing unopened, results of format 3 read again |
| `README.md` | The new readers and the loud failure in How; the tests line |

Before this change a `.txt` or `.json.gz` file was read as JSON lines and every line that `json.loads` refused was
skipped, so such a file gave about 0 documents and no error. Team 2's file lists hold 10 `.txt`, 22 `.json.gz` and
6 `.jsonl.zst` files (`ind-hi-hplt`); the `.jsonl.zst` files have no reader and now fail loudly.

## Tests

`tests.txt`: 13 passed.

```
python3 -m pytest -q -p no:cacheprovider teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/test_sample_special.py
```

## The 8 packs of #1450, with the new readers

```
python3 teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/sample_special.py --out <fresh dir> \
  --packs ind-pa-indiccorp ind-as-indiccorp ind-ne-indiccorp ind-mai-indiccorp ind-gom-indiccorp ind-doi-indiccorp \
  ind-brx-indiccorp sci-pes2o --evidence teams/01-data-a/jobs/logs/2026-12-05-sample-special-readers/special_tags_nonparquet_8_packs.json
```

| Pack | Read | Documents | With a special text |
|---|---|---:|---:|
| `ind-pa-indiccorp`, `ind-as-indiccorp`, `ind-ne-indiccorp`, `ind-mai-indiccorp`, `ind-gom-indiccorp`, `ind-brx-indiccorp` | the pack's one `.txt` file, 4 windows of 2,000 documents | 8,000 each | 0 |
| `ind-doi-indiccorp` | its one `.txt` file (1,417,459 bytes): the 4 windows hold all its documents | 6,167 | 0 |
| `sci-pes2o` | the first 2,000 records of 4 of its 22 `.json.gz` files, spread over its list (`train-00000`, `train-00007`, `train-00014`, `validation-00001`) | 8,000 | 0 |

**0 of 62,167 documents hold a special text**, in `text` or, for peS2o, in any field (`id`, `source`, `version`,
`added`, `created`). Every file was read (status `read`), and the run exited 0 (`run_8_packs.log`,
`special_tags_nonparquet_8_packs.json`). This agrees with #1450's own count of these packs (0 of 98,167).

## The 3 packs read before: unchanged

The same command as in `jobs/logs/2026-12-05-special-tags-reasoning-packs/README.md`, with `--evidence` pointing here.
Result format 4 reads their 12 files again. The new evidence equals the committed
`special_tags_reasoning_packs.json` in every field but `key.format`, which is 4 instead of 3 in the 12 file records:

```
diff <(jq -S 'del(.files[].key.format)' teams/01-data-a/jobs/logs/2026-12-05-special-tags-reasoning-packs/special_tags_reasoning_packs.json) \
     <(jq -S 'del(.files[].key.format)' teams/01-data-a/jobs/logs/2026-12-05-sample-special-readers/special_tags_reasoning_packs_format4.json)
```

No output: identical (`run_3_packs.log`, `special_tags_reasoning_packs_format4.json`).

## Speed

- Hardware: one laptop, CPU only.
- The 8 packs: 108.2 s wall (user 23.0 s, sys 31.3 s). The 3 packs: 128.9 s wall (user 17.6 s, sys 9.9 s). Both are
  bound by the network: they stream from the Hub.
- Python loops over documents: yes, in this sampling script, as before this change: it checks at most 2,000 documents a
  window or file one by one, and the new `.txt` reader reads a window's lines one by one.
- Sync check: TODO on CUDA (nothing here runs on a GPU).

## Not done

- A `.jsonl.zst` reader (`ind-hi-hplt`); such a file now fails loudly.
- The three NVIDIA packs stay out of the count list until TSAI says.

## Files

| File | What |
|---|---|
| `tests.txt` | the test command and its last lines |
| `run_8_packs.log`, `special_tags_nonparquet_8_packs.json` | the 8 packs: the run's output, and its evidence (summary per pack, every file's record) |
| `run_3_packs.log`, `special_tags_reasoning_packs_format4.json` | the 3 packs read again with format 4 |
