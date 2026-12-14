# T01 for T02: a repeated text in a FineWeb-2 part, before and after #1963

One whole FineWeb-2 file was streamed with main `0863fad3`: `ind-hi-fw2` `data/hin_Deva/train/000_00000.parquet`
(4,841,503,429 bytes, 2,910,000 rows, revision `af9c1333…`), with `run_second_pack.sh` on one 16-vCPU x86-64 worker.
Its clean stage stopped after about 64 minutes:

```
ERROR: invalid text or duplicate doc_id: train/ind-hi-fw2/part-000_00000.parquet
```

The same raw file was then converted again, once with main's `hub_to_part_v1.py` and once with #1963's, and the doc_ids
of each converted part were counted (a repeated doc_id is a repeated text: doc_id is the first 16 hex of the text's
sha256).

## Results

| | main `0863fad3` | #1963 |
|---|---|---|
| claim `source_rows` (rows read) | 2,910,000 | 2,910,000 |
| claim `rows` (rows in the part) | 2,910,000 | 2,909,999 |
| claim `repeated_rows` | 0 | 1 |
| distinct doc_ids in the part | 2,909,999 | 2,909,999 |
| rows that repeat an earlier doc_id | 1: row 2,080,179 repeats row 579,105 (doc_id `7633d396b15a830d`, a 2,867-byte text) | 0 |

So on main the part holds one text twice, 72% of the way through the file, and the clean stage refuses the part when
it reaches it; with #1963 the second copy is not written and is counted in the claim.

## Files

| File | What |
|---|---|
| `evidence/run_A_clean_error.txt` | the clean stage's last line in the streamed run (main) |
| `evidence/before_claim.json`, `evidence/after_claim.json` | the converter's claim, main and #1963 |
| `evidence/before_dups.txt`, `evidence/after_dups.txt` | the doc_id count of each converted part (no text is printed) |

The counts come from a small script that reads the part's `doc_id` column the way `clean_job.py` does and reports the
row numbers of repeats. Paths read from the repository root.

## Reproduce

From the repository root, with the raw file in `<raw>/000_00000.parquet`:

```bash
python -I teams/02-data-b/pipeline/hub_to_part_v1.py --part ind-hi-fw2--data__hin_Deva__train__000_00000.parquet \
  --hub-id HuggingFaceFW/fineweb-2 --in <raw> --out <out> --revision af9c13333eb981300149d5ca60a8e9d659b276b9
```
on main and on #1963, then count repeated values of the part's `doc_id` column.
