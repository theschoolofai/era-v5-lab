# view_leak_check.py refuses a train shard heldout_leak_check would pick that is not the view's committed one (review of 43ece438)

At `43ece438`, `shard_folders()` looks for an unlisted manifest by its file name (`<pack>-<split>-<6 digits>.json`, the loader's
predicate). Team 5's `heldout_leak_check.train_shards()` picks train shards by content: every `*.json` of a folder with the manifest
fields (`leak_check.REQUIRED`) and `split: train`, whatever its name. So a JSON file such as `extra.json` that no done marker lists
passed the wrapper and was read as one more train shard, and the summary covered a shard the loader does not read.

`view_leak_check.py` now has `check_pick()`: before the check runs, it calls `train_shards()` of the same loaded module on the view's
folders, and refuses (exit 2, nothing written) unless that pick is exactly the view's committed train manifests (`{shard_id: manifest}`
equal). It refuses:
- a train shard the checker would read that no done marker lists (a JSON file with a manifest's fields, under any name);
- a committed train shard the checker would leave out (a manifest without every field it needs);
- a committed shard for which the checker would read another file.

Team 5's file is not changed, so the summary's `code_sha256` stays the code that ran, and the two selections cannot drift: the wrapper
asks the checker's own function. The name check of `43ece438` stays. The runbook's exit-2 line names the new case.

## Tests (`tests.txt`)

`test_view_leak_check.py`: 15 passed, one laptop, CPU. New:
- `test_a_train_shard_the_checker_would_pick_that_is_not_the_committed_one_is_refused`, 3 cases on a view of two parts:
  `new_shard_id` (the reproduced case: `extra.json` with a committed manifest's fields and another `shard_id`), `left_out` (a committed
  manifest without `sample_metadata_sha256`) and `replaced` (the same, plus `extra.json` with that shard's full fields). On the wrapper at
  `43ece438` all three pass the view with exit 0: the summary covers 3, 1 and 2 train shards, where the view commits 2.
- `test_a_second_manifest_for_a_committed_shard_is_refused_before_the_check_runs`: `extra.json` with the same `shard_id`. The checker's
  `train_shards()` refuses a `shard_id` twice; `43ece438` reaches that refusal inside the run, after its "shard folders in the view"
  line, and the fix before the check runs, with the checker's own words.
- `test_a_json_file_that_is_not_a_train_manifest_beside_the_shards_is_not_refused`, the near miss: a JSON file without a manifest's fields,
  next to the writer's quality reports. The view checks, and the trainer's `check_leak_summary` accepts the summary, on both versions.

`commit()` takes `drop=`: manifest keys taken out of a part's train manifests before its done marker is written.

The PR's test command (`test_view_leak_check.py`, `test_frozen_store_view.py`, Team 5's `lab5/heldout_guard`): 44 passed. The pipeline
suite without `test_finish_data_a.py` and the leak-named tests (#1990, TSAI's ruling pending): 1052 passed, 9 skipped, in 6 min 31 s.

## Speed

`train_shards()` reads each folder's JSON files once more before the check, the same small files the check reads; the check
itself decodes every train document. Not measured on a full view (below). The grep audit has no hits in the added lines
(`grep_audit.txt`).

## Not done

- No run on a real frozen view: none is on this laptop, and TSAI's hold of 8 Dec stops shard runs. The tests build their views from parts
  written by Data A's shard writer in dictionary mode and frozen with `frozen_store_view.py`.
- A JSON file with a manifest's fields and `split: validation` that no done marker lists is not refused: the checker reads train shards only,
  so it is not in the summary, and the loader reads committed manifests only.
