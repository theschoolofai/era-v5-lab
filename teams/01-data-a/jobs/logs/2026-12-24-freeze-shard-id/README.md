# frozen_store_view.py refuses a shard_id that is not a nonempty string (24 Dec 2026)

A follow-up to #2415. Team 6's `read_shards` sorts and keys a view's shards by `shard_id`. On a store whose committed shard
manifest has a `shard_id` that is a list, an object, a number or `null`, `frozen_store_view.py freeze` stopped with the loader's
own `TypeError` when it computed the loader pins, and so did `check` on a view with loader pins. A `""` or a missing `shard_id`
was frozen into a view the loader cannot read.

`refuse_bad_shard_ids()` now checks the committed shard manifests that `freeze` and `check` already list, before the loader
pins are computed:
- `freeze` refuses such a store (exit 2, no `FROZEN.json`): "the store does not check, so no view was made usable: the
  committed shard manifest ... has shard_id ..., not a nonempty string";
- `check` reports such a view (a view frozen before this fix), and does not compute the loader pins.

## Tests

`teams/01-data-a/pipeline/tests/test_frozen_store_view_shard_id.py`, a new file (#2128 and #2279 edit
`test_frozen_store_view.py`). It uses that file's made-up synced store, with one train manifest's `shard_id` changed and the
done marker listing it as changed. Six values: a list, an object, a number, `null`, `""`, left out.

| `shard_id` | Main: `freeze` | Main: `check` | With the fix |
|---|---|---|---|
| a list, an object, a number, `null` | `TypeError` from `read_shards` | `TypeError` | `freeze` exit 2; `check` names the manifest |
| `""`, left out | exit 0: a view is made | no problem, or other problems | `freeze` exit 2; `check` names the manifest |

One laptop, CPU, Python 3.12, on a copy of main `36a13496` (`tests.txt`):
- the new tests: 12 failed and 1 passed on main, 13 passed with the fix;
- with `test_frozen_store_view.py`, `test_finish_freeze.py` and `test_view_leak_check.py`: 65 passed;
- main with #2128 and this PR merged, and with #2279 and this PR merged (`git merge-file`, no conflict: `merge_check.txt`),
  the same four files with each PR's own `test_frozen_store_view.py`: 69 and 73 passed;
- each part of the check removed or weakened in turn fails 2 to 6 of the 13 new tests.

#2415's new test freezes a store with such a `shard_id`, as a view made before this fix, to test `view_leak_check.py`'s own
refusal. Its commit 3 sets `refuse_bad_shard_ids` to a no-op in that test (`raising=False`, so it runs on main too): 23 passed
with and without this fix.

## Speed

The check reads each committed shard manifest (one small JSON file per shard) once, from the list `freeze` and `check` already
make; no loop over documents or tokens. 10,000 manifests: 0.43 s. `grep_audit.txt`: no hits. The CUDA sync check does not apply.
