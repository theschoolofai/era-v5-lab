# view_leak_check refuses one shard_id in two committed train manifests (Data A lead on #2260)

`check_pick()` built a `{shard_id: manifest}` map of the view's committed train manifests. When two committed manifests had one
`shard_id`, the map kept only the last. If the first lacked a field `heldout_leak_check` needs, the checker skipped it and picked the
second. The two maps then agreed, and the check passed with a committed shard unchecked. Team 6's loader refuses one `shard_id`
twice, so the leak summary must not cover a view that the loader would refuse.

`check_pick()` now refuses a `shard_id` that two committed train manifests share (exit 2, nothing written), naming both files.

## Tests

`test_two_committed_train_manifests_with_one_shard_id_are_refused`: two parts are committed with the same shard numbers, so their
train manifests share a `shard_id`. One of them lacks `sample_metadata_sha256`, either the first or the second.

On main `36a13496`, which holds #2260 (one laptop, CPU, Python 3.12; `tests.txt`, 24 Dec; first run on 20 Dec with #2260's code at `f03c99bf`, the same results):

| | First lacks the field | Second lacks the field |
|---|---|---|
| Before | exit 0: "2 held-out docs against 1 train shards" | exit 2, but for another reason (the checker reads another file) |
| After | exit 2: "two committed train manifests have shard_id ..." | exit 2: the same |

All 17 tests of `test_view_leak_check.py` pass (main's 15 and these 2). With `test_finish_freeze.py` and `test_frozen_store_view.py`,
the three files give 54 passed. Only `test_view_leak_check.py` imports `view_leak_check.py`.

## Speed

One dictionary lookup per committed manifest; no loop over documents or tokens. `grep_audit.txt`: the speed rule's grep audit on
the 9 added lines, no hits.

## A shard_id that is not a nonempty string (commit 2, Data A lead on #2415)

`check_pick()` used each committed train manifest's `shard_id` as a dictionary key, so a list or an object stopped it with
`TypeError: unhashable type` instead of a refusal. A number, `null` or `""` was not refused at all: the check passed and wrote a
summary. `check_pick()` now refuses a committed train manifest whose `shard_id` is not a nonempty string (exit 2, nothing written),
naming the manifest.

`test_a_committed_train_manifest_whose_shard_id_is_not_a_nonempty_string_is_refused`: one part committed with its train manifests'
`shard_id` set to a list, an object, a number, `null` or `""`, or left out (`tests.txt`):

| `shard_id` | Commit 1 (`06ba3965`) | Commit 2 |
|---|---|---|
| a list, an object | `TypeError: unhashable type` | exit 2: "the committed train manifest ... has shard_id ..., not a nonempty string" |
| a number, `null`, `""` | exit 0: the check passes and writes a summary | exit 2: the same |
| left out | exit 2, for another reason | exit 2: the same |

The view in this test is frozen as where Team 6's loader does not import (no loader pins). Where it imports, `freeze` stops first:
the loader's `read_shards` raises its own `TypeError` on a list or an object `shard_id` when it computes the pins.

All 23 tests of `test_view_leak_check.py` pass; with `test_finish_freeze.py` and `test_frozen_store_view.py`, 60 passed. Each part of
the new check, weakened in turn, fails 1 to 6 of the new tests. One `isinstance` check per committed train manifest, in the loop that
was there; `grep_audit.txt`: no hits.
