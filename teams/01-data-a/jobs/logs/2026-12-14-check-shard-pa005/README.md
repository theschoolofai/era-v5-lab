# T01: the shard auditor reads PA-005's manifest fields and a dictionary shard's pins (14 Dec 2026)

`teams/01-data-a/audit/check_shard.py` checks each shard manifest against
`teams/01-data-a/shards/shard_manifest_v1.template.json`. PA-005 (#1639, 8 Dec) made `shard_writer.py` write
`programming_language` and `translation_provenance` in every manifest, after `split`, and documented them in
`shard_format_v1.md`. The template did not get them. So on main:
- the auditor reports both as fields outside the template on every shard the writer makes, and
  `tests/audit/test_check_shard.py::test_a_real_rollover_run_passes` fails;
- it counts `programming_language: null` as an empty value, which fails every shard of a pack that is not code (the
  rollover test's pack is Go, so the test does not show it);
- it reports a dictionary shard's `dictionary_sha256` and `encoder_sha256` as fields outside the template.

What changed:
- **The template** has the two fields after `split`: `"programming_language": null`, `"translation_provenance": "native"`.
  `verify_shards.py` requires every template field but the licence pair, so it now requires these two as well. The writer
  writes both in every manifest since PA-005; a shard written before 8 Dec now fails `verify_shards.py`'s field check.
- **`check_shard.py`:**
  - `dictionary_sha256` and `encoder_sha256` are known fields, both or neither, as the licence pair is. They stay out of
    the template, so `verify_shards.py` does not require them of a tokenizer shard. When a manifest has them, each must
    be 64 lowercase hex characters, as a sha256 hexdigest is.
  - `programming_language` may be null.
  - Two value checks, run when the field is there:
    - `programming_language` is the one value the writer writes from the manifest's own `capability_lane` and
      `language` (`programming_language_of`): the `language` of a code pack; null for a code pack in more than one
      language (`language` is `code`) and for a pack that is not code;
    - `translation_provenance` is `native` or `translated`, and `translated` when the pack id says so (it holds
      "translated" or ends in `-sangraha-s`, as `pack_table.translation_provenance` reads it). A pack the source list
      marks translated is not checked: the auditor does not read the source list.
- **`tests/audit/test_check_shard.py`:** the fixture's code-go shard sets `programming_language` to `go`, as the writer
  does. 23 new cases:
  - the values the writer writes pass: a pack that is not code, a code pack in more than one language, a translated pack;
  - values it never writes fail: a language on a pack that is not code; another language, or null, on a code-go pack;
    a language on a code pack in more than one language; an empty `programming_language`; a null or unknown
    `translation_provenance`;
  - a manifest from before PA-005 fails only "all template fields present";
  - the dictionary pins pass as a pair and fail alone; a truncated, upper-case or non-string pin fails the form check;
    a tokenizer shard has no form check;
  - a translated pack id (`ind-hi-sangraha-s`, an id with "translated") fails with `native` and passes with
    `translated`; a pack id that says neither (code-go) has no such check.

The runs were on one laptop, CPU, Python 3.12.10 (pytest 9.1.1, numpy 2.4.3, pyarrow 23.0.1, torch 2.13.0), on this
branch from main at `83af1b61`.

| Run | Result | Time |
|---|---|---:|
| `test_check_shard.py` with main's `check_shard.py` and template ([`before.txt`](before.txt)) | 31 failed, 43 passed: the rollover test, 17 of the 23 new cases, and 13 tests whose shard now carries the two PA-005 fields, as the writer's do | 12.77 s |
| `tests/audit` with the fix ([`tests.txt`](tests.txt)) | 225 passed, 1 failed | 18.55 s |
| `shards/tests`, which use `verify_shards.py` and the template ([`tests_shards.txt`](tests_shards.txt)) | 724 passed, 4 skipped, 0 failed | 1255.92 s |
| `pipeline/tests` ([`tests_pipeline.txt`](tests_pipeline.txt)) | 1107 passed, 11 skipped, 2 xfailed, 0 failed | 505.50 s |
| end to end, cold start: `check_shard.py` folder mode on the rollover test's shards ([`e2e_run.log`](e2e_run.log)) | 6 shards: 336 PASS, 12 FAIL, 12 NOT CHECKED; the map: 30 PASS | real 0.60 s |

- The 1 failure in `tests/audit` is `test_medicine_replacement_check.py::test_the_real_report_and_the_real_sheet`. It
  fails the same way on main; this change does not touch it.
- `shards/tests` and `pipeline/tests` give the same counts on main. They ran with this branch's template; the exact
  `programming_language`, pin form and translated pack id checks came after, and neither suite runs `check_shard.py`.
- The end-to-end run's 12 FAIL are the two that a test run always has, on each of the 6 shards: G6's baseline tokenizer
  is not a frozen tokenizer, and the test's `clean.py` is not one in this checkout (the rollover test expects exactly
  these two). The 12 NOT CHECKED are the dedup code hashes (null: adopted) and the special ids below 130,725 (no
  `--specials-from`). Every field check passes on all 6 shards: template fields, no empty values,
  `programming_language` (`go` for code-go) and `translation_provenance` (`native`).

## Speed

| Stage | Time |
|---|---:|
| `check_shard.py` on 6 shards and their map, Python start included | real 0.60 s |

- **No Python loops over rows, documents, tokens or pairs:** yes. The changed lines go over the manifest's fields, the
  two optional pairs and the two dictionary pins.
- **Static audit** ([`grep_audit.txt`](grep_audit.txt)): no host-device sync calls. In the lines this branch changes,
  the hits are line 55 (a comment), line 103 (the two optional pairs), line 108 (the manifest's fields) and lines
  111-115 (the two dictionary pins).
- **CUDA sync check:** TODO on CUDA (nothing here runs on a GPU).

## Commands

From the repository root:

    python3 -m pytest teams/01-data-a/tests/audit/test_check_shard.py -q --tb=line -p no:cacheprovider

(with main's `check_shard.py` and template: `before.txt`)

    python3 -m pytest -q -p no:cacheprovider -rfEX teams/01-data-a/tests/audit
    python3 -m pytest -q -p no:cacheprovider -rfEX teams/01-data-a/shards/tests
    python3 -m pytest -q -p no:cacheprovider -rfEX teams/01-data-a/pipeline/tests
    python3 -m pytest -q -p no:cacheprovider teams/01-data-a/tests/audit/test_check_shard.py -k rollover --basetemp=<dir>
    /usr/bin/time -p python3 -I teams/01-data-a/audit/check_shard.py <dir>/test_a_real_rollover_run_passe0/shards --expect-dataset-version test --json e2e_checks.json

## Not covered

- No real shard: TSAI's hold of 8 Dec stops shard runs. The end-to-end run reads the rollover test's shards (made-up
  rows, G6's baseline tokenizer, a code-go pack). A pack that is not code, a code pack in more than one language and a
  translated pack are tested on edited manifests only.
- A dictionary shard's header slots 3-10, vocab and special ids: the auditor still checks them against p1536's.
- No store written before PA-005 was checked again with `verify_shards.py`.
