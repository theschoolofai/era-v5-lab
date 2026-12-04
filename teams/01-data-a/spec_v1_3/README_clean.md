# Cleaner v1.3 (T01 R6)

`spec_v1_3/clean.py` is built from [`sheets/specv1_3.md`](sheets/specv1_3.md) by [`build/build_clean.py`](build/build_clean.py):

```
python -I teams/01-data-a/spec_v1_3/build/build_clean.py
```

It starts as a copy of spec v1.1 (commit `792d15b8`, byte for byte) and differs from the v1.2 cleaner
(`spec_v1_1/clean.py`) in three ways. `spec_v1_1/`, its sheet, its cleaner and every earlier pin are not changed.

## Pin

`CLEANER_VERSION = "1.3"`. The pin is the SHA-256 of `spec_v1_3/clean.py`:

`7ee22845a1b64333c46404903efaed6877cb492f6388213b6259a6479772647a`

It is in `pipeline/clean.json` (`clean` and `clean_sha256`). The v1.2 pin `d2fc1ee5182a92e124e340a35e6dac136f46a35211a3090a0a558c35be11e6b0`
and `b9e78f73…` (#948) stay as they are in the job configs that used them.

## What changed from v1.2

1. **Keys on every pack.** New card `DA-E3-005` (family `shared`, code E3): AWS, GitHub (`ghp_`, `github_pat_`), Google (`AIza`), `sk-`,
   Slack and PEM keys become `EXAMPLE_SECRET`, and the document is kept. A PEM block with a BEGIN line and no END line is replaced from the
   BEGIN line to the end of the text. It runs last, after the family's rules and the shared F1, on every pack in the cleaner's table.
   The card says `SPEC_PACKS = EVERY_PACK`, which the builder replaces with that table. The code packs keep `DA-E3-003` and `DA-E3-004`.
2. **Unknown packs are refused.** `clean()` raises `UnknownPackError` when `pack_id` is missing or not in `_FAMILY`; `check_packs(packs)`
   does the same for a list, so a run can refuse before it starts. Before, such a document passed unchanged.
3. **Six packs registered:** `cadj-notebooks`, `cadj-stackexchange` (code-adjacent), `ind-ml-fw2`, `ind-or-fw2`, `ind-ta-fw2`,
   `ind-ta-sangraha-s` (Indic). They have no medicine of their own: only the shared cards run on them. The table now has 38 packs.

E-mail handling is not changed (the v1.2 rules stay as they are).

## Registering a pack

Add it to `NO_MEDICINE_PACKS` in `build/build_clean.py` (pack name and family), or name it in a family card's `SPEC_PACKS` in the sheet if
it has rules. Then rebuild, and pin the new SHA-256 in `pipeline/clean.json`. The key rule reaches it at the build; a pack that is not
registered is refused.

## Evidence

To be added in `../jobs/logs/` once the tests, the gold-set harm test and the real-part run are done.
