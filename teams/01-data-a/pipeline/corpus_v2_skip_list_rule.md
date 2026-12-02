# The corpus-v2 skip list: the rule for the stage that applies it (spec, not implemented)

This file records TSAI's decision on theschoolofai/era-v5-lab#1058 (1 Dec 2026) for the enforcement PR. No stage applies
[`corpus_v2_skip_list.csv`](corpus_v2_skip_list.csv) yet.

## Where it is applied

- **In the dedup removal stage,** where `apply_dedup.py` removes dedup's rows, **before F2 and sharding.**
- **Policy exclusions stay separate from dedup decisions.** A listed page is never written into dedup's
  `remove_list.csv`. The stage keeps its own result for the skip list.

## How a listed page is found: by content, not by doc_id

- **The key is the row's `pack_id` and `flores_item` (TSAI's decision on #1058, 1 Dec).** It is found from the content
  itself: a document of that pack whose text G9's FLORES-200 fingerprints match on that item is the listed page. The
  match is `fpset` / `decontam_check.py` with FLORES-200, the matcher that found the pages.
- **`doc_id` cannot be the key for corpus-v2.** The list's doc_ids are tokenizer sample v0's ids, for example
  `5e57e2defd59212e`. There are two reasons:
  - **corpus-v1 doesn't use those ids.** It numbers documents by position (`en-fineweb-edu_00017651`). A corpus-v2
    built the same way would match none of the list's doc_ids, so every row would come out "not found", even with the
    page present.
  - **The hash would not hold either.** Sample v0's doc_id is the first 16 hex characters of the sha256 of the
    document's raw text (its manifest's rule). The cleaner can change the text, so a cleaned document's hash does not
    reliably give the same id.
- **`doc_id` stays in the list only as a record** of where the page was found in sample v0.
- **The fingerprint set** must contain `flores200`, as v2 (`2826a3b8…`) and v3 do. The stage names the set's
  `set_sha256` in its report.

## What the stage reports, and when it fails

- **For every row of the list:** `removed` (with each removed document's split, part, row and the match offset) or
  `not found`. A key that is not found is reported, not an error.
- **The stage fails if a listed page is found but not removed** (TSAI on #1058, 30 Nov).
- **The report holds no text:** ids, item ids, offsets and counts only.

## The ledger

- **A separate final category** for these documents (a name such as `removed_by_policy`, chosen by the enforcement PR),
  next to `kept`, `dropped_by_clean`, `removed_by_dedup`, `dropped_by_f2` and `f2_error`. Each document still has exactly
  one.
- **The totals:** cleaned = kept + removed_by_dedup + the new category + dropped_by_f2 + f2_error.

## Why the order matters

F2's fingerprint sets include `flores200`, so F2 would also drop these pages if they reached it. Applying the list
before F2 is what makes the ledger count them as policy exclusions, not F2 drops.

The H3 FLORES check's allow-list (`dedup/h3_flores_allow.csv`, #1096) is read only by that check. It never exempts a
page from the skip list.

## The tests the enforcement PR needs

Use a made-up fingerprint set and made-up text. No FLORES+ text goes in a test.

1. **TSAI's test: a listed page is found when its doc_id does not match.** A cleaned part holds a document that matches
   the listed item, but with a positional doc_id that differs from the list's. The stage finds it, removes it, reports
   its key as `removed`, and the ledger counts it in the new category.
2. **A key with no matching document** is reported as `not found`, and the run does not fail.
3. **A document that matches but is not removed** fails the stage.
4. **A matching document in another pack** is not removed by that row, because the key includes `pack_id`. F2 still
   checks it.
5. **The ledger's totals add up,** with the new category.

## Left to the enforcement PR

- The names of the ledger category, the report fields and the flags.
- The owner, to be assigned (#1058, 30 Nov).
