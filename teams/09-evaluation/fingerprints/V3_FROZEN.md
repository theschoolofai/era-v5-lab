# v3 is frozen

Team 09. `tanmays369`, 1 Dec 2026. Requested by TSAI on #909: *"Freeze v3 now: no further changes to it.
Additions go into v3.1 with their own sha256."*

## What is frozen

| | |
|---|---|
| Set | `teams/09-evaluation/fingerprints/v3/` |
| `set_sha256` | **`db85c9a070ced3efe6ef9d798ca32be3133671de516083c2adef0d6106b89150`** |
| Sets | **35** |
| Items | 195,406 |
| N-grams | 12,807,619 |
| Size | 223 MB |
| Frozen | **1 Dec 2026** |

**Nothing under `fingerprints/v3/` changes from this date.** Not a file, not a manifest field, not a note. The
`set_sha256` is the sha256 of `SHA256SUMS`, so any edit anywhere in the folder changes it.

## Why it had to be frozen

The v3 `set_sha256` moved **five times** between 29 Nov and 1 Dec: `2a235987` → `876f3b86` → `3f14c40a` →
`c8d9d4cb` → `db85c9a0`. Each move was for a legitimate reason — opaque ids, the MATH licence, then three new sets —
but the effect was that **any note quoting a v3 hash went stale within hours.** Team 1's #1136 pins `db85c9a0`
for its harm validation, and a pin that can move is not a pin.

The last three moves were mine, adding INCLUDE, IndicSentiment and IndicXParaphrase in place. Each was the right
set to add and the wrong way to add it.

## What this means for consumers

**Pin the `set_sha256`, not the version name.** `v3` will never mean anything else now, but a reader who writes
"v3" without the hash cannot tell which of the five they meant.

Known pins in the repo:

| Where | Pins |
|---|---|
| Team 1's `spec_v1/f2_rule.py` | **v2** (`2826a3b8…`) — unchanged, the corpus pin |
| Team 1's #1136 harm validation | v3 `db85c9a0…` |
| Nisarg's corpus-v1 shard check (#755) | ran both v2 and v3 `db85c9a0…` |
| `fpset.DEFAULT_VERSION` | **v2** — the checkers still default to v2 |

## v3.1 (`v31/`) is where new sets go

A new benchmark needs its own set. That means **v3.1**, built as `v3 + the new sets`, with **its own
`set_sha256`**, and consumers opting in explicitly with `--fingerprints .../v31`.

**The folder is `v31/`, not `v3.1/`** — folder names cannot carry the dot. `fpset.VERSION` is `v31` and
`SET_NORMALIZE` maps it to `g9-v2`; `DEFAULT_VERSION` stays `v2`.

**v31 shipped on 1 Dec** with IndicQA in it: `set_sha256 454e129c…`, 36 sets, a strict superset of v3.
What is still queued for a later version:

| Candidate | Why | Status |
|---|---|---|
| **IndicQA** | 11 languages, covers all 10 pack languages **plus Assamese**, and it is the benchmark AssameseQA's non-author half is taken from | ✅ **in v31** (`454e129c…`), 18,586 items; flags 1,250 of the 1,335 non-author AssameseQA rows |
| **`[asy]` handling for MATH** | Nisarg's #755 run found 5 false positives from shared Asymptote drawing code — plain C nested loops that also appear in MATH's `[asy]` blocks | Proposed, not measured |

## The one thing that is *not* frozen

`benchmarks.toml` — the **registry** — is not the set. A row can be added or corrected there without touching
`fingerprints/v3/`, and a set built from a changed row is v3.1, not v3. This note itself lives outside the folder
for the same reason.
