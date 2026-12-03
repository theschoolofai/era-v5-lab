# T01 R2: per-part MinHash signatures in the cleaning pass, and one global drop list

TSAI's production-readiness item R2: write each part's MinHash signatures in the same pass as cleaning, and run one global
LSH job that writes ONE drop list of exact and near duplicates, without rewriting shards.

## What runs where

| Step | Code | Reads | Writes |
|---|---|---|---|
| Cleaning pass | `pipeline/clean_job.py` with `"minhash": true` (or `{"hashes": 128, "seed": 20261122, "k": 5}`) | the raw part, once | the cleaned part, as before, and its signature files under `<output>/minhash/` |
| Back-fill for parts already cleaned | `dedup/part_signature.py --inputs <cleaned> --out <signatures>` | the cleaned parts | the same signature files |
| Global job | `dedup/global_dedup.py --config <config>` | the signature files only (plus, optionally, the cleaned parts' `url` column for rule 2) | `drop_list.csv` and `global_dedup_summary.json` |

The shard step, or the loader, leaves out every document in `drop_list.csv`, matched on `(pack_id, split, part, row_in_part,
doc_id)`. No part and no shard is rewritten.

## Same decisions as today

Nothing about what counts as a duplicate changes. The signature files hold exactly what `minhash_overlap.py`'s step 1
computes from the same cleaned text (the H1 key's sha256, word 5-gram signatures, code-token signatures). They also hold
the two things that step later re-read the text for: the word 5-gram hashes (the exact Jaccard that decides every H2
pair) and the numbers of math documents. The global job then runs `minhash_overlap.py`'s LSH (`band_pairs`) and rules,
and hands the qualifying pairs to `dedup.py` unchanged: held-out first, licence, url, longer, pack order.

On the 5-pack subset of cleaned sample v0 (below), the drop list is identical to `minhash_overlap.py` then `dedup.py`'s
`remove_list.csv`.

## Signature files (one set per cleaned part)

`<stem>.sig.npy`, `.csig.npy`, `.docs.npz`, `.code.npy` (`minhash_overlap.py`'s work-file layout), `.wsh.npy` (word 5-gram
hashes), `.nums.json` (math numbers), and `<stem>.json`, written last, with the settings, the cleaned part's sha256 and the
sha256 of every file. The clean job records that `.json` in the part's report, and a resume checks it again. The global job
refuses a part whose files do not match their `.json`, or that was signed with other settings.

## Config (global job)

`signatures`, `out`, `splits`, `bands` (default 32; `hashes` must be a multiple), `max_bucket`, `expected_packs`, `inputs`
(cleaned parts, optional: rule 2's url and the rare text/code pairs), and `dedup.py`'s `cross_pack`, `pack_order`,
`licence_usable`, `default_licence_usable`, `gold_dirs`. Example: `global_dedup.json`.

## Limits

- **One machine, in memory.** The global job holds the document table and the candidate pairs in memory, as
  `minhash_overlap.py` does. It stops before LSH above 3,037,000,499 documents, where the int64 pair key overflows
  (#1143 review point 1). The sharded design, 21x6 bands and star edges (#1143) are the next step at full supply.
- **Signature files are larger than signatures.** The word 5-gram hashes are about 8 bytes per word of cleaned text.
- **Text/code pairs.** A pair of a code document and a prose document needs the prose document's code tokens under the
  code pack's lexer. With `inputs`, those few documents are read again, as today; without it, such pairs are not dropped and
  are counted in `mixed_code_text_pairs_unresolved`.
- **New code packs.** `overlap_rules.domain` knows the six code packs of the 38; a new code pack needs its lexer there first.
