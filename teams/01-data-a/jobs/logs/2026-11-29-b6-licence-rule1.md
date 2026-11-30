# B6: licence rule 1 (NC, ND and unstated allowed; licence column kept): dedup on all 38 packs, before and after

Sunday 29 November 2026. Narasimha Teja (narasimhatejav), Team 1 (Data A).

**Rule (TSAI, Lab 5 lab rule 1, 28 Nov 2026):** "NC, ND and unstated licences are allowed." Team 10 records the same ruling, for all data, post-training data too (`teams/10-post-training/licences/licence_table.md`, 1ee65d5c). Keep the licence column.

**Result:** on all 38 sample packs the change removes nothing new and keeps nothing new. `remove_list.csv`, `dedup_log.jsonl`, `dedup_groups.csv`, `heldout_duplicates.csv` and `empty_documents.csv` are byte-identical before and after, on two different 38-pack inputs. On the earlier 38-pack overlap rerun they also match the hashes of the 18 Nov licence-map check. All 38 packs were already usable, so the effect is on packs that join later (B2): an NC, ND or unstated source gets a row and `true` instead of being removed at rule 1.

## 1. What changed

| File | Change |
|---|---|
| `dedup/source_priority_v1.md` | Rule 1: NC, ND and unstated are usable. "Not usable" is left for a pack marked `false` (Team 10's generator exclusions) or with no entry. The licence column is kept (#966), `unstated` is a recorded value whose `license_source` still points at Team 10's Stage 0 row, and a null licence is still refused. A dated note is added. The worked example is redone: the NC copy now survives, decided by rule 3. |
| `dedup/dedup.json` | **Not changed** (identical to main, sha256 `4ad067c0…`, as pinned in `jobs/2026-11-19-first-training/approved_inputs.json`). All 38 `licence_usable` values are already `true`, and `default_licence_usable` stays `false`, because it means "no entry yet", not "licence unstated". A first draft added one sentence to `_comment`; it was dropped in review because any byte change breaks the corpus-v1 job's sha256 pin (section 6), and the same text is in `source_priority_v1.md`. |
| `dedup/licence_status_before_scale_v1.md` | A dated update: NC, ND and no stated licence are In. The old "Out" entries are struck through, not deleted, because the note is kept as the record. |
| `dedup/tests/test_dedup.py` | Two new tests: `test_nc_nd_and_unstated_packs_marked_usable_keep_their_survivor` and `test_a_pack_with_no_licence_entry_is_still_unusable`. |
| `shards/tests/test_pack_table.py` | One new test: `test_nc_nd_and_unstated_licences_are_accepted_and_kept`, for CC-BY-NC-4.0, CC-BY-ND-4.0, CC-BY-NC-ND-4.0 and `unstated (no LICENSE file in repo, checked 28 Nov)`, each with a `license_source` in #966's `licence_table.md@<rev> (Stage 0)` form. |

No code changed. `dedup.py` already applies rule 1 from the per-pack map, and `pack_table.py` already keeps `license` and `license_source` and refuses a null (#966).

## 2. Inputs and how it was run

- **Code:** TSAI main at `d3fb672b`, plus this branch's changes. Python 3.12 with the 12 pins of `jobs/2026-11-19-first-training/requirements_pipeline.txt`, except scipy 1.16.3 (1.15.3's `scipy.sparse` does not load on macOS Darwin 27). Apple M3 Pro.
- **Before:** `dedup.json` as on main. **After:** the first draft's `dedup.json`, which differed only in `_comment` (checked by script before the runs). That draft is dropped, so "after" now equals main; the runs show that no value in `dedup.json` needs to change for the new rule.
- **Command, for each config:** `python -I teams/01-data-a/dedup/dedup.py --config <config>`. Each config is `dedup.json` with only `results`, `inputs` and `out` changed.

| Input | What it is | `results` / `inputs` |
|---|---|---|
| **A: current pipeline** | `run_pipeline.py` on main `d3fb672b`, 48 of 48 checks: clean, overlap, dedup. One train part of each of the 38 packs (the smaller part where a pack has two) and all 38 held-out parts, from `Cap1-packs` (manifest `7fd647c8…`). 755,884 documents. | its `overlap/` and `clean/`, so rule 2 (url) is active |
| **B: earlier 38-pack rerun** | The overlap rerun TSAI returned (#469; `jobs/results/2026-11-12-overlap-rerun/`). All 86 parts, 1,414,996 documents. `overlap_docs.parquet` `4f61c80a23a9e49b4b12b2d6aaff639771d70fc2dd130f0a73d99a8449992e30` (not in the repo; TSAI's link), `overlap_matches.csv` `ff8e4feec9f390cd78648ed0808095db1c8baf8484a5ed1a9c8a9016398d0433` | `inputs: ""`, so rule 2 decides nothing, as in the 18 Nov check |

## 3. SHA-256, before and after

| File | A: before = after | B: before = after | B: 18 Nov licence check (`2026-11-18-dedup-licence-check.txt`) |
|---|---|---|---|
| `remove_list.csv` | `29522b601a1d7c2eee20b7443ab369f20d5c5f53c16398c146673c9f6709f2e3` | `c894d43de0bd092a7096815330b8e01322fb0e5835e034d9aaa256c3345ad1df` | same as B |
| `dedup_log.jsonl` | `8a9a62043f47acf7ce01dff35c85e8ed2220034e264426e4c3146e4bb5c45ef8` | `b73cfdba60929ab2833d5525cb2faf323d194a42be21c8a63aa47450629d61a0` | same as B |
| `dedup_groups.csv` | `902be8c00011c0618bf5d0238c89af1b5099fe6f887f044566b23a47f041cf02` | `32d34f3bf7531c618a10f15ed45d9133a394b220cf5bd93577dc5b80d5e6c883` | same as B |
| `heldout_duplicates.csv` | `bda0cd4afca13791f8e5a7e615d5d26d50f096012dc0ddc6065cfedfef9ebab9` | `bda0cd4afca13791f8e5a7e615d5d26d50f096012dc0ddc6065cfedfef9ebab9` | same as B |
| `empty_documents.csv` | `20b340817adf32f6dddfd48e07d48a65e6122a100f3eed663fbbc5ce91f4deca` | `d55f940a87844f08ff7f7fcb07f1a1b652fec817a65df6a987a69a32f3b0efa6` | same as B |
| `dedup_summary.json` | differs only in `config.out` and `seconds` | differs only in `config.out` | not given in the 18 Nov log |

`dedup_summary.json` does not record `_comment`, so the draft's one changed key left no trace in the summary. `licence_default_used_for` is `[]` before and after in both: every pack has an entry.

Console, B (before = after, and the same lines as the 18 Nov log): 1,414,996 documents, 2,729 matches, 1,084 clusters; removed 1,345 (H2 1,289, H1 56; within pack 1,309, cross pack 36); clusters by priority rule `{0: 28, 3: 769, 4: 287}`; held-out removed 0.
Console, A (before = after): 755,884 documents, 2,149 matches, 1,021 clusters; removed 1,231 (H2 1,189, H1 42; within pack 1,212, cross pack 19); clusters by priority rule `{0: 27, 2: 16, 3: 709, 4: 269}`; held-out removed 0.

## 4. The 38 packs side by side

Removed is train documents removed by dedup (`dedup_summary.json` `by_pack`). The licence is the start of the `license` cell in `shards/pack_table.json` (#966); `usable` is `licence_usable` in `dedup.json`, before and after. The last column is TSAI's returned dedup job on the same rerun (#255, `jobs/results/2026-11-14-dedup/`).

| Pack | Licence | Usable | A docs | A removed before | A removed after | B docs | B removed before | B removed after | TSAI #255 removed |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|
| `code-go` | other | true | 21,063 | 2 | 2 | 77,765 | 6 | 6 | 6 |
| `code-js-ts` | other | true | 31,613 | 0 | 0 | 117,208 | 0 | 0 | 0 |
| `code-java` | other | true | 23,075 | 0 | 0 | 85,518 | 4 | 4 | 3 |
| `code-cpp` | other | true | 14,777 | 0 | 0 | 55,195 | 6 | 6 | 5 |
| `code-rust` | other | true | 15,640 | 16 | 16 | 58,795 | 61 | 61 | 58 |
| `code-python` | other | true | 19,886 | 0 | 0 | 73,305 | 13 | 13 | 9 |
| `en-fineweb-edu` | ODC-By v1.0 | true | 18,516 | 1 | 1 | 72,100 | 15 | 15 | 15 |
| `en-dclm` | CC-BY-4.0 | true | 15,437 | 1 | 1 | 60,802 | 11 | 11 | 11 |
| `en-nemotroncc-synth` | Common Crawl terms + permissive synthetic contribution | true | 51,277 | 0 | 0 | 198,877 | 1 | 1 | 1 |
| `en-nemotroncc` | Common Crawl terms | true | 23,110 | 4 | 4 | 89,183 | 19 | 19 | 19 |
| `math-megamath` | ODC-By v1.0 | true | 15,251 | 9 | 9 | 17,803 | 15 | 15 | 15 |
| `math-finemath` | ODC-By v1.0 | true | 26,793 | 3 | 3 | 28,830 | 3 | 3 | 3 |
| `sci-finepdfs` | ODC-By v1.0 | true | 5,905 | 0 | 0 | 6,074 | 0 | 0 | 0 |
| `cadj-commits` | mit | true | 75,579 | 899 | 899 | 75,579 | 895 | 895 | 904 |
| `cadj-notebooks` | apache-2.0 | true | 15,732 | 14 | 14 | 15,732 | 14 | 14 | 14 |
| `cadj-stackexchange` | cc-by-sa-4.0 | true | 41,805 | 199 | 199 | 41,805 | 199 | 199 | 199 |
| `ind-bn-fw2` | ODC-By v1.0 | true | 10,809 | 0 | 0 | 10,809 | 0 | 0 | 0 |
| `ind-bn-sangraha-v` | CC-BY-4.0 | true | 10,217 | 1 | 1 | 10,217 | 1 | 1 | 1 |
| `ind-gu-fw2` | ODC-By v1.0 | true | 23,011 | 0 | 0 | 23,011 | 0 | 0 | 0 |
| `ind-hi-fw2` | ODC-By v1.0 | true | 13,932 | 0 | 0 | 13,932 | 1 | 1 | 0 |
| `ind-hi-hplt` | CC0-1.0 | true | 8,515 | 0 | 0 | 8,515 | 0 | 0 | 0 |
| `ind-hi-indiccorp` | CC-BY-4.0 | true | 110,755 | 4 | 4 | 110,755 | 4 | 4 | 4 |
| `ind-hi-sangraha-s` | CC-BY-4.0 | true | 7,542 | 35 | 35 | 7,542 | 35 | 35 | 35 |
| `ind-hi-sangraha-v` | CC-BY-4.0 | true | 14,614 | 20 | 20 | 14,614 | 19 | 19 | 20 |
| `ind-kn-fw2` | ODC-By v1.0 | true | 7,841 | 0 | 0 | 7,841 | 2 | 2 | 0 |
| `ind-kn-sangraha-s` | CC-BY-4.0 | true | 5,238 | 0 | 0 | 5,238 | 0 | 0 | 0 |
| `ind-kn-sangraha-v` | CC-BY-4.0 | true | 8,444 | 3 | 3 | 8,444 | 1 | 1 | 3 |
| `ind-ml-fw2` | ODC-By v1.0 | true | 19,161 | 0 | 0 | 19,161 | 0 | 0 | 0 |
| `ind-mr-fw2` | ODC-By v1.0 | true | 11,353 | 0 | 0 | 11,353 | 1 | 1 | 0 |
| `ind-mr-sangraha-v` | CC-BY-4.0 | true | 12,299 | 5 | 5 | 12,299 | 4 | 4 | 5 |
| `ind-or-fw2` | ODC-By v1.0 | true | 34,012 | 0 | 0 | 34,012 | 0 | 0 | 0 |
| `ind-sa-fw2` | ODC-By v1.0 | true | 5,721 | 12 | 12 | 5,721 | 12 | 12 | 12 |
| `ind-ta-fw2` | ODC-By v1.0 | true | 6,824 | 0 | 0 | 6,824 | 0 | 0 | 0 |
| `ind-ta-sangraha-s` | CC-BY-4.0 | true | 4,372 | 1 | 1 | 4,372 | 1 | 1 | 1 |
| `ind-ta-sangraha-v` | CC-BY-4.0 | true | 6,861 | 0 | 0 | 6,861 | 0 | 0 | 0 |
| `ind-te-fw2` | ODC-By v1.0 | true | 5,763 | 0 | 0 | 5,763 | 0 | 0 | 0 |
| `ind-te-sangraha-s` | CC-BY-4.0 | true | 4,463 | 0 | 0 | 4,463 | 0 | 0 | 0 |
| `ind-te-sangraha-v` | CC-BY-4.0 | true | 8,678 | 2 | 2 | 8,678 | 2 | 2 | 2 |
| **Total** | | | **755,884** | **1,231** | **1,231** | **1,414,996** | **1,345** | **1,345** | **1,345** |

Before and after are equal in every row of both inputs.

## 5. Comparison with the earlier results

| Earlier result | Matches? | Notes |
|---|---|---|
| **18 Nov licence-map check** (b02a19fc, `jobs/logs/2026-11-18-dedup-licence-check.txt`), same rerun files, `inputs ""` | **Yes, byte for byte** | All five output hashes and every console line match B. The 18 Nov check changed `default_licence_usable` from true to false; this one changes no value. |
| **TSAI's returned dedup job** (#255, `jobs/results/2026-11-14-dedup/`), same rerun files | **Totals match; files and some packs differ, as expected** | Both remove 1,345, with held-out removed 0 and H1 56 / H2 1,289. TSAI's run had the cleaned parts (`inputs: out/tokenizer_sample_v0_clean`), so rule 2 picked 21 clusters (`{0: 28, 2: 21, 3: 750, 4: 285}`). It also used the 12 Nov licence config (`licence_usable` empty, default `true`). Rule 2 changes which copy survives in a cross-pack group, not how many are removed, so 11 packs differ by 1 to 9 documents and the differences add to 0: `code-java` 4/3, `code-cpp` 6/5, `code-rust` 61/58, `code-python` 13/9, `cadj-commits` 895/904, `ind-hi-fw2` 1/0, `ind-hi-sangraha-v` 19/20, `ind-kn-fw2` 2/0, `ind-kn-sangraha-v` 1/3, `ind-mr-fw2` 1/0, `ind-mr-sangraha-v` 4/5 (B / TSAI). Reproducing TSAI's files exactly needs the cleaned sample v0 parts their job read (cleaner `22d818c7…`); the local `tokenizer_sample_v0_clean` copy lacks `train/ind-ta-sangraha-v`, so it was not used. |
| **#966** (licences in `pack_table.json`) | Kept | Every pack keeps `license` and `license_source`. B6 changes nothing there and adds only the test for NC, ND and unstated values. |

## 6. Tests

```
python -m pytest teams/01-data-a/dedup/tests/test_dedup.py teams/01-data-a/shards/tests/test_pack_table.py -q   ->  66 passed
python -m pytest teams/01-data-a/shards/tests/test_shard_provenance.py -q                                      ->  30 passed
python -m pytest teams/01-data-a/dedup teams/01-data-a/shards teams/01-data-a/pipeline -q                     ->  1,251 passed, 4 skipped
python -m pytest teams/01-data-a/jobs/2026-11-19-first-training/tests -q                                       ->  49 passed
```

Whole Team 1 suite, on this branch and on an earlier main, at #966 (`aaa711b9`, an ancestor of this branch's base `d3fb672b`) (`python -m pytest teams/01-data-a -q --ignore=teams/01-data-a/tools/harm_test.py --ignore=teams/01-data-a/tests/spec_v1/test_clean.py`): branch 8 failed, 5,008 passed, 5 skipped; main 8 failed, 5,002 passed, 5 skipped. The 8 failures are the same on both (`tests/audit/test_medicine_fineweb_checks.py` 2, `tests/audit/test_medicine_replacement_check.py` 1, `tests/spec_v1/test_run_clean.py` 3, `tests/spec_v1/test_tokenizer_sample_job.py` 2), so they are not from B6; the 6 extra passes are B6's new tests.

Rechecked on the latest TSAI main (`f200b1f2`, after #1005's dedup change), with this branch applied: no conflicts; `dedup.json` sha256 still `4ad067c0…` (matches the job pin); `pytest teams/01-data-a/dedup teams/01-data-a/shards teams/01-data-a/pipeline teams/01-data-a/jobs/2026-11-19-first-training/tests`: 1,345 passed, 4 skipped; and `dedup.py` on inputs A and B gives the same five output hashes as section 3. The two ignored files cannot be collected in a whole-folder run (`harm_test.py` is a command-line script; `test_clean.py` passes alone, 581 passed).

The corpus-v1 job's tests are listed because `build_inventory.py` refuses to run when `dedup.json`'s sha256 differs from `approved_inputs.json` (`dedup_policy.sha256`). With the first draft's `_comment` edit they gave 36 failed, 13 passed; with `dedup.json` as on main, 49 passed.

`test_unusable_licence_never_survives` and `test_shipped_config_lists_every_pack_licence` pass unchanged. The null-licence refusal (`test_a_null_licence_is_refused_like_a_null_lane`) is #966's test and still passes.

## 7. Checks the brief names

| Check | Result |
|---|---|
| pack_table refusal on null fields | `row()` still refuses a null `license`, `license_source` or `lane`; NC, ND and `unstated` are accepted (section 6) |
| provenance chain | `provenance.py` checks `licence_usable` and `default_licence_usable` in `dedup_summary.json`'s config (lines 136, 165, 174); neither value changed. `test_shard_provenance.py`: 30 passed |
| `verify_shards.py` | Not affected: no shard input or field changes |

## 8. Differences

- The plan expected a comment-only change to `dedup.json`. It was dropped (section 1), so `dedup.json` is unchanged. While it existed, `dedup_summary.json` did not carry `_comment`, so the summary differed only in `config.out` (and `seconds` in A).
- B ran without cleaned parts (rule 2 off), as the 18 Nov check did; TSAI's #255 ran with them. Section 5 gives the per-pack effect.
- A covers one train part and the held-out part of each pack (76 of the 86 parts), not the whole sample.
- scipy 1.16.3 instead of the pinned 1.15.3 (macOS only; dedup records it, nothing else depends on it).
- The run outputs stay in `out/b6/` and are not committed; only IDs, counts and hashes are here.

## 9. Open questions

1. **Generator exclusions** (text from closed OpenAI, Anthropic or Google models, Llama models, OpenRAIL-M output): do they still stand for pre-training? Lab rule 1 names only NC, ND and unstated; Team 10's note says to record the generator and its licence. One sign they may be relaxed: TSAI ruled on 29 Nov 2026 that `Salesforce/xlam-function-calling-60k`, partly written by DeepSeek-V2-Chat (DeepSeek Model License, with use restrictions), is allowed under the 28 Nov rule (`licence_table.md`, fc90ca04). That ruling is for post-training data and one dataset, so it does not settle pre-training. They are kept until TSAI says otherwise.
2. **Team 10 (owner of licence decisions):** please confirm that `licence_table.md`'s older NC, ND and unstated rows marked `excluded` will be re-reviewed, so new packs from them can get `true` here.
