# F1 ligature-email follow-up to #948

`patilvijay23` and `sourav-dhar`, Data A. Candidate change; not adopted for corpus-v1.

## Change

The accepted cleaner misses an e-mail address in math-megamath document
`24eb58a1f92356ad`: U+FB01 occurs inside the local part. The old ASCII-only
pattern relied on DA-A5-002 folding it first. #948 deferred that fold to comply
with the NFC-only rule and accepted this miss as a separate follow-up.

The shared F1 now recognises Latin ligatures U+FB00 to U+FB06 in the local part
and domain. Only matched mailbox keys are expanded for the existing role/domain
exemptions. The matcher replaces original spans, preserving source characters
outside those spans. No whole-text normalization, fullwidth expansion, phone
pattern change, pack-scope change or English F1 change is included. Code still
requires a tree-sitter comment or string. Also outside this change: the mailing-list "name at host" form with a
ligature stays unmasked (the old math fold used to catch it), and organisation words are read unfolded, so
`O<ffi>ce:` followed by local part `jor<fi>dan`, `@`, and domain `mail.io` (ligatures U+FB03 and U+FB01) is masked where the folded reference keeps it (over-masking, as the approved cleaner already does
for ASCII addresses).

- Baseline cleaner SHA-256:
  `b9e78f73ec5b4a892d978e7bfc1759fa05e9386054a626e5645e6dce49b58d10`.
- Candidate cleaner SHA-256 (with the top-level-domain fix of 2 Dec):
  `82f31e3c15f0bd96b708b1555fbaa9a3b8447c000582cf109c116128436aadd8`; the first version of this candidate was
  `cfa71ff3962f506eb484ca230a49c2d0904fb1ebaa3ecd025b60522209b770a4`.
- The frozen sheet and production/job pins are unchanged. Adoption requires a
  separate reviewed decision; do not restart the active job for this candidate.

## Reproduce

From the repository root, using Python 3.13.18 and the pinned cleaner requirements
in `teams/01-data-a/spec_v1/requirements.txt`. The integration tests also use the
job's pinned NumPy 2.4.3, pandas 2.3.3, SciPy 1.15.3, tokenizers 0.23.3 and
PyTorch 2.13.0 (the CPU wheel was used here).
`PACKS` is the directory of the original 38 500-document pack files; `SAMPLE`
contains tokenizer-sample parts and its `sample_manifest.json`.

```sh
git show 0f97471d:teams/01-data-a/spec_v1_1/clean.py > /tmp/f1_baseline.py
python3 teams/01-data-a/spec_v1_1/build/build_clean.py --out /tmp/f1_rebuilt.py
cmp teams/01-data-a/spec_v1_1/clean.py /tmp/f1_rebuilt.py
python3 -m pytest teams/01-data-a/spec_v1_1/tests -q -p no:cacheprovider
python3 -m pytest teams/01-data-a/pipeline/tests/test_clean_job.py teams/01-data-a/jobs/2026-11-19-first-training/tests -q -p no:cacheprovider
python3 teams/01-data-a/tools/validate_f1_ligatures.py \
  --baseline /tmp/f1_baseline.py \
  --candidate teams/01-data-a/spec_v1_1/clean.py \
  --packs "$PACKS" \
  --gold teams/01-data-a/gold teams/02-data-b/gold \
  --sample-root "$SAMPLE" --out /tmp/f1_ligatures_validation.json
```

The validation script writes IDs, counts and hashes only. It compares both
cleaners on all supplied pack-sample documents and their gold IDs, then on a
stable approximately 1% selection (`sha256(doc_id) mod 100 == 0`) of the local
tokenizer sample, with the reported regression ID included explicitly. It
records mismatches against the sample manifest rather than treating changed
local files as canonical sample-v0. It also records candidate idempotence
findings; these alone do not establish which were present in the baseline.

## Validation results

`validation.json` is the run of the first version of the candidate (`cfa71ff3...`); `full_sample.json` and `timing.json`
are the runs of 2 Dec on the candidate above.

- Rebuild: byte-identical to the candidate file and its SHA-256 above.
- Cleaner suite: **2,066 passed, 26 subtests passed** ([log](cleaner_tests.txt)). This includes 105 new
  regression cases (42 of the first version, 58 for the top-level domain, 5 for the fold table).
- Cleaner-job and production-job tests: **149 passed** ([log](downstream_tests.txt)). The synthetic shard check uses the pinned G6
  baseline tokenizer in test mode; this is not a production p1536 run.
- All **19,000 documents in the 38 original samples**: identical old/new full
  cleaner outcomes. All **4,768 gold documents in 33 testable packs** retain
  identical outcomes; the shared F1 changes or drops zero gold documents.
- Raw full-cleaner gold statuses remain **29 PASS, 4 FAIL, 5 NOT_TESTABLE**.
  Existing failures: en-nemotroncc (2 changed), ind-te-sangraha-v (2 changed),
  math-finemath (1 changed, 1 dropped), sci-finepdfs (4 changed, 1 dropped).
  No gold IDs were removed and no existing failures are waived.
- The local tokenizer-sample snapshot has **86 parts / 1,311,680 rows**.
  The deterministic selection plus explicit regression check tested **13,062
  documents**. Only `24eb58a1f92356ad` changes: keep → fix, one additional
  `<EMAIL>` tag. None of the selected kept outputs changes on a second pass.
- **Snapshot limitation (first version; replaced by point 3 below, which runs on the canonical parts):** six local files differ from `sample_manifest.json`:
  train and heldout parts for cadj-commits, cadj-notebooks and cadj-stackexchange.
  All 86 part paths are present. Thus this is a local-snapshot comparison,
  not an authenticated rerun over every original tokenizer-sample document.
  Input hashes, missing-part checks, changed IDs and gold outcomes are in
  [validation.json](validation.json). Total comparison time: 168.427 seconds,
  including both cleaners, hashing and file reads; not a throughput benchmark.

## Re-check of 2 Dec 2026 (TSAI's five open points)

Baseline `b9e78f73...` is the approved cleaner (`git show 0f97471d:teams/01-data-a/spec_v1_1/clean.py`), previous is the
candidate before the top-level-domain fix (`git show 38215ec0:...`, sha256 `cfa71ff3...`), candidate is the file in this
branch (sha256 `82f31e3c15f0bd96b708b1555fbaa9a3b8447c000582cf109c116128436aadd8`). Fake data only in the tests; the
JSON files hold document IDs, counts, hashes and seconds, never text or an address.

### Point 1: a ligature as the top-level domain

`name@helsinki.` plus U+FB01 was missed: the pattern wanted two or more letters after the last dot, and a ligature is one
character. Both patterns (`_F1_EMAIL`, `_F1P_EMAIL`) now end in `\.(?:[A-Za-z<U+FB00-FB06>]{2,}|[<U+FB00-FB06>])`. 58 new tests
(all 7 ligatures as the TLD on 5 packs, a ligature label plus a ligature TLD, code comments and strings, role and example
domains stay exempt, an adjacent Indic phone stays unexempted, and 5 strings that must not match); 44 of them fail on the previous `clean.py`.

### Point 2: cadj-commits, every canonical document

`tools/f1_ligature_full_sample.py` on `train/cadj-commits` (74,753 documents, sha256 `d2d2b3bf...`) and
`heldout/cadj-commits` (826, `d3485629...`), both equal to the sample manifest (75,579 documents).

| | train | heldout | both |
|---|---:|---:|---:|
| documents where the three cleaners differ | 0 | 0 | 0 |
| documents changed by the baseline (e-mail only path) | 4,529 | 61 | 4,590 |
| `<EMAIL>` tags the baseline adds | 7,954 | 109 | 8,063 |
| the same for the candidate | 4,529 / 7,954 | 61 / 109 | 4,590 / 8,063 |
| documents that hold a U+FB00 to U+FB06 character | 0 | 0 | 0 |

The train row reproduces #88's check of this path (4,529 changed, 7,954 addresses). The canonical cadj-commits text holds
no ligature at all, so the candidate cannot differ from the baseline here, and does not. To still compare the rule
against a reference on real addresses, the tool re-spells the real addresses of each document in memory (never written)
and requires `fold(candidate output) == baseline output on the original`, where the fold is a test-only table:

- **A, ligatures inside the address** (every ff, ffi, ffl, fi, fl, st written as one ligature): 5,031 documents hold an
  address-like string (4,965 train, 66 heldout); 780 of them change under the re-spelling; candidate equal in 5,031 of
  5,031, 0 differ. The previous cleaner differs on 14 (addresses whose top-level domain becomes one character).
- **B, the top-level domain written as U+FB01** against the baseline on the same address with `.fi`: candidate equal in
  5,031 of 5,031, 0 differ. The previous cleaner differs on 4,762 (the other 269 documents hold only exempt addresses).

### Point 3: every document of tokenizer sample v0, both cleaners

All 86 parts, 1,444,766 documents, each part found by its sha256 in `tokenizer_sample_v0_manifest.json` (manifest sha256
`7fd647c8...`): `parts_missing` and `files_not_in_manifest` are empty and every row count equals the manifest (so, unlike
the local snapshot in the first version of this PR, nothing differs from the canonical sample). The full `clean()` of the
baseline, the previous and the candidate on every document: **2 documents differ**, both `keep` to `fix`, one `<EMAIL>`
tag added each, 0 drop decisions changed, 0 errors, 0 candidate idempotence failures (checked on the changed documents only):

| part | doc_id | address |
|---|---|---|
| train/math-megamath | `24eb58a1f92356ad` | ligature in the local part (the reported document) |
| train/sci-finepdfs | `5dd37a7b373fd211` | ligature in a domain label |

The second one is a change no earlier cleaner made and that the 1% selection (`sha256(doc_id) mod 100`) of the first
version did not reach: the only way to see it was the full run, as TSAI's re-check says. The previous candidate and this
one give identical results on all 1,444,766 documents, so the top-level-domain fix changes nothing on the canonical
sample; it is a guard for text that has such an address. Reference check on the 764 documents that hold a ligature
(including 0 in cadj-commits): `fold(candidate f1 output) == baseline f1 output on the folded text` holds for 764 of 764. Those 764 include 170 documents on packs where the shared F1 never runs (en 139, cadj-notebooks and
cadj-stackexchange 31); the 594 that exercise it are math 368, sci 216 and code 10. No Indic document holds a ligature, so
the Indic path is covered by the unit tests only.
The run took 298.5 s with 10 worker processes (`full_sample.json`). Not run: #948's whole-pipeline 1% rerun
(`slice_sample.py`, seed 20261128), because no pin moves; and no end-to-end cleaning, dedup, F2 or sharding run is claimed.
The harm run on the 38 sample packs (`run_current_harm.py`) gives 29 PASS, 4 FAIL, 5 NOT_TESTABLE with a `summary.csv`
byte-identical to `harm_2026_11_23`.

```sh
B=<scratch>/f1_baseline.py; P=<scratch>/f1_previous.py
git show 0f97471d:teams/01-data-a/spec_v1_1/clean.py > $B; git show 38215ec0:teams/01-data-a/spec_v1_1/clean.py > $P
python3 -I teams/01-data-a/tools/f1_ligature_full_sample.py --baseline $B --previous $P \
  --candidate teams/01-data-a/spec_v1_1/clean.py \
  --manifest teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json \
  --parts-root <folder with the 86 sample parts> --inject-packs cadj-commits --workers 10 \
  --out teams/01-data-a/spec_v1_1/results/cleaner/f1_ligature_followup/full_sample.json
# cadj-commits only: add  --packs cadj-commits  (about 4 s)
```

### Point 4: speed (TSAI's rule, General: "batched, no Python loops; wall time; exact command + last output lines in the PR")

`tools/time_f1_ligature_cleaners.py`: one process (so one core), the same 19,000 documents of the 38 sample packs for the
three cleaners, the first cleaner rotating every round, 5 rounds, reading not timed, 0 errors; all 19,000 results are
identical across the three (`results_different_from_baseline` is 0 and 0). Apple M6 Mac (arm64), Python 3.13.18, no
other job of ours running; `timing.json` holds every run.

| `clean()`, 19,000 documents | baseline `b9e78f73`: median (best) | previous `cfa71ff3` | candidate `82f31e3c` |
|---|---:|---:|---:|
| seconds | 13.64 (13.57) | 13.69 (12.46) | 13.63 (12.39) |
| documents per second per core, median | 1,393 | 1,388 | 1,394 |
| candidate over baseline, median | 1.000 | 1.004 | 0.999 |
| shared F1 alone, `f1()` on the 16,000 documents of packs that run it: median (best) | 2.21 s (2.17) | 2.22 s (2.18) | 2.25 s (2.19) |
| candidate over baseline, median | 1.000 | 1.007 | 1.021 |

The runs of one cleaner differ by up to 15% from each other (the candidate's five `clean()` runs are 12.39 to 13.71 s), so
the "best" column is noise; the medians say the same thing: no measurable change in `clean()`, and the F1 function alone
about 2 to 3% slower by median (under 1% by best), within the spread of its own runs (2.19 to 2.36 s); not visible in
`clean()`. The added work is `str.translate` on the matched
local part and domain of each address F1 finds, and a second alternative at the end of two patterns.

Static grep of the lines this PR adds to `build/f1_rule.py` (and the same lines in `clean.py`) for `for`, `while`,
`.tolist(`, `.item(`, `.cpu(`, `.numpy(`, `torch`, `cuda`, `.apply(`, `iterrows`, `itertuples`:

```sh
git diff 0f97471d HEAD -- teams/01-data-a/spec_v1_1/build/f1_rule.py | grep '^+' | grep -v '^+++' | grep -n -E '\bfor\b|\bwhile\b|\.tolist\(|\.item\(|\.cpu\(|\.numpy\(|torch|cuda|\.apply\(|iterrows|itertuples'
```

4 hits (the same 4 in `clean.py`): three are the word "for" in comments; the fourth is the existing generator inside
`any(...)` in `_F1I_org_near` (`for m in _F1P_EMAIL_CONTEXT.finditer(left + " " + right)`), changed only in the name of the
pattern it iterates (the old pattern, kept so an address cannot make a phone exempt). It runs over the e-mail matches of
two short context slices, as before. **No Python loops added: yes.** No GPU code, so no host-device sync to check; rule 6
(gradient coverage) does not apply. The three tools of this PR loop over documents because `clean()` takes one document at
a time, as the clean job does; none of them runs in the pipeline.

```sh
python3 -I teams/01-data-a/tools/time_f1_ligature_cleaners.py --cleaner baseline=$B --cleaner previous=$P \
  --cleaner candidate=teams/01-data-a/spec_v1_1/clean.py --packs <folder of the 38 500-document packs> --rounds 5 \
  --out teams/01-data-a/spec_v1_1/results/cleaner/f1_ligature_followup/timing.json
```

The last two lines the tool prints (best and median seconds per cleaner; the same numbers are in `timing.json`):

```text
clean {'baseline': (13.574, 13.639), 'previous': (12.464, 13.69), 'candidate': (12.394, 13.631)}
shared_f1 {'baseline': (2.171, 2.206), 'previous': (2.181, 2.221), 'candidate': (2.191, 2.252)}
```

This is a cleaner comparison, not a new end-to-end cleaning/dedup/F2/sharding
run or production validation. The five packs without gold remain NOT_TESTABLE.
Review and an explicit adoption/pin decision remain before production use (the canonical-sample run is point 3).
