# Privacy cleaner reliability and performance (PRD-1)

Evidence for `candidate_privacy.py`, the B2 candidate privacy path that protects code,
markup and login targets while the pinned prose privacy rule masks personal contact
details. The cleaner at the starting commit `d425d76f` is the **baseline**; the working
tree after the fix is **optimized**. Single-document and batch inputs are synthetic
(`privacy_stress_corpus.py`); the control digests hash real `week1-packs` rows and store
hashes only. Nothing here changes a production configuration or approves a source.

## What the benchmark measures

`bench_candidate_privacy.py` times `ExperimentalProfile.clean(doc)`: one document in,
`keep`/`fix`/`drop` and text out, in one process. It covers the candidate privacy path
only (NFC, blank check, URL credentials, span protection, the pinned prose or email rule,
restoration). It excludes Parquet I/O, manifests, batching, workers, hashing and dedup,
and the production cleaner's other 245 rules, which this work does not touch.
`privacy_job_check.py` is the job-level counterpart: it runs the real
`pipeline/clean_job.py` with the generated candidate cleaner.

## What changed

| Problem at baseline | Change |
|---|---|
| One private-use character per protected span; more than 65,534 spans raised `ValueError` and, in `clean_job`, aborted the whole part | Spans alternate between two unused private-use characters, so any number of spans is distinguishable |
| Restoration ran `str.count` and `str.replace` over the whole text once per span (about 74% of the time on a 256 KiB page) | One ordered pass: find each mask after the previous one, check the total mask count, join once |
| Marker search `chr(point) in text` scanned the text per span on non-ASCII text | The unused characters are chosen once per call |
| Overlap check compared every login span with every protected span | Bisect over the sorted, disjoint protected spans |
| Fenced-code detection copied the rest of the text per opener and re-searched after a known miss | Search from an offset; remember the shortest fence length that had no closer |
| `\(`, `\[`, `$$`, `\begin{..}`, `<pre>`/`<code>` with no closer scanned to the end per opener (100 KB took 6 s) | Matching stops at the last possible closer; the same matches are found |
| URL credential masking rebuilt the text per span; body slices were repeated per login span | One join; one slice |
| Any failure in one document raised and aborted the part | Every failure drops that document with a reason (below) |

### Quarantine and drop reasons

`clean_job` accepts only `keep`, `fix` or `drop`, so a document that cannot be cleaned
safely is **dropped**, its text withheld (`''`), and the reason recorded. Nothing passes
through uncleaned and nothing aborts. Reasons (`B2_DROPS.counts`, `B2_DROPS.entries`; ids,
sizes and reasons only, never text):

| Reason | Meaning |
|---|---|
| `blank-text` | The text is blank (policy) |
| `prose-rule-drop` | The pinned prose rule dropped the document (policy) |
| `protection-marker-mismatch` | A rule lost, duplicated or changed a protected span; restoring would be unsafe |
| `invalid-protection-spans` | Span detection produced overlapping or out-of-range spans |
| `no-unused-marker-characters` | The text uses every private-use character but one |
| `unexpected-<ExceptionType>` | Any other exception while cleaning that document |

Set `B2_DROP_LEDGER=<file>` to also append one JSON line per drop; that survives worker
processes. Configuration errors (an unknown mode) still raise.

## Results

Host: Python 3.12.15, 16 CPUs, `Linux-7.0.0-44-generic-x86_64-with-glibc2.43`. Each case ran in a
fresh subprocess (timeout 180 s); sizes up to 256 KiB keep the best of 3 runs.
`html_astral` is HTML holding one emoji. Peak RSS is in MiB, baseline -> optimized; an asterisk marks a
baseline that aborted early, so its memory is not comparable.

| Kind | MiB | Baseline | Optimized | Speed-up | Peak RSS |
|---|---:|---|---|---:|---|
| html | 0.015625 | 0.02 s (0.92 MiB/s) | 0.01 s (1.99 MiB/s) | 2.2x | 64 -> 65 |
| html | 0.0625 | 0.17 s (0.38 MiB/s) | 0.03 s (2.12 MiB/s) | 5.6x | 64 -> 65 |
| html | 0.25 | 2.21 s (0.11 MiB/s) | 0.12 s (2.01 MiB/s) | 17.8x | 64 -> 65 |
| html | 1 | aborts after 0.70 s | 0.49 s (2.04 MiB/s) | - | 79* -> 86 |
| html | 4 | aborts after 3.40 s | 1.95 s (2.05 MiB/s) | - | 123* -> 231 |
| markdown | 0.015625 | 0.02 s (0.90 MiB/s) | 0.01 s (1.94 MiB/s) | 2.2x | 64 -> 64 |
| markdown | 0.0625 | 0.26 s (0.24 MiB/s) | 0.03 s (2.07 MiB/s) | 8.5x | 64 -> 64 |
| markdown | 0.25 | 3.59 s (0.07 MiB/s) | 0.13 s (1.88 MiB/s) | 27.0x | 64 -> 64 |
| markdown | 1 | 49.71 s (0.02 MiB/s) | 0.54 s (1.86 MiB/s) | 92.4x | 86 -> 87 |
| markdown | 4 | aborts after 3.38 s | 2.25 s (1.78 MiB/s) | - | 133* -> 236 |
| shell | 0.015625 | 0.01 s (2.10 MiB/s) | 0.01 s (2.15 MiB/s) | 1.0x | 64 -> 64 |
| shell | 0.0625 | 0.05 s (1.15 MiB/s) | 0.03 s (2.24 MiB/s) | 2.0x | 64 -> 65 |
| shell | 0.25 | 0.58 s (0.43 MiB/s) | 0.11 s (2.27 MiB/s) | 5.2x | 65 -> 64 |
| shell | 1 | 8.23 s (0.12 MiB/s) | 0.44 s (2.27 MiB/s) | 18.7x | 70 -> 72 |
| shell | 4 | aborts after 1.43 s | 1.75 s (2.29 MiB/s) | - | 90* -> 153 |
| prose | 0.015625 | 0.00 s (3.24 MiB/s) | 0.00 s (3.30 MiB/s) | 1.0x | 64 -> 64 |
| prose | 0.0625 | 0.02 s (3.94 MiB/s) | 0.02 s (3.87 MiB/s) | 1.0x | 64 -> 64 |
| prose | 0.25 | 0.06 s (4.21 MiB/s) | 0.06 s (4.13 MiB/s) | 1.0x | 64 -> 64 |
| prose | 1 | 0.25 s (4.07 MiB/s) | 0.25 s (4.02 MiB/s) | 1.0x | 64 -> 64 |
| prose | 4 | 0.95 s (4.20 MiB/s) | 0.98 s (4.09 MiB/s) | 1.0x | 64 -> 64 |
| html_astral | 0.015625 | 0.02 s (0.94 MiB/s) | 0.01 s (1.71 MiB/s) | 1.8x | 64 -> 64 |
| html_astral | 0.0625 | 0.16 s (0.39 MiB/s) | 0.04 s (1.74 MiB/s) | 4.4x | 64 -> 65 |
| html_astral | 0.25 | 2.08 s (0.12 MiB/s) | 0.15 s (1.69 MiB/s) | 14.0x | 64 -> 65 |
| html_astral | 1 | aborts after 3.30 s | 0.60 s (1.66 MiB/s) | - | 79* -> 89 |
| html_astral | 4 | aborts after 24.79 s | 2.23 s (1.79 MiB/s) | - | 155* -> 243 |

Speed-up is shown only where the baseline finished. Where it aborted, its time is the
time to failure, and the optimized cleaner now produces a correct result.

Scaling exponent (seconds ~ bytes^k, finished cases only; 2.0 is quadratic):
baseline html 1.76, html_astral 1.74, markdown 1.91, prose 0.96, shell 1.69; optimized html 1.00, html_astral 1.00, markdown 1.02, prose 0.97, shell 0.99.

Mixed batch (120 documents, 8.9 MiB, skewed sizes, 3 oversized):
- baseline: 6.54 s, 18.3 docs/s, 1.37 MiB/s, p50 4.3 / p95 255 / p99 1058 / max 1432 ms, peak 90 MiB; outcomes {'exception:ValueError': 3, 'fix': 117}
- optimized: 4.91 s, 24.4 docs/s, 1.82 MiB/s, p50 3.5 / p95 44 / p99 827 / max 2334 ms, peak 159 MiB; outcomes {'fix': 120}

Same batch without the oversized documents (a like-for-like speed comparison):
- baseline: 3.03 s, 39.6 docs/s, 0.63 MiB/s, p50 4.1 / p95 151 / p99 468 / max 484 ms, peak 64 MiB
- optimized: 0.89 s, 134.4 docs/s, 2.14 MiB/s, p50 3.4 / p95 27 / p99 61 / max 84 ms, peak 64 MiB

Memory: like-for-like (1 MiB markdown, both finish) peak RSS is 86 -> 87 MiB.
Documents of about 4 MiB with hundreds of thousands of spans reach 150-250 MiB, because every span
holds a mask and its original text; time, not memory, was the constraint.

### Job level (`privacy_job_check.py`, real `clean_job`)

| | Exit | Result |
|---|---:|---|
| Baseline | 1 | `ERROR: cleaner error: train/b2-starcoderdata-other-languages-html/part-000000.parquet doc_id=mixed-0005-oversized type=ValueError` |
| Optimized | 0 | 37 of 37 documents out, all parts `cleaned`, 5.0 s |

### Original controls

- `controls-baseline.json`: 38 packs x 19,000 real rows x 9 configurations = 342 digests from the baseline.
  `privacy_control_digests.py verify` recomputes them: **0 of 342 changed** after the fix.
- `stress-equivalence-baseline.json`: 21 synthetic documents; asserted by the test suite.
- The existing dispatch controls (`tests/test_integration_proposal.py`: all 38 production packs through the real job
  with the candidate cleaner, `{'cleaned': 32, 'unsupported_passthrough': 6}`) still pass.
- A differential run of 5,500 random documents built from tricky fragments (unmatched openers, fences, math, tags,
  CRLF, emoji) found 0 differences in span detection or cleaned output between the baseline and the fix, and
  where the baseline raised the fix returns a reasoned drop. That script is not committed.

## Reproduce

Use the `era5` conda environment; run from `teams/01-data-a/onboarding`.

```bash
R=results/privacy-cleaner-performance
python bench_candidate_privacy.py --impl-rev d425d76f --label baseline --out $R/benchmark-baseline.json
python bench_candidate_privacy.py --label optimized --out $R/benchmark-optimized.json
python bench_candidate_privacy.py --compare $R/benchmark-baseline.json $R/benchmark-optimized.json

# Original controls: needs the local week1-packs folder (38 parquet files, 500 rows each)
python privacy_control_digests.py verify --packs-dir <week1-packs> --expected $R/controls-baseline.json   # exit 0 = unchanged

# Job level: run from a scratch folder, since clean_job writes under ./out/
python privacy_job_check.py --work out/job-check --out job-check-optimized.json

python -m pytest tests/test_privacy_stress.py
```

`--impl-rev` loads `candidate_privacy.py` from a git revision, so no copy of the old code is committed.
The job-level baseline was produced from a `git archive d425d76f` snapshot of the folders `clean_job` needs, run with the
same script. The 38 packs are the keys of `shards/pack_table.json`.

## Limits

- Timings come from one host and synthetic documents with a protected span every 20-30 bytes, which is denser
  than most real pages. The 19,000 real baseline rows contain documents up to 2.9 M characters and none failed.
- The pinned prose rule's own speed (about 4 MiB/s on plain prose) is unchanged and bounds the end-to-end rate.
- A document that is quarantined is lost to the corpus by design; reasons are counted so a rise is visible, but the
  job summary does not aggregate them yet. Use `B2_DROP_LEDGER` to collect them across workers.
- Editing `candidate_privacy.py` changes the generated experimental cleaner: its hash is now
  `41c23c2303aec0d1...` (was `7d46f0bb6a120658...`). Committed evidence under `results/` that pins the old hash
  documents the earlier build and was not regenerated. The default 26-pack proposal is unchanged
  (`2c6101bd7e071201...`).
