# Signing cost of the clean stage: measurements, fixes and a proposal (9 to 11 Dec 2026)

Team 1 evidence for #1582 (MinHash off for the v1.4 run of record). It reproduces #1582's cost, finds the cause of its
10 GB memory peak, and measures three fixes. The run of record is unchanged: `"minhash": false`.

Machine for every number below: one 16-CPU machine, 1 clean worker. Other machines give other times; the ratios are
the point.

**What can be reproduced from main.** Sections 1 and 2, and the memory fix (merged as #1802), use only code on main.
The compiled signer's kernel is in this folder (`sigkernel/`, `sig_kernel.py`, `kernel_signer.py`; section 3b, added
19 Dec), so its signing-path speed and its byte-identical files can be checked from main with `bench_signer_path.py`.
The fast code tokeniser is here too (`fast_code_tokens.py`, from `t01-signer-speed`), so `code_tokens_eval.py` (565 of
568 pairs on pooled candidates, and its tokenising times) runs from main. Still *fork only*: the clean-stage figures with the fast tokeniser
or the compiled signer (`bench_sign_cost.py --also-fast` / `--kernel`), because the clean job's workers import
`dedup/part_signature.py` and using either there is a pipeline change. No pipeline file uses anything in this folder;
the fast tokeniser changes the method, so using it anywhere needs decision 4 (section 5).

## 1. What signing cost (reproduces #1582)

`bench_sign_cost.py`: the real clean stage (`clean_job.py --claim`, the run of record's config, cleaner v1.5) on one raw
sample part, MinHash off and on, alternating, median CPU seconds.

| Part | Signing off | Signing on | Slowdown |
| --- | --- | --- | --- |
| en-nemotroncc-synth (118 MB, 147,754 documents) | 73 s | 164 s | 2.2x |
| en-dclm (112 MB, 46,245 documents) | 77 s | 174 s | 2.3x |
| ind-hi-indiccorp (23 MB, 110,836 documents) | 28 s | 57 s | 2.1x |
| code-js-ts (77 MB, 89,960 documents) | 43 s | 344 s | 8.0x |
| code-python (74 MB, 55,143 documents) | 42 s | 518 s | 12.4x |

Where signing time goes (the same script, each piece of `PartSigner.add` timed):

- **Code:** Pygments lexing is about three quarters of it.
- **Prose:** the 128-hash MinHash is about a third; the H1 key normalisation (25 to 34%) and the word 5-gram hashing
  (22 to 28%) take most of the rest.

Code is about 42% of the first 1T's lane shares (#1406), so code sets the real cost.

**Memory** (`mem_sign.py`: each measurement in its own fresh process, peak RSS): with signing off the clean stage stays
flat at 0.2 to 0.3 GB per part, as #1582 found. With signing on it grew by 4.5 to 7.4 KB per document, against the
1 KB the design assumed. At about 5 KB per document, #1582's 10 GB is about 2 million documents in one part.

## 2. Why it was missed

Signing was built into the clean stage (R2, #1298), so the dedup channel's per-part cost landed on every streaming
worker. R2's outputs were correct; what was missing was a measurement where it runs.

1. R2b's memory, disk and time were sized and checked; signing was never compared with the clean stage it joined.
2. Batch reasoning carried into the stream: in a batch job signing divides by the workers; in the stream every worker
   pays it.
3. Memory per document was not tested at production part size: sample parts held about 16,000 to 150,000 documents,
   and the signer kept a NumPy array and Python objects per document, then copied the signatures at write time.
4. Correctness was gated (byte-identical drop lists, recall); a time or memory budget per worker was not.
5. Pygments was known to be the slowest step, but code's 42% share was never set beside it.

## 3. Fixes (Team 1 fork)

### Memory: signatures spooled to disk (merged to main as #1802)

The signer writes word and code signatures to disk in blocks of 8,192 documents and keeps other per-document values in
typed arrays. Every file is byte-identical to main's (a test against the earlier write path; prose, code, short and
empty parts, one block and many), so signatures and drop lists cannot change.

| Part | Signing off | Signing on, before | Signing on, after |
| --- | --- | --- | --- |
| en-nemotroncc-synth | 262 MB | 935 MB | 380 MB |
| en-dclm | 255 MB | 498 MB | 394 MB |
| code-js-ts | 236 MB | 844 MB | 384 MB |
| ind-hi-indiccorp | 185 MB | 671 MB | 268 MB |

What remains is mostly fixed per part. On 200,000 made-up documents: 936 MB before, 114 MB after (about 4.6 KB to
0.3 KB per extra document); at 2 million documents in one part, an estimated 0.7 GB against 9.4 GB.

### Code: a fast tokeniser for signing (`fast_code_tokens.py` in this folder; clean-stage figures *fork only*: branch `t01-signer-speed`)

`fast_code_tokens.py` follows each Pygments lexer's rules (comments, docstrings, Rust doc comments, how each language
cuts strings) with one compiled regular expression per language. It changes the code 5-grams, so it is a method
change. `code_tokens_eval.py` compared it with Pygments on the cleaned sample's six code packs. The pairs are pooled:
every candidate pair that either tokeniser's LSH 32 x 4 proposed is scored by both rules (the code duplicate rule,
Jaccard at least 0.85 and at least 20 lines). So the table compares the two rules on the same candidates; it is not
two independent dedup runs. `code_tokens_eval.py` now also reports `independent_pairs`, each tokeniser's own LSH
candidates and rule, as a run with only that tokeniser would find them (rerun on the same sample, 21 Dec):

| Pack | Documents | Speed-up | Pairs (pooled): Pygments / fast / both | Pairs (independent): Pygments / fast / both |
| --- | --- | --- | --- | --- |
| code-rust | 58,200 | 4.4x | 530 / 530 / 530 | 530 / 530 / 530 |
| code-python | 72,604 | 6.3x | 24 / 23 / 23 | 24 / 23 / 23 |
| code-go | 76,955 | 3.9x | 6 / 6 / 6 | 6 / 6 / 6 |
| code-cpp | 54,587 | 6.7x | 5 / 4 / 4 | 5 / 4 / 4 |
| code-java | 84,678 | 4.3x | 3 / 3 / 2 | 3 / 3 / 2 |
| code-js-ts | 116,061 | 4.9x | 0 / 0 / 0 | 0 / 0 / 0 |
| All | 463,085 | 5.1x | 568 / 566 / 565 | 568 / 566 / 565 |

On the pooled candidates, 565 of Pygments' 568 pairs (99.5%), 1 extra. Run independently, each tokeniser finds the same pairs as on the
pooled candidates in every pack (565 found by both; 3 only by Pygments, 1 only by the fast tokeniser), so the pooled LSH
added no pair that a tokeniser's own LSH missed; three of the four disagreements sit at the threshold (Pygments 0.854 to
0.861, fast 0.831 to 0.842). A threshold of 0.84 would add 85 extra pairs, so the rule stays at 0.85. 36 documents count
lines differently for the 20-line rule.

*Fork only:* with `"minhash": {"code_tokens": "fast"}` (a `part_signature.py` setting on the fork; the default is unchanged and the value is recorded, so `global_dedup.py`
refuses parts signed both ways), the clean stage with signing on:

| Part | Signing off | Signing on, Pygments | Signing on, fast tokeniser |
| --- | --- | --- | --- |
| code-js-ts | 42.8 s | 344 s (8.0x) | 166.5 s (3.9x) |
| code-python | 41.9 s | 518 s (12.4x) | 191 s (4.6x) |

Signing's extra time on code falls by 59 to 69%.

### Hashing in Rust: a compiled signer (clean-stage figures *fork only*: branch `t01-signer-compiled`; the kernel itself is on main, section 3b)

`dedup/sigkernel` is a small Rust program (standard library only) that does the word and code 5-gram hashing and the
128-hash MinHash; the signer sends it documents in batches of 512 when `DEDUP_SIGKERNEL` names the built binary. Its
output is byte-identical to the Python path (tests on 3,000 documents and on every signer file, with each tokeniser),
so it is not a method change. The H1 key, the number digest and code tokenising stay in Python.

Clean stage with signing on, same raw parts, 11 Dec, `bench_sign_cost.py --kernel` (and `--also-fast` for code),
2 runs each. For code the table gives the lower run per mode: two Pygments-mode runs were slowed 2 to 3 times, in CPU
as well as wall time, while the machine was idle. Prose is the median; its two runs agree within 5%.

| Part | Signing off | Python signer | Python, fast tokeniser | Compiled | Compiled, fast tokeniser |
| --- | --- | --- | --- | --- | --- |
| en-dclm | 106.1 s | 238.8 s (2.3x) | | **168.8 s (1.6x)** | |
| code-js-ts | 42.8 s | 324.3 s (7.6x) | 166.7 s (3.9x) | 285.4 s (6.7x) | **128.8 s (3.0x)** |
| code-python | 39.6 s | 430.2 s (10.9x) | 161.8 s (4.1x) | 379.6 s (9.6x) | **129.1 s (3.3x)** |

- **Prose:** signing's extra time halves (133 to 63 s); the hashing was 60% of prose signing. What remains is the H1
  key (27%) and the number digest (12%), both Python.
- **Code:** from Pygments to the fast tokeniser with the compiled signer, signing's extra time falls from 282 to 86 s
  (code-js-ts) and from 391 to 90 s (code-python). The compiled signer alone saves 33 to 51 s a part: with Pygments the
  hashing was 12 to 17% of signing and Pygments 72 to 81%.
- The machine ran slower overall on the morning of the prose run (signing off 106 s against 77 s on 9 Dec), so compare
  ratios across days, not seconds.

## 4. Proposal: dedup as its own channel

Run signing beside the stream, not inside its clean stage: the stream runs at full speed, and signing costs machines,
not calendar time. The drop list reaches Team 6's loader as today (#1322); no shard is rewritten.

| Source of text for the side channel | Extra storage | Change to the stream | Proof needed first |
| --- | --- | --- | --- |
| Decode the committed shards through the byte table | None | None | Signatures from decoded text equal those from cleaned text on the sample |
| Keep the cleaned parts and sign them later (`part_signature.py --inputs`) | About the cleaned text | Upload cleaned parts | None beyond today's tests |
| H1 only in the stream, near copies on the side | Small | A key hash per document | Measured today: about 1.3x on prose, 1.6x on code |

With the fast tokeniser and the compiled signer a code part still takes about 3 times the CPU of cleaning it, and
prose about 1.6 times, so keeping pace with the stream needs roughly that many times the cores the stream spends
cleaning, or the drop list comes later. No per-document speed-up brings the clean stage back to 1 times; that is the
case for a separate channel. Moving the fast tokeniser into Rust would take code to about 1.8 to 1.9 times (an
estimate); the H1 key and number digest in Python set a floor near 1.6 to 1.7 times.

## 5. Decisions asked

1. Does dedup return for a later run or corpus? (v1.4 keeps MinHash off.)
2. When does training need the drop list? The loader's `config_sha256` includes the drop list's SHA256, so a run started
   without one cannot take one mid-run: training waits, or the list applies from a later stage or mixture change.
3. Where does a side channel read text: decoded shards, kept cleaned parts, or H1 in the stream?
4. Is the fast code tokeniser acceptable (565 of 568 pairs, pooled and independent, 1 extra, 59 to 69% less signing time on code)?

### 3b. The compiled signer from main (19 Dec)

The kernel of the fork's `t01-signer-compiled` is here unchanged (`sigkernel/src/main.rs`, standard library only;
`sig_kernel.py`, its Python side). `kernel_signer.py` puts it under main's `PartSigner` (with #1802's spooling) as a
subclass, `KernelPartSigner`: the word and code 5-gram hashing and MinHash go to the kernel in batches of 512
documents; the H1 key, its sha256, the number digest and Pygments stay in Python. It is evidence only: no pipeline file
imports it, and the fast code tokeniser is not included (it changes the method).

- `test_kernel_signer.py`: the kernel's 5-gram hashes and signatures equal `jaccard_matrix.shingles` / `gram_hashes`
  and `minhash_overlap.signature` (1,500 word keys and 1,500 token lists), the code tokens equal `code_shingles`
  before hashing on every code lexer, and `KernelPartSigner` writes the same files, by sha256, as main's `PartSigner`
  (prose, code, math, an empty part, many batches); and `bench_signer_path.py` refuses a mode whose backend is not
  its own. 29 tests; the kernel's need `cargo`.
- `bench_signer_path.py`: CPU of `PartSigner.add` + `write` on a cleaned part, each mode in a fresh process: main's
  Python signer, `KernelPartSigner`, and optionally a kernel that replaces `minhash_overlap.signature()` alone through
  `MINHASH_NATIVE_LIB` / `MINHASH_NATIVE_SHA256` (#2322), on a checkout that has it. The kernel's own process CPU is
  counted. It reports a speed-up only when every mode wrote its reference's files: the Python signer's, or
  `python_fast`'s for the fast-tokeniser modes (`same_files_as_reference`, `files_checked_against` in `results.json`).
  Before timing, each run names
  the backend it really uses and stops if it is not the mode's own: `native` needs `minhash_overlap._native()` (#2322's
  hook) to return a loaded kernel whose library has the sha256 given, so on a checkout without that hook it stops
  instead of timing the Python signer; the other modes need no native kernel active. `results.json` records each
  mode's backend, its code tokeniser and the sha256 of the binary it ran.

This is the quantity #2322 measured (the per-document signing path, 1.24x there), so the two can be compared on the
same parts. Results, 19 Dec, one 16-CPU machine (WSL), the cleaned parts of section 1's raw parts (`clean_off`): CPU
seconds of `add` over every document plus `write` (and the kernel's own process), median of 3 runs per mode, each run in
a fresh process; every run of every mode wrote the Python signer's files (same sha256):

| Part | Python signer | Compiled signer (this folder) | MinHash-only kernel (#2322) |
| --- | --- | --- | --- |
| en-dclm (45,379 documents, 250 MB text) | 115.5 s | **58.1 s (1.99x)** | 84.0 s (1.37x) |
| code-js-ts (85,596 documents, 232 MB text) | 360.8 s | **300.1 s (1.20x)** | 327.3 s (1.10x) |

- **Prose:** the compiled signer halves the signing path (section 3's 2.1x, measured inside the clean stage), because it
  compiles the 5-gram hashing as well as MinHash. A MinHash-only kernel gives 1.37x here (#2322 measured 1.24x on
  made-up text).
- **Code:** Pygments sets the cost, so both gain little; the compiled signer saves 61 s on this part (section 3: 33 to
  51 s). The fast tokeniser is what moves code (section 3), and it is not used here.
- en-dclm's runs wrote their temporary files to a RAM-backed temporary folder, code-js-ts's to disk (`TMPDIR`); this touches only
  `write`, a few seconds of each run, in every mode alike.

Code with the fast tokeniser as well (`bench_signer_path.py --fast`): `python_fast` is main's `PartSigner` with
`code_shingles_fast`, `sigkernel_fast` is `KernelPartSigner` with `code_tokens_fast`. The fast tokeniser changes the code
5-grams (section 3), so these two are checked against each other, not against main's files:

| Part | Python signer (Pygments) | Python, fast tokeniser | Compiled signer, fast tokeniser |
| --- | --- | --- | --- |
| code-js-ts (85,596 documents, 232 MB text) | 300.5 s | 128.5 s (2.34x) | **82.0 s (3.66x**; 1.57x over the fast tokeniser alone) |

- Same machine, 19 Dec, median of 3; each fast mode wrote `python_fast`'s files in every run. The Python (Pygments)
  baseline varied between runs (360.8 s in the run above, 300.5 s here), so each table's ratios use its own run's
  baseline.
- On code the fast tokeniser is the larger step (2.34x); the compiled signer then adds 1.57x, more than with Pygments
  (1.20x), because hashing is a larger share once Pygments is gone. #1803's clean-stage figures point the same way
  (code-js-ts signing's extra time 282 s with Pygments, 86 s with both; fork only).

Not done: 14 tests in the dedup and provenance suites fail on main (streamed-run and caps-table helpers changed by later
PRs; the same with and without these fixes) and need repair before dedup can return; the compiled signer is measured
on one prose part and two code parts only.

## Files

| File | What it does |
| --- | --- |
| `bench_sign_cost.py` | Clean stage off / on (and `--also-fast`; `--kernel` needs a sigkernel built from the `t01-signer-compiled` branch), median CPU (with 2 repeats, the mean: read the per-run lines), per-piece signing breakdown; its memory columns are not valid (a child inherits the parent's peak on Linux), use `mem_sign.py` |
| `mem_sign.py` | Peak memory of the clean stage off and on, and of the signer alone against a read-only baseline, each in a fresh process |
| `sigkernel/`, `sig_kernel.py` | The compiled signer's kernel (Rust, standard library only) and its Python side: 5-gram hashing and MinHash, byte for byte |
| `kernel_signer.py` | `KernelPartSigner`: main's `PartSigner` with the hashing and MinHash in sigkernel (evidence only) |
| `test_kernel_signer.py` | The kernel and `KernelPartSigner` give main's hashes, signatures and files exactly |
| `bench_signer_path.py` | Signing path (`add` + `write`) CPU per mode on a cleaned part, each mode in a fresh process; checks the files match; `--fast` adds the fast tokeniser's modes |
| `fast_code_tokens.py`, `test_fast_code_tokens.py` | The fast code tokeniser (evidence; a method change, used by no stage) and its 36 tests against `code_shingles` |
| `code_tokens_eval.py` | Pygments against `fast_code_tokens.py` on a cleaned sample's code packs (runs from main) |

Run each from the repository root on Linux or WSL; outputs go under `out/` (counts and timings only, no document text):

    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/bench_sign_cost.py <raw part.parquet> ... --repeats 3
    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/mem_sign.py <raw part.parquet> ...
    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/code_tokens_eval.py --docs <cleaned sample>/train
    (cd teams/01-data-a/jobs/logs/2026-12-10-signing-cost/sigkernel && cargo build --release --offline)
    python3 -B -m pytest teams/01-data-a/jobs/logs/2026-12-10-signing-cost/test_kernel_signer.py -q
    python3 -B -m pytest teams/01-data-a/jobs/logs/2026-12-10-signing-cost/test_fast_code_tokens.py -q
    python teams/01-data-a/jobs/logs/2026-12-10-signing-cost/bench_signer_path.py <cleaned part.parquet> --pack en-dclm \
        --sigkernel teams/01-data-a/jobs/logs/2026-12-10-signing-cost/sigkernel/target/release/sigkernel --repeats 3
