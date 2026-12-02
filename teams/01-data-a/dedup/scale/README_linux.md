# MinHash at full supply: rerunning the memory measurements on Linux

[`minhash_full_supply_v1.md`](../../pipeline/minhash_full_supply_v1.md) measured MinHash overlap's memory on macOS.
Its pair counts, recall and exactness checks do not depend on the operating system. Its memory figures do:
- macOS compresses memory and counts compressed pages in a process's footprint. Linux does not compress by default.
- On macOS the workers start fresh (spawn). On Linux they are forked, and they share the main process's pages until
  they write to them.
- Linux reports a process's own memory (`RssAnon`) and its file-backed pages (`RssFile`) separately. macOS does not.

This rerun repeats E0 (the whole overlap run, sampled every 0.5 s) and E1/E3 (key ranges and spill to disk) on Linux,
on the same input, with the same configs.

**What it does not answer:** whether corpus-v1's 6.7 GiB rise in the rules stage is owned memory or file pages. That
needs corpus-v1's 242K code candidates; this input reaches 28K. It needs a run on corpus-v1's cleaned documents, which
are only on the job host.

## 1. Machine

- Linux on x86_64 or arm64, CPU only.
- At least 8 cores (the configs use 8 workers), 16 GiB of RAM, and about 12 GB of free disk.
- No other heavy work while the runs go, and no swapping.
- Python 3.12, as in the macOS runs (3.12.10). Python 3.12 and 3.13 fork the workers on Linux. Python 3.14 uses
  `forkserver` instead, which changes the workers' memory. If only 3.14 is available, use it and note it.

## 2. Code

From an empty folder:

```bash
git clone https://github.com/theschoolofai/era-v5-lab.git
cd era-v5-lab
git fetch origin pull/1143/head:g1-d2-minhash-full-supply
git switch g1-d2-minhash-full-supply
```

Every later command runs from this folder, the repository root.

## 3. Folders and environment

`DATA` is the cleaned input folder (section 4). `LOG` collects everything that is returned.

```bash
DATA=/path/to/tokenizer_sample_v0_clean
LOG=teams/01-data-a/jobs/logs/$(date +%F)-minhash-full-supply-linux
mkdir -p "$LOG"
python3.12 -m venv .venv
. .venv/bin/activate
pip install -r teams/01-data-a/dedup/requirements_overlap.txt psutil pytest
pip freeze > "$LOG/pip_freeze.txt"
```

Record the machine:

```bash
{ uname -srm; lscpu | grep -E '^(Model name|CPU\(s\)|Thread)'; free -m; python -V
  python -c "import multiprocessing as m; print('start method:', m.get_start_method())"
  git log -1 --format='commit %H'; } | tee "$LOG/machine.txt"
```

## 4. Input

The input is the cleaned tokenizer sample v0: 86 Parquet parts, 1,410,230 documents, about 1.7 GB. It is not in the
repository. `DATA` must hold its `train/` and `heldout/` folders, laid out as `<split>/<pack_id>/part-NNNNN.parquet`.

Check every part against [`input_manifest.json`](input_manifest.json):

```bash
python -I - "$DATA" teams/01-data-a/dedup/scale/input_manifest.json <<'EOF' | tee "$LOG/input_check.txt"
import hashlib, json, sys
from pathlib import Path
root, man = Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_text())
bad = [p["part"] for p in man["parts"]
       if hashlib.sha256((root / p["part"]).read_bytes()).hexdigest() != p["output_sha256"]]
print(len(man["parts"]), "parts,", sum(p["output_rows"] for p in man["parts"]), "rows,", len(bad), "mismatched", bad)
EOF
```

Expected: `86 parts, 1410230 rows, 0 mismatched []`. Stop if any part mismatches.

## 5. Tests

```bash
python -B -m pytest teams/01-data-a/dedup/tests/test_scale_experiments.py -q -p no:cacheprovider 2>&1 | tee "$LOG/tests.txt"
```

Expected: `4 passed`. Two tests check the memory reader: it counts a process's own memory and not the pages of a
memory-mapped file it has read, and it reads `VmRSS` and `RssAnon` from `/proc/<pid>/status`.

## 6. Subsets

The first 1/8, 1/2 and all of each part's rows, written to `out/data/`. `out/` is not tracked; never commit it.

```bash
python -I teams/01-data-a/dedup/scale/make_subsets.py "$DATA" out/data 0.125 0.5 1 | tee "$LOG/subsets.txt"
```

Expected: `{'f0.125': 176323, 'f0.5': 705139, 'f1': 1410230} parts 86`.

## 7. E0: the overlap run with its memory sampled

Smallest first. Each run starts cold, because its `out/runs/f<f>/work/` does not exist yet.

```bash
for f in 0.125 0.5 1; do
  /usr/bin/time -v python -I teams/01-data-a/dedup/scale/run_e0.py . teams/01-data-a/dedup/scale/e0_f$f.json "$LOG/e0_f$f" \
    2>&1 | tee "$LOG/e0_f$f.run.txt"
done
```

If `/usr/bin/time` is missing, install the `time` package, or leave out `/usr/bin/time -v` (`run_e0.py` records the
wall time itself).

To repeat a run cold, delete its `out/runs/f<f>/` first. Otherwise `minhash_overlap.py` reuses the saved signatures,
and the time is not comparable.

Expected, in each `e0_summary.json` (the same on any OS):

| Run | `documents` | `candidate_pairs_representatives` | `code_candidate_pairs` | macOS wall time, for scale |
|---|---:|---:|---:|---:|
| `e0_f0.125` | 176,323 | 12,385 | 581 | 136 s |
| `e0_f0.5` | 705,139 | 160,989 | 7,379 | 459 s |
| `e0_f1` | 1,410,230 | 654,851 | 28,029 | 1,060 s |

`exit` must be 0. The macOS times are from 10 cores with 8 workers.

## 8. E1 and E3: key ranges and spill to disk

These read the signatures that E0 saved, so they run after section 7. `main` runs first in each folder, because the
other modes compare their pairs with the ones it saves.

```bash
for f in 1 0.125; do
  d="$LOG/e1e3_f$f"; mkdir -p "$d"
  cfg=teams/01-data-a/dedup/scale/e0_f$f.json
  python -I teams/01-data-a/dedup/scale/e1_e3_bands.py . "$cfg" main "$d/main.json"
  python -I teams/01-data-a/dedup/scale/e1_e3_bands.py . "$cfg" ranges 4 "$d/ranges_4.json"
  python -I teams/01-data-a/dedup/scale/e1_e3_bands.py . "$cfg" ranges 16 "$d/ranges_16.json"
  python -I teams/01-data-a/dedup/scale/e1_e3_bands.py . "$cfg" spill 4 "$d/spill_4.json"
  python -I teams/01-data-a/dedup/scale/e1_e3_bands.py . "$cfg" spill 16 "$d/spill_16.json"
done 2>&1 | tee "$LOG/e1e3_run.log"
```

Expected: every line has `candidate_pairs` 654851 (f1) or 12385 (f0.125), and every `ranges` and `spill` line has
`"identical_to_main": true`.

## 9. What to return

The `LOG` folder, without the saved pair keys:

```bash
rm -f "$LOG"/e1e3_f*/e1_main.keys.npy
find "$LOG" -type f | sort
tar -czf minhash-full-supply-linux-logs.tar.gz "$LOG"
```

It holds counts, times, memory samples and package versions, and no document text, Parquet or `.npy` files. `out/`
(the subsets and signatures) can be deleted afterwards.

## What the memory columns mean on Linux

The reader is [`footprint.py`](footprint.py). On Linux it reads `/proc/<pid>/status`.

| Output | Linux meaning |
|---|---|
| `memory.csv` `rss_mb` | `VmRSS`: every resident page of the main process |
| `memory.csv` `uss_mb` | `RssAnon`: memory the main process owns (heap, arrays) |
| `rss_mb − uss_mb` | `RssFile` + `RssShmem`: pages of files it has read or mapped, which the kernel can drop |
| `memory.csv` `children_rss_mb` | the workers' `RssAnon`, summed. A page a forked worker still shares with the main process counts in both |
| `e0_summary.json` `per_stage_sampled` | the peaks of `rss_mb` and `uss_mb` within each stage |
| E1/E3 `peak_footprint_above_start_mib` | the rise of this process's `RssAnon` during the stage |
