"""Run the full shard check on many training shards in one command (G9).

    python fetch_shards.py shard_links.tsv --out <shards>          # step 1, the only step with network
    python check_shards.py <shards> --tokenizer <p1536>/tokenizer.json --work <dir> \
        --compare ../results/decontam_shards.md                    # step 2, no network
    python check_shards.py <shards> ... --only code-cpp-train-000000 ind-gu-fw2-train-000000
    python check_shards.py <shards> --tokenizer <dictionary>/tokenizer_p1536.json --work <dir> \
        --byte-table <byte table folder> --byte-table-sha256 <pin> --dictionary-sha256 <sha>   # final dictionary

For each shard this runs the same chain as results/decontam_shards.md, with the scripts unchanged:
decode_shard.py (checks the shard against its manifest) -> decontam_check.py (full set: no --benchmarks, --tags or
--exclude) and canary_scan.py on the decoded text. It does not download and needs no network, so it can run as a job
that reads only its inputs.

Final-dictionary shards (e.g. indic3, ids up to about 1.29M): give --byte-table, --byte-table-sha256 and
--dictionary-sha256 together (decode_shard.py's flags, no default). The table is checked against its pin once, before
any shard, and the three flags are passed on to decode_shard.py. Each result records dictionary_sha256 and
byte_table_sha256 (null for a tokenizer run).

Shards in a store or frozen view (--view instead of the folder). The data run's shards are not in one folder: a synced store
has done/<part>.json markers and out/<part>/<attempt>/<files>, and a frozen view (Data A's frozen_store_view.py) is the same
with FROZEN.json and the parts of one moment.

    python check_shards.py --view <store or frozen view> --tokenizer <p1536>/tokenizer.json --work <dir> \
        --fingerprints ../fingerprints/v32 [--byte-table ... --byte-table-sha256 ... --dictionary-sha256 ...]

The shards are read the way the trainer's loader reads them, with Data A's own code (pipeline/store_layout.py, loaded by
path): only the shard manifests the done markers list, in the folder each marker names, so an orphan or a losing attempt
is never read. A frozen view must still check (frozen_store_view.check: its markers and store catalog as frozen), the
catalog listed must be the store_catalog_sha256 its FROZEN.json records, and FROZEN.json must not change while the view
is checked and listed (so a done marker added after the check stops the run, exit 2); a live store is read as it is now, and parts that commit later are not in the run (its store catalog sha256 is read before and
after the listing, and a store that changed in between stops the run, exit 2). Before any shard is decoded, every listed
file must be in the store at its listed size, and the sha256 of each manifest and of its .bin, .idx.npy and .docs.parquet
must be the ones the done marker lists. decode_shard.py then hashes the three data files against the manifest, so every
file is checked against the done marker without hashing it twice. Each shard's manifest is read again when its check
starts and must still be the sha256 the done marker lists (else that shard fails, exit 1), and the decode must report
that manifest's sha256 (manifest_sha256: the manifest bytes it checked the .bin, index and docs sidecar against); a
resumed result is kept only if it was made from that manifest. A shard_id in two parts, or a view that does not check,
stops the run (exit 2) before anything is decoded. Train and validation shards are both checked. Each result
records store_key (the .bin's key in the store), and the summary prints the store catalog sha256 (the value the loader
and the token ledger print) and, for a frozen view, when it was frozen and its loader pins.

Speed. All steps of all shards share one pool of --jobs worker processes:
  - the biggest shards (by .bin size) start first, so a big shard does not start last and hold up the end;
  - a decoded shard is cut into parts of about --part-tokens tokens (whole documents, in shard order), and
    decontam_check.py runs on each part in its own process, so one big shard uses many cores. The flagged count is
    the sum over the parts. A document is checked alone, so the parts give the same result as one run on the shard;
  - canary_scan.py reads all parts of a shard in one process.
--jobs defaults to the number of cores, but at most one per 2.5 GB of memory (one decontam_check.py holds the
fingerprint set, about 1.4 GB). Peak disk use is about two decoded copies of --jobs shards.

  --compare  a markdown file with shard table rows (shard_id, payload_sha256, docs, tokens). Each checked shard must
             match its first row there; a mismatch or a missing row is reported and makes the exit code 1.

A .bin in the folder without its three other shard files counts as an incomplete download and fails the run, so keep
only shards in the folder. Decoded text in <work>/text from an earlier or stopped run is deleted at the start, and at
the end unless --keep-text is given (--keep-text keeps it until the next run on the folder).

Results go to <work>/results/<shard_id>.json, one file per shard, written only when all steps finish. Each result
records the sha256 of the shard's manifest (manifest_sha256) and of its three data files (payload_sha256, index_sha256,
sample_metadata_sha256). A second run skips a shard that already has a result for the same tokenizer, dictionary and
byte table, fingerprint set (set_sha256) and check code (code_sha256: the scripts and the tokenizers version), and
only when the manifest and the three files on disk still hash to the result's four values (resume after a stop; a
changed file of the same size is checked again, so a resume reads each .bin once). One run at a time can use a --work folder: a second run stops with an error. Use a local --work folder: the lock is not reliable on a network drive. Use
--force to check again. The decoded text is deleted after the checks unless --keep-text is given. In a folder too, the
decode must report the sha256 of the manifest this check read (manifest_sha256), else the shard fails (exit 1).

At the end it prints a markdown table in the format of results/decontam_shards.md, plus the fingerprint set_sha256
and the canary count. With --only the summary says it is a partial check (N of M shards in the folder or store, not
a release-wide check), and labels the store catalog and loader pins as the store's, not as checked. Exit code: 0
when every shard passed with 0 flagged and 0 canary hits and matched --compare; 1 when a shard failed a step, has a
hit or does not match; 2 for a usage error. It never prints document text.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
SHARD_EXTS = (".bin", ".idx.npy", ".docs.parquet", ".json")
GB_PER_JOB = 2.5
# The code a result depends on: this runner, the three scripts and the modules they import. Its sha256 (with the
# tokenizers version, which the decode uses) is stored in each result, so a code change checks the shards again.
CODE_FILES = ("check_shards.py", "decode_shard.py", "decontam_check.py", "canary_scan.py", "fpset.py", "normalize.py",
              "lab_canary.py", "g1_spec_v1_normalize.py")
LOCK_NAME = ".check_shards.lock"
SPLITS_AT_ONCE = 2  # a split holds one decoded shard in this process: limit how many at a time
SET_LINE = re.compile(r"^fingerprints (\S+) set_sha256 ([0-9a-f]{64}) \((.+)\)$", re.M)
DECONTAM_LINE = re.compile(r"^docs (\d+) flagged (\d+) ", re.M)
CANARY_COUNT = re.compile(r"^canaries (\d+) from (.+)$", re.M)
CANARY_LINE = re.compile(r"^docs (\d+) with_canary (\d+) hits (\d+)", re.M)
# A table row: an optional "| # |" column, then shard_id, payload_sha256, docs, tokens.
ROW = re.compile(r"^\|(?:\s*\d+\s*\|)?\s*`?([a-z0-9-]+-\d{6})`?\s*\|\s*`?([0-9a-f]{64})`?\s*\|\s*([\d,]+)\s*\|"
                 r"\s*([\d,]+)\s*\|")


class CheckError(Exception):
    pass


def default_jobs():
    cores = os.cpu_count() or 1
    try:
        mem_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 1e9
    except (ValueError, OSError, AttributeError):  # no sysconf (Windows): use the core count with a safe cap
        return max(1, min(cores, 4))
    return max(1, min(cores, int(mem_gb // GB_PER_JOB)))


def fingerprint_set_sha(folder):
    """set_sha256 from a fingerprint set's MANIFEST.json (decontam_check.py checks it against SHA256SUMS)."""
    try:
        sha = json.loads((Path(folder) / "MANIFEST.json").read_text(encoding="utf-8"))["set_sha256"]
    except (OSError, ValueError, KeyError) as e:
        raise CheckError(f"{folder}: no fingerprint set with a set_sha256 ({type(e).__name__}: {e})") from None
    if not re.fullmatch(r"[0-9a-f]{64}", str(sha)):
        raise CheckError(f"{folder}: set_sha256 {sha!r} is not a sha256")
    return sha


def pin_arg(text):
    """argparse type for --expect-set-sha256 (fpset.pin_arg)."""
    if str(HERE) not in sys.path:  # python -I leaves the script's folder out of sys.path
        sys.path.insert(0, str(HERE))
    from fpset import pin_arg as fpset_pin_arg

    return fpset_pin_arg(text)


def verify_pinned_set(folder, set_sha, pin):
    """Check the whole set against the pin before any shard is decoded (fpset.verify_set, under a second for v3.2).
    Without it, a changed file under an unchanged MANIFEST.json is found only after the decode, in every
    decontam_check.py process, or never in a run where every shard is skipped as already done."""
    if set_sha != pin:
        raise CheckError(f"the fingerprint set has set_sha256 {set_sha}, not the pinned {pin}")
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    from fpset import verify_set

    try:
        verify_set(folder, expect_sha256=pin)
    except (OSError, ValueError, KeyError) as e:
        raise CheckError(f"{folder}: {e}") from None


def check_byte_table(a):
    """The three byte table flags go together. When given, the table must load against its pin (decode_shard.py's
    load_byte_table), once here, so a wrong pin stops the run before any shard is decoded."""
    flags = {"--byte-table": a.byte_table, "--byte-table-sha256": a.byte_table_sha256,
             "--dictionary-sha256": a.dictionary_sha256}
    missing = [k for k, v in flags.items() if v is None]
    if len(missing) == len(flags):
        return
    if missing:
        raise CheckError(f"{', '.join(flags)} go together (no default); missing {', '.join(missing)}")
    if not re.fullmatch(r"[0-9a-f]{64}", a.dictionary_sha256):
        raise CheckError(f"--dictionary-sha256 {a.dictionary_sha256!r} is not 64 lowercase hex digits")
    if str(HERE) not in sys.path:  # python -I leaves the script's folder out of sys.path
        sys.path.insert(0, str(HERE))
    from decode_shard import ShardError, load_byte_table

    try:
        load_byte_table(a.byte_table, a.byte_table_sha256)
    except ShardError as e:
        raise CheckError(str(e)) from None


def table_flags(a):
    """decode_shard.py's byte table flags for this run ([] for a tokenizer run)."""
    if a.byte_table is None:
        return []
    return ["--byte-table", str(a.byte_table), "--byte-table-sha256", a.byte_table_sha256,
            "--dictionary-sha256", a.dictionary_sha256]


def default_fingerprints():
    """The set decontam_check.py and canary_scan.py use without --fingerprints (fpset.DEFAULT_VERSION)."""
    if str(HERE) not in sys.path:  # python -I leaves the script's folder out of sys.path
        sys.path.insert(0, str(HERE))
    from fpset import DEFAULT_VERSION

    return HERE.parent / "fingerprints" / DEFAULT_VERSION


def code_sha256():
    """sha256 of CODE_FILES (line ends read as LF, so a Windows checkout gives the same value) and the tokenizers
    version."""
    h = hashlib.sha256()
    for name in CODE_FILES:
        data = (HERE / name).read_bytes().replace(b"\r\n", b"\n")
        h.update(f"{name} {hashlib.sha256(data).hexdigest()}\n".encode())
    try:
        from importlib.metadata import version

        tok_version = version("tokenizers")
    except Exception:  # not installed: the decode step reports it
        tok_version = "unknown"
    h.update(f"tokenizers {tok_version}\n".encode())
    return h.hexdigest()


def lock_work(work):
    """Hold a lock on <work> for this run, so a second run on the same folder stops at once instead of deleting the
    first run's files. The operating system releases the lock when the process ends, also after a crash."""
    f = open(work / LOCK_NAME, "a+")
    try:
        if os.name == "nt":
            import msvcrt

            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(f.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        raise CheckError(f"another check_shards.py run uses {work}: wait for it, or use another --work "
                         "folder") from None
    return f


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# The files of a shard a result is bound to, and the result field that holds each one's sha256.
HASHED_FILES = ((".json", "manifest_sha256"), (".bin", "payload_sha256"), (".idx.npy", "index_sha256"),
                (".docs.parquet", "sample_metadata_sha256"))


def shard_hashes(folder, shard_id):
    """{field: sha256} of the shard's manifest and its three data files, as they are on disk now."""
    return {field: sha256_file(Path(folder) / f"{shard_id}{ext}") for ext, field in HASHED_FILES}


def run(cmd):
    p = subprocess.run(cmd, capture_output=True, text=True)
    return p.returncode, p.stdout, p.stderr


def first_line(err, code):
    lines = [ln for ln in err.strip().splitlines() if ln.strip()]
    return lines[0] if lines else f"exit {code}"


def split_parts(text_path, part_tokens, out_dir):
    """Cut a decoded shard into parts of whole documents, about part_tokens each. Return the part paths."""
    import pyarrow.parquet as pq

    table = pq.read_table(text_path, columns=["doc_id", "text", "n_tokens"])
    sizes = table.column("n_tokens").to_pylist()
    n_parts = max(1, min(len(sizes), math.ceil(sum(sizes) / part_tokens)))
    target = sum(sizes) / n_parts
    bounds, acc = [0], 0
    for i, s in enumerate(sizes):
        acc += s
        if acc >= target * len(bounds) and len(bounds) < n_parts and i + 1 < len(sizes):
            bounds.append(i + 1)
    bounds.append(len(sizes))
    stem = text_path.name[: -len(".text.parquet")]
    paths = []
    for k in range(len(bounds) - 1):
        p = out_dir / f"{stem}.part{k:03d}.text.parquet"
        pq.write_table(table.slice(bounds[k], bounds[k + 1] - bounds[k]).select(["doc_id", "text"]), p)
        paths.append(p)
    return paths


def check_one(shard_id, a, tok_sha, pool):
    """Decode one shard, run both checks on its parts, return the result dict (never document text)."""
    bin_path = a.shard_dirs[shard_id] / f"{shard_id}.bin"
    text_dir = a.work / "text"
    t0 = time.time()
    code, out, err = pool.submit(run, [sys.executable, str(HERE / "decode_shard.py"), str(bin_path),
                                       "--tokenizer", str(a.tokenizer), "--out", str(text_dir)]
                                      + table_flags(a)).result()
    if code != 0:
        raise CheckError(f"decode_shard.py failed: {first_line(err, code)}")
    summary = json.loads(out.strip().splitlines()[-1])
    text_path = Path(summary["out"])
    parts = []
    try:
        with a.split_lock:
            parts = split_parts(text_path, a.part_tokens, text_dir)
        if not a.keep_text:
            text_path.unlink(missing_ok=True)
        fp = ["--fingerprints", str(a.fingerprints)] if a.fingerprints else []
        if a.expect_set_sha256:
            fp += ["--expect-set-sha256", a.expect_set_sha256]
        f_dec = [pool.submit(run, [sys.executable, str(HERE / "decontam_check.py"), str(p)] + fp) for p in parts]
        f_can = pool.submit(run, [sys.executable, str(HERE / "canary_scan.py")] + [str(p) for p in parts] + fp)
        dec = [f.result() for f in f_dec]
        code_c, out_c, err_c = f_can.result()
    finally:  # never leave document text behind, also when a step fails
        for p in parts:
            p.unlink(missing_ok=True)
        if not a.keep_text:
            text_path.unlink(missing_ok=True)

    sets, n_docs, n_flagged, flagged_ids = set(), 0, 0, []
    for code_d, out_d, err_d in dec:
        m_set, m_dec = SET_LINE.search(err_d), DECONTAM_LINE.search(err_d)
        if code_d != 0 or not m_set or not m_dec:
            raise CheckError(f"decontam_check.py failed (exit {code_d}): {err_d.strip()[-300:]}")
        sets.add(m_set.groups())
        n_docs += int(m_dec.group(1))
        n_flagged += int(m_dec.group(2))
        flagged_ids += [json.loads(line)["doc_id"] for line in out_d.splitlines() if line.strip()]
    if len(sets) != 1:
        raise CheckError(f"the parts used different fingerprint sets: {sorted(sets)}")
    version, set_sha, scope = sets.pop()
    m_cc, m_can = CANARY_COUNT.search(err_c), CANARY_LINE.search(err_c)
    if code_c not in (0, 1) or not m_cc or not m_can:  # 1 = hits (counted below), 2 = a file was skipped
        raise CheckError(f"canary_scan.py failed (exit {code_c}): {err_c.strip()[-300:]}")
    if n_docs != summary["docs"] or int(m_can.group(1)) != summary["docs"]:
        raise CheckError(f"document counts differ: decode {summary['docs']}, decontam {n_docs}, "
                         f"canary {m_can.group(1)}")
    canary_hits = [json.loads(line) for line in out_c.splitlines() if line.strip()]
    return {
        "shard_id": shard_id,
        "payload_sha256": summary["payload_sha256"],
        "manifest_sha256": summary.get("manifest_sha256"),  # the manifest bytes decode_shard.py checked against
        "docs": summary["docs"],
        "tokens": summary["tokens"],
        "dataset_version": summary["dataset_version"],
        "split": summary["split"],
        "tokenizer_sha256": tok_sha,
        "dictionary_sha256": a.dictionary_sha256,
        "byte_table_sha256": a.byte_table_sha256,
        "fingerprints_version": version,
        "set_sha256": set_sha,
        "scope": scope,
        "flagged": n_flagged,
        "flagged_doc_ids": flagged_ids,
        "canaries_checked": int(m_cc.group(1)),
        "canary_hits": int(m_can.group(3)),
        "canary_hit_list": [{"canary": h["canary"], "doc_id": h["doc_id"], "offset": h["offset"]} for h in canary_hits],
        "parts": len(dec),
        "seconds": round(time.time() - t0, 1),
    }


def read_reference(path):
    """{shard_id: (payload_sha256, docs, tokens)} from the first row of each shard in a markdown file."""
    ref = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = ROW.match(line)
        if m:
            ref.setdefault(m.group(1), (m.group(2), int(m.group(3).replace(",", "")),
                                        int(m.group(4).replace(",", ""))))
    return ref


def compare(result, ref):
    """List of mismatch strings (empty when the shard matches its row)."""
    row = ref.get(result["shard_id"])
    if row is None:
        return ["no row in the --compare file"]
    issues = []
    for name, want, got in (("payload_sha256", row[0], result["payload_sha256"]),
                            ("docs", row[1], result["docs"]), ("tokens", row[2], result["tokens"])):
        if want != got:
            issues.append(f"{name} {got} != {want}")
    return issues


def table(results, ref):
    lines = ["| # | shard_id | payload_sha256 | docs | tokens | flagged | canary hits |"
             + (" matches --compare |" if ref is not None else ""),
             "|---:|---|---|---:|---:|---:|---:|" + ("---|" if ref is not None else "")]
    for n, r in enumerate(results, 1):
        line = (f"| {n} | `{r['shard_id']}` | `{r['payload_sha256']}` | {r['docs']:,} | {r['tokens']:,} | "
                f"{r['flagged']} | {r['canary_hits']} |")
        if ref is not None:
            issues = compare(r, ref)
            line += " yes |" if not issues else f" NO: {'; '.join(issues)} |"
        lines.append(line)
    return "\n".join(lines)


def find_shards(folder):
    """Shard IDs in a folder: every .bin with all four shard files next to it, biggest .bin first."""
    ids, incomplete = [], []
    for b in Path(folder).glob("*.bin"):
        shard_id = b.name[: -len(".bin")]
        if all((b.parent / f"{shard_id}{ext}").exists() for ext in SHARD_EXTS):
            ids.append((b.stat().st_size, shard_id))
        else:
            incomplete.append(shard_id)
    return [s for _, s in sorted(ids, key=lambda x: (-x[0], x[1]))], sorted(incomplete)


VIEW_FILES = ((".bin", "payload_uri", "payload_sha256"), (".idx.npy", "index_uri", "index_sha256"),
              (".docs.parquet", "sample_metadata_uri", "sample_metadata_sha256"))  # (file, its name, its sha256)
DATA_A_PIPELINE = HERE.parents[1] / "01-data-a" / "pipeline"
VIEW_MODULE = "_g9_frozen_store_view"


def view_tools():
    """Data A's frozen_store_view.py, loaded by path (as the trainer's loader loads store_layout.py), so a store is read
    with Data A's own code. Its store_layout module is view_tools().sl (frozen_store_view imports it from its folder)."""
    if VIEW_MODULE in sys.modules:
        return sys.modules[VIEW_MODULE]
    path = DATA_A_PIPELINE / "frozen_store_view.py"
    if not path.is_file() or not (DATA_A_PIPELINE / "store_layout.py").is_file():
        raise CheckError(f"{DATA_A_PIPELINE}: no frozen_store_view.py and store_layout.py, so a store cannot be read")
    spec = importlib.util.spec_from_file_location(VIEW_MODULE, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[VIEW_MODULE] = module
    return module


def store_hint(folder):
    """For "no shards to check" on a folder: say when it is a store or a raw out/ tree, which --view reads."""
    try:
        sl = view_tools().sl
        if sl.is_store(folder) or sl.attempt_folders(folder):
            return f": {folder} is a store (done/<part>.json, out/<part>/<attempt>/), so use --view {folder}"
    except (CheckError, ImportError, OSError):
        pass
    return ""


def find_view_shards(view):
    """The shards a synced store or frozen view commits to, read as the loader reads them (store_layout.committed_manifests:
    only the manifests the done markers list, every listed file at its listed size). Returns (shard IDs biggest .bin
    first, {shard_id: folder}, {shard_id: the .bin's key}, {shard_id: the manifest's sha256 in the done marker}, info
    for the summary). Raises CheckError, before any shard is decoded, when the folder is not a store, a FROZEN.json is
    not a JSON object or its view does not check or lists another catalog than it records, a listed file is missing or
    has another size, a manifest names its .bin, .idx.npy or .docs.parquet other than the writer's <shard_id>.* (the
    names decode_shard.py reads) or one of them is not listed with the sha256 the manifest names, or a shard_id is in
    two parts."""
    fsv = view_tools()
    sl, view = fsv.sl, Path(view)
    if not sl.is_store(view):
        attempts = sl.attempt_folders(view) if view.is_dir() else []
        if attempts:
            raise CheckError(f"{view} holds attempt folders ({', '.join(str(p.relative_to(view)) for p in attempts[:3])}) "
                             "and no done/ markers, so it cannot be told which attempt is committed: give the synced "
                             "store or a frozen view")
        raise CheckError(f"{view} is not a store or a frozen view (no done/<part>.json markers)")
    notes, frozen, frozen_raw, frozen_catalog = [], None, None, None
    record_path = view / "FROZEN.json"
    if record_path.is_file():
        # The record is read once, before frozen_store_view.check, and must be the same bytes after the listing: the
        # catalog listed is then bound to the record that was checked, and to its frozen_at and loader pins.
        try:
            frozen_raw = record_path.read_bytes()
            frozen = json.loads(frozen_raw)
        except (OSError, ValueError) as e:
            raise CheckError(f"{view}: FROZEN.json cannot be read ({type(e).__name__})") from None
        if not isinstance(frozen, dict):
            raise CheckError(f"{view}: FROZEN.json is not a JSON object")
        try:
            problems = fsv.check(view, notes)
        except Exception as e:  # Team 1's check reads the record's fields without checking their types
            raise CheckError(f"{view}: the frozen view cannot be checked ({type(e).__name__}: {e})") from None
        if problems:
            raise CheckError("the frozen view does not check: " + "; ".join(problems))
        frozen_catalog = frozen.get("store_catalog_sha256")
        if frozen_catalog is None and frozen.get("schema") in fsv.OLD_SCHEMAS:
            frozen_catalog = frozen.get("catalog_sha256")
    else:
        notes.append(f"{view} is a live store, not a frozen view: parts that commit after this listing are not checked")
    # store_layout reads the done markers once per call. A part that commits between the calls would be in the catalog
    # without being checked, so the catalog is read before and after, and a change stops the run.
    try:
        catalog = sl.committed_catalog_sha256(view)
        manifests = sl.committed_manifests(view, sl.is_shard_manifest)
        objects = sl.committed_objects(view)
        after = sl.committed_catalog_sha256(view)
    except sl.StoreLayoutError as e:
        raise CheckError(f"{view}: {e}") from None
    except (TypeError, ValueError, OSError) as e:  # e.g. an index_uri that is not a string
        raise CheckError(f"{view}: the store cannot be listed ({type(e).__name__}: {e})") from None
    if after != catalog:
        raise CheckError(f"{view}: the store changed while it was listed (a part committed or a done marker changed; "
                         f"catalog sha256 {catalog[:12]}... then {after[:12]}...): run again, or check a frozen view")
    if frozen is not None:
        try:
            same_record = record_path.read_bytes() == frozen_raw
        except OSError:
            same_record = False
        if not same_record:
            raise CheckError(f"{view}: FROZEN.json changed while the view was checked and listed")
        if catalog != frozen_catalog:
            raise CheckError(f"{view}: the store catalog listed (sha256 {catalog[:12]}...) is not the one FROZEN.json "
                             f"records ({str(frozen_catalog)[:12]}...): the view changed after it was checked")
    listed = {k: (b, h) for _, k, b, h in objects}
    dirs, keys, sizes, shas, problems = {}, {}, {}, {}, []
    for path in map(Path, manifests):
        key = path.relative_to(view).as_posix()
        try:
            m = json.loads(path.read_bytes())  # bytes, as committed_manifests reads it
        except (OSError, ValueError) as e:
            problems.append(f"{key}: cannot be read again after the listing ({type(e).__name__})")
            continue
        if not isinstance(m, dict):
            problems.append(f"{key}: is not a JSON object")
            continue
        shard_id = m.get("shard_id")
        if path.name != f"{shard_id}.json":
            problems.append(f"{key}: names shard_id {shard_id!r}, not its file name")
            continue
        if shard_id in dirs:
            problems.append(f"{shard_id} is in two parts: {keys[shard_id]} and {key}")
            continue
        folder = key[: -len(path.name)]
        for ext, uri_field, field in VIEW_FILES:
            # The loader opens the file the manifest names. decode_shard.py opens <shard_id><ext> and requires every
            # *_uri to name it, so a manifest that names another file (or none) is refused here, before any decode.
            uri = m.get(uri_field)
            if uri != f"{shard_id}{ext}":
                problems.append(f"{key}: its {uri_field} is {uri!r}. The loader reads the name the manifest gives, but "
                                f"decode_shard.py reads a shard by the writer's names ({shard_id}.bin, .idx.npy, "
                                ".docs.parquet) and needs every *_uri, so this tool cannot check it")
                continue
            got = listed.get(f"{folder}{shard_id}{ext}")
            if got is None:
                problems.append(f"{folder}{shard_id}{ext} is not listed by the done marker")
            elif got[1] != m.get(field):
                problems.append(f"{folder}{shard_id}{ext}: the done marker's sha256 is not the manifest's {field}")
        dirs[shard_id], keys[shard_id] = path.parent, f"{folder}{shard_id}.bin"
        sizes[shard_id] = listed.get(keys[shard_id], (0,))[0]
        shas[shard_id] = listed[key][1]  # committed_manifests checked the manifest against it
    if problems:
        raise CheckError(f"{view}: " + "; ".join(problems[:5])
                         + (f"; and {len(problems) - 5} more" if len(problems) > 5 else ""))
    info = {"view": str(view), "parts": len({part for part, *_ in objects}), "store_catalog_sha256": catalog,
            "frozen_at": frozen.get("frozen_at") if frozen else None,
            "loader_pins": frozen.get("loader_pins") if frozen else None, "notes": notes}
    ids = sorted(dirs, key=lambda s: (-sizes[s], s))
    return ids, dirs, keys, shas, info


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("shards", type=Path, nargs="?",
                    help="folder with the shard files (fetch_shards.py --out); or give --view instead")
    ap.add_argument("--tokenizer", type=Path, required=True, help="the frozen tokenizer.json the shards name")
    ap.add_argument("--work", type=Path, required=True,
                    help="work folder: text/ (decoded text while it runs: never commit it) and results/")
    ap.add_argument("--only", nargs="+", metavar="SHARD_ID", help="check only these shards")
    ap.add_argument("--fingerprints", type=Path, help="fingerprint set folder (default: the scripts' default, v2)")
    ap.add_argument("--expect-set-sha256", metavar="SHA256", type=pin_arg,
                    help="the pinned set_sha256 (fpset.PINS). A set with another set_sha256 is refused.")
    ap.add_argument("--jobs", type=int, default=default_jobs(),
                    help=f"worker processes (default {default_jobs()} here: cores, at most one per "
                         f"{GB_PER_JOB} GB of memory)")
    ap.add_argument("--part-tokens", type=int, default=16_000_000,
                    help="tokens per decontam_check.py part (default 16,000,000)")
    ap.add_argument("--compare", type=Path, help="markdown shard table to check payload_sha256, docs and tokens")
    ap.add_argument("--keep-text", action="store_true",
                    help="keep <work>/text/<shard_id>.text.parquet until the next run on this --work folder")
    ap.add_argument("--force", action="store_true", help="check again shards that already have a result")
    ap.add_argument("--byte-table", type=Path,
                    help="final-dictionary shards: the plain byte table folder (decode_shard.py --byte-table)")
    ap.add_argument("--byte-table-sha256", help="the pin: the sha256 of its byte_table.sha256 (no default)")
    ap.add_argument("--dictionary-sha256", help="the dictionary sha256 the shards must name (no default)")
    ap.add_argument("--view", type=Path,
                    help="instead of the folder: a synced store or frozen view (done/<part>.json, out/<part>/<attempt>/); "
                         "the shards its done markers commit to are checked")
    a = ap.parse_args(argv)
    if (a.shards is None) == (a.view is None):
        ap.error("give either a shard folder or --view <store or frozen view>")

    if a.jobs < 1:
        ap.error("--jobs must be 1 or more")
    if a.part_tokens < 1:
        ap.error("--part-tokens must be 1 or more")
    if not a.tokenizer.is_file():
        ap.error(f"{a.tokenizer} not found")
    if a.shards is not None and not a.shards.is_dir():
        ap.error(f"{a.shards} is not a folder")
    a.view_info, a.store_keys, a.manifest_shas = None, {}, {}
    if a.view is not None:  # listed before the work folder is touched: a store that does not check stops here
        try:
            a.view_ids, a.shard_dirs, a.store_keys, a.manifest_shas, a.view_info = find_view_shards(a.view)
        except CheckError as e:
            ap.error(str(e))
    tok_sha = sha256_file(a.tokenizer)
    try:
        check_byte_table(a)
        set_sha = fingerprint_set_sha(a.fingerprints or default_fingerprints())
        if a.expect_set_sha256:
            verify_pinned_set(a.fingerprints or default_fingerprints(), set_sha, a.expect_set_sha256)
    except CheckError as e:
        ap.error(str(e))
    for sub in ("text", "results"):
        (a.work / sub).mkdir(parents=True, exist_ok=True)
    try:
        work_lock = lock_work(a.work)  # before the cleanup below, which deletes text another run can still use
    except CheckError as e:
        ap.error(str(e))
    try:
        return run_checks(a, tok_sha, set_sha, code_sha256(), ap)
    finally:
        if not a.keep_text:
            clean_text(a.work)  # also text a step of a crashed earlier run wrote after this run started
        work_lock.close()


def write_result(rp, r):
    tmp = rp.with_name(rp.name + ".tmp")
    tmp.write_text(json.dumps(r, indent=1) + "\n")
    os.replace(tmp, rp)


def clean_text(work):
    """Delete decoded text in <work>/text. Called while this run holds the lock, so no other run uses the folder:
    a file there is this run's, or from a stopped run (also from a step of a crashed run that went on after it)."""
    for old in (work / "text").glob("*.text.parquet*"):
        old.unlink(missing_ok=True)


def run_checks(a, tok_sha, set_sha, code_sha, ap):
    clean_text(a.work)  # text from an earlier run is never a valid input
    a.split_lock = threading.Semaphore(SPLITS_AT_ONCE)

    if a.view is not None:
        for note in a.view_info["notes"]:
            print(f"note: {note}", file=sys.stderr)
        ids, incomplete = list(a.view_ids), []
    else:
        ids, incomplete = find_shards(a.shards)
        a.shard_dirs = {shard_id: a.shards for shard_id in ids}
    total, where = len(ids) + len(incomplete), ("committed in the store" if a.view is not None else "in the folder")
    if a.only:
        missing = sorted(set(a.only) - set(ids) - set(incomplete))
        if missing:
            ap.error(f"not found: {' '.join(missing)}")
        ids = [i for i in ids if i in set(a.only)]
        incomplete = [i for i in incomplete if i in set(a.only)]
    for shard_id in incomplete:
        print(f"{shard_id}: FAILED: a shard file is missing (run fetch_shards.py again)", file=sys.stderr)
    if not ids and not incomplete:
        ap.error("no shards to check" + (store_hint(a.shards) if a.view is None
                                         else f": the done markers of {a.view} list no shard manifest"))
    ref = read_reference(a.compare) if a.compare else None
    lock = threading.Lock()

    def task(shard_id, pool):
        rp = a.work / "results" / f"{shard_id}.json"
        folder = a.shard_dirs[shard_id]
        committed = a.manifest_shas.get(shard_id)  # --view: the manifest's sha256 in the done marker (None otherwise)
        if rp.exists() and not a.force:
            old = json.loads(rp.read_text())
            if (old.get("tokenizer_sha256") == tok_sha and old.get("set_sha256") == set_sha
                    and (committed is None or old.get("manifest_sha256") == committed)
                    and old.get("dictionary_sha256") == a.dictionary_sha256
                    and old.get("byte_table_sha256") == a.byte_table_sha256
                    and old.get("code_sha256") == code_sha
                    and all(old.get(field) for _, field in HASHED_FILES)):
                # Kept only when the manifest and its three files on disk are the bytes the result was made from: a
                # changed file of the same size (or a result without these hashes) is checked again.
                try:
                    now = shard_hashes(folder, shard_id)
                except OSError:
                    now = {}
                if all(old[field] == now.get(field) for _, field in HASHED_FILES):
                    if old.get("store_key") != a.store_keys.get(shard_id):  # the same files, read from another place
                        old["store_key"] = a.store_keys.get(shard_id)
                        write_result(rp, old)
                    with lock:
                        print(f"{shard_id}: result kept from an earlier run (use --force to check again)",
                              file=sys.stderr)
                    return old
                with lock:
                    print(f"{shard_id}: a shard file is not the one the earlier result checked: checking again",
                          file=sys.stderr)
        try:
            # decode_shard.py hashes the .bin, .idx.npy and .docs.parquet against this manifest. The manifest's own
            # sha256 binds the result to it; a manifest that changes during the check fails the shard.
            # In a store it must also be the manifest the done marker lists, read again here: it can change after the
            # listing.
            raw = (folder / f"{shard_id}.json").read_bytes()
            manifest, manifest_sha = json.loads(raw), hashlib.sha256(raw).hexdigest()
            if committed is not None and manifest_sha != committed:
                raise CheckError(f"{shard_id}.json is not the manifest the done marker lists (sha256 "
                                 f"{manifest_sha[:12]}..., the marker's {committed[:12]}...)")
            r = check_one(shard_id, a, tok_sha, pool)
            if sha256_file(folder / f"{shard_id}.json") != manifest_sha:
                raise CheckError(f"{shard_id}.json changed during the check")
            got = r.get("manifest_sha256")
            if got != manifest_sha:
                # decode_shard.py reads the manifest itself: a manifest changed during the decode and changed back
                # would leave the .bin, index and docs sidecar checked against other bytes than the manifest read
                # here (in --view, the committed one). The decode reports the sha256 of the manifest bytes it checked
                # them against; in both modes it must be this one, and a decode that reports none fails.
                raise CheckError(f"{shard_id}: the decode checked manifest sha256 {str(got)[:12]}..., not the "
                                 f"manifest this check read ({manifest_sha[:12]}...)")
            r["manifest_sha256"] = manifest_sha
            r["index_sha256"] = manifest.get("index_sha256")
            r["sample_metadata_sha256"] = manifest.get("sample_metadata_sha256")
            r["code_sha256"] = code_sha
            r["store_key"] = a.store_keys.get(shard_id)
        except Exception as e:  # one bad shard must not stop the others
            with lock:
                print(f"{shard_id}: FAILED: {e}", file=sys.stderr)
            return None
        write_result(rp, r)
        with lock:
            print(f"{shard_id}: docs {r['docs']} tokens {r['tokens']} flagged {r['flagged']} "
                  f"canary hits {r['canary_hits']} ({r['parts']} part(s), {r['seconds']} s)", file=sys.stderr)
        return r

    t0 = time.time()
    # pool runs the worker processes. shard_pool runs one thread per shard in progress, which only waits on pool;
    # its size limits the decoded text on disk to --jobs shards at a time.
    with ThreadPoolExecutor(a.jobs) as pool, ThreadPoolExecutor(a.jobs) as shard_pool:
        out = list(shard_pool.map(lambda s: task(s, pool), ids))
    results = sorted((r for r in out if r is not None), key=lambda r: r["shard_id"])
    failed = sorted([i for i, r in zip(ids, out) if r is None] + incomplete)

    print(table(results, ref))
    selected = len(ids) + len(incomplete)
    # With --only the run checks some shards, not the store or folder: say so, and label the store-wide values.
    partial = (f"Partial check (--only): {selected} of {total} shards {where}, not a release-wide check."
               if a.only else None)
    if partial:
        print(f"\n{partial}")
    sets = sorted({(r["fingerprints_version"], r["set_sha256"], r["scope"]) for r in results})
    for version, sha, scope in sets:
        print(f"\nFingerprint set: {version}, set_sha256 `{sha}`, scope `{scope}`")
    canaries = sorted({r["canaries_checked"] for r in results})
    if canaries:
        print(f"Canaries checked per shard: {', '.join(map(str, canaries))}")
    print(f"Tokenizer sha256: `{tok_sha}`")
    if a.view_info:
        v = a.view_info
        scope = f" (the store as listed: only the {selected} shard(s) above were checked)" if partial else ""
        print(f"Store: `{v['view']}`, {v['parts']} parts, store catalog sha256 `{v['store_catalog_sha256']}`"
              + (f", frozen at {v['frozen_at']}" if v["frozen_at"] else " (a live store, not a frozen view)") + scope)
        if v["loader_pins"]:
            pins = v["loader_pins"]
            print(f"Loader pins of the view ({pins.get('split')}): shard_list_sha256 `{pins.get('shard_list_sha256')}`, "
                  f"catalog_sha256 `{pins.get('catalog_sha256')}`" + scope)
    if a.byte_table is not None:
        print(f"Dictionary sha256: `{a.dictionary_sha256}`, byte table sha256: `{a.byte_table_sha256}`")
    print(("Total of the selected shards" if partial else "Total") + f": {len(results)} shards, "
          f"{sum(r['docs'] for r in results):,} docs, "
          f"{sum(r['tokens'] for r in results):,} tokens, {sum(r['flagged'] for r in results)} flagged, "
          f"{sum(r['canary_hits'] for r in results)} canary hits")
    print(f"checked {len(results)} of {selected} " + (f"selected shard(s) (--only; {total} {where})" if partial
                                                      else "shard(s)")
          + f" in {time.time() - t0:.0f} s with --jobs {a.jobs}" + (f"; FAILED: {' '.join(failed)}" if failed else ""),
          file=sys.stderr)
    if partial:
        print(partial, file=sys.stderr)

    other_set = sorted(r["shard_id"] for r in results if r["set_sha256"] != set_sha)
    if other_set:
        print(f"set_sha256 is not {set_sha} for: {' '.join(other_set)}", file=sys.stderr)
    bad = bool(failed) or len(sets) > 1 or bool(other_set)
    bad |= any(r["flagged"] or r["canary_hits"] for r in results)
    bad |= ref is not None and any(compare(r, ref) for r in results)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
