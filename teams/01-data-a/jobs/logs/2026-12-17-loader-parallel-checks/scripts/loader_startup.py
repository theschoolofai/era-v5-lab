"""Measure the mixture loader's start-up: time and memory as shard bytes, documents and shard files grow.

  python -I loader_startup.py --smoke                  # about 2 minutes: does it work on this machine?
  python -I loader_startup.py --out out/ec2/loader     # the measurement

Run from the repository root (Linux), in a Python with torch (CPU), numpy and pyyaml. No network, no GPU, no dictionary.

It writes synthetic shard-v1 files, then starts Team 6's real MixtureLoader in fresh processes, one per rank, all at the
same moment, as torchrun would. The loader's code is not changed: this script only times its own functions from outside.
`verify: full`, as in the stage config. Three kinds of shard set:

  bytes    few shards, many bytes, 1,000-token documents      -> hashing speed, from disk and from memory
  docs     many documents of 5 tokens, few bytes              -> document tables, epoch order, memory per document
  shards   many tiny shards                                   -> the fixed cost of each shard file

and these starts of each set:

  no-cache      no index cache (the Spot launcher today: it passes no G6_INDEX_CACHE_DIR)
  empty-cache   an index cache folder with nothing in it (a new node)
  full-cache    the same folder again (a restart on the same node)

Results: <out>/results.jsonl (one line per start, written as it finishes) and <out>/summary.md, with a straight-line
projection to the full data size. The projection is arithmetic on these numbers, not a measurement.

The shards go to a new folder under --work, which is deleted at the end; nothing else there is touched. A start is
stopped when the machine's free memory falls below --min-free-gb, or after --timeout-min.
"""
import argparse
import hashlib
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

GB = 1e9
MIB = 1 << 20
MARK = "@@ "
EOS, PAD = 130822, 130726                       # p1536 ids, as in stage1_placeholder.yaml
MAGIC, VERSION, HEADER_BYTES = 20261025, 2, 1024
TOKENIZER_SHA = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"      # Team 4's table names it
DICTIONARY_SHA = hashlib.sha256(b"loader_startup synthetic dictionary").hexdigest()
ENCODER_SHA = hashlib.sha256(b"loader_startup synthetic encoder").hexdigest()
BYTE_TABLE = "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
PACK = "en-synthetic"
FULL_SHARD_TOKENS = 1 << 26                     # the writer's shard size


# ---- one rank (a child process) -------------------------------------------------------------------------------------

def child(spec):
    sys.path.insert(0, str(Path(spec["repo"]) / "teams" / "06-performance"))
    import torch
    torch.set_num_threads(1)
    import dataio.mixture.loader as ml

    spent = {}

    def timed(name, fn):
        def run(*a, **k):
            t = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                spent[name] = spent.get(name, 0.0) + time.perf_counter() - t
        return run

    ml.read_shards = timed("read_shards_s", ml.read_shards)
    ml.doc_tables = timed("doc_tables_s", ml.doc_tables)
    ml.MixtureLoader._epoch = timed("epoch_order_s", ml.MixtureLoader._epoch)

    def say(kind, **data):
        print(MARK + json.dumps({"kind": kind, **data}), flush=True)

    def wait_for(word):
        if sys.stdin.readline().strip() != word:
            os._exit(3)                         # the parent is gone or gave up

    def disk_read():
        for line in Path("/proc/self/io").read_text().splitlines():
            if line.startswith("read_bytes:"):
                return int(line.split()[1])

    say("ready")
    wait_for("start")
    io0, cpu0, t0 = disk_read(), time.process_time(), time.perf_counter()
    loader = ml.MixtureLoader(spec["config"], dp_rank=spec["rank"], dp_world=spec["ranks"])
    t1 = time.perf_counter()
    loader.next()
    t2 = time.perf_counter()
    for _ in range(spec["batches"]):
        loader.next()
    t3 = time.perf_counter()
    out = {"init_s": t1 - t0, "first_batch_s": t2 - t1, "start_s": t2 - t0, **spent,
           "batch_ms": (t3 - t2) * 1000 / spec["batches"], "cpu_s": time.process_time() - cpu0,
           "disk_read_bytes": disk_read() - io0}
    say("done")
    wait_for("measure")                         # every rank is still alive: shared pages are counted once (Pss)
    smaps = dict(line.split(":", 1) for line in Path("/proc/self/smaps_rollup").read_text().splitlines()[1:])
    out.update({f"{k.lower()}_bytes": int(smaps[k].split()[0]) * 1024 for k in ("Rss", "Pss", "Pss_Anon", "Pss_File")})
    say("result", **out)
    wait_for("exit")
    loader.close()


# ---- the parent: one start on N ranks -------------------------------------------------------------------------------

def mem_available():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024


class Stopped(Exception):
    pass


def start_once(a, config, ranks, batches):
    """One start of the loader on `ranks` processes at once. Returns the numbers; raises Stopped with the reason."""
    env = {k: v for k, v in os.environ.items() if not k.startswith(("G6_", "V5_"))}
    env.update(OMP_NUM_THREADS="1", PYTHONDONTWRITEBYTECODE="1")
    inbox, procs, errs, readers = queue.Queue(), [], [], []
    deadline = time.monotonic() + a.timeout_min * 60
    low = [mem_available()]

    def reader(rank, stream):
        for line in stream:
            if line.startswith(MARK):
                inbox.put((rank, json.loads(line[len(MARK):])))

    def gather(kind):
        got = {}
        while len(got) < ranks:
            low[0] = min(low[0], mem_available())
            if low[0] < a.min_free_gb * GB:
                raise Stopped(f"free memory fell below {a.min_free_gb:g} GB")
            if time.monotonic() > deadline:
                raise Stopped(f"not finished after {a.timeout_min:g} minutes")
            try:
                rank, msg = inbox.get(timeout=0.05)
            except queue.Empty:
                dead = [r for r, p in enumerate(procs) if p.poll() is not None and r not in got]
                if dead and inbox.empty():
                    errs[dead[0]].seek(0)
                    raise Stopped(f"rank {dead[0]} ended with code {procs[dead[0]].returncode}: "
                                  f"{errs[dead[0]].read()[-1500:]}") from None
                continue
            if msg.pop("kind") != kind:
                raise Stopped(f"rank {rank} is out of step (expected {kind})")
            got[rank] = msg
        return [got[r] for r in range(ranks)]

    def tell(word):
        for p in procs:
            p.stdin.write(word + "\n")
            p.stdin.flush()

    try:
        for rank in range(ranks):
            spec = {"repo": str(a.repo), "config": config, "rank": rank, "ranks": ranks, "batches": batches}
            errs.append(tempfile.TemporaryFile("w+"))
            procs.append(subprocess.Popen([sys.executable, "-I", os.path.abspath(__file__), "--child", json.dumps(spec)],
                                          stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=errs[-1], text=True,
                                          env=env))
            readers.append(threading.Thread(target=reader, args=(rank, procs[-1].stdout), daemon=True))
            readers[-1].start()
        gather("ready")                         # imports are done: they are not part of the numbers
        before = low[0] = mem_available()
        t0 = time.perf_counter()
        tell("start")
        gather("done")
        wall = time.perf_counter() - t0
        tell("measure")
        per_rank = gather("result")
        tell("exit")
        for p in procs:
            p.wait(timeout=60)
    except (OSError, subprocess.TimeoutExpired) as e:       # a rank died between two messages, or did not leave
        raise Stopped(f"a rank ended early or hung: {type(e).__name__}: {e}") from None
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()
            p.wait()
        for t in readers:
            t.join(timeout=10)                  # the ranks are gone, so each reader is at the end of its stream
        for p in procs:
            for stream in (p.stdin, p.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        for f in errs:
            f.close()
    out = {"wall_s": wall, "node_peak_bytes": before - low[0]}
    for k in sorted({k for r in per_rank for k in r}):
        values = [r.get(k, 0.0) for r in per_rank]
        out[k + "_max"], out[k + "_sum"] = max(values), sum(values)
    return out


# ---- synthetic shards -----------------------------------------------------------------------------------------------

def write_set(folder, shards, docs, doc_tokens):
    """`shards` shards of `docs` documents of `doc_tokens` ids each (the EOS included). All hold the same bytes, so the
    sha256 is worked out once; the loader still reads and hashes every file."""
    import numpy as np

    folder.mkdir(parents=True)
    doc = np.append(np.arange(1, doc_tokens, dtype="<u4"), np.uint32(EOS)).astype("<u4")
    body = np.tile(doc, docs)
    header = np.zeros(HEADER_BYTES // 4, dtype="<i4")
    header[:3] = MAGIC, VERSION, len(body)
    header[3:11] = np.frombuffer(bytes.fromhex(DICTIONARY_SHA), dtype="<i4")
    h = hashlib.sha256(header.tobytes())
    h.update(body)
    index = folder / f"{PACK}-train-000000.idx.npy"
    np.save(index, np.arange(docs + 1, dtype=np.int64) * doc_tokens)
    index_bytes = index.read_bytes()
    index_sha = hashlib.sha256(index_bytes).hexdigest()
    for n in range(shards):
        sid = f"{PACK}-train-{n:06d}"
        with open(folder / f"{sid}.bin", "wb") as f:
            f.write(header.tobytes())
            f.write(body)
        if n:
            (folder / f"{sid}.idx.npy").write_bytes(index_bytes)
        (folder / f"{sid}.json").write_text(json.dumps({
            "schema_version": "shard-v1", "dataset_version": "loader_startup", "shard_id": sid, "token_dtype": "uint32",
            "payload_uri": f"{sid}.bin", "payload_sha256": h.hexdigest(), "payload_bytes": HEADER_BYTES + 4 * len(body),
            "index_uri": f"{sid}.idx.npy", "index_sha256": index_sha, "doc_count": docs, "token_count": len(body),
            "eos_token_id": EOS, "tokenizer_sha256": TOKENIZER_SHA, "dictionary_sha256": DICTIONARY_SHA,
            "encoder_sha256": ENCODER_SHA, "pack_id": PACK, "language": "en", "capability_lane": "english",
            "split": "train"}))
    os.sync()                                   # written pages can be dropped from memory only once they are on disk


def drop_from_memory(folder):
    """Ask the kernel to forget the files' pages, so the next read comes from the disk (no root needed)."""
    for path in folder.iterdir():
        fd = os.open(path, os.O_RDONLY)
        try:
            os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
        finally:
            os.close(fd)


def loader_config(repo, folder, cache, rows, seq_len, verify_threads=None):
    return {"seed": 1234,
            "shards": {"roots": [str(folder)], "split": "train", "tokenizer_sha256": TOKENIZER_SHA,
                       "dictionary_sha256": DICTIONARY_SHA, "eos_id": EOS, "bos_id": EOS, "pad_id": PAD,
                       "verify": "full", "missing": "error"},
            "stages": [{"from_batch": 0, "seq_len": seq_len, "rows": rows}],
            "weights": {"lanes": {"english": 1}, "always_on": []},
            "byte_table": str(repo / BYTE_TABLE),
            "packing": {"pool": 16, "always_on": {"min_windows": 64, "max_windows": 256, "span_batches": [2, 8],
                                                  "max_wait_batches": 2}},
            "runtime": {"snapshot_every": 64, "max_open_shards": 256, "resume_check_batches": 2,
                        "index_cache_dir": None if cache is None else str(cache),
                        **({} if verify_threads is None else {"verify_threads": verify_threads})}}


# ---- the plan -------------------------------------------------------------------------------------------------------

def make_plan(a):
    """[{set, shards, docs (per shard), doc_tokens, rows, seq_len, starts: [(name, cache, ranks, cold)]}]"""
    if a.smoke:
        a.ranks = min(a.ranks, 2)
        size = {"bytes": 4, "shard_tokens": 1 << 20, "docs": [100_000, 200_000], "shards": [20, 60]}
    else:
        size = {"bytes": max(1, round(a.bytes_gb * GB / (4 * FULL_SHARD_TOKENS))), "shard_tokens": FULL_SHARD_TOKENS,
                "docs": [int(m * 1e6) for m in a.docs_m], "shards": a.shards}
    n, plan = a.ranks, []
    if "bytes" in a.only:
        plan.append({"set": "bytes", "shards": size["bytes"], "docs": size["shard_tokens"] // 1000, "doc_tokens": 1000,
                     "rows": 4 * n, "seq_len": 4096,
                     "starts": [("no-cache", None, 1, True), ("no-cache", None, 1, False), ("no-cache", None, n, False),
                                ("empty-cache", "c", n, False), ("full-cache", "c", n, False)]})
    if "docs" in a.only:
        per_shard = FULL_SHARD_TOKENS // 5
        for docs in size["docs"]:
            shards = -(-docs // per_shard)
            plan.append({"set": "docs", "shards": shards, "docs": docs // shards, "doc_tokens": 5, "rows": n, "seq_len": 256,
                         "starts": [("no-cache", None, 1, False), ("no-cache", None, n, False),
                                    ("empty-cache", "one", 1, False), ("full-cache", "one", n, False),
                                    ("empty-cache", "all", n, False)]})
    if "shards" in a.only:
        for shards in size["shards"]:
            plan.append({"set": "shards", "shards": shards, "docs": 20, "doc_tokens": 1000, "rows": n, "seq_len": 4096,
                         "starts": [("no-cache", None, 1, False), ("empty-cache", "c", 1, False),
                                    ("full-cache", "c", n, False)]})
    return plan


def set_bytes(p):
    return p["shards"] * (HEADER_BYTES + 4 * p["docs"] * p["doc_tokens"] + 8 * p["docs"])


MEMORY_PER_DOC = 100                            # bytes per document and rank while the order is built: a guess, to skip
                                                # starts that would not fit; the summary has the measured number


def run_plan(a, plan, work, results):
    rows = []
    for p in plan:
        total_docs, payload = p["shards"] * p["docs"], p["shards"] * 4 * p["docs"] * p["doc_tokens"]
        free = shutil.disk_usage(work).free
        need = set_bytes(p) + 80 * total_docs + 2 * GB       # the shards, two index caches, and some room
        label = f"{p['set']}: {p['shards']:,} shards, {total_docs / 1e6:,.2f}M documents, {payload / GB:,.2f} GB"
        if free < need:
            print(f"SKIP {label}: needs {need / GB:.0f} GB of disk, {free / GB:.0f} GB are free", flush=True)
            continue
        print(f"\n{label}\n  writing the shards ...", flush=True)
        folder = work / "set"
        t = time.perf_counter()
        write_set(folder / "shards", p["shards"], p["docs"], p["doc_tokens"])
        print(f"  written in {time.perf_counter() - t:.0f} s", flush=True)
        failed = set()
        for start, cache, ranks, cold in p["starts"]:
            row = {"set": p["set"], "shards": p["shards"], "docs": total_docs, "payload_bytes": payload, "start": start,
                   "ranks": ranks, "cold": cold}
            builds = start != "full-cache"
            if start == "full-cache" and cache in failed:
                row["skipped"] = "the start that fills its cache did not finish"
            elif builds and ranks * total_docs * MEMORY_PER_DOC > 0.7 * mem_available():
                row["skipped"] = (f"{ranks} ranks x {total_docs / 1e6:.0f}M documents may not fit "
                                  f"{mem_available() / GB:.0f} GB of free memory")
            else:
                if cold:
                    drop_from_memory(folder / "shards")
                config = loader_config(a.repo, folder / "shards", cache and folder / f"cache-{cache}", p["rows"], p["seq_len"],
                                       a.verify_threads)
                try:
                    row.update(start_once(a, config, ranks, 20 if p["set"] == "bytes" else 2))
                except Stopped as e:
                    row["stopped"] = str(e)
            if "skipped" in row or "stopped" in row:
                failed.add(cache)
                print(f"  {start:<12}{ranks} rank(s): {'SKIPPED' if 'skipped' in row else 'STOPPED'}: "
                      f"{row.get('skipped') or row['stopped']}", flush=True)
            else:
                print(f"  {start:<12}{ranks} rank(s){' from disk' if cold else ''}: {row['start_s_max']:.1f} s to the first "
                      f"batch, {row['node_peak_bytes'] / GB:.2f} GB peak", flush=True)
            rows.append(row)
            with open(results, "a", encoding="utf-8") as f:
                f.write(json.dumps(row) + "\n")
        shutil.rmtree(folder)
    return rows


# ---- the summary ----------------------------------------------------------------------------------------------------

def line(rows, x, y):
    """Slope of y over x between the smallest and the largest finished set, or None with fewer than two."""
    points = sorted((r[x], r[y]) for r in rows)
    if len(points) < 2 or points[-1][0] == points[0][0]:
        return None
    return max(0.0, (points[-1][1] - points[0][1]) / (points[-1][0] - points[0][0]))


def hours(s):
    return f"{s / 3600:.1f} h" if s >= 3600 else f"{s / 60:.1f} min" if s >= 60 else f"{s:.1f} s"


def summary(a, rows):
    done = [r for r in rows if "start_s_max" in r]

    def pick(name, start, ranks=None, cold=False):
        return [r for r in done if r["set"] == name and r["start"] == start and r["cold"] == cold
                and (ranks is None or r["ranks"] == ranks)]

    out = ["# Loader start-up", "",
           f"Commit `{a.commit}`, {os.cpu_count()} CPUs, {a.memory_gb:.0f} GB RAM, {a.ranks} ranks"
           + (", SMOKE RUN: the sizes are too small for conclusions" if a.smoke else "") + ".", "",
           "Seconds are the slowest rank's. Peak memory is the fall in the machine's available memory, all ranks together.",
           "", "| Set | Shards | Documents | Payload | Start | Ranks | To first batch | Read and check shards | Document tables "
           "| Epoch order | Batch | Read from disk | Peak memory |", "|" + "---|" * 13]
    for r in rows:
        head = (f"| {r['set']} | {r['shards']:,} | {r['docs'] / 1e6:,.2f}M | {r['payload_bytes'] / GB:,.2f} GB | "
                f"{r['start']}{', from disk' if r['cold'] else ''} | {r['ranks']} | ")
        if "start_s_max" in r:
            out.append(head + f"{r['start_s_max']:.2f} s | {r['read_shards_s_max']:.2f} s | {r['doc_tables_s_max']:.2f} s | "
                       f"{r['epoch_order_s_max']:.2f} s | {r['batch_ms_max']:.1f} ms | {r['disk_read_bytes_sum'] / GB:.2f} GB | "
                       f"{r['node_peak_bytes'] / GB:.2f} GB |")
        else:
            why = r.get("skipped") or r["stopped"]
            out.append(head + f"{'skipped' if 'skipped' in r else 'stopped'}: {' '.join(why.split())[:200]} |" + " |" * 6)

    docs, shards = a.target_tokens / a.target_doc_tokens, a.target_tokens / FULL_SHARD_TOKENS
    payload = 4 * a.target_tokens
    out += ["", "## Straight-line projection to the full data", "",
            f"{a.target_tokens / 1e12:.2f}T tokens = {payload / 1e12:.1f} TB in {shards:,.0f} shards; {docs / 1e9:.1f}B documents "
            f"at an ASSUMED {a.target_doc_tokens:,} tokens each; {a.ranks} ranks on one node. Arithmetic, not a measurement: "
            "it takes every cost as a straight line, and this machine's disk and CPU.", ""]
    warm, cold = pick("bytes", "no-cache", a.ranks), pick("bytes", "no-cache", 1, cold=True)
    if warm:
        rate = warm[0]["payload_bytes"] / warm[0]["read_shards_s_max"]
        out.append(f"- **Hash every shard, every rank** (no cache, each start): {hours(payload / rate)} at {rate / GB:.2f} GB/s per "
                   "rank from memory. A disk must deliver that to every rank, or it takes longer.")
    if cold:
        rate = cold[0]["payload_bytes"] / cold[0]["read_shards_s_max"]
        out.append(f"- **One pass from this machine's disk:** {hours(payload / rate)} at {rate / GB:.2f} GB/s "
                   f"({cold[0]['disk_read_bytes_sum'] / GB:.2f} GB came from disk of {cold[0]['payload_bytes'] / GB:.2f} GB; "
                   "if it is much less, the read was partly from memory).")
    restart_shards = line(pick("shards", "full-cache"), "shards", "start_s_max")
    restart_docs = line(pick("docs", "full-cache"), "docs", "start_s_max")
    if restart_shards is not None and restart_docs is not None:
        out.append(f"- **Restart with a full cache:** {hours(restart_shards * shards + restart_docs * docs)} "
                   f"({restart_shards * 1000:.2f} ms per shard file and {restart_docs * 1e9:.0f} ns per document).")
    build = [{"docs": r["docs"], "s": r["doc_tables_s_max"] + r["epoch_order_s_max"]} for r in pick("docs", "no-cache", 1)]
    per_doc = line(build, "docs", "s")
    if per_doc is not None:
        out.append(f"- **Build the tables and the first epoch order:** {hours(per_doc * docs)} per rank ({per_doc * 1e9:.0f} ns per "
                   "document, as one pack; sorting grows a little faster than a straight line).")
    memory = line([{"docs": r["docs"], "b": r["node_peak_bytes"]} for r in pick("docs", "no-cache", 1)], "docs", "b")
    if memory is not None:
        out.append(f"- **Peak memory without a cache:** {memory * docs / GB:,.0f} GB per rank, {memory * docs * a.ranks / GB:,.0f} GB "
                   f"for {a.ranks} ranks ({memory:.0f} bytes per document and rank, if every pack were held at its peak at once).")
    held = line([{"docs": r["docs"], "b": r["pss_anon_bytes_sum"]} for r in pick("docs", "no-cache", 1)], "docs", "b")
    if held is not None:
        out.append(f"- **Memory held after the start, without a cache:** {held * docs / GB:,.0f} GB per rank, "
                   f"{held * docs * a.ranks / GB:,.0f} GB for {a.ranks} ranks ({held:.0f} bytes per document and rank).")
    out += ["", "Not covered: the download from S3, a store with `done/` markers (the loader also checks each marker's outputs), "
            "several packs, NVMe speed of the training node.", ""]
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--smoke", action="store_true", help="tiny sizes, 2 ranks: only to see that it works")
    ap.add_argument("--repo", type=Path, default=Path.cwd(), help="era-v5-lab checkout to measure (default: here)")
    ap.add_argument("--out", type=Path, default=Path("out/ec2/loader"), help="results folder (must not hold results yet)")
    ap.add_argument("--work", type=Path, default=Path.home() / "v5bench", help="where the shards are written, then deleted")
    ap.add_argument("--ranks", type=int, default=8)
    ap.add_argument("--only", nargs="+", choices=["bytes", "docs", "shards"], default=["bytes", "docs", "shards"])
    ap.add_argument("--verify-threads", type=lambda v: v if v == "auto" else int(v), help="runtime.verify_threads: a number or auto "
                    "(only a checkout that has the setting; default: the config has no such key)")
    ap.add_argument("--bytes-gb", type=float, default=8.0, help="payload of the bytes set (keep it under half the RAM)")
    ap.add_argument("--docs-m", type=float, nargs="+", default=[5, 20, 60], help="documents of the docs sets, in millions")
    ap.add_argument("--shards", type=int, nargs="+", default=[500, 2000], help="shard files of the shards sets")
    ap.add_argument("--timeout-min", type=float, default=15.0, help="longest one start may take")
    ap.add_argument("--min-free-gb", type=float, default=1.5, help="stop a start when free memory falls below this")
    ap.add_argument("--target-tokens", type=float, default=7.2858e12, help="unique tokens of the 10T caps file (15 Dec)")
    ap.add_argument("--target-doc-tokens", type=int, default=1000, help="an assumption: tokens per document")
    a = ap.parse_args()
    if a.child:
        return child(json.loads(a.child))
    a.repo, a.out, a.work = a.repo.resolve(), a.out.resolve(), a.work.resolve()
    for needed in ("teams/06-performance/dataio/mixture/loader.py", BYTE_TABLE):
        if not (a.repo / needed).is_file():
            ap.error(f"{needed} is not under {a.repo}: run from the repository root, or give --repo")
    if a.ranks < 1 or min(a.docs_m) <= 0 or min(a.shards) < 1:
        ap.error("--ranks, --docs-m and --shards must be above 0")
    results = a.out / "results.jsonl"
    if results.exists():
        ap.error(f"{results} exists: give another --out")
    a.commit = subprocess.run(["git", "-C", str(a.repo), "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True).stdout.strip() or "unknown"
    a.memory_gb = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / GB
    plan = make_plan(a)
    a.out.mkdir(parents=True, exist_ok=True)
    a.work.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="loader-startup-", dir=a.work))
    t0, rows = time.monotonic(), []
    try:
        rows = run_plan(a, plan, work, results)
    finally:
        shutil.rmtree(work, ignore_errors=True)
    text = summary(a, rows)
    (a.out / "summary.md").write_text(text, encoding="utf-8")
    print(f"\n{text}\n{hours(time.monotonic() - t0)} in all; results in {a.out}")
    return 1 if any("stopped" in r for r in rows) else 0


if __name__ == "__main__":
    sys.exit(main())
