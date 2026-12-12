"""T03 for #1854: does the round-trip share guard cost run time? CPU only. Needs: numpy, pyarrow, pytest (Data A's test helpers).

Builds a pipeline run with the test helpers (synthetic_run.make_run: cleaned parts, overlap, dedup, the stand-in F2) whose
documents are the text of sample-1pct, decoded through the plain byte table, in --parts parts of one pack. Then times one
run_shards.py run over it in dictionary mode with encoder v2, using the code of --data-a (a checkout of main, or of this
branch). Prints the wall time of run_shards.py alone, the parts' statuses, the tokens written and a sha256 of all shard
files. Counts and hashes only: no document text is printed.

  python3 teams/03-tokenizer/encoder_checks/time_roundtrip_guard.py --data-a <checkout>/teams/01-data-a \
      --dictionary <indic3>/dictionary --byte-table <indic3>/byte_table --encoder <indic3>/supertok_enc_v2_linux_x86_64 \
      --sample-1pct <sample-1pct folder> --work <empty folder>
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

DICTIONARY_SHA256 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"
V, EOS = 1_287_967, 130_822
PACK = {"language": "hi", "script": "Deva", "domain": "indic", "lane": "indic"}


def sample_texts(folder, rows):
    import numpy as np
    texts = []
    for j in sorted(glob.glob(os.path.join(folder, "**", "shards", "*.json"), recursive=True)):
        m = json.load(open(j, encoding="utf-8"))
        d = os.path.dirname(j)
        ids = np.fromfile(os.path.join(d, m["payload_uri"]), dtype="<u4")[256:]
        idx = np.load(os.path.join(d, m["index_uri"]))
        for s, e in zip(idx[:-1], idx[1:]):   # each document ends with its EOS: leave it out
            texts.append(b"".join(rows[int(i)] for i in ids[s:e - 1]).decode("utf-8"))
    return texts


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k in ("--data-a", "--dictionary", "--byte-table", "--encoder", "--sample-1pct", "--work"):
        ap.add_argument(k, required=True)
    ap.add_argument("--parts", type=int, default=4)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args(argv)
    data_a = Path(a.data_a).resolve()
    for sub in ("shards/tests", "pipeline/tests", "shards", "pipeline"):
        sys.path.insert(0, str(data_a / sub))
    import pytest
    import synthetic_run
    import run_shards as rs
    import tokenize_stage as ts

    texts = sample_texts(a.sample_1pct, ts.load_plain_byte_table(a.byte_table))
    n = -(-len(texts) // a.parts)
    parts = {("train", f"s1pct/part-{p:05d}.parquet"): [{"doc_id": f"s{p}_{k}", "text": t, "url": "", "lang_label": "hi", "pack_id": "s1pct"}
                                                        for k, t in enumerate(texts[p * n:(p + 1) * n])] for p in range(a.parts)}
    work = Path(a.work)
    mp = pytest.MonkeyPatch()
    run = synthetic_run.make_run(work / "pipeline", mp, parts)
    table = work / "pack_table.json"
    table.write_text(json.dumps({"packs": {"s1pct": PACK}}), encoding="utf-8")
    bpin = hashlib.sha256((Path(a.byte_table) / "byte_table.sha256").read_bytes()).hexdigest()
    out = work / "shards"
    cmd = ["--input", str(run / "final"), "--manifest", str(run / "pipeline_manifest.json"), "--dictionary", a.dictionary, "--encoder", a.encoder,
           "--byte-table", a.byte_table, "--byte-table-sha256", bpin, "--threads", str(a.threads), "--vocab-size", str(V), "--eos-id", str(EOS),
           "--tokenizer-sha256", DICTIONARY_SHA256, "--dataset-version", "timing", "--pack-table", str(table), "--out", str(out), "--in-process"]
    print(f"documents {len(texts):,} in {a.parts} parts, UTF-8 bytes {sum(len(t.encode('utf-8')) for t in texts):,}, "
          f"guard flag in this code: {'--max-roundtrip-share' in Path(rs.__file__).read_text(encoding='utf-8')}", flush=True)
    t0 = time.perf_counter()
    code = rs.main(cmd)
    took = time.perf_counter() - t0
    mp.undo()
    s = json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))
    statuses = sorted(e["status"] for e in s["parts"].values())
    manifests = [m for m in out.glob("s1pct-*.json") if not m.name.endswith(".quality_report.json")]
    tokens = sum(json.loads(m.read_text(encoding="utf-8"))["token_count"] for m in manifests)
    h = hashlib.sha256()
    for b in sorted(out.glob("*.bin")):
        h.update(b.read_bytes())
    print(f"run_shards.py exit {code}, wall {took:.2f} s, parts {statuses}, verified {s.get('verified')}, tokens {tokens:,}, "
          f"shards sha256 {h.hexdigest()[:16]}")
    return code


if __name__ == "__main__":
    sys.exit(main())
