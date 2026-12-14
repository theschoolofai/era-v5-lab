"""T03 for #1848: does the per-batch reply deadline cost encode time? CPU only. Needs: numpy (and Data A's pipeline).

Runs encoder v2 through Data A's UnitTokenizer on the text of every sample-1pct document (decoded through the plain byte
table), alternating no deadline and --timeout, --repeats times each, with --batch-mib sub-batches so every call starts
many timers. Prints each run's encode time, token count, round-trip flags and a sha256 of all ids, then the medians and
whether the ids were the same in every run. Counts and hashes only: no document text is printed.

  python3 teams/03-tokenizer/encoder_checks/time_reply_timeout.py --dictionary <indic3>/dictionary \
      --byte-table <indic3>/byte_table --encoder <indic3>/supertok_enc_v2_linux_x86_64 --sample-1pct <sample-1pct folder>
"""
import argparse
import glob
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "01-data-a" / "pipeline"))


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
    ap.add_argument("--dictionary", required=True)
    ap.add_argument("--byte-table", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--sample-1pct", required=True)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--batch-mib", type=int, default=4)
    ap.add_argument("--timeout", type=float, default=600)
    ap.add_argument("--repeats", type=int, default=3)
    a = ap.parse_args(argv)
    import tokenize_stage as ts

    dic = ts.Dictionary(a.dictionary, verify=True)
    texts = sample_texts(a.sample_1pct, ts.load_plain_byte_table(a.byte_table))
    print(f"documents {len(texts):,}, UTF-8 bytes {sum(len(t.encode('utf-8')) for t in texts):,}, "
          f"encoder sha256 {hashlib.sha256(open(a.encoder, 'rb').read()).hexdigest()[:16]}, threads {a.threads}, batch {a.batch_mib} MiB", flush=True)
    times, hashes = {None: [], a.timeout: []}, set()
    for rep in range(a.repeats):
        for timeout in (None, a.timeout):
            tk = ts.UnitTokenizer(dic, threads=a.threads, binary=a.encoder, rt_check=True, max_batch_bytes=a.batch_mib << 20,
                                  selfcheck=False, reply_timeout=timeout)
            t0 = time.perf_counter()
            docs = tk.encode_batch(texts)
            took = time.perf_counter() - t0
            tk.close()
            h = hashlib.sha256()
            for dc in docs:
                h.update(dc.ids.astype("<u4").tobytes())
            times[timeout].append(took)
            hashes.add(h.hexdigest())
            print(f"run {rep + 1} reply_timeout={timeout}: encode {took:.2f} s, tokens {sum(len(dc.ids) for dc in docs):,}, "
                  f"round-trip flags 0: {sum(not dc.rt_ok for dc in docs)}, ids sha256 {h.hexdigest()[:16]}", flush=True)
    for timeout, t in times.items():
        t = sorted(t)
        print(f"reply_timeout={timeout}: encode median {t[len(t) // 2]:.2f} s (min {t[0]:.2f}, max {t[-1]:.2f})")
    print(f"ids identical in all {2 * a.repeats} runs: {len(hashes) == 1}")
    return 0 if len(hashes) == 1 else 1


if __name__ == "__main__":
    sys.exit(main())
