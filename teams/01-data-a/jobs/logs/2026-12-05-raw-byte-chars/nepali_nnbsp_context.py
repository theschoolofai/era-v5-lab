"""Read-only: what follows U+202F in IndicCorpV2's ne.txt (the same eight 1 MiB ranges as nepali_sample.py, cut to whole
lines). Prints counts only; no document text is printed or written.

  python3 -I -B nepali_nnbsp_context.py
"""
import json
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc

u = "https://huggingface.co/datasets/ai4bharat/IndicCorpV2/resolve/2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f/data/ne.txt"
size, step, lines = 14773136386, 14773136386 // 8, []
for k in range(8):
    req = urllib.request.Request(u, headers={"Range": f"bytes={k*step}-{k*step + 2**20 - 1}", "User-Agent": "era-v5-lab-count/1"})
    raw = urllib.request.urlopen(req, timeout=120).read()
    lines.extend(x for x in raw[raw.find(b"\n")+1: raw.rfind(b"\n")].decode("utf-8", errors="replace").split("\n") if x.strip())
arr = pa.array(lines, pa.large_string())
follow = {}
for cp in ["।", "॥", "?", "!", ",", ".", ":", ";", "”", "'", ")", "-"]:
    n = int(pc.sum(pc.count_substring(arr, " " + cp)).as_py() or 0)
    if n:
        follow[f"U+{ord(cp):04X}"] = n
before_letter = int(pc.sum(pc.count_substring_regex(arr, r"[\pL\pM]\x{202F}")).as_py() or 0)
print(json.dumps({"docs": len(lines), "nnbsp_followed_by": follow, "letter_then_nnbsp": before_letter}))
