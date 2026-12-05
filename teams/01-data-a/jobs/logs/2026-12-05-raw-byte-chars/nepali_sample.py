"""Read-only Nepali sample for #1463: U+202F, U+200B and C1 controls in ind-ne-fw2 (two row groups of the Hub Parquet, read
by HTTP range) and ind-ne-indiccorp (eight 1 MiB ranges of IndicCorpV2's ne.txt, cut to whole lines), and how each writes
the danda after a word (with U+202F, a space, a no-break space or nothing). Nothing is saved but the counts; no document
text is printed or written.

  python3 -I -B nepali_sample.py <out.json>
"""
import io
import json
import sys
import time
import urllib.request

import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

FW2 = ("HuggingFaceFW/fineweb-2", "af9c13333eb981300149d5ca60a8e9d659b276b9", "data/npi_Deva/train/000_00000.parquet", 4843391525)
IC = ("ai4bharat/IndicCorpV2", "2d7285e6ce14fdb3fb2449c9f89427b9f582ac3f", "data/ne.txt", 14773136386)
CAP = 150 * 2**20  # stop before downloading more than this
PATTERNS = {
    "nnbsp": r"\x{202F}",
    "nnbsp_between_letters": r"[\pL\pM]\x{202F}[\pL\pM]",
    "nnbsp_between_digits": r"[\pN]\x{202F}[\pN]",
    "nnbsp_before_punct": r"\x{202F}[\pP]",
    "zwsp": r"\x{200B}",
    "c1": r"[\x{80}-\x{9F}]",
    "zwnj": r"\x{200C}",
    "zwj": r"\x{200D}",
    # how the pack writes the danda after a word: letter + (U+202F | space | no-break space | nothing) + danda
    "danda_after_letter_nnbsp": r"[\pL\pM]\x{202F}\x{0964}",
    "danda_after_letter_space": r"[\pL\pM] \x{0964}",
    "danda_after_letter_nbsp": r"[\pL\pM]\x{00A0}\x{0964}",
    "danda_after_letter_none": r"[\pL\pM]\x{0964}",
}
fetched = 0


def url(hub, rev, path):
    return f"https://huggingface.co/datasets/{hub}/resolve/{rev}/{path}"


def get_range(u, start, end):
    global fetched
    if fetched + (end - start + 1) > CAP:
        raise RuntimeError(f"download cap reached at {fetched} bytes")
    req = urllib.request.Request(u, headers={"Range": f"bytes={start}-{end}", "User-Agent": "era-v5-lab-count/1"})
    with urllib.request.urlopen(req, timeout=120) as r:
        data = r.read()
    fetched += len(data)
    return data


class HTTPFile(io.RawIOBase):
    """A seekable read-only file over HTTP range requests, for pyarrow to read a Parquet footer and chosen column chunks."""

    def __init__(self, u, size):
        self.u, self.size, self.pos = u, size, 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def readinto(self, b):
        n = min(len(b), self.size - self.pos)
        if n <= 0:
            return 0
        data = get_range(self.u, self.pos, self.pos + n - 1)
        b[: len(data)] = data
        self.pos += len(data)
        return len(data)


def counts(arr):
    out = {"docs": len(arr)}
    for k, p in PATTERNS.items():
        n = pc.count_substring_regex(arr, p)
        out[k] = int(pc.sum(n).as_py() or 0)
        out[k + "_docs"] = int(pc.sum(pc.greater(n, 0)).as_py() or 0)
    return out


def fw2():
    f = io.BufferedReader(HTTPFile(url(*FW2[:3]), FW2[3]), buffer_size=4 * 2**20)
    pf = pq.ParquetFile(f)
    n = pf.metadata.num_row_groups
    groups = sorted({0, n // 2})
    texts = pa.concat_arrays([pf.read_row_group(g, columns=["text"]).column(0).combine_chunks() for g in groups])
    return {"row_groups_read": groups, "row_groups_in_file": n, "rows_in_file": pf.metadata.num_rows, **counts(texts)}


def indiccorp():
    u, size, step = url(*IC[:3]), IC[3], IC[3] // 8
    lines = []
    for k in range(8):
        start = k * step
        raw = get_range(u, start, start + 2**20 - 1)
        body = raw[raw.find(b"\n") + 1: raw.rfind(b"\n")]  # whole lines only
        lines.extend(x for x in body.decode("utf-8", errors="replace").split("\n") if x.strip())
    return {"ranges": 8, "range_bytes": 2**20, **counts(pa.array(lines, pa.large_string()))}


if __name__ == "__main__":
    t0 = time.monotonic()
    result = {"ind-ne-fw2": fw2(), "ind-ne-indiccorp": indiccorp()}
    result["meta"] = {"bytes_downloaded": fetched, "seconds": round(time.monotonic() - t0, 1), "fw2_revision": FW2[1][:8],
                      "indiccorp_revision": IC[1][:8]}
    with open(sys.argv[1], "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1)
    print(json.dumps(result))
