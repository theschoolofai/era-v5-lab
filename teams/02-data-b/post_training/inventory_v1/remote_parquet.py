"""Read a few columns of a remote Parquet file with HTTP range requests (no full download).

Usage:
  python3 -I remote_parquet.py schema <url>
  python3 -I remote_parquet.py counts <url> <column>            # value counts of one column
  python3 -I remote_parquet.py nonempty <url> <col1,col2,...>   # rows with a non-empty value, per column
  python3 -I remote_parquet.py crosstab <url> <colA> <colB>     # counts of (A, B) pairs
Run with ARROW_DEFAULT_MEMORY_POOL=system. Prints counts only, never row text.
"""
import collections
import io
import sys
import urllib.request

import pyarrow.parquet as pq

UA = {"User-Agent": "era-lab-inventory/0.1"}


class HTTPRangeFile(io.RawIOBase):
    """Seekable read-only file over HTTP; fetches byte ranges in blocks of at least 1 MiB."""

    def __init__(self, url):
        req = urllib.request.Request(url, headers=dict(UA, Range="bytes=0-0"))
        with urllib.request.urlopen(req, timeout=120) as r:
            self.url = r.geturl()  # final URL after redirects
            self.size = int(r.headers["Content-Range"].split("/")[-1])
        self.pos, self.cache_start, self.cache = 0, 0, b""
        self.requests = 0

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else (self.pos + off if whence == 1 else self.size + off)
        return self.pos

    def _fetch(self, start, n):
        end = min(self.size, start + max(n, 1 << 20)) - 1
        req = urllib.request.Request(self.url, headers=dict(UA, Range=f"bytes={start}-{end}"))
        with urllib.request.urlopen(req, timeout=300) as r:
            self.cache, self.cache_start = r.read(), start
        self.requests += 1

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        if not (self.cache_start <= self.pos and self.pos + n <= self.cache_start + len(self.cache)):
            self._fetch(self.pos, n)
        i = self.pos - self.cache_start
        out = self.cache[i:i + n]
        self.pos += len(out)
        return out

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def open_pf(url):
    return pq.ParquetFile(HTTPRangeFile(url))


def main():
    cmd, url = sys.argv[1], sys.argv[2]
    pf = open_pf(url)
    md = pf.metadata
    if cmd == "schema":
        print("rows", md.num_rows, "row_groups", md.num_row_groups)
        print(pf.schema_arrow)
        return
    if cmd == "meta":  # footer only: per leaf column, null count (when stated) and compressed bytes
        agg = collections.defaultdict(lambda: [0, 0, True])
        for rg in range(md.num_row_groups):
            g = md.row_group(rg)
            for i in range(g.num_columns):
                c = g.column(i)
                a = agg[c.path_in_schema]
                a[1] += c.total_compressed_size
                if c.statistics is not None and c.statistics.has_null_count:
                    a[0] += c.statistics.null_count
                else:
                    a[2] = False
        print("rows", md.num_rows)
        for k, (nulls, size, ok) in agg.items():
            print(f"{k}\tnull_values={nulls if ok else 'n/a'}\tbytes={size}")
        return
    cols = sys.argv[3].split(",")
    if cmd == "crosstab":
        cols = [sys.argv[3], sys.argv[4]]
    ctr = collections.Counter()
    for rg in range(md.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        if cmd == "counts":
            ctr.update(t.column(cols[0]).to_pylist())
        elif cmd == "crosstab":
            ctr.update(zip(t.column(cols[0]).to_pylist(), t.column(cols[1]).to_pylist()))
        elif cmd == "nonempty":
            for c in cols:
                ctr[c] += sum(1 for v in t.column(c).to_pylist() if v not in (None, "", [], {}))
    print("rows", md.num_rows)
    for k, v in sorted(ctr.items(), key=lambda x: -x[1]):
        print(f"{v}\t{k}")


if __name__ == "__main__":
    main()
