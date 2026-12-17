"""Exact-bytes table of every row id of a dictionary, in a plain format (no pickle). KE2, 6 Dec 2026.
usage:  export_byte_table.py UNITS_BYTES.pkl OUTDIR      (the pickle is the internal build file and is read once, here, by the build host)
writes: byte_table_lengths.u8   V bytes, the length of every row (1 to 32)
        byte_table_bytes.bin    the row bytes back to back in id order (sum of the lengths)
        byte_table_offsets.u32  V + 1 little-endian uint32, row i is bytes[offsets[i]:offsets[i+1]]
        byte_table.sha256       sha256 of the three files and V
Readers use load_byte_table(OUTDIR) below; the head's own layout (row_bytes + lengths) is the first two files."""
import hashlib, os, pickle, sys
import numpy as np


def load_byte_table(d):
    """-> list of bytes, one per id. numpy only, no pickle."""
    ln = np.fromfile(os.path.join(d, "byte_table_lengths.u8"), np.uint8)
    off = np.fromfile(os.path.join(d, "byte_table_offsets.u32"), "<u4")
    data = open(os.path.join(d, "byte_table_bytes.bin"), "rb").read()
    assert len(off) == len(ln) + 1 and int(off[-1]) == len(data) and (np.diff(off.astype(np.int64)) == ln).all(), "inconsistent byte table"
    return [data[off[i]:off[i + 1]] for i in range(len(ln))]


def main(pkl, out):
    rows = pickle.load(open(pkl, "rb")); V = len(rows); os.makedirs(out, exist_ok=True)
    ln = np.array([len(b) for b in rows], np.uint8); assert int(ln.min()) >= 1 and int(ln.max()) <= 32
    off = np.zeros(V + 1, "<u4"); off[1:] = np.cumsum(ln.astype(np.uint64)).astype("<u4")
    ln.tofile(os.path.join(out, "byte_table_lengths.u8")); off.tofile(os.path.join(out, "byte_table_offsets.u32"))
    open(os.path.join(out, "byte_table_bytes.bin"), "wb").write(b"".join(rows))
    sha = {n: hashlib.sha256(open(os.path.join(out, n), "rb").read()).hexdigest() for n in ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")}
    with open(os.path.join(out, "byte_table.sha256"), "w") as f:
        f.write(f"rows {V}\n")
        for n, h in sha.items(): f.write(f"{h}  {n}\n")
    back = load_byte_table(out); assert back == rows, "round trip mismatch"
    print(f"wrote {V} rows, {int(off[-1])} bytes; round trip equal; sha256:"); [print(f"  {h}  {n}") for n, h in sha.items()]


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
