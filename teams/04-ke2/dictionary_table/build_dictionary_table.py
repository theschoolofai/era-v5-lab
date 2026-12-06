#!/usr/bin/env python3
"""KE2's byte table for a dictionary package, built after the package is checked (T04, 6 Dec 2026).

    python teams/04-ke2/dictionary_table/build_dictionary_table.py --dictionary <unpacked package> --out <folder>

The final dictionary is v5p-top1m-indic3-forced6-2026-12-06 (TSAI's draft #1510; dictionary_sha256 12940dda…, 1,287,967
rows, EOS 130,822). Its archive waits for the licence check; this builder is ready for the day it is public, and is tested
on stand-ins of the same layout (make_stand_in_dictionary.py). The package, as #1510's package_dictionary.sh writes it:
MANIFEST.json, tokenizer_p1536.json, spec.json, golden/{golden_in.jsonl, golden_ids.sha256} and tables/{atoms.bin,
left.u32, right.u32, rowpos.u32, rules.u32, inv.u32, meta.json, uni.txt, units_bytes.pkl}.

Package checks, before anything is written. Each failure stops the build and names the file or the row:
  P1  MANIFEST.json's dictionary_sha256 is the sha256 of its canonical body (the manifest without dictionary_sha256 and
      built_with_encoder_sha256, as JSON with sorted keys and no spaces: this rule gives #1510's 12940dda… from #1510's
      docs/MANIFEST.json), and it is the one asked for (--expect-dictionary-sha256, default the final dictionary's).
  P2  every file the manifest lists is there, with its bytes and sha256.
  P3  tokenizer_p1536.json is the frozen p1536 tokenizer (e6b93a93…).
  P4  tables/meta.json: V is the manifest's vocab_size, NG is 131,072, the forced rows are the manifest's; inv.u32 is the
      identity of V ids (the id space is dictionary order, as make_dictionary_manifest.py requires).
  P5  tables/units_bytes.pkl is a list of V byte strings. It is read with an unpickler that refuses every class and
      function (only the codec call of an old pickle protocol is let through), so the file cannot run code here.
Row checks:
  R1  every row is 1 to P bytes (P = 32, the KAS head's MAX_POS: "no row is longer than 32 bytes", #1510);
  R2  the forced rows, ids NG + K to NG + K + 11 (K units from meta.json: 1,131,072 to 1,131,083), are the UTF-8 of the
      placeholders, in order.
Reported, not refused (the production head reads units_bytes.pkl, so the table follows it byte for byte):
  N1  rows 0 to 131,071 against KE2's frozen p1536 table (results/tables/p1536-s0/raw_table_P32.npz, the table of the bf16
      codes and of dry run 2): equal, or each difference counted, special tokens apart, with the first ids;
  N2  rows that are one zero byte (the package writes an empty row that way), and ids whose row is another id's row
      (they get the same KAS code), with how many of those are dictionary rows equal to a p1536 row;
  N3  the EOS row (130,822): whether it is <|endoftext|>, and how many other ids have the same bytes (they would get
      EOS's KAS code, so the head could not tell them from EOS).

Written:
  <out>/raw_table_P32.npz          ke2.tables.ByteTable, kind "raw": bytes uint8 (V, P), lengths int16 (V,), one row per id
                                   (no padding: the head pads V to 1,288,064). Its tokenizer_sha256 field holds the
                                   dictionary_sha256, so ByteTable.load(path, tokenizer_sha256=<dictionary_sha256>)
                                   accepts it only for that dictionary. It is loaded back and checked after it is written.
  <out>/dictionary_table.json      the checks, the counts, the table's content sha256 and the file's sha256.
"""

from __future__ import annotations

import argparse
import codecs
import hashlib
import io
import json
import pickle
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "src"))
from ke2.config import EOS_ID, EOS_TOKEN, FROZEN_TABLES_DIR, FROZEN_TOKENIZER_SHA256  # noqa: E402
from ke2.tables import ByteTable, _fill  # noqa: E402
from ke2.truncation import byte_truncate  # noqa: E402

FINAL_DICTIONARY_SHA256 = "12940ddad79d98e00068bdf351dbc34f73f44f40104ffba75be372df45189584"  # #1510
FINAL_VERSION = "v5p-top1m-indic3-forced6-2026-12-06"
NG = 131_072  # p1536 rows, ids 0..131,071, unchanged in the dictionary
POS_DIM = 32  # the KAS head's MAX_POS
HEAD_ROW_MULTIPLE = 128  # the head pads V to a multiple of 128 (1,287,967 -> 1,288,064)
UNHASHED = ("dictionary_sha256", "built_with_encoder_sha256")  # outside the canonical body (make_dictionary_manifest.py)


class PackageError(ValueError):
    """The package fails a check: nothing is written."""


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def manifest_digest(manifest: dict) -> str:
    """The dictionary_sha256 of a MANIFEST.json: the sha256 of the manifest without its unhashed keys, as JSON with sorted
    keys and no spaces. Reproduces 12940dda… from #1510's docs/MANIFEST.json."""
    body = {k: v for k, v in manifest.items() if k not in UNHASHED}
    return hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()


class _RowsOnly(pickle.Unpickler):
    """Lists and bytes only: every class or function a pickle names is refused, except the codec call that an old pickle
    protocol (2) uses to write bytes."""

    def find_class(self, module, name):
        if (module, name) == ("_codecs", "encode"):
            return codecs.encode
        raise PackageError(f"tables/units_bytes.pkl names {module}.{name}: only a list of byte strings is allowed")


def load_rows(path: Path) -> list[bytes]:
    rows = _RowsOnly(io.BytesIO(path.read_bytes())).load()
    if not isinstance(rows, list) or not all(type(r) is bytes for r in rows):
        raise PackageError("tables/units_bytes.pkl is not a list of byte strings")
    return rows


def check_package(root: Path, expect_sha256: str | None) -> dict:
    """P1 to P4; returns the manifest, meta.json and the checks passed."""
    try:
        manifest = json.loads((root / "MANIFEST.json").read_text(encoding="utf-8"))
    except (OSError, ValueError) as err:
        raise PackageError(f"MANIFEST.json: {err}") from None
    digest = manifest_digest(manifest)
    if manifest.get("dictionary_sha256") != digest:
        raise PackageError(f"MANIFEST.json: dictionary_sha256 {str(manifest.get('dictionary_sha256'))[:12]}… is not the "
                           f"sha256 of its body ({digest[:12]}…)")
    if expect_sha256 and digest != expect_sha256:
        raise PackageError(f"dictionary_sha256 {digest[:12]}…, expected {expect_sha256[:12]}…")
    for rel, want in sorted(manifest.get("files", {}).items()):
        p = root / rel
        if not p.is_file():
            raise PackageError(f"{rel}: listed in MANIFEST.json, not in the package")
        if p.stat().st_size != want["bytes"] or sha256_file(p) != want["sha256"]:
            raise PackageError(f"{rel}: bytes or sha256 differ from MANIFEST.json")
    for rel in ("tokenizer_p1536.json", "tables/meta.json", "tables/inv.u32", "tables/units_bytes.pkl"):
        if rel not in manifest.get("files", {}):
            raise PackageError(f"{rel}: not listed in MANIFEST.json")
    if manifest["files"]["tokenizer_p1536.json"]["sha256"] != FROZEN_TOKENIZER_SHA256:
        raise PackageError("tokenizer_p1536.json is not the frozen p1536 tokenizer")
    meta = json.loads((root / "tables/meta.json").read_text(encoding="utf-8"))
    V = int(manifest["vocab_size"])
    if int(meta.get("V", -1)) != V or int(meta.get("NG", -1)) != NG:
        raise PackageError(f"tables/meta.json: V {meta.get('V')} and NG {meta.get('NG')}, expected {V:,} and {NG:,}")
    if list(meta.get("forced", [])) != list(manifest.get("forced_placeholders", [])):
        raise PackageError("tables/meta.json: the forced rows differ from MANIFEST.json's forced_placeholders")
    if int(manifest.get("eos_token_id", -1)) != EOS_ID:
        raise PackageError(f"MANIFEST.json: eos_token_id {manifest.get('eos_token_id')}, expected {EOS_ID:,}")
    inv = np.fromfile(root / "tables/inv.u32", dtype="<u4")
    if len(inv) != V or not np.array_equal(inv, np.arange(V, dtype=np.uint32)):
        raise PackageError(f"tables/inv.u32: not the identity of {V:,} ids (the id space must be dictionary order)")
    return {"manifest": manifest, "meta": meta, "V": V}


def check_rows(rows: list[bytes], meta: dict, forced: list[str], pos_dim: int) -> dict:
    """R1 to R3; returns where the forced rows are."""
    V = int(meta["V"])
    if len(rows) != V:
        raise PackageError(f"tables/units_bytes.pkl has {len(rows):,} rows, meta.json V is {V:,}")
    bad = next((i for i, r in enumerate(rows) if not 1 <= len(r) <= pos_dim), None)
    if bad is not None:
        raise PackageError(f"row {bad:,} has {len(rows[bad])} bytes; every row must have 1 to {pos_dim}")
    k = int(meta.get("K", 1_000_000))
    first_forced = NG + k
    want = [t.encode("utf-8") for t in forced]
    got = rows[first_forced:first_forced + len(want)]
    if got != want:
        j = next((j for j, (x, y) in enumerate(zip(got, want, strict=False)) if x != y), len(got))
        raise PackageError(f"forced row {first_forced + j:,} is {got[j] if j < len(got) else None!r}, expected {want[j]!r}")
    return {"units": k, "forced_ids": [first_forced, first_forced + len(want) - 1],
            "extra_rows": V - first_forced - len(want)}


def compare_with_frozen(rows: list[bytes], root: Path, frozen_path: Path) -> dict:
    """N1: rows 0..131,071 against KE2's frozen p1536 table."""
    frozen = ByteTable.load(frozen_path, tokenizer_sha256=FROZEN_TOKENIZER_SHA256)
    tok = json.loads((root / "tokenizer_p1536.json").read_text(encoding="utf-8"))
    special = {a["id"] for a in tok.get("added_tokens", []) if a.get("special")}
    differ = [i for i in range(NG) if rows[i] != frozen.row(i)]
    return {"frozen_table": frozen_path.name, "frozen_table_sha256": frozen.sha256(), "equal": NG - len(differ),
            "differ": len(differ), "differ_special": sum(i in special for i in differ),
            "first_differences": [{"id": i, "package": rows[i].hex(" "), "frozen": frozen.row(i).hex(" "),
                                   "special": i in special} for i in differ[:10]]}


def shared_rows(rows: list[bytes]) -> dict:
    """N2 and N3: one-zero-byte rows, ids whose bytes are another id's, and the EOS row."""
    count = Counter(rows)
    shared = {b for b, c in count.items() if c > 1}
    in_base = {rows[i] for i in range(NG) if rows[i] in shared}
    cross = sum(1 for i in range(NG, len(rows)) if rows[i] in in_base)
    eos = rows[EOS_ID]
    return {"zero_byte_rows": count.get(b"\x00", 0), "unique_rows": len(count),
            "ids_sharing_a_row": sum(count[b] for b in shared),
            "dictionary_rows_equal_to_a_p1536_row": cross,
            "eos_row": {"id": EOS_ID, "bytes": eos.hex(" "), "is_endoftext": eos == EOS_TOKEN.encode(),
                        "other_ids_with_the_same_row": count[eos] - 1}}


def build(root, out, expect_sha256: str | None = FINAL_DICTIONARY_SHA256, pos_dim: int = POS_DIM,
          frozen_path: Path | None = None) -> dict:
    """Check the package, build and write the table and its record; returns the record."""
    t0 = time.perf_counter()
    root, out = Path(root), Path(out)
    pkg = check_package(root, expect_sha256)
    manifest, meta, V = pkg["manifest"], pkg["meta"], pkg["V"]
    rows = load_rows(root / "tables/units_bytes.pkl")
    layout = check_rows(rows, meta, manifest["forced_placeholders"], pos_dim)
    frozen = compare_with_frozen(rows, root, frozen_path or FROZEN_TABLES_DIR / f"raw_table_P{pos_dim}.npz")
    shared = shared_rows(rows)
    dsha = manifest["dictionary_sha256"]
    table = _fill(rows, V, pos_dim, "raw", byte_truncate, strict=True, tokenizer_sha256=dsha)
    if table.n_truncated or table.n_empty_rows:
        raise PackageError(f"{table.n_truncated} truncated and {table.n_empty_rows} empty rows")  # R1 makes this unreachable
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"raw_table_P{pos_dim}.npz"
    digest = table.save(path)
    again = ByteTable.load(path, tokenizer_sha256=dsha)  # the content hash and the binding, as a reader checks them
    if again.vocab_size != V or any(again.row(i) != rows[i] for i in range(V)):
        raise PackageError(f"{path.name}: the table read back is not the package's rows")
    lengths = np.bincount(table.lengths, minlength=pos_dim + 1)
    record = {
        "dictionary_version": manifest.get("dictionary_version"),
        "dictionary_sha256": dsha,
        "dictionary_sha256_is_the_final_dictionarys": dsha == FINAL_DICTIONARY_SHA256,
        "vocab_size": V,
        "head_rows": -(-V // HEAD_ROW_MULTIPLE) * HEAD_ROW_MULTIPLE,
        "layout": {"p1536_rows": [0, NG - 1], "unit_rows": [NG, NG + layout["units"] - 1], "forced_rows": layout["forced_ids"],
                   "extra_rows": [layout["forced_ids"][1] + 1, V - 1] if layout["extra_rows"] else None,
                   "extra_row_count": layout["extra_rows"]},
        "checks": {"P1 dictionary_sha256 is the sha256 of the manifest body" + (", and the one asked for" if expect_sha256
                                                                               else ""): True,
                   "P2 every listed file has its bytes and sha256": len(manifest["files"]),
                   "P3 tokenizer_p1536.json is the frozen p1536": True,
                   "P4 meta.json V, NG and forced rows; inv.u32 is the identity": True,
                   "P5 units_bytes.pkl is a list of byte strings (no class or function)": True,
                   f"R1 every row is 1 to {pos_dim} bytes": True,
                   "R2 the forced rows are the placeholders' UTF-8": True},
        "p1536_rows_against_the_frozen_table": frozen,
        "shared_rows": shared,
        "row_lengths": {str(n): int(c) for n, c in enumerate(lengths) if c},
        "table": {"file": path.name, "kind": table.kind, "pos_dim": pos_dim, "shape": list(table.bytes.shape),
                  "content_sha256": digest, "file_sha256": sha256_file(path), "bound_to": "dictionary_sha256"},
        "code_sha256": {n: sha256_file(HERE / n) for n in ("build_dictionary_table.py",)},
        "seconds": round(time.perf_counter() - t0, 1),
    }
    (out / "dictionary_table.json").write_text(json.dumps(record, indent=1) + "\n", encoding="utf-8", newline="\n")
    return record


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dictionary", type=Path, required=True, help="the unpacked dictionary package (MANIFEST.json, tables/)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--expect-dictionary-sha256", default=FINAL_DICTIONARY_SHA256,
                    help="the dictionary_sha256 the package must have (default: the final dictionary's, #1510); "
                         "'any' checks only that the manifest is consistent (stand-ins)")
    ap.add_argument("--pos-dim", type=int, default=POS_DIM)
    a = ap.parse_args(argv)
    try:
        rec = build(a.dictionary, a.out, None if a.expect_dictionary_sha256 == "any" else a.expect_dictionary_sha256,
                    a.pos_dim)
    except (PackageError, OSError, ValueError, pickle.UnpicklingError) as err:
        print(f"build_dictionary_table: {err}", file=sys.stderr)
        return 1
    f = rec["p1536_rows_against_the_frozen_table"]
    print(f"{rec['dictionary_version']} ({rec['dictionary_sha256'][:12]}…): {rec['vocab_size']:,} rows (head "
          f"{rec['head_rows']:,}); table {rec['table']['content_sha256'][:12]}…; p1536 rows equal to the frozen table "
          f"{f['equal']:,}, differ {f['differ']:,} ({f['differ_special']} special); ids sharing a row "
          f"{rec['shared_rows']['ids_sharing_a_row']:,}; EOS row shared with "
          f"{rec['shared_rows']['eos_row']['other_ids_with_the_same_row']} other ids; {rec['seconds']} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
