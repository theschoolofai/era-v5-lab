#!/usr/bin/env python3
"""GGUF vocabulary for the final dictionary: every id the model can emit must decode to its row's bytes (G12).

    python tokenizer/gguf_vocab_rows.py check --gguf <model.gguf> --byte-table <plain byte table folder> \
        --forced-start 1131072 --forced 12 [--out <dir>]
    python tokenizer/gguf_vocab_rows.py stand-in --out <dir> --rows 1287967 --padded 1288064 --duplicates 85488 --forced-start 1131072
    python tokenizer/gguf_vocab_rows.py duplicate-texts --out <dir>     # llama.cpp's answer to a vocabulary with repeated texts

Why. Serving sends the encoder's ids (plan with Team 3, #1476) and turns generated ids back into text, so every id the model
can emit must give its row's bytes. The final dictionary (indic3, #1510) has 1,287,967 rows; 85,488 repeat the bytes of an
earlier row (duplicate_rows.tsv), 4 of them forced placeholder rows that the encoder writes for every masked "<EMAIL>"-style
string. Its tokenizer.json export (form A) holds one id per string, so the duplicates are not in it, and llama.cpp's
converter fills every id missing from tokenizer.json with "[PAD<i>]" as an UNUSED token (conversion/base.py, get_vocab_base).
llama.cpp's detokenize returns no bytes for an UNUSED token of a BPE vocabulary (src/llama-vocab.cpp, token_to_piece), so
those ids vanish from the text. Writing the rows' real bytes into the GGUF does not work either: llama.cpp b11669 refuses a
vocabulary in which two ids have the same text (GGML_ASSERT(id_to_token.size() == token_to_id.size()), llama-vocab.cpp:2544,
the process aborts; `duplicate-texts` shows it). The fix is on the serving side: a duplicate row has the same bytes as its
first row, so the client maps each duplicate id to duplicate_rows.tsv's first id before detokenizing (remap_ids), or decodes
with the byte table itself (decode_ids). llama-server's own text output drops those pieces, so a client reads the ids.

  check            detokenize every id of the GGUF through llama.cpp (llama-cpp-python, vocabulary only), as it is and after
                   remap_ids, and compare with the byte table; mismatches per class (base p1536 rows, units, the forced
                   rows at --forced-start, the extra rows after them, duplicate rows; padding ids are counted, not compared).
                   In indic3 the 12 forced rows are ids 1,131,072 to 1,131,083 and 156,883 extra Indic rows follow them
                   (Team 3's encoder checks, results_dict_indic3.md D7/D8; Team 1's audit of the final dictionary).
  stand-in         a stand-in dictionary in the plain byte table format (#1510: byte_table_lengths.u8, byte_table_bytes.bin,
                   byte_table_offsets.u32, byte_table.sha256, duplicate_rows.tsv) with the final dictionary's shape: the frozen
                   p1536 rows (ids 0..131071), seeded unit rows up to --forced-start, the 12 forced placeholders of #1510's
                   manifest there (<EMAIL>, <NAME>, " <EMAIL>", " <NAME>" repeat an earlier unit row, as in indic3), seeded
                   extra rows after them, duplicate rows, and a tiny llama GGUF whose vocabulary follows the converter's rule. The
                   real table is not public yet; `check` runs on it and on a real converted GGUF unchanged.
  duplicate-texts  a tiny GGUF in which one row's real bytes repeat another's text, loaded in a child process: the exit
                   status records llama.cpp's refusal.
Reports hold counts, ids and hashes, never text.
"""
from __future__ import annotations

import argparse, hashlib, json, sys, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
P1536 = REPO / "teams" / "03-tokenizer" / "release" / "tokenizer.json"
MANIFEST_1510 = REPO / "teams" / "04-ke2" / "tests" / "data" / "manifest_1510_indic3.json"
TABLE_FILES = ("byte_table_lengths.u8", "byte_table_bytes.bin", "byte_table_offsets.u32")
EOS = 130822
BASE_ROWS = 131072
PAD_PREFIX = "[PAD"
NORMAL, UNUSED, CONTROL = 1, 5, 3          # gguf TokenType values


def bytes_to_unicode() -> dict[int, str]:
    """GPT-2's byte-level alphabet: byte -> the character that stands for it (the inverse of gguf_roundtrip.byte_map)."""
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


B2U = bytes_to_unicode()
U2B = {c: b for b, c in B2U.items()}


def byte_level(data: bytes) -> str:
    return "".join(B2U[b] for b in data)


def from_byte_level(text: str) -> bytes | None:
    try:
        return bytes(U2B[c] for c in text)
    except KeyError:
        return None


def read_table(folder: Path) -> list[bytes]:
    """The rows of a plain byte table folder, offsets checked against lengths and bytes."""
    import numpy as np
    folder = Path(folder)
    lengths = np.fromfile(folder / TABLE_FILES[0], dtype=np.uint8)
    data = (folder / TABLE_FILES[1]).read_bytes()
    offsets = np.fromfile(folder / TABLE_FILES[2], dtype="<u4").astype(np.int64)
    if len(offsets) != len(lengths) + 1 or offsets[0] != 0 or offsets[-1] != len(data) or \
            not np.array_equal(np.diff(offsets), lengths.astype(np.int64)):
        raise SystemExit(f"{folder}: offsets do not agree with lengths and bytes")
    return [data[offsets[i]:offsets[i + 1]] for i in range(len(lengths))]


def read_duplicates(folder: Path) -> set[int]:
    path = Path(folder) / "duplicate_rows.tsv"
    if not path.exists():
        return set()
    rows = path.read_text(encoding="utf-8").splitlines()[1:]
    return {int(r.split("\t")[0]) for r in rows if r.strip()}


def classify(i: int, n_rows: int, duplicates: set[int], forced_start: int, n_forced: int) -> str:
    if i >= n_rows:
        return "padding"
    if forced_start <= i < forced_start + n_forced:
        return "forced"
    if i in duplicates:
        return "duplicate"
    return "base" if i < BASE_ROWS else "unit" if i < forced_start else "extra"


# ----------------------------------------------------------------------------------------------------------- check

def check(gguf: Path, folder: Path, forced_start: int, n_forced: int) -> dict:
    """llama.cpp's detokenize of every id against the table's bytes, mismatches per class."""
    from llama_cpp import Llama
    rows, duplicates, first = read_table(folder), read_duplicates(folder), first_ids(folder)
    t0 = time.time()
    llm = Llama(model_path=str(gguf), vocab_only=True, verbose=False)
    load_s = time.time() - t0
    n_vocab = llm.n_vocab()
    classes = ("base", "unit", "forced", "extra", "duplicate", "padding")
    out = {"n_vocab": n_vocab, "table_rows": len(rows), "load_s": round(load_s, 2),
           "ids": {c: 0 for c in classes}, "wrong": {c: 0 for c in classes}, "empty": {c: 0 for c in classes},
           "first_wrong": {c: [] for c in classes}, "wrong_after_remap": {c: 0 for c in classes}}
    if len(rows) > n_vocab:
        raise SystemExit(f"the table has {len(rows)} rows, the GGUF only {n_vocab} tokens")
    if not BASE_ROWS <= forced_start <= forced_start + n_forced <= len(rows):
        raise SystemExit(f"forced rows {forced_start}..{forced_start + n_forced - 1} are not inside the table's unit rows")
    t0 = time.time()
    for i in range(len(rows)):
        c = classify(i, len(rows), duplicates, forced_start, n_forced)
        out["ids"][c] += 1
        got = llm.detokenize([i], special=True)
        if got != rows[i]:
            out["wrong"][c] += 1
            out["empty"][c] += not got
            if len(out["first_wrong"][c]) < 5:
                out["first_wrong"][c].append(i)
            if llm.detokenize(remap_ids([i], first), special=True) != rows[i]:
                out["wrong_after_remap"][c] += 1
    out["ids"]["padding"] = n_vocab - len(rows)
    out["detokenize_s"] = round(time.time() - t0, 2)
    out["exact"] = not any(out["wrong"][c] for c in classes if c != "padding")
    out["exact_after_remap"] = not any(out["wrong_after_remap"][c] for c in classes if c != "padding")
    out["duplicate_rows_listed"] = len(first)
    out["forced_rows"] = [forced_start, forced_start + n_forced - 1]
    return out


# ---------------------------------------------------------------------------------------------- serving-side decode

def first_ids(folder: Path) -> dict[int, int]:
    """duplicate_rows.tsv as {duplicate id: the first id with the same bytes}."""
    path = Path(folder) / "duplicate_rows.tsv"
    out = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines()[1:]:
            if line.strip():
                i, first = line.split("\t")[:2]
                out[int(i)] = int(first)
    return out


def remap_ids(ids, first: dict[int, int]) -> list[int]:
    """The ids to give llama.cpp's detokenize: each duplicate row replaced by the first row with the same bytes."""
    return [first.get(int(i), int(i)) for i in ids]


def decode_ids(ids, rows: list[bytes]) -> bytes:
    """The bytes of generated ids, from the dictionary's byte table alone (no GGUF vocabulary involved)."""
    return b"".join(rows[int(i)] for i in ids)


# -------------------------------------------------------------------------------------------------------- stand-in

def p1536_rows(tok_json: Path = P1536) -> list[bytes]:
    """The frozen p1536 rows: vocabulary pieces in bytes, added tokens as their text."""
    t = json.loads(Path(tok_json).read_text(encoding="utf-8"))
    rows = [b""] * BASE_ROWS
    for text, i in t["model"]["vocab"].items():
        rows[i] = from_byte_level(text)
    for a in t["added_tokens"]:
        rows[a["id"]] = a["content"].encode("utf-8")
    return rows


def stand_in_rows(n_rows: int, n_duplicates: int, forced: list[str], forced_start: int,
                  seed: int = 0) -> tuple[list[bytes], set[int]]:
    """The final dictionary's shape: p1536 rows, seeded unique units (1 to 32 bytes, not always UTF-8) up to forced_start,
    the forced placeholders at forced_start, seeded extra rows after them, n_duplicates rows that repeat an earlier row's
    bytes. "<EMAIL>", "<NAME>", " <EMAIL>" and " <NAME>" also appear as unit rows earlier, so those 4 forced rows are
    duplicates (as in indic3: ids 1,131,072 / 075 / 078 / 081)."""
    import random
    rng = random.Random(seed)
    rows = p1536_rows()
    seen = set(rows)
    forced_end = forced_start + len(forced)
    repeated = [f for f in forced if f.strip() in ("<EMAIL>", "<NAME>")]
    early = {BASE_ROWS + 10 + k: f.encode() for k, f in enumerate(repeated)}
    pool = [i for i in range(BASE_ROWS + 1000, n_rows) if not forced_start <= i < forced_end]
    dup_at = set(rng.sample(pool, n_duplicates - len(repeated)))
    duplicates = set()
    for i in range(BASE_ROWS, n_rows):
        if forced_start <= i < forced_end:
            row = forced[i - forced_start].encode()
            if row in seen:
                duplicates.add(i)
        elif i in early:
            row = early[i]
        elif i in dup_at:
            row = rows[rng.randrange(0, i)]
            duplicates.add(i)
        else:
            while True:
                row = bytes(rng.randrange(256) for _ in range(rng.randint(1, 32)))
                if row not in seen and row:
                    break
        seen.add(row)
        rows.append(row)
    assert len(rows) == n_rows
    return rows, duplicates


def write_table(folder: Path, rows: list[bytes], duplicates: set[int]) -> str:
    """The plain byte table files, their byte_table.sha256 listing and duplicate_rows.tsv; returns the listing's sha256."""
    import numpy as np
    folder.mkdir(parents=True, exist_ok=True)
    lengths = np.array([len(r) for r in rows], dtype=np.uint8)
    offsets = np.concatenate([[0], np.cumsum(lengths, dtype=np.int64)]).astype("<u4")
    blobs = dict(zip(TABLE_FILES, (lengths.tobytes(), b"".join(rows), offsets.tobytes())))
    for name, blob in blobs.items():
        (folder / name).write_bytes(blob)
    listing = f"rows {len(rows)}\n" + "".join(f"{hashlib.sha256(blobs[n]).hexdigest()}  {n}\n" for n in TABLE_FILES)
    (folder / "byte_table.sha256").write_text(listing, encoding="ascii")
    first = {}
    lines = ["id\tfirst_id_with_same_bytes"]
    for i, r in enumerate(rows):
        if r in first and i in duplicates:
            lines.append(f"{i}\t{first[r]}")
        first.setdefault(r, i)
    (folder / "duplicate_rows.tsv").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return hashlib.sha256(listing.encode()).hexdigest()


def converter_tokens(rows: list[bytes], padded: int) -> tuple[list[str], list[int]]:
    """The GGUF vocabulary llama.cpp's converter writes from a form-A tokenizer.json: the first id of each distinct
    row's bytes in the byte-level alphabet (added p1536 tokens as CONTROL text), every other id "[PAD<i>]" UNUSED."""
    t = json.loads(P1536.read_text(encoding="utf-8"))
    control = {a["id"] for a in t["added_tokens"] if a["special"]}
    tokens, types, seen = [], [], set()
    for i in range(padded):
        row = rows[i] if i < len(rows) else None
        if row is None or row in seen:
            tokens.append(f"{PAD_PREFIX}{i}]"); types.append(UNUSED)
        elif i in control:
            tokens.append(row.decode("utf-8")); types.append(CONTROL)
        else:
            tokens.append(byte_level(row)); types.append(NORMAL)
        if row is not None:
            seen.add(row)
    return tokens, types


def write_tiny_gguf(path: Path, tokens: list[str], types: list[int], n_embd: int = 64, seed: int = 0) -> None:
    """A one-layer llama GGUF with random F16 weights and this vocabulary (p1536 merges, granite-embed-multi-97m pre)."""
    import numpy as np
    from gguf import GGUFWriter
    rng = np.random.default_rng(seed)
    t = json.loads(P1536.read_text(encoding="utf-8"))
    merges = [m if isinstance(m, str) else " ".join(m) for m in t["model"]["merges"]]
    w = GGUFWriter(str(path), arch="llama")
    n_vocab, ff, heads = len(tokens), 2 * n_embd, 2
    w.add_name("g12-vocab-stand-in"); w.add_context_length(256); w.add_embedding_length(n_embd)
    w.add_block_count(1); w.add_feed_forward_length(ff); w.add_head_count(heads); w.add_head_count_kv(heads)
    w.add_layer_norm_rms_eps(1e-5); w.add_rope_dimension_count(n_embd // heads); w.add_vocab_size(n_vocab)
    w.add_file_type(1)
    w.add_tokenizer_model("gpt2"); w.add_tokenizer_pre("granite-embed-multi-97m")
    w.add_token_list(tokens); w.add_token_types(types); w.add_token_merges(merges)
    w.add_bos_token_id(EOS); w.add_eos_token_id(EOS); w.add_add_bos_token(False)
    f16 = lambda *shape: (rng.standard_normal(shape) * 0.02).astype(np.float16)
    w.add_tensor("token_embd.weight", f16(n_vocab, n_embd))
    w.add_tensor("output_norm.weight", np.ones(n_embd, dtype=np.float32))
    w.add_tensor("output.weight", f16(n_vocab, n_embd))
    for name, shape in (("attn_norm", (n_embd,)), ("ffn_norm", (n_embd,))):
        w.add_tensor(f"blk.0.{name}.weight", np.ones(shape, dtype=np.float32))
    for name, shape in (("attn_q", (n_embd, n_embd)), ("attn_k", (n_embd, n_embd)), ("attn_v", (n_embd, n_embd)),
                        ("attn_output", (n_embd, n_embd)), ("ffn_gate", (ff, n_embd)), ("ffn_up", (ff, n_embd)),
                        ("ffn_down", (n_embd, ff))):
        w.add_tensor(f"blk.0.{name}.weight", f16(*shape))
    w.write_header_to_file(); w.write_kv_data_to_file(); w.write_tensors_to_file(); w.close()


def duplicate_texts(out: Path) -> dict:
    """A tiny GGUF in which row 131073 repeats row 131072's text, loaded by llama.cpp in a child process."""
    import subprocess
    rows = p1536_rows() + [b"\xe0\xa4\x95\xe0\xa4\xbe", b"\xe0\xa4\x95\xe0\xa4\xbe"]
    tokens, types = converter_tokens(rows, len(rows))
    tokens[-1], types[-1] = byte_level(rows[-1]), NORMAL          # the duplicate's real bytes instead of "[PAD<i>]"
    path = out / "duplicate_texts.gguf"
    write_tiny_gguf(path, tokens, types)
    # verbose=True: with verbose=False llama-cpp-python hides stderr, and with it the assertion line
    code = "from llama_cpp import Llama; Llama(model_path=%r, vocab_only=True, verbose=True); print('loaded')" % str(path)
    p = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
    assertion = next((l.split("/src/")[-1] for l in p.stderr.splitlines() if "GGML_ASSERT" in l), None)
    return {"returncode": p.returncode, "loaded": "loaded" in p.stdout, "assertion": assertion}


def stand_in(out: Path, n_rows: int, padded: int, n_duplicates: int, forced_start: int) -> dict:
    forced = json.loads(MANIFEST_1510.read_text(encoding="utf-8"))["forced_placeholders"]
    rows, duplicates = stand_in_rows(n_rows, n_duplicates, forced, forced_start)
    pin = write_table(out / "byte_table", rows, duplicates)
    tokens, types = converter_tokens(rows, padded)
    write_tiny_gguf(out / "converted.gguf", tokens, types)
    return {"rows": n_rows, "padded": padded, "duplicates": len(duplicates), "forced": len(forced),
            "forced_rows": [forced_start, forced_start + len(forced) - 1],
            "byte_table_sha256": pin, "unused_tokens": types.count(UNUSED)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check"); c.add_argument("--gguf", type=Path, required=True)
    c.add_argument("--byte-table", type=Path, required=True)
    c.add_argument("--forced-start", type=int, required=True, help="first forced row id (1131072 for indic3)")
    c.add_argument("--forced", type=int, required=True, help="number of forced rows (12 for indic3)")
    c.add_argument("--out", type=Path)
    d = sub.add_parser("duplicate-texts"); d.add_argument("--out", type=Path, required=True)
    s = sub.add_parser("stand-in"); s.add_argument("--out", type=Path, required=True)
    s.add_argument("--rows", type=int, required=True, help="rows of the dictionary (1287967 for indic3)")
    s.add_argument("--padded", type=int, required=True, help="vocabulary of the head (1288064 for indic3)")
    s.add_argument("--duplicates", type=int, required=True, help="rows repeating an earlier row's bytes (85488 for indic3)")
    s.add_argument("--forced-start", type=int, required=True, help="first forced row id (1131072 for indic3)")
    a = ap.parse_args(argv)
    if a.cmd == "check":
        r = check(a.gguf, a.byte_table, a.forced_start, a.forced)
        r["gguf_sha256"] = hashlib.sha256(Path(a.gguf).read_bytes()).hexdigest()
        print(json.dumps(r))
        if a.out:
            a.out.mkdir(parents=True, exist_ok=True)
            (a.out / f"gguf_vocab_rows_{Path(a.gguf).stem}.json").write_text(json.dumps(r, indent=1) + "\n", encoding="utf-8")
        return 0 if r["exact_after_remap"] else 1
    if a.cmd == "duplicate-texts":
        a.out.mkdir(parents=True, exist_ok=True)
        r = duplicate_texts(a.out)
        print(json.dumps(r))
        return 0 if not r["loaded"] else 1
    a.out.mkdir(parents=True, exist_ok=True)
    print(json.dumps(stand_in(a.out, a.rows, a.padded, a.duplicates, a.forced_start)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
