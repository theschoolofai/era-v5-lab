"""tokenizer.json for the DISTINCT row strings of a dictionary, plus the list of rows that repeat an earlier row's bytes. KE2, 6 Dec 2026.
usage:  export_tokenizer_json.py BYTE_TABLE_DIR BASE_TOKENIZER_P1536.json OUTDIR
A tokenizer.json holds one piece per string, so a row that repeats the bytes of an earlier row cannot have its own entry: those ids are listed in duplicate_rows.tsv (id, first id with the same bytes) and are NOT in the json.
Rule: ids 0..131071 as in the base file; every later row whose bytes are new becomes a vocabulary piece written in the byte-level alphabet (space byte 0x20 is U+0120), except the 12 forced rows (ids 1131072 and up),
which become added tokens whose content is the plain text (form B: ' <PHONE>' with an ordinary space; never U+0120 in an added token), flags false. The BPE merges of the base file are kept; new pieces have no merges (the encoder, not this file, defines the ids of a text)."""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from export_byte_table import load_byte_table

NG = 131072; FORCED0 = 1131072; NFORCED = 12


def byte_alphabet():
    bs = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256)); cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {b: chr(c) for b, c in zip(bs, cs)}


def main(tdir, base, out):
    rows = load_byte_table(tdir); V = len(rows); A = byte_alphabet(); os.makedirs(out, exist_ok=True)
    d = json.load(open(base, encoding="utf8")); vocab = d["model"]["vocab"]; assert len(vocab) <= NG
    first = {}; dups = []
    for i, b in enumerate(rows):
        if b in first: dups.append((i, first[b]))
        else: first[b] = i
    added = []; npieces = 0; nforced = 0
    for i in range(NG, V):
        if first[rows[i]] != i: continue
        if FORCED0 <= i < FORCED0 + NFORCED:
            added.append({"id": i, "content": rows[i].decode("utf-8"), "single_word": False, "lstrip": False, "rstrip": False, "normalized": False, "special": False}); nforced += 1
        else:
            vocab["".join(A[x] for x in rows[i])] = i; npieces += 1
    d["added_tokens"] = d["added_tokens"] + added
    json.dump(d, open(os.path.join(out, "tokenizer.json"), "w", encoding="utf8"), ensure_ascii=False, separators=(",", ":"))
    with open(os.path.join(out, "duplicate_rows.tsv"), "w") as f:
        f.write("id\tfirst_id_with_same_bytes\n")
        for i, j in dups: f.write(f"{i}\t{j}\n")
    print(f"rows {V}; distinct byte strings {len(first)}; vocabulary pieces added {npieces}; forced rows as added tokens {nforced}; duplicate rows listed {len(dups)}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
