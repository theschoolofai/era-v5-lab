"""The role-aware checks for post-training shards (SFT, RL prompt pools, DPO): the part that check_shard.py,
check_dictionary_shard.py and verify_shards.py share when they are given --role.

A post-training shard is a Team 1 shard (<id>.bin, <id>.idx.npy, <id>.docs.parquet, <id>.json) plus a loss mask,
<id>.mask (teams/10-post-training/docs/post_training_shard_spec_v1.md, #2088). Its manifest has a `role`; a pretraining
manifest has none. The three checkers fault a chat row for the same reason, a special id inside a document, so the
decision (Data A lead, #2088) is one opt-in flag in each, backed by one set of checks, not three copies that drift:

  - Flag off (the default): nothing about the pretraining checks changes. A manifest that names any reserved key (`role`,
    `mask_uri`, `mask_sha256`: the keys the mixture loader refuses, #2379 and #2391) is refused with one row that says so and
    names the keys found, instead of failing on pretraining fields it does not have.
  - Flag on (--role): the shard is checked here, and a manifest that names none of the reserved keys is refused. One that names
    a mask key and no valid `role` is a post-training manifest and fails on its role, by name.

What the flag-on checks hold to (each is a row, so a failure names itself):
  - the EOS ends every document and occurs nowhere else; a special id inside a document is allowed only if it is in the
    allow-list, and the allow-list is DERIVED here from the tokenizer.json given, never read from the file under check:
    the eight chat markers by string (CHAT_MARKERS, sft/sft_mix_proposal.md line 23) plus the EOS, ids resolved from the
    tokenizer. The manifest's `allowed_special_ids` must equal it, so a manifest that lists one more id is refused.
  - the loss mask: the file's header, its token count, its binding to this payload (header slots 3-10 are the sha256 of the
    .bin's tokens, recomputed here, so a mask cannot be paired with other tokens), zero bits past the last token, the first
    token of every document untrained, the per-role rule (a prompt pool trains nothing; SFT and DPO documents train
    something), and the per-document and total trained counts against .docs.parquet and the manifest.
  - the hashes the manifest records for every file it names.
  - the header pin of the .bin: the caller says what slots 3-10 must hold (the tokenizer's sha256, or a dictionary's), so
    the legacy p1536 path and the dictionary path stay two paths.

Like check_shard.py it imports nothing from shards/, pipeline/ or Team 10, reads the .bin in fixed-size chunks, and prints
ids, counts and hashes only, never text. Needs numpy, and pyarrow for the .docs.parquet.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

PASS, FAIL, NOT_CHECKED = "PASS", "FAIL", "NOT CHECKED"
ROLES = ("sft", "rl_prompt", "dpo_chosen", "dpo_rejected")
PROMPT_ROLES = ("rl_prompt",)  # nothing in a prompt is trained
# The chat markers a post-training document may hold, by string (the ids are the tokenizer's). sft/sft_mix_proposal.md line 23.
CHAT_MARKERS = ("<|im_start|>", "<|im_end|>", "<|think|>", "<|/think|>", "<|tool_call|>", "<|/tool_call|>",
                "<|tool_result|>", "<|/tool_result|>")
BIN_MAGIC, BIN_VERSION = 20261025, 2
MASK_MAGIC, MASK_VERSION = 20261026, 1
HEADER_BYTES = 1024
CHUNK = 1 << 22  # tokens read at a time from the .bin
SCHEMA, FORMAT, TOKEN_DTYPE = "shard-v1", "brahmic_u32_v2+doc_index", "uint32"
SPLITS = ("train", "validation")
DIFFER = "differ"  # what a hash row observes when it fails; a row that passes shows what it was held to


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


# The manifest keys a pretraining shard never has and a post-training one does (teams/01-data-a/docs: shard-format reserved keys, #2391). The mixture
# loader (teams/06-performance/dataio/mixture/shards.py POST_TRAINING_KEYS, #2379) refuses a shard that names ANY of them, so the three checkers decide
# the same way: a manifest with one of them is a post-training manifest, with or without `role` (Team 1's note and Data A's review on #2359).
POST_TRAINING_KEYS = ("role", "mask_uri", "mask_sha256")


def reserved_keys(manifest):
    """The reserved post-training keys a manifest names, in the loader's order (empty for a pretraining manifest or anything that is not an object)."""
    return [k for k in POST_TRAINING_KEYS if k in manifest] if isinstance(manifest, dict) else []


def is_post_training(manifest):
    """A manifest is a post-training one when it names any reserved key (`role`, `mask_uri`, `mask_sha256`): the loader's rule. Pretraining manifests have none (the template has none)."""
    return bool(reserved_keys(manifest))


def keys_text(manifest):
    """What a diagnostic says about the reserved keys: which ones the manifest names, and its role (or that it has none)."""
    keys = reserved_keys(manifest)
    role = f"role {manifest['role']!r}" if "role" in keys else "no role"
    return f"{role}; reserved key{'s' if len(keys) != 1 else ''} named: {', '.join(keys)}"


def refusal_rows(manifest):
    """The one row a checker gives, flag off, to a post-training manifest (empty list for a pretraining one). It names the reserved keys found."""
    if not is_post_training(manifest):
        return []
    return [{"check": "manifest is a pretraining manifest (it has no role)", "status": FAIL, "expected": "no role, mask_uri or mask_sha256",
             "observed": f"{keys_text(manifest)}: a post-training shard is checked with --role"}]


def no_role_rows():
    """The one row a checker gives, flag on, to a manifest with no role."""
    return [{"check": "manifest has a role (--role)", "status": FAIL, "expected": "one of " + ", ".join(ROLES),
             "observed": "no role and none of " + ", ".join(POST_TRAINING_KEYS[1:]) + ": a pretraining shard is checked without --role"}]


def tokenizer_ids(tokenizer_json):
    """({content: id} of the added tokens, the ids of those marked special) of a tokenizer.json."""
    data = json.loads(Path(tokenizer_json).read_text(encoding="utf-8"))
    added = data.get("added_tokens", [])
    return {t["content"]: t["id"] for t in added}, {t["id"] for t in added if t.get("special")}


def derive_allowed(tokenizer_json, eos_id):
    """The ids a document may hold besides ordinary ones: the CHAT_MARKERS and the EOS, resolved from the tokenizer given.
    A ValueError names a marker the tokenizer lacks or does not mark special (then no shard of it can be checked)."""
    named, specials = tokenizer_ids(tokenizer_json)
    out = {int(eos_id)}
    for marker in CHAT_MARKERS:
        if marker not in named:
            raise ValueError(f"{Path(tokenizer_json).name}: no added token {marker!r}")
        if named[marker] not in specials:
            raise ValueError(f"{Path(tokenizer_json).name}: {marker!r} is not marked special")
        out.add(named[marker])
    return sorted(out)


def trained_per_document(bits, idx):
    """The set bits of each document: int64 sums over groups of whole documents of at most CHUNK tokens (a document longer than CHUNK is
    a group of its own), so the 8-byte-per-bit copy numpy makes is 8 x CHUNK bytes and not 8 x the shard (512 MiB at 2^26 tokens)."""
    out = np.empty(len(idx) - 1, dtype=np.int64)
    first = 0
    while first < len(out):
        last = max(int(np.searchsorted(idx, idx[first] + CHUNK, side="right")) - 1, first + 1)
        lo, hi = int(idx[first]), int(idx[last])
        out[first:last] = np.add.reduceat(bits[lo:hi].astype(np.int64), idx[first:last] - lo)
        first = last
    return out


def run_checks(folder, shard_id, tokenizer_json, *, eos_id, vocab_size, header_sha256, frozen=None, require_files=True):
    """Return a list of {check, status, expected, observed} for one post-training shard.

    tokenizer_json: the tokenizer.json the shard was made with (the allow-list and the special ids come from it).
    eos_id, vocab_size: the EOS and vocabulary the shard must have (the caller's frozen values: p1536's, or a dictionary's).
    header_sha256: the 64 hex characters slots 3-10 of the .bin must hold (the tokenizer's, or a dictionary's).
    frozen: optional {tokenizer sha256: name}; the manifest's tokenizer_sha256 must be one of them.
    require_files: a missing file is a FAIL (folder audits); False makes it NOT CHECKED (a partial bundle of one shard)."""
    folder = Path(folder)
    rows = []

    def check(name, ok, expected="", observed=""):
        status = PASS if ok is True else FAIL if ok is False else NOT_CHECKED
        if ok is True and observed == DIFFER:
            observed = expected
        rows.append({"check": name, "status": status, "expected": str(expected), "observed": str(observed)})

    def missing(name):
        check(name, False if require_files else None, "the file", "not present")

    def shown(want, got):  # in full when they differ (a one-bit change can be past the 16th character), else the first 16
        return (str(want)[:16], str(got)[:16]) if want == got else (str(want), str(got))

    m = json.loads((folder / f"{shard_id}.json").read_text())
    role = m.get("role")
    check("role is sft, rl_prompt, dpo_chosen or dpo_rejected", role in ROLES, "|".join(ROLES),
          role if "role" in m else f"no role ({keys_text(m)})")                     # a manifest that names a mask and no role is post-training, and has no valid role
    for field, want in (("schema_version", SCHEMA), ("format", FORMAT), ("token_dtype", TOKEN_DTYPE),
                        ("eos_token_id", int(eos_id)), ("eos_id", int(eos_id)), ("vocab_size", int(vocab_size))):
        check(field, m.get(field) == want and not isinstance(m.get(field), bool), want, m.get(field))
    check("shard_id", m.get("shard_id") == shard_id, shard_id, m.get("shard_id"))
    check("split is train or validation", m.get("split") in SPLITS, "|".join(SPLITS), m.get("split"))
    tok_file_sha = sha(tokenizer_json)
    want, got = shown(tok_file_sha, m.get("tokenizer_sha256"))
    check("tokenizer_sha256 = the tokenizer.json given", m.get("tokenizer_sha256") == tok_file_sha, want, got)
    if frozen is not None:
        check("tokenizer_sha256 is a frozen tokenizer", m.get("tokenizer_sha256") in frozen,
              " or ".join(f"{v} {k[:12]}" for k, v in frozen.items()), str(m.get("tokenizer_sha256"))[:16])
    try:
        derived = derive_allowed(tokenizer_json, eos_id)
    except ValueError as e:
        check("allowed_special_ids = the chat markers and the EOS of the tokenizer", False, "derivable from the tokenizer", e)
        derived = None
    if derived is not None:
        listed = m.get("allowed_special_ids")
        check("allowed_special_ids = the chat markers and the EOS of the tokenizer", listed == derived,
              f"{len(derived)} ids derived from the tokenizer", listed if listed != derived else f"{len(derived)} ids")
    _, special_set = tokenizer_ids(tokenizer_json)
    special_set = special_set | {int(eos_id)}

    tc, dc = m.get("token_count"), m.get("doc_count")
    ints = isinstance(tc, int) and isinstance(dc, int) and not isinstance(tc, bool) and not isinstance(dc, bool) and tc > 0 and dc > 0
    check("token_count and doc_count are positive whole numbers", ints, "> 0", f"{tc!r}, {dc!r}")
    check("documents = doc_count", m.get("documents") == dc, dc, m.get("documents"))
    if not ints:
        return rows

    # The index: where each document starts.
    idx = None
    check("index_uri and payload_uri name this shard's files", m.get("index_uri") == f"{shard_id}.idx.npy" and m.get("payload_uri") == f"{shard_id}.bin",
          f"{shard_id}.idx.npy, {shard_id}.bin", f"{m.get('index_uri')}, {m.get('payload_uri')}")
    ip = folder / f"{shard_id}.idx.npy"
    if ip.exists():
        try:
            idx = np.load(ip, allow_pickle=False)
        except (ValueError, EOFError, OSError) as e:
            check("index can be read", False, "readable .npy", f"{type(e).__name__}: {e}")
        else:
            if not (isinstance(idx, np.ndarray) and idx.ndim == 1 and idx.dtype == np.int64):
                check("index is a one-dimensional int64 array", False, "1D int64", f"shape={getattr(idx, 'shape', None)}, dtype={getattr(idx, 'dtype', None)}")
                idx = None
    else:
        missing("index")
    lens = None
    if idx is not None:
        lens = np.diff(idx)
        check("index length = doc_count + 1", len(idx) == dc + 1, dc + 1, len(idx))
        check("index starts at 0 and ends at token_count", len(idx) > 0 and int(idx[0]) == 0 and int(idx[-1]) == tc, f"0..{tc}",
              f"{int(idx[0])}..{int(idx[-1])}" if len(idx) else "empty")
        check("every document has >= 2 tokens (one token and the EOS)", bool(len(lens)) and bool((lens >= 2).all()), ">= 2",
              int(lens.min()) if len(lens) else "empty")
        check("index_sha256 = the file's", m.get("index_sha256") == sha(ip) and m.get("idx_sha256") == sha(ip), "both = the file", DIFFER)
        if len(idx) != dc + 1 or int(idx[0]) != 0 or int(idx[-1]) != tc or not bool((lens >= 2).all()):
            idx = None  # the document-level checks below need a sound index

    # The .bin.
    bp = folder / f"{shard_id}.bin"
    toks = None
    if bp.exists():
        size = bp.stat().st_size
        check(".bin size = payload_bytes = 1024 + 4 x token_count", size == m.get("payload_bytes") == HEADER_BYTES + 4 * tc,
              HEADER_BYTES + 4 * tc, f"size {size}, payload_bytes {m.get('payload_bytes')}")
        head = np.fromfile(bp, dtype="<i4", count=HEADER_BYTES // 4)
        if head.size < HEADER_BYTES // 4:
            check(".bin has its 1,024-byte header", False, HEADER_BYTES, size)
        else:
            check(".bin header magic", int(head[0]) == BIN_MAGIC, BIN_MAGIC, int(head[0]))
            check(".bin header version", int(head[1]) == BIN_VERSION, BIN_VERSION, int(head[1]))
            check(".bin header token count", int(head[2]) == tc, tc, int(head[2]))
            pin = head[3:11].tobytes().hex()
            want, got = shown(header_sha256, pin)
            check(".bin header slots 3-10 = the pin (tokenizer or dictionary sha256)", pin == header_sha256, want, got)
            check(".bin header slots 11-255 are zeros", not head[11:].any(), "zeros", "zeros" if not head[11:].any() else "non-zero")
            check(".bin sha256 = bin_sha256 = payload_sha256", sha(bp) == m.get("bin_sha256") == m.get("payload_sha256"), "all = the file", DIFFER)
            whole = size > HEADER_BYTES and (size - HEADER_BYTES) % 4 == 0  # a payload that is not whole 4-byte ids cannot be mapped: the size row named it
            toks = np.memmap(bp, dtype="<u4", mode="r", offset=HEADER_BYTES) if whole else None
            check("tokens after the header = token_count", toks is not None and len(toks) == tc, tc, len(toks) if toks is not None else "not whole ids")
    else:
        missing(".bin")
    payload_sha = None
    bits = None
    if toks is not None and len(toks) == tc:
        h = hashlib.sha256()
        top, stray_special, eos_total = 0, 0, 0
        # A lookup table over the vocab marks each id 0 (ordinary), 1 (special, not in the allow-list) or 2 (allowed); an id outside the
        # vocab lands on the last entry (0) and is named by the vocab row. One pass in chunks: memory stays flat whatever the shard size.
        vocab = int(vocab_size)
        lut = np.zeros(vocab + 1, dtype=np.uint8)
        lut[[i for i in special_set if 0 <= i < vocab]] = 1
        lut[[i for i in (derived if derived is not None else [int(eos_id)]) if 0 <= i < vocab]] = 2
        clipped = np.empty(min(CHUNK, tc), dtype="<u4")
        for start in range(0, tc, CHUNK):
            chunk = np.asarray(toks[start:start + CHUNK])
            h.update(chunk.tobytes())
            top = max(top, int(chunk.max()))
            np.minimum(chunk, vocab, out=clipped[:len(chunk)])
            stray_special += int((lut[clipped[:len(chunk)]] == 1).sum())
            eos_total += int((chunk == int(eos_id)).sum())
        payload_sha = h.hexdigest()
        check("every id < the vocab", top < int(vocab_size), f"< {vocab_size}", top)
        check("bin_payload_sha256 = the sha256 of the tokens", m.get("bin_payload_sha256") == payload_sha, *shown(payload_sha, m.get("bin_payload_sha256")))
        if idx is not None:
            last = np.asarray(toks[idx[1:] - 1])
            n_eos = int((last == int(eos_id)).sum())
            check("every document ends with EOS", n_eos == dc, dc, n_eos)
            check("the EOS occurs nowhere but at the end of a document", eos_total == n_eos, 0, eos_total - n_eos)
            # A special id outside the allow-list is a fault wherever it sits, the last position included, so the count is over the whole payload.
            check("no special id outside the allow-list inside a document", stray_special == 0, 0, stray_special)
        else:
            check("every document ends with EOS", None, "", "no sound index")
            check("no special id outside the allow-list inside a document", stray_special == 0, 0, stray_special)

    # The mask.
    mp = folder / f"{shard_id}.mask"
    if mp.exists():
        raw = mp.read_bytes()
        check("mask sha256 = mask_sha256", m.get("mask_sha256") == hashlib.sha256(raw).hexdigest(), "equal", DIFFER)
        body_len = (tc + 7) // 8
        check("mask size = 1024 + ceil(token_count / 8)", len(raw) == HEADER_BYTES + body_len, HEADER_BYTES + body_len, len(raw))
        if len(raw) >= HEADER_BYTES:
            mh = np.frombuffer(raw[:HEADER_BYTES], dtype="<i4")
            check("mask header magic", int(mh[0]) == MASK_MAGIC, MASK_MAGIC, int(mh[0]))
            check("mask header version", int(mh[1]) == MASK_VERSION, MASK_VERSION, int(mh[1]))
            check("mask header token count", int(mh[2]) == tc, tc, int(mh[2]))
            bound = mh[3:11].tobytes().hex()
            if payload_sha is None:
                check("mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)", None, "", "tokens not read")
            else:
                check("mask is bound to this .bin (header slots 3-10 = the sha256 of its tokens)", bound == payload_sha, *shown(payload_sha, bound))
            check("mask header slots 11-255 are zeros", not mh[11:].any(), "zeros", "zeros" if not mh[11:].any() else "non-zero")
            if len(raw) == HEADER_BYTES + body_len:
                allbits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8, offset=HEADER_BYTES), bitorder="little")
                check("mask bits past the last token are zero", not allbits[tc:].any(), "zeros", "zeros" if not allbits[tc:].any() else "non-zero")
                bits = allbits[:tc]
    else:
        missing(".mask")
    per_doc = None
    if bits is not None and idx is not None:
        starts = idx[:-1]
        check("the first token of every document is untrained", not bits[starts].any(), 0, int(bits[starts].sum()))
        per_doc = trained_per_document(bits, idx)
        if role in PROMPT_ROLES:
            check("a prompt pool trains nothing", int(bits.sum()) == 0, 0, int(bits.sum()))
        elif role in ROLES:
            check("every document trains at least one token", bool((per_doc > 0).all()), "> 0", int((per_doc == 0).sum()))
    if bits is not None:
        check("trained_tokens = the mask's set bits", m.get("trained_tokens") == int(bits.sum()), int(bits.sum()), m.get("trained_tokens"))

    # The sidecar.
    dp = folder / f"{shard_id}.docs.parquet"
    if dp.exists():
        check("docs_sha256 = the file's", m.get("docs_sha256") == sha(dp), "equal", DIFFER)
        import pyarrow.parquet as pq
        try:
            cols = pq.read_schema(dp).names
            want_cols = [c for c in ("doc_id", "n_tokens", "n_trained", "role") if c in cols]
            t = pq.read_table(dp, columns=want_cols).to_pydict()
        except Exception as e:  # noqa: BLE001  (a file pyarrow cannot read is a FAIL row, not an error in the audit)
            check("docs.parquet can be read", False, "a readable Parquet file", f"{type(e).__name__}: {str(e)[:80]}")
            return rows
        n = len(t.get("doc_id", []))
        check("docs.parquet rows = doc_count", n == dc, dc, n)
        check("docs.parquet has doc_id, n_tokens, n_trained and role", len(want_cols) == 4, "4 columns", want_cols)
        if "doc_id" in t:
            check("docs.parquet doc_ids unique", len(set(t["doc_id"])) == n, n, len(set(t["doc_id"])))
        if "role" in t:
            check("docs.parquet role = the manifest's in every row", all(r == role for r in t["role"]), role, sorted(set(map(str, t["role"])))[:4])
        if lens is not None and "n_tokens" in t and idx is not None:
            check("docs.parquet n_tokens = index lengths", [int(x) for x in lens] == [int(x) for x in t["n_tokens"]], "equal", DIFFER)
        if per_doc is not None and "n_trained" in t:
            check("docs.parquet n_trained = the mask's set bits per document", [int(x) for x in per_doc] == [int(x) for x in t["n_trained"]], "equal", DIFFER)
    else:
        missing(".docs.parquet")
    return rows


def problems_of(rows):
    """The FAIL rows as one-line texts, for a checker that reports problems (verify_shards.py)."""
    return [f"{r['check']}: expected {r['expected']}, observed {r['observed']}" for r in rows if r["status"] == FAIL]
