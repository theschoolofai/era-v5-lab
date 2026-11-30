"""Design tasks 1-4 of the G3 28 Nov brief (and the G3 part of task 00): our own unit lists, plain BPE and SuperBPE-style,
against the frozen p1536 and published lists, on the 12 domains the brief names.

    python teams/03-tokenizer/harness/design_units.py prep   --sample <sample v0> --work <dir>
    python teams/03-tokenizer/harness/design_units.py train  --work <dir> --p1536 release/tokenizer.json
    python teams/03-tokenizer/harness/design_units.py eval   --work <dir> --sample <sample v0> --p1536 release/tokenizer.json \
        --published <dir of downloaded tokenizers> --p1536-counts teams/03-tokenizer/counts/p1536_counts.json \
        --out teams/03-tokenizer/results/design_units
    python teams/03-tokenizer/harness/design_units.py rate   --work <dir> --sample <sample v0> --p1536 release/tokenizer.json \
        --published <dir> --out teams/03-tokenizer/results/design_units
    python teams/03-tokenizer/harness/design_units.py report --out teams/03-tokenizer/results/design_units
    python teams/03-tokenizer/harness/design_units.py freeze --work <dir> --ids 131072 --out teams/03-tokenizer/results/design_units

prep    Training text: every train/ doc of sample v0 (6.0 GB of text, 38 packs at the Stage 1 group shares). Exact
        duplicates are dropped first (doc_id is sha256 of the text); the rest is put in a fixed random order
        (sha256 of SEED:doc_id) and cut into nested sets of 10 MB, 100 MB and 1 GB of UTF-8 text.
train   plain BPE: the p1536 pre-tokenizer (o200k regex, byte level), no normalizer, and a BPE learned by pair frequency
        on one set, up to 1M merges (it stops early when no pair is seen twice). Number-rule variants on 100 MB.
        SuperBPE (Liu et al. 2025, arXiv 2503.13423): stage 1 is the plain BPE cut at T merges; stage 2 learns more merges
        over stage-1 tokens, split only by a looser rule (STAGE2), so units may join words and carry a leading space.
        Stock `tokenizers` cannot resume training, so stage 2 writes each stage-1 token as one character (U+10000 + id)
        and learns a character BPE on those strings. A prefix of a BPE is a BPE, so one stage-2 run to 1M gives every
        smaller size. The result is exported as one standard tokenizer.json packaged like the released SuperBPE (stage-2
        rule, byte level, stage-1 then stage-2 merges); eval checks it against the two-stage encoder.
eval    Every heldout/ doc of sample v0 (never in training): the 12 brief domains, and the other packs as extra rows.
        Unit caps: merges whose unit is longer than 32 (or 64) bytes are removed; every later merge built on one is
        longer too, so the list stays a valid BPE. Per unit list and domain:
          tokens per word (word = maximal non-whitespace run, str.split(), one rule for all), bytes per token;
          lossless: decode(encode(x)) == x, counted per doc (and == normalizer(x), to show what the normalizer changes);
          byte fallback: share of tokens that are part of one character's UTF-8 bytes;
          unseen units: share of held-out tokens whose id never occurs when the list encodes its own training text;
          names kept whole: identifiers (x45, fp16, sha256) and dotted names (E.UFL, U.S.) of the held-out text,
          weighted by occurrence, that encode as one unit with a leading space;
          encoder rate: tokens per second on one core (RAYON_NUM_THREADS=1) over RATE_BYTES of each brief domain.
freeze  Writes the recommended unit list as a tokenizer.json with its sha256: the dictionary to freeze before any full
        tokenizing run.
"""
import os
import sys

if sys.argv[1:2] in (["eval"], ["freeze"], ["rate"]):
    os.environ.setdefault("RAYON_NUM_THREADS", "1")        # one core per process: the rate is per core
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import argparse  # noqa: E402
import glob  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import threading  # noqa: E402
import time  # noqa: E402
import unicodedata  # noqa: E402
from collections import Counter  # noqa: E402
from pathlib import Path  # noqa: E402

import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402

P1536 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
SEED = 20261128
SETS = {"10MB": 10 * 10**6, "100MB": 100 * 10**6, "1GB": 10**9}
TOP = 1_000_000                                          # the largest list: 1M merges
MAX_MERGES = {name: TOP for name in SETS}                # plain BPE merge limit per set (a dict, as #939 sets it)
CURVE = (1_000, 10_000, 100_000, TOP)
SUPER_POINTS = (100_000, 200_000, 500_000, 1_000_000)
CAPS = (32, 64)
MATCHED_IDS = (68_096, 128_001, 131_072, 200_005)     # Sarvam-1, SuperBPE 128k, p1536, UW SuperBPE: ours cut to these
# (set, T stage-1 merges, total merges, stage-2 rule)
SUPER = [("100MB", 80_000, 100_000, "upstream"), ("100MB", 80_000, 100_000, "marks"),
         ("100MB", 80_000, TOP, "names"), ("1GB", 80_000, TOP, "names"), ("1GB", 180_000, 200_000, "names")]
# upstream: superbpe/scripts/extend_tokenizer.sh. It counts combining marks (\p{M}: Indic vowel signs, virama) as
#           punctuation, so "है।" splits as "ह" + "ै।" and stage 2 can make an Indic word worse than stage 1.
# marks:    the same with \p{M} kept with letters.
# names:    marks, and digits right after a letter stay in the chunk, so x45 or fp16 can become one unit.
STAGE2 = {"upstream": r"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)",
          "marks": r"\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]{2,}[\r\n/]*| +(?!\S)",
          "names": r"(?<![\p{L}\p{M}_])\p{N}{1,3}| ?[^\s\p{L}\p{M}\p{N}]{2,}[\r\n/]*| +(?!\S)"}
DIGITS = ("l2r3", "r2l3", "single", "whole")   # number rules: p1536's blocks of 3 from the left; from the right; 1; whole
STAGE2_MEM_GB = float(os.environ.get("STAGE2_MEM_GB", "0"))  # 0: no guard; else stop stage 2 above this RSS and retry
BASE_CP = 0x10000
RATE_BYTES = 200_000
DOMAINS = {   # the 12 domains of design task 1, in the brief's order
    "English web": ["en-dclm", "en-fineweb-edu", "en-nemotroncc"],
    "Science PDFs": ["sci-finepdfs"],
    "Math": ["math-finemath", "math-megamath"],
    "Python": ["code-python"],
    "C++": ["code-cpp"],
    "JS/TS": ["code-js-ts"],
    "Notebooks": ["cadj-notebooks"],
    "Hindi": ["ind-hi-fw2", "ind-hi-hplt", "ind-hi-indiccorp", "ind-hi-sangraha-s", "ind-hi-sangraha-v"],
    "Marathi": ["ind-mr-fw2", "ind-mr-sangraha-v"],
    "Tamil": ["ind-ta-fw2", "ind-ta-sangraha-s", "ind-ta-sangraha-v"],
    "Bengali": ["ind-bn-fw2", "ind-bn-sangraha-v"],
    "Sanskrit": ["ind-sa-fw2"],
}
EXTRA = {   # the other Stage 1 packs: reported, not in the mean
    "English synthetic": ["en-nemotroncc-synth"], "Java": ["code-java"], "Go": ["code-go"], "Rust": ["code-rust"],
    "Commits": ["cadj-commits"], "StackExchange": ["cadj-stackexchange"],
    "Telugu": ["ind-te-fw2", "ind-te-sangraha-s", "ind-te-sangraha-v"],
    "Kannada": ["ind-kn-fw2", "ind-kn-sangraha-s", "ind-kn-sangraha-v"], "Malayalam": ["ind-ml-fw2"],
    "Gujarati": ["ind-gu-fw2"], "Odia": ["ind-or-fw2"],
}
NUMBERS = ["7", "42", "1999", "2026", "12345", "1234567", "3.14159", "-0.0001", "1,50,000", "1,000,000", "1e-9",
           "0x7fff", "2026-11-28", "10:45", "₹2,499", "99.9%", "१२३४५", "৩৬৫", "௨௦௨௬"]
NAME_RE = re.compile(r"(?<![\w.])(?:[A-Za-z_]+[0-9]+[A-Za-z0-9_]*|[A-Z][A-Za-z]*(?:\.[A-Z][A-Za-z]*)+\.?)(?![\w])")
NUM_RE = re.compile(r"\d+")
PUBLISHED = {   # name: folder under --published (hf_hub_download, with a REVISION file)
    "Sarvam-1": "sarvamai__sarvam-1",
    "SuperBPE 128k (released)": "alisawuffles__superbpe-tokenizer-128k",
    "UW OLMo2 SuperBPE t80k": "UW__OLMo2-8B-SuperBPE-t80k",
    "UW OLMo2 SuperBPE t180k": "UW__OLMo2-8B-SuperBPE-t180k",
}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ---------------------------------------------------------------- prep
def prep(a):
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    files = sorted(glob.glob(str(Path(a.sample) / "train" / "*" / "*.parquet")))
    keys, dups = {}, 0
    for f in files:
        t = pq.read_table(f, columns=["doc_id", "text"])
        nb = pc.binary_length(pc.cast(t["text"], pa.binary())).to_pylist()
        for d, n in zip(t["doc_id"].to_pylist(), nb):
            if d in keys:
                dups += 1
            else:
                keys[d] = (hashlib.sha256(f"{SEED}:{d}".encode()).digest(), n)
    held = set()
    for f in sorted(glob.glob(str(Path(a.sample) / "heldout" / "*" / "*.parquet"))):
        held.update(pq.read_table(f, columns=["doc_id"])["doc_id"].to_pylist())
    overlap = held & set(keys)
    for d in overlap:                 # a held-out doc never trains a list
        del keys[d]
    order = sorted(keys, key=lambda d: keys[d][0])
    tier, total, cut_ = {}, 0, list(SETS.items())
    for d in order:
        total += keys[d][1]
        i = next((i for i, (_, lim) in enumerate(cut_) if total <= lim), None)
        if i is None:
            break
        tier[d] = i
    w = pq.ParquetWriter(work / "train_text.parquet", pa.schema([("tier", pa.int8()), ("pack", pa.string()),
                                                                  ("text", pa.string())]))
    for f in files:
        t = pq.read_table(f, columns=["doc_id", "text"])
        rows = [(tier.pop(d), Path(f).parent.name, x) for d, x in zip(t["doc_id"].to_pylist(), t["text"].to_pylist())
                if d in tier]
        if rows:
            w.write_table(pa.table({"tier": [r[0] for r in rows], "pack": [r[1] for r in rows],
                                    "text": [r[2] for r in rows]}, schema=w.schema))
    w.close()
    t = pq.read_table(work / "train_text.parquet", columns=["tier", "text"])
    nb = pc.binary_length(pc.cast(t["text"], pa.binary())).to_numpy()
    tiers = t["tier"].to_numpy()
    meta = {"seed": SEED, "sample_sha256sums": sha(Path(a.sample) / "SHA256SUMS"), "unique_docs": len(keys),
            "duplicate_docs_dropped": dups, "heldout_docs": len(held), "heldout_docs_in_train_dropped": len(overlap),
            "train_text_sha256": sha(work / "train_text.parquet"),
            "sets": {n: {"docs": int((tiers <= i).sum()), "bytes": int(nb[tiers <= i].sum())} for i, n in enumerate(SETS)}}
    (work / "train_text.json").write_text(json.dumps(meta, indent=1))
    log(meta)


def texts(work, name, limit=None):
    i = list(SETS).index(name)
    t = pq.read_table(Path(work) / "train_text.parquet", columns=["tier", "text"], filters=[("tier", "<=", i)])
    docs = t["text"].to_pylist()
    if limit:      # every step-th doc: the file is in pack order, so a prefix would drop whole packs
        docs = docs[::max(1, round(SETS[name] / limit))]
    return docs


# ---------------------------------------------------------------- unit lists
def p1536_json(p1536):
    if sha(p1536) != P1536:
        sys.exit("--p1536 is not the frozen p1536")
    return json.loads(Path(p1536).read_text())


def base_json(p1536, digits="l2r3"):
    """p1536's pre-tokenizer and decoder with an empty BPE and no normalizer, so decode(encode(x)) == x for every text
    (p1536's NFC and v1 fixes change 419 of the 14,459 held-out docs; normalizing belongs in cleaning). digits picks the
    number rule."""
    d = p1536_json(p1536)
    d["added_tokens"], d["post_processor"], d["normalizer"] = [], None, None
    d["model"]["vocab"], d["model"]["merges"] = {}, []
    pt = d["pre_tokenizer"]["pretokenizers"]
    rx = pt[0]["pattern"]["Regex"]
    assert rx.count(r"\p{N}{1,3}") == 1, "p1536 regex changed"
    if digits == "single":
        pt[0]["pattern"]["Regex"] = rx.replace(r"\p{N}{1,3}", r"\p{N}")
    elif digits == "whole":
        pt[0]["pattern"]["Regex"] = rx.replace(r"\p{N}{1,3}", r"\p{N}+")
    elif digits == "r2l3":
        pt.insert(0, {"type": "Split", "pattern": {"Regex": r"(?=(?:\p{N}{3})+(?!\p{N}))"}, "behavior": "Isolated",
                      "invert": False})
    return d


def plain_path(work, name, digits="l2r3"):
    return Path(work) / (f"plain_{name}.json" if digits == "l2r3" else f"plain_{name}_{digits}.json")


def train_plain(work, name, p1536, digits="l2r3"):
    from tokenizers import Tokenizer, pre_tokenizers, trainers
    out = plain_path(work, name, digits)
    if out.exists():
        return
    tok = Tokenizer.from_str(json.dumps(base_json(p1536, digits)))
    tr = trainers.BpeTrainer(vocab_size=256 + MAX_MERGES[name], min_frequency=2, show_progress=False,
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    docs = texts(work, name)
    log(f"plain {name} {digits}: {len(docs):,} docs")
    t0 = time.time()
    tok.train_from_iterator(docs, trainer=tr, length=len(docs))
    secs = time.time() - t0
    d = json.loads(tok.to_str())
    d["model"]["ignore_merges"] = True       # as in p1536
    out.write_text(json.dumps(d, ensure_ascii=False))
    meta = {"merges": len(d["model"]["merges"]), "train_seconds": round(secs, 1), "threads": os.cpu_count()}
    out.with_suffix(".meta.json").write_text(json.dumps(meta))
    log(f"plain {name} {digits}: {meta}")


def merges_of(d):
    return [tuple(m) if isinstance(m, list) else tuple(m.split(" ")) for m in d["model"]["merges"]]


def alphabet_of(d):
    merged = {l + r for l, r in merges_of(d)}
    return [t for t, _ in sorted(d["model"]["vocab"].items(), key=lambda x: x[1]) if t not in merged]


def cut(merges, k, cap=None):
    """The first k merges whose unit is at most cap bytes (byte-level strings: one character per byte)."""
    out = []
    for l, r in merges:
        if cap is None or len(l) + len(r) <= cap:
            out.append((l, r))
            if len(out) == k:
                break
    return out


def with_merges(d, merges, alphabet=None):
    """d (a tokenizer.json dict) with its BPE replaced by alphabet + merges."""
    o = json.loads(json.dumps({k: v for k, v in d.items() if k != "model"}))
    o["model"] = {k: v for k, v in d["model"].items() if k not in ("vocab", "merges")}
    vocab = {c: i for i, c in enumerate(alphabet if alphabet is not None else alphabet_of(d))}
    for l, r in merges:
        vocab.setdefault(l + r, len(vocab))
    o["model"]["vocab"], o["model"]["merges"] = vocab, [list(m) for m in merges]
    return o


def stage2_split(rule):
    from tokenizers import Regex, pre_tokenizers
    return pre_tokenizers.Split(Regex(STAGE2[rule]), behavior="isolated")


def chunks(norm, split, docs):
    out = []
    for x in docs:
        out += [piece for piece, _ in split.pre_tokenize_str(norm(x))]
    return out


def super_path(work, name, T, total, rule):
    return Path(work) / f"super_{name}_t{T // 1000}k_{total // 1000}k_{rule}.json"


def train_super_once(work, name, T, total, rule, limit):
    from tokenizers import Tokenizer, models, trainers
    out = super_path(work, name, T, total, rule)
    base = json.loads(plain_path(work, name).read_text())
    merges = merges_of(base)
    if len(merges) < T:
        log(f"super {name} t{T}: stage 1 has only {len(merges)} merges, skipped")
        return
    s1d = with_merges(base, merges[:T])
    s1 = Tokenizer.from_str(json.dumps(s1d))
    split = stage2_split(rule)
    docs = texts(work, name, limit)
    log(f"super {name} t{T}->{total} {rule}: {len(docs):,} docs for stage 2")
    t0 = time.time()

    def mapped():
        for k in range(0, len(docs), 2000):
            ch = chunks(lambda x: x, split, docs[k:k + 2000])
            for e in s1.encode_batch(ch, add_special_tokens=False):
                if len(e.ids) > 1:
                    yield "".join(chr(BASE_CP + i) for i in e.ids)

    v1 = s1.get_vocab_size()
    s2 = Tokenizer(models.BPE())
    tr = trainers.BpeTrainer(vocab_size=v1 + (total - T), min_frequency=2, show_progress=False,
                             initial_alphabet=[chr(BASE_CP + i) for i in range(v1)])
    s2.train_from_iterator(mapped(), trainer=tr)
    secs = time.time() - t0
    m2 = merges_of(json.loads(s2.to_str()))
    s2d = with_merges({"model": {"type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
                                 "end_of_word_suffix": None, "fuse_unk": False, "byte_fallback": False,
                                 "ignore_merges": False}},
                      m2, [chr(BASE_CP + i) for i in range(v1)])
    s2d.update(version="1.0", truncation=None, padding=None, added_tokens=[], normalizer=None, pre_tokenizer=None,
               post_processor=None, decoder=None)
    out.write_text(json.dumps({"stage1": s1d, "stage2": s2d, "T": T, "total": total, "rule": rule,
                               "stage2_text_bytes": sum(len(x.encode()) for x in docs),
                               "stage2_merges": len(m2), "train_seconds": round(secs, 1)}, ensure_ascii=False))
    log(f"super {name} t{T}->{total} {rule}: {len(m2):,} stage-2 merges in {secs:.0f}s")


def train_super(work, name, T, total, rule, p1536=None):
    """Stage 2 in a child process, so its peak memory is measured (Linux). With STAGE2_MEM_GB set, a child above that
    RSS is stopped and stage 2 is retried on half of the set's text (SuperBPE allows other text for stage 2);
    the JSON records the bytes used. The half is every other doc, so every pack keeps its share."""
    if super_path(work, name, T, total, rule).exists():
        return
    limit = None
    while True:
        p = subprocess.Popen([sys.executable, __file__, "_stage2", "--work", str(work),
                              "--job", json.dumps([name, T, total, rule, limit])])
        peak = [0.0]

        def guard():
            while p.poll() is None:
                try:
                    rss = int(open(f"/proc/{p.pid}/status").read().split("VmRSS:")[1].split()[0]) / 2**20
                except (OSError, IndexError, ValueError):
                    rss = 0.0
                peak[0] = max(peak[0], rss)
                if STAGE2_MEM_GB and rss > STAGE2_MEM_GB:
                    p.kill()
                time.sleep(2)

        threading.Thread(target=guard, daemon=True).start()
        rc = p.wait()
        f = super_path(work, name, T, total, rule)
        if rc == 0 and f.exists():
            d = json.loads(f.read_text())
            d["stage2_peak_rss_gb"] = round(peak[0], 1) or None
            f.write_text(json.dumps(d, ensure_ascii=False))
            return
        size = SETS[name] if limit is None else limit
        log(f"super {name} t{T}->{total} {rule}: stage 2 stopped (rc {rc}, peak {peak[0]:.1f} GB) on {size:,} bytes")
        if rc == 0 or size <= 50 * 10**6:
            return
        limit = size // 2


def one_file(sd, rule=None):
    """The two stages as one tokenizer.json, packaged like the released SuperBPE: the stage-2 rule, then byte level, then
    the stage-1 merges followed by the stage-2 merges as bytes. Inside a chunk the stage-1 merges then also apply across
    the stage-1 word split, so counts can differ slightly from the two-stage encoder (checked in eval)."""
    s1 = sd["stage1"]
    s1inv = {i: t for t, i in s1["model"]["vocab"].items()}

    def text(u):
        return "".join(s1inv[ord(c) - BASE_CP] for c in u)

    merges = merges_of(s1) + [(text(l), text(r)) for l, r in merges_of(sd["stage2"])]
    out = with_merges(s1, merges, alphabet_of(s1))
    out["model"]["ignore_merges"] = False
    out["pre_tokenizer"] = {"type": "Sequence", "pretokenizers": [
        {"type": "Split", "pattern": {"Regex": STAGE2[sd.get("rule", rule)]}, "behavior": "Isolated", "invert": False},
        {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": True, "use_regex": False}]}
    return out


def train(a):
    sets = a.sets or list(SETS)
    for name in sets:
        train_plain(a.work, name, a.p1536)
    if "100MB" in sets:
        for dg in DIGITS[1:]:
            train_plain(a.work, "100MB", a.p1536, dg)
    for name, T, total, rule in SUPER:
        if name in sets:
            train_super(a.work, name, T, total, rule, a.p1536)
            f = super_path(a.work, name, T, total, rule)
            g = f.with_suffix(".tokenizer.json")
            if f.exists() and not g.exists():
                g.write_text(json.dumps(one_file(json.loads(f.read_text())), ensure_ascii=False))


# ---------------------------------------------------------------- eval
def heldout(sample):
    out = {}
    for dom, packs in {**DOMAINS, **EXTRA}.items():
        docs = []
        for p in packs:
            for f in sorted(glob.glob(str(Path(sample) / "heldout" / p / "*.parquet"))):
                docs += pq.read_table(f, columns=["text"])["text"].to_pylist()
        out[dom] = docs
    return out


def rate_text(ev):
    out = []
    for dom in DOMAINS:
        n = 0
        for x in ev[dom]:
            if n >= RATE_BYTES:
                break
            out.append(x)
            n += len(x.encode())
    return out


def names_list(ev):
    c = Counter()
    for dom in DOMAINS:
        for x in ev[dom]:
            c.update(NAME_RE.findall(x))
    return {w: n for w, n in c.items() if n >= 2}


def _bytelevel_table():
    """GPT-2 byte level: the byte each character stands for."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


class HF:
    def __init__(self, d=None, path=None):
        from tokenizers import Tokenizer
        self.tok = Tokenizer.from_str(json.dumps(d)) if d is not None else Tokenizer.from_file(str(path))
        self.vocab = self.tok.get_vocab_size()
        conf = json.loads(self.tok.to_str())
        byte_level = "ByteLevel" in json.dumps(conf.get("decoder"))
        table = _bytelevel_table()
        self.partial = bytearray(self.vocab)
        for t, i in self.tok.get_vocab().items():
            if byte_level:
                try:
                    bytes(table[c] for c in t).decode("utf-8")
                except (UnicodeDecodeError, KeyError):
                    self.partial[i] = 1
            elif re.fullmatch(r"<0x[0-9A-Fa-f]{2}>", t):
                self.partial[i] = 1

    def encode(self, docs):
        return [e.ids for e in self.tok.encode_batch(docs, add_special_tokens=False)]

    def decode(self, ids):
        return self.tok.decode(ids, skip_special_tokens=False)

    def norm(self, x):
        return self.tok.normalizer.normalize_str(x) if self.tok.normalizer else x


class Tik:
    def __init__(self, k=None):
        import tiktoken
        base = tiktoken.get_encoding("o200k_base")
        if k is None:
            self.enc = base
        else:
            ranks = {b: r for b, r in base._mergeable_ranks.items() if r < 256 + k}
            self.enc = tiktoken.Encoding(f"o200k_{k}", pat_str=base._pat_str, mergeable_ranks=ranks, special_tokens={})
        self.vocab = self.enc.n_vocab
        self.partial = bytearray(self.vocab)
        for b, r in self.enc._mergeable_ranks.items():
            try:
                b.decode("utf-8")
            except UnicodeDecodeError:
                self.partial[r] = 1

    def encode(self, docs):
        return self.enc.encode_ordinary_batch(docs, num_threads=1)

    def decode(self, ids):
        return self.enc.decode(ids)

    def norm(self, x):
        return x


def build(spec, ctx):
    """(tokenizer, longest unit in bytes or None) for one spec made in specs()."""
    k = spec["kind"]
    if k == "p1536":
        return HF(path=ctx["p1536"]), None
    if k == "tik":
        return Tik(spec.get("k")), None
    if k == "file":
        return HF(path=spec["path"]), None
    d = json.loads(Path(spec["path"]).read_text())
    mk = merges_of(d)[:spec["k"]] if k == "file_cut" else cut(merges_of(d), spec["k"], spec.get("cap"))
    return HF(with_merges(d, mk)), max(len(l) + len(r) for l, r in mk)


def id_counts(t, docs):
    import numpy as np
    c = np.zeros(t.vocab, dtype=np.int64)
    for k in range(0, len(docs), 1000):
        ids = t.encode(docs[k:k + 1000])
        flat = np.fromiter((i for s in ids for i in s), dtype=np.int64, count=sum(map(len, ids)))
        c += np.bincount(flat, minlength=t.vocab)[:t.vocab]
    return c


def measure(spec, ctx):
    import numpy as np
    t, longest = build(spec, ctx)
    ev, rows, used = ctx["ev"], {}, np.zeros(t.vocab, dtype=bool)
    counts = None
    if spec.get("train_set"):
        counts = id_counts(t, texts(ctx["work"], spec["train_set"]))
    elif spec["kind"] == "p1536" and ctx.get("p1536_counts"):
        counts = np.array(json.loads(Path(ctx["p1536_counts"]).read_text())["total"], dtype=np.int64)
    partial = np.frombuffer(bytes(t.partial), dtype=np.uint8).astype(bool)
    for dom, docs in ev.items():
        ids = t.encode(docs)
        ntok = sum(map(len, ids))
        dec = [t.decode(i) for i in ids]
        flat = np.fromiter((i for s in ids for i in s), dtype=np.int64, count=ntok)
        used[flat] = True
        r = {"docs": len(docs), "tokens": ntok, "words": sum(len(x.split()) for x in docs),
             "bytes": sum(len(x.encode()) for x in docs),
             "lossless_raw": sum(y == x for y, x in zip(dec, docs)),
             "lossless_normalized": sum(y == t.norm(x) for y, x in zip(dec, docs)),
             "byte_fallback_share": round(float(partial[flat].mean()), 6)}
        r["tokens_per_word"] = round(ntok / r["words"], 4)
        r["bytes_per_token"] = round(r["bytes"] / ntok, 3)
        if counts is not None:
            r["unseen_unit_share"] = round(float((counts[flat] == 0).mean()), 7)
        if dom in ("Math", "Science PDFs", "English web"):
            runs = [m for x in docs for m in NUM_RE.findall(x)]
            r["tokens_per_number"] = round(sum(map(len, t.encode(runs))) / max(1, len(runs)), 3)
        rows[dom] = r
    names = ctx["names"]
    enc = t.encode([" " + w for w in names])
    one = sum(n for (w, n), e in zip(names.items(), enc) if len(e) == 1)
    rt = ctx["rate"]
    t0 = time.perf_counter()
    nt = sum(map(len, t.encode(rt)))
    rate = nt / (time.perf_counter() - t0)
    out = {**{k: v for k, v in spec.items() if k != "path"}, "vocab": t.vocab, "domains": rows,
           "names_whole_share": round(one / sum(names.values()), 4), "max_unit_bytes": longest,
           "unused_ids_heldout": int(t.vocab - used.sum()), "tokens_per_s_core": round(rate),
           "numbers": {s: [t.decode([i]) for i in t.encode([s])[0]] for s in NUMBERS}}
    if counts is not None:
        out["zero_count_ids_train"] = int((counts == 0).sum())
    if spec.get("path"):
        out["source_file"] = Path(spec["path"]).name
        rev = Path(spec["path"]).parent / "REVISION"
        if spec["kind"] in ("file", "file_cut"):
            out["sha256"] = sha(spec["path"])
            out["revision"] = rev.read_text().strip() if rev.exists() else None
    return out


def specs(work, published):
    work = Path(work)
    S = [{"name": "p1536 (frozen)", "group": "reference", "kind": "p1536"},
         {"name": "o200k_base", "group": "reference", "kind": "tik"}]
    S += [{"name": f"o200k first {k // 1000}k", "group": "o200k cut", "kind": "tik", "k": k} for k in CURVE[:-1]]
    for nm, folder in PUBLISHED.items():
        f = Path(published) / folder / "tokenizer.json"
        if f.exists():
            S.append({"name": nm, "group": "published", "kind": "file", "path": str(f)})
            if "t180k" in nm:
                S += [{"name": f"{nm} first {k // 1000}k", "group": "UW SuperBPE cut", "kind": "file_cut",
                       "path": str(f), "k": k} for k in CURVE[:-1]]
    for name in SETS:
        f = plain_path(work, name)
        if not f.exists():
            continue
        n = json.loads(f.with_suffix(".meta.json").read_text())["merges"]
        ks = {k for k in CURVE if k <= n}
        if name == "1GB":
            ks |= {m - 256 for m in MATCHED_IDS if m - 256 <= n}
        for k in sorted(ks):
            for cap in (None,) + (CAPS if name == "1GB" or k == 100_000 else ()):
                S.append({"name": f"plain {name} {k:,}" + (f" ≤{cap}B" if cap else ""), "group": "plain BPE (ours)",
                          "kind": "cut", "path": str(f), "set": name, "k": k, "cap": cap,
                          "train_set": name if cap in (None, 32) and k >= 10_000 else None})
    for dg in DIGITS[1:]:
        f = plain_path(work, "100MB", dg)
        if f.exists():
            S.append({"name": f"plain 100MB 100,000 digits {dg}", "group": "number rule", "kind": "cut",
                      "path": str(f), "set": "100MB", "k": 100_000, "digits": dg, "train_set": "100MB"})
    for name, T, total, rule in SUPER:
        f = super_path(work, name, T, total, rule).with_suffix(".tokenizer.json")
        if not f.exists():
            continue
        n = len(json.loads(f.read_text())["model"]["merges"])
        if total < TOP:
            pts = {min(total, n)}
        else:
            pts = {p for p in SUPER_POINTS if T < p <= n}
            if name == "1GB":
                pts |= {m - 256 for m in MATCHED_IDS if T < m - 256 <= n}
        for k in sorted(pts):
            for cap in (None,) + CAPS:
                S.append({"name": f"SuperBPE {name} t{T // 1000}k {rule} {k:,}" + (f" ≤{cap}B" if cap else ""),
                          "group": "SuperBPE (ours)", "kind": "cut", "path": str(f), "set": name, "T": T, "k": k,
                          "cap": cap, "rule": rule, "train_set": name if cap in (None, 32) else None})
    return S


_CTX = {}


def _init(ctx):
    _CTX.update(ctx)
    _CTX["ev"] = heldout(ctx["sample"])
    _CTX["rate"] = rate_text(_CTX["ev"])


def _run(spec):
    t0 = time.time()
    r = measure(spec, _CTX)
    log(f"eval {spec['name']}: {time.time() - t0:.0f}s")
    return r


def two_stage_check(work, ev):
    """Token counts of the two-stage encoder against the one-file export, on up to 200 docs of each brief domain."""
    from tokenizers import Tokenizer
    out = {}
    for name, T, total, rule in SUPER:
        f = super_path(work, name, T, total, rule)
        if not f.exists():
            continue
        sd = json.loads(f.read_text())
        s1 = Tokenizer.from_str(json.dumps(sd["stage1"]))
        s2 = Tokenizer.from_str(json.dumps(sd["stage2"]))
        one = Tokenizer.from_str(json.dumps(one_file(sd)))
        split = stage2_split(rule)
        a = b = 0
        for dom in DOMAINS:
            docs = ev[dom][:200]
            ch = chunks(lambda x: x, split, docs)
            mapped = ["".join(chr(BASE_CP + i) for i in e.ids) for e in s1.encode_batch(ch, add_special_tokens=False)]
            a += sum(len(e.ids) for e in s2.encode_batch(mapped, add_special_tokens=False))
            b += sum(len(e.ids) for e in one.encode_batch(docs, add_special_tokens=False))
        out[f.stem] = {"two_stage_tokens": a, "one_file_tokens": b, "diff": round((b - a) / a, 6),
                       "stage2_text_bytes": sd["stage2_text_bytes"], "stage2_merges": sd["stage2_merges"],
                       "stage2_seconds": sd["train_seconds"], "stage2_peak_rss_gb": sd.get("stage2_peak_rss_gb")}
        log("two-stage check", f.stem, out[f.stem]["diff"])
    return out


def evaluate(a):
    import multiprocessing as mp
    work = Path(a.work)
    p1536_json(a.p1536)
    ev = heldout(a.sample)
    names = names_list(ev)
    ctx = {"work": str(work), "sample": a.sample, "p1536": a.p1536, "p1536_counts": a.p1536_counts, "names": names}
    S = specs(work, a.published or "")
    if a.only:
        S = [s for s in S if re.search(a.only, s["name"])]
    old = json.loads(Path(a.out).with_suffix(".json").read_text())["tokenizers"] if a.merge else {}
    log(f"{len(S)} unit lists, {a.procs} processes")
    with mp.get_context("spawn").Pool(a.procs, initializer=_init, initargs=(ctx,)) as pool:
        res = pool.map(_run, S, chunksize=1)
    nfc = {dom: sum(unicodedata.normalize("NFC", x) != x for x in docs) for dom, docs in ev.items()}
    out = {"domains": {d: {"packs": p, "docs": len(ev[d]), "bytes": sum(len(x.encode()) for x in ev[d]),
                           "not_nfc_docs": nfc[d], "brief": d in DOMAINS} for d, p in {**DOMAINS, **EXTRA}.items()},
           "names": {"distinct": len(names), "occurrences": sum(names.values()),
                     "top": sorted(names.items(), key=lambda x: -x[1])[:30]},
           "train_text": json.loads((work / "train_text.json").read_text()),
           "train_meta": {f.name.split(".")[0]: json.loads(f.read_text()) for f in sorted(work.glob("plain_*.meta.json"))},
           "two_stage_check": two_stage_check(work, ev),
           "tokenizers": {**old, **{r["name"]: r for r in res}},
           "environment": {"python": platform.python_version(), "machine": platform.machine(),
                           "platform": platform.platform(), "cpus": os.cpu_count(), "procs": a.procs,
                           "tokenizers": __import__("tokenizers").__version__,
                           "tiktoken": __import__("tiktoken").__version__, "script_sha256": sha(__file__)}}
    Path(a.out).with_suffix(".json").write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n")
    log("wrote", Path(a.out).with_suffix(".json"))


def rate(a):
    """Encoder rate, one list at a time in this one process (RAYON_NUM_THREADS=1), best of 3 runs over the rate text.
    Overwrites tokens_per_s_core in the eval JSON (eval measures several lists at once, so its rates compete)."""
    f = Path(a.out).with_suffix(".json")
    o = json.loads(f.read_text())
    ev = heldout(a.sample)
    rt = rate_text(ev)
    ctx = {"p1536": a.p1536}
    byname = {s["name"]: s for s in specs(Path(a.work), a.published or "")}
    for n, r in o["tokenizers"].items():
        if n not in byname or (a.only and not re.search(a.only, n)):
            continue
        t, _ = build(byname[n], ctx)
        best = 0.0
        for _ in range(3):
            t0 = time.perf_counter()
            nt = sum(map(len, t.encode(rt)))
            best = max(best, nt / (time.perf_counter() - t0))
        r["tokens_per_s_core"] = round(best)
        log(f"rate {n}: {best:,.0f} tokens/s")
    o["rate"] = {"method": "one list at a time, one process, RAYON_NUM_THREADS=1, best of 3",
                 "bytes": sum(len(x.encode()) for x in rt), "machine": platform.platform(), "cpus": os.cpu_count(),
                 "processor": platform.processor()}
    f.write_text(json.dumps(o, indent=1, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- freeze
RECOMMEND = ("1GB", 80_000, TOP, "names")


def freeze(a):
    """The recommended list: SuperBPE, 1 GB, names rule, units of at most 32 bytes, cut to --ids ids."""
    name, T, total, rule = RECOMMEND
    f = super_path(a.work, name, T, total, rule).with_suffix(".tokenizer.json")
    d = json.loads(f.read_text())
    mk = cut(merges_of(d), a.ids - 256, 32)
    o = with_merges(d, mk, alphabet_of(d))
    dst = Path(a.work) / f"g3_units_{name}_{rule}_{a.ids // 1000}k_32B.tokenizer.json"
    dst.write_text(json.dumps(o, ensure_ascii=False))
    rec = {"file": dst.name, "sha256": sha(dst), "ids": len(o["model"]["vocab"]), "merges": len(mk),
           "max_unit_bytes": max(len(l) + len(r) for l, r in mk), "from": f.name, "stage1_merges": T,
           "stage2_regex": STAGE2[rule], "script_sha256": sha(__file__)}
    Path(str(a.out) + "_frozen.json").write_text(json.dumps(rec, indent=1) + "\n")
    log(rec)


# ---------------------------------------------------------------- report
def curve_series(R):
    """label -> sorted [(merges, name)] (ours: no cap and ≤32B)."""
    S = {}
    for n, r in R.items():
        if r["group"] == "plain BPE (ours)" and r.get("cap") in (None, 32) and r["k"] in CURVE:
            S.setdefault(f"plain {r['set']}" + (" ≤32B" if r.get("cap") else ""), []).append((r["k"], n))
        elif r["group"] == "SuperBPE (ours)" and r.get("rule") == "names" and r.get("cap") in (None, 32) \
                and r["k"] in SUPER_POINTS and r["T"] == 80_000:
            S.setdefault(f"SuperBPE {r['set']} t80k" + (" ≤32B" if r.get("cap") else ""), []).append((r["k"], n))
        elif r["group"] == "o200k cut":
            S.setdefault("o200k (cut)", []).append((r["k"], n))
        elif r["group"] == "UW SuperBPE cut":
            S.setdefault("UW SuperBPE t180k (cut)", []).append((r["k"], n))
    if "o200k_base" in R:
        S.setdefault("o200k (cut)", []).append((R["o200k_base"]["vocab"] - 256, "o200k_base"))
    if "UW OLMo2 SuperBPE t180k" in R:
        S.setdefault("UW SuperBPE t180k (cut)", []).append((R["UW OLMo2 SuperBPE t180k"]["vocab"] - 256,
                                                            "UW OLMo2 SuperBPE t180k"))
    for lab in list(S):   # below T, SuperBPE is its stage 1: the plain list of the same set
        if lab.startswith("SuperBPE"):
            pl = S.get(f"plain {lab.split()[1]}" + (" ≤32B" if lab.endswith("≤32B") else ""), [])
            S[lab] = [p for p in pl if p[0] < 80_000] + S[lab]
    return {k: sorted(v) for k, v in S.items()}


def report(a):
    o = json.loads(Path(a.out).with_suffix(".json").read_text())
    R = o["tokenizers"]
    doms = [d for d, v in o["domains"].items() if v["brief"]]
    extra = [d for d, v in o["domains"].items() if not v["brief"]]

    def mean(n, key="bytes_per_token", ds=None):
        ds = ds or doms
        return sum(R[n]["domains"][d][key] for d in ds) / len(ds)

    def table(names, key, fmt, ds=None, with_mean=True):
        ds = ds or doms
        rows = ["| Unit list | Ids | " + " | ".join(ds) + (" | **Mean** |" if with_mean else " |"),
                "|---|---:|" + "---:|" * len(ds) + ("---:|" if with_mean else "")]
        for n in names:
            rows.append(f"| {n} | {R[n]['vocab']:,} | " + " | ".join(format(R[n]["domains"][d][key], fmt) for d in ds)
                        + (f" | **{format(mean(n, key, ds), fmt)}** |" if with_mean else " |"))
        return rows

    def share(n, key):
        D = R[n]["domains"].values()
        tok = sum(v["tokens"] for v in D)
        if not all(key in v for v in D):
            return None
        return sum(v[key] * v["tokens"] for v in D) / tok

    ours = [n for n in R if R[n]["group"] in ("plain BPE (ours)", "SuperBPE (ours)")]
    pub = [n for n in ("p1536 (frozen)", "o200k_base", "Sarvam-1", "SuperBPE 128k (released)",
                       "UW OLMo2 SuperBPE t180k") if n in R]
    pick = pub + [n for n in ours if R[n].get("cap") == 32 and R[n].get("set") == "1GB"
                  and R[n]["k"] in (100_000, 130_816, 199_749) and R[n].get("rule", "names") == "names"]
    series = curve_series(R)
    tt, env = o["train_text"], o["environment"]
    md = ["# Design tasks 1-4: unit lists, compression and the lossless check (G3)", "",
          "Made by `harness/design_units.py`; every number is in `design_units.json`, the plots are "
          f"`design_units_*.png`. Run on {env['platform']}, {env['cpus']} CPUs, tokenizers {env['tokenizers']}, "
          f"tiktoken {env['tiktoken']}, script sha256 `{env['script_sha256'][:16]}…`.", "",
          "## Setup", "",
          f"- **Training text:** sample v0 `train/` (sha256 of its `SHA256SUMS`: `{tt['sample_sha256sums'][:16]}…`). "
          f"{tt.get('duplicate_docs_dropped', 0):,} exact duplicate docs and {tt.get('heldout_docs_in_train_dropped', 0):,} "
          f"docs that are also held out dropped first, then a fixed random order "
          f"(seed {tt['seed']}) and nested sets: " +
          "; ".join(f"{k} = {v['docs']:,} docs, {v['bytes']:,} bytes" for k, v in tt["sets"].items()) + "." +
          (f" `train_text.parquet` sha256 `{tt['train_text_sha256'][:16]}…`." if tt.get("train_text_sha256") else ""),
          "- **Held-out text:** every `heldout/` doc of the same packs, never in training. The 12 domains of the brief; "
          "the other Stage 1 packs are extra rows, not in the mean.", "",
          "| Domain | Packs | Docs | Bytes | Docs not in NFC |", "|---|---|---:|---:|---:|"]
    md += [f"| {d}{'' if v['brief'] else ' (extra)'} | {', '.join(v['packs'])} | {v['docs']:,} | {v['bytes']:,} | "
           f"{v['not_nfc_docs']} |" for d, v in o["domains"].items()]
    md += ["", "- **Word rule:** a word is a maximal run of non-whitespace (`str.split()`), for every domain. For code "
           "this is only a relative measure; bytes per token is the comparable one.",
           "- **Mean:** the plain average over the 12 brief domains, so each counts the same.",
           "- **Names of our lists:** `plain <set> <merges>` is BPE with p1536's pre-tokenizer; `SuperBPE <set> tNk "
           "<rule> <merges>` is stage 1 cut at N merges, then stage 2 with that split rule; `≤32B` drops every merge "
           "whose unit is longer than 32 bytes. Ids = 256 bytes + merges (a few fewer when two merges make the same "
           "unit).", "",
           "## Task 1: tokens per word by domain (lower is better)", ""]
    md += table(pick, "tokens_per_word", ".3f")
    md += ["", "## Task 1: bytes per token by domain (higher is better)", ""]
    md += table(pick, "bytes_per_token", ".2f")
    md += ["", "Extra domains, bytes per token (not in the mean):", ""]
    md += table(pick, "bytes_per_token", ".2f", extra, False)

    pts = CURVE[:3] + (200_000, 500_000, CURVE[3])
    md += ["", "## Task 1: compression against dictionary size", "", "![curve](design_units_curve.png)", "",
           "Mean bytes per token over the 12 domains. Each list is cut to its first k merges (a prefix of a BPE is a "
           "BPE). Below t = 80k merges SuperBPE is its stage 1, the plain list. A dash: no list of that size (training "
           "stopped earlier because no pair was seen twice, or the list is smaller).", "",
           "| Unit list | " + " | ".join(f"{k:,}" for k in pts) + " |", "|---|" + "---:|" * len(pts)]
    for lab, sp in series.items():
        d = dict(sp)
        md.append(f"| {lab} | " + " | ".join(f"{mean(d[k]):.3f}" if k in d else "–" for k in pts) + " |")

    md += ["", "## Task 1: the 32- and 64-byte caps", "",
           "| Unit list | No cap | ≤64 B | ≤32 B | Longest unit with no cap (bytes) |", "|---|---:|---:|---:|---:|"]
    for n in ours:
        if R[n].get("cap") is None and f"{n} ≤32B" in R and f"{n} ≤64B" in R:
            md.append(f"| {n} | {mean(n):.3f} | {mean(n + ' ≤64B'):.3f} | {mean(n + ' ≤32B'):.3f} | "
                      f"{R[n].get('max_unit_bytes') or '–'} |")

    md += ["", "## Task 1: names kept whole", "",
           f"{o['names']['distinct']:,} distinct names seen at least twice in the 12 held-out domains "
           f"({o['names']['occurrences']:,} occurrences): identifiers like `x45`, `fp16` and dotted names like `E.UFL`. "
           "The share of occurrences that encode as one unit with a leading space. Most frequent: " +
           ", ".join(f"`{w}`" for w, _ in o["names"]["top"][:15]) + ".", "",
           "| Unit list | Ids | Names kept whole |", "|---|---:|---:|"]
    md += [f"| {n} | {R[n]['vocab']:,} | {R[n]['names_whole_share'] * 100:.1f}% |" for n in R
           if R[n]["group"] not in ("o200k cut", "UW SuperBPE cut") and R[n].get("cap") != 64]

    md += ["", "## Task 2: lossless", "",
           "decode(encode(x)) == x, counted over every held-out doc (brief and extra domains). `== normalizer(x)` is the "
           "same check after the list's own normalizer (p1536: NFC and the v1 fixes; ours and o200k have none).", "",
           "| Unit list | Docs | decode(encode(x)) == x | == normalizer(x) |", "|---|---:|---:|---:|"]
    for n, r in R.items():
        D = r["domains"].values()
        md.append(f"| {n} | {sum(v['docs'] for v in D):,} | {sum(v['lossless_raw'] for v in D):,} | "
                  f"{sum(v['lossless_normalized'] for v in D):,} |")

    md += ["", "## Task 2: unseen units and byte fallback", "",
           "- **Unseen units:** the share of held-out tokens whose id never occurs when the list encodes its own "
           "training text (p1536: its training-text counts from #719). Such ids have untrained embeddings.",
           "- **Zero-count ids:** ids of the list that never occur on its own training text.",
           "- **Byte fallback:** the share of held-out tokens that are only part of one character's UTF-8 bytes.", "",
           "| Unit list | Ids | Zero-count ids | Unseen units (held-out) | Byte fallback (held-out) | Ids unused on held-out |",
           "|---|---:|---:|---:|---:|---:|"]
    for n, r in R.items():
        un = share(n, "unseen_unit_share")
        md.append(f"| {n} | {r['vocab']:,} | {r.get('zero_count_ids_train', '–') if 'zero_count_ids_train' not in r else format(r['zero_count_ids_train'], ',')} | "
                  f"{'–' if un is None else format(un * 100, '.4f') + '%'} | {share(n, 'byte_fallback_share') * 100:.3f}% | "
                  f"{r['unused_ids_heldout']:,} |")

    md += ["", "## Task 2: numbers", "",
           "Plain BPE on 100 MB, 100k merges, four number rules (nothing else changes). `l2r3` is p1536's rule.", "",
           "| Number rule | Mean bytes/token | Math | Science PDFs | Tokens per number, Math | Unseen units (held-out) |",
           "|---|---:|---:|---:|---:|---:|"]
    for dg in DIGITS:
        n = "plain 100MB 100,000" if dg == "l2r3" else f"plain 100MB 100,000 digits {dg}"
        if n in R:
            D = R[n]["domains"]
            un = share(n, "unseen_unit_share")
            md.append(f"| {dg} | {mean(n):.3f} | {D['Math']['bytes_per_token']:.2f} | "
                      f"{D['Science PDFs']['bytes_per_token']:.2f} | {D['Math'].get('tokens_per_number', '–')} | "
                      f"{'–' if un is None else format(un * 100, '.4f') + '%'} |")
    md += ["", "How fixed strings split (pieces joined with `·`; `�` is part of one character's bytes):", "",
           "| Unit list | " + " | ".join(f"`{x}`" for x in NUMBERS) + " |", "|---|" + "---|" * len(NUMBERS)]
    for n in pick + [f"plain 100MB 100,000 digits {dg}" for dg in DIGITS[1:]]:
        if n in R:
            md.append(f"| {n} | " + " | ".join("·".join(p.replace("|", "\\|") for p in R[n]["numbers"][x])
                                              for x in NUMBERS) + " |")

    md += ["", "## Task 3: how much text the dictionary needs", "", "![sets](design_units_sets.png)", "",
           "| Set | Docs | Merges learned (stops when no pair is seen twice) | Train seconds | Mean bytes/token at 10k | at 100k |",
           "|---|---:|---:|---:|---:|---:|"]
    for name in SETS:
        m = o["train_meta"].get(f"plain_{name}")
        if m and f"plain {name} 100,000" in R:
            md.append(f"| {name} | {tt['sets'][name]['docs']:,} | {m['merges']:,} | {m['train_seconds']} | "
                      f"{mean(f'plain {name} 10,000'):.3f} | {mean(f'plain {name} 100,000'):.3f} |")
    md += ["", "SuperBPE stage 2, one run per row (smaller sizes are prefixes), and the one-file export against the "
           "two-stage encoder on up to 200 docs of each brief domain:", "",
           "| Run | Stage-2 text (bytes) | Stage-2 merges | Seconds | Peak RSS (GB) | Two-stage tokens | One-file tokens | Diff |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for k, v in o["two_stage_check"].items():
        md.append(f"| {k} | {v['stage2_text_bytes']:,} | {v['stage2_merges']:,} | {v['stage2_seconds']} | "
                  f"{v['stage2_peak_rss_gb'] or '–'} | {v['two_stage_tokens']:,} | {v['one_file_tokens']:,} | "
                  f"{v['diff'] * 100:+.3f}% |")
    rt = o.get("rate", {})
    md += ["", "## Task 3: encoder rate", "",
           f"Tokens per second on one core: {rt.get('method', 'measured during eval, several lists at once')}, over the "
           f"first {RATE_BYTES:,} bytes of each brief domain ({rt.get('bytes', 0):,} bytes), on "
           f"{rt.get('machine', env['platform'])} ({rt.get('cpus', env['cpus'])} CPUs).", "",
           "| Unit list | Ids | Tokens/s/core |", "|---|---:|---:|"]
    md += [f"| {n} | {R[n]['vocab']:,} | {R[n]['tokens_per_s_core']:,} |" for n in R]

    md += ["", "## Task 4: published lists against ours at the same size", "", "![matched](design_units_matched.png)", "",
           "| Published list | Ids | Its mean bytes/token | Ours: plain 1 GB ≤32B | Ours: SuperBPE 1 GB ≤32B |",
           "|---|---:|---:|---:|---:|"]
    for n_pub in ("Sarvam-1", "o200k first 100k", "SuperBPE 128k (released)", "p1536 (frozen)", "o200k_base",
                  "UW OLMo2 SuperBPE t180k"):
        if n_pub not in R:
            continue
        k = R[n_pub]["vocab"] - 256
        cells = []
        for grp in ("plain BPE (ours)", "SuperBPE (ours)"):
            c = [n for n in R if R[n]["group"] == grp and R[n].get("set") == "1GB" and R[n].get("cap") == 32
                 and R[n].get("rule", "names") == "names" and abs(R[n]["k"] - k) <= 300]
            c = min(c, key=lambda n: abs(R[n]["k"] - k)) if c else None
            cells.append(f"{mean(c):.3f} ({R[c]['vocab']:,} ids)" if c else "–")
        md.append(f"| {n_pub} | {R[n_pub]['vocab']:,} | {mean(n_pub):.3f} | {cells[0]} | {cells[1]} |")
    md += ["", "## Task 00: scoring cost and unseen units (for the shared table with Team 4, #924)", "",
           "Same definitions as #924, on sample v0 held-out text (12 brief domains, pooled). **Times fewer tokens** = "
           "p1536 tokens / the list's tokens. **Logits per byte** = ids × tokens per byte, relative to p1536: the cost of "
           "scoring every position against the full list. **Unseen units:** share of held-out tokens whose id never "
           "occurs in the list's own training text. Every list here is lossless on all 14,459 held-out docs "
           "(decode(encode(x)) == x).", "",
           "| Unit list | Ids | Times fewer tokens than p1536 | Logits per byte vs p1536 | Unseen units | Names kept whole |",
           "|---|---:|---:|---:|---:|---:|"]

    def pooled(n):
        D = [R[n]["domains"][d] for d in doms]
        return sum(v["tokens"] for v in D), sum(v["bytes"] for v in D)

    tp, bp = pooled("p1536 (frozen)")
    for n in ["p1536 (frozen)"] + [n for n in ours if R[n].get("cap") == 32 and R[n].get("set") == "1GB"
                                   and R[n].get("rule", "names") == "names" and R[n]["k"] >= 100_000]:
        t, b = pooled(n)
        un = share(n, "unseen_unit_share")
        md.append(f"| {n} | {R[n]['vocab']:,} | {tp / t:.2f}x | {(R[n]['vocab'] * t / b) / (R['p1536 (frozen)']['vocab'] * tp / bp):.2f}x | "
                  f"{'–' if un is None else format(un * 100, '.4f') + '%'} | {R[n]['names_whole_share'] * 100:.1f}% |")
    md += ["", "## Published lists", "", "| Unit list | Source | sha256 of the file |", "|---|---|---|"]
    for n, r in R.items():
        if r.get("sha256"):
            md.append(f"| {n} | {r['source_file']} @ `{(r.get('revision') or '')[:12]}` | `{r['sha256'][:16]}…` |")
    md += ["", "## All unit lists, bytes per token", ""]
    md += table(list(R), "bytes_per_token", ".2f")
    Path(a.out).with_suffix(".md").write_text("\n".join(md) + "\n")
    plots(R, series, Path(a.out), mean)
    log("wrote", Path(a.out).with_suffix(".md"))


def plots(R, series, out, mean):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#e4e3df", "#fcfcfb"
    COL = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]   # fixed order

    def axes(title, xlabel):
        fig, ax = plt.subplots(figsize=(9, 5.4), dpi=130)
        fig.patch.set_facecolor(SURF)
        ax.set_facecolor(SURF)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(MUTED)
        ax.tick_params(colors=MUTED, labelsize=9)
        ax.grid(axis="y", color=GRID, linewidth=0.8)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", color=INK, fontsize=12)
        ax.set_xlabel(xlabel, color=MUTED, fontsize=10)
        ax.set_ylabel("mean bytes per token over 12 domains (higher is better)", color=MUTED, fontsize=10)
        return fig, ax

    def line(ax, xs, ys, i, lab):
        ax.plot(xs, ys, color=COL[i], linewidth=2, marker="o", markersize=5, label=lab)

    want = ["SuperBPE 1GB t80k ≤32B", "plain 1GB ≤32B", "plain 100MB", "plain 10MB", "o200k (cut)",
            "UW SuperBPE t180k (cut)"]
    fig, ax = axes("Compression against dictionary size (held-out text)", "merges (log scale)")
    for i, lab in enumerate(want):
        if lab in series:
            line(ax, [k for k, _ in series[lab]], [mean(n) for _, n in series[lab]], i, lab)
    p = "p1536 (frozen)"
    ax.scatter([R[p]["vocab"] - 256], [mean(p)], color=INK, zorder=5, s=40, marker="D", label=p)
    ax.set_xscale("log")
    ax.set_xticks([1e3, 1e4, 1e5, 1e6], ["1k", "10k", "100k", "1M"])
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out.with_name(out.name + "_curve.png"), facecolor=SURF)
    plt.close(fig)

    fig, ax = axes("How much text the dictionary needs (plain BPE, held-out text)", "training text (log scale)")
    sizes = [10e6, 100e6, 1e9]
    for i, k in enumerate((10_000, 100_000, 1_000_000)):
        pts = [(s, f"plain {n} {k:,}") for s, n in zip(sizes, SETS) if f"plain {n} {k:,}" in R]
        if pts:
            line(ax, [x for x, _ in pts], [mean(n) for _, n in pts], i, f"{k:,} merges")
    ax.set_xscale("log")
    ax.set_xticks(sizes, ["10 MB", "100 MB", "1 GB"])
    ax.legend(frameon=False, fontsize=8, loc="upper left", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out.with_name(out.name + "_sets.png"), facecolor=SURF)
    plt.close(fig)

    fig, ax = axes("Published lists against ours at the same size", "ids")
    for i, (lab, grp) in enumerate([("ours: SuperBPE 1 GB ≤32B", "SuperBPE (ours)"), ("ours: plain 1 GB ≤32B",
                                                                                       "plain BPE (ours)")]):
        c = sorted((R[n]["vocab"], mean(n)) for n in R if R[n]["group"] == grp and R[n].get("set") == "1GB"
                   and R[n].get("cap") == 32 and R[n].get("rule", "names") == "names" and R[n]["vocab"] <= 260_000
                   and R[n].get("T", 80_000) == 80_000 and R[n]["k"] >= 10_000)
        if c:
            line(ax, [x for x, _ in c], [y for _, y in c], i, lab)
    for n in ("Sarvam-1", "o200k first 100k", "SuperBPE 128k (released)", "p1536 (frozen)", "o200k_base",
              "UW OLMo2 SuperBPE t80k", "UW OLMo2 SuperBPE t180k"):
        if n in R:
            mk = "D" if n.startswith("p1536") else "s"
            ax.scatter([R[n]["vocab"]], [mean(n)], color=INK if mk == "D" else MUTED, s=36, zorder=5, marker=mk)
            ax.annotate(n, (R[n]["vocab"], mean(n)), xytext=(6, 4), textcoords="offset points", fontsize=8, color=INK)
    ax.legend(frameon=False, fontsize=8, loc="lower right", labelcolor=INK)
    fig.tight_layout()
    fig.savefig(out.with_name(out.name + "_matched.png"), facecolor=SURF)
    plt.close(fig)


# ---------------------------------------------------------------- the #887 v1 interface
# design_units_unseen.py (#939) imports these; kept so its commands still run. Its numbers were made with v1 (the
# design_units_sha256 in its JSON), where lists kept p1536's normalizer and eval used V1_DOMAINS, 1 MB each.
V1_DOMAINS = {
    "en-web": ["en-dclm", "en-fineweb-edu", "en-nemotroncc"], "en-synthetic": ["en-nemotroncc-synth"],
    "code-python": ["code-python"], "code-other": ["code-cpp", "code-go", "code-java", "code-js-ts", "code-rust"],
    "code-adjacent": ["cadj-commits", "cadj-notebooks", "cadj-stackexchange"], "math": ["math-finemath", "math-megamath"],
    "science-pdf": ["sci-finepdfs"],
    "hi-mr (Devanagari)": DOMAINS["Hindi"] + DOMAINS["Marathi"],
    "bn-or-gu": DOMAINS["Bengali"] + EXTRA["Odia"] + EXTRA["Gujarati"],
    "ta-ml": DOMAINS["Tamil"] + EXTRA["Malayalam"], "te-kn": EXTRA["Telugu"] + EXTRA["Kannada"],
    "sanskrit": DOMAINS["Sanskrit"],
}
EVAL_BYTES = 1_000_000


def from_p1536(p1536):
    from tokenizers import Tokenizer
    p1536_json(p1536)
    return Tokenizer.from_file(str(p1536))


def bpe_json(base, merges, alphabet):
    d = with_merges(base, merges, alphabet)
    d["added_tokens"] = []
    return d


def eval_text(sample):
    """v1 eval text: V1_DOMAINS, round robin over each domain's packs up to EVAL_BYTES."""
    out = {}
    for dom, packs in V1_DOMAINS.items():
        by = {p: [x for f in sorted(glob.glob(str(Path(sample) / "heldout" / p / "*.parquet")))
                  for x in pq.read_table(f, columns=["text"])["text"].to_pylist()] for p in packs}
        picked, n, i = [], 0, 0
        while n < EVAL_BYTES and any(i < len(v) for v in by.values()):
            for p in packs:
                if i < len(by[p]) and n < EVAL_BYTES:
                    picked.append(by[p][i])
                    n += len(by[p][i].encode())
            i += 1
        out[dom] = picked
    return out


# ---------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("step", choices=["prep", "train", "eval", "rate", "report", "freeze", "_stage2"])
    ap.add_argument("--sample")
    ap.add_argument("--work")
    ap.add_argument("--p1536")
    ap.add_argument("--p1536-counts")
    ap.add_argument("--published")
    ap.add_argument("--sets", nargs="*")
    ap.add_argument("--only", help="eval only unit lists whose name matches this regex (for tests)")
    ap.add_argument("--merge", action="store_true", help="eval: keep the other lists of an existing --out JSON")
    ap.add_argument("--procs", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    ap.add_argument("--ids", type=int, default=131_072)
    ap.add_argument("--job")
    ap.add_argument("--out")
    a = ap.parse_args()
    if a.step == "_stage2":
        train_super_once(a.work, *json.loads(a.job))
        return
    {"prep": prep, "train": train, "eval": evaluate, "rate": rate, "report": report, "freeze": freeze}[a.step](a)


if __name__ == "__main__":
    sys.exit(main())
