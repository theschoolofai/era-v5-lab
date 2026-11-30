#!/usr/bin/env python3
"""bn_marker_build.py - a longer Bengali marker (stop-word) list for Data B task 0, measured on Bengali and Assamese.

Task 0 (b) asks for a stop-word check next to the two language-ID models. The bn list in lang_label_config.json has
13 words. This script ranks Bengali function words by how many documents of BOTH bn packs hold them, then keeps a
word only if Assamese, which shares the Bengali script, rarely uses the same spelling. Assamese text: public
FineWeb-2 `asm_Beng` (ODC-By 1.0) at a pinned revision, the first ASSAMESE_DOCS documents of its train file; every one
of them holds at least 5 of the Assamese-only letters ৰ ৱ, so it is Assamese, not mislabelled Bengali.

A word is kept when (thresholds below, all in this file):
  1. it is a candidate: at most MAX_CP code points, no digit, no ৰ/ৱ, and among the TOP_N words ranked by
     min(document share in ind-bn-fw2, in ind-bn-sangraha-v); the 13 words of the current list are always added;
  2. its document share is at least MIN_BN_DF in each bn pack;
  3. its document share in the Assamese documents is at most MAX_AS_DF;
  4. the two bn packs agree: max(share) / min(share) <= MAX_PACK_RATIO (a news-only word such as জানান fails);
  5. it has at least MIN_CP code points (ও and এ are single letters that match by chance);
  6. it is a function word: NOT_FUNCTION lists the content words, numbers and adjectives with the reason.
Counts are documents that hold the word; words are split as lang_id.WORD does, after NFC (never NFKC).

  -> bn_marker_words.txt  the kept words, one per line (can be read as markers.bn.words_file in the config)
  -> bn_marker_words.csv  every candidate: shares in both bn packs and in Assamese, gloss, kept or why dropped

  $PY bn_marker_build.py --packs-dir <folder with ind-bn-fw2/Part_1/part-00000.parquet and ind-bn-sangraha-v/...>
"""
import argparse
import copy
import csv
import hashlib
import json
import unicodedata
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq

import lang_id

HERE = Path(__file__).resolve().parent
BN_PACKS = ["ind-bn-fw2", "ind-bn-sangraha-v"]
# the inline bn list of lang_label_config.json (13 words), read from the JSON itself: load_config also adds the
# words_file (#1061 wires bn_marker_words.txt in), so it would return inline plus file
CURRENT = list(json.loads((HERE / "lang_label_config.json").read_text(encoding="utf-8"))["markers"]["bn"]["words"])
SHARED_WITH_ASSAMESE = ["তিনি", "কিন্তু"]  # in CURRENT; dropped by rule 3 (Assamese writes them the same way)
TOP_N = 80
MAX_CP = 6
MIN_CP = 2
MIN_BN_DF = 0.19
MAX_AS_DF = 0.01           # Assamese share; the kept words are at least 19 times rarer there than in Bengali
MAX_PACK_RATIO = 1.3
ASSAMESE_ONLY = {"\u09f0", "\u09f1"}  # ৰ ৱ
FW2_REV = "af9c13333eb981300149d5ca60a8e9d659b276b9"
FW2_ASM = f"datasets/HuggingFaceFW/fineweb-2@{FW2_REV}/data/asm_Beng/train/000_00000.parquet"
ASSAMESE_DOCS = 20000
NOT_FUNCTION = {  # word: reason (a frequent word that is not a function word, so not a language marker)
    "সময়": "noun 'time'", "কথা": "noun 'word, talk'", "শুরু": "noun 'start'", "কাজ": "noun 'work'",
    "দিন": "noun 'day'", "বছর": "noun 'year'", "শেষ": "noun 'end'", "দেখা": "verbal noun 'seeing, meeting'",
    "এক": "number 'one'", "দুই": "number 'two'", "প্রথম": "ordinal 'first'", "গত": "adjective 'last, past'",
}
GLOSS = {  # short English gloss of each candidate, as read by a Bengali reader
    "করে": "does / having done", "ও": "and, also", "থেকে": "from", "এই": "this", "হয়": "is, happens",
    "করা": "doing (verbal noun)", "না": "not", "এবং": "and", "এ": "this / in", "হয়েছে": "has become",
    "জন্য": "for", "এক": "one", "নিয়ে": "taking, about", "তিনি": "he, she (honorific)", "তার": "his, her",
    "এর": "of this, 's", "একটি": "one, a", "করতে": "to do", "হবে": "will be", "মধ্যে": "in, among",
    "হয়ে": "having become", "করেন": "does (honorific)", "বলে": "saying that (quotative)", "যে": "that, who",
    "যায়": "goes, can be", "পর": "after", "সময়": "time", "তবে": "however", "আর": "and, more",
    "দিয়ে": "with, giving", "কথা": "word, talk", "সঙ্গে": "with", "বলেন": "says (honorific)", "তাদের": "their",
    "কিন্তু": "but", "করার": "of doing", "তা": "that, it", "সেই": "that", "আগে": "before", "শুরু": "start",
    "করেছে": "has done", "কিছু": "some", "রয়েছে": "there is", "তারা": "they", "হচ্ছে": "is happening",
    "করেছেন": "has done (honorific)", "ছিল": "was", "পারে": "can", "বা": "or", "কাছে": "near, to",
    "সব": "all", "নয়": "is not", "আরও": "more", "এখন": "now", "গত": "last, past", "কাজ": "work",
    "তাই": "so", "অনেক": "many", "দেখা": "seeing", "আছে": "is, has", "দিন": "day", "পরে": "later, after",
    "হতে": "to be", "দুই": "two", "ছিলেন": "was (honorific)", "নেই": "there is not", "এমন": "such",
    "দেওয়া": "giving", "বছর": "year", "প্রথম": "first", "আমাদের": "our", "আমরা": "we", "সে": "he, she",
    "দিকে": "towards", "জানান": "informs (news)", "দিতে": "to give", "গেছে": "has gone", "ওই": "that",
    "শেষ": "end", "যা": "what, which",
}


def words(text):
    """Distinct Bengali-block words of a text, split as lang_id.WORD does, after NFC."""
    out = set()
    for w in lang_id.WORD.findall(unicodedata.normalize("NFC", text or "")):
        if all(0x0980 <= ord(c) <= 0x09FF or c in "\u200c\u200d" for c in w):
            out.add(w)
    return out


def doc_shares(texts):
    df, n = Counter(), 0
    for t in texts:
        n += 1
        df.update(words(t))
    return {w: c / n for w, c in df.items()}, n


def pack_texts(path):
    return pq.read_table(path, columns=["text"]).column("text").to_pylist()


def assamese_texts(limit=ASSAMESE_DOCS):
    from huggingface_hub import HfFileSystem
    out = []
    with HfFileSystem().open(FW2_ASM, "rb", block_size=1 << 22) as f:
        pf = pq.ParquetFile(f)
        for g in range(pf.num_row_groups):
            out += pf.read_row_group(g, columns=["text"]).column("text").to_pylist()
            if len(out) >= limit:
                return out[:limit]
    return out


def candidates(share):
    """TOP_N eligible words by the lower of the two bn shares, plus the current list."""
    a, b = share
    def eligible(w):
        return len(w) <= MAX_CP and not any(c.isdigit() for c in w) and not (set(w) & ASSAMESE_ONLY)
    ranked = sorted((w for w in set(a) | set(b) if eligible(w)), key=lambda w: (-min(a.get(w, 0), b.get(w, 0)), w))
    rows = ranked[:TOP_N] + [w for w in CURRENT if w not in ranked[:TOP_N]]
    return sorted(rows, key=lambda w: (-min(a.get(w, 0), b.get(w, 0)), w))


def decide(w, d1, d2, das):
    """'kept' or the first rule the word fails."""
    lo, hi = min(d1, d2), max(d1, d2)
    if lo < MIN_BN_DF:
        return f"dropped: bn share {lo:.3f} < {MIN_BN_DF}"
    if das > MAX_AS_DF:
        return f"dropped: Assamese share {das:.4f} > {MAX_AS_DF}"
    if hi > MAX_PACK_RATIO * lo:
        return f"dropped: the two bn packs differ ({hi / lo:.2f} > {MAX_PACK_RATIO})"
    if len(w) < MIN_CP:
        return f"dropped: under {MIN_CP} code points"
    if w in NOT_FUNCTION:
        return f"dropped: {NOT_FUNCTION[w]}"
    return "kept"


def marker_votes(texts, cfg):
    """The check's own marker vote for each document, as lang_id.judge computes it (pack language bn, Bengali script):
    documents under min_letters or under half Bengali-script letters are not judged; the rest are split into
    paragraphs, the marker words of bn, as and sa_Beng are counted on them, and marker_vote names a language or
    'unknown'. Returns the count of each vote."""
    same_script = [lg for lg, sc in cfg["lang_script"].items() if sc == "Bengali"]
    votes = Counter()
    for t in texts:
        text = unicodedata.normalize("NFC", t or "")
        own, total = lang_id.letter_counts(text, "Bengali")
        if own < cfg["min_letters"] or own / total < 0.5:
            votes["not judged"] += 1
            continue
        paras = lang_id.paragraphs(text, "Bengali", cfg["min_paragraph_letters"])
        if not paras:
            paras = [(" ".join(lang_id.keep_script(text, "Bengali").split()), own)]
        votes[lang_id.marker_vote(lang_id.markers(" ".join(p for p, _ in paras), same_script, cfg), cfg)] += 1
    return dict(sorted(votes.items()))


def configs(kept):
    """The three bn marker lists compared: today's inline list; today's list plus the file (words_file is additive);
    the file alone, i.e. also removing the two words Assamese shares from the inline list."""
    base = lang_id.load_config()
    out = {}
    for name, words_ in (("today_13", CURRENT),
                         ("today_13_plus_file", CURRENT + [w for w in kept if w not in CURRENT]),
                         ("file_only", kept)):
        cfg = copy.deepcopy(base)
        cfg["markers"]["bn"]["words"] = list(words_)
        out[name] = cfg
    return out


def build(bn_texts, as_texts):
    (s1, n1), (s2, n2) = doc_shares(bn_texts[0]), doc_shares(bn_texts[1])
    sa, na = doc_shares(as_texts)
    rows = []
    for w in candidates((s1, s2)):
        d1, d2, das = s1.get(w, 0.0), s2.get(w, 0.0), sa.get(w, 0.0)
        rows.append({"word": w, "gloss": GLOSS.get(w, ""), "in_current_list": "yes" if w in CURRENT else "",
                     "df_ind_bn_fw2": round(d1, 4), "df_ind_bn_sangraha_v": round(d2, 4),
                     "df_assamese": round(das, 4), "decision": decide(w, d1, d2, das)})
    return rows, {"docs": {BN_PACKS[0]: n1, BN_PACKS[1]: n2, "assamese": na}}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--packs-dir", required=True, type=Path)
    a = ap.parse_args()
    paths = [a.packs_dir / p / "Part_1" / "part-00000.parquet" for p in BN_PACKS]
    as_t = assamese_texts()
    ras = sum(1 for t in as_t if sum(t.count(c) for c in ASSAMESE_ONLY) >= 5)
    bn_t = [pack_texts(p) for p in paths]
    rows, stats = build(bn_t, as_t)
    kept = [r["word"] for r in rows if r["decision"] == "kept"]
    stats["marker_votes"] = {name: {BN_PACKS[0]: marker_votes(bn_t[0], cfg), BN_PACKS[1]: marker_votes(bn_t[1], cfg),
                                    "assamese": marker_votes(as_t, cfg)}
                             for name, cfg in configs(kept).items()}
    (HERE / "bn_marker_words.txt").write_text(
        "# Bengali marker words (task 0 stop-word check), built by bn_marker_build.py; do not edit by hand\n"
        + "\n".join(kept) + "\n", encoding="utf-8")
    with open(HERE / "bn_marker_words.csv", "w", encoding="utf-8", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        wr.writeheader()
        wr.writerows(rows)
    stats.update({
        "bn_parts_sha256": {p.parent.parent.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
        "assamese": {"source": FW2_ASM, "docs": len(as_t), "docs_with_5_or_more_ra_wa": ras,
                     "text_sha256": hashlib.sha256("\n\x00".join(as_t).encode("utf-8")).hexdigest()},
        "candidates": len(rows), "kept": len(kept),
        "current_kept": [w for w in CURRENT if w in kept], "current_dropped": [w for w in CURRENT if w not in kept],
        "thresholds": {"TOP_N": TOP_N, "MAX_CP": MAX_CP, "MIN_CP": MIN_CP, "MIN_BN_DF": MIN_BN_DF,
                       "MAX_AS_DF": MAX_AS_DF, "MAX_PACK_RATIO": MAX_PACK_RATIO, "ASSAMESE_DOCS": ASSAMESE_DOCS}})
    print(json.dumps(stats, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
