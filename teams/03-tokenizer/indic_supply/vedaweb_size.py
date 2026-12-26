"""p1536 size of the Rigveda in VedaWeb (github.com/VedaWebProject/vedaweb-data, rigveda/versions/aufrecht.csv).
That text is CC BY-NC-SA 4.0 (teiHeader of rigveda/TEI/vedaweb_corpus.tei), so it is Out under the lab's licence rule;
this only measures how big a full Samhita is. The Devanagari line is approximate (IAST -> Devanagari after dropping
the accent marks; a few letters such as the Vedic l map imperfectly)."""
import csv, sys, unicodedata, json
from tokenizers import Tokenizer
from indic_transliteration import sanscript as S
tok = Tokenizer.from_file(sys.argv[2])
lines = [r[2] for r in csv.reader(open(sys.argv[1], encoding="utf-8"), delimiter="\t") if len(r) > 2]
iast = " ".join(lines)
noacc = unicodedata.normalize("NFC", "".join(c for c in unicodedata.normalize("NFD", iast) if c not in "\u0301\u0300"))
deva = S.transliterate(noacc, S.IAST, S.DEVANAGARI)
out = {k: {"words": len(t.split()), "bytes": len(t.encode()), "tokens": len(tok.encode(t, add_special_tokens=False).ids)}
       for k, t in (("iast_accented", iast), ("devanagari_no_accents", deva))}
print(json.dumps(out))
