"""Read-only scan: Markdown image links in sci-finepdfs, in the raw text and after the cleaner, by link target form.

usage: python3 -I scan_imgurl.py CLEAN_PY OUT_CSV PARQUET [PARQUET ...]
Runs the sci pipeline of clean.py in order (as scan_c7e.py does) and stops a document at its first drop.
Counts image links ![caption](target) by target form, in the raw text and in the cleaned text, and writes one row per
document that has an (image-url) link in its raw text. Changes no file but OUT_CSV.
"""
import collections
import csv
import importlib.util
import re
import sys
import time

import pyarrow.parquet as pq

clean_py, out_csv, paths = sys.argv[1], sys.argv[2], sys.argv[3:]
spec = importlib.util.spec_from_file_location("clean15", clean_py)
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)

PACK = "sci-finepdfs"
pipeline = [m for m in (*c._PIPELINES["sci"], c._shared_f1_rule, *c._SHARED)
            if c._ID[m] not in c.DISABLED_RULES and PACK in c.SCOPE[c._ID[m]]]
rules = [(c._ID[m], m()) for m in pipeline]
print("DA-C7-004 in the pipeline:", "DA-C7-004" in [r for r, _ in rules], "| rules:", len(rules))

LINK = re.compile(r"!\[([^\]\n]*)\]\(([^)\n]*)\)")  # any image link; caption and target as DA-C7-004 reads them
C7I = re.compile(r"image\d*(?:\.(?:png|jpe?g|gif|bmp|tiff?|svg|emf|wmf))?", re.I)  # DA-C7-004's target (clean.py 5878)
ANY_IMGURL = re.compile(r"image-url", re.I)


def form(target):
    t = target.strip()
    if C7I.fullmatch(t):
        return "c7_004_form"
    if t.lower() == "image-url":
        return "image-url"
    if not t:
        return "empty"
    if "://" in t or t.lower().startswith(("data:", "www.")):
        return "url"
    if "/" in t:
        return "path"
    return "other_bare"


def tally(text, links, docs, other):
    seen = set()
    for m in LINK.finditer(text):
        f = form(m.group(2))
        links[f] += 1
        seen.add(f)
        if f == "other_bare":
            other[m.group(2).strip()[:40]] += 1
    for f in seen:
        docs[f] += 1
    return seen


raw_links, raw_docs, raw_other = collections.Counter(), collections.Counter(), collections.Counter()
out_links, out_docs, out_other = collections.Counter(), collections.Counter(), collections.Counter()
imgurl_outside_links = collections.Counter()
read, rows = {}, []
t0 = time.perf_counter()
for path in paths:
    table = pq.read_table(path)
    cols = table.column_names
    tcol = "text" if "text" in cols else cols[0]
    icol = "doc_id" if "doc_id" in cols else ("id" if "id" in cols else None)
    texts = table.column(tcol).to_pylist()
    ids = table.column(icol).to_pylist() if icol else [f"row{i}" for i in range(len(texts))]
    read[path] = len(texts)
    source = path.rsplit("/", 2)[-2] if "Cap1-packs" in path else "diagnosis-500"
    for doc_id, raw in zip(ids, texts):
        raw_forms = tally(raw, raw_links, raw_docs, raw_other)
        in_links = sum(1 for m in LINK.finditer(raw) if form(m.group(2)) == "image-url")
        outside = len(ANY_IMGURL.findall(raw)) - in_links
        if outside:
            imgurl_outside_links["raw"] += outside
        d = {"doc_id": doc_id, "pack_id": PACK, "lang_label": "en", "text": raw}
        action, by = "keep", ""
        for rid, med in rules:
            a, text = med(d)
            if a == "drop":
                action, by = "drop", rid
                break
            if a == "fix" and text != d["text"]:
                action = "fix"
            d["text"] = text
        after = "" if action == "drop" else d["text"]
        out_forms = tally(after, out_links, out_docs, out_other)
        if "image-url" in raw_forms:
            imgurl = [m for m in LINK.finditer(raw) if form(m.group(2)) == "image-url"]
            after_imgurl = [m for m in LINK.finditer(after) if form(m.group(2)) == "image-url"]
            first = imgurl[0]
            line = raw[raw.rfind("\n", 0, first.start()) + 1: (raw.find("\n", first.end()) + 1 or len(raw) + 1) - 1]
            rows.append({"source": source, "doc_id": doc_id, "raw_chars": len(raw), "action": action, "dropped_by": by,
                         "imgurl_links_raw": len(imgurl), "imgurl_links_after": len(after_imgurl),
                         "imgurl_empty_caption_raw": sum(1 for m in imgurl if not m.group(1).strip()),
                         "c7_004_form_links_raw": sum(1 for m in LINK.finditer(raw) if form(m.group(2)) == "c7_004_form"),
                         "first_imgurl_line": line[:240].replace("\n", " "), "reader_label": "", "note": ""})

with open(out_csv, "w", encoding="utf-8", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]) if rows else ["source", "doc_id"])
    w.writeheader()
    w.writerows(sorted(rows, key=lambda r: (r["source"], -r["imgurl_links_raw"])))
print("documents read:", {p.rsplit("/", 3)[-3] + "/" + p.rsplit("/", 1)[-1]: n for p, n in read.items()}, "total", sum(read.values()))
print("raw   image links by target form:", dict(raw_links.most_common()))
print("raw   documents by target form:  ", dict(raw_docs.most_common()))
print("after image links by target form:", dict(out_links.most_common()))
print("after documents by target form:  ", dict(out_docs.most_common()))
print("'image-url' outside an image link (raw):", imgurl_outside_links["raw"])
print("top other_bare targets (raw):", raw_other.most_common(15))
print("documents with an (image-url) link, by action:", dict(collections.Counter(r["action"] for r in rows)))
print("rows written:", len(rows), "->", out_csv.rsplit("/", 1)[-1])
print(f"seconds: {time.perf_counter() - t0:.1f}")
