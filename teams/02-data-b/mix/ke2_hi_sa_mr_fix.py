#!/usr/bin/env python3
"""One-off cleanup of ke2_names_hi_sa_mr_v1.csv after the #1013 reviews.

Input : the names CSV as first pushed in #1013, plus ke2_wd_place_p31.tsv
        (Q-id -> Wikidata P31 'instance of' label and keep/drop verdict, fetched
        from Wikidata on 29 Nov 2026).
Output: the fixed names CSV (same path), with two new columns:
        wd_class (place rows: P31 label used for the place check) and reader.
Every drop is logged to ke2_names_hi_sa_mr_v1_dropped.tsv with its reason.
Usage : python3 ke2_hi_sa_mr_fix.py IN.csv ke2_wd_place_p31.tsv OUT.csv DROPPED.tsv
"""
import csv, re, sys, collections, unicodedata as ud
sys.path.insert(0, __import__('os').path.dirname(__file__) or '.')
from ke2_validate import aligned, regnal_ok, crime, VICTIM_QIDS, clean_deva, clean_latin, READER

def main(inp, p31, outp, dropp):
    rows = list(csv.DictReader(open(inp, encoding='utf-8')))
    cls = {}
    for line in open(p31, encoding='utf-8'):
        q, verdict, label = line.rstrip('\n').split('\t')
        if q == 'qid': continue
        cls[q] = (verdict, label)
    for i, r in enumerate(rows):
        r['_line'] = i + 2
        r['_orig'] = (r['name_deva'], r['name_latin'])
        r['name_deva'] = clean_deva(r['name_deva'])
        r['name_latin'] = clean_latin(r['name_latin'])
    drop = {}   # line -> reason
    qdrop = {}  # (lang, qid) -> reason (drops the whole item)
    for r in rows:
        key = (r['lang'], r['source_id'])
        d, l = r['name_deva'], r['name_latin']
        if crime(d, l):
            qdrop.setdefault(key, 'crime_or_victim')
        elif r['source_id'] in VICTIM_QIDS:
            qdrop.setdefault(key, 'crime_or_victim:Wikidata description says crime victim')
        elif r['kind'] == 'place' and cls.get(r['source_id'], ('drop', ''))[0] != 'keep':
            qdrop.setdefault(key, 'not_a_place:' + cls.get(r['source_id'], ('', 'no P31'))[1])
        elif not regnal_ok(d, l):
            drop[r['_line']] = 'regnal_number'
        elif r['kind'] == 'person' and re.search(r'\bof\b', l):
            drop[r['_line']] = 'extra_of_text'
        elif not aligned(d, l):
            drop[r['_line']] = 'not_word_aligned'
    for r in rows:
        k = (r['lang'], r['source_id'])
        if k in qdrop: drop[r['_line']] = qdrop[k]
    keep = [r for r in rows if r['_line'] not in drop]
    # every item keeps exactly one main row: promote the first surviving variant
    by = collections.defaultdict(list)
    for r in keep: by[(r['lang'], r['source_id'])].append(r)
    promoted = 0
    for k, rs in by.items():
        if not any(r['form'] == 'main' for r in rs):
            lv = [r for r in rs if r['form'] == 'latin_variant'] or rs
            lv[0]['form'] = 'main'; promoted += 1
    # dedupe
    seen = set(); out = []
    for r in keep:
        k = (r['name_deva'], r['name_latin'], r['lang'])
        if k in seen: drop[r['_line']] = 'duplicate'; continue
        seen.add(k); out.append(r)
    cols = ['name_deva','name_latin','lang','kind','source','source_id','licence','form','checked','wd_class','reader']
    with open(outp, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, lineterminator='\n'); w.writerow(cols)
        for r in out:
            r['wd_class'] = cls[r['source_id']][1] if r['kind'] == 'place' else ''
            r['reader'] = READER[r['lang']]
            w.writerow([r[c] for c in cols])
    byline = {r['_line']: r for r in rows}
    with open(dropp, 'w', encoding='utf-8', newline='') as f:
        w = csv.writer(f, delimiter='\t', lineterminator='\n')
        w.writerow(['v1_line','reason','name_deva','name_latin','lang','kind','source_id'])
        for ln in sorted(drop):
            r = byline[ln]; w.writerow([ln, drop[ln], r['_orig'][0], r['_orig'][1], r['lang'], r['kind'], r['source_id']])
    c = collections.Counter(v.split(':')[0] for v in drop.values())
    print('input rows', len(rows), 'kept', len(out), 'dropped', len(drop), 'promoted_to_main', promoted)
    for k, v in c.most_common(): print(' ', k, v)

if __name__ == '__main__':
    main(*sys.argv[1:5])
