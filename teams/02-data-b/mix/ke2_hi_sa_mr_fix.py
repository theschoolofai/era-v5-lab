#!/usr/bin/env python3
"""One-off cleanup of ke2_names_hi_sa_mr_v1.csv after the #1013 reviews.

Input : the names CSV as first pushed in #1013, plus ke2_wd_place_p31.tsv
        (Q-id -> Wikidata P31 'instance of' label and keep/drop verdict, fetched
        from Wikidata on 29 Nov 2026).
Output: the fixed names CSV (same path), with two new columns:
        wd_class (place rows: P31 label used for the place check) and reader.
Every drop is logged to ke2_names_hi_sa_mr_v1_dropped.tsv with its reason (crime/victim rows: Q-id and reason only, no name text).
Usage : python3 ke2_hi_sa_mr_fix.py IN.csv ke2_wd_place_p31.tsv OUT.csv DROPPED.tsv
"""
import csv, re, sys, collections, unicodedata as ud
sys.path.insert(0, __import__('os').path.dirname(__file__) or '.')
from ke2_validate import aligned, regnal_ok, crime, VICTIM_QIDS, is_structure, ADDED_WORD, clean_deva, clean_latin, READER, PARTICLES

# Second review pass (29 Nov 2026): a reader-style read of the place rows, the person rows the checks flag as borderline,
# and all Devanagari with stray spaces. Key = (lang, Q-id, Latin as in the first cleanup); action; value or reason.
REVIEW2 = [
    ('hi', 'Q4693686', 'Agra Province', 'drop', 'translated word (Province = प्रांत)'),
    ('hi', 'Q4900984', 'Bhander Plateau', 'drop', 'translated word (Plateau = पठार)'),
    ('mr', 'Q6343582', 'Kaas Plateau', 'drop', 'translated word (Plateau = पठार)'),
    ('hi', 'Q13118215', 'New Delhi', 'drop', 'translated word (New = नई)'),
    ('hi', 'Q17079106', 'New Gurgaon', 'drop', 'translated word (New = नया) and Gurgaon/गुरुग्राम differ'),
    ('sa', 'Q987', 'New Delhi', 'drop', 'translated word (New = नव)'),
    ('sa', 'Q66278313', 'Jammu and Kashmir', 'drop', 'Latin adds "and"'),
    ('sa', 'Q331603', 'Bhimbetka rock shelters', 'drop', 'translated words (rock shelters = शिलाश्रयाः)'),
    ('mr', 'Q6733999', 'Mahim Creek', 'drop', 'translated word (Creek = खाडी)'),
    ('mr', 'Q7710235', 'Thane Creek', 'drop', 'translated word (Creek = खाडी)'),
    ('mr', 'Q15244088', 'Malad Creek', 'drop', 'translated word (Creek = खाडी)'),
    ('sa', 'Q80338', 'Bengal', 'drop', 'different name (Vanga / Bengal)'),
    ('sa', 'Q200667', 'Ladakh', 'drop', 'Devanagari is the adjective Ladakhi'),
    ('sa', 'Q7553262', 'Sodhe', 'drop', 'different name (Sonda / Sodhe)'),
    ('hi', 'Q17054974', 'Himani Chamunda', 'drop', 'Devanagari adds आदि'),
    ('hi', 'Q6354398', 'Kalpeshwar', 'drop', 'Devanagari adds केदार'),
    ('sa', 'Q1025468', 'Ajmer', 'drop', 'different place (Jalore / Ajmer)'),
    ('sa', 'Q212332', 'Kanchipuram', 'drop', 'Latin adds -puram'),
    ('mr', 'Q38249721', 'Sawali Vihir Bk', 'drop', 'Latin abbreviates बुद्रुक as Bk'),
    ('sa', 'Q6350176', 'Kalaigaon', 'drop', 'different spelling (कजल्गाव् / Kalaigaon)'),
    ('hi', 'Q4837299', 'Baba Gurdit Singh', 'drop', 'Latin adds Baba'),
    ('hi', 'Q5304338', 'Dr. Rajasekhar', 'drop', 'Latin adds Dr.'),
    ('sa', 'Q984634', 'Dr. Rajkumar', 'drop', 'Latin adds Dr.'),
    ('sa', 'Q31340258', 'Basanti Devi Bisht', 'drop', 'Latin adds Devi'),
    ('sa', 'Q55780', 'Samarth Ramdas Swami', 'drop', 'Guru / Swami differ'),
    ('mr', 'Q3506415', 'Swami Muktananda', 'drop', 'Latin adds Swami'),
    ('mr', 'Q3635707', 'Swami Ranganathananda', 'drop', 'Latin adds Swami'),
    ('mr', 'Q4741486', 'Ambili Devi', 'drop', 'Latin adds Devi'),
    ('hi', 'Q400849', 'Ahmad Wali', 'drop', 'Ali / Wali differ'),
    ('hi', 'Q512947', 'Ashrita Fur', 'drop', 'फुरमान / Fur differ'),
    ('hi', 'Q4160503', 'Deepali Joshi-Shah', 'drop', 'Deepika / Deepali differ'),
    ('hi', 'Q3077438', 'Jag Mundhra', 'drop', 'जगमोहन / Jag differ'),
    ('hi', 'Q3350065', 'Nirode Chowdhury', 'drop', 'निरोब / Nirode differ'),
    ('hi', 'Q3374204', 'Peeya Rai Chowdhary', 'drop', 'राज / Rai differ'),
    ('hi', 'Q3351160', 'Rahul Dev Burman', 'drop', 'initials against full names'),
    ('hi', 'Q7288493', 'Ram Karan Sharma', 'drop', 'Mishra / Sharma differ'),
    ('hi', 'Q2770733', 'Ravjibhai Manibhai Patel', 'drop', 'मणिलाल / Manibhai differ'),
    ('hi', 'Q283512', 'Sidhique', 'drop', 'सिध्दगी / Sidhique differ'),
    ('hi', 'Q2722841', 'Surita Narain', 'drop', 'सुनीता / Surita differ'),
    ('mr', 'Q2722841', 'Surita Narain', 'drop', 'सुनीता / Surita differ'),
    ('hi', 'Q2721694', 'Tina Ambani', 'drop', 'Munim / Ambani differ'),
    ('sa', 'Q61193', 'Bal Thackeray', 'drop', 'Balasaheb / Bal differ'),
    ('mr', 'Q61193', 'Bal Thackeray', 'drop', 'Balasaheb / Bal differ'),
    ('sa', 'Q771686', 'Basava', 'drop', 'Basaveshwara / Basava differ'),
    ('sa', 'Q314394', 'Jyotirao Phule', 'drop', 'Jyotiba / Jyotirao differ'),
    ('sa', 'Q6374850', 'Kasturbhai Lalbhai', 'drop', 'Latin adds Lalbhai'),
    ('sa', 'Q8462', 'Timur', 'drop', 'Taimurlang / Timur differ'),
    ('sa', 'Q3633956', 'Udayana', 'drop', 'Latin drops -acharya'),
    ('mr', 'Q179266', 'Jiddu Krishnamurti', 'drop', 'initial against full name'),
    ('mr', 'Q191311', 'Lakshmi Mittal', 'drop', 'Latin drops -nivas'),
    ('mr', 'Q3764358', 'Marri Chenna Reddy', 'drop', 'initial against full name'),
    ('mr', 'Q3191769', 'Kathir', 'drop', 'Kadir / Kathir differ'),
    ('mr', 'Q3518013', 'Nara Chandrababu Naidu', 'drop', 'initial against full name'),
    ('mr', 'Q3632656', 'Achyut Patwardhan', 'drop', 'Latin drops -rao'),
    ('mr', 'Q3528348', 'Bhupinder Singh', 'drop', 'Devanagari adds Senior'),
    ('mr', 'Q4673984', 'Achyuta Samanta', 'drop', 'Latin drops -nand'),
    ('mr', 'Q5226518', 'Dasarath Debbarma', 'drop', 'Dev / Debbarma differ'),
    ('hi', 'Q5226518', 'Dasarath Debbarma', 'drop', 'Deb / Debbarma differ'),
    ('mr', 'Q5517558', 'Gajananrao Joshi', 'drop', 'Gajananbuva / Gajananrao differ'),
    ('mr', 'Q6442880', 'Kuldeep Rai Sharma', 'drop', 'राज / Rai differ'),
    ('mr', 'Q7238206', 'Prakashbapu Vasantdada Patil', 'drop', 'Vasantrao / Vasantdada differ'),
    ('mr', 'Q6732740', 'Mahadeorao Sukaji Shivankar', 'drop', 'Mahadev / Mahadeorao differ'),
    ('mr', 'Q6355575', 'Kamala Das Gupta', 'drop', 'misspelt Devanagari (कलमा for Kamala)'),
    ('mr', 'Q7131285', 'Pankaj Jha', 'drop', 'जहाँ / Jha differ'),
    ('mr', 'Q7671204', 'TP Sudhindra', 'drop', 'initial against TP'),
    ('mr', 'Q7306930', 'Reena Kaushal Dharmshaktu', 'drop', 'धर्माक्षु / Dharmshaktu differ'),
    ('mr', 'Q7293713', 'Raosaheb Dadarao Danve', 'drop', 'Latin drops पाटील'),
    ('mr', 'Q16901223', 'Rammohan Naidu Kinjarapu', 'drop', 'initial against full name'),
    ('hi', 'Q4853136', 'Balwantrai Bhatt', 'drop', 'garbled Devanagari'),
    ('hi', 'Q5203819', 'D. Sreeram Kumar', 'drop', 'garbled Devanagari'),
    ('hi', 'Q6080075', 'Isher Judge Ahluwalia', 'drop', 'garbled Devanagari'),
    ('hi', 'Q6437174', 'Kris Gopalakrishnan', 'drop', 'garbled Devanagari'),
    ('hi', 'Q3634666', 'Kinnaur Kailash', 'deva', 'किन्नर कैलाश'),
    ('hi', 'Q2721992', 'Mahakaleshwar Jyotirlinga', 'deva', 'महाकालेश्वर ज्योतिर्लिंग'),
    ('sa', 'Q454703', 'Guru Amar Das', 'deva', 'गुरु अमर दास'),
    ('sa', 'Q465072', 'Mata Amritanandamayi', 'deva', 'माता अमृतानन्दमयी'),
    ('mr', 'Q612167', 'Anu Malik', 'deva', 'अनु मलिक'),
    ('mr', 'Q3633497', 'Syed Sibtey Razi', 'deva', 'सैय्यद सिब्टी रजी'),
    ('mr', 'Q3347330', 'Gopalkrishna Gandhi', 'deva', 'गोपालकृष्ण गांधी'),
    ('mr', 'Q2445542', 'Karad', 'deva', 'कऱ्हाड'),
    ('hi', 'Q2048851', 'A. M. Rajah', 'deva', 'ए. एम्. राजह'),
    ('hi', 'Q1010258', 'B. G. Kher', 'deva', 'बी. जी. खेर'),
    ('hi', 'Q5890746', 'Homi J.H. Taleyarkhan', 'deva', 'होमी जे. एच. तलैयारखां'),
    ('hi', 'Q3595254', 'V. R. Krishna Iyer', 'deva', 'वी. आर. कृष्ण अय्यर'),
    ('hi', 'Q4967969', 'Brij Bhushan Sharan Singh', 'deva', 'ब्रिज भूषन शरण सिंह'),
    ('mr', 'Q4967969', 'Brij Bhushan Sharan Singh', 'deva', 'ब्रिज भूषन शरण सिंह'),
    ('mr', 'Q13116668', 'Kohoj', 'latin', 'Kohojgad'),
    ('mr', 'Q20584295', 'Suamargad', 'latin', 'Sumargad'),
    ('hi', 'Q5512473', 'Dr.G. Sanjeeva Reddy', 'latin', 'Dr. G. Sanjeeva Reddy'),
    ('hi', 'Q5890746', 'Homi J.H. Taleyarkhan', 'latin', 'Homi J. H. Taleyarkhan'),
    ('hi', 'Q5623262', 'Gwalior Rural', 'drop', 'Latin adds Rural'),
    ('hi', 'Q522048', 'K.Kamarajar', 'drop', 'कामराजी / Kamarajar differ'),
    ('mr', 'Q522048', 'K.Kamarajar', 'drop', 'कामराज / Kamarajar differ'),
    ('mr', 'Q4661576', 'Aangnechi wadi', 'drop', 'अंगणेवाडी / Aangnechi wadi differ'),
    ('hi', 'Q5967915', 'I.V.Chalapati Rao', 'latin', 'I. V. Chalapati Rao'),
]

def tidy_latin(s):
    s = re.sub(r'\.(?=[A-Z])', '. ', s)                                    # 'I.V.Chalapati' -> 'I. V. Chalapati'
    return ' '.join(w[:1].upper() + w[1:] if w[:1].islower() and w not in PARTICLES | {'of', 'and', 'the'} else w for w in s.split(' '))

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
    r2 = collections.defaultdict(list)
    for a, b, c, d, e in REVIEW2: r2[(a, b, c)].append((d, e))
    used = set(); changed = collections.Counter()
    for r in rows:
        k = (r['lang'], r['source_id'], r['name_latin'])
        if k in r2:
            used.add(k)
            for act, val in r2[k]:
                if act == 'drop': drop[r['_line']] = 'reader_review_2:' + val
                elif act == 'deva': r['name_deva'] = val; changed['review2_deva'] += 1
                else: r['name_latin'] = val; changed['review2_latin'] += 1
        t = tidy_latin(r['name_latin'])
        if t != r['name_latin']: r['name_latin'] = t; changed['latin_case_or_dot_space'] += 1
    missing = set(r2) - used
    assert not missing, missing
    qdrop = {}  # (lang, qid) -> reason (drops the whole item)
    for r in rows:
        key = (r['lang'], r['source_id'])
        d, l = r['name_deva'], r['name_latin']
        if r['_line'] in drop:
            continue
        if crime(d, l):
            qdrop.setdefault(key, 'crime_or_victim')
        elif r['source_id'] in VICTIM_QIDS:
            qdrop.setdefault(key, 'crime_or_victim:Wikidata description: crime victim, or known mainly for a crime')
        elif r['kind'] == 'place' and cls.get(r['source_id'], ('drop', ''))[0] != 'keep':
            qdrop.setdefault(key, 'not_a_place:' + cls.get(r['source_id'], ('', 'no P31'))[1])
        elif r['kind'] == 'place' and is_structure(cls[r['source_id']][1], r['source_id']):
            qdrop.setdefault(key, 'not_a_place:man-made structure (' + cls[r['source_id']][1] + ')')
        elif (r['lang'], r['source_id'], l) in ADDED_WORD:
            drop[r['_line']] = 'reader_review_3:Latin adds a word the Devanagari lacks'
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
            r = byline[ln]
            # crime / victim / private-person rows: Wikidata id and reason only, no name text
            nm = ('', '') if drop[ln].startswith('crime_or_victim') or r['source_id'] in VICTIM_QIDS else r['_orig']
            w.writerow([ln, drop[ln], nm[0], nm[1], r['lang'], r['kind'], r['source_id']])
    c = collections.Counter(v.split(':')[0] for v in drop.values())
    print('input rows', len(rows), 'kept', len(out), 'dropped', len(drop), 'promoted_to_main', promoted, 'changed', dict(changed))
    for k, v in c.most_common(): print(' ', k, v)

if __name__ == '__main__':
    main(*sys.argv[1:5])
