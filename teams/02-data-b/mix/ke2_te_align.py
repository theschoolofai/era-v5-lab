"""Word-alignment check for Telugu–Latin name pairs (Data B, KE2 R4 te).

A port of the check in ke2_validate.py (#1013) from Devanagari to Telugu: each Latin word must
line up, in order, with a Telugu word, by consonant skeleton; initials must match initials.
A word may match two or three joined words only at a higher similarity (MERGE_TH).
"""
import os
import re
import unicodedata as ud
from difflib import SequenceMatcher
from functools import lru_cache

_REQUIRED_RS_FUNCS = (
    "tskel_rs",
    "lskel_rs",
    "tsim_rs",
    "aligned_rs",
    "aligned_batch_rs",
)


def _rust_module():
    """Return the te_align_rs module only when explicitly opted in via TE_ALIGN_USE_RUST."""
    if os.environ.get("TE_ALIGN_USE_RUST", "").lower() not in ("1", "true", "yes"):
        return None
    import te_align_rs as rs
    missing = [name for name in _REQUIRED_RS_FUNCS if not callable(getattr(rs, name, None))]
    if missing:
        raise ImportError(f"te_align_rs does not expose {', '.join(missing)}")
    return rs

# Telugu consonants -> Latin skeleton letters (aspiration and retroflex dropped, as in ke2_validate.py)
TV = {'క': 'k', 'ఖ': 'k', 'గ': 'g', 'ఘ': 'g', 'ఙ': 'n', 'చ': 'c', 'ఛ': 'c', 'జ': 'j', 'ఝ': 'j', 'ఞ': 'n',
      'ట': 't', 'ఠ': 't', 'డ': 'd', 'ఢ': 'd', 'ణ': 'n', 'త': 't', 'థ': 't', 'ద': 'd', 'ధ': 'd', 'న': 'n',
      'ప': 'p', 'ఫ': 'p', 'బ': 'b', 'భ': 'b', 'మ': 'm', 'య': 'y', 'ర': 'r', 'ఱ': 'r', 'ల': 'l', 'ళ': 'l',
      'వ': 'v', 'శ': 's', 'ష': 's', 'స': 's', 'హ': 'h', 'ం': 'n', 'ః': 'h', 'ౘ': 'c', 'ౙ': 'j'}


def tskel(s, rm=0):
    rs = _rust_module()
    if rs is not None:
        return rs.tskel_rs(s, int(rm))
    s = ud.normalize('NFC', s).replace('క్ష', 'ks').replace('జ్ఞ', 'G')
    s = s.replace('ృ', 'ర').replace('ౄ', 'ర')            # vocalic r: కృష్ణ = Krishna
    s = re.sub(r'ం(?=$|[పఫబభమ])', 'మ', s)               # anusvara written m at a word end or before p/b/m (Puram, Palem)
    s = re.sub(r'వు$', '', s)                            # final -vu written -o/-u (రావు = Rao)
    if rm:  # డ can be written d or r in Latin
        s = s.replace('డ', 'ర')
    t = ''.join(c if c in 'ksG' else TV[c] for c in s if c in TV or c in 'ksG')
    t = re.sub(r'[hy]', '', t)
    return re.sub(r'(.)\1+', r'\1', t)


def lskel(s, mode=0):
    rs = _rust_module()
    if rs is not None:
        return rs.lskel_rs(s, int(mode))
    s = ud.normalize('NFKD', s.lower())
    s = ''.join(c for c in s if c.isalpha())
    s = s.replace('zh', 'l')  # Tamil names: Azhagam = అళగం
    if mode & 1: s = re.sub(r'dny|gy|jn', 'G', s)
    if mode & 2: s = re.sub(r'g(?=[ei])', 'j', s)
    if mode & 4: s = re.sub(r'm(?=[^aeiou])', 'n', s)
    if mode & 16: s = s.replace('b', 'v')
    if mode & 8: s = re.sub(r'(?<=[aeiou])[vw](?=[aeiou])', '', s)
    if mode & 32: s = re.sub(r'(?<=[aeiou])s(?=[aeiou])', 'j', s)  # museum: మ్యూజియం
    if mode & 64: s = s.replace('z', 's')  # Hafeez: హఫీస్
    for a, b in [('chh', 'C'), ('sh', 's'), ('ch', 'C'), ('th', 't'), ('dh', 'd'), ('bh', 'b'), ('ph', 'p'), ('gh', 'g'),
                 ('jh', 'j'), ('kh', 'k'), ('ck', 'k'), ('w', 'v'), ('z', 'j'), ('q', 'k'), ('f', 'p'), ('x', 'ks')]:
        s = s.replace(a, b)
    s = re.sub(r'c(?=[eiy])', 's', s)
    s = s.replace('c', 'k').replace('C', 'c')
    s = re.sub(r'[aeiou]', '', s)
    s = re.sub(r'[hy]', '', s)
    return re.sub(r'(.)\1+', r'\1', s)


# Telugu spellings of the Latin letter names, for initials
LET = {'a': ['ఎ', 'ఏ', 'అ', 'ఆ'], 'b': ['బి', 'బీ'], 'c': ['సి', 'సీ'], 'd': ['డి', 'డీ'], 'e': ['ఇ', 'ఈ'],
       'f': ['ఎఫ్'], 'g': ['జి', 'జీ'], 'h': ['హెచ్'], 'i': ['ఐ'], 'j': ['జె', 'జే'], 'k': ['కె', 'కే'],
       'l': ['ఎల్'], 'm': ['ఎం', 'ఎమ్'], 'n': ['ఎన్'], 'o': ['ఒ', 'ఓ'], 'p': ['పి', 'పీ'], 'q': ['క్యూ'],
       'r': ['ఆర్'], 's': ['ఎస్'], 't': ['టి', 'టీ'], 'u': ['యు', 'యూ'], 'v': ['వి', 'వీ'],
       'w': ['డబ్ల్యు', 'డబ్ల్యూ', 'డబ్లియు'], 'x': ['ఎక్స్'], 'y': ['వై'], 'z': ['జెడ్', 'జడ్']}
LET_ALL = sorted({t for v in LET.values() for t in v}, key=len, reverse=True)


def split_initials(w):
    """A Telugu word made only of glued letter names (ఎమ్మెస్ = M S) -> list of letters, else None."""
    w2 = w.replace('మ్మె', 'మ్ఎ').replace('న్నె', 'న్ఎ')  # gemination at the glue point
    out, i = [], 0
    while i < len(w2):
        for t in LET_ALL:
            if w2.startswith(t, i):
                out.append(t)
                i += len(t)
                break
        else:
            return None
    return out if len(out) > 1 else None


def tsim(d, l):
    rs = _rust_module()
    if rs is not None:
        return rs.tsim_rs(d, l)
    if len(l) == 1:  # a Latin initial must match a Telugu initial
        if d in LET.get(l.lower(), []):
            return 1.0
        k = tskel(d)
        return 1.0 if len(d) <= 3 and len(k) == 1 and k == lskel(l + 'a')[:1] else 0.0
    best = 0.0
    for mode in range(128):
        b = lskel(l, mode)
        for rm in (0, 1):
            a = tskel(d, rm)
            if not a and not b:
                return 1.0
            if a and b:
                best = max(best, SequenceMatcher(None, a, b).ratio())
    return best


TH = 0.66
MERGE_TH = 0.9


def tokens(te, latin):
    D = []
    for t in re.split(r'[\s.\-]+', ud.normalize('NFC', te)):
        if not t:
            continue
        parts = split_initials(t)
        D.extend(parts if parts else [t])
    L = []
    for t in re.split(r'[\s.\-]+', latin.replace("'", '').replace('’', '')):
        if not t:
            continue
        if re.fullmatch(r'[A-Z]{2,4}', t) and len(D) > 1:  # glued Latin initials such as JRD, AVS
            L.extend(t)
        else:
            L.append(t)
    return D, L


def aligned(te, latin, th=TH):
    rs = _rust_module()
    if rs is not None:
        return rs.aligned_rs(te, latin, float(th))
    D, L = tokens(te, latin)
    n, m = len(D), len(L)
    if not n or not m:
        return False

    @lru_cache(None)
    def f(i, j):
        if i == n and j == m:
            return True
        for di in (1, 2, 3):
            for dj in (1, 2, 3):
                if (di > 1 and dj > 1) or i + di > n or j + dj > m:
                    continue
                if dj > 1 and any(len(x) == 1 for x in L[j:j + dj]):
                    continue
                if di > 1 and len(L[j]) == 1:
                    continue
                if di > 1 and any(x in LET_ALL for x in D[i:i + di]):  # never glue a Telugu initial onto a word
                    continue
                if tsim(''.join(D[i:i + di]), ''.join(L[j:j + dj])) >= (th if di == dj == 1 else MERGE_TH) and f(i + di, j + dj):
                    return True
        return False

    return f(0, 0)


def aligned_batch(pairs, th=TH):
    rs = _rust_module()
    if rs is not None:
        return rs.aligned_batch_rs(list(pairs), float(th))
    return [aligned(te, lat, th) for te, lat in pairs]
