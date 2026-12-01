r"""E5d's scores and outcome: the readers' answers (view_e5d_sheets.py's answer files) against the key of
h3_e5d_sheets.py, under E5d's decision rules (frozen 30 Nov).

Each E5d sheet is read by two readers, who answer yes, no or unsure for each item: is one text a translation of the
other? This script joins their answer files to the key (key/<pair>_key.csv: each item's band and bucket, the encoder
it was drawn for, its coverage and qualifies per encoder, and for a control the expected answer). A sheet's answers are
read only once all its readers have sent theirs (rule 8). Rule 8 is also checked here: --readers says, for every
reader role, whether the reader was blind (had not seen the sheet's key), and a reader who was not blind is left out
of the kappa, or counted only with --count-non-blind, which the log reports; the log prints every reader's blind
field (TSAI's review of #1090, 30 Nov). Per language pair it gives:

  - each reader's answers, and the consensus (rule 1): yes when all readers say yes, no when all say no, split when
    yes and no are both given, unsure when any says unsure, missing when any left the item blank. Split and unsure
    items are counted, never broken, and stay out of the sweep;
  - the reader check (rule 2), on the controls with a known answer (read_translation, read_not_translation): a reader
    passes with at most MAX_WRONG wrong answers and a known translation answered yes; unsure is not wrong. A control
    drawn unread (control_source low_both_encoders, h3_e5d_controls.py) that a reader answers "yes" is listed in
    to_check, for a reader of that language. A known-answer control that every reader contradicts is contested. The
    check is made in the worst case (contested labels stand, to_check items are wrong) and the best case (contested
    controls dropped, to_check items right): pass or fail when the two agree, else pending, and only then are the
    contested and to_check controls read again;
  - agreement and Cohen's kappa (rule 3) over yes, no and unsure on the candidates only, which decides (at least
    MIN_KAPPA; undefined fails); also, reported, on all items and on the items both readers answered yes or no. Only
    blind readers are counted (rule 8): with fewer than two, the kappa is undefined;
  - the candidates by bucket and band (with how many the band held, from e5d_summary.json), and by the encoder they
    were drawn for;
  - per encoder, on the candidates drawn for it (rules 4 to 6), a sweep at each of their coverage values from LOW_CUT
    to 1.0: the candidates at or above the cut and below it, by consensus; the precision; and the E5c pairs estimated
    at or above it, each candidate weighted by its band's available / drawn. A candidate with no coverage is below
    every cut. The cut is the lowest with no "no" at or above it and at least MIN_YES "yes". The encoder kept is the
    one with more "yes" above its cut; PINNED on a tie, or when no encoder sets a cut;
  - the outcome with every reason that applies (rule 7), and the candidates that qualify at E5c's settings but both
    readers called not a translation. A language pair in --removal-on keeps the removal TSAI turned on, and E5d
    reports.

HOW TO RUN IT
=============
numpy and pyarrow; no model and no network. Paths are relative to the repository root, and it writes only to out/.

    python3 teams/01-data-a/dedup/h3_e5d_labels.py --sheets-out out/e5d_e5c --labels out/e5d_labels \
        --readers teams/01-data-a/dedup/h3_e5d_readers.csv --out out/e5d_scores --removal-on hi-en

--sheets-out  h3_e5d_sheets.py's out folder: e5d_summary.json (status complete) and key/<pair>_key.csv, each with the
              sha256 that e5d_summary.json recorded
--labels      the answer files as the readers sent them: <pair>-reader<k>-<name>.csv (item, translation, note), as
              view_e5d_sheets.py writes them. Other files are ignored (counted, not named). One file per reader role.
--readers     rule 8 per reader role, a CSV with the columns role (<pair>_reader<k>), blind (yes or no: had the reader
              seen the sheet's key?) and basis (why; no names). Every reader role of the sheets is listed once.
--count-non-blind  count a reader who was not blind in the kappa; the log and e5d_scores.json say so
--removal-on  the language pairs whose H3 removal TSAI has turned on (hi-en, 27 Nov): they keep that setting

WHAT IT WRITES
==============
  e5d_scores.json  per language pair: the readers in, their answers, agreement, controls, the reader check, to_check,
                   the candidates by bucket, band and encoder, the sweeps, the qualifying candidates and the outcome;
                   the rules and the inputs' sha256. Readers are named by role (sa-en_reader1), never by name, and it
                   holds no text, so it can go in jobs/logs/.
  e5d_items.csv    one row per item of a scored sheet: pair, source, bucket, band, encoder drawn for, expected answer
                   and kind (controls), coverage and qualifies per encoder, each reader's answer, the consensus and
                   to_check. IDs, scores and answers only, so it can go in jobs/logs/.
  e5d_notes.csv    the readers' notes (item, reader role, note). Notes are free text and may quote a document: this file
                   stays in out/. They are for the report and never change an answer.

It refuses an answer file with other columns, an item that is not on the key, an item twice, an answer other than yes,
no, unsure or empty, and two files for one reader role; a key whose sha256 is not the one e5d_summary.json recorded;
a --readers file with other columns, a reader role missing, unknown or listed twice, a blind other than yes or no, or
an empty basis; and a --removal-on pair that is not on the sheets. An item missing from an answer file counts as
unanswered. status is "complete" when every reader role has answered every item, else "partial", with what is
missing.
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, platform, re, time  # noqa: E401,E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.compute as pc  # noqa: E402
import pyarrow.csv as pacsv  # noqa: E402

REPO = Path(__file__).resolve().parents[3]   # teams/01-data-a/dedup/h3_e5d_labels.py -> the repository root
LABEL_COLUMNS = ["item", "translation", "note"]                   # view_e5d_sheets.py's answer file
ANSWERS = ["yes", "no", "unsure"]                                  # answer codes 0, 1, 2
BLANK = 3                                                          # answer code of an unanswered item
CONSENSUS = ["yes", "no", "split", "unsure", "missing"]            # consensus codes 0 to 4
LABEL_NAME = re.compile(r"^(?P<pair>[a-z]{2,3}-[a-z]{2,3})-reader(?P<reader>\d+)(?:-[A-Za-z0-9_.-]+)?\.csv$")
READER_COLUMNS = ["role", "blind", "basis"]                        # --readers: rule 8 per reader role
UNREAD = "low_both_encoders"                                       # h3_e5d_controls.py's controls drawn unread
KEY_STRINGS = ("item", "source", "band", "bucket", "drawn_for", "expected", "control_source")
LOW_CUT = 0.30                                                     # rule 4: the lowest cut; nothing below was sampled
MIN_YES = 5                                                        # rule 4: agreed translations at or above a cut
MAX_WRONG = 1                                                      # rule 2: wrong answers on the known-answer controls
MIN_KAPPA = 0.6                                                    # rule 3: on the candidates
FROZEN = "2026-11-30"                                              # the rules, frozen at TSAI's review of #1027
BLIND_RULE = "2026-11-30"                                          # rule 8 in code, at TSAI's review of #1090
PINNED = "labse"                                                   # rule 5: kept on a tie, or when no cut is set


def out_dir(path):
    out = REPO / path
    if Path(path).is_absolute() or not out.resolve().is_relative_to((REPO / "out").resolve()):
        sys.exit(f"ERROR: --out must be inside out/ in the repository root, not {path!r}")
    return out


def read_csv(data, types, what):
    data = data[3:] if data.startswith(b"\xef\xbb\xbf") else data
    try:
        return pacsv.read_csv(pa.BufferReader(data), parse_options=pacsv.ParseOptions(newlines_in_values=True),
                              convert_options=pacsv.ConvertOptions(strings_can_be_null=True, column_types=types))
    except pa.ArrowInvalid as e:
        sys.exit(f"ERROR: {what}: not a CSV file that can be read ({e})")


def col(table, name):
    if name not in table.column_names:
        return pa.nulls(table.num_rows, pa.string())
    return table.column(name).combine_chunks()


def text(table, name):
    return pc.fill_null(pc.cast(col(table, name), pa.string()), "")


def mask(x):
    return np.asarray(pc.fill_null(x, False).to_numpy(zero_copy_only=False), bool)


def pick(arr, sel):
    """The values of arr where the numpy mask sel is true."""
    return arr.filter(pa.array(sel, pa.bool_()))


def floats(table, name):
    """The column as float64, null where empty (a coverage the encoder did not list)."""
    return pc.cast(col(table, name), pa.float64())


def flags(table, name):
    c = col(table, name)
    if pa.types.is_boolean(c.type):
        return mask(c)
    return mask(pc.equal(pc.utf8_lower(pc.cast(c, pa.string())), "true"))


def counts(codes, names):
    return dict(zip(names, np.bincount(codes, minlength=len(names)).tolist()))


def load_summary(sheets_out):
    path = sheets_out / "e5d_summary.json"
    if not path.is_file():
        sys.exit(f"ERROR: no e5d_summary.json in {sheets_out}: --sheets-out must be h3_e5d_sheets.py's out folder")
    summary = json.loads(path.read_text(encoding="utf-8"))
    if summary.get("status") != "complete":
        sys.exit(f"ERROR: {path}: status {summary.get('status')!r}, not 'complete': the sheets run did not finish")
    return summary


def load_key(sheets_out, pair, summary):
    rel = f"key/{pair}_key.csv"
    path = sheets_out / rel
    if not path.is_file():
        sys.exit(f"ERROR: no {rel} in {sheets_out}")
    data = path.read_bytes()
    got, want = hashlib.sha256(data).hexdigest(), summary.get("outputs", {}).get(rel)
    if got != want:
        sys.exit(f"ERROR: {rel}: sha256 {got[:16]} is not the {str(want)[:16]} that e5d_summary.json recorded; "
                 f"score against the key the sheets were made with")
    key = read_csv(data, {c: pa.string() for c in KEY_STRINGS}, rel)
    items = col(key, "item")
    if items.null_count or pc.count_distinct(items).as_py() != key.num_rows:
        sys.exit(f"ERROR: {rel}: every item needs a distinct, nonempty ID")
    return key, got


def find_labels(labels_dir, pairs, readers):
    """{reader role: answer file} for the files named <pair>-reader<k>-<name>.csv, and how many files were ignored."""
    if not labels_dir.is_dir():
        sys.exit(f"ERROR: --labels {labels_dir} is not a folder")
    files, ignored = {}, 0
    for path in sorted(labels_dir.glob("*.csv")):                 # the answer files
        m = LABEL_NAME.match(path.name)
        if not m or m["pair"] not in pairs or not 1 <= int(m["reader"]) <= readers:
            ignored += 1
            continue
        role = f"{m['pair']}_reader{int(m['reader'])}"
        if role in files:
            sys.exit(f"ERROR: --labels holds two answer files for {role}; keep one")
        files[role] = path
    return files, ignored


def load_readers(path, pairs, n_readers):
    """Rule 8 per reader role, from --readers: ({role: {"blind": bool, "basis": str}}, the file's sha256). Every reader
    role of these sheets is listed once, blind yes or no, with a basis; anything else exits."""
    if not path.is_file():
        sys.exit(f"ERROR: --readers {path.name}: no such file; it says, for every reader role, whether the reader was "
                 f"blind (rule 8)")
    data = path.read_bytes()
    t = read_csv(data, {c: pa.string() for c in READER_COLUMNS}, "--readers")
    if t.column_names != READER_COLUMNS:
        sys.exit(f"ERROR: --readers: columns {t.column_names}, not {READER_COLUMNS}")
    roles = text(t, "role").to_pylist()                           # one row per reader role (a few)
    blind = pc.utf8_lower(pc.utf8_trim_whitespace(text(t, "blind"))).to_pylist()
    basis = pc.utf8_trim_whitespace(text(t, "basis")).to_pylist()
    expected = [f"{p}_reader{k}" for p in pairs for k in range(1, n_readers + 1)]
    twice = sorted({r for r in roles if roles.count(r) > 1})
    unknown = sorted(set(roles) - set(expected))
    missing = [r for r in expected if r not in roles]
    if twice or unknown or missing:
        sys.exit("ERROR: --readers must list every reader role of these sheets once (" + "; ".join(
            x for x in (f"twice: {', '.join(twice)}" if twice else "",
                        f"not a reader role of these sheets: {', '.join(unknown)}" if unknown else "",
                        f"missing: {', '.join(missing)}" if missing else "") if x) + ")")
    bad = [r for r, b in zip(roles, blind) if b not in ("yes", "no")]
    if bad:
        sys.exit(f"ERROR: --readers: blind must be yes or no ({', '.join(bad)})")
    empty = [r for r, s in zip(roles, basis) if not s]
    if empty:
        sys.exit(f"ERROR: --readers: every reader role needs a basis for its blind answer ({', '.join(empty)})")
    return ({r: {"blind": b == "yes", "basis": s} for r, b, s in zip(roles, blind, basis)},
            hashlib.sha256(data).hexdigest())


def load_answers(path, role, key_items):
    """A reader's answers in the key's item order: codes (0 yes, 1 no, 2 unsure, 3 blank), notes, rows absent."""
    data = path.read_bytes()
    what = f"{role}'s answer file"
    t = read_csv(data, {c: pa.string() for c in LABEL_COLUMNS}, what)
    if t.column_names != LABEL_COLUMNS:
        sys.exit(f"ERROR: {what}: columns {t.column_names}, not {LABEL_COLUMNS}")
    items = col(t, "item")
    if items.null_count or pc.count_distinct(items).as_py() != t.num_rows:
        sys.exit(f"ERROR: {what}: every item must appear once, with its ID")
    unknown = pick(items, ~mask(pc.is_in(items, value_set=key_items)))
    if len(unknown):
        sys.exit(f"ERROR: {what}: {len(unknown)} items are not on the key, e.g. {unknown[0].as_py()!r}; "
                 f"is it the right reader's file?")
    answer = pc.utf8_lower(pc.utf8_trim_whitespace(pc.fill_null(col(t, "translation"), "")))
    code = pc.index_in(answer, value_set=pa.array(ANSWERS))
    bad = pick(answer, mask(pc.and_(pc.is_null(code), pc.not_equal(answer, ""))))
    if len(bad):
        sys.exit(f"ERROR: {what}: {len(bad)} answers are not yes, no, unsure or empty, e.g. {bad[0].as_py()!r}")
    at = pc.index_in(key_items, value_set=items)                  # each key item's row in the file; null if absent
    codes = pc.fill_null(pc.take(pc.fill_null(code, BLANK), at), BLANK)
    notes = pc.fill_null(pc.take(pc.fill_null(col(t, "note"), ""), at), "")
    return {"codes": np.asarray(codes.to_numpy(zero_copy_only=False), np.int8), "notes": notes,
            "rows_absent": at.null_count, "sha256": hashlib.sha256(data).hexdigest()}


def consensus(codes, n):
    """Consensus codes (CONSENSUS) from the readers' answer codes: yes or no when all agree, split when yes and no are
    both given, unsure when any is unsure, missing when any is blank."""
    out = np.full(n, CONSENSUS.index("missing"), np.int8)
    if not codes:
        return out
    c = np.stack(codes)
    answered = (c != BLANK).all(0)
    out[answered] = CONSENSUS.index("split")
    out[answered & (c == 2).any(0)] = CONSENSUS.index("unsure")
    out[answered & (c == 0).all(0)] = CONSENSUS.index("yes")
    out[answered & (c == 1).all(0)] = CONSENSUS.index("no")
    return out


def agreement(a, b):
    """Two readers on the items both answered: agreement, Cohen's kappa over yes, no and unsure, the 3 x 3 table
    (rows: the first reader), and agreement on the items both answered yes or no."""
    both = (a != BLANK) & (b != BLANK)
    m = int(both.sum())
    x, y = a[both].astype(np.int64), b[both].astype(np.int64)
    table = np.bincount(x * 3 + y, minlength=9).reshape(3, 3)
    agree = int(np.trace(table))
    pe = float((table.sum(1) * table.sum(0)).sum()) / m ** 2 if m else 1.0
    po = agree / m if m else None
    yn = (x < 2) & (y < 2)
    return {"items_both_answered": m, "agree": agree, "agreement": None if po is None else round(po, 4),
            "kappa": None if pe >= 1 else round((po - pe) / (1 - pe), 4),
            "table": {ANSWERS[i]: dict(zip(ANSWERS, table[i].tolist())) for i in range(3)},
            "yes_or_no_both": int(yn.sum()), "yes_or_no_agree": int((x[yn] == y[yn]).sum())}


def reader_check(codes, roles, known, unread, exp, item):
    """Rule 2 per reader on the known-answer controls, in the worst case (contested labels stand, unread controls
    answered yes are wrong) and the best case (contested controls dropped, unread controls answered yes right)."""
    if not known.any():
        return {"verdict": "not applicable", "known_controls": 0, "known_translations": 0, "max_wrong": MAX_WRONG,
                "contested": [], "readers": {}}
    c = np.stack([codes[r] for r in roles])                       # (readers, items)
    answered, said_yes = c < 2, c == 0
    wrong = answered & (c != exp) & known
    contested = known & answered.all(0) & (c != exp).all(0)
    to_check = (unread & said_yes).sum(1)
    translations = known & (exp == 0)                              # the known translations
    kept = translations & ~contested
    worst = ((wrong.sum(1) + to_check) <= MAX_WRONG) & ((translations.sum() == 0) | (said_yes & translations).any(1))
    best = ((wrong & ~contested).sum(1) <= MAX_WRONG) & ((kept.sum() == 0) | (said_yes & kept).any(1))
    verdicts = np.where(worst, "pass", np.where(best, "pending", "fail"))        # worst passing implies best passing
    readers = {r: {"wrong": int(wrong[i].sum()), "wrong_without_contested": int((wrong[i] & ~contested).sum()),
                   "to_check": int(to_check[i]),
                   "known_translations_answered_yes": int((said_yes[i] & translations).sum()),
                   "verdict": str(verdicts[i])} for i, r in enumerate(roles)}  # the readers
    v = set(verdicts.tolist())
    return {"verdict": "fail" if "fail" in v else "pending" if "pending" in v else "pass",
            "known_controls": int(known.sum()), "known_translations": int(translations.sum()),
            "max_wrong": MAX_WRONG, "contested": pick(item, contested).to_pylist(), "readers": readers}


def sweep(cov, cons, weight, items):
    """Rules 4 and 6 on one encoder's candidates: cuts at their coverage values from LOW_CUT to 1.0; at each, the
    candidates at or above it and below it by consensus, precision = yes / (yes + no) at or above, and the E5c pairs
    estimated at or above it (None when a candidate's band is not in e5d_summary.json). cov is NaN where the encoder
    did not list the pair, which is below every cut. The cut is the lowest with no "no" and MIN_YES "yes" at or
    above it."""
    yes, no = CONSENSUS.index("yes"), CONSENSUS.index("no")
    listed = ~np.isnan(cov)
    cuts = np.unique(cov[listed & (cov >= LOW_CUT) & (cov <= 1.0)])
    onehot = (cons[:, None] == np.arange(len(CONSENSUS))[None, :]).astype(np.int64)     # (candidates, 5)
    above = cov[:, None] >= cuts[None, :]                                                # (candidates, cuts)
    at_or_above = above.astype(np.int64).T @ onehot                                      # (cuts, 5)
    below = onehot.sum(0)[None, :] - at_or_above
    est = above.astype(np.float64).T @ weight if not np.isnan(weight).any() else np.full(len(cuts), np.nan)
    ok = (at_or_above[:, no] == 0) & (at_or_above[:, yes] >= MIN_YES)
    entries = [{"cut": round(float(c), 4), "at_or_above": dict(zip(CONSENSUS, ab.tolist())),
                "below": dict(zip(CONSENSUS, bl.tolist())),
                "precision": round(float(ab[yes]) / float(ab[yes] + ab[no]), 4) if ab[yes] + ab[no] else None,
                "estimated_e5c_pairs_at_or_above": None if np.isnan(x) else round(float(x), 1)}
               for c, ab, bl, x in zip(cuts, at_or_above, below, est)]               # the cuts
    first = int(np.argmax(ok)) if ok.any() else None
    is_no = listed & (cons == no)
    top = int(np.argmax(np.where(is_no, cov, -1.0))) if is_no.any() else None
    return {"drawn": int(len(cov)), "consensus": counts(cons, CONSENSUS),
            "highest_no": None if top is None else {"coverage": round(float(cov[top]), 4), "item": items[top].as_py()},
            "cut": None if first is None else entries[first]["cut"],
            "at_cut": None if first is None else entries[first], "cuts": entries}


def decide(pair, check, agree, sweeps, removal_on, left_out=()):
    """Rules 5 and 7: the encoder kept, its cut, and the outcome with every reason that applies. left_out: the readers
    who were not blind and are left out of the kappa (rule 8)."""
    yes_at_cut = {e: s["at_cut"]["at_or_above"]["yes"] for e, s in sweeps.items() if s["cut"] is not None}
    if yes_at_cut:
        most = max(yes_at_cut.values())
        best = [e for e, y in yes_at_cut.items() if y == most]   # the encoders with the most yes at their cut
        encoder = PINNED if PINNED in best else best[0]
    else:
        encoder = PINNED if PINNED in sweeps else next(iter(sweeps), None)
    cut = sweeps[encoder]["cut"] if encoder in yes_at_cut else None
    reasons = []
    if check["verdict"] == "fail":
        failed = [r for r, x in check["readers"].items() if x["verdict"] == "fail"]
        reasons.append(f"reader check failed ({', '.join(failed)}): the backup reads the sheet, or the pair stays "
                       f"report-only")
    elif check["verdict"] == "pending":
        reasons.append("reader check pending: contested controls to re-read, or unread controls answered yes to check")
    kappa = agree["candidates"]["kappa"] if agree else None
    if kappa is None and agree is None and left_out:
        reasons.append(f"kappa on the candidates undefined: fewer than two blind readers ({', '.join(left_out)} not "
                       f"blind, left out under rule 8)")
    elif kappa is None:
        reasons.append("kappa on the candidates undefined")
    elif kappa < MIN_KAPPA:
        reasons.append(f"kappa on the candidates {kappa} below {MIN_KAPPA}")
    if cut is None:
        reasons.append(f"too few translations to set a cut: no cut has {MIN_YES} agreed translations and no agreed "
                       f"'no' at or above it (agreed translations drawn for " +
                       ", ".join(f"{e} {s['consensus']['yes']}" for e, s in sweeps.items() if s["drawn"]) + ")")
    if pair in removal_on:
        decision = "removal stays on, as TSAI ruled; E5d reports" + ("" if reasons else f" a cut of {cut} to TSAI")
    elif reasons:
        decision = "report-only"
    else:
        decision = "proposed for removal at the cut, after the harm check is rerun at that cut and TSAI rules"
    return {"decision": decision, "encoder": encoder, "cut": cut, "reasons": reasons}


def score_pair(pair, key, answers, summary, removal_on, blind, count_non_blind=False):
    """One language pair. blind: rule 8 per reader role, from --readers; a reader who was not blind is left out of the
    kappa unless count_non_blind."""
    n = key.num_rows
    item = col(key, "item")
    source, band, bucket, drawn = (text(key, c) for c in ("source", "band", "bucket", "drawn_for"))
    cand, ctl = mask(pc.equal(source, "candidate")), mask(pc.equal(source, "control"))
    roles = list(answers)
    codes = {r: answers[r]["codes"] for r in roles}
    cons = consensus([codes[r] for r in roles], n)
    expected = pc.index_in(text(key, "expected"), value_set=pa.array(["yes", "no"]))
    exp = np.asarray(pc.fill_null(expected, -1).to_numpy(zero_copy_only=False), np.int8)
    kind = pc.list_element(pc.split_pattern(text(key, "control_source"), ":", max_splits=1), 0)
    unread = ctl & mask(pc.equal(kind, UNREAD))

    controls = {}
    for r in roles:                                               # the readers
        controls[r] = {}
        for k in pc.unique(pick(kind, ctl)).to_pylist():          # the kinds of control
            sel = ctl & mask(pc.equal(kind, k))
            c, e = codes[r][sel], exp[sel]
            controls[r][k] = {"n": int(sel.sum()), "expected_yes": int((e == 0).sum()),
                              "expected_no": int((e == 1).sum()), "right": int((c == e).sum()),
                              "wrong": int(((c < 2) & (c != e)).sum()), "unsure": int((c == 2).sum()),
                              "blank": int((c == BLANK).sum())}
    said_yes = {r: unread & (codes[r] == 0) for r in roles}
    to_check = np.zeros(n, bool)
    for r in roles:                                               # the readers
        to_check |= said_yes[r]
    check = reader_check(codes, roles, ctl & ~unread, unread, exp, item)

    not_blind = [r for r in roles if not blind[r]["blind"]]        # rule 8
    counted = roles if count_non_blind else [r for r in roles if blind[r]["blind"]]
    agree = None
    if len(counted) >= 2:
        a, b = codes[counted[0]], codes[counted[1]]
        yn = (a < 2) & (b < 2)
        agree = {"readers": counted[:2], "decides": "candidates", "all_items": agreement(a, b),
                 "all_items_yes_or_no": agreement(a[yn], b[yn]), "candidates": agreement(a[cand], b[cand])}
    left_out = [] if count_non_blind else not_blind

    strata = []
    available = {(s.get("bucket", ""), s.get("band", "")): (s.get("available"), s.get("drawn"))
                 for s in summary.get("strata", []) if s.get("pair") == pair}
    bb = pc.binary_join_element_wise(bucket, band, "\t")
    weight = np.full(n, np.nan)                                   # rule 6: E5c pairs per item drawn, by band
    for key_bb in pc.unique(pick(bb, cand)).to_pylist():          # the strata (bucket, band)
        sel = cand & mask(pc.equal(bb, key_bb))
        b_bucket, b_band = key_bb.split("\t")
        avail, drawn_n = available.get((b_bucket, b_band), (None, None))
        if avail is not None and drawn_n:
            weight[sel] = avail / drawn_n
        strata.append({"bucket": b_bucket, "band": b_band, "items": int(sel.sum()), "drawn": drawn_n,
                       "available": avail, "consensus": counts(cons[sel], CONSENSUS)})
    strata.sort(key=lambda s: (s["band"], s["bucket"]), reverse=True)
    by_encoder = {e: counts(cons[cand & mask(pc.equal(drawn, e))], CONSENSUS)
                  for e in pc.unique(pick(drawn, cand)).to_pylist()}        # the encoders drawn for
    encoders = [c[len("coverage_"):] for c in key.column_names if c.startswith("coverage_")]
    sweeps, qualifying = {}, {}
    for e in encoders:                                            # the encoders in the key
        cov = np.asarray(pc.fill_null(floats(key, f"coverage_{e}"), np.nan).to_numpy(zero_copy_only=False), float)
        sel = cand & mask(pc.equal(drawn, e))
        sweeps[e] = sweep(cov[sel], cons[sel], weight[sel], pick(item, sel))
        q = cand & flags(key, f"qualifies_{e}")
        qualifying[e] = {"consensus": counts(cons[q], CONSENSUS),
                         "not_translations": pick(item, q & (cons == CONSENSUS.index("no"))).to_pylist()}

    result = {
        "items": n, "candidates": int(cand.sum()), "controls": int(ctl.sum()), "readers_in": roles,
        "blind": {r: blind[r] for r in roles},
        "not_blind": {"readers": not_blind, "in_kappa": bool(not_blind) and count_non_blind,
                      "left_out_of_kappa": left_out},
        "answers": {r: {**counts(codes[r], ANSWERS + ["blank"]), "rows_absent": answers[r]["rows_absent"]}
                    for r in roles},
        "agreement": agree,
        "consensus_candidates": counts(cons[cand], CONSENSUS),
        "consensus_controls": counts(cons[ctl], CONSENSUS),
        "controls_by_reader": controls,
        "reader_check": check,
        "to_check": {"items": pick(item, to_check).to_pylist(),
                     "by_reader": {r: pick(item, said_yes[r]).to_pylist() for r in roles}},
        "split_items": pick(item, cons == CONSENSUS.index("split")).to_pylist(),
        "unsure_items": pick(item, cons == CONSENSUS.index("unsure")).to_pylist(),
        "missing_items": pick(item, cons == CONSENSUS.index("missing")).to_pylist(),
        "strata": strata, "by_encoder_drawn_for": by_encoder, "sweep": sweeps, "qualifying": qualifying,
        "outcome": decide(pair, check, agree, sweeps, removal_on, left_out),
    }
    shown = np.array(ANSWERS + [""], dtype=object)
    columns = {"item": item, "pair": pa.repeat(pa.scalar(pair), n), "source": source, "bucket": bucket, "band": band,
               "drawn_for": drawn, "expected": text(key, "expected"),
               "control_kind": pc.if_else(pa.array(ctl), kind, pa.scalar(""))}
    for e in encoders:                                            # the encoders in the key
        columns[f"coverage_{e}"] = floats(key, f"coverage_{e}")
        columns[f"qualifies_{e}"] = pa.array(flags(key, f"qualifies_{e}"))
    for k, r in enumerate(roles, 1):                              # the reader roles
        columns[f"reader{k}"] = pa.array(shown[codes[r]], pa.string())
    columns["consensus"] = pa.array(np.array(CONSENSUS, dtype=object)[cons], pa.string())
    columns["to_check"] = pa.array(to_check)
    notes = [pa.table({"item": item, "reader": pa.repeat(pa.scalar(r), n), "note": answers[r]["notes"]})
             .filter(pc.not_equal(answers[r]["notes"], "")) for r in roles]            # the readers
    return result, pa.table(columns), notes


def show(pair, r):
    """The console summary of one language pair."""
    if "candidates" not in r:
        waiting = [x for x in r["readers_expected"] if x not in r["readers_in"]]
        print(f"{pair}: {r['items']} items; waiting for {', '.join(waiting)}; answers not read", flush=True)
        return
    print(f"{pair}: {r['items']} items ({r['candidates']} candidates, {r['controls']} controls); readers in: " +
          ", ".join(f"{x} ({'blind' if r['blind'][x]['blind'] else 'not blind'})" for x in r["readers_in"]),
          flush=True)                                             # rule 8: every reader's blind field
    for role, a in r["answers"].items():
        print(f"  {role}: " + ", ".join(f"{k} {v}" for k, v in a.items()), flush=True)
    nb = r["not_blind"]
    if nb["readers"]:                                             # rule 8
        print(f"  not blind (rule 8): {', '.join(nb['readers'])}: " +
              ("counted in the kappa (--count-non-blind)" if nb["in_kappa"] else "left out of the kappa"), flush=True)
    if r["agreement"]:
        g, a, c = r["agreement"], r["agreement"]["all_items"], r["agreement"]["candidates"]
        print(f"  agreement: {a['agree']} of {a['items_both_answered']} ({a['agreement']}); kappa on the candidates "
              f"{c['kappa']} ({c['agree']} of {c['items_both_answered']}), which decides; all items {a['kappa']}; "
              f"on yes or no only {g['all_items_yes_or_no']['kappa']}", flush=True)
    ch = r["reader_check"]
    readers = "".join(f"; {role} {x['verdict']} (wrong {x['wrong']} of {ch['known_controls']}, to check "
                      f"{x['to_check']}, known translations answered yes {x['known_translations_answered_yes']} of "
                      f"{ch['known_translations']})" for role, x in ch["readers"].items())       # the readers
    contested = f"; contested: {', '.join(ch['contested'])}" if ch["contested"] else ""
    print(f"  reader check: {ch['verdict']}{readers}{contested}", flush=True)
    print("  candidates: " + ", ".join(f"{k} {v}" for k, v in r["consensus_candidates"].items()), flush=True)
    if r["to_check"]["items"]:
        print(f"  to check (unread controls answered yes): {', '.join(r['to_check']['items'])}", flush=True)
    for e, s in r["sweep"].items():
        if not s["drawn"]:
            continue
        hn, at = s["highest_no"], s["at_cut"]
        cut = "none"
        if at:
            est = at["estimated_e5c_pairs_at_or_above"]
            cut = (f"{s['cut']} (yes {at['at_or_above']['yes']} at or above"
                   + ("" if est is None else f", an estimated {est} E5c pairs") + ")")
        print(f"  {e}: {s['drawn']} drawn for it; yes {s['consensus']['yes']}, no {s['consensus']['no']}; highest no "
              + (f"{hn['coverage']} ({hn['item']})" if hn else "none") + f"; cut {cut}", flush=True)
    for e, q in r["qualifying"].items():
        if q["not_translations"]:
            print(f"  qualify at E5c's settings ({e}) but not translations: {', '.join(q['not_translations'])}",
                  flush=True)
    o = r["outcome"]
    print(f"  outcome: {o['decision']} (encoder {o['encoder']}, cut {o['cut']})", flush=True)
    for x in o["reasons"]:
        print(f"    - {x}", flush=True)


def score(sheets_out, labels_dir, out, removal_on, readers_path, count_non_blind=False):
    t0 = time.perf_counter()
    summary = load_summary(sheets_out)
    pairs = [f"{a}-{b}" for a, b in summary["config"]["pairs"]]
    unknown = sorted(set(removal_on) - set(pairs))
    if unknown:
        sys.exit(f"ERROR: --removal-on {', '.join(unknown)}: not a language pair of these sheets ({', '.join(pairs)})")
    blind, readers_sha = load_readers(readers_path, pairs, summary["readers"])
    files, ignored = find_labels(labels_dir, pairs, summary["readers"])
    t_load = time.perf_counter()
    results, tables, notes, reasons, key_sha, answer_sha = {}, [], [], [], {}, {}
    for pair in pairs:                                            # the language pairs
        key, key_sha[pair] = load_key(sheets_out, pair, summary)
        roles = [f"{pair}_reader{k}" for k in range(1, summary["readers"] + 1)]
        missing = [r for r in roles if r not in files]
        if missing:                                               # rule 8: no answers read until every reader is in
            results[pair] = {"items": key.num_rows, "readers_expected": roles,
                             "readers_in": [r for r in roles if r in files],
                             "outcome": {"decision": "waiting for readers: answers not read", "reasons": []}}
            reasons += [f"{r}: no answer file" for r in missing]
            continue
        items = col(key, "item")
        answers = {r: load_answers(files[r], r, items) for r in roles}             # the readers
        answer_sha.update({r: a["sha256"] for r, a in answers.items()})
        result, table, pair_notes = score_pair(pair, key, answers, summary, set(removal_on), blind, count_non_blind)
        results[pair], notes = result, notes + pair_notes
        tables.append(table)
        reasons += [f"{r}: {a['blank']} items unanswered" for r, a in result["answers"].items() if a["blank"]]
    t_score = time.perf_counter()
    status = "partial" if reasons else "complete"
    pacsv.write_csv(pa.concat_tables(tables, promote_options="default") if tables else
                    pa.table({"item": pa.array([], pa.string()), "pair": pa.array([], pa.string())}),
                    out / "e5d_items.csv")
    pacsv.write_csv(pa.concat_tables(notes) if notes else
                    pa.table({"item": pa.array([], pa.string()), "reader": pa.array([], pa.string()),
                              "note": pa.array([], pa.string())}), out / "e5d_notes.csv")
    rules = {"frozen": FROZEN,
             "consensus": "yes or no when all readers agree, split when yes and no are both given, unsure when any is "
                          "unsure, missing when any is blank; only yes and no enter the sweep",
             "reader_check": f"at most {MAX_WRONG} wrong on the known-answer controls and a known translation "
                             f"answered yes, in the worst and the best case for contested and to_check controls",
             "kappa": f"the candidates only, over yes, no and unsure, at least {MIN_KAPPA}; undefined fails; all items "
                      f"and the items answered yes or no are reported",
             "cut": f"per encoder on the candidates drawn for it: the lowest of their coverages from {LOW_CUT} with no "
                    f"'no' and at least {MIN_YES} 'yes' at or above it",
             "encoder": f"more 'yes' at its cut; {PINNED} on a tie or when no encoder sets a cut",
             "blind": f"rule 8 in code ({BLIND_RULE}, TSAI's review of #1090): --readers says for every reader role "
                      f"whether the reader was blind; a reader who was not blind is left out of the kappa, or counted "
                      f"only with --count-non-blind, which the log reports",
             "count_non_blind": bool(count_non_blind),
             "removal_on": sorted(removal_on)}
    report = {"status": status, "missing": reasons, "rules": rules, "answer_files_ignored": ignored, "pairs": results,
              "inputs": {"sheets_out": str(sheets_out.relative_to(REPO)) if sheets_out.is_relative_to(REPO) else
                         sheets_out.name, "key_sha256": key_sha, "answers_sha256": answer_sha,
                         "readers": str(readers_path.relative_to(REPO)) if readers_path.is_relative_to(REPO) else
                         readers_path.name, "readers_sha256": readers_sha},
              "stages_seconds": {"load": round(t_load - t0, 3), "score": round(t_score - t_load, 3),
                                 "write": round(time.perf_counter() - t_score, 3)},
              "wall_seconds": round(time.perf_counter() - t0, 3),
              "versions": {"python": platform.python_version(), "numpy": np.__version__, "pyarrow": pa.__version__}}
    (out / "e5d_scores.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    for pair, r in results.items():                               # the language pairs
        show(pair, r)
    print(f"e5d scores: {status}" + (f" ({'; '.join(reasons)})" if reasons else "") +
          (f"; {ignored} other files in --labels ignored" if ignored else "") +
          f" ({report['wall_seconds']} s); {out.relative_to(REPO)}", flush=True)
    return report


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sheets-out", required=True, help="h3_e5d_sheets.py's out folder")
    ap.add_argument("--labels", required=True, help="the folder of the readers' answer files")
    ap.add_argument("--readers", required=True,
                    help="rule 8 per reader role: a CSV with role, blind (yes or no) and basis, every role once")
    ap.add_argument("--count-non-blind", action="store_true",
                    help="count a reader who was not blind in the kappa; the log says so")
    ap.add_argument("--out", required=True)
    ap.add_argument("--removal-on", nargs="*", default=[], metavar="PAIR",
                    help="the language pairs whose H3 removal TSAI has turned on (hi-en): they keep that setting")
    args = ap.parse_args(argv)
    out = out_dir(args.out)
    out.mkdir(parents=True, exist_ok=True)
    score(REPO / args.sheets_out, REPO / args.labels, out, args.removal_on, REPO / args.readers, args.count_non_blind)
    return 0


if __name__ == "__main__":
    sys.exit(main())
