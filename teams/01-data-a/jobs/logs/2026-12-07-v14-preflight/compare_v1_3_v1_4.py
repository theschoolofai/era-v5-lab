"""Run cleaner v1.3 and cleaner v1.4 on every document of the sample packs and say which v1.4 card makes each difference. IDs and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/compare_v1_3_v1_4.py --packs <folder with the 38 pack Parquets>

v1.4 is v1.3 with the cards of spec_v1_4/sheets/specv1_4_cards.md: DA-F1-007 narrowed (option A), U+202F to a space (DA-A1-007, -008,
-009) and the C1 repair (DA-A3-003, -004). Besides v1.3 and v1.4 the script runs two more forms of v1.4, made in memory from its file:
  base:   v1.4 with v1.3's DA-F1-007 and without the five new cards. It must give v1.3's answer on every document ("other" counts where
          it does not): then nothing else changed between the two cleaners.
  no_a:   v1.4 without the five new cards (option A's DA-F1-007 kept).
A difference is "e-mail (option A)" when no_a differs from base and v1.4 equals no_a (only the narrowed e-mail card), "U+202F / C1"
when no_a equals base (only the new A cards), "both" when both are at work. In an e-mail difference v1.4 must keep at least one
address that v1.3 masked and change nothing else ("e-mail other" counts where it does not).
"""
import argparse
import importlib.util
import re
import sys
from pathlib import Path

A = Path(__file__).resolve().parents[3]
NEW = {"DA-A1-007", "DA-A1-008", "DA-A1-009", "DA-A3-003", "DA-A3-004"}
parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
parser.add_argument("--packs", type=Path, required=True)
args = parser.parse_args()
sys.path.insert(0, str(A / "harmtest"))
import harm_test as ht  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


v13 = load("clean_v13", A / "spec_v1_3/clean.py")
v14 = load("clean_v14", A / "spec_v1_4/clean.py")


def without_new(name, v13_email):
    mod = load(name, A / "spec_v1_4/clean.py")
    mod._PIPELINES = {fam: tuple(f for f in rules if mod._ID[f] not in NEW) for fam, rules in mod._PIPELINES.items()}
    if v13_email:  # v1.3's e-mail card, under its own ID in this module's tables
        mod._ID[v13._shared_f1_007] = "DA-F1-007"
        mod._SHARED = tuple(v13._shared_f1_007 if f is mod._shared_f1_007 else f for f in mod._SHARED)
    return mod


base, no_a = without_new("clean_v14_base", True), without_new("clean_v14_no_a", False)
assert sum(len(r) for r in v14._PIPELINES.values()) - sum(len(r) for r in no_a._PIPELINES.values()) == len(NEW), "a new card is missing"
EMAIL = re.compile(r"<EMAIL>")


def email_only(a, b):
    """v1.4 (b) keeps addresses v1.3 (a) masked, and nothing else differs: each <EMAIL> of a is either in b or an address in b."""
    if a[0] == "drop" or b[0] == "drop":
        return False
    parts = EMAIL.split(a[1])
    if len(parts) - 1 <= b[1].count("<EMAIL>"):
        return False
    pattern = "^" + "(?:<EMAIL>|[^\\s<>]+@[^\\s<>]+)".join(re.escape(p) for p in parts) + "$"
    return re.match(pattern, b[1], re.S) is not None


tot = dict(docs=0, same=0, email=0, a=0, both=0, other=0, email_other=0, gold=0, keep_drop=0, drop_keep=0)
print(f"{'pack':22} {'docs':>5} {'identical':>9} {'e-mail':>6} {'U+202F/C1':>9} {'both':>4} {'other':>5} {'e-mail other':>12} "
      f"{'differ in gold':>14} {'to drop':>7} {'from drop':>9}  doc_ids: other | U+202F/C1 | both | e-mail in gold")
for path in sorted(args.packs.glob("*.parquet")):
    pack = path.stem
    names = pq.read_schema(path).names
    rows = pq.read_table(path, columns=[c for c in ("doc_id", "text", "url", "lang_label") if c in names]).to_pylist()
    gold_file = A / "gold" / f"{pack}_gold.csv"
    if not gold_file.exists():
        gold_file = A.parent / "02-data-b" / "gold" / f"{pack}_gold.csv"
    gold = set(ht.read_gold(gold_file)) if gold_file.exists() else set()
    c = dict.fromkeys(tot, 0)
    ids = {"other": [], "a": [], "both": [], "gold_email": []}
    for row in rows:
        doc = dict(row, pack_id=pack)
        a, b, z = v13.clean(doc), v14.clean(doc), base.clean(doc)
        c["docs"] += 1
        if z != a:
            c["other"] += 1
            ids["other"].append(row["doc_id"])
        if a == b:
            c["same"] += 1
            continue
        c["gold"] += row["doc_id"] in gold
        c["keep_drop"] += a[0] != "drop" and b[0] == "drop"
        c["drop_keep"] += a[0] == "drop" and b[0] != "drop"
        n = no_a.clean(doc)
        email, cards = n != z, b != n
        if email and not cards:
            c["email"] += 1
            if not email_only(a, b):
                c["email_other"] += 1
            if row["doc_id"] in gold:
                ids["gold_email"].append(row["doc_id"])
        elif cards and not email:
            c["a"] += 1
            ids["a"].append(row["doc_id"])
        else:
            c["both"] += 1
            ids["both"].append(row["doc_id"])
    for k in tot:
        tot[k] += c[k]
    shown = " | ".join(", ".join(ids[k][:12]) + (f" (+{len(ids[k]) - 12})" if len(ids[k]) > 12 else "") for k in ("other", "a", "both", "gold_email"))
    print(f"{pack:22} {c['docs']:5} {c['same']:9} {c['email']:6} {c['a']:9} {c['both']:4} {c['other']:5} {c['email_other']:12} "
          f"{c['gold']:14} {c['keep_drop']:7} {c['drop_keep']:9}  {shown if shown.strip(' |') else ''}")
print(f"{'all':22} {tot['docs']:5} {tot['same']:9} {tot['email']:6} {tot['a']:9} {tot['both']:4} {tot['other']:5} {tot['email_other']:12} "
      f"{tot['gold']:14} {tot['keep_drop']:7} {tot['drop_keep']:9}")
ok = tot["other"] == 0 and tot["email_other"] == 0
print(f"compare v1.3 v1.4: {tot['docs']} docs, {tot['same']} identical, {tot['email']} e-mail (option A), {tot['a']} U+202F/C1, "
      f"{tot['both']} both, {tot['other']} other, {tot['email_other']} e-mail other: " + ("OK" if ok else "DIFFERS"))
sys.exit(0 if ok else 1)
