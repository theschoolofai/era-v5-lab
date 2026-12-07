"""Check harm_v1_3_v1_4.json against the baselines. IDs and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/check_harm.py <harm_v1_3_v1_4.json>

1. Cleaner v1.3 equals the R6 baseline (jobs/logs/2026-12-04-r6-cleaner-v1-3/harm.txt): every pack's status and gold count, and the
   two shared cards alone (packs tested, changed, dropped, errors). The engines, packs and gold sets are then the R6 ones.
2. Cleaner v1.4 against harm_expected_v1_4.json: v1.3's status and gold count on every pack apart from the listed changes; the
   shared cards alone change exactly the listed documents; no card new in v1.4 fails on any pack; no pack is ERROR.
Prints every difference; exit 0 when there is none, 1 otherwise.
"""
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[5]
HERE = Path(__file__).resolve().parent
report = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
expected = json.loads((HERE / "harm_expected_v1_4.json").read_text(encoding="utf-8"))
r6 = (ROOT / expected["r6_baseline"]).read_text(encoding="utf-8")
packs = report["packs"]
bad = []

# 1. v1.3 against R6
base = {m[1]: (m[2], m[3]) for m in re.finditer(r"(?m)^([a-z0-9-]+) (PASS|FAIL|NOT_TESTABLE) gold (\S+) ", r6)}
now = {p: (r["v1.3"]["status"], str(r["v1.3"]["gold"]) if r["v1.3"]["gold"] else "-") for p, r in packs.items()}
cards_r6 = {m[1]: tuple(map(int, m.groups()[1:])) for m in re.finditer(
    r"(?m)^- (DA-[\w-]+) \(.*?\) alone: tested on (\d+) packs, gold documents changed (\d+), dropped (\d+), errors (\d+)", r6)}
cards_now = {}
for card in cards_r6:
    rows = [r["v1.3"]["cards_alone"][card] for r in packs.values() if card in r["v1.3"]["cards_alone"]]
    cards_now[card] = (len(rows), sum(x["changed"] for x in rows), sum(x["dropped"] for x in rows), sum(x["errors"] for x in rows))
pack_diff = sorted(p for p in base.keys() | now.keys() if base.get(p) != now.get(p))
card_diff = sorted(c for c in cards_r6 if cards_r6[c] != cards_now[c])
same13 = not pack_diff and not card_diff and len(base) == 38 and len(cards_r6) == 2
print(f"v1.3 against R6: {sum(now.get(p) == v for p, v in base.items())} of {len(base)} packs with the same status and gold count; "
      f"{sum(cards_now[c] == v for c, v in cards_r6.items())} of {len(cards_r6)} shared cards with the same packs tested, changed, dropped, errors")
for p in pack_diff:
    bad.append(f"v1.3 DIFFERS {p}: R6 {base.get(p)}, now {now.get(p)}")
for c in card_diff:
    bad.append(f"v1.3 DIFFERS {c}: R6 {cards_r6[c]}, now {cards_now[c]}")
if len(base) != 38 or len(cards_r6) != 2:
    bad.append(f"the R6 baseline did not parse: {len(base)} packs, {len(cards_r6)} cards")

# 2. v1.4 against the expectations
changes = expected["status_changes_from_v1_3"]
n_same = 0
for p, r in sorted(packs.items()):
    a, b = r["v1.3"], r["v1.4"]
    want = changes[p]["v1.4"] if p in changes else a["status"]
    if p in changes and a["status"] != changes[p]["v1.3"]:
        bad.append(f"v1.4 {p}: expected v1.3 {changes[p]['v1.3']}, v1.3 is {a['status']}")
    if b["status"] != want or b["gold"] != a["gold"]:
        bad.append(f"v1.4 DIFFERS {p}: expected {want} gold {a['gold']}, now {b['status']} gold {b['gold']}")
    else:
        n_same += 1
    if b["status"] == "ERROR":
        bad.append(f"v1.4 ERROR {p}: {b['reason']}")
    new_failing = sorted(set(b["rules_not_passing"]) & set(expected["new_cards_v1_4"]))
    if new_failing:
        bad.append(f"v1.4 {p}: new card(s) not passing: {', '.join(new_failing)}")
print(f"v1.4 against harm_expected_v1_4.json: {n_same} of {len(packs)} packs with the expected status and gold count "
      f"(changes from v1.3: {', '.join(f'{p} {c['v1.3']}->{c['v1.4']}' for p, c in changes.items())})")
for card, want in expected["cards_alone_v1_4"].items():
    got = {p: sorted(r["v1.4"]["cards_alone"][card]["affected_ids"]) for p, r in packs.items()
           if card in r["v1.4"]["cards_alone"] and r["v1.4"]["cards_alone"][card]["affected_ids"]}
    errors = sum(r["v1.4"]["cards_alone"][card]["errors"] for r in packs.values() if card in r["v1.4"]["cards_alone"])
    tested = sum(card in r["v1.4"]["cards_alone"] for r in packs.values())
    ok = got == {p: sorted(v) for p, v in want.items()} and not errors
    print(f"- {card} alone (v1.4): tested on {tested} packs, {sum(map(len, got.values()))} gold documents changed or dropped, "
          f"errors {errors}" + (f" | {'; '.join(f'{p}: {', '.join(i)}' for p, i in got.items())}" if got else "") + ("" if ok else "  DIFFERS"))
    if not ok:
        bad.append(f"v1.4 {card} alone: expected {want}, now {got}, errors {errors}")
for card in expected["new_cards_v1_4"]:
    rows = {p: r["v1.4"]["cards_alone"][card] for p, r in packs.items() if card in r["v1.4"]["cards_alone"]}
    hit = {p: x["affected_ids"] for p, x in rows.items() if x["affected_ids"]}
    print(f"- {card} alone (v1.4, new): tested on {len(rows)} packs, {sum(map(len, hit.values()))} gold documents changed or dropped, "
          f"errors {sum(x['errors'] for x in rows.values())}" + (f" | {'; '.join(f'{p}: {len(i)}' for p, i in hit.items())}" if hit else ""))

print("\n".join(bad))
print("harm against the baselines: " + ("SAME" if not bad else "DIFFERS"))
sys.exit(0 if not bad else 1)
