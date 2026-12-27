"""Write the Sanskrit slice used in roman_cost_v2.json: FineWeb-2 san_Deva TRAIN, first ~1 MB after exact dedup,
via task00_units.load() part "C" (the same text as #924's held-out text C for Task 00). Not a held-out split of the
source: p1536 may have seen some of it, so the native-script cost can be a little low.
Usage: python3 teams/03-tokenizer/indic_supply/sa_text.py sa_textC.jsonl"""
import json, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "harness"))
import task00_units as t
folder, cols = t.DOMAINS["sa"]
parts, sizes = t.load(folder, cols)
with open(sys.argv[1], "w", encoding="utf-8") as f:
    for x in parts["C"]:
        f.write(json.dumps({"lang": "sa", "text": x}, ensure_ascii=False) + "\n")
print(len(parts["C"]), sizes["C"])
