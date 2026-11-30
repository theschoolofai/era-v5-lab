"""Checks for supply.py's fix arithmetic. Run: python test_supply.py"""
from supply import new_tokens, repeat_value

# A token read once is worth one fresh token; 4 reads are worth 93% each (arXiv 2305.16264, R* = 15.4).
assert repeat_value(1) == 1
assert round(repeat_value(4), 2) == 0.93

# A superset row loses the in-38 subset it contains; "no" rows and rows with no count are left out.
rows = [{"dataset": "commitpackft", "tokens_p1536": "350000000", "tokens_card": ""}]
new = [
    {"part": "code-adjacent", "tokens_p1536_B": "942.2", "adds_new_supply": "yes", "overlaps_with": "commitpackft (in the 38, 0.35B): subset"},
    {"part": "code-adjacent", "tokens_p1536_B": "15.6", "adds_new_supply": "no", "overlaps_with": ""},
    {"part": "math", "tokens_p1536_B": "", "adds_new_supply": "yes", "overlaps_with": ""},
    {"part": "Indic", "tokens_p1536_B": "2.0", "adds_new_supply": "partly", "overlaps_with": "", "rate_pack": "ind-gu-fw2"},
]
got = new_tokens(new, rows)
assert round(got[("code-adjacent", "yes")], 2) == 941.85, got
assert got[("gu", "partly")] == 2.0 and len(got) == 2, got
print("ok")
