"""Mark which rows count toward supply (no double counting of overlaps), then total supply per part.

Usage: python supply.py dataset_list.csv supply_by_part.md
Rows not counted keep their reason in count_reason, so the team can change the choice in one place (COUNT below).
Supply uses tokens_p1536 where measured, else the card count (other tokenizer, flagged).
"""
import csv, sys

# dataset -> (counted?, reason). Rows not listed: counted.
COUNT = {
    "fineweb-edu": (False, "same Common Crawl as dclm, which is counted"),
    "Nemotron-CC v1 (real)": (False, "same Common Crawl as dclm; paper count only"),
}
# Share of documents kept by sample-v0 cleaning (#244) and dedup v1, applied to tokens.
# Replace with per-part token rates once they are measured.
CLEAN_KEEP = (1 - 0.0197) * (1 - 1345 / 1414996)
PARTS = ["code", "synthetic code", "code-adjacent", "math", "English real", "English synthetic", "science", "Indic"]
INDIC_SHARE = 0.08  # fixed by TSAI: 8% of every batch, translated sangraha-s packs included
LANG = {"bn": "Bengali", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
        "or": "Odia", "sa": "Sanskrit", "ta": "Tamil", "te": "Telugu"}


def indic_table(rows):
    """Unique tokens per Indic language (native vs translated), and the 8% share checked against supply."""
    tot = {}
    for r in rows:
        if r["part"] == "Indic" and r["counted"] == "yes" and r["tokens_p1536"]:
            lang, kind = r["pack_id"].split("-")[1], "translated" if r["pack_id"].endswith("sangraha-s") else "native"
            t = tot.setdefault(lang, {"native": 0.0, "translated": 0.0, "packs": []})
            t[kind] += float(r["tokens_p1536"]) / 1e9
            t["packs"].append(r["pack_id"].split("-", 2)[2])
    out = ["", "## Indic: unique tokens per language (p1536, B)", "",
           "| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |",
           "|---|---:|---:|---:|---|---:|---:|"]
    need = INDIC_SHARE * 20e12 / 1e9
    all_s = sum(t["native"] + t["translated"] for t in tot.values())
    for lang in sorted(tot, key=lambda k: -(tot[k]["native"] + tot[k]["translated"])):
        t = tot[lang]
        s = t["native"] + t["translated"]
        out.append(f"| {LANG[lang]} ({lang}) | {t['native']:,.1f} | {t['translated']:,.1f} | {s:,.1f} | {', '.join(t['packs'])} | {s / all_s:.1%} | {s * 4:,.1f} |")
    n = sum(t["native"] for t in tot.values())
    tr = sum(t["translated"] for t in tot.values())
    s = n + tr
    out += [f"| **All Indic** | **{n:,.1f}** | **{tr:,.1f}** | **{s:,.1f}** | 22 packs | 100% | **{s * 4:,.1f}** |", "",
            f"8% check: the share needs {need:,.0f}B tokens of the 20T. Supply is {s:,.1f}B unique ({tr / s:.0%} translated).",
            f"- At 4 passes it fills {s * 4 / 20e12 * 1e9:.2%} of 20T (cleaned: {s * 4 * CLEAN_KEEP / 20e12 * 1e9:.2%}); 3 passes: {s * 3 / 20e12 * 1e9:.2%}.",
            f"- To fill 8% from this supply, each Indic token is read {need / s:.1f} times on average (rule: at most 4).",
            f"- Gap at 4 passes: 8% needs {need / 4:,.0f}B unique tokens ({need:,.0f}B / 4); supply is {s:,.1f}B, so {need / 4 - s:,.0f}B short."]
    return out


def tokens(s):
    if not s:
        return 0.0
    s = s.split()[0].upper()
    mult = {"T": 1e12, "B": 1e9, "M": 1e6}.get(s[-1], 1)
    return float(s.rstrip("TBM")) * (mult if s[-1] in "TBM" else 1)


def main(csv_path, out_path):
    rows = list(csv.DictReader(open(csv_path, encoding="utf-8")))
    cols = list(rows[0].keys())
    for c in ["counted", "count_reason"]:
        if c not in cols:
            cols.insert(cols.index("notes"), c)
    for r in rows:
        ok, why = COUNT.get(r["dataset"], (True, ""))
        r["counted"], r["count_reason"] = ("yes" if ok else "no"), why
    w = csv.DictWriter(open(csv_path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

    out = [f"Cleaned = raw x {CLEAN_KEEP:.4f} (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).", "",
           "| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes |",
           "|---|---:|---:|---:|---|---:|---:|---:|---:|"]
    for part in PARTS:
        rs = [r for r in rows if r["part"] == part and r["counted"] == "yes"]
        meas = sum(float(r["tokens_p1536"]) for r in rs if r["tokens_p1536"]) / 1e9
        card = sum(tokens(r["tokens_card"]) for r in rs if not r["tokens_p1536"]) / 1e9
        none = [r["dataset"] for r in rs if not r["tokens_p1536"] and not r["tokens_card"]]
        tot = (meas + card) * 1e9
        out.append(f"| {part} | {meas:,.1f} | {card:,.1f} | {len(rs)} | {'; '.join(none) or '-'} | "
                   f"{tot * 4 / 20e12:.2%} | {tot * 3 / 20e12:.2%} | "
                   f"{tot * CLEAN_KEEP * 4 / 20e12:.2%} | {tot * CLEAN_KEEP * 3 / 20e12:.2%} |")
    out += indic_table(rows)
    open(out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
