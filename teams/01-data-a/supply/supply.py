"""Mark which rows count toward supply (no double counting of overlaps), total supply per part, check the Indic
8% per language, cost the fixes for each gap, and check the 38 rows against TSAI's pack table.

Usage:
  python supply.py dataset_list.csv supply_by_part.md [--new new_sources_preliminary.csv]
      [--indic-split ../../02-data-b/mix/indic_share_v2.csv] [--pack-table ../shards/pack_table.json]
      [--staged ../jobs/2026-11-19-first-training/staged_packs_33.json] [--corpus-v1 corpus_v1_tokens.csv]
Rows not counted keep their reason in count_reason, so the team can change the choice in one place (COUNT below).
Supply uses tokens_p1536 where measured, else the card count (other tokenizer, flagged).
"""
import argparse, csv, json, math, os, re

# dataset -> (counted?, reason). Rows not listed: counted.
COUNT = {
    "fineweb-edu": (False, "same Common Crawl as dclm, which is counted"),
    "Nemotron-CC v1 (real)": (False, "same Common Crawl as dclm; paper count only"),
}
# Share of documents kept by sample-v0 cleaning (#244) and dedup v1, applied to tokens.
# Replace with per-part token rates once they are measured.
CLEAN_KEEP = (1 - 0.0197) * (1 - 1345 / 1414996)
STAGE1 = 20e12
PARTS = ["code", "synthetic code", "code-adjacent", "math", "English real", "English synthetic", "science", "Indic"]
INDIC_SHARE = 0.08  # fixed by TSAI: 8% of every batch, translated sangraha-s packs included
LANG = {"bn": "Bengali", "gu": "Gujarati", "hi": "Hindi", "kn": "Kannada", "ml": "Malayalam", "mr": "Marathi",
        "or": "Odia", "sa": "Sanskrit", "ta": "Tamil", "te": "Telugu"}
# Lane of each part, as in TSAI's pack table (pack_table.py LANES) and D6's mixes.
LANE = {"code": "code", "synthetic code": "code", "code-adjacent": "code-adjacent", "math": "math",
        "English real": "english", "English synthetic": "english", "science": "science", "Indic": "indic"}
# D6's predicted best proxy mix W1 (#1046, d6_mix_v1.md section 6). A proxy result, not a production mix;
# used here only as one example of shares to check supply against.
W1 = {"english": 0.335, "code": 0.292, "code-adjacent": 0.100, "math": 0.148, "science": 0.045, "indic": 0.080}
# Value of repeated tokens (Muennighoff et al. 2023, "Scaling Data-Constrained Language Models", arXiv 2305.16264):
# U unique tokens read k times are worth U * (1 + R* * (1 - exp(-(k - 1) / R*))) fresh tokens, fitted R* = 15.4.
R_STAR = 15.4
# Translation estimate (order of magnitude, not measured): IndicTrans2 en-indic 1B (~1.1B parameters), about
# 2 x parameters FLOPs per token for source plus target (taken as equal in count), H100 dense bf16 989 TFLOPS,
# utilisation 10-30% for batched generation.
MT_PARAMS, GPU_FLOPS, MFU = 1.1e9, 989e12, (0.30, 0.10)


def tokens(s):
    if not s:
        return 0.0
    s = s.split()[0].upper()
    mult = {"T": 1e12, "B": 1e9, "M": 1e6}.get(s[-1], 1)
    return float(s.rstrip("TBM")) * (mult if s[-1] in "TBM" else 1)


def tok(r):
    """Tokens of a dataset_list row: p1536 where measured, else the card count."""
    return float(r["tokens_p1536"]) if r["tokens_p1536"] else tokens(r["tokens_card"])


def lang_of(pack):
    return pack.split("-")[1]


def repeat_value(k):
    """Fresh-token value of one token read k times, as a share of a fresh token."""
    return (1 + R_STAR * (1 - math.exp(-(k - 1) / R_STAR))) / k


def new_tokens(new_rows, rows):
    """(part, kind) -> billions of new supply; commitpack-style supersets lose the in-38 subset they contain."""
    in38 = {r["dataset"]: tok(r) / 1e9 for r in rows}
    out = {}
    for r in new_rows:
        if not r["tokens_p1536_B"] or r["adds_new_supply"] not in ("yes", "partly"):
            continue
        t = float(r["tokens_p1536_B"])
        sub = re.match(r"(\S+) \(in the 38", r["overlaps_with"])  # "X (in the 38, ...)": X is inside this row
        if sub and sub.group(1) in in38:
            t -= in38[sub.group(1)]
        key = (lang_of(r["rate_pack"]) if r["part"] == "Indic" and r.get("rate_pack") else r["part"], r["adds_new_supply"])
        out[key] = out.get(key, 0.0) + t
    return out


def supply_table(rows, staged):
    out = [f"Cleaned = raw x {CLEAN_KEEP:.4f} (sample-v0: cleaning dropped 1.97% of docs, dedup 1,345 of 1,414,996).",
           "Staged = rows whose pack is in the 33 packs staged for the corpus-v1 job; English there is fineweb-edu only.", "",
           "| Part | Measured p1536 (B) | Card-only, other tokenizer (B) | Counted rows | Rows with no number | Raw max share of 20T, 4 passes | 3 passes | Cleaned, 4 passes | 3 passes | Staged packs only (B) |",
           "|---|---:|---:|---:|---|---:|---:|---:|---:|---:|"]
    for part in PARTS:
        rs = [r for r in rows if r["part"] == part and r["counted"] == "yes"]
        meas = sum(float(r["tokens_p1536"]) for r in rs if r["tokens_p1536"]) / 1e9
        card = sum(tokens(r["tokens_card"]) for r in rs if not r["tokens_p1536"]) / 1e9
        none = [r["dataset"] for r in rs if not r["tokens_p1536"] and not r["tokens_card"]]
        st = sum(tok(r) for r in rows if r["part"] == part and r["pack_id"] in staged) / 1e9
        tot = (meas + card) * 1e9
        out.append(f"| {part} | {meas:,.1f} | {card:,.1f} | {len(rs)} | {'; '.join(none) or '-'} | "
                   f"{tot * 4 / STAGE1:.2%} | {tot * 3 / STAGE1:.2%} | "
                   f"{tot * CLEAN_KEEP * 4 / STAGE1:.2%} | {tot * CLEAN_KEEP * 3 / STAGE1:.2%} | {st:,.1f} |")
    return out


def indic_tables(rows, split, new, staged):
    """Unique tokens per Indic language (native vs translated), the 8% check, and the per-language check against
    the approved split of the 8% (indic_share_v2)."""
    tot = {}
    for r in rows:
        if r["part"] == "Indic" and r["counted"] == "yes" and r["tokens_p1536"]:
            lang, kind = lang_of(r["pack_id"]), "translated" if r["pack_id"].endswith("sangraha-s") else "native"
            t = tot.setdefault(lang, {"native": 0.0, "translated": 0.0, "staged": 0.0, "packs": []})
            t[kind] += float(r["tokens_p1536"]) / 1e9
            t["staged"] += float(r["tokens_p1536"]) / 1e9 if r["pack_id"] in staged else 0.0
            t["packs"].append(r["pack_id"].split("-", 2)[2])
    out = ["", "## Indic: unique tokens per language (p1536, B)", "",
           "| Language | Native | Translated (sangraha-s) | Total | Packs | Share of Indic supply | Total x 4 passes |",
           "|---|---:|---:|---:|---|---:|---:|"]
    need = INDIC_SHARE * STAGE1 / 1e9
    all_s = sum(t["native"] + t["translated"] for t in tot.values())
    order = sorted(tot, key=lambda k: -(tot[k]["native"] + tot[k]["translated"]))
    for lang in order:
        t = tot[lang]
        s = t["native"] + t["translated"]
        out.append(f"| {LANG[lang]} ({lang}) | {t['native']:,.1f} | {t['translated']:,.1f} | {s:,.1f} | {', '.join(t['packs'])} | {s / all_s:.1%} | {s * 4:,.1f} |")
    n = sum(t["native"] for t in tot.values())
    tr = sum(t["translated"] for t in tot.values())
    s = n + tr
    st = sum(t["staged"] for t in tot.values())
    out += [f"| **All Indic** | **{n:,.1f}** | **{tr:,.1f}** | **{s:,.1f}** | 22 packs | 100% | **{s * 4:,.1f}** |", "",
            f"8% check: the share needs {need:,.0f}B tokens of the 20T. Supply is {s:,.1f}B unique ({tr / s:.0%} translated).",
            f"- At 4 passes it fills {s * 4 / STAGE1 * 1e9:.2%} of 20T (cleaned: {s * 4 * CLEAN_KEEP / STAGE1 * 1e9:.2%}); 3 passes: {s * 3 / STAGE1 * 1e9:.2%}.",
            f"- To fill 8% from this supply, each Indic token is read {need / s:.1f} times on average (rule: at most 4).",
            f"- Gap at 4 passes: 8% needs {need / 4:,.0f}B unique tokens ({need:,.0f}B / 4); supply is {s:,.1f}B, so {need / 4 - s:,.1f}B short.",
            f"- Gap at 3 reads (TSAI to G6, 28 Nov): 8% needs {need / 3:,.1f}B unique; supply is {s:,.1f}B, so {need / 3 - s:,.1f}B short.",
            f"- Staged packs only (no ind-hi-hplt, {st:,.1f}B): {need / 4 - st:,.1f}B short at 4 reads, {need / 3 - st:,.1f}B short at 3 reads."]
    if not split:
        return out
    out += ["", "## Indic: each language against its share of the 8% (Data B's indic_share_v2.csv)", "",
            "Need = share of every batch x 20T. New = Indic sources outside the 38 in `new_sources_preliminary.csv` "
            "(\"yes\" rows, then \"partly\" rows that may overlap web text already counted).", "",
            "| Language | Share of every batch | Tokens needed (B) | Unique needed, 4 reads (B) | 3 reads (B) | Supply in the 38 (B) | of it staged (B) | Reads needed now | Gap at 4 reads now (B) | + new, yes (B) | + new, partly (B) | Gap at 4 reads with all new (B) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    sums = [0.0] * 9
    for lang in sorted(split, key=lambda k: -split[k]):
        sh = split[lang]
        nd = sh / 100 * STAGE1 / 1e9
        t = tot.get(lang, {"native": 0.0, "translated": 0.0, "staged": 0.0})
        sup = t["native"] + t["translated"]
        y, p = new.get((lang, "yes"), 0.0), new.get((lang, "partly"), 0.0)
        gap_now, gap_new = max(0.0, nd / 4 - sup), max(0.0, nd / 4 - sup - y - p)
        vals = [nd, nd / 4, nd / 3, sup, t["staged"], gap_now, y, p, gap_new]
        sums = [a + b for a, b in zip(sums, vals)]
        out.append(f"| {LANG[lang]} ({lang}) | {sh:.2f}% | {nd:,.0f} | {nd / 4:,.1f} | {nd / 3:,.1f} | {sup:,.1f} | {t['staged']:,.1f} | "
                   f"{nd / sup if sup else float('inf'):,.1f} | {gap_now:,.1f} | {y:,.1f} | {p:,.1f} | {gap_new:,.1f} |")
    nd, n4, n3, sup, st, gn, y, p, gw = sums
    out += [f"| **All** | **{sum(split.values()):.2f}%** | **{nd:,.0f}** | **{n4:,.1f}** | **{n3:,.1f}** | **{sup:,.1f}** | **{st:,.1f}** | "
            f"**{nd / sup:,.1f}** | **{gn:,.1f}** | **{y:,.1f}** | **{p:,.1f}** | **{gw:,.1f}** |", "",
            f"- Languages that meet their share at 4 reads now: {', '.join(LANG[l] for l in split if tot.get(l) and tot[l]['native'] + tot[l]['translated'] >= split[l] / 100 * STAGE1 / 4e9) or 'none'}.",
            "- The gap per language adds up to more than the 8% gap above, because the split gives small languages more "
            "than their share of supply (0.3-point floor) and Hindi's surplus cannot fill another language."]
    return out


def fix_tables(rows, new_rows):
    out = []
    now = {p: sum(tok(r) for r in rows if r["part"] == p and r["counted"] == "yes") / 1e9 for p in PARTS}
    new = new_tokens(new_rows, rows)
    by_part = {}
    for (k, kind), t in new.items():
        part = "Indic" if k in LANG else k
        by_part[(part, kind)] = by_part.get((part, kind), 0.0) + t
    blank = {}
    for r in new_rows:
        if not r["tokens_p1536_B"]:
            blank.setdefault(r["part"], []).append(r["dataset"])
    out += ["", "## Fix 1: another source (new sources outside the 38, from new_sources_preliminary.csv)", "",
            "\"yes\" = adds supply not already counted; \"partly\" = may overlap web text already counted, so it is an upper bound. "
            "Rows that overlap a counted row (adds_new_supply = no) are left out. Supersets lose the in-38 subset they contain.", "",
            "| Part | Unique now (B) | Max share now, 4 reads | + new, yes (B) | + new, partly (B) | Max share with yes, 4 reads | with yes + partly | New rows with no count yet |",
            "|---|---:|---:|---:|---:|---:|---:|---|"]
    for p in PARTS:
        y, pt = by_part.get((p, "yes"), 0.0), by_part.get((p, "partly"), 0.0)
        out.append(f"| {p} | {now[p]:,.1f} | {now[p] * 4e9 / STAGE1:.2%} | {y:,.1f} | {pt:,.1f} | "
                   f"{(now[p] + y) * 4e9 / STAGE1:.2%} | {(now[p] + y + pt) * 4e9 / STAGE1:.2%} | {'; '.join(blank.get(p, [])) or '-'} |")

    out += ["", "## Fix 2: more repeats (value of a token read k times)", "",
            f"From the data-constrained scaling fit (arXiv 2305.16264, R* = {R_STAR}): k reads of U unique tokens are worth "
            "U x (1 + R* (1 - e^(-(k-1)/R*))) fresh tokens. The lab rule stops at 4 reads (3 repeats).", "",
            "| Reads k | Worth of the k x U tokens read, in fresh tokens | Value per token read |", "|---:|---:|---:|"]
    for k in (1, 2, 3, 4, 6, 8, 11, 16, 25, 50):
        out.append(f"| {k} | {repeat_value(k) * k:.2f} x U | {repeat_value(k):.0%} |")

    out += ["", "## Fix 3: a smaller share", "",
            "A part gets at most unique tokens x 4 / 20T. Lowering a short part's share to that cap keeps the rule; "
            "the freed share goes to English real or science, which have room (see the supply table). The cost is "
            "less of that part in the model, which only an experiment can price (D6)."]

    lanes = {}
    for p in PARTS:
        y, pt = by_part.get((p, "yes"), 0.0), by_part.get((p, "partly"), 0.0)
        l = lanes.setdefault(LANE[p], [0.0, 0.0])
        l[0] += now[p]
        l[1] += now[p] + y + pt
    out += ["", "## Example: D6's predicted proxy mix W1 (#1046) against supply", "",
            "W1 is the mix D6's 16 proxy runs prefer; D6 says it is not a production mix. Lanes: code = code + synthetic code, "
            "english = English real + synthetic. Reads = share x 20T / supply.", "",
            "| Lane | W1 share | Supply now (B) | Reads now | Unique still needed at 4 reads, now (B) | Supply with all new (B) | Reads with all new | Still needed with all new (B) |",
            "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for lane, sh in W1.items():
        a, b = lanes[lane]
        need = sh * STAGE1 / 1e9
        out.append(f"| {lane} | {sh:.1%} | {a:,.1f} | {need / a:,.1f} | {max(0, need / 4 - a):,.0f} | {b:,.1f} | {need / b:,.1f} | {max(0, need / 4 - b):,.0f} |")

    gap = INDIC_SHARE * STAGE1 / 4 - now["Indic"] * 1e9 - sum(t for (k, _), t in new.items() if k in LANG) * 1e9
    flops = 2 * MT_PARAMS * 2 * gap
    hrs = [flops / (GPU_FLOPS * m) / 3600 for m in MFU]
    out += ["", "## Fix 1b for Indic: translation (estimate, not measured)", "",
            f"- Indic gap at 4 reads after every new Indic source: {gap / 1e9:,.0f}B tokens.",
            f"- Translating that much English with IndicTrans2 en-indic 1B: about 2 x {MT_PARAMS / 1e9:.1f}B parameters x "
            f"(source + target tokens) = {flops:.1e} FLOPs, so {hrs[0]:,.0f} to {hrs[1]:,.0f} H100 GPU-hours at 30% to 10% "
            "utilisation. English source text is not short (English real can fill 73% of 20T).",
            "- Translated text counts inside the 8% (TSAI); how much of a language's share may be translated is not decided "
            "(Data B's proposal: at most 9% of it). Under such a cap translation cannot close the gap."]
    return out


def pack_table_check(rows, pack_table):
    pt = json.load(open(pack_table, encoding="utf-8"))["packs"]
    ours = {r["pack_id"]: r for r in rows}
    key = lambda s: re.split(r"[(+;]", s or "")[0].strip().lower()
    lane_diff = [p for p in pt if LANE.get(ours.get(p, {}).get("part")) != pt[p]["lane"]]
    lic_diff = [p for p in pt if "license" in pt[p] and key(pt[p]["license"]) != key(ours.get(p, {}).get("licence"))]
    has_lic = sum("license" in v for v in pt.values())
    out = ["", "## Check against TSAI's pack table (shards/pack_table.json)", "",
           f"- Packs: {len(pt)} in TSAI's table, {len(ours)} in dataset_list.csv; missing from ours: {', '.join(sorted(set(pt) - set(ours))) or 'none'}; "
           f"not in TSAI's: {', '.join(sorted(set(ours) - set(pt))) or 'none'}.",
           f"- Lane: {len(pt) - len(lane_diff)} of {len(pt)} match our part."
           + (f" Differ: {', '.join(lane_diff)}." if lane_diff else ""),
           f"- Licence (name before any note in brackets): {has_lic - len(lic_diff)} of {has_lic} match."
           + (f" Differ: {', '.join(lic_diff)}." if lic_diff else ""),
           "- TSAI's table has no Hub IDs, sizes or token counts, so supply cannot be compared with it."]
    for p in lic_diff:
        out.append(f"  - {p}: TSAI `{pt[p]['license']}`; ours `{ours[p]['licence']}`")
    return out


def corpus_v1_check(rows, path):
    """TSAI's corpus-v1 (the production run's shards) per part, against the full-source supply of the same packs."""
    cv = {r["pack_id"]: int(r["train_tokens"]) + int(r["validation_tokens"]) for r in csv.DictReader(open(path, encoding="utf-8"))}
    out = ["", "## Check against TSAI's corpus-v1 (run first-training-v1, shards_summary.json; corpus_v1_tokens.csv)", "",
           f"corpus-v1 holds {sum(cv.values()) / 1e9:.2f}B p1536 tokens from {len(cv)} packs (train + validation shards). "
           "It is built from the sample-v0 slices of the staged packs, so it is a small part of what the same sources hold.", "",
           "| Part | Packs in corpus-v1 | corpus-v1 tokens (B) | Full-source tokens of the same packs (B) | corpus-v1 / full source | Packs in the 38 but not in corpus-v1 |",
           "|---|---:|---:|---:|---:|---|"]
    for p in PARTS:
        rs = [r for r in rows if r["part"] == p]
        inn = [r for r in rs if r["pack_id"] in cv]
        c = sum(cv[r["pack_id"]] for r in inn) / 1e9
        full = sum(tok(r) for r in inn) / 1e9
        out.append(f"| {p} | {len(inn)} | {c:,.2f} | {full:,.1f} | {c / full if full else 0:.2%} | {', '.join(r['pack_id'] for r in rs if r['pack_id'] not in cv) or '-'} |")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csv_path")
    ap.add_argument("out_path")
    ap.add_argument("--new", default="new_sources_preliminary.csv")
    ap.add_argument("--indic-split", default="../../02-data-b/mix/indic_share_v2.csv")
    ap.add_argument("--pack-table", default="../shards/pack_table.json")
    ap.add_argument("--staged", default="../jobs/2026-11-19-first-training/staged_packs_33.json")
    ap.add_argument("--corpus-v1", default="corpus_v1_tokens.csv")
    a = ap.parse_args()
    rows = list(csv.DictReader(open(a.csv_path, encoding="utf-8")))
    cols = list(rows[0].keys())
    cv = ({r["pack_id"]: int(r["train_tokens"]) + int(r["validation_tokens"]) for r in csv.DictReader(open(a.corpus_v1, encoding="utf-8"))}
          if os.path.exists(a.corpus_v1) else None)
    for c in ["counted", "count_reason"] + (["in_corpus_v1", "corpus_v1_tokens"] if cv is not None else []):
        if c not in cols:
            cols.insert(cols.index("notes"), c)
    for r in rows:
        ok, why = COUNT.get(r["dataset"], (True, ""))
        r["counted"], r["count_reason"] = ("yes" if ok else "no"), why
        if cv is not None:
            r["in_corpus_v1"], r["corpus_v1_tokens"] = ("yes", str(cv[r["pack_id"]])) if r["pack_id"] in cv else ("no", "0")
    w = csv.DictWriter(open(a.csv_path, "w", newline="", encoding="utf-8"), fieldnames=cols)
    w.writeheader()
    w.writerows(rows)

    staged = set(json.load(open(a.staged, encoding="utf-8"))) if os.path.exists(a.staged) else set()
    new_rows = list(csv.DictReader(open(a.new, encoding="utf-8"))) if os.path.exists(a.new) else []
    split = ({r["lang"]: float(r["share_of_batch_pct_unrounded"]) for r in csv.DictReader(open(a.indic_split, encoding="utf-8"))}
             if os.path.exists(a.indic_split) else {})
    out = supply_table(rows, staged)
    out += indic_tables(rows, split, new_tokens(new_rows, rows), staged)
    out += fix_tables(rows, new_rows)
    if os.path.exists(a.pack_table):
        out += pack_table_check(rows, a.pack_table)
    if os.path.exists(a.corpus_v1):
        out += corpus_v1_check(rows, a.corpus_v1)
    open(a.out_path, "w", encoding="utf-8").write("\n".join(out) + "\n")
    print("\n".join(out))


if __name__ == "__main__":
    main()
