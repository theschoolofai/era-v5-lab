#!/usr/bin/env python3
"""supply_v1.py - Lab 5 task 1 (Team 2): dataset list and supply check for the Indic and code-adjacent packs.

Purpose. One row per Indic and code-adjacent pack of the 38: source, licence, language, staged for corpus v1 or not,
sample-v0 shard or not; its sample-v0 supply (documents, p1536 tokens, and the same after exact dedup of each document's
token sequence); its full-source tokens where a source states them. Then one row per language and what the fixed 8%
Indic share needs per 1B training tokens at the split given by --share (lang, share_of_batch_pct), against that supply.
A language with 0 in the split gets the 0.3 floor (indic_share_v1.md); then the rows no longer add up to 8 (the
script prints the sum). indic_share_v2.csv (#1038) has the floor inside the split and sums to 8.00.

"Unique tokens" follows Team 1's PR #959: the tokens of a source, counted once, before repeats. #959 does no hash dedup;
the exact-dedup columns here are an extra check on the sample shards.
Reads: --repeats, default 3. Lab 5 brief (Team 1 task 1): "up to 3 repeats per source in pre-training, up to 4 epochs per
dataset"; TSAI in G6, 28 Nov 08:02 UTC: "'3 repeats' means the data is read 3 times in total", and the 4 epochs are a
per-dataset cap over pre-training and mid-training together. #959 uses 4; run with --repeats 4 to compare.
Task 4 columns (is a pack new, and does it have the three things a source needs): pack_table row with no null field
(pack_table.row of main), rules of the corpus-v1 cleaner clean.py that name the pack, shared F1 scope, Data B medicines
(indic_rules/rules_status.md), and with --raw the sample-v0 parquet parts and their required columns.

Inputs (read only):
  --repo    lab repo main: pack_table.json/.py, approved_inputs.json, staged_packs_33.json,
            spec_v1_1/clean.py, indic_rules/rules_status.md, and Team 1's 19 Nov rehearsal shards.log (p1536 counts for
            the packs TSAI's 16 Nov shards do not have)
  --share   the per-language split CSV, e.g. ../mix/indic_share_v2.csv (columns lang, share_of_batch_pct)
  --shards  TSAI's 16 Nov p1536 sample-v0 shards: <pack>-train-000000.json (shard-v1 manifest), .bin (uint32), .idx.npy
  --full    dataset_list.csv of PR #959 (head 43854e4): full-source p1536 tokens per pack. Without it: "Gap".
  --raw     sample-v0 raw root (<split>/<pack>/part-*.parquet), optional; needs pyarrow
Outputs: --out supply_v1.csv (row_type pack, language, total). Prints the tables as Markdown. Counts only, no text.

Command (from this folder; about 1 s):
  ARROW_DEFAULT_MEMORY_POOL=system python3 -I -B supply_v1.py --repo ../../.. --shards <shards-p1536> \
      --share ../mix/indic_share_v2.csv --full <pr959 dataset_list.csv> --raw <tok-sample-v0> --out supply_v1.csv
  (--repeats 3 is the default)
"""
import argparse, csv, hashlib, importlib.util, json, re, sys
from pathlib import Path

import numpy as np

EOS = 130822
REPEATS = 3            # default of --repeats: 3 reads per source in pre-training (brief, Team 1 task 1; TSAI, G6 28 Nov)
STAGE1 = 20e12         # brief, Team 1 design task 1: Stage 1 budget of 20T tokens
FLOOR = 0.3            # indic_share_v1.md: 0.3 points of the 8% per language; used only where the split gives 0
T1_LOG = "teams/01-data-a/jobs/logs/2026-11-19-first-training-rehearsal-38packs/logs/run-38pack/shards.log"
JOB = "teams/01-data-a/jobs/2026-11-19-first-training"


def kind(pack):
    return "code-adjacent" if pack.startswith("cadj-") else "translated" if pack.endswith("sangraha-s") else "native"


def shard_supply(shards, pack):
    """(docs, tokens, duplicate docs, duplicate tokens, hashes) of TSAI's train shard; None when there is no shard.
    A duplicate is a document whose token sequence (EOS included) was already seen in this pack."""
    man = shards / f"{pack}-train-000000.json"
    if not man.exists():
        return None
    m = json.loads(man.read_text(encoding="utf-8"))
    idx = np.load(shards / f"{pack}-train-000000.idx.npy")
    raw = np.memmap(shards / m["payload_uri"], dtype="<u4", mode="r")
    head, tok = raw[:256], raw[256:]  # 1,024-byte header: magic 20261025, version 2, token count (shard_format_v1.md)
    assert list(head[:3]) == [20261025, 2, m["token_count"]], f"{pack}: header"
    assert m["schema_version"] == "shard-v1" and m["doc_count"] == len(idx) - 1 and m["token_count"] == idx[-1] == len(tok)
    assert (tok[idx[1:] - 1] == EOS).all(), f"{pack}: a document does not end with EOS"
    seen, dup_docs, dup_tok = set(), 0, 0
    for a, b in zip(idx[:-1], idx[1:]):
        h = hashlib.blake2b(tok[a:b].tobytes(), digest_size=16).digest()
        if h in seen:
            dup_docs, dup_tok = dup_docs + 1, dup_tok + int(b - a)
        seen.add(h)
    return m["doc_count"], m["token_count"], dup_docs, dup_tok, seen


def rehearsal(log):
    """{pack: (docs, tokens)} of the train parts Team 1's rehearsal wrote (p1536, same 86 raw parts)."""
    out = {}
    for line in log.read_text(encoding="utf-8").splitlines():
        m = re.match(r"written\s+train/([\w-]+)/part-\d+\.parquet: \d+ shard\(s\), (\d+) docs, (\d+) tokens", line)
        if m:
            d, t = out.get(m[1], (0, 0))
            out[m[1]] = (d + int(m[2]), t + int(m[3]))
    return out


def task4_columns(repo, raw, required):
    """{pack: {...}}: pack_table row, cleaner rules, shared F1, Data B medicines, raw parquet parts (task 4)."""
    sys.dont_write_bytecode = True
    spec = importlib.util.spec_from_file_location("pack_table", repo / "teams/01-data-a/shards/pack_table.py")
    pt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pt)
    clean = (repo / "teams/01-data-a/spec_v1_1/clean.py").read_text(encoding="utf-8")
    scope = clean.split("DEFERRED_RULES")[0]
    f1 = next(l for l in clean.splitlines() if l.strip().startswith('"f1_rule.py": frozenset'))
    status = (repo / "teams/02-data-b/indic_rules/rules_status.md").read_text(encoding="utf-8")
    out = {}
    for pack in pt.load():
        try:
            pt.row(pack)
            ok = "yes"
        except pt.PackTableError as e:
            ok = f"no: {e}"
        n = len(re.findall(rf'^\s+"D[AB]-[A-H]\d-\d{{3}}": frozenset\(\{{[^}}]*"{re.escape(pack)}"', scope, re.M))
        m = re.search(rf"^\| {re.escape(pack)} \| \d+ \| (\d+) \| (\d+) \| \d+ \|$", status, re.M)
        out[pack] = {"pack_table_row_ok": ok, "clean_rules_on_pack": n, "shared_f1": "yes" if f'"{pack}"' in f1 else "no",
                     "datab_medicines_ready_notready": f"{m[1]}/{m[2]}" if m else "none"}
        if raw:
            import pyarrow.parquet as pq  # noqa: PLC0415
            parts = {s: sorted((raw / s / pack).glob("part-*.parquet")) for s in ("train", "heldout")}
            cols = set(pq.read_schema(parts["train"][0]).names) if parts["train"] else set()
            out[pack]["raw_parts_train_heldout"] = f"{len(parts['train'])}/{len(parts['heldout'])}"
            out[pack]["raw_required_columns"] = "yes" if set(required) <= cols else f"missing {sorted(set(required) - cols)}"
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--shards", type=Path, required=True)
    ap.add_argument("--share", type=Path, required=True, help="per-language split CSV (lang, share_of_batch_pct)")
    ap.add_argument("--full", type=Path)
    ap.add_argument("--raw", type=Path)
    ap.add_argument("--repeats", type=int, default=REPEATS, help="reads per source in Stage 1 (default 3, TSAI)")
    ap.add_argument("--out", type=Path, default=Path("supply_v1.csv"))
    a = ap.parse_args()
    R = a.repeats
    table = json.loads((a.repo / "teams/01-data-a/shards/pack_table.json").read_text(encoding="utf-8"))["packs"]
    scope_file = json.loads((a.repo / JOB / "approved_inputs.json").read_text(encoding="utf-8"))
    approved = {p["pack_id"]: p for p in scope_file["packs"]}
    t4 = task4_columns(a.repo, a.raw, scope_file["required_columns"])
    staged = set(json.loads((a.repo / JOB / "staged_packs_33.json").read_text(encoding="utf-8")))
    share = {r["lang"]: float(r["share_of_batch_pct"]) for r in csv.DictReader(open(a.share, encoding="utf-8"))}
    t1 = rehearsal(a.repo / T1_LOG)
    full = {}
    if a.full:
        full = {r["pack_id"]: float(r["tokens_p1536"]) for r in csv.DictReader(open(a.full, encoding="utf-8")) if r["tokens_p1536"]}

    rows, all_hashes = [], set()
    for pack in sorted(p for p in approved if p.startswith(("ind-", "cadj-"))):
        t, ap_row = table[pack], approved[pack]
        s = shard_supply(a.shards, pack)
        if s:
            docs, tokens, dd, dt, hashes = s
            cross = len(hashes & all_hashes)      # documents already in an earlier pack (sorted order)
            all_hashes |= hashes
            src = "TSAI shard 16 Nov"
        else:
            docs, tokens = t1.get(pack, ("", ""))
            dd = dt = cross = ""
            src = "Team 1 rehearsal 19 Nov (shards.log)" if pack in t1 else "Gap"
        rows.append({"row_type": "pack", "pack_id": pack, "language": t["language"], "script": t["script"], "kind": kind(pack),
                     "source": ap_row["source"], "licence": t["license"], "in_38": "yes", "staged_corpus_v1": "yes" if pack in staged else "no",
                     "tsai_sample_shard": "yes" if s else "no", "sample_docs": docs, "sample_tokens_p1536": tokens, "sample_source": src,
                     "exact_dup_docs_in_pack": dd, "exact_dup_tokens_in_pack": dt, "docs_also_in_earlier_pack": cross,
                     "sample_unique_tokens_exact": tokens - dt if s else "",
                     "full_source_tokens_p1536": round(full[pack]) if pack in full else "Gap",
                     "full_source_from": "PR #959 dataset_list.csv @43854e4" if pack in full else "none", **t4[pack]})

    def tot(rs, col):
        return sum(r[col] for r in rs if isinstance(r[col], (int, float)))

    langs = sorted({r["language"] for r in rows if r["kind"] != "code-adjacent"}, key=lambda l: -share.get(l, 0))
    out_lang = []
    for lang in langs:
        rs = [r for r in rows if r["language"] == lang]
        st = [r for r in rs if r["staged_corpus_v1"] == "yes"]
        nat = [r for r in st if r["kind"] == "native"]
        sh = share.get(lang, 0.0)
        f_nat, f_all = tot(nat, "full_source_tokens_p1536"), tot(st, "full_source_tokens_p1536")
        eff = sh if sh else FLOOR         # 0 in the split (ml, or in v1): the floor, which makes the rows non-additive
        out_lang.append({"row_type": "language", "language": lang, "packs_in_38": " ".join(r["pack_id"] for r in rs),
                         "packs_staged": " ".join(r["pack_id"] for r in st),
                         "sample_tokens_native_staged": tot(nat, "sample_tokens_p1536"), "sample_tokens_all_staged": tot(st, "sample_tokens_p1536"),
                         "full_tokens_native_all38": round(tot([r for r in rs if r["kind"] == "native"], "full_source_tokens_p1536")),
                         "full_tokens_native_staged": round(f_nat), "full_tokens_all_staged": round(f_all),
                         "split_file": a.share.name, "split_share_pct": sh, "share_used_pct": eff,
                         "share_note": "from the split" if sh else "0 in the split; the 0.3 floor is used",
                         "reads": R, "need_per_1B_tokens": round(eff / 100 * 1e9), "need_unique_per_1B": round(eff / 100 * 1e9 / R),
                         "sample_all_staged_covers_B_at_1_read": round(tot(st, "sample_tokens_p1536") / (eff / 100 * 1e9), 2),
                         "max_run_native_staged_B": round(R * f_nat / (eff / 100) / 1e9, 1),
                         "max_run_all_staged_B": round(R * f_all / (eff / 100) / 1e9, 1),
                         "need_unique_20T_B": round(eff / 100 * STAGE1 / R / 1e9, 1),
                         "gap_20T_native_staged_B": round(eff / 100 * STAGE1 / R / 1e9 - f_nat / 1e9, 1),
                         "gap_20T_all_staged_B": round(eff / 100 * STAGE1 / R / 1e9 - f_all / 1e9, 1)})
    cols = list(rows[0]) + [c for c in out_lang[0] if c not in rows[0]] + ["max_share_of_20T_pct"]
    totals = []
    for name, rs in (("indic all 38", [r for r in rows if r["kind"] != "code-adjacent"]),
                     ("indic staged", [r for r in rows if r["kind"] != "code-adjacent" and r["staged_corpus_v1"] == "yes"]),
                     ("indic staged native", [r for r in rows if r["kind"] == "native" and r["staged_corpus_v1"] == "yes"]),
                     ("code-adjacent", [r for r in rows if r["kind"] == "code-adjacent"])):
        f = tot(rs, "full_source_tokens_p1536")
        t = {"row_type": "total", "pack_id": name, "sample_docs": tot(rs, "sample_docs"), "sample_tokens_p1536": tot(rs, "sample_tokens_p1536"),
             "full_source_tokens_p1536": round(f), "reads": R, "max_share_of_20T_pct": round(100 * R * f / STAGE1, 2)}
        if name.startswith("indic"):   # the fixed 8% of every batch (TSAI)
            need = 0.08 * STAGE1 / R
            t.update(split_share_pct=8.0, need_unique_20T_B=round(need / 1e9, 1), gap_20T_all_staged_B=round((need - f) / 1e9, 1))
        totals.append(t)
    with open(a.out, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows + out_lang + totals)

    print("| pack | lang | kind | staged v1 | TSAI shard | docs | tokens | exact dups in pack | in an earlier pack | full source (B) |")
    print("|---|---|---|---|---|---:|---:|---:|---:|---:|")
    def n(x, scale=None, fmt=","):
        return format(x / scale if scale else x, fmt) if isinstance(x, (int, float)) else (x or "-")

    for r in rows:
        print(f"| {r['pack_id']} | {r['language']} | {r['kind']} | {r['staged_corpus_v1']} | {r['tsai_sample_shard']} | {n(r['sample_docs'])} | "
              f"{n(r['sample_tokens_p1536'])} | {n(r['exact_dup_docs_in_pack'])} | {n(r['docs_also_in_earlier_pack'])} | "
              f"{n(r['full_source_tokens_p1536'], 1e9, '.2f')} |")
    print("\n| pack | staged v1 | pack_table row, no null | clean.py rules (without F1) | shared F1 | Data B medicines ready/not ready | raw parts train/heldout | required columns |")
    print("|---|---|---|---:|---|---|---|---|")
    for r in rows:
        print(f"| {r['pack_id']} | {r['staged_corpus_v1']} | {r['pack_table_row_ok']} | {r['clean_rules_on_pack']} | {r['shared_f1']} | "
              f"{r['datab_medicines_ready_notready']} | {r.get('raw_parts_train_heldout', '-')} | {r.get('raw_required_columns', '-')} |")
    print(f"staged packs not in the 38: {sorted(staged - set(approved)) or 'none'}; Indic and code-adjacent packs staged: "
          f"{sum(r['staged_corpus_v1'] == 'yes' for r in rows)} of {len(rows)}")
    print("\n| lang | packs staged | sample tokens, native | sample tokens, all staged | full source native, all 38 (B) "
          "| full native staged (B) | full all staged (B) |")
    print("|---|---|---:|---:|---:|---:|---:|")
    for r in out_lang:
        print(f"| {r['language']} | {r['packs_staged'].replace('ind-' + r['language'] + '-', '')} | {n(r['sample_tokens_native_staged'])} | "
              f"{n(r['sample_tokens_all_staged'])} | {n(r['full_tokens_native_all38'], 1e9, '.2f')} | "
              f"{n(r['full_tokens_native_staged'], 1e9, '.2f')} | {n(r['full_tokens_all_staged'], 1e9, '.2f')} |")
    print(f"\n| lang | share % ({a.share.name}) | need per 1B (M) | unique per 1B at {R} reads (M) | sample covers, 1 read (B) | full native staged (B) | full all staged (B) "
          f"| max run at {R} reads, native (B) | all staged (B) | 20T needs unique (B) | gap native (B) | gap all (B) |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for r in out_lang:
        print(f"| {r['language']} | {r['share_used_pct']}{'' if r['split_share_pct'] else ' (floor)'} | {r['need_per_1B_tokens'] / 1e6:.1f} | "
              f"{r['need_unique_per_1B'] / 1e6:.2f} | {r['sample_all_staged_covers_B_at_1_read']} | "
              f"{r['full_tokens_native_staged'] / 1e9:.2f} | {r['full_tokens_all_staged'] / 1e9:.2f} | "
              f"{r['max_run_native_staged_B']:,} | {r['max_run_all_staged_B']:,} | {r['need_unique_20T_B']} | "
              f"{r['gap_20T_native_staged_B']} | {r['gap_20T_all_staged_B']} |")
    print(f"split {a.share.name}: sum of the file's shares {sum(share.values()):.2f}; sum of the shares used "
          f"{sum(r['share_used_pct'] for r in out_lang):.2f} (floor used for: {', '.join(r['language'] for r in out_lang if not r['split_share_pct']) or 'none'})")
    for t in totals:
        extra = f"; 8% of 20T at {R} reads needs {t['need_unique_20T_B']}B unique, short {t['gap_20T_all_staged_B']}B" if "need_unique_20T_B" in t else ""
        print(f"total {t['pack_id']}: sample docs {t['sample_docs']:,}, sample tokens {t['sample_tokens_p1536']:,}, full source "
              f"{t['full_source_tokens_p1536'] / 1e9:.1f}B, at most {t['max_share_of_20T_pct']}% of 20T at {R} reads{extra}")
    print(f"cross-pack exact duplicates over the {sum(1 for r in rows if r['tsai_sample_shard'] == 'yes')} TSAI shards: "
          f"{sum(r['docs_also_in_earlier_pack'] or 0 for r in rows)} documents; wrote {a.out}")


if __name__ == "__main__":
    main()
