#!/usr/bin/env python3
"""lid_compare.py - Lab 5 task 0 (b): IndicLID-FTN and GlotLID side by side, on every document of the diagnosis packs
(500 per pack), or with --cap1-dir of the CAP-1 packs (every document; outputs get the suffix _cap1).

Both models vote the way lang_id.judge does (same paragraphs, letter-weighted). Counts only, never text:
  -> lid_compare_by_pack.csv   per pack: judged documents, how often each model says the pack's language, how often
                               the two models agree, and the most common labels where they do not
  -> lid_compare_crosstab.csv  per pack: documents for each (IndicLID language, GlotLID language) pair
Also prints the time per model (documents per second, one core).

Setup as lang_label_check.py:  $PY lid_compare.py [--packs-dir <folder with ind-*.parquet>] [--langs hi,mr,sa]
                               $PY lid_compare.py --cap1-dir <folder with ind-*/Part_1 and ind-*/Heldout>
"""
import argparse
import time
from collections import Counter

import lang_id
import lang_label_check as llc


def timed(predict, clock):
    """predict, adding its wall time to clock[0]."""
    def f(texts):
        t = time.perf_counter()
        out = predict(texts)
        clock[0] += time.perf_counter() - t
        return out
    return f


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--packs-dir", help="default: diag_packs_dir of the config")
    ap.add_argument("--cap1-dir", help="the CAP-1 packs instead of the diagnosis packs, as lang_label_check.py run")
    ap.add_argument("--langs", default="hi,mr,sa", help="pack languages to compare")
    ap.add_argument("--out-dir", default=str(llc.HERE))
    a = ap.parse_args()
    cfg = lang_id.load_config()
    packs_dir = lang_id.cfg_path(cfg, "diag_packs_dir") if not a.packs_dir else lang_id.Path(a.packs_dir)
    langs = a.langs.split(",")
    c1, c2 = [0.0], [0.0]
    p1 = timed(lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid_model")), c1)
    p2 = timed(lang_id.FastTextLID(lang_id.cfg_path(cfg, "lid2_model")), c2)
    by_pack, cross, n_docs = [], [], 0
    for pack, lang in cfg["packs"].items():
        if lang not in langs:
            continue
        files = sorted((lang_id.Path(a.cap1_dir) / pack).glob("*/*.parquet")) if a.cap1_dir \
            else [packs_dir / f"{pack}.parquet"]
        texts = llc.read_texts(files)
        res = [lang_id.judge(t, lang, p1, cfg, p2) for t in texts.values()]
        n_docs += len(res)
        res = [r for r in res if r["lid_lang"]]  # judged: not short, not other_script
        n = len(res)
        both = Counter((r["lid_lang"], r["lid2_lang"]) for r in res)
        by_pack.append({
            "pack": pack, "lang": lang, "docs": len(texts), "judged": n,
            "indiclid_says_pack": sum(r["lid_lang"] == lang for r in res),
            "glotlid_says_pack": sum(r["lid2_lang"] == lang for r in res),
            "both_say_pack": both[(lang, lang)],
            "models_agree": sum(k for (x, y), k in both.items() if x == y),
            "agree_pct": llc.pct(sum(k for (x, y), k in both.items() if x == y), n),
            "glotlid_shares_under_0.6": sum(r["lid2_share"] < cfg["min_vote_share"] for r in res),
            "top_disagreements": "; ".join(f"{x}/{y}:{k}" for (x, y), k in
                                           [p for p in both.most_common() if p[0][0] != p[0][1]][:6]),
            "glotlid_labels": "; ".join(f"{k}:{v}" for k, v in Counter(r["lid2_label"] for r in res).most_common(6))})
        cross += [{"pack": pack, "indiclid": x, "glotlid": y, "docs": k} for (x, y), k in sorted(both.items())]
        print(f"{pack}: {by_pack[-1]['agree_pct']}% agree, {by_pack[-1]['top_disagreements']}", flush=True)
    if not by_pack:
        raise SystemExit(f"no pack of {a.langs} in the config")
    out, sfx = lang_id.Path(a.out_dir), "_cap1" if a.cap1_dir else ""
    llc.write_csv(out / f"lid_compare_by_pack{sfx}.csv", by_pack, list(by_pack[0]))
    llc.write_csv(out / f"lid_compare_crosstab{sfx}.csv", cross, ["pack", "indiclid", "glotlid", "docs"])
    print(f"{n_docs} documents; model time: IndicLID {c1[0]:.1f}s ({n_docs / max(c1[0], 1e-9):.0f} docs/s), "
          f"GlotLID {c2[0]:.1f}s ({n_docs / max(c2[0], 1e-9):.0f} docs/s), one core")


if __name__ == "__main__":
    main()
