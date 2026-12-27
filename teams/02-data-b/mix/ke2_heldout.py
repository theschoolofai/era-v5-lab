"""KE2 R2: held-out Indic text for hi, mr, bn, ta, sa.

Source: FineWeb-2 *test* split (HuggingFaceFW/fineweb-2, data/<config>/test/*.parquet).
The test split is disjoint from the train split that word_cost.py counted, so no
document here was counted in ke2_words_v1.csv or word_cost_v1.md.
Takes documents in file order until --mb MB of UTF-8 text per language.
Label: FineWeb-2's language label (GlotLID) and language_score; not read by people.

--f2 REPO runs F2, G9's benchmark-overlap check (REPO/teams/09-evaluation/decontam/decontam_check.py,
full fingerprint set v2, unchanged), on each language's documents and drops every flagged document.
The set includes heldout_g5_v1 (Team 5's held-out set, also drawn from the FineWeb-2 test split),
so documents shared with it are dropped too. Flagged ids and items go to <out>/<lang>/f2_flagged.jsonl.

Run:  pip install -q pyarrow huggingface_hub
      git clone --depth 1 https://github.com/theschoolofai/era-v5-lab lab
      python ke2_heldout.py --mb 10 --out ke2_heldout --f2 lab
Writes ke2_heldout/<lang>/docs.parquet (id, text, lang, fw2_config, language_score)
and prints docs, MB, F2 result and sha256 of each file, and ke2_heldout/summary.json.
"""
import argparse, hashlib, json, os, subprocess, sys, time
import pyarrow as pa, pyarrow.parquet as pq
from huggingface_hub import HfFileSystem

DATASET, SPLIT_NAME = "HuggingFaceFW/fineweb-2", "test"
LANGS = {"hi": "hin_Deva", "mr": "mar_Deva", "bn": "ben_Beng", "ta": "tam_Taml", "sa": "san_Deva"}

def read(fs, cfg, cap):
    files = sorted(fs.ls(f"datasets/{DATASET}/data/{cfg}/{SPLIT_NAME}", detail=False))
    ids, texts, scores, nbytes = [], [], [], 0
    for f in files:
        with fs.open(f, "rb") as fh:
            pf = pq.ParquetFile(fh)
            for rg in range(pf.num_row_groups):
                t = pf.read_row_group(rg, columns=["id", "text", "language_score"]).to_pydict()
                for i, x, s in zip(t["id"], t["text"], t["language_score"]):
                    ids.append(i); texts.append(x); scores.append(s)
                    nbytes += len(x.encode("utf-8"))
                    if nbytes >= cap:
                        return ids, texts, scores
    return ids, texts, scores

def f2(repo, path, flagged_out):
    """G9's decontam_check.py on one parquet: (flagged ids, set line, summary line)."""
    tool = os.path.join(repo, "teams", "09-evaluation", "decontam", "decontam_check.py")
    fingerprints = os.path.join(repo, "teams", "09-evaluation", "fingerprints", "v2")
    p = subprocess.run([sys.executable, tool, path, "--fingerprints", fingerprints,
                        "--id-field", "id", "--text-field", "text"],
                       capture_output=True, text=True, check=True)
    open(flagged_out, "w").write(p.stdout)
    ids = {json.loads(l)["doc_id"] for l in p.stdout.splitlines() if l.strip()}
    err = [l for l in p.stderr.splitlines() if l.strip()]
    return ids, next((l for l in err if l.startswith("fingerprints")), ""), next((l for l in err if l.startswith("docs ")), "")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mb", type=float, default=10)
    ap.add_argument("--out", default="ke2_heldout")
    ap.add_argument("--f2", metavar="REPO", help="lab repo checkout: run G9's F2 and drop flagged docs")
    a = ap.parse_args()
    fs = HfFileSystem()
    summary = dict(dataset=DATASET, split=SPLIT_NAME, mb_cap=a.mb, command="python " + " ".join(sys.argv), langs={})
    for lang, cfg in LANGS.items():
        t0 = time.time()
        ids, texts, scores = read(fs, cfg, a.mb * 1e6)
        d = os.path.join(a.out, lang); os.makedirs(d, exist_ok=True)
        p = os.path.join(d, "docs.parquet")
        def write(I, T, S):
            pq.write_table(pa.table({"id": I, "text": T, "lang": [lang] * len(I),
                                     "fw2_config": [cfg] * len(I), "language_score": S}), p)
        write(ids, texts, scores)
        row = dict(config=cfg, docs_read=len(ids), text_MB_read=round(sum(len(x.encode()) for x in texts) / 1e6, 2))
        if a.f2:
            bad, setline, docsline = f2(a.f2, p, os.path.join(d, "f2_flagged.jsonl"))
            keep = [k for k, i in enumerate(ids) if i not in bad]
            ids, texts, scores = [ids[k] for k in keep], [texts[k] for k in keep], [scores[k] for k in keep]
            write(ids, texts, scores)
            row.update(f2_flagged=len(bad), f2_set=setline, f2_summary=docsline)
        sha = hashlib.sha256(open(p, "rb").read()).hexdigest()
        row.update(docs=len(ids), text_MB=round(sum(len(x.encode()) for x in texts) / 1e6, 2),
                   file_MB=round(os.path.getsize(p) / 1e6, 2), min_score=round(min(scores), 3),
                   sha256=sha, seconds=round(time.time() - t0))
        summary["langs"][lang] = row
        print(lang, json.dumps(row, ensure_ascii=False), flush=True)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
