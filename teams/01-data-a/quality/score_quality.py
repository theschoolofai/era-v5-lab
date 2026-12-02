r"""D5 (Lab 5, lead addition 5): score every document of Team 1's sample-v0 packs with an open quality classifier.

    python -I teams/01-data-a/quality/score_quality.py --packs <folder with the raw sample-v0 packs> --out out/d5_scores

Which classifier scores which pack is in quality_classifiers.json (FineWeb-Edu for English web, science and Stack
Exchange; FineMath for math; Stack-Edu per programming language for code and notebooks; cadj-commits is not scored).
Each returns one regression score; int_score = round(clamp(score, 0, 5)), as the classifiers' model cards do.

What it reads. The train parts that the sample-v0 manifest lists for each pack in the table, found under --packs by size
and sha256 (ke2/word_freq.train_parts) and checked against the manifest's row count. Held-out parts are not scored: they
become validation shards and are never filtered. Only doc_id and text are read.

What it writes, in --out (inside the repository's out/):
  scores/<pack>.parquet   doc_id, part, row, score (4 decimals), int_score, n_chars: one row per train document, in
                          part and row order. No text. doc_ids are stable through cleaning, so the scores join to the
                          cleaned documents and to the shards' docs.parquet by doc_id.
  quality_summary.json    per pack: classifier, model id and the commit it resolved to, max_length, documents, the
                          int_score histogram (0-5), score quantiles (p10..p90), the share at int_score >= 2 and >= 3,
                          seconds; the input parts with sha256; device, dtype and versions.
A pack whose scores file already exists and names the same input sha256 values and classifier commit is skipped, so
a stopped run resumes (useful in a Kaggle session with a time limit).

Text longer than max_length tokens is cut at the head (the classifiers' own usage: truncation=True); characters past
max_length * 8 are dropped before tokenizing, which changes nothing the model sees and saves time on long files.
On a GPU the model runs in float16; scores can differ from float32 in the third decimal, so int_score near a .5
boundary can differ between devices. The summary records device and dtype.

Needs torch, transformers, pyarrow (and huggingface_hub, which transformers installs).
"""
import sys
sys.dont_write_bytecode = True

import argparse, hashlib, json, platform, time  # noqa: E402
from collections import defaultdict  # noqa: E402
from pathlib import Path  # noqa: E402

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
sys.path.insert(0, str(REPO / "teams/01-data-a/ke2"))
from word_freq import sha256, text_sha256, train_parts  # noqa: E402

TABLE = HERE / "quality_classifiers.json"
MANIFEST = REPO / "teams/01-data-a/jobs/2026-11-02-tokenizer-sample-v0-clean/tokenizer_sample_v0_manifest.json"
QUANTILES = (0.1, 0.25, 0.5, 0.75, 0.9)


def int_score(score):
    return int(round(max(0.0, min(float(score), 5.0))))


def load_table(path=TABLE):
    t = json.loads(Path(path).read_text(encoding="utf-8"))
    for pack, name in t["packs"].items():
        if name is not None and name not in t["classifiers"]:
            raise SystemExit(f"ERROR: {path}: pack {pack} names classifier {name!r}, which is not defined")
        if name is None and pack not in t.get("unscored", {}):
            raise SystemExit(f"ERROR: {path}: pack {pack} is not scored but has no reason under 'unscored'")
    return t


class HFScorer:
    """One classifier, loaded once. score(texts) -> list of float, in the order given."""

    def __init__(self, spec, device="auto", batch_size=64):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self.torch = torch
        self.device = ("cuda" if torch.cuda.is_available() else "cpu") if device == "auto" else device
        self.dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
        kw = {"revision": spec.get("revision")}
        if spec.get("subfolder"):
            kw["subfolder"] = spec["subfolder"]
        self.tok = AutoTokenizer.from_pretrained(spec["model"], **kw)
        self.model = AutoModelForSequenceClassification.from_pretrained(spec["model"], **kw)  # float32; cast below
        self.model.to(device=self.device, dtype=self.dtype).eval()        # (works across transformers versions)
        self.max_length, self.batch_size = int(spec["max_length"]), int(batch_size)
        self.commit = resolve_commit(spec)

    def score(self, texts):
        cut = self.max_length * 8
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))     # similar lengths per batch: less padding
        out = [0.0] * len(texts)
        with self.torch.inference_mode():
            for s in range(0, len(order), self.batch_size):
                idx = order[s:s + self.batch_size]
                enc = self.tok([(texts[i] or "")[:cut] for i in idx], return_tensors="pt", padding="longest",
                               truncation=True, max_length=self.max_length).to(self.device)
                logits = self.model(**enc).logits.squeeze(-1).float().cpu().tolist()
                for i, v in zip(idx, logits if isinstance(logits, list) else [logits]):
                    out[i] = float(v)
        return out


def resolve_commit(spec):
    """The model repository's commit the run used (the pinned revision, or the current main)."""
    try:
        from huggingface_hub import HfApi
        return HfApi().model_info(spec["model"], revision=spec.get("revision")).sha
    except Exception as e:  # offline or no hub access: recorded as unknown, never guessed
        return f"unknown ({type(e).__name__})"


def histogram(scores):
    h = [0] * 6
    for s in scores:
        h[int_score(s)] += 1
    return h


def quantiles(scores):
    if not scores:
        return {}
    s = sorted(scores)
    return {f"p{int(q * 100)}": round(s[min(len(s) - 1, int(q * (len(s) - 1) + 0.5))], 4) for q in QUANTILES}


def score_pack(pack, found, scorer, classifier, out):
    """Score one pack's train parts; write scores/<pack>.parquet; return its summary entry."""
    import pyarrow as pa
    import pyarrow.parquet as pq
    t0 = time.time()
    rows = {"doc_id": [], "part": [], "row": [], "score": [], "int_score": [], "n_chars": []}
    inputs = []
    for path, listed in found:
        pf = pq.ParquetFile(path)
        if pf.metadata.num_rows != listed["rows"]:
            raise SystemExit(f"ERROR: {path} has {pf.metadata.num_rows} rows, the manifest lists {listed['rows']}")
        t = pq.read_table(path, columns=["doc_id", "text"])
        ids, texts = t.column("doc_id").to_pylist(), t.column("text").to_pylist()
        scores = scorer.score(texts)
        if len(scores) != len(ids):
            raise SystemExit(f"ERROR: {path}: {len(scores)} scores for {len(ids)} documents")
        rows["doc_id"] += ids
        rows["part"] += [listed["path"]] * len(ids)
        rows["row"] += list(range(len(ids)))
        rows["score"] += [round(s, 4) for s in scores]
        rows["int_score"] += [int_score(s) for s in scores]
        rows["n_chars"] += [len(x or "") for x in texts]
        inputs.append({"path": listed["path"], "rows": listed["rows"], "sha256": listed["sha256"]})
    dst = out / "scores" / f"{pack}.parquet"
    dst.parent.mkdir(parents=True, exist_ok=True)
    meta = {"inputs": json.dumps(inputs), "classifier": classifier, "commit": scorer.commit}
    table = pa.table(rows).replace_schema_metadata({k: v.encode() for k, v in meta.items()})
    tmp = dst.with_suffix(".tmp")
    pq.write_table(table, tmp, compression="zstd")
    tmp.replace(dst)
    s, n = rows["score"], len(rows["score"])
    h = histogram(s)
    return {"classifier": classifier, "commit": scorer.commit, "max_length": scorer.max_length, "documents": n,
            "int_score_histogram": h, "quantiles": quantiles(s),
            "share_int_ge_2": round(sum(h[2:]) / n, 4) if n else None,
            "share_int_ge_3": round(sum(h[3:]) / n, 4) if n else None,
            "file": f"scores/{pack}.parquet", "sha256": sha256(dst), "inputs": inputs,
            "seconds": round(time.time() - t0, 1)}


def done_before(dst, inputs, classifier, commit):
    """True when dst exists and names the same inputs, classifier and commit (a resumed run skips it)."""
    if not dst.is_file():
        return False
    import pyarrow.parquet as pq
    m = {k.decode(): v.decode() for k, v in (pq.read_schema(dst).metadata or {}).items()}
    return (m.get("classifier") == classifier and m.get("commit") == commit
            and json.loads(m.get("inputs", "null")) == inputs)


def summary_from_file(dst, pack, classifier, commit, max_length, inputs):
    import pyarrow.parquet as pq
    s = pq.read_table(dst, columns=["score"]).column("score").to_pylist()
    h, n = histogram(s), len(s)
    return {"classifier": classifier, "commit": commit, "max_length": max_length, "documents": n,
            "int_score_histogram": h, "quantiles": quantiles(s),
            "share_int_ge_2": round(sum(h[2:]) / n, 4) if n else None,
            "share_int_ge_3": round(sum(h[3:]) / n, 4) if n else None,
            "file": f"scores/{pack}.parquet", "sha256": sha256(dst), "inputs": inputs, "seconds": 0.0,
            "resumed": True}


def main(argv=None, make_scorer=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--packs", required=True, help="folder with the raw sample-v0 packs (<pack>/... or train/<pack>/)")
    ap.add_argument("--out", default="out/d5_scores", help="output folder inside the repository's out/")
    ap.add_argument("--table", default=str(TABLE), help="quality_classifiers.json")
    ap.add_argument("--manifest", default=str(MANIFEST), help="sample-v0 manifest: every train part, rows and sha256")
    ap.add_argument("--only", nargs="*", default=[], help="only these packs (default: every pack in the table)")
    ap.add_argument("--device", default="auto", help="auto, cpu or cuda")
    ap.add_argument("--batch-size", type=int, default=64)
    a = ap.parse_args(argv)
    out = (REPO / a.out).resolve() if not Path(a.out).is_absolute() else Path(a.out).resolve()
    if (REPO / "out").resolve() not in out.parents:
        raise SystemExit("ERROR: --out must be inside the repository's out/ folder (not committed)")
    table = load_table(a.table)
    packs = [p for p in table["packs"] if not a.only or p in a.only]
    if a.only and set(a.only) - set(table["packs"]):
        raise SystemExit(f"ERROR: --only names packs not in the table: {sorted(set(a.only) - set(table['packs']))}")
    listed = defaultdict(list)
    for part in json.loads(Path(a.manifest).read_text(encoding="utf-8"))["shards"]:
        if part["split"] == "train":
            listed[part["pack_id"]].append(part)
    out.mkdir(parents=True, exist_ok=True)
    make_scorer = make_scorer or (lambda spec: HFScorer(spec, a.device, a.batch_size))

    t0, result, scorers, device, dtype = time.time(), {}, {}, None, None
    for pack in packs:
        name = table["packs"][pack]
        if name is None:
            result[pack] = {"classifier": None, "reason": table["unscored"][pack]}
            print(f"{pack}: not scored ({table['unscored'][pack]})", flush=True)
            continue
        found = train_parts(a.packs, pack, listed[pack])
        inputs = [{"path": l["path"], "rows": l["rows"], "sha256": l["sha256"]} for _, l in found]
        if name not in scorers:
            for other in list(scorers):          # one model in memory at a time
                del scorers[other]
            scorers[name] = make_scorer(table["classifiers"][name])
        sc = scorers[name]
        device, dtype = getattr(sc, "device", device), str(getattr(sc, "dtype", dtype))
        dst = out / "scores" / f"{pack}.parquet"
        if done_before(dst, inputs, name, sc.commit):
            result[pack] = summary_from_file(dst, pack, name, sc.commit, sc.max_length, inputs)
            print(f"{pack}: done before, skipped", flush=True)
            continue
        result[pack] = score_pack(pack, found, sc, name, out)
        r = result[pack]
        print(f"{pack}: {r['documents']:,} docs, int_score {r['int_score_histogram']}, >=3: {r['share_int_ge_3']}, "
              f"{r['seconds']} s", flush=True)

    import pyarrow
    try:
        import torch, transformers
        versions = {"torch": torch.__version__, "transformers": transformers.__version__}
    except ImportError:
        versions = {}
    summary = {
        "task": "D5: document quality scores for Team 1's sample-v0 packs (train parts)",
        "table_sha256": text_sha256(a.table), "manifest_sha256": text_sha256(a.manifest),
        "classifiers": table["classifiers"], "packs": result,
        "documents": sum(r.get("documents", 0) for r in result.values()),
        "device": device, "dtype": dtype, "seconds": round(time.time() - t0, 1),
        "versions": {"python": platform.python_version(), "pyarrow": pyarrow.__version__, **versions},
    }
    (out / "quality_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"{summary['documents']:,} documents scored, {summary['seconds']} s -> {out}")
    return summary


if __name__ == "__main__":
    main()
