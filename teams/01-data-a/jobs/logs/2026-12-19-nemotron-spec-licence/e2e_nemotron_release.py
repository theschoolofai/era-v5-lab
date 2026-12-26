"""End to end on real rows of the three Nemotron Specialized sources: the first rows of one subset of each (Hugging Face dataset
viewer) are written as a source Parquet file with the source's columns (text, license, metadata, uuid); Team 02's
general_to_part_v1 turns it into a part with the pack's converter arguments (pack_converters_v1.json); the part is laid out as a
stream_v1 worker leaves it (the provenance tests' stream_part); and the real run_shards.py writes and verifies the shards with
--require-lineage, the release profile of these packs' stages files. Each pack runs twice: as the source is, and with the licence
column removed. Prints, per run, the exit code, the documents written and how many carry their licence in source_attrs.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-19-nemotron-spec-licence/e2e_nemotron_release.py

Run from the repository root; it reads the code of the checkout it runs in, so the same command shows the behaviour without and
with the three REQUIRED_ATTRS rows. Everything is written to a temporary folder that is removed at the end.
"""
import json
import sys
import tempfile
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "teams/01-data-a/shards/tests"))
sys.path.insert(0, str(ROOT / "teams/02-data-b/pipeline"))
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import general_to_part_v1 as gp  # noqa: E402
import test_streaming_provenance as tsp  # noqa: E402  (the tests' stream_part and run_shards wiring)

PACKS = {"stem-nemotron-spec-v1": "Nemotron-Pretraining-Wiki-Rewrite",
         "code-nemotron-spec-v1-1": "Nemotron-Pretraining-Code-Concepts",
         "en-nemotron-spec-v1-2": "Nemotron-Pretraining-Moral-Scenarios"}
CONV = json.loads((ROOT / "teams/02-data-b/pipeline/pack_converters_v1.json").read_text(encoding="utf-8"))["packs"]
PACK_TABLE = json.loads((ROOT / "teams/01-data-a/shards/pack_table.json").read_text(encoding="utf-8"))
PT = PACK_TABLE.get("packs", PACK_TABLE)


def real_rows(hub_id, config):
    url = (f"https://datasets-server.huggingface.co/first-rows?dataset={urllib.parse.quote(hub_id)}"
           f"&config={urllib.parse.quote(config)}&split=train")
    return [r["row"] for r in json.load(urllib.request.urlopen(url, timeout=60))["rows"]]


def run_folder(folder):
    run = folder / "run"
    (run / "cfg").mkdir(parents=True)
    (run / "cfg/clean.json").write_text(json.dumps({"clean": "teams/01-data-a/spec_v1_3/clean.py", "clean_sha256": tsp.CLEAN_SHA,
                                                    "minhash": True}), encoding="utf-8")
    (run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "stream-run", "git_commit": None,
                                                            "stages": [{"stage": "clean"}], "checks": []}), encoding="utf-8")
    return run / "cfg/clean.json"


def tokenizer(folder, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    path = folder / "tokenizer.json"
    tok.save(str(path))
    return path


def main():
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sources = {pack: real_rows(CONV[pack]["args"]["hub_id"], cfg) for pack, cfg in PACKS.items()}
        table = folder / "pack_table.json"
        table.write_text(json.dumps({"packs": {p: {k: PT[p][k] for k in ("language", "script", "domain", "lane") if k in PT[p]}
                                               for p in PACKS}}), encoding="utf-8")
        tok = tokenizer(folder, [r["text"] for rows in sources.values() for r in rows])
        for pack, rows in sources.items():
            args = CONV[pack]["args"]
            for case, rows_ in (("as the source is", rows), ("licence column removed", [{k: v for k, v in r.items() if k != "license"}
                                                                                          for r in rows])):
                name = f"{pack}_{'with' if rows_ is rows else 'without'}"
                raw, conv = folder / name / "raw", folder / name / "conv"
                raw.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist(rows_), raw / "part_000000.parquet")
                gp.convert(f"{pack}--{PACKS[pack]}__part_000000.parquet", args["hub_id"], raw, conv, split="train",
                           text_column=args["text_column"], id_column=args["id_column"], lang_label=args["lang_label"], revision="r" * 40)
                docs = [d for f in sorted((conv / f"train/{pack}").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]
                cfg = run_folder(folder / name)
                work, out = folder / name / "work", folder / name / "shards"
                tsp.stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", docs)
                t0 = time.perf_counter()
                rc = tsp.shards(work, cfg, table, out, tok, "--require-lineage")
                seconds = time.perf_counter() - t0
                side = [r for f in sorted(out.glob("*.docs.parquet")) for r in pq.read_table(f, columns=["source_attrs"]).to_pylist()]
                lic = sum("license" in json.loads(r["source_attrs"] or "{}") for r in side)
                print(f"{pack} ({PACKS[pack]}), {case}: {len(docs)} docs; run_shards.py --require-lineage exit {rc} in {seconds:.2f} s; "
                      f"{len(side)} docs in the sidecars, {lic} with license in source_attrs")


if __name__ == "__main__":
    main()
