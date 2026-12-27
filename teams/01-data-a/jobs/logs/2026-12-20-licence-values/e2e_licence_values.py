"""End to end: a required licence that is null, empty, only white space or only a zero-width space, on real rows of the four release
sources that require a licence (REQUIRED_ATTRS: the three Nemotron Specialized sources and commitpackft).

- Nemotron Specialized: the first rows of one subset of each source (Hugging Face dataset viewer) are written as a source Parquet
  file; Team 02's general_to_part_v1 turns it into a part with the pack's converter arguments (pack_converters_v1.json).
  Each part is laid out as a stream_v1 worker leaves it (the provenance tests' stream_part), and the real run_shards.py writes and
  verifies the shards with --require-lineage, the release profile of these packs' stages files.
- commitpackft: a part of the cadj-commits pack as an earlier converter wrote it (meta and source columns), given as an argument.
  Its text is built from each commit's file contents, which the part does not keep, so it cannot be converted again: its real meta
  goes through shard_writer.source_lineage and the release check's lineage step (verify_shards.lineage_problems, required). The
  part predates the converter's row field, so each row's index is given as its row.

Each pack runs nine times: as the source is, and with every row's licence set to null, to "", to "   ", or to one character that is
not text: a zero-width space, NUL, the Arabic letter mark, a combining grapheme joiner, a Hangul filler.
Prints, per run, the exit code (Nemotron) or what the check reports (commitpackft).

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-20-licence-values/e2e_licence_values.py CADJ_COMMITS_PART.parquet

Run from the repository root; it reads the code of the checkout it runs in, so the same command shows the behaviour before and
after the licence value check. Everything is written to a temporary folder that is removed at the end.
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
import shard_writer as sw  # noqa: E402
import verify_shards as vs  # noqa: E402

NEMOTRON = {"stem-nemotron-spec-v1": "Nemotron-Pretraining-Wiki-Rewrite",
            "code-nemotron-spec-v1-1": "Nemotron-Pretraining-Code-Concepts",
            "en-nemotron-spec-v1-2": "Nemotron-Pretraining-Moral-Scenarios"}
CASES = {"as the source is": "keep", "licence null": None, 'licence ""': "", 'licence "   "': "   ",
         "licence U+200B (zero-width space)": "\u200b", "licence U+0000 (NUL)": "\u0000",
         "licence U+061C (Arabic letter mark)": "\u061c", "licence U+034F (combining grapheme joiner)": "\u034f",
         "licence U+3164 (Hangul filler)": "\u3164"}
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


def with_licence(meta, value):
    m = json.loads(meta)
    m["license"] = value
    return json.dumps(m)


def one_run(folder, name, pack, docs, tok, table):
    cfg = run_folder(folder / name)
    work, out = folder / name / "work", folder / name / "shards"
    tsp.stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", docs)
    t0 = time.perf_counter()
    rc = tsp.shards(work, cfg, table, out, tok, "--require-lineage")
    return rc, time.perf_counter() - t0, sum(pq.read_metadata(f).num_rows for f in out.glob("*.docs.parquet"))


def main():
    commits = pq.read_table(sys.argv[1]).to_pylist()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        sources = {pack: real_rows(CONV[pack]["args"]["hub_id"], cfg) for pack, cfg in NEMOTRON.items()}
        packs = list(NEMOTRON)
        table = folder / "pack_table.json"
        table.write_text(json.dumps({"packs": {p: {k: PT[p][k] for k in ("language", "script", "domain", "lane") if k in PT[p]}
                                               for p in packs}}), encoding="utf-8")
        tok = tokenizer(folder, [r["text"] for rows in sources.values() for r in rows])
        for pack, rows in sources.items():
            args = CONV[pack]["args"]
            for case, value in CASES.items():
                rows_ = rows if value == "keep" else [dict(r, license=value) for r in rows]
                name = f"{pack}_{list(CASES).index(case)}"
                raw, conv = folder / name / "raw", folder / name / "conv"
                raw.mkdir(parents=True)
                pq.write_table(pa.Table.from_pylist(rows_), raw / "part_000000.parquet")
                gp.convert(f"{pack}--{NEMOTRON[pack]}__part_000000.parquet", args["hub_id"], raw, conv, split="train",
                           text_column=args["text_column"], id_column=args["id_column"], lang_label=args["lang_label"], revision="r" * 40)
                docs = [d for f in sorted((conv / f"train/{pack}").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]
                rc, seconds, written = one_run(folder, name, pack, docs, tok, table)
                print(f"{pack} ({NEMOTRON[pack]}), {case}: {len(docs)} docs; run_shards.py --require-lineage exit {rc} in {seconds:.2f} s; "
                      f"{written} docs in the sidecars")
    licences = sorted({json.loads(d["meta"]).get("license") for d in commits}, key=str)
    print(f"cadj-commits (bigcode/commitpackft): {len(commits)} real rows, {len(licences)} distinct licences: {licences}")
    for case, value in CASES.items():
        t0 = time.perf_counter()
        lin = []
        for i, d in enumerate(commits):
            m = json.loads(d["meta"] if value == "keep" else with_licence(d["meta"], value))
            m["_row"] = i
            lin.append(sw.source_lineage(json.dumps(m), d["source"], "p.parquet", i))
        problems = vs.lineage_problems(pa.table({c: [x[c] for x in lin] for c in vs.LINEAGE_COLUMNS}), required=True)
        print(f"cadj-commits (bigcode/commitpackft), {case}: lineage check "
              f"{'no problem' if not problems else 'refused, first report: ' + problems[0][:110]} ({(time.perf_counter() - t0) * 1000:.0f} ms)")


if __name__ == "__main__":
    main()
