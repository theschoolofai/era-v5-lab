"""End to end on synthetic rows shaped like the converter evidence (pack_converters_v1.json): Team 02's general_to_part_v1 turns a
starcoderdata file and a commitpackft file into parts, a streamed part is laid out as a stream_v1 worker leaves it (the provenance
tests' stream_part), and the real run_shards.py writes and verifies the shards with --require-lineage. Prints, per run, the exit
code, the documents written and how many of them carry the repository and the file in source_attrs, the commit sha (commitpackft)
and the parent repository.

    python3 -I -B teams/01-data-a/jobs/logs/2026-12-16-starcoder-lineage/e2e_starcoder_lineage.py [--docs 20000]

Run from the repository root; it reads the code of the checkout it runs in, so the same command shows main's behaviour and this
branch's. Everything is written to a temporary folder that is removed at the end.
"""
import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path.cwd()
sys.path.insert(0, str(ROOT / "teams/01-data-a/shards/tests"))
sys.path.insert(0, str(ROOT / "teams/02-data-b/pipeline"))
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import general_to_part_v1 as gp  # noqa: E402
import test_streaming_provenance as tsp  # noqa: E402  (the tests' stream_part and run_shards wiring)

TABLE = {"packs": {"code-go": {"language": "go", "script": "Latn", "domain": "code", "lane": "code"},
                   "cadj-commits": {"language": "code", "script": "Latn", "domain": "code", "lane": "code-adjacent"}}}


def dictionary(folder, texts):
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(texts, trainers.BpeTrainer(vocab_size=400, special_tokens=["<|endoftext|>"],
                                                       initial_alphabet=pre_tokenizers.ByteLevel.alphabet()))
    path = folder / "tokenizer.json"
    tok.save(str(path))
    return path


def run_folder(folder):
    run = folder / "run"
    (run / "cfg").mkdir(parents=True)
    (run / "cfg/clean.json").write_text(json.dumps({"clean": "teams/01-data-a/spec_v1_3/clean.py", "clean_sha256": tsp.CLEAN_SHA,
                                                    "minhash": True}), encoding="utf-8")
    (run / "pipeline_manifest.json").write_text(json.dumps({"tool": "run_pipeline.py", "run_id": "stream-run", "git_commit": None,
                                                            "stages": [{"stage": "clean"}], "checks": []}), encoding="utf-8")
    return run / "cfg/clean.json"


def one_run(folder, name, pack, docs, tok, table):
    cfg = run_folder(folder / name)
    work = folder / name / "work"
    tsp.stream_part(work, cfg, "train", f"{pack}/part-00000.parquet", docs)
    out = folder / name / "shards"
    t0 = time.perf_counter()
    rc = tsp.shards(work, cfg, table, out, tok, "--require-lineage")
    seconds = time.perf_counter() - t0
    side = [r for f in sorted(out.glob("*.docs.parquet")) for r in pq.read_table(f, columns=["source_attrs"]).to_pylist()]
    attrs = [json.loads(r["source_attrs"]) if r["source_attrs"] else {} for r in side]
    return rc, seconds, len(side), attrs


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--docs", type=int, default=20000, help="starcoderdata rows (default 20000); commitpackft gets a tenth")
    n = ap.parse_args().docs
    star = [{"max_stars_repo_path": f"pkg{i % 97}/m{i}.go", "max_stars_repo_name": f"org{i % 50}/repo{i % 50}", "max_stars_count": i % 13,
             "id": f"sc{i:07d}", "content": f"package m{i % 97}\n\n// F{i} returns {i}.\nfunc F{i}() int {{ return {i} }}\n"} for i in range(n)]
    commits = [{"commit": f"{i:040x}", "old_file": f"lib/x{i}.py", "new_file": f"lib/y{i}.py", "old_contents": f"x = {i}\n",
                "new_contents": f"x = {i + 1}\n", "subject": f"Bump x to {i + 1}", "message": f"Bump x to {i + 1}\n", "lang": "Python",
                "license": "mit", "repos": (f"acme/tool{i % 7},fork{i % 3}/tool{i % 7}" if i % 5 == 0 else
                                            ",".join([f"acme/tool{i % 7}"] * 3) if i % 5 == 1 else f"acme/tool{i % 7}")}
               for i in range(max(1, n // 10))]   # a fifth in two repositories, a fifth naming one repository three times
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        table = folder / "pack_table.json"
        table.write_text(json.dumps(TABLE), encoding="utf-8")
        tok = dictionary(folder, [r["content"] for r in star[:2000]] + ["x = 1\n", "Bump x\n"])
        cases = []
        for name, rows_ in (("starcoderdata", star), ("starcoderdata without max_stars_repo_path",
                                                      [{k: v for k, v in r.items() if k != "max_stars_repo_path"} for r in star])):
            raw, conv = folder / name / "raw", folder / name / "conv"
            raw.mkdir(parents=True)
            pq.write_table(pa.Table.from_pylist(rows_), raw / "train-00000-of-00024.parquet")
            t0 = time.perf_counter()
            gp.convert("code-go--go__train-00000-of-00024.parquet", "bigcode/starcoderdata", raw, conv, split="train",
                       text_column="content", id_column="id", lang_label="code", revision="r" * 40)
            convert_s = time.perf_counter() - t0
            docs = [d for f in sorted((conv / "train/code-go").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]
            cases.append((name, "code-go", docs, convert_s))
        raw, conv = folder / "commitpackft/raw", folder / "commitpackft/conv"
        raw.mkdir(parents=True)
        (raw / "data.jsonl").write_text("".join(json.dumps(r) + "\n" for r in commits), encoding="utf-8")
        t0 = time.perf_counter()
        gp.convert("cadj-commits--data__python__data.jsonl", "bigcode/commitpackft", raw, conv, split="train", text_column="@commit",
                   id_column="commit", lang_label="code", meta_drop=("old_contents", "new_contents"), max_text_bytes=65536, revision="r" * 40)
        convert_s = time.perf_counter() - t0
        docs = [d for f in sorted((conv / "train/cadj-commits").glob("*.parquet")) for d in pq.read_table(f).to_pylist()]
        cases.append(("commitpackft", "cadj-commits", docs, convert_s))
        for name, pack, docs, convert_s in cases:
            rc, shard_s, written, attrs = one_run(folder, name.replace(" ", "_"), pack, docs, tok, table)
            has = lambda *keys: sum(all(k in a for k in keys) for a in attrs)  # noqa: E731
            print(f"{name}: {len(docs)} docs converted in {convert_s:.2f} s; run_shards.py --require-lineage exit {rc} in {shard_s:.2f} s; "
                  f"{written} docs in the sidecars")
            if pack == "code-go":
                print(f"  with max_stars_repo_name and max_stars_repo_path: {has('max_stars_repo_name', 'max_stars_repo_path')}; "
                      f"with source_parent: {has('source_parent')}; with no source_attrs: {sum(not a for a in attrs)}")
            else:
                one = sum(len(set(r["repos"].split(","))) == 1 for r in commits)
                print(f"  with repos, old_file, new_file, license, lang and commit: {has('repos', 'old_file', 'new_file', 'license', 'lang', 'commit')}; "
                      f"with source_parent: {has('source_parent')} (in one repository: {one}); "
                      f"with no source_attrs: {sum(not a for a in attrs)}")


if __name__ == "__main__":
    main()
