"""Real rows of the three Nemotron Specialized datasets (Hugging Face dataset viewer, first rows of one subset each) through the
meta that general_to_part_v1 writes and shard_writer.source_lineage, then verify_shards.lineage_problems under the release profile.
Usage: python3 -I e2e_lineage_real_rows.py <repo>"""
import json, sys, time, urllib.parse, urllib.request
repo = sys.argv[1]
sys.path[:0] = [f"{repo}/teams/01-data-a/shards"]
import pyarrow as pa
import shard_writer as sw
import verify_shards as vs

SUBSETS = {"nvidia/Nemotron-Pretraining-Specialized-v1": "Nemotron-Pretraining-Wiki-Rewrite",
           "nvidia/Nemotron-Pretraining-Specialized-v1.1": "Nemotron-Pretraining-Code-Concepts",
           "nvidia/Nemotron-Pretraining-Specialized-v1.2": "Nemotron-Pretraining-Moral-Scenarios"}
rows = []
for ds, cfg in SUBSETS.items():
    url = (f"https://datasets-server.huggingface.co/first-rows?dataset={urllib.parse.quote(ds)}"
           f"&config={urllib.parse.quote(cfg)}&split=train")
    for i, r in enumerate(json.load(urllib.request.urlopen(url, timeout=60))["rows"][:5]):
        row = r["row"]
        meta = {k: v for k, v in row.items() if k != "text"}            # general_to_part_v1: the row's other top-level columns
        meta.update({"_id": row["uuid"], "_row": i, "_part": f"{cfg}/part_000000.parquet"})
        rows.append((ds, json.dumps(meta), f"{ds} | {cfg}/part_000000.parquet"))

t0 = time.perf_counter()
lin = [sw.source_lineage(m, src, "p.parquet", i) for i, (_, m, src) in enumerate(rows)]
base = {c: [x[c] for x in lin] for c in vs.LINEAGE_COLUMNS if c != "lineage_version"}
table = pa.table(dict(base, lineage_version=[x["lineage_version"] for x in lin]))
ok = vs.lineage_problems(table, required=True)
no_lic = [dict(x, source_attrs=json.dumps({k: v for k, v in json.loads(x["source_attrs"]).items() if k != "license"})) for x in lin]
t_no = pa.table({c: [x[c] for x in no_lic] for c in vs.LINEAGE_COLUMNS})
bad = vs.lineage_problems(t_no, required=True)
ms = (time.perf_counter() - t0) * 1000
print(f"{len(rows)} real rows, families {sorted({x['source_family'] for x in lin})}")
print(f"licences kept in source_attrs: {sorted({json.loads(x['source_attrs'])['license'] for x in lin})}")
print(f"release check with the licence: {ok or 'no problem'}")
print(f"release check with the licence removed: {bad[0] if bad else 'NO PROBLEM (the check would miss it)'}")
print(f"lineage + check of {len(rows)} rows: {ms:.1f} ms")
