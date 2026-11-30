"""D4 evidence: Team 6's loader (dataio.mixture, #991) applies a mix at read time, over shards it never writes.

  cd <checkout of #991>/teams/06-performance
  PYTHONPATH=$PWD python -I <this file> --shards <shard dir> --leak-summary <leak_summary.json> --batches 20 \
      --weights <weights_a.yaml> <weights_b.yaml> ... --work <scratch dir> --out <dir for header_<name>.json>

For each weights file: the loader's config is built by its own CLI (`python -m dataio.mixture summary`, seq_len 2,048 x
32 rows, the shard folder as its root), and in this process:
  header    the loader's record of the mix (shard-list hash, config_sha256, per-pack weights and supply, sources,
            caps), written to header_<name>.json without `runtime` (local paths only; it does not change batches)
  shards    the shard ids the loader reads, against the train and validation shards in the folder's manifests
  manifest  the loader state's manifest, against the leak summary's train shard-list hash (B4)
  shares    each lane's share of the real tokens of N global batches, against the weights file; Indic's share in each
  caps      the same config with total_batches 100,000: refused at start, naming the per-source cap
then the first weights file's saved state loaded by the second's loader (the same shards, other weights).
Prints one JSON object. Reads the shards only.
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # teams/06-performance (python -I leaves out PYTHONPATH)
import yaml  # noqa: E402
from dataio.mixture import MixtureLoader  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True)
ap.add_argument("--leak-summary", required=True)
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--batches", type=int, default=20)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()

splits = {}
for p in sorted(Path(a.shards).glob("*-*-[0-9][0-9][0-9][0-9][0-9][0-9].json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    splits[m["shard_id"]] = m["split"]
leak_train = json.loads(Path(a.leak_summary).read_text())["sets"]["train"]["shard_list_sha256"]

out, states = {}, []
for wpath in map(Path, a.weights):
    name = wpath.stem.replace("weights_", "")
    work = Path(a.work) / name
    subprocess.run([sys.executable, "-m", "dataio.mixture", "summary", "--data", a.shards, "--weights",
                    str(wpath.resolve()), "--seq-len", "2048", "--rows", "32", "--work", str(work)],
                   check=True, capture_output=True)
    config = work / "config.yaml"
    loader = MixtureLoader(str(config))
    header = {k: v for k, v in loader.header().items() if k != "runtime"}
    Path(a.out, f"header_{name}.json").write_text(json.dumps(header, indent=1, sort_keys=True) + "\n")

    read = sorted(s.shard_id for t in loader.tables.values() for s in t.shards)
    w = yaml.safe_load(wpath.read_text())
    fixed = {e["select"]["lane"]: float(e["share"]) for e in w.get("always_on") or []}
    rest = 1 - sum(fixed.values())
    want = {**{lane: rest * x / sum(w["lanes"].values()) for lane, x in w["lanes"].items()}, **fixed}
    got, real, indic = {}, 0, []
    for b in range(a.batches):
        loader.next()
        c = loader.composition(b)
        for lane, n in c["by_lane"].items():
            got[lane] = got.get(lane, 0) + n
        real += c["tokens"]
        indic.append(c["always_on"]["indic"]["share"])

    cfg = yaml.safe_load(config.read_text())
    cfg["total_batches"] = 100_000
    too_long = work / "config_100000_batches.yaml"
    too_long.write_text(yaml.safe_dump(cfg, sort_keys=False))
    try:
        MixtureLoader(str(too_long))
        caps = "accepted"
    except ValueError as e:
        caps = f"refused: {str(e).splitlines()[0][:240]}"

    out[name] = {
        "weights_file": header["weights_file"], "manifest": loader.manifest, "config_sha256": loader.config_sha256,
        "manifest_is_the_leak_check_train_hash": loader.manifest == leak_train,
        "shards_read": len(read), "train_shards_in_folder": sum(v == "train" for v in splits.values()),
        "validation_shards_read": sum(splits.get(s) == "validation" for s in read),
        "all_train_shards_read": read == sorted(s for s, v in splits.items() if v == "train"),
        "notes": list(loader.notes), "batches": a.batches, "real_tokens": real,
        "lanes": {lane: {"weight": round(want[lane], 6), "realized": round(got.get(lane, 0) / real, 5)}
                  for lane in sorted(want)},
        "indic_share_per_batch": {"min": round(min(indic), 5), "max": round(max(indic), 5)},
        "total_batches_100000": caps}
    states.append((name, config, loader.state_dict()))

if len(states) > 1:
    (first, _, state), (second, config, _) = states[0], states[1]
    try:
        MixtureLoader(str(config)).load_state_dict(state)
        verdict = "accepted"
    except ValueError as e:
        verdict = f"refused: {str(e).splitlines()[0][:240]}"
    out["resume"] = {"state_of": first, "loaded_by": second, "result": verdict}
print(json.dumps(out, indent=1))
