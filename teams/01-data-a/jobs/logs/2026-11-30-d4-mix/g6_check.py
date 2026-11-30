"""D4 evidence: Team 6's loader (dataio.mixture, #991) applies a mix at read time, over shards it never writes.
Exit code 0 only when every acceptance check passes; 1 otherwise (the failed checks are named); 2 for bad arguments.

  cd <checkout of #991>/teams/06-performance
  PYTHONPATH=$PWD python -I <this file> --shards <shard dir> --leak-summary <leak_summary.json> --batches 15 \
      --weights <weights_a.yaml> <weights_b.yaml> --work <scratch dir> --out <dir for header_<name>.json> > g6_check.json

Each loader config is built by Team 6's own CLI (`python -m dataio.mixture summary`, the shard folder as its root; the
rest from its stage1_placeholder.yaml: 32 rows x 4,096 tokens, seed 1234, caps 3 passes per source and 4 epochs,
verify full). Acceptance checks:
  B4             the leak summary passed with 0 leaking pairs at every level; its train and validation shard-list hashes
                 are those of the folder's train and validation manifests (shards/leak_check.py's shard_list_sha256);
                 its sha256 is recorded
  per mix        the loader's `manifest` is that train hash; it reads every train shard and no validation shard, and
                 leaves nothing out (no notes); over N batches each lane's share of the real tokens is within LANE_TOL
                 of its weight, and Indic is within INDIC_TOL of its share in every batch (Team 6's own proofs bound);
                 a run of 100,000 batches is refused at start by the caps; Team 6's `same` check passes (two processes,
                 random access, 2 and 4 ranks, resume); config_sha256 is the same for a copy of the weights file with
                 other bytes in another folder (it does not depend on paths or the file's bytes)
  across mixes   the first mix's saved state is refused by the second mix's loader
  shards         every file in the shard folder is byte-identical before and after
The loader's header for each mix (its record of the mix) goes to <out>/header_<name>.json without `runtime` (local
paths only; it does not change batches).
"""
import sys
sys.dont_write_bytecode = True

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

sys.path.insert(0, str(Path.cwd()))  # teams/06-performance (python -I leaves out PYTHONPATH)
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "shards"))
import yaml  # noqa: E402
from dataio.mixture import MixtureLoader  # noqa: E402
from leak_check import shard_list_sha256  # noqa: E402

LANE_TOL = 0.005    # this evidence's bound on a lane's share over the run (absolute)
INDIC_TOL = 0.0025  # 0.25 points of the batch: the bound Team 6's `proofs` checks for an always-on entry
CAP_BATCHES = 100_000


def files_sha256(folder):
    h = hashlib.sha256()
    for p in sorted(Path(folder).iterdir()):
        if p.is_file():
            h.update(f"{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.name}\n".encode())
    return h.hexdigest()


def build(shards, weights, work):
    """Team 6's CLI writes <work>/config.yaml for these shards and weights."""
    subprocess.run([sys.executable, "-m", "dataio.mixture", "summary", "--data", shards, "--weights",
                    str(Path(weights).resolve()), "--work", str(work)], check=True, capture_output=True)
    return work / "config.yaml"


def refused(make):
    try:
        make()
        return False, "accepted"
    except ValueError as e:
        return True, f"refused: {str(e).splitlines()[0][:240]}"


ap = argparse.ArgumentParser()
ap.add_argument("--shards", required=True)
ap.add_argument("--leak-summary", required=True)
ap.add_argument("--weights", nargs="+", required=True)
ap.add_argument("--batches", type=int, default=15)
ap.add_argument("--work", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
work_root, out_dir = Path(a.work), Path(a.out)
before = files_sha256(a.shards)

manifests = {}
for p in sorted(Path(a.shards).glob("*-*-[0-9][0-9][0-9][0-9][0-9][0-9].json")):
    m = json.loads(p.read_text(encoding="utf-8"))
    manifests[m["shard_id"]] = m
folder = {s: shard_list_sha256({k: m for k, m in manifests.items() if m["split"] == s}) for s in ("train", "validation")}
raw = Path(a.leak_summary).read_bytes()
leak = json.loads(raw)
by_level = leak.get("leaks", {}).get("by_level", {})
b4 = {"leak_summary_sha256": hashlib.sha256(raw).hexdigest(),
      "train_shard_list_sha256": folder["train"], "validation_shard_list_sha256": folder["validation"],
      "checks": {"leak_check_passed": leak.get("passed") is True,
                 "zero_leaking_pairs": leak.get("leaks", {}).get("pairs") == 0
                 and bool(by_level) and all(v.get("pairs") == 0 for v in by_level.values()),
                 "train_hash_is_the_folder's": leak["sets"]["train"]["shard_list_sha256"] == folder["train"],
                 "validation_hash_is_the_folder's":
                     leak["sets"]["validation"]["shard_list_sha256"] == folder["validation"]}}

out, states = {"b4": b4}, []
for wpath in map(Path, a.weights):
    name = wpath.stem.replace("weights_", "")
    config = build(a.shards, wpath, work_root / name)
    loader = MixtureLoader(str(config))
    header = {k: v for k, v in loader.header().items() if k != "runtime"}
    (out_dir / f"header_{name}.json").write_text(json.dumps(header, indent=1, sort_keys=True) + "\n")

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
    lanes = {lane: {"weight": round(want[lane], 6), "realized": round(got.get(lane, 0) / real, 5)} for lane in sorted(want)}
    lane_gap = max(abs(got.get(lane, 0) / real - want[lane]) for lane in want)
    indic_gap = max(abs(x - fixed["indic"]) for x in indic)

    cfg = yaml.safe_load(config.read_text())
    cfg["total_batches"] = CAP_BATCHES
    too_long = work_root / name / f"config_{CAP_BATCHES}_batches.yaml"
    too_long.write_text(yaml.safe_dump(cfg, sort_keys=False))
    caps_refused, caps = refused(lambda: MixtureLoader(str(too_long)))

    same = subprocess.run([sys.executable, "-m", "dataio.mixture", "same", "--data", a.shards, "--weights",
                           str(wpath.resolve()), "--batches", str(a.batches), "--work", str(work_root / f"{name}_same")],
                          capture_output=True, text=True)
    same_lines = [x for x in same.stdout.splitlines() if x.startswith(("PASS", "FAIL"))]

    copy = work_root / f"{name}_copy" / "weights" / f"{name}_copy.yaml"
    copy.parent.mkdir(parents=True, exist_ok=True)
    copy.write_bytes(b"# the same weights, other bytes, another folder\n" + wpath.read_bytes())
    copy_sha = MixtureLoader(str(build(a.shards, copy, work_root / f"{name}_copy"))).config_sha256

    out[name] = {
        "weights_file": header["weights_file"], "manifest": loader.manifest, "config_sha256": loader.config_sha256,
        "shape": header["stages"], "batches": a.batches, "real_tokens": real, "lanes": lanes,
        "indic_share_per_batch": {"min": round(min(indic), 5), "max": round(max(indic), 5)},
        "total_batches_100000": caps, "same": same_lines,
        "copy_of_weights_file": {"sha256": hashlib.sha256(copy.read_bytes()).hexdigest(), "config_sha256": copy_sha},
        "checks": {"manifest_is_the_train_hash": loader.manifest == folder["train"],
                   "every_train_shard_read": read == sorted(k for k, m in manifests.items() if m["split"] == "train"),
                   "no_validation_shard_read": not any(manifests[s]["split"] == "validation" for s in read),
                   "nothing_left_out": not loader.notes,
                   f"lanes_within_{LANE_TOL}": lane_gap <= LANE_TOL,
                   f"indic_within_{INDIC_TOL}_in_every_batch": indic_gap <= INDIC_TOL,
                   "past_the_caps_refused": caps_refused,
                   "deterministic_same": same.returncode == 0 and len(same_lines) >= 4
                   and all(x.startswith("PASS") for x in same_lines),
                   "config_sha256_without_paths_or_file_bytes": copy_sha == loader.config_sha256}}
    states.append((name, config, loader.state_dict()))

if len(states) > 1:
    (first, _, state), (second, config, _) = states[0], states[1]
    ok, verdict = refused(lambda: MixtureLoader(str(config)).load_state_dict(state))
    out["resume"] = {"state_of": first, "loaded_by": second, "result": verdict,
                     "checks": {"resume_on_another_mix_refused": ok}}
after = files_sha256(a.shards)
out["shards"] = {"files_sha256_before": before, "files_sha256_after": after,
                 "checks": {"shards_byte_identical": before == after}}

failed = [f"{part}.{c}" for part, v in out.items() for c, ok in v.get("checks", {}).items() if not ok]
out["passed"], out["failed"] = not failed, failed
print(json.dumps(out, indent=1))
sys.exit(1 if failed else 0)
