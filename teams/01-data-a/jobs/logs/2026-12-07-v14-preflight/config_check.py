"""Pre-run check of the clean stage's configuration for cleaner v1.4 (T01 preflight, after the v1.4 pin move). IDs, hashes and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-07-v14-preflight/config_check.py

The successor of jobs/logs/2026-12-05-r6-preflight/config_check.py (cleaner v1.3), which is kept as it was. Checks, from the repository root:
1. pipeline/clean.json names spec_v1_4/clean.py, and its clean_sha256 is the sha256 of that file. Both equal FROZEN_V14_CLEANER_SHA256
   below, the pin of #1558 (TSAI, 7 Dec 2026). A cleaner changed together with its pin fails here.
2. G2 agrees: cleaner_sha256 in teams/02-data-b/pipeline/pins_v1.json, and the v1.4 run of record (#1561): its cfg/clean.json
   (clean and clean_sha256) and the cleaner_sha256 of its pipeline_manifest.json.
3. clean.py says CLEANER_VERSION = "1.4"; spec_v1_3/clean.py is unchanged (5136c82d, the pin of the corpus-v1 v1.3 run of record).
4. The run configs read pipeline/clean.json: prepare_run.py and pipeline/pipeline.json; the run of record's manifest does too.
5. clean.json has unsupported_policy "refuse" and minhash true. The run of record's cfg/clean.json has every setting of clean.json
   with the same value (it adds the run's own paths), apart from the authorized differences in RECORD_AUTHORIZED: minhash false
   (#1582, TSAI 7 Dec 2026: no signatures and no global dedup drop list for the v1.4 run of record). Any other difference fails.
6. clean_job.load_clean() accepts the pinned file and refuses a wrong pin. The cleaner's table has the 76 packs of the shards pack
   table (shards/pack_table.json), no more and no fewer; it holds every pack of approved_inputs.json (the 38 sample packs).
   refuse_unknown_packs() passes them and refuses an unregistered pack; clean() raises UnknownPackError on it.
Exit 0 when every check holds, 1 otherwise.
"""
import hashlib
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[5]
A = REPO / "teams/01-data-a"
sys.path.insert(0, str(A / "pipeline"))
import clean_job  # noqa: E402

# cleaner v1.4 as pinned by #1558 (merge 9488e098) in pipeline/clean.json and teams/02-data-b/pipeline/pins_v1.json
FROZEN_V14_CLEANER_SHA256 = "5589d8f43a147443217f4fc0eb866cbafa01f2ca23fe3fd38747c7ec13fd68d9"
# cleaner v1.3, the pin of the corpus-v1 v1.3 run of record (jobs/2026-12-04-corpus-v1-stream-v13); must not change
FROZEN_V13_CLEANER_SHA256 = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"
V14 = "teams/01-data-a/spec_v1_4/clean.py"
RECORD = A / "jobs/2026-12-07-corpus-v1-stream-v14/run_of_record"
# settings the run of record may set differently from pipeline/clean.json, each with the value it must have and the PR that authorized it
RECORD_AUTHORIZED = {"minhash": (False, "#1582")}

results = []


def check(name, ok, detail=""):
    results.append(bool(ok))
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


settings = read(A / "pipeline/clean.json")
cleaner = REPO / settings["clean"]
digest = sha(cleaner)
pin = settings["clean_sha256"]
print(f"clean.json: clean = {settings['clean']}, clean_sha256 = {pin}")
print(f"sha256({settings['clean']}) = {digest}")

# 1. the pin
check("clean.json names spec_v1_4/clean.py", settings["clean"] == V14)
check("clean.json pin equals the file's sha256", digest == pin)
check("the pin and the file's sha256 are cleaner v1.4 as pinned by #1558 (FROZEN_V14_CLEANER_SHA256)",
      pin == FROZEN_V14_CLEANER_SHA256 and digest == FROZEN_V14_CLEANER_SHA256, FROZEN_V14_CLEANER_SHA256[:8])

# 2. G2 and the run of record agree
g2 = read(REPO / "teams/02-data-b/pipeline/pins_v1.json")["pins"]["cleaner_sha256"]
check("pins_v1.json cleaner_sha256 equals the pin (G2)", g2 == FROZEN_V14_CLEANER_SHA256, g2[:8])
record_cfg = read(RECORD / "cfg/clean.json")
check("run of record cfg/clean.json names the same file and pin (#1561)",
      record_cfg["clean"] == V14 and record_cfg["clean_sha256"] == FROZEN_V14_CLEANER_SHA256, record_cfg["clean_sha256"][:8])
manifest = read(RECORD / "pipeline_manifest.json")
check("run of record pipeline_manifest.json cleaner_sha256 equals the pin", manifest["cleaner_sha256"] == FROZEN_V14_CLEANER_SHA256,
      manifest["cleaner_sha256"][:8])

# 3. versions
check('clean.py says CLEANER_VERSION = "1.4"', 'CLEANER_VERSION = "1.4"' in cleaner.read_text(encoding="utf-8"))
check("spec_v1_3/clean.py is unchanged (v1.3 run of record's pin)", sha(A / "spec_v1_3/clean.py") == FROZEN_V13_CLEANER_SHA256,
      FROZEN_V13_CLEANER_SHA256[:8])

# 4. the run configs read pipeline/clean.json
check("prepare_run.py takes the clean settings from pipeline/clean.json",
      '"settings": "teams/01-data-a/pipeline/clean.json"' in (A / "pipeline/prepare_run.py").read_text(encoding="utf-8"))
check("pipeline.json takes the clean settings from pipeline/clean.json",
      read(A / "pipeline/pipeline.json")["stages"]["clean"]["settings"] == "teams/01-data-a/pipeline/clean.json")
check("the run of record's manifest takes the clean settings from pipeline/clean.json",
      manifest["config"]["stages"]["clean"]["settings"] == "teams/01-data-a/pipeline/clean.json")

# 5. settings
check('unsupported_policy is "refuse"', settings.get("unsupported_policy") == "refuse")
check("minhash is true", settings.get("minhash") is True)
# the run of record's config adds the run's own paths (input_root, manifest, output_root, ...); every setting of clean.json must be
# equal, apart from the authorized differences of RECORD_AUTHORIZED
rest = {k: v for k, v in settings.items() if k not in ("clean", "clean_sha256") and not k.startswith("_")}
differ = sorted(k for k in rest if k not in RECORD_AUTHORIZED and record_cfg.get(k) != rest[k])
check("the run of record's cfg/clean.json has clean.json's settings apart from the cleaner and the authorized ones", not differ,
      ", ".join(differ) if differ else ", ".join(sorted(k for k in rest if k not in RECORD_AUTHORIZED)))
for key, (value, source) in RECORD_AUTHORIZED.items():
    check(f"the run of record's {key} is {json.dumps(value)}, as authorized by {source}",
          key in record_cfg and record_cfg[key] is value, f"{key} = {json.dumps(record_cfg.get(key))}")

# 6. the loader and the pack table
clean_job.load_clean(cleaner, pin)
check("load_clean accepts the pinned cleaner", True)
try:
    clean_job.load_clean(cleaner, "0" * 64)
    check("load_clean refuses a wrong pin", False)
except clean_job.JobError:
    check("load_clean refuses a wrong pin", True)
try:
    clean_job.load_clean(cleaner, FROZEN_V13_CLEANER_SHA256)
    check("load_clean refuses the v1.3 pin on the v1.4 file", False)
except clean_job.JobError:
    check("load_clean refuses the v1.3 pin on the v1.4 file", True)

packs = set(clean_job.clean._FAMILY)
shard_packs = set(read(A / "shards/pack_table.json")["packs"])
check("the cleaner's table has the 76 packs of shards/pack_table.json", packs == shard_packs and len(packs) == 76,
      f"cleaner {len(packs)}, pack table {len(shard_packs)}" + (f", differ: {sorted(packs ^ shard_packs)}" if packs != shard_packs else ""))
approved = set(read(A / "jobs/2026-11-19-first-training/approved_inputs.json")["allowed_train_packs"])
check("the table holds the 38 packs of approved_inputs.json (the sample packs)", approved <= packs and len(approved) == 38,
      f"{len(approved & packs)} of {len(approved)}")
clean_job.refuse_unknown_packs([{"pack_id": p, "path": f"train/{p}/part-00000.parquet"} for p in sorted(packs)])
check("refuse_unknown_packs passes the 76 registered packs", True)
try:
    clean_job.refuse_unknown_packs([{"pack_id": "not-a-pack", "path": "train/not-a-pack/part-00000.parquet"}])
    check("refuse_unknown_packs refuses an unregistered pack", False)
except clean_job.JobError:
    check("refuse_unknown_packs refuses an unregistered pack", True)
try:
    clean_job.clean.clean({"doc_id": "x", "pack_id": "not-a-pack", "text": "hello"})
    check("clean() raises on an unregistered pack", False)
except clean_job.clean.UnknownPackError:
    check("clean() raises on an unregistered pack", True)

print(f"\n{sum(results)} of {len(results)} checks pass")
sys.exit(0 if all(results) else 1)
