"""Pre-run check of the clean stage's configuration (T01 R6 preflight). IDs, hashes and counts only.

    python -I teams/01-data-a/jobs/logs/2026-12-05-r6-preflight/config_check.py

Checks, from the repository root:
1. pipeline/clean.json names spec_v1_3/clean.py, and its clean_sha256 is the sha256 of that file. Both equal the frozen R6 cleaner v1.3,
   FROZEN_R6_CLEANER_SHA256 below: the value Team 2 pins as cleaner_sha256 in teams/02-data-b/pipeline/pins_v1.json (#1502), whose
   stream run refuses another cleaner. A cleaner changed together with its pin fails here.
2. The same pin is in spec_v1_3/README_clean.md; clean.py says CLEANER_VERSION = "1.3".
3. The run configs read pipeline/clean.json: prepare_run.py (which writes run.json, run_clean.json and run_production.json)
   and the generic pipeline/pipeline.json both name it as the clean stage's settings.
4. clean.json has unsupported_policy "refuse" and minhash true (the R7 streaming shards stage refuses a config without it).
5. clean_job.load_clean() accepts the pinned file and refuses a wrong pin; refuse_unknown_packs() passes the 38 registered
   packs and refuses a pack that is not registered; clean() raises UnknownPackError on it.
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

# cleaner v1.3 of the R6 evidence (jobs/logs/2026-12-04-r6-cleaner-v1-3); the same value as cleaner_sha256 in teams/02-data-b/pipeline/pins_v1.json (#1502)
FROZEN_R6_CLEANER_SHA256 = "5136c82d1fdd663fcbe40dea96f7fa641acde2c9b45df4e9107fc5ed22d9a45a"

results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"  ({detail})" if detail else ""))


settings = json.loads((A / "pipeline/clean.json").read_text(encoding="utf-8"))
cleaner = REPO / settings["clean"]
digest = hashlib.sha256(cleaner.read_bytes()).hexdigest()
pin = settings["clean_sha256"]
print(f"clean.json: clean = {settings['clean']}, clean_sha256 = {pin}")
print(f"sha256({settings['clean']}) = {digest}")

check("clean.json names spec_v1_3/clean.py", settings["clean"] == "teams/01-data-a/spec_v1_3/clean.py")
check("clean.json pin equals the file's sha256", digest == pin)
check("the pin and the file's sha256 are the frozen R6 cleaner v1.3 (FROZEN_R6_CLEANER_SHA256, as pinned by #1502)",
      pin == FROZEN_R6_CLEANER_SHA256 and digest == FROZEN_R6_CLEANER_SHA256, FROZEN_R6_CLEANER_SHA256[:8])
check("README_clean.md records the same pin", pin in (A / "spec_v1_3/README_clean.md").read_text(encoding="utf-8"))
check('clean.py says CLEANER_VERSION = "1.3"', 'CLEANER_VERSION = "1.3"' in cleaner.read_text(encoding="utf-8"))
check("prepare_run.py takes the clean settings from pipeline/clean.json",
      '"settings": "teams/01-data-a/pipeline/clean.json"' in (A / "pipeline/prepare_run.py").read_text(encoding="utf-8"))
generic = json.loads((A / "pipeline/pipeline.json").read_text(encoding="utf-8"))
check("pipeline.json takes the clean settings from pipeline/clean.json",
      generic["stages"]["clean"]["settings"] == "teams/01-data-a/pipeline/clean.json")
check('unsupported_policy is "refuse"', settings.get("unsupported_policy") == "refuse")
check("minhash is true", settings.get("minhash") is True)

clean_job.load_clean(cleaner, pin)
check("load_clean accepts the pinned cleaner", True)
try:
    clean_job.load_clean(cleaner, "0" * 64)
    check("load_clean refuses a wrong pin", False)
except clean_job.JobError:
    check("load_clean refuses a wrong pin", True)

packs = sorted(clean_job.clean._FAMILY)
check("the cleaner's table has 38 packs", len(packs) == 38, f"{len(packs)}")
clean_job.refuse_unknown_packs([{"pack_id": p, "path": f"train/{p}/part-00000.parquet"} for p in packs])
check("refuse_unknown_packs passes the 38 registered packs", True)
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
