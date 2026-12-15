"""Make one edit to the code under test, run the four dedup test files of this change, revert the edit; repeat for each mutation.

  python -B teams/01-data-a/jobs/logs/2026-12-14-dedup-fixture-done-outputs/mutate.py [M1 M2 ...]
"""
import subprocess, sys, pathlib
PY=sys.executable
ROOT=pathlib.Path(__file__).resolve().parents[3]   # teams/01-data-a
MUTS=[
 ("M1 global_dedup.py: stop comparing a part's cleaned sha256 with its part manifest","dedup/global_dedup.py",
  'if rec["cleaned_part_sha256"] != stream_want[rec_rel]["output_sha256"]\n                   or rec["documents"]','if False\n                   or rec["documents"]'),
 ("M2 global_dedup.py: allow one part name in two uploads","dedup/global_dedup.py","if rel in seen:","if False and rel in seen:"),
 ("M3 global_dedup_sharded.py: lower the prose/math pair threshold by 0.3","dedup/global_dedup_sharded.py","if s < threshold or","if s < threshold - 0.3 or"),
 ("M4 global_dedup_sharded.py: drop the 50-word floor for prose pairs","dedup/global_dedup_sharded.py",'("prose" in types and min(P.words(x), P.words(y)) < 50)','False'),
 ("M5 store_layout.py: read the legacy folder out/<id>/ instead of the folder the marker names","pipeline/store_layout.py","return store / (prefix or f\"out/{pid}\"), layout, problems","return store / f\"out/{pid}\", layout, problems"),
 ("M6 global_dedup_sharded.py: drop every candidate pair (verify step)","dedup/global_dedup_sharded.py","if s < threshold or","if True or"),
 ("M7 global_dedup_sharded.py: keep math pairs whose number sets differ","dedup/global_dedup_sharded.py",'if "math" in types and P.numd(x) != P.numd(y):','if "math" in types and P.numd(x) == P.numd(y):'),
 ("M8 global_dedup.py: raise the pair threshold by 0.3 in the single-machine path","dedup/global_dedup.py",'threshold = max(THRESHOLDS[x] for x in types if x != "code")','threshold = max(THRESHOLDS[x] for x in types if x != "code") + 0.3'),
]
FILES=["tests/test_global_dedup.py","tests/test_global_dedup_sharded.py","tests/test_global_dedup_attempt_layout.py","tests/test_global_dedup_fixture_marker.py"]
sel=sys.argv[1:]
for name,f,a,b in MUTS:
    if sel and name.split()[0] not in sel: continue
    p=ROOT/f; orig=p.read_text(encoding="utf-8")
    assert orig.count(a)==1,(name,orig.count(a))
    p.write_text(orig.replace(a,b),encoding="utf-8")
    try:
        r=subprocess.run([PY,"-B","-m","pytest","-p","no:cacheprovider","-q","-rf",*FILES],cwd=ROOT/"dedup",capture_output=True,text=True)
    finally:
        p.write_text(orig,encoding="utf-8")
    lines=[l for l in r.stdout.splitlines() if l.startswith("FAILED") or " passed" in l or " failed" in l]
    print("== "+name); print("\n".join(lines)); print(flush=True)
