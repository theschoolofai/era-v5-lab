"""Each mutant removes one piece of the fix from a copy of run_pipeline.py; the new tests must fail on each."""
import shutil, subprocess, sys
from pathlib import Path
root = Path(sys.argv[1])                    # a copy of the fixed tree
rp = root / "teams/01-data-a/pipeline/run_pipeline.py"
orig = rp.read_bytes()
MUTANTS = {
    "M1 no dedup-stage check": (b'        self.check("dedup removed no gold document", why is None, why or f"harm check {counts[\'harm_check\']}")\r\n', b""),
    "M2 no resume check": (b'                    if why:\r\n                        raise Stop(f"dedup: its recorded output: {why}; this remove list cannot go on to apply")\r\n', b""),
    "M3 harm_failure never fails": (b'    if h.get("status") != "fail":\r\n        return None\r\n', b'    return None\r\n'),
    "M4 status not recorded": (b',\r\n                  "harm_check": (s.get("harm_check") or {}).get("status")}', b'}'),
}
for name, (old, new) in MUTANTS.items():
    assert orig.count(old) == 1, name
    rp.write_bytes(orig.replace(old, new))
    r = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:cacheprovider", "--tb=no",
                        "teams/01-data-a/pipeline/tests/test_run_pipeline.py", "-k", "gold or harm_check"],
                       cwd=root, capture_output=True, text=True)
    tail = [l for l in r.stdout.splitlines() if " passed" in l or " failed" in l][-1:]
    failed = sorted(l.split("::")[1].split(" ")[0] for l in r.stdout.splitlines() if l.startswith("FAILED"))
    print(f"{name}: {tail[0] if tail else r.stdout[-200:]}")
    for f in failed:
        print(f"    FAILED {f}")
rp.write_bytes(orig)
print("restored:", rp.read_bytes() == orig)
