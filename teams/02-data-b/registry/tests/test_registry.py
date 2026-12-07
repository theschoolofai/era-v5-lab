import csv, pathlib, subprocess, sys
H = pathlib.Path(__file__).resolve().parents[1]
def rows():
    with (H / "source_registry_v1.csv").open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))
def test_never_train_rows_are_inactive():
    for r in rows():
        if r["decision"] in ("HOLD", "DEFER", "UTILITY", "EVAL", "RESERVE"):
            assert r["active"] == "no" and r["status"] in ("NOT_FOR_TRAINING", "INACTIVE")
def test_pilots_have_ceilings():
    for r in rows():
        if r["decision"] == "PILOT":
            assert r["pilot_ceiling_bytes"] and r["pilot_ceiling_tokens"]
def test_preflight_refuses_blocked_active_rows():
    blocked = [r for r in rows() if r["active"] == "yes" and r["status"] != "READY"]
    p = subprocess.run([sys.executable, str(H / "preflight.py")], capture_output=True, text=True)
    assert (p.returncode != 0) == bool(blocked)
