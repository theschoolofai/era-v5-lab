import sys, pathlib; sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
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


def test_preflight_refuses_a_forged_registry(tmp_path):
    import preflight
    src = (H / "source_registry_v1.csv").read_text(encoding="utf-8").splitlines()
    head = src[0].split(",")
    def forge(**kw):
        r = dict(zip(head, [""] * len(head)))
        r.update(dataset_id="x/y", status="READY", **kw)
        p = tmp_path / "r.csv"
        with p.open("w", newline="", encoding="utf-8") as f:
            import csv as c
            w = c.DictWriter(f, head); w.writeheader(); w.writerow(r)
        return preflight.registry_problems(p)
    assert forge(decision="HOLD", active="yes")
    assert forge(decision="hold", active="Yes")
    assert forge(decision="MYSTERY", active="yes")
    assert forge(decision="CORE", active="maybe")


def test_the_committed_registry_is_what_the_builder_makes_today():
    import build_registry
    got = build_registry.build()
    assert [dict(r) for r in rows()] == [{k: str(v) for k, v in r.items()} for r in got]
