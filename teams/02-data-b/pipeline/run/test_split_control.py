"""split_control.py --by-work: regions are balanced by the selected bytes of the sealed queues, and private packs stay where they were (review a91c74fc FL-003)."""
import csv
import json
import sys
import tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_fixtures as fx  # noqa: E402
import split_control as sc  # noqa: E402


def make(tmp_path, spec):
    """spec: {pack: (worker, n_parts)} -> a control dir of sealed fixture queues."""
    ctl = tmp_path / "control"
    for p, (worker, n) in spec.items():
        q, a, s = fx.sealed_pack(p, names=tuple(f"f{i}.parquet" for i in range(n)), worker=worker)
        (ctl / p).mkdir(parents=True)
        (ctl / p / "queue.jsonl").write_bytes(q)
        (ctl / p / "queue.jsonl.admission.json").write_bytes(a)
        (ctl / p / "verify_sample.json").write_bytes(s)
    (ctl / "PACKS.txt").write_text("".join(p + "\n" for p in spec))
    caps = tmp_path / "caps.csv"
    caps.write_text("pack_id,cap_tokens_b\n" + "".join(f"{p},1\n" for p in spec))
    return ctl, caps


def test_by_work_balances_selected_bytes_and_keeps_private_packs_where_they_were(tmp_path):
    spec = {"a": ("shared", 40), "b": ("shared", 30), "c": ("shared", 20), "d": ("shared", 10), "p": ("tsai-only", 25)}
    ctl, caps = make(tmp_path, spec)
    pin = tmp_path / "old.csv"
    pin.write_text("pack,region\np,west\n")
    sc.main([str(ctl), str(caps), str(tmp_path / "out"), "--west-share", "0.5", "--by-work", "--pin", str(pin)])
    rows = {r["pack"]: r for r in csv.DictReader(open(tmp_path / "out/SPLIT.csv"))}
    assert rows["p"]["region"] == "west"                                              # private data is not moved by balancing
    w = {r: sum(int(x["work_bytes_proxy"]) for x in rows.values() if x["region"] == r) for r in ("east", "west")}
    assert abs(w["west"] - w["east"]) / (w["west"] + w["east"]) < 0.15                # balanced by work, not by pack count
    with tarfile.open(tmp_path / "out/control-west.tgz") as t:
        assert "control/p/queue.jsonl" in t.getnames()
