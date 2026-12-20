import hashlib
import io
import json
import sys
import tarfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import dispatch_control as dc  # noqa: E402


def archive(tmp_path, n_big=2500, n_small=10):
    p = tmp_path / "c.tgz"
    with tarfile.open(p, "w:gz") as t:
        for pack, n in (("big", n_big), ("small", n_small)):
            data = "".join(json.dumps({"part": f"{pack}-{i:05d}", "files": [{"bytes": 10, "url": f"u{i}", "sha256": "a" * 64}]}) + "\n" for i in range(n)).encode()
            ti = tarfile.TarInfo(f"control/{pack}/queue.jsonl")
            ti.size = len(data)
            t.addfile(ti, io.BytesIO(data))
    return p


def test_the_large_pack_gets_a_verified_sidecar_inside_the_archive_and_the_small_one_does_not(tmp_path):
    out = tmp_path / "o.tgz"
    built = dc.add_sidecars(archive(tmp_path), out)
    assert list(built) == ["big"]
    with tarfile.open(out) as z:
        names = z.getnames()
        assert "control/big/dispatch.jsonl" in names and "control/small/dispatch.jsonl" not in names
        groups = [json.loads(l) for l in z.extractfile("control/big/dispatch.jsonl")]
    assert sum(len(g["children"]) for g in groups) == 2500


def test_the_rewrite_is_deterministic_so_the_manifest_can_seal_its_hash(tmp_path):
    a, b = tmp_path / "a.tgz", tmp_path / "b.tgz"
    src = archive(tmp_path)
    dc.add_sidecars(src, a)
    dc.add_sidecars(src, b)
    assert hashlib.sha256(a.read_bytes()).hexdigest() == hashlib.sha256(b.read_bytes()).hexdigest()


def test_a_worker_finds_the_sidecar_the_node_exports(tmp_path):
    """The node exports DISPATCH_FILE from <pack>/dispatch.jsonl; stream_v1.dispatch_order accepts exactly that file for exactly that queue."""
    import stream_v1 as sv
    out = tmp_path / "o.tgz"
    dc.add_sidecars(archive(tmp_path), out)
    with tarfile.open(out) as z:
        z.extractall(tmp_path / "x")
    d = tmp_path / "x/control/big"
    order = sv.dispatch_order(sv.read_queue(d / "queue.jsonl"), d / "queue.jsonl", {"DISPATCH_FILE": str(d / "dispatch.jsonl"), "WORKER_SLOT": "1", "WORKER_COUNT": "4"})
    assert len(order) == 2500 and order[0]["part"] != "big-00000"


def test_data_12_review_a_junk_sidecar_in_a_small_pack_is_refused_not_sealed(tmp_path):
    import pytest
    p = tmp_path / "j.tgz"
    with tarfile.open(p, "w:gz") as t:
        data = "".join(json.dumps({"part": f"s-{i}", "files": [{"bytes": 10, "url": f"u{i}", "sha256": "a" * 64}]}) + "\n" for i in range(3)).encode()
        for name, body in (("control/s/queue.jsonl", data), ("control/s/dispatch.jsonl", b"JUNK NOT A SIDECAR\n")):
            ti = tarfile.TarInfo(name)
            ti.size = len(body)
            t.addfile(ti, io.BytesIO(body))
    with pytest.raises(SystemExit, match="does not verify"):
        dc.add_sidecars(p, tmp_path / "o.tgz")
