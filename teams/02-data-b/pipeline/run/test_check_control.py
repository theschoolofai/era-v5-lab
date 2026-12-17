import hashlib, io, json, sys, tarfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_control as cc

H = "a" * 64


def queue(pack, n=2, adm="adm1"):
    lines = [json.dumps({"admission": adm, "claim_file": f"{pack}--{i}", "files": [{"name": "f", "sha256": H, "url": "https://x/f", "bytes": 5}]}) for i in range(n)]
    return ("\n".join(lines) + "\n").encode()


def bundle(path, packs, tamper=None):
    with tarfile.open(path, "w:gz") as t:
        def add(name, data):
            i = tarfile.TarInfo(name); i.size = len(data); t.addfile(i, io.BytesIO(data))
        add("control/PACKS.txt", ("\n".join(packs) + "\n").encode())
        for p in packs:
            q = queue(p, adm="adm1" if tamper != "two_admissions" else None) if tamper != "mixed" else queue(p)
            if tamper == "two_admissions":
                q = queue(p, 1, "a") + queue(p, 1, "b").replace(f"{p}--0".encode(), f"{p}--9".encode())
            add(f"control/{p}/queue.jsonl", q)
            add(f"control/{p}/queue.jsonl.admission.json", b"{}")
            sample = {"queue_sha256": hashlib.sha256(q).hexdigest() if tamper != "bad_sha" else "0" * 64, "parts": {p: f"{p}--0"}}
            add(f"control/{p}/verify_sample.json", json.dumps(sample).encode())


def test_a_good_bundle_passes(tmp_path, capsys):
    b = tmp_path / "control-east.tgz"; bundle(b, ["code-go", "en-x"])
    assert cc.main([str(b)]) == 0
    assert "CONTROL_CHECK PASS" in capsys.readouterr().out


def test_a_queue_that_does_not_match_its_sample_fails(tmp_path, capsys):
    b = tmp_path / "control-east.tgz"; bundle(b, ["code-go"], tamper="bad_sha")
    assert cc.main([str(b)]) == 1
    assert "not the sha256 of queue.jsonl" in capsys.readouterr().out


def test_two_admission_ids_in_one_queue_fail(tmp_path, capsys):
    b = tmp_path / "control-east.tgz"; bundle(b, ["code-go"], tamper="two_admissions")
    assert cc.main([str(b)]) == 1
    assert "different admission ids" in capsys.readouterr().out


def test_a_pack_in_two_bundles_fails(tmp_path, capsys):
    a, b = tmp_path / "control-east.tgz", tmp_path / "control-west.tgz"
    bundle(a, ["code-go"]); bundle(b, ["code-go"])
    assert cc.main([str(a), str(b)]) == 1
    assert "in both" in capsys.readouterr().out


def test_caps_file_requires_every_queued_pack(tmp_path, capsys):
    b = tmp_path / "control-east.tgz"; bundle(b, ["code-go"])
    caps = tmp_path / "caps.csv"; caps.write_text("pack_id,queued\ncode-go,yes\nen-x,yes\n")
    cc.main([str(b), "--caps", str(caps)])
    assert "1 not in any bundle: ['en-x']" in capsys.readouterr().out
