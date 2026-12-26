"""Standalone CPU artifact verifier for Study 74 committed manifests and report."""

import json
from pathlib import Path

import numpy as np

import data_s74 as data
import verify_s74 as verify

HERE = Path(__file__).resolve().parent
OUT = HERE / "out"


def load_committed():
    cells = {}
    for cell in verify.CELLS:
        mpath = OUT / f"COMMITTED_{cell}.json"
        raw_m = mpath.read_bytes()
        verify.hygiene(raw_m)
        m = json.loads(raw_m)
        assert data.encode(m) == raw_m
        chk = m.pop("checksum")
        assert chk == data.sha(m)
        assert m["cell"] == cell
        ppath = OUT / f"{m['key']}.json"
        raw_p = ppath.read_bytes()
        verify.hygiene(raw_p)
        assert data.digest(raw_p) == m["sha256"]
        payload = json.loads(raw_p)
        assert data.encode(payload) == raw_p
        cells[cell] = (m, payload)
    return cells


def test_public_sources_hygiene_and_v3_digest():
    hashes = {}
    for name in verify.SOURCES:
        raw = (HERE / f"{name}.py").read_bytes()
        verify.hygiene(raw)
        hashes[name] = data.digest(raw)
    assert data.sha(hashes) == (
        "7d71a2850cc3a389ee7e6228bbe26e977a52eceab75cf88bd2ec39703f3becf4"
    )
    verify.hygiene((HERE / "README.md").read_bytes())
    verify.hygiene((OUT / "verify_report.txt").read_bytes())


def test_all_23_seals_generations_and_idle_skip_invariant():
    cells = load_committed()
    assert len(cells) == 23

    v1_manifests = {
        c: data.digest((OUT / f"COMMITTED_{c}.json").read_bytes())
        for c in verify.CELLS[:9]
    }
    v2_manifests = {
        c: data.digest((OUT / f"COMMITTED_{c}.json").read_bytes())
        for c in verify.CELLS[9:20]
    }
    assert data.sha(v1_manifests) == verify.PREFIX_MANIFEST_SHA256
    assert data.sha(v2_manifests) == verify.PREFIX_V2_MANIFEST_SHA256

    zero_events = 0
    for cell, (_m, c) in cells.items():
        assert c["frozen"] == [verify.FROZEN, verify.FROZEN]
        if cell == "base":
            continue
        _seed, arm = cell.split("_", 1)
        if arm.endswith("_1"):
            for step in c["trace"]:
                layer = np.asarray(step["layer"])
                zero_events += int(layer[:, 0].sum())
                assert np.array_equal(layer[:, 0], layer[:, 6])
                assert not layer[:, [8, 9, 15]].any()
    assert zero_events == 8427


def test_identity_corners_zero_ulp_and_shapley_closure():
    cells = load_committed()
    report_lines = (OUT / "verify_report.txt").read_text().splitlines()
    assert report_lines[-1].strip() == (
        "STUDY74_VERIFY_PASS tiny=False synthetic=False advance=False"
    )
    rep = json.loads([line for line in report_lines if line.startswith("{")][-1])
    assert rep["cells"] == 23 and rep["advance"] is False

    for seed in verify.SEEDS:
        j_cell = cells[f"{seed}_J"][1]
        for panel in ("ret", "fresh"):
            swaps = j_cell["swaps"][panel]
            assert sorted(swaps) == verify.CORNERS
            for code in ("EEEE", "JJJJ", "QQQQ"):
                ref = cells[f"{seed}_{code[0]}"][1][panel]["clamped"]
                cur = swaps[code]
                assert cur["layers"] == ref["layers"][8:]
                for metric in ("K", "G", "churn"):
                    assert cur[metric] == ref[metric]

            f_k = {c: float(np.mean(v["K"])) for c, v in swaps.items()}
            d = verify.decomposition(f_k)
            assert abs((d["h"] + d["w"]) - d["T"]) < 1e-14
            assert abs((d["q"] + d["v"] + d["x"]) - d["w"]) < 1e-14

    def fresh_arr(arm, metric):
        return np.array(
            [cells[f"{s}_{arm}"][1]["fresh"]["free"][metric] for s in verify.SEEDS]
        )

    d1g = float((fresh_arr("P_1", "G") - fresh_arr("B_1", "G")).mean())
    d0g = float((fresh_arr("P_0", "G") - fresh_arr("B_0", "G")).mean())
    d1k = float((fresh_arr("P_1", "K") - fresh_arr("B_1", "K")).mean())
    assert abs(d1g - rep["intervals"]["d1G"]["mean"]) < 1e-12
    assert abs(d0g - rep["intervals"]["d0G"]["mean"]) < 1e-12
    assert abs((d0g - d1g) - rep["intervals"]["D"]["mean"]) < 1e-12
    assert abs(d1k - rep["intervals"]["d1K"]["mean"]) < 1e-12
