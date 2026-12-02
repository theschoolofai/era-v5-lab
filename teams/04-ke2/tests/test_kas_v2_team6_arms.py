"""Team 4's referee on Team 6's timed arms (handoff/kas_v2_speed/check_team6_arms.py) and the table (make_table.py).

TSAI's head-speed task (1 Dec): Team 6 times the arms, Team 4 checks them. The float64 reference is computed in token
chunks so it fits at N 8,192; these tests show the chunking and the softcap change nothing, that the table keeps a
failing or non-repeatable row out and names each row's dtype, that Team 6's bench on main loads with every arm the
reports use, and (on CUDA) that the adapter runs Team 6's arm builders.
"""

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F

SPEED = Path(__file__).resolve().parents[1] / "handoff" / "kas_v2_speed"
pytestmark = pytest.mark.no_kronecker


def _load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def arms():
    return _load(SPEED / "check_team6_arms.py", "check_team6_arms")


@pytest.fixture(scope="module")
def spec(arms):
    ctx = arms.CHECK.load_context(arms.REPO, "cpu")
    return arms.REF.make_spec(ctx, table=False, d=32, n=8)


@pytest.mark.parametrize("cap", [None, 15.0])
def test_chunked_fp64_reference_equals_one_piece(arms, spec, cap):
    l1, g1 = arms.reference_fp64(spec, cap, 8)
    l2, g2 = arms.reference_fp64(spec, cap, 3)
    assert abs(l1 - l2) <= 1e-14
    for k in g1:
        assert np.abs(g1[k] - g2[k]).max() <= 1e-13 * max(1.0, np.abs(g1[k]).max()), k


def test_softcapped_reference_is_cap_tanh_of_the_head(arms, spec):
    head = arms.REF._head(spec, spec["t6"].KASHead, torch.float64)
    head.tok_dropout = 0.0
    with torch.no_grad():
        z = head(spec["h"].double())
        direct = float(F.cross_entropy(15.0 * torch.tanh(z / 15.0), spec["y"]))
        plain = float(F.cross_entropy(z, spec["y"]))
    assert abs(arms.reference_fp64(spec, 15.0, 3)[0] - direct) <= 1e-14
    assert abs(arms.reference_fp64(spec, None, 3)[0] - plain) <= 1e-14


def test_table_keeps_a_failing_row_out_and_marks_a_non_repeatable_one(tmp_path):
    table = _load(SPEED / "make_table.py", "make_table")
    timing = {
        "env": {"gpu": "GPU", "torch": "t", "triton": "x", "git_sha": "0" * 40},
        "args": {"tokens": 64, "iters": 20, "runs": 2, "out": "t.json"},
        "rows": [
            {"arm": a, "d": 768, "run": r, "ms": ms, "peak_GiB": 1.0}
            for a, ms in (("dense_cached", 10.0), ("fold_cached", 12.0), ("fold_liger", 8.0), ("fold_cce", 9.0))
            for r in (1, 2)
        ],
    }

    def row(arm, ok, det):
        return {
            "arm": arm,
            "d": 768,
            "loss_abs_vs_fp64": 1e-6,
            "grad_rel_max": 1e-2 if ok else 4e-2,
            "tsai_gate_pass": ok,
            "bit_equal_default": det,
            "bit_equal_deterministic": det,
        }

    exact = {
        "provenance": {"lab_commit": "abc"},
        "environment": {"torch": "t", "triton": "x"},
        "shape": {"N": 64},
        "parameters": "init",
        "rows": [
            row("dense_cached", True, True),
            row("fold_cached", True, True),
            row("fold_liger", False, True),
            row("fold_cce", True, False),
        ],
    }
    (tmp_path / "t.json").write_text(json.dumps(timing))
    (tmp_path / "x.json").write_text(json.dumps(exact))
    md = table.build(tmp_path / "t.json", tmp_path / "x.json")
    lines = {ln.split("|")[1].strip(): ln for ln in md.splitlines() if ln.startswith("| ") and "768" in ln}
    assert lines["fold_cached"].rstrip().endswith("| yes |") and "1.20" in lines["fold_cached"]
    assert "**FAIL**" in lines["fold_liger"] and lines["fold_liger"].rstrip().endswith("| no |")
    assert lines["fold_cce"].rstrip().endswith("| no (not bit-repeatable) |")  # within the gate, but it does not count
    assert all("| bf16, fp32 accumulation |" in lines[a] for a in ("fold_cached", "fold_cce"))  # the dtype column


def test_team6_bench_on_main_loads_with_the_reported_arms(arms):
    """The referee's default is Team 6's bench_kas_head.py on main (#1167); the vendored copy is gone, and the bench
    registers every arm the reports in results/ use, the fused kernel and the MTP arms included."""
    assert arms.BENCH == "teams/06-performance/jobs/bench_kas_head.py" and not (arms.HERE / "vendor").exists()
    bench = arms.load_bench(arms.REPO, arms.REPO / arms.BENCH)
    assert {"gather", "fold_cached", "fold_chunked", "fold_liger", "fold_cce", "dense_cached", "gather_cap"} <= set(
        bench.ARMS
    )
    assert {"kas_v10", "kas_stream", "fold_mtp3_shared", "dense_mtp3"} <= set(bench.ARMS)
    assert {"kas_v10_mtp3_shared", "kas_v10_mtp3_perhead"} <= set(bench.MTP_ARMS)
    assert arms.arm_math("gather", True) == "fp32 throughout"
    assert arms.arm_math("fold_cached", True).startswith("bf16 matmuls (autocast)")
    assert arms.arm_math("fold_chunked", False) == "fp32 throughout"  # Team 6 runs it with h.float(), autocast off


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_team6_arms_run_through_the_referee_on_cuda(arms, tmp_path):
    out = tmp_path / "arms.json"
    rc = arms.main(
        ["--widths", "64", "--tokens", "64", "--arms", "gather,fold_cached,dense_cached,gather_cap", "--out", str(out)]
    )
    rep = json.loads(out.read_text())
    assert rc == 0 and rep["pass"]
    rows = {r["arm"]: r for r in rep["rows"]}
    assert rows["gather"]["fp32_class_pass"] and rows["gather_cap"]["fp32_class_pass"]
    assert rows["fold_cached"]["bit_equal_deterministic"] and rows["fold_cached"]["counts_in_table"]
    used = rep["provenance"]["team6_bench_kas_head_py"]
    assert used["used"] == arms.BENCH and used["sha256_lf"] == arms.sha256_lf(arms.REPO / arms.BENCH)
    assert "--bench" not in rep["provenance"]["command"]  # the default bench needs no flag to rerun


def test_liger_fp32_grad_patch_finds_its_two_lines():
    """check_liger_fp32_grad.py patches two lines of Team 6's vendored Liger; a change there must stop it, not pass."""
    mod = _load(SPEED / "check_liger_fp32_grad.py", "check_liger_fp32_grad")
    src = (mod.REPO / mod.LIGER).read_text(encoding="utf-8")
    assert src.count(mod.OLD_ALLOC) == 1 and src.count(mod.OLD_ADD) == 1
    patched = src.replace(mod.OLD_ALLOC, mod.NEW_ALLOC).replace(mod.OLD_ADD, mod.NEW_ADD)
    compile(patched, "triton_liger_fp32_grad.py", "exec")
    assert "zeros_like(weight, dtype=torch.float32)" in patched and "out_dtype=torch.float32" in patched


def test_mtp_loss_gate_is_per_head_and_the_sum_is_information(arms):
    """TSAI's ruling (1 Dec): each of the 4 heads within 1e-4 decides; the sum is reported and never fails an arm."""
    ref = [3.0, 3.1, 3.2, 3.3]
    heads = [ref[0] + 4e-5, ref[1] + 3e-5, ref[2] + 3e-5, ref[3] + 2.8e-5]  # each head within 1e-4 ...
    g = arms.loss_gate(sum(heads), sum(ref), heads, ref, mtp=True)
    assert g["loss_sum_abs_vs_fp64_info"] > 1e-4  # ... while the sum is 1.28e-4, as in Team 6's kas_v10_mtp3_shared
    assert g["loss_gate"] == "per head" and g["loss_gate_pass"] and len(g["head_loss_abs_vs_fp64"]) == 4
    worse = [*heads[:2], ref[2] + 1.2e-4, ref[3] - 1.1e-4]  # one head over 1e-4; the sum hides it (opposite signs)
    g = arms.loss_gate(sum(worse), sum(ref), worse, ref, mtp=True)
    assert g["loss_sum_abs_vs_fp64_info"] < 1e-4 and not g["loss_gate_pass"]
    g = arms.loss_gate(sum(heads), sum(ref), None, ref, mtp=True)  # a bench that does not record each head's loss
    assert not g["loss_gate_pass"] and g["loss_gate"].startswith("per head: not available")
    assert arms.loss_gate(3.0 + 5e-5, 3.0)["loss_gate_pass"] and not arms.loss_gate(3.0 + 2e-4, 3.0)["loss_gate_pass"]


def test_rows_off_the_pinned_kas_v2_do_not_count(arms):
    """TSAI's review of #1163: a row run on another kas_v2.py keeps its values but does not count until rerun."""
    rows = [{"arm": "kas_stream", "counts_in_table": True}, {"arm": "x", "counts_in_table": False}]
    arms.apply_pin(rows, True)
    assert rows[0]["counts_in_table"] and "not_counted_because" not in rows[0]
    arms.apply_pin(rows, False)
    assert not rows[0]["counts_in_table"] and rows[0]["not_counted_because"].endswith("rerun at the pin")
    assert "not_counted_because" not in rows[1]  # a row that did not count keeps its own reason
    assert arms.counts_text(rows[0]) == "no (not at the pinned kas_v2.py)"
    assert any("init scales" in x for x in arms.NOT_COVERED) and any("nothing timed" in x for x in arms.NOT_COVERED)
