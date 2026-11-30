"""Team 6's KAS v2 head (teams/06-performance/models/kas_v2.py) agrees with Team 4's KAS V2 fixture (#765).

The check is teams/04-ke2/handoff/kas_v2_team6/check_team6_kas_head.py. The quick checks run on CPU (and on CUDA
when a GPU is present); set KE2_KAS_TEAM6_FULL=1 to add the full 131,072-id table checks. The fault tests show the
check fails when the head is wrong.
"""

import importlib.util
import os
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

CHECK = Path(__file__).resolve().parents[1] / "handoff" / "kas_v2_team6" / "check_team6_kas_head.py"
FULL = os.environ.get("KE2_KAS_TEAM6_FULL") == "1"


@pytest.fixture(scope="module")
def check():
    spec = importlib.util.spec_from_file_location("check_team6_kas_head", CHECK)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["check_team6_kas_head"] = mod
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def ctx(check):
    return check.load_context(check.REPO, "cpu")


def _failed(rep):
    return [name for name, v in rep["checks"].items() if v.get("pass") is False]


def test_team6_head_matches_fixture_cpu(check):
    rep = check.run(check.REPO, "cpu", table=FULL)
    assert rep["pass"], _failed(rep)


def test_report_labels_derived_rows(check):
    rep = check.run(check.REPO, "cpu", table=FULL)
    for name, v in rep["checks"].items():
        derived = name.startswith(("F6b_", "D1_", "T3_"))
        assert v["reference"].startswith("derived") == derived, (name, v["reference"])
    assert "P0_team6_kas_v2_py_matches_pinned" in rep["checks"]
    assert check.reference_of("T3_head_byte_path_all_ids_float64_abs").startswith("derived")
    assert not check.reference_of("T2_codes_fp32_sha256_matches").startswith("derived")


@pytest.mark.skipif(not torch.cuda.is_available(), reason="no CUDA device")
def test_team6_head_matches_fixture_cuda(check):
    rep = check.run(check.REPO, "cuda", table=FULL)
    assert rep["pass"], _failed(rep)


@pytest.mark.parametrize("fault", ["beta_ones", "unigram_zero", "bytes_swapped"])
def test_check_detects_head_faults(check, ctx, fault):
    z = ctx.z
    rows, values = torch.from_numpy(z["bytes"].copy()), {}
    if fault == "beta_ones":
        values["beta"] = np.ones(33)
    elif fault == "unigram_zero":
        values["unigram"] = np.zeros_like(z["unigram"])
    else:
        rows[:, [0, 1]] = rows[:, [1, 0]]
    head = check.make_head(ctx, torch.float64, rows=rows, values=values).eval()
    with torch.no_grad():
        err = np.abs(head(torch.from_numpy(z["h"])).numpy() - z["logits"]).max()
    assert err > 1e3 * ctx.meta["tolerances"]["float64_abs"]


@pytest.mark.parametrize("fault", ["nothing_dropped", "mask_shifted"])
def test_check_detects_mask_faults(check, ctx, fault):
    z = ctx.z
    keep = check.derived_keep(len(z["lengths"]))
    mask = np.ones_like(keep) if fault == "nothing_dropped" else np.roll(keep, 1)
    ref = check.contract_logits(
        torch.from_numpy(z["h"]),
        torch.from_numpy(z["M_pos"]),
        torch.from_numpy(z["lengths"]),
        *(torch.from_numpy(z[n]) for n in check.PARAMS),
        keep=torch.from_numpy(keep.astype(np.float64)),
    ).numpy()
    head = check.make_head(ctx, torch.float64).train()
    with check.FixedKeep(mask), torch.no_grad():
        out = head(torch.from_numpy(z["h"])).numpy()
    assert np.abs(out - ref).max() > 1e3 * ctx.meta["tolerances"]["float64_abs"]
