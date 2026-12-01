"""T2 (Lab 5): the SIGKILL restart proof for the KAS v2 head (teams/04-ke2/handoff/kas_v2_restart/).

The quick tests exercise the compare and report logic of restart_kas_v2.py on small fake states and fake Team 7
detail records. The full proof (Team 7's restart_test.py with --model-factory kas_v2_model:factory, then the
checkpoint state check) runs only with KE2_KAS_RESTART_FULL=1: it trains the kas_v2 smoke model twice on CPU
(minutes). None of this needs kronecker_embeddings.
"""

import importlib.util
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

HANDOFF = Path(__file__).resolve().parents[1] / "handoff" / "kas_v2_restart"
FULL = os.environ.get("KE2_KAS_RESTART_FULL") == "1"
pytestmark = pytest.mark.no_kronecker


@pytest.fixture(scope="module")
def mod():
    spec = importlib.util.spec_from_file_location("restart_kas_v2", HANDOFF / "restart_kas_v2.py")
    m = importlib.util.module_from_spec(spec)
    sys.modules["restart_kas_v2"] = m
    spec.loader.exec_module(m)
    return m


def _flat(seed, change=None):
    g = torch.Generator().manual_seed(seed)
    flat = {
        "model.head.W_out": torch.randn(4, 8, generator=g),
        "model.head.beta": torch.ones(3),
        "model.head.unigram": torch.zeros(5),
        "model.blocks.0.attn.q.weight": torch.randn(4, 4, generator=g),
        "model.embedding.rows": torch.arange(10, dtype=torch.uint8),
        "optim.state.head.W_out.buf": torch.randn(4, 8, generator=g),
        "optim.state.head.beta.exp_avg": torch.randn(3, generator=g),
        "optim.state.head.beta.exp_avg_sq": torch.randn(3, generator=g).abs(),
        "optim.state.head.beta.step": torch.tensor(7.0),
        "optim.state.blocks.0.attn.q.weight.buf": torch.randn(4, 4, generator=g),
    }
    if change:
        flat[change] = flat[change].clone()
        flat[change].view(-1)[0] += 1e-6
    return flat


def test_state_rows_equal_states_pass(mod):
    rows = mod.state_rows(_flat(1), _flat(1))
    assert [r["key"] for r in rows] == sorted(_flat(1))
    assert all(r["equal"] for r in rows)
    ok, n_equal, n_total = mod.verdict(rows)
    assert (ok, n_equal, n_total) == (True, len(rows), len(rows))
    for r in rows:
        assert r["sha256_a"] == r["sha256_b"] and len(r["sha256_a"]) == 64
        assert r["dtype"] and isinstance(r["shape"], list)


def test_state_rows_one_bit_difference_fails(mod):
    rows = mod.state_rows(_flat(1), _flat(1, change="optim.state.head.W_out.buf"))
    bad = [r for r in rows if not r["equal"]]
    assert [r["key"] for r in bad] == ["optim.state.head.W_out.buf"]
    assert bad[0]["sha256_a"] != bad[0]["sha256_b"]
    ok, n_equal, n_total = mod.verdict(rows)
    assert not ok and n_equal == n_total - 1


def test_state_rows_missing_key_fails(mod):
    a, b = _flat(1), _flat(1)
    del b["optim.state.head.beta.step"]
    rows = mod.state_rows(a, b)
    row = next(r for r in rows if r["key"] == "optim.state.head.beta.step")
    assert row["equal"] is False and row["sha256_b"] == "missing"
    assert not mod.verdict(rows)[0]


def test_kas_rows_pick_head_parameters_and_their_optimizer_state(mod):
    rows = mod.state_rows(_flat(1), _flat(1))
    keys = [r["key"] for r in mod.kas_rows(rows)]
    assert keys == [
        "model.head.W_out", "model.head.beta", "model.head.unigram",
        "optim.state.head.W_out.buf", "optim.state.head.beta.exp_avg",
        "optim.state.head.beta.exp_avg_sq", "optim.state.head.beta.step",
    ]
    table = mod.state_table(mod.kas_rows(rows))
    assert "model.head.W_out" in table and "yes" in table and "NO" not in table
    bad = mod.state_table(mod.kas_rows(mod.state_rows(_flat(1), _flat(1, change="model.head.unigram"))))
    assert "NO" in next(x for x in bad.splitlines() if "model.head.unigram" in x)


def test_tensor_sha256_is_over_bits_dtype_and_shape(mod):
    x = torch.tensor([1.0, 2.0])
    assert mod.tensor_sha256(x) == mod.tensor_sha256(x.clone())
    assert mod.tensor_sha256(x) != mod.tensor_sha256(x.double())
    assert mod.tensor_sha256(x) != mod.tensor_sha256(x.reshape(2, 1))
    assert mod.tensor_sha256(torch.tensor(3.0)) == mod.tensor_sha256(torch.tensor(3.0))


def test_scrub_replaces_local_roots_and_ascii_only(mod):
    text = "store /Users/someone/era/out/ckpt/a and /Users/someone/era/teams/x.py; dash - ok"
    out = mod.scrub(text, ["/Users/someone/era"])
    assert "/Users/" not in out and out.count("<local>/") == 2
    assert out.isascii()
    with pytest.raises(ValueError):
        mod.check_ascii("bad \u2014 dash")


def _detail(seed_bits, steps=6, kill=4, restored=2):
    run_a = [{"step": s, "loss_ntp_bits": f"{seed_bits}{s:02d}", "loss_mtp_bits": "0000000000000000",
              "batch_id": {"position": s - 1, "sha256": f"{s:064x}"}} for s in range(1, steps + 1)]
    run_b = [{**r, "attempt": 0} for r in run_a if r["step"] <= kill]
    run_b += [{**r, "attempt": 1} for r in run_a if r["step"] > restored]
    return {"pass": True, "steps": steps, "killed_after_step": kill, "restarted_from_step": restored,
            "run_a": run_a, "run_b": run_b, "fields": ["loss_ntp_bits", "loss_mtp_bits", "batch_id"]}


def test_repeat_diff_equal_and_different(mod):
    assert mod.repeat_diff(_detail("3fb0"), _detail("3fb0")) is None
    d = mod.repeat_diff(_detail("3fb0"), _detail("3fb1"))
    assert d["step"] == 1 and d["field"] == "loss_ntp_bits"
    short = _detail("3fb0")
    short["run_a"] = short["run_a"][:-1]
    assert mod.repeat_diff(_detail("3fb0"), short)["field"] == "missing"


def test_report_holds_the_required_sections(mod):
    rows = mod.state_rows(_flat(1), _flat(1))
    text = mod.render_report(
        label="run1", team7_line="PASS restart_test cpu muon model=kas_v2_model:factory: SIGKILL after step 4",
        detail=_detail("3fb0"), rows=rows, digests={"a": "d" * 64, "b": "d" * 64},
        restored={"a": {"step": 6, "from_path": "main/step_00000006-e1"}, "b": {"step": 6, "from_path": "main/step_00000006-e2"}},
        scalars_equal=True, provenance={"trainer commit": "abc123", "config_sha256": "c" * 64, "torch": "2.14.1",
                                        "python": "3.11.4", "numpy": "2.2.6", "os": "macOS"},
        files={"kas_v2_smoke.yaml": "c" * 64}, command="python x.py", roots=[])
    for needle in ("Result: PASS", "KAS v2 head state", "model.head.W_out", "optim.state.head.W_out.buf",
                   "trainer commit", "abc123", "torch", "2.14.1", "step  batch pos", "state_digest"):
        assert needle in text, needle
    assert text.isascii()
    bad = mod.render_report(
        label="run1", team7_line="PASS", detail=_detail("3fb0"),
        rows=mod.state_rows(_flat(1), _flat(1, change="model.head.beta")), digests={"a": "d" * 64, "b": "e" * 64},
        restored={"a": {"step": 6, "from_path": "p"}, "b": {"step": 6, "from_path": "q"}}, scalars_equal=True,
        provenance={}, files={}, command="", roots=[])
    assert "Result: FAIL" in bad


@pytest.mark.skipif(not FULL, reason="set KE2_KAS_RESTART_FULL=1 to run the full SIGKILL proof (minutes, CPU)")
def test_full_sigkill_restart_proof(tmp_path):
    cmd = [sys.executable, str(HANDOFF / "restart_kas_v2.py"), "--steps", "20", "--save-every", "5",
           "--kill-at", "12", "--out", str(tmp_path / "out"), "--results", str(tmp_path / "results"),
           "--label", "pytest"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=3600)
    assert p.returncode == 0, p.stdout + p.stderr
    summary = json.loads((tmp_path / "results" / "restart_kas_v2_cpu_pytest.json").read_text())
    assert summary["pass"] and summary["team7"]["pass"] and summary["state"]["pass"]
    assert summary["state"]["kas_rows"] >= 5 * 2
