"""Tests of the runner's report and helpers with fixture files in the shapes the trainers write (no torch, no model).

    python -m pytest test_run_short_chain.py -q
"""
import json, sys, types
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_short_chain as r  # noqa: E402


def write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj) if not isinstance(obj, str) else obj)


def fixture(tmp_path, bad_check=False, bad_resume=False, arms=("full", "lora", "dt")):
    out = tmp_path / "out"; sl = tmp_path / "slice"
    write(sl / "slice_manifest.json", {"source": "databricks/databricks-dolly-15k", "licence": "CC BY-SA 3.0", "train_rows": 100, "eval_rows": 10, "note": "public stand-in"})
    write(out / "eval" / "base.json", {"model": "m", "target_nll": 2.0, "target_tokens": 900, "rows": 10, "text_bpb": 1.2, "text_windows": 4})
    for i, arm in enumerate(arms):
        write(out / "eval" / f"{arm}.json", {"model": arm, "target_nll": 1.9 - 0.01 * i, "target_tokens": 900, "rows": 10, "text_bpb": 1.21})
        checks = {"reload_parity": {"pass": True}, "writeback_step1": {"pass": True}, "stray": {"note": "no pass key"}}
        if bad_check and arm == "lora":
            checks["frozen_weights_unchanged"] = {"pass": False}
        write(out / "sft" / arm / "train_report.json", {"first_loss": 3.0, "last_loss": 1.5, "mean_loss_first_20": 2.5, "mean_loss_last_20": 1.6, "epochs": 0.5,
              "train_seconds": 10.0, "optimizer": {"optim_step_share": 0.05}, "cuda_peak_allocated_mb": 5000.0, "saved_state_sha256": "ab" * 32,
              "args": {"steps": 20}, "checks": checks,
              "method": {"deletion_final": {"deleted": 10, "targeted": 1000, "deleted_frac_of_targeted": 0.01},
                         "deletion_at_init": {"deleted": 8, "targeted": 1000, "deleted_frac_of_targeted": 0.008}}})
    for name in ("base", *arms):
        s = {"steps": 30, "heldout_reward_start": 0.5, "heldout_reward_end": 0.6, "trainable_params": 1234, "seconds": 20.0, "peak_gpu_memory_gb": 3.0,
             "router_checksum_before": "dense model: no router", "heldout_change": {"diff": 0.1, "ci_low": -0.02, "ci_high": 0.2, "ci_excludes_zero": False}}
        write(out / "rl" / name / "summary.json", s)
        write(out / "rl" / name / "summary_leg1.json", {**s, "steps": 15})
        write(out / "logs" / f"rl_{name}_leg2.log", "noise\n" + json.dumps({"resumed_from": "x.pt", "step": 14 if bad_resume else 15, "elapsed_s": 1.0}) + "\n")
    a = types.SimpleNamespace(out=out, slice_dir=sl, model="m", steps=20, batch=8, lrs={"full": 2e-5, "lora": 2e-4, "dt": 5e-4}, seed=1, device="cuda",
                              max_tokens=512, rl_steps=30, rl_lr=1e-5, rl_k=8, rl_prompts=8)
    return a, list(arms)


def test_report_reads_every_number_from_the_files(tmp_path, monkeypatch):
    a, arms = fixture(tmp_path)
    monkeypatch.setattr(r, "gate_zero_share", lambda d: {"zeros": 10, "weights": 1000, "share": 0.01})
    rep = r.build_report(a, arms)
    assert rep["arms"]["full"]["eval"]["target_nll_change_vs_base"] == pytest.approx(-0.1) and rep["arms"]["dt"]["sft"]["checks"]["reload_parity"] is True
    assert "stray" not in rep["arms"]["dt"]["sft"]["checks"]                                         # only entries with a pass key are checks
    assert rep["arms"]["lora"]["rl"]["resume_ok"] is True and rep["arms"]["lora"]["rl"]["router"] == "dense model: no router"
    assert rep["arms"]["dt"]["rl"]["gate_proj_zeros_before_rl"]["zeros"] == 10
    md = r.markdown(rep)
    assert "+0.100 [-0.020, +0.200]" in md and "dense model: no router" in md and "No router freeze test" in md
    assert "0.800%" in md and "1.000%" in md                                                          # DT deletion at init and at the end
    rep["command"] = "run_short_chain.py --steps 20"; rep["g10_commit"] = "abc123"
    md2 = r.markdown(rep)
    assert "## Exact reproduction" in md2 and "python run_short_chain.py --steps 20" in md2 and "commit `abc123`" in md2


def test_a_failed_trainer_check_is_shown_not_hidden(tmp_path, monkeypatch):
    a, arms = fixture(tmp_path, bad_check=True)
    monkeypatch.setattr(r, "gate_zero_share", lambda d: {"zeros": 0, "weights": 1, "share": 0.0})
    md = r.markdown(r.build_report(a, arms))
    assert "failed: frozen_weights_unchanged" in md


def test_a_resume_at_the_wrong_step_is_marked(tmp_path, monkeypatch):
    a, arms = fixture(tmp_path, bad_resume=True)
    monkeypatch.setattr(r, "gate_zero_share", lambda d: {"zeros": 0, "weights": 1, "share": 0.0})
    rep = r.build_report(a, arms)
    assert rep["arms"]["full"]["rl"]["resume_ok"] is False and "MISMATCH" in r.markdown(rep)


def test_resumed_step_reads_only_the_resume_line(tmp_path):
    log = tmp_path / "l.log"
    log.write_text("{\"step\": 3, \"heldout_reward\": 0.5}\n" + json.dumps({"resumed_from": "s.pt", "step": 7, "elapsed_s": 2.0}) + "\n")
    assert r.resumed_step(log) == 7
    log.write_text("no resume here\n")
    assert r.resumed_step(log) is None


def test_gate_zero_share_counts_exact_zeros_in_gate_proj_only(tmp_path):
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    g = torch.ones(4, 4); g[0, :2] = 0.0
    st.save_file({"model.layers.0.mlp.gate_proj.weight": g, "model.layers.0.mlp.up_proj.weight": torch.zeros(4, 4)}, str(tmp_path / "model.safetensors"))
    z = r.gate_zero_share(tmp_path)
    assert z == {"zeros": 2, "weights": 16, "share": 0.125}


def test_rl_config_is_dense_two_legs_share_one_state_dir(tmp_path):
    a = types.SimpleNamespace(out=tmp_path, seed=1, device="cuda", rl_heldout=64, rl_prompts=8, rl_k=8, rl_lr=1e-5, rl_steps=30)
    c1 = r.rl_config(a, "dt", tmp_path / "m", 15, 151936); c2 = r.rl_config(a, "dt", tmp_path / "m", 30, 151936)
    assert c1["model"]["dense"] is True and c1["train"]["state_dir"] == c2["train"]["state_dir"] and c1["train"]["steps"] == 15 and c2["train"]["steps"] == 30
    assert c1["train"]["trainable"] == [r"\.self_attn\."] and c1["task"]["vocab"] == 151936 and c1["train"]["algo"] == "objective_v1"


def _identity_args(tmp_path, **over):
    sl = tmp_path / "slice"; write(sl / "slice_manifest.json", {"sha256": {"train.tok.jsonl": "t" * 64, "eval.tok.jsonl": "e" * 64}})
    a = types.SimpleNamespace(model="m", slice_dir=sl, steps=150, batch=8, lrs={"full": 2e-5}, seed=1, max_tokens=512, micro_tokens=4096, warmup=10, arms_list=["full"],
                              window=512, text_windows=100, rl_steps=30, rl_lr=1e-5, rl_k=8, rl_prompts=8, rl_heldout=64, g10_commit="abc")
    for k, v in over.items():
        setattr(a, k, v)
    return a


def test_a_new_folder_records_its_identity_and_the_same_run_may_reuse_it(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    r.check_identity(out, r.run_identity(_identity_args(tmp_path)))
    assert (out / "run_identity.json").exists()
    (out / "sft").mkdir()
    r.check_identity(out, r.run_identity(_identity_args(tmp_path)))                       # same settings: fine, stages may be skipped


def test_a_smoke_folder_cannot_be_reused_by_the_real_run(tmp_path):
    out = tmp_path / "out"; out.mkdir()
    r.check_identity(out, r.run_identity(_identity_args(tmp_path, steps=10, batch=4, rl_steps=4)))
    with pytest.raises(SystemExit, match="differs in: batch, rl_steps, steps"):
        r.check_identity(out, r.run_identity(_identity_args(tmp_path)))
    other_slice = _identity_args(tmp_path)
    write(other_slice.slice_dir / "slice_manifest.json", {"sha256": {"train.tok.jsonl": "x" * 64, "eval.tok.jsonl": "e" * 64}})
    with pytest.raises(SystemExit, match="slice_train_sha256"):
        r.check_identity(out, r.run_identity(other_slice))


def test_a_folder_with_results_but_no_identity_is_refused(tmp_path):
    out = tmp_path / "out"; (out / "sft").mkdir(parents=True)
    with pytest.raises(SystemExit, match="no run_identity.json"):
        r.check_identity(out, r.run_identity(_identity_args(tmp_path)))
