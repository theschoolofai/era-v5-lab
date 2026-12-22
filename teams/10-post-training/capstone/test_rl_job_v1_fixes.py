"""Regression tests for PR 4: rl_job_v1.py EXPOSURE_REFUSED, tied-weight load, resume, and kv_cache/chunking."""
from __future__ import annotations

import ast
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAPSTONE = Path(__file__).resolve().parent
TEAM10 = CAPSTONE.parent
sys.path[:0] = [str(CAPSTONE), str(TEAM10 / "sft"), str(TEAM10 / "rl-loop")]

import rl_job_v1  # noqa: E402


def test_rl_job_v1_compiles_and_uses_load_init_state():
    src = (CAPSTONE / "rl_job_v1.py").read_text(encoding="utf-8")
    compile(src, str(CAPSTONE / "rl_job_v1.py"), "exec")
    tree = ast.parse(src)
    for fn_name in ("keep_final_weights", "rate_probe", "screen_only"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        seg = ast.get_source_segment(src, fn) or ""
        assert "strict=True" not in seg, f"{fn_name} must use train.load_init_state instead of strict=True"
        assert "load_init_state(" in seg
    for fn_name in ("rate_probe", "screen_only"):
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == fn_name)
        seg = ast.get_source_segment(src, fn) or ""
        assert "bundle.kv_cache = True" in seg
        assert "empty_cache()" in seg
        assert "finally:" in seg


def test_rl_step_returns_early_on_exposure_refused(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / "rl").mkdir(parents=True)
    rl_tasks = tmp_path / "tasks.jsonl"
    rl_tasks.write_text('{"id": "t1", "statement": "x"}\n', encoding="utf-8")

    a = SimpleNamespace(
        rl_tasks=rl_tasks,
        stand_in_reward=False,
        seed=1,
        keep_mask=None,
        keep_weights_dir=tmp_path / "kept",
    )

    monkeypatch.setattr(rl_job_v1, "write_train_config", lambda *a, **k: tmp_path / "cfg.yaml")
    (tmp_path / "cfg.yaml").write_text("{}", encoding="utf-8")
    monkeypatch.setattr(rl_job_v1, "seal_identity", lambda *a, **k: None)
    monkeypatch.setattr(rl_job_v1, "install_detector", lambda *a, **k: None)

    kept_called = []
    monkeypatch.setattr(rl_job_v1, "keep_final_weights", lambda *a, **k: kept_called.append(True) or {})

    import types
    fake_train = types.ModuleType("train")
    fake_train.train = lambda cfg: {"status": "EXPOSURE_REFUSED", "steps": 0}
    monkeypatch.setitem(sys.modules, "train", fake_train)

    import yaml
    monkeypatch.setattr(yaml, "safe_load", lambda txt: {})

    res = rl_job_v1.rl_step(a, out, None, None, 9999999999.0, 4)
    assert res["status"] == "EXPOSURE_REFUSED"
    assert kept_called == []


def test_run_reuses_plan_json_on_rl_resume(tmp_path, monkeypatch):
    out = tmp_path / "out"
    (out / "rl_state").mkdir(parents=True)
    (out / "rl_state" / "LATEST.json").write_text('{"step": 2}', encoding="utf-8")
    (out / "plan.json").write_text(
        json.dumps({"decode_seconds_per_prompt": 1.25, "screen": {"n": 17, "fits": True, "basis": "measured"}}),
        encoding="utf-8",
    )

    a = SimpleNamespace(
        g5_root=tmp_path,
        run_folder=tmp_path,
        deadline_minutes=60.0,
        decode_seconds_per_prompt=None,
        start_weights=tmp_path / "w.safetensors",
        sft_arm="none",
        screen_n="auto",
        prompts_per_step=4,
        eval_k=2,
        k=4,
        update_seconds=1.0,
        score_seconds_per_prompt=0.1,
        updates=5,
        force_not_enough_time=False,
    )
    a.start_weights.write_text("w", encoding="utf-8")

    monkeypatch.setattr(rl_job_v1, "guard", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(rl_job_v1, "g5_source_step", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(rl_job_v1, "pins", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(rl_job_v1, "pool_step", lambda *a, **k: {"status": None, "counts": {"heldout_max_new": 64, "heldout_subset": 8}})
    monkeypatch.setattr(rl_job_v1, "tricks_step", lambda *a, **k: {"ok": True})
    monkeypatch.setattr(rl_job_v1, "write_adapter_config", lambda *a, **k: out / "adapter.yaml")
    monkeypatch.setattr(rl_job_v1.probe, "sha256_file", lambda p: "abc")
    monkeypatch.setattr(rl_job_v1, "time_table", lambda *a, **k: {"rows": []})
    monkeypatch.setattr(rl_job_v1, "enough_time", lambda *a, **k: {"ok": True})

    rate_called = []
    monkeypatch.setattr(rl_job_v1, "rate_probe", lambda *a, **k: rate_called.append(True) or {})

    seen_screen_n = []
    monkeypatch.setattr(rl_job_v1, "rl_step", lambda a_, out_, init_, sha_, dl_, sn_: seen_screen_n.append(sn_) or {"status": "COMPLETE"})

    rc = rl_job_v1._run(a, out)
    assert rc == 0
    assert rate_called == []
    assert seen_screen_n == [17]


def test_batched_rate_chunks_by_sampler_max_rows(tmp_path):
    torch = pytest.importorskip("torch")
    rl_tasks = tmp_path / "tasks.jsonl"
    rl_tasks.write_text(
        "\n".join(json.dumps({"id": f"p{i}", "statement": f"s{i}"}) for i in range(5)) + "\n",
        encoding="utf-8",
    )
    a = SimpleNamespace(rl_tasks=rl_tasks, max_new=16, k=2, device="cpu", sampler_max_rows=4)
    seen_chunks = []

    class _FakeBundle:
        spec = {"block_size": 64}

        @staticmethod
        def codec():
            return SimpleNamespace(encode_prompt=lambda s: [1, 2, 3])

        @staticmethod
        def sample_many(prompts, k, mn, temp, gen):
            seen_chunks.append(len(prompts))
            return []

    rep = rl_job_v1.batched_rate(a, _FakeBundle(), [f"p{i}" for i in range(5)])
    assert rep["prompts"] == 5
    # sampler_max_rows=4, k=2 -> per=2 -> [2, 2, 1]
    assert seen_chunks == [2, 2, 1]


def test_load_init_state_accepts_tied_weights():
    torch = pytest.importorskip("torch")
    import train  # noqa: PLC0415

    class _Tied(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.embed = torch.nn.Embedding(8, 4)
            self.head = torch.nn.Linear(4, 8, bias=False)
            self.head.weight = self.embed.weight

    m = _Tied()
    sd = {"embed.weight": torch.ones(8, 4)}  # head.weight omitted as safetensors does for tied weights
    tied = train.load_init_state(m, sd)
    assert tied == ["head.weight"]
    assert torch.equal(m.head.weight, torch.ones(8, 4))
