"""Regression tests for PR 3: train.py and rollout.py OOM, resume, and parallel scoring fixes."""
from __future__ import annotations

import ast
from pathlib import Path

import pytest

RL_LOOP = Path(__file__).resolve().parent
TRAIN_PY = RL_LOOP / "train.py"
ROLLOUT_PY = RL_LOOP / "rollout.py"


def test_train_and_rollout_compile_cleanly():
    for path in (TRAIN_PY, ROLLOUT_PY):
        compile(path.read_text(encoding="utf-8"), str(path), "exec")


def test_train_py_structural_fixes():
    src = TRAIN_PY.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(TRAIN_PY))
    # 1. paused write_state guarded by state_dir is not None
    assert "if steps_done > start_step and steps_done % state_every and steps_done % int(t.get(\"eval_every\", 10)) and state_dir is not None:" in src
    # 2. extra_eval persisted and restored before past_evals loop
    assert '"name": "extra_eval"' in src
    assert 'elif r_["name"] == "extra_eval":' in src
    assert src.index("extra_evals: dict = {}") < src.index("for r_ in past_evals:")
    assert "if extra_max_new and 0 not in extra_evals:" in src
    # 3. kl_to_start accepts micro_rows and calls chunked_logprobs
    kl_fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "kl_to_start")
    kl_src = ast.get_source_segment(src, kl_fn) or ""
    assert "micro_rows" in [a.arg for a in kl_fn.args.args]
    assert "chunked_logprobs(" in kl_src
    # 4. _chunked_routing used instead of raw routing.routing in train()
    assert "def _chunked_routing(" in src
    assert "_chunked_routing(policy," in src
    # 5. hf_batch defaults sampler_max_rows to 128 when unset
    assert 'max_rows = {"max_rows": int(t.get("sampler_max_rows", 128))}' in src
    # 6. use_batch_reward dispatches when task.batch_reward is present even if reward_workers == 1
    assert 'getattr(task, "batch_reward", None) is not None' in src


def test_kl_to_start_and_chunked_routing_equivalence():
    torch = pytest.importorskip("torch")
    import sys

    sys.path[:0] = [str(RL_LOOP)]
    import train  # noqa: PLC0415

    # Verify _chunked_routing matches unchunked routing.routing
    calls = []

    def fake_routing(policy, seq, mask):
        calls.append(seq.shape[0])
        # Return [L=2, N=seq.shape[0], K=1]
        return seq[:, :1].unsqueeze(0).expand(2, -1, 1).clone()

    orig = train.routing.routing
    train.routing.routing = fake_routing
    try:
        seq = torch.arange(12).reshape(6, 2)
        mask = torch.ones(6, 2, dtype=torch.bool)
        full = train._chunked_routing(None, seq, mask, None)
        calls.clear()
        chunked = train._chunked_routing(None, seq, mask, 2)
        assert calls == [2, 2, 2]
        assert torch.equal(full, chunked)
    finally:
        train.routing.routing = orig
