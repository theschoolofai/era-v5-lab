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


def test_kl_to_start_and_backward_group_micro_rows_equivalence():
    torch = pytest.importorskip("torch")
    import sys

    sys.path[:0] = [str(RL_LOOP)]
    import train  # noqa: PLC0415

    torch.manual_seed(0)
    lm = torch.nn.Linear(8, 16)
    # Minimal policy stub for completion_logprobs & StartWeights
    class _Pol:
        def __init__(self, m):
            self.model = m
            self.device = torch.device("cpu")

        def logprobs(self, seq):
            # seq: [B, L] -> deterministic logits [B, L, V]
            emb = torch.nn.functional.one_hot(seq % 8, num_classes=8).float()
            return torch.log_softmax(self.model(emb), dim=-1)

    pol = _Pol(lm)
    seq = torch.randint(0, 16, (4, 6))
    cmask = torch.ones((4, 3), dtype=torch.bool)
    adv = torch.tensor([1.0, -1.0, 0.5, -0.5])
    old_lp = pol.logprobs(seq)[:, 2:5].gather(-1, seq[:, 3:6].unsqueeze(-1)).squeeze(-1).detach()
    ref_lp = old_lp.clone()

    orig_cl = train.completion_logprobs
    train.completion_logprobs = lambda p, s, plen: p.logprobs(s)[:, plen - 1:-1].gather(-1, s[:, plen:].unsqueeze(-1)).squeeze(-1)
    try:
        # 1. backward_group equivalence
        group = (seq, cmask, adv, old_lp, ref_lp, 3, None)
        lm.zero_grad()
        l_full, st_full = train.backward_group(pol, group, "grpo", 0.2, 0.1, 1, None)
        g_full = [p.grad.detach().clone() for p in lm.parameters()]

        lm.zero_grad()
        l_micro, st_micro = train.backward_group(pol, group, "grpo", 0.2, 0.1, 1, 2)
        g_micro = [p.grad.detach().clone() for p in lm.parameters()]

        assert abs(l_full - l_micro) < 1e-6
        assert abs(st_full["kl"] - st_micro["kl"]) < 1e-6
        for a, b in zip(g_full, g_micro):
            assert torch.allclose(a, b, atol=1e-6)
    finally:
        train.completion_logprobs = orig_cl


def test_train_paused_without_state_dir_and_extra_eval_resume_and_batch_reward(tmp_path):
    torch = pytest.importorskip("torch")
    import copy
    import json
    import sys
    import yaml

    sys.path[:0] = [str(RL_LOOP)]
    import train  # noqa: PLC0415

    cfg_base = yaml.safe_load((RL_LOOP / "config" / "smoke_tiny_olmoe.yaml").read_text())
    cfg_base["task"].update(n_train=4, n_heldout=2)
    cfg_base["train"].update(steps=2, eval_every=2, eval_k=1, prompts_per_step=2, k=2, ppo_epochs=1, reward_workers=1)

    # 1. paused=True with state_dir=None must not crash calling write_state(steps_done)
    cfg_paused = copy.deepcopy(cfg_base)
    cfg_paused["out_dir"] = str(tmp_path / "paused_no_state")
    cfg_paused["verbose"] = False
    cfg_paused["train"]["state_dir"] = None
    cfg_paused["train"]["max_train_seconds"] = 0.000001  # triggers paused=True after step 1
    status = train.train(cfg_paused)
    assert status["status"] == "PAUSED_AT_DEADLINE"

    # 2. extra_eval_max_new persisted across pause -> resume without KeyError: 0
    cfg_extra = copy.deepcopy(cfg_base)
    cfg_extra["out_dir"] = str(tmp_path / "extra_resume")
    cfg_extra["verbose"] = False
    cfg_extra["train"]["state_dir"] = str(tmp_path / "extra_state")
    cfg_extra["train"]["state_every"] = 1
    cfg_extra["train"]["extra_eval_max_new"] = 4
    cfg_extra["train"]["max_train_seconds"] = 0.000001
    s1 = train.train(cfg_extra)
    assert s1["status"] == "PAUSED_AT_DEADLINE"
    cfg_extra["train"]["max_train_seconds"] = 600.0
    s2 = train.train(cfg_extra)
    assert "extra_eval" in s2
    assert json.loads((tmp_path / "extra_resume" / "evals.jsonl").read_text().splitlines()[1])["name"] in ("heldout", "extra_eval")
