"""AdamW on routed MoE experts warns (#1885); the adamw default itself is unchanged.

    python -m pytest capstone/test_adamw_expert_warning.py -q
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
from torch import nn  # noqa: E402

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
sys.path.insert(0, str(HERE))
import adamw_expert_warning as aew  # noqa: E402


class _Expert(nn.Module):
    def __init__(self, w=4, h=6):
        super().__init__()
        self.gate, self.up, self.down = nn.Linear(w, h, bias=False), nn.Linear(w, h, bias=False), nn.Linear(h, w, bias=False)


class _HarnessMoE(nn.Module):
    """Names as harness/week2 MoE: router, experts.<i>.{gate,up,down}, shared.<i>.{gate,up,down}."""
    def __init__(self, e=3):
        super().__init__()
        self.router = nn.Linear(4, e, bias=False)
        self.experts = nn.ModuleList(_Expert() for _ in range(e))
        self.shared = nn.ModuleList([_Expert()])


class _Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attn = nn.Linear(4, 4)
        self.moe = _HarnessMoE()


class _LM(nn.Module):
    def __init__(self):
        super().__init__()
        self.blocks = nn.ModuleList([_Block(), _Block()])


def test_adamw_on_harness_experts_warns_and_counts_only_routed_experts():
    lm = _LM()
    with pytest.warns(aew.AdamWIdleExpertWarning, match="hybrid_muon"):
        n = aew.warn_if_adamw_on_experts(lm.named_parameters(), "adamw")
    assert n == 2 * 3 * 3  # 2 layers x 3 routed experts x gate/up/down; router and shared experts do not count
    names = aew.routed_expert_names(lm.named_parameters())
    assert all(".moe.experts." in x for x in names)
    assert not any(".router." in x or ".shared." in x for x in names)


def test_hybrid_muon_never_warns():
    with warnings.catch_warnings():
        warnings.simplefilter("error", aew.AdamWIdleExpertWarning)
        assert aew.warn_if_adamw_on_experts(_LM().named_parameters(), "hybrid_muon") == 0


def test_frozen_experts_and_dense_models_do_not_warn():
    lm = _LM()
    for n, p in lm.named_parameters():
        if ".experts." in n:
            p.requires_grad_(False)
    dense = nn.Sequential(nn.Linear(4, 4), nn.Linear(4, 2))
    with warnings.catch_warnings():
        warnings.simplefilter("error", aew.AdamWIdleExpertWarning)
        assert aew.warn_if_adamw_on_experts(lm.named_parameters(), "adamw") == 0
        assert aew.warn_if_adamw_on_experts(dense.named_parameters(), "adamw") == 0


def test_production_expert_stacks_warn_under_adamw():
    names = ["blocks.0.moe.W_gate", "blocks.0.moe.W_up", "blocks.0.moe.W_down", "blocks.0.moe.router.gate.weight",
             "blocks.0.moe.shared.0.gate.weight"]
    params = [(n, nn.Parameter(torch.zeros(2, 2, 2) if n.endswith(("W_gate", "W_up", "W_down")) else torch.zeros(2, 2)))
              for n in names]
    with pytest.warns(aew.AdamWIdleExpertWarning):
        assert aew.warn_if_adamw_on_experts(params, "adamw") == 3
    src = (TEAM10.parent / "05-architecture" / "production" / "router_mtp.py").read_text(encoding="utf-8")
    for stack in ("self.W_gate", "self.W_up", "self.W_down"):
        assert stack in src  # the production names the pattern follows are still Team 5's


@pytest.mark.parametrize("trainer", ["capstone/sft_g5.py", "sft/bench/train.py", "rl-loop/train.py"])
def test_each_trainer_calls_the_warning_and_keeps_the_adamw_default(trainer):
    src = (TEAM10 / trainer).read_text(encoding="utf-8")
    assert "aew.warn_if_adamw_on_experts(" in src
    assert '"adamw"' in src  # the default stays; only a warning is added


# --- the job wrappers pass the optimizer through; the default output is unchanged ---------------------------------

import argparse  # noqa: E402

import yaml  # noqa: E402

import rl_job_v1  # noqa: E402
import sft_g5  # noqa: E402
import sft_job_v1  # noqa: E402

SFT_BASE = ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", "b", "--heldout", "h",
            "--eval-batch-tokens", "64", "--packs", "p", "--steps", "300", "--device", "cpu", "--out", "x"]
RL_BASE = ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", "b", "--rl-tasks", "cc.jsonl",
           "--train-pool", "tp", "--heldout-pool", "hp", "--device", "cpu"]


def _sft_cmd(*extra):
    a = sft_job_v1.parse_args([*SFT_BASE, *extra])
    return sft_job_v1.sft_cmd(a, Path("c.yaml"), Path("rows.jsonl"), Path("dev.jsonl"), Path("o"), 300, False)


def test_sft_job_default_command_has_no_optimizer_flag_and_hybrid_muon_reaches_sft_g5():
    plain = _sft_cmd()
    assert "--optimizer" not in plain and "--muon-lr" not in plain  # the default command is the same as before
    muon = _sft_cmd("--optimizer", "hybrid_muon", "--muon-lr", "0.0002")
    assert muon[muon.index("--optimizer") + 1] == "hybrid_muon" and muon[muon.index("--muon-lr") + 1] == "0.0002"
    g = sft_g5.parse_args(muon[2:])  # sft_g5.py accepts exactly what the wrapper writes
    assert (g.optimizer, g.muon_lr) == ("hybrid_muon", 0.0002)
    assert [x for x in muon if x not in ("--optimizer", "hybrid_muon", "--muon-lr", "0.0002")] == plain


def test_rl_job_default_config_has_no_optimizer_key_and_hybrid_muon_reaches_train(tmp_path):
    def cfg(*extra):
        a = rl_job_v1.parse_args([*RL_BASE, "--out", str(tmp_path), *extra])
        return yaml.safe_load(rl_job_v1.write_train_config(a, tmp_path, None, None, 1234.0, 64).read_text())["train"]
    plain = cfg()
    assert "optimizer" not in plain and "muon_lr" not in plain  # train.py's adamw default, as before
    muon = cfg("--optimizer", "hybrid_muon", "--muon-lr", "0.0002")
    assert (muon.pop("optimizer"), muon.pop("muon_lr")) == ("hybrid_muon", 0.0002)
    assert muon == plain
