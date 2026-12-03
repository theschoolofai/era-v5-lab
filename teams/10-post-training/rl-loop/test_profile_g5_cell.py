"""CPU tests of profile_g5_cell.py with a fake bundle (no checkpoint): python -m pytest teams/10-post-training/rl-loop/test_profile_g5_cell.py -v"""
import json
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent))
import profile_g5_cell as pg  # noqa: E402


class Block(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.n1, self.attn, self.moe = nn.LayerNorm(d), nn.Linear(d, d), nn.Linear(d, d)

    def forward(self, x):
        return x + self.moe(self.n1(self.attn(x)))


class TinyModel(nn.Module):
    def __init__(self, d=16, v=64, n=2):
        super().__init__()
        self.embedding, self.blocks, self.norm, self.head = nn.Embedding(v, d), nn.ModuleList(Block(d) for _ in range(n)), nn.LayerNorm(d), nn.Linear(d, v)

    def forward(self, ids):
        x = self.embedding(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm(x))


class FakeBundle:
    """Bundle.sample's interface: greedy, batch 1; kv_cache only changes how much it recomputes."""
    device, spec, kv_cache = "cpu", {"block_size": 4096}, False

    def __init__(self):
        self.model = TinyModel().eval()
        self.calls = []

    def encode_generation_prefix(self, messages, effort):
        text = messages[0]["content"]
        return [1 + (ord(c) % 60) for c in text][:2000]

    @torch.no_grad()
    def sample(self, prompt, k, max_new, temperature, generator, stop_ids=None):
        self.calls.append(self.kv_cache)
        seq = torch.tensor([prompt])
        for _ in range(max_new):
            window = seq[:, -1:] if self.kv_cache else seq
            nxt = self.model(window)[:, -1].argmax(-1)
            seq = torch.cat([seq, nxt[:, None]], 1)
        return seq, torch.ones(1, max_new, dtype=torch.bool), ["length"]


def test_the_cell_prompt_reaches_the_asked_length_and_is_a_chat_template_prefix():
    ids = pg.cell_ids(FakeBundle(), 300)
    assert len(ids) >= 300


def test_both_paths_run_with_the_kv_cache_switched_and_restored():
    b = FakeBundle()
    r = pg.run(b, "cpu", prompt_tokens=100, cap=12, profile_steps=6, warmup=1)
    assert set(r["paths"]) == {"no_cache", "kv_cache"} and b.kv_cache is False
    assert set(b.calls) == {False, True}
    for p in r["paths"].values():
        c = p["cell"]
        assert c["generated_tokens"] == 12 and c["tok_per_s"] > 0 and c["ms_per_token"] > 0
        assert p["trace"]["steps"] == 6 and p["trace"]["bound"] == "CPU run: all time is host time"


def test_the_trace_attributes_time_to_the_model_parts_and_lists_the_top_ops():
    r = pg.run(FakeBundle(), "cpu", prompt_tokens=100, cap=8, profile_steps=6, warmup=0)
    t = r["paths"]["no_cache"]["trace"]
    assert {"embedding", "attention", "moe", "norm", "head"} <= set(t["parts"])
    assert t["parts"]["attention"]["calls"] == 2 * 6                      # two blocks, six steps
    assert len(t["top_by_host"]) == 10 and t["top_by_host"][0]["host_ms_per_token"] >= t["top_by_host"][-1]["host_ms_per_token"]
    assert t["kernel_launches_per_token"] == 0                              # no CUDA events on a CPU run


def test_hooks_are_removed_after_a_trace():
    b = FakeBundle()
    pg.trace(b, [1, 2, 3, 4], 3, "cpu")
    assert all(not m._forward_hooks and not m._forward_pre_hooks for m in b.model.modules())


def test_part_names_follow_the_g5_module_names():
    assert [pg.part_of(n) for n in ("embedding", "blocks.0.attn", "blocks.0.moe", "blocks.3.n1", "norm", "head")] == ["embedding", "attention", "moe", "norm", "norm", "head"]
    assert pg.part_of("blocks.0") is None


def test_a_prompt_that_does_not_fit_is_refused():
    b = FakeBundle(); b.spec = {"block_size": 50}
    with pytest.raises(SystemExit, match="exceeds block_size"):
        pg.run(b, "cpu", prompt_tokens=100, cap=20, profile_steps=4)


def test_the_report_has_no_hardware_name_and_no_prompt_text(tmp_path):
    r = pg.run(FakeBundle(), "cpu", prompt_tokens=100, cap=8, profile_steps=4, warmup=0)
    text = pg.to_markdown(r) + json.dumps(r)
    assert r["hardware"] == "CPU" and pg.SENTENCE not in text and "No_cache" not in text
    assert "| no_cache |" in pg.to_markdown(r) and "| kv_cache |" in pg.to_markdown(r)
