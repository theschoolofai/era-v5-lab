"""models/v4_kas.py: V4 (The-School-of-AI/LLM @ 2c18402e) body + KAS v2 head, Lab 5 task 1(b).

The pin and rule-6 tests run anywhere. The model tests need CUDA, fla and the V4 checkout (jobs/fetch_v4.sh);
without them they skip.
"""
from __future__ import annotations

import importlib.util
import subprocess

import pytest
import torch

from models import v4_kas
from models.v4_kas import V4_COMMIT, V4KAS, check_v4_checkout, default_root, explain_no_grad

HAVE_V4 = (default_root() / v4_kas.V4_MODEL_FILE).is_file()
HAVE_FLA = importlib.util.find_spec("fla") is not None
needs_gpu = pytest.mark.skipif(not (torch.cuda.is_available() and HAVE_FLA and HAVE_V4),
                               reason="needs CUDA, flash-linear-attention and the V4 checkout (jobs/fetch_v4.sh)")
SMALL = dict(hidden_size=512, num_layers=4, num_deltanet_layers=3, num_gsa_layers=1, delta_v_heads=4,
             delta_gate_dim=48, gsa_num_heads=2, shared_expert_intermediate_size=256)


def test_missing_checkout_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="fetch_v4.sh"):
        check_v4_checkout(tmp_path)


def test_other_commit_is_refused(tmp_path):
    (tmp_path / v4_kas.V4_MODEL_FILE).parent.mkdir(parents=True)
    (tmp_path / v4_kas.V4_MODEL_FILE).write_text("# not V4\n")
    for cmd in (["init", "-q"], ["add", "."], ["-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "x"]):
        subprocess.run(["git", "-C", str(tmp_path), *cmd], check=True)
    with pytest.raises(RuntimeError, match=V4_COMMIT):
        check_v4_checkout(tmp_path)


@pytest.mark.skipif(not HAVE_V4, reason="needs the V4 checkout (jobs/fetch_v4.sh)")
def test_checkout_is_the_pinned_commit_and_unpatched():
    prov = check_v4_checkout(default_root())
    assert prov["v4_commit"] == V4_COMMIT


def test_rule6_reasons_cover_only_the_known_groups():
    names = ["body.lambda_r_raw", "body.memory_ln.weight", "body.memory_gate_proj.bias",
             "body.layers.0.attn_block.sublayer.b_proj.weight", "body.layers.6.attn_block.sublayer.gk_proj.bias",
             "body.layers.3.attn_block.sublayer.W_Iq.weight", "body.mtp_block.attn.W_Iw.weight",
             "body.layers.7.attn_block.sublayer.gate_bias", "body.mtp_block.attn.gate_bias"]
    explained, unexplained = explain_no_grad(names + ["head.W_out", "body.layers.0.attn_block.sublayer.q_proj.weight"])
    assert sorted(explained) == sorted(names)
    assert unexplained == ["head.W_out", "body.layers.0.attn_block.sublayer.q_proj.weight"]


def test_unknown_shape_key_is_refused():
    class Cfg:
        hidden_size = 1
    with pytest.raises(KeyError, match="not V4 ModelConfig fields"):
        v4_kas.v4_config(Cfg, 8, {"hiden_size": 2})


@needs_gpu
@pytest.mark.parametrize("head", ["kas_v2", "dense"])
def test_loss_and_rule6_on_gpu(head):
    torch.manual_seed(0)
    m = V4KAS(head=head, shape=SMALL).cuda().body_to(torch.bfloat16).train()
    ids = torch.randint(0, 131072, (1, 258), device="cuda")
    _, loss, parts = m(ids)
    assert torch.isfinite(loss) and set(parts) >= {"loss_ntp", "loss_mtp"}
    loss.backward()
    missing = [n for n, p in m.named_parameters() if p.grad is None or not p.grad.ne(0).any()]
    _, unexplained = explain_no_grad(missing)
    assert unexplained == []
    head_params = [n for n, _ in m.named_parameters() if n.startswith("head.") or n.endswith("lm_head.weight")]
    assert head_params and not set(head_params) & set(missing)


@needs_gpu
def test_kas_head_replaces_v4_lm_head():
    m = V4KAS(head="kas_v2", shape=SMALL)
    assert m.body.lm_head is None
    assert {"W_out", "beta", "unigram", "tok_u", "tok_c"} <= {n for n, _ in m.head.named_parameters()}
