"""A MoE layer does the expert work per token that sizing.py's compute count gives the time budget.

configs/config_v1.yaml sets 16 routed experts, 1 shared, top-2. harness/sizing.py counts the training FLOPs per token
("compute") with the top_k routed experts and the shared one, and docs/model_size_working.md builds its 6*N*D column on
that count. Since #521 (TSAI's fast path in week2/model.py, MoE.forward) every routed expert runs on every token in one
batched product, and each token then keeps its top_k results. So the layer computes 17 expert FFNs per token where the
count has 3. At the working note's d_model 4096 and expert width 6144, the layer also keeps four [tokens, experts,
width] tensors for the backward pass (about 403 MB each in bf16 per 2,048-token row) and an fp32 copy of the expert
outputs (about 537 MB).

The test builds one Team 5 MoE layer with config_v1's expert counts at a small width, counts its forward FLOPs with
torch's FlopCounterMode, and compares them per token with twice sizing.py's compute count for that layer (router,
top_k routed experts, shared experts). It allows 1.5 times, for a capacity factor. Either fix passes: run only the
chosen experts, or count every computed expert in sizing.py. The control, with top_k equal to the routed experts,
shows that the two counts agree when no expert's work is dropped. The marked test's counts are taken in setUpClass, so
a broken setup is reported as an error, not as the expected failure.

Failed on main 3d7c3f8f to 83af1b61: the layer did 5.60 times the counted FLOPs per token. Fixed by counting every
computed expert in sizing.py (EXPERTS_RUN "all", option B); the layer still runs every routed expert. If MoE.forward
is changed to run only the chosen experts, set EXPERTS_RUN to "chosen" and this test still applies.

  cd teams/05-architecture/tests && python -m pytest test_moe_compute_matches_sizing.py -q
"""

from pathlib import Path
import sys
import unittest

import torch
from torch.utils.flop_counter import FlopCounterMode
import yaml

TEAM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(TEAM / "harness"))
import sizing  # noqa: E402
from week2.model import MoE  # noqa: E402

WIDTH, HIDDEN, HEADS, KV_HEADS, TOKENS = 64, 96, 4, 2, 256
CAPACITY_SLACK = 1.5


def config_v1_experts():
    """config_v1.yaml's routed experts, shared experts and top_k."""
    settings = yaml.safe_load((TEAM / "configs" / "config_v1.yaml").read_text(encoding="utf8"))["settings"]
    values = {s["key"]: s["value"] for s in settings}
    return values["moe.n_expert"], values["moe.n_shared"], values["moe.top_k"]


def counted_flops_per_token(routed, shared, top_k):
    """Twice sizing.py's training-FLOP count for one MoE layer: the router, top_k routed experts and the shared ones."""
    c = sizing.count(sizing.spec(WIDTH, 1, HEADS, KV_HEADS, HIDDEN, num_experts=routed, num_shared=shared, top_k=top_k))
    g = c["groups"]
    rest = c["total"] - g["router"] - g["experts_routed"] - g["experts_shared"]
    return 2 * (c["compute"] - rest)


def measured_flops_per_token(routed, shared, top_k):
    """Forward FLOPs per token of one MoE layer, as torch's FlopCounterMode counts them."""
    torch.manual_seed(0)
    layer = MoE({"n_embd": WIDTH, "moe": {"ffn_hidden": HIDDEN, "num_experts": routed, "num_shared": shared,
                                            "top_k": top_k, "bias": False}}).eval()
    x = torch.randn(1, TOKENS, WIDTH)
    valid = torch.ones(1, TOKENS, dtype=torch.bool)
    with torch.no_grad(), FlopCounterMode(display=False) as counter:
        layer(x, valid)
    return counter.get_total_flops() / TOKENS


class MoeComputeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.experts = config_v1_experts()
        cls.counted = counted_flops_per_token(*cls.experts)
        cls.measured = measured_flops_per_token(*cls.experts)

    def test_control_with_every_expert_chosen_the_counts_agree(self):
        _, shared, top_k = self.experts
        counted = counted_flops_per_token(top_k, shared, top_k)
        measured = measured_flops_per_token(top_k, shared, top_k)
        self.assertAlmostEqual(measured / counted, 1.0, delta=0.05, msg=f"{measured:,.0f} against {counted:,.0f}")

    def test_the_moe_layer_does_the_expert_work_sizing_counts(self):
        (routed, shared, top_k), counted, measured = self.experts, self.counted, self.measured
        self.assertLessEqual(
            measured, CAPACITY_SLACK * counted,
            f"one MoE layer ({routed} routed, {shared} shared, top-{top_k}) does {measured / counted:.2f} times the "
            f"forward FLOPs per token that sizing.py's compute count gives it ({measured:,.0f} against {counted:,.0f})",
        )


if __name__ == "__main__":
    unittest.main()
