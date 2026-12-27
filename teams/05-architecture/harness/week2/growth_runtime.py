"""Explicit DT3 runtime; the shared lab MoE.forward remains byte-for-byte main.

Derived from main #892's MoE forward, with family selection and diagnostics.
Only growth workflows activate this subclass; checkpoints serialize state_dict,
not the runtime class, so default model reconstruction stays on the lab class.
"""
import hashlib
import inspect
from functools import lru_cache
import torch
from torch.nn import functional as F
from .model import MoE

# MoE.forward as reviewed against GrowthMoE.forward below. Updated for #1997 A2: main gained the opt-in
# dispatch "per_expert" branch; the loop path GrowthMoE copies is unchanged, and the growth runtime refuses per_expert.
BASE_FORWARD_SHA256 = "8d068b750712045e5a0e2bc9116eb85d12383da24e692bf988057cbfcc196d1f"


class GrowthMoE(MoE):
    def forward(self, x, valid):
        shape = x.shape
        flat = x.reshape(-1, shape[-1])
        active = valid.reshape(-1)
        if self.keep_drift_inputs and self.training:
            real = flat[active].detach()
            self.drift_inputs = real[: self.DRIFT_SAMPLE].float().clone()
        with torch.autocast(device_type=x.device.type, enabled=False):
            logits = F.linear(flat.float(), self.router.weight.float())
            scores = logits.softmax(-1)
        if self.route_sample and self.training:
            # A4: experts drawn in proportion to the router probabilities, without replacement. The bias is not
            # used for the choice in the window (it keeps updating from the load); gates stay the probabilities.
            weights = scores.detach()
            if self.route_sample_bias:
                # Probability plus bias, as the choice outside the window; a negative sum gets a tiny weight.
                weights = (weights + self.router_bias.to(weights.dtype)).clamp_min(1e-9)
            if getattr(self, "family_distinct", False):
                from .growth_family_routing import sample_distinct_families
                choice = sample_distinct_families(weights, self.topk, self._growth_parent_map)
            else:
                choice = torch.multinomial(weights, self.topk, replacement=False)
            gates = scores.gather(-1, choice)
        elif self.balance_gamma != 0.0:
            # Bias changes which experts are chosen. The gate values stay the unbiased softmax.
            choice = (scores.detach() + self.router_bias.to(scores.dtype)).topk(self.topk, dim=-1).indices
            gates = scores.gather(-1, choice)
        else:
            gates, choice = scores.topk(self.topk, dim=-1)
        if self.aux_weight != 0.0 and self.training:
            # A5: Switch Transformer load-balancing loss, E * sum_i f_i * P_i over real tokens, where f_i is expert
            # i's share of the top-k choices and P_i its mean router probability. Equals 1 when perfectly even.
            picked = torch.zeros_like(scores).scatter(-1, choice, 1.0) * active[:, None]
            n = active.sum().clamp(min=1)
            f = picked.sum(0) / (n * self.topk)
            p = (scores * active[:, None]).sum(0) / n
            self.aux_loss = scores.shape[-1] * (f.detach() * p).sum()
        if self.balance_gamma != 0.0 and self.training:
            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(-1, choice, True)
            counts = (selected & active[:, None]).sum(dim=0)
            self._balance_load = counts if self._balance_load is None else self._balance_load + counts
        if self.expert_load is not None and self.training:
            selected = torch.zeros_like(scores, dtype=torch.bool)
            selected.scatter_(-1, choice, True)
            self.expert_load.add_((selected & active[:, None]).sum(dim=0))
            if getattr(self, "_growth_parent_map", None) is not None:
                from .growth_diagnostics import family_counts
                current = family_counts(choice, active, self._growth_parent_map)
                previous = getattr(self, "_growth_family_stats", None)
                self._growth_family_stats = current if previous is None else tuple(a+b for a,b in zip(previous,current))
        if self.gate_over_chosen:
            gates = logits.gather(-1, choice).softmax(-1)  # A7x: equal to the line below, exact zeros for unchosen rows
        else:
            gates = gates / gates.sum(-1, keepdim=True)
        output = torch.zeros_like(flat)
        # Execution-only fast path (TSAI): every expert runs on every token in one batched product, then each
        # token keeps only its selected experts with their normalised gates. Same value as the loop below,
        # with no data-dependent shapes and no host synchronisation. Padding rows get gate 0.
        gate_dense = torch.zeros_like(scores).scatter(-1, choice, gates) * active[:, None]
        Wg = torch.stack([e.gate.weight for e in self.experts])   # [E, h, w]
        Wu = torch.stack([e.up.weight for e in self.experts])
        Wd = torch.stack([e.down.weight for e in self.experts])   # [E, w, h]
        dt = flat.dtype
        if torch.is_autocast_enabled():
            dt = torch.get_autocast_dtype("cuda")
        xe = flat.to(dt)
        hg = torch.einsum("td,ehd->teh", xe, Wg.to(dt))
        hu = torch.einsum("td,ehd->teh", xe, Wu.to(dt))
        y = torch.einsum("teh,edh->ted", F.silu(hg) * hu, Wd.to(dt))
        output = torch.einsum("te,ted->td", gate_dense.float(), y.float()).to(flat.dtype)
        for expert in self.shared:
            output = output + expert(flat) * active[:, None]
        return output.reshape(shape)


@lru_cache(maxsize=None)
def _verify_base_forward(forward):
    if hashlib.sha256(inspect.getsource(forward).encode()).hexdigest() != BASE_FORWARD_SHA256:
        raise ValueError("Main MoE.forward changed; review the explicit growth runtime before enabling it")


def enable_growth_runtime(moe):
    """Change runtime behavior explicitly without creating parameters or buffers."""
    if type(moe) is GrowthMoE:
        return moe
    if type(moe) is not MoE or "forward" in moe.__dict__:
        raise ValueError("Growth runtime requires the unmodified lab MoE instance; do not compose route-replay overrides")
    _verify_base_forward(MoE.forward)
    if getattr(moe, "dispatch", "loop") != "loop":
        raise ValueError(f"Growth runtime copies the loop dispatch only; model.moe.dispatch is {moe.dispatch!r}")
    moe.__class__ = GrowthMoE
    return moe
