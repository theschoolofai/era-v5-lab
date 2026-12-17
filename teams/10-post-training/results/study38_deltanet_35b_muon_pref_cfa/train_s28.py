"""Study 28: Exact 3:1 Gated DeltaNet + Full Attention + 256E + Gated Shared Expert Muon-only RLVR.

External surrogate: ``Qwen/Qwen3.6-35B-A3B`` (``Qwen3_5MoeForConditionalGeneration``,
30 ``linear_attention`` + 10 ``full_attention`` layers, 256 routed experts + gated
shared expert). 100% Muon-only RLVR (0 AdamW states) with:

* resumable per-arm checkpoints before held-out eval,
* paired 10,000-resample problem-cluster bootstrap,
* online mixed-difficulty prompt qualification (``0 < passes < K``),
* per-partition ``in_proj_qkv`` MuonH + CISPO ``[0.8, 1.2]`` + top-k=128 score
  centering (Arm 5),
* saturation guard: a >=90% ``Base_36B`` pass@1 stops training cleanly.

DeltaNet rollout uses native HF generation (``use_cache=True``, i.e. DynamicCache
for the hybrid cache) -- deliberately *not* the Study 11 ``decode_context`` /
StaticCache path, which is specific to the older Qwen3-MoE models.
"""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from transformers import (
    AutoTokenizer,
    LogitsProcessorList,
    Qwen3_5MoeConfig,
    Qwen3_5MoeForConditionalGeneration,
    Qwen3_5MoeTextConfig,
    Qwen3_5MoeVisionConfig,
)

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
for _candidate in (
    HERE.parent / "study28_qwen36_35b_deltanet_muon_rlvr",
    HERE.parent / "olmoe_study7_repro",
    HERE.parent.parent / "rl-loop",
    HERE.parent.parent / "rl-data",
    HERE.parent.parent / "capstone",
):
    if _candidate.is_dir() and str(_candidate) not in sys.path:
        sys.path.append(str(_candidate))

from muon_learner_s28 import MuonLearner36B, decoder_layers
from recovery import Checkpoint, prepare
from grpo import advantages, tis_weights
from rollout import completion_mask
from s7_capture import LPCapture
from s8_capture import Batch, RolloutCapture, collected, teacher_routes
from study_io import PINS, digest, json_bytes, validate_harvest, verify, write_report

MODEL_REPO = "Qwen/Qwen3.6-35B-A3B"
MODEL_REV = "345d467b117d1fd5eda9b879a5988de9ae5f47a7"

SEED = 7777
STEPS = 4
K = 4
PPS = 8
TEMPERATURE = 0.6
MAX_NEW = 768
EVAL_ROWS_36B = 64
EVAL_CHUNK_PROMPTS = 32
SCHEME = "BF16"
TOPK_SC = 128
PROFILE = "f20201351h"
VOLUME_NAME = "g10-study28-qwen36-35b-deltanet-vol"
APP_NAME = "g10-study28-qwen36-35b-deltanet-20261209"
STOP_SECONDS = 1240
SOFT_STOP_SECONDS = 1180
CAP_USD = 2.60
ARMS = (
    "Base_36B",
    "Muon_Unfilt_FreezeShared_TIS_36B",
    "Muon_Filt_FreezeShared_TIS_36B",
    "Muon_Filt_WithShared_TIS_36B",
    "MuonH_Part_Filt_FreezeShared_CISPO_SC_36B",
)
ARM_CONFIGS = {
    "Base_36B": {"muon_lr": 0.0, "use_muonh": False, "freeze_shared": True, "partition_qkv": False,
                 "filter_mixed": False, "loss_type": "tis", "use_sc": False},
    "Muon_Unfilt_FreezeShared_TIS_36B": {"muon_lr": 1e-4, "use_muonh": False, "freeze_shared": True,
                                         "partition_qkv": False, "filter_mixed": False,
                                         "loss_type": "tis", "use_sc": False},
    "Muon_Filt_FreezeShared_TIS_36B": {"muon_lr": 1e-4, "use_muonh": False, "freeze_shared": True,
                                       "partition_qkv": False, "filter_mixed": True,
                                       "loss_type": "tis", "use_sc": False},
    "Muon_Filt_WithShared_TIS_36B": {"muon_lr": 1e-4, "use_muonh": False, "freeze_shared": False,
                                     "partition_qkv": False, "filter_mixed": True,
                                     "loss_type": "tis", "use_sc": False},
    "MuonH_Part_Filt_FreezeShared_CISPO_SC_36B": {"muon_lr": 5e-5, "use_muonh": True,
                                                  "freeze_shared": True, "partition_qkv": True,
                                                  "filter_mixed": True, "loss_type": "cispo",
                                                  "use_sc": True},
}
REPORTS = frozenset(f"{name}.json" for name in (*ARMS, "paired", "progress", "run"))
MANIFEST = "SHA256SUMS.txt"


class StudyStop(RuntimeError):
    pass


class FP32LMHead(torch.nn.Module):
    """FP32 ``lm_head`` wrapper: BF16 hidden states never meet an FP32 weight raw.

    HF ``Qwen3_5MoeForConditionalGeneration.forward`` calls ``lm_head(hidden)``,
    so merely casting ``lm_head.weight`` to FP32 would make ``F.linear`` raise a
    dtype mismatch on BF16 hidden states. This wrapper casts *both* operands to
    FP32, guaranteeing FP32 logits with zero dtype crashes. The wrapped weight
    is shared with the original linear (no copy, no extra parameters).
    """

    def __init__(self, linear: torch.nn.Module):
        super().__init__()
        self.weight = linear.weight
        self.bias = linear.bias

    def forward(self, x):
        return F.linear(
            x.float(),
            self.weight.float(),
            None if self.bias is None else self.bias.float(),
        )


def install_fp32_lm_head(model) -> FP32LMHead:
    """Replace ``model.lm_head`` with a frozen :class:`FP32LMHead`.

    Storage is cast to FP32 when it is not tied to the embedding matrix. When
    tied, storage stays in the model dtype (casting it would silently change
    the embedding dtype too); the wrapper still casts on the fly, so logits
    are FP32 either way.
    """
    wrapper = FP32LMHead(model.lm_head)
    model.lm_head = wrapper
    for param in wrapper.parameters():
        param.requires_grad_(False)
    embed_weight = None
    try:
        embed_weight = model.model.language_model.embed_tokens.weight
    except AttributeError:
        embed_weight = None
    if embed_weight is None or wrapper.weight.data_ptr() != embed_weight.data_ptr():
        with torch.no_grad():
            wrapper.weight.data = wrapper.weight.data.to(torch.float32)
            if wrapper.bias is not None:
                wrapper.bias.data = wrapper.bias.data.to(torch.float32)
    return wrapper


class TinyStubTokenizer:
    """Deterministic stand-in tokenizer for the tiny dry model (vocab 256)."""

    eos_token_id = 250
    pad_token_id = 250
    vocab_size = 256

    def apply_chat_template(self, messages, add_generation_prompt=True, tokenize=True, **kwargs):
        digest_bytes = hashlib.sha256(repr(messages).encode()).digest()
        return [b % 250 for b in digest_bytes[:8]]

    def batch_decode(self, batch, skip_special_tokens=True):
        return [""] * len(batch)

    def decode(self, ids, skip_special_tokens=True):
        return ""


def _force_reference_delta_kernels():
    """Restore reference PyTorch DeltaNet kernels in the modeling module globals.

    Transformers binds the FLA implementation at import time when
    ``flash-linear-attention`` is installed (``use_kernel_func_from_hub_with_fallback``).
    FLA kernels are Triton/CUDA kernels: on a CPU-only host (local dev and the
    exact-image CPU smoke) Triton has no active driver and the tiny dry model
    crashes. The decorator chain keeps the reference implementation as
    ``__wrapped__``; unwrapping to the transformers-defined function restores
    the pure-PyTorch fallback. Only used for the CPU dry model -- the real
    CUDA load keeps the FLA kernels.
    """
    import transformers.models.qwen3_5_moe.modeling_qwen3_5_moe as modeling

    for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule",
                 "causal_conv1d_fn", "causal_conv1d_update"):
        fn = getattr(modeling, name, None)
        if fn is None:
            continue
        seen = set()
        while hasattr(fn, "__wrapped__") and fn.__wrapped__ is not fn and id(fn) not in seen:
            seen.add(id(fn))
            candidate = fn.__wrapped__
            if getattr(candidate, "__module__", "").startswith("transformers.models.qwen3_5_moe"):
                fn = candidate
                break
            fn = candidate
        if getattr(fn, "__module__", "").startswith("transformers.models.qwen3_5_moe"):
            setattr(modeling, name, fn)


def make_policy_36b(weights, dry=False):
    """Build the (model, tokenizer, routers) triple for Qwen3.6-35B-A3B.

    ``dry=True`` builds a tiny 4-layer ``Qwen3_5MoeForConditionalGeneration``
    (3 ``linear_attention`` + 1 ``full_attention``) on CPU.
    ``dry=False`` loads the pinned 35.95B checkpoint offline on CUDA.
    """
    if dry:
        _force_reference_delta_kernels()
        torch.manual_seed(0)
        text_config = Qwen3_5MoeTextConfig(
            num_hidden_layers=4,
            layer_types=["linear_attention"] * 3 + ["full_attention"],
            hidden_size=64,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=16,
            intermediate_size=128,
            max_position_embeddings=512,
            num_experts=8,
            num_experts_per_tok=2,
            moe_intermediate_size=32,
            shared_expert_intermediate_size=32,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=16,
            linear_value_head_dim=16,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            vocab_size=256,
            eos_token_id=250,
            pad_token_id=250,
        )
        vision_config = Qwen3_5MoeVisionConfig(
            depth=1, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=64
        )
        model = Qwen3_5MoeForConditionalGeneration(
            Qwen3_5MoeConfig(text_config=text_config, vision_config=vision_config)
        ).to(torch.bfloat16)
        tokenizer = TinyStubTokenizer()
    else:
        model = Qwen3_5MoeForConditionalGeneration.from_pretrained(
            weights, dtype=torch.bfloat16, device_map={"": "cuda:0"},
            local_files_only=True, trust_remote_code=False, use_safetensors=True,
            experts_implementation="grouped_mm", attn_implementation="sdpa",
        )
        tokenizer = AutoTokenizer.from_pretrained(weights, local_files_only=True)
        if getattr(tokenizer, "pad_token_id", None) is None:
            tokenizer.pad_token = tokenizer.eos_token
    model.eval()
    install_fp32_lm_head(model)
    # Native HF DynamicCache via generate(use_cache=True): no StaticCache, no
    # Study-11 decode_context patching for this DeltaNet hybrid.
    routers = [layer.mlp.gate for layer in decoder_layers(model)]
    for router in routers:
        # Qwen3_5MoeTopKRouter always renormalises its top-k routing weights
        # (values /= sum), i.e. norm_topk_prob semantics. The attribute is
        # what the upstream teacher_routes replay contract reads.
        router.norm_topk_prob = True
    expected_routers = 4 if dry else 40
    if len(routers) != expected_routers:
        raise ValueError(f"expected {expected_routers} routers, got {len(routers)}")
    return model, tokenizer, routers


def _apply_chat_template(tokenizer, messages):
    try:
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True,
            return_dict=False, enable_thinking=False,
        )
    except TypeError:
        # Stand-in / older templates do not accept enable_thinking.
        return tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, tokenize=True, return_dict=False
        )


def tokenize(tokenizer, data):
    out = []
    for row in data:
        messages = [
            {"role": "system", "content": "Solve the programming problem in Python 3. "
             "Read from standard input and write to standard output. Put the complete program in a Python code fence."},
            {"role": "user", "content": row["text"]},
        ]
        tokens = _apply_chat_template(tokenizer, messages)
        if hasattr(tokens, "input_ids"):
            tokens = tokens["input_ids"]
        if tokens and isinstance(tokens[0], (list, tuple)):
            tokens = tokens[0]
        out.append((row["id"], [int(t) for t in tokens]))
    return out


def matched_order(data, step, *, seed=SEED):
    return random.Random(seed + step).sample(data, PPS)


class DetailedVerifier:
    """Isolated stdio scorer subprocess (verify_s19 labels), closing() compatible."""

    def __init__(self, root, private_paths):
        script = HERE / "verify_s19.py"
        if not script.is_file():
            script = HERE.parent / "study19_esrl_moe_rlvr" / "verify_s19.py"
        self.process = subprocess.Popen(
            [sys.executable, str(script), str(root / "cc.jsonl"),
             os.pathsep.join(map(str, private_paths))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        if self.process.stdout.readline().strip() != "READY":
            self.close()
            raise RuntimeError("isolated scorer did not start")

    def score(self, ids, texts):
        self.process.stdin.write(json.dumps(list(zip(ids, texts, strict=True))) + "\n")
        self.process.stdin.flush()
        reply = self.process.stdout.readline()
        if not reply:
            raise RuntimeError("isolated scorer exited")
        return json.loads(reply)

    def close(self):
        if self.process.poll() is None:
            self.process.stdin.close()
            try:
                self.process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        self.process.stdout.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


class TemperedCapture(LPCapture):
    def __init__(self, temperature=TEMPERATURE):
        super().__init__()
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        super().__call__(input_ids, scores / self.temperature)
        return scores


def token_loss(lp, old, adv, valid, tis, denominator):
    """PPO-clipped token loss with TIS weights (Study 17 ``rdc.token_loss`` contract)."""
    ratio = torch.where(valid, lp - old, 0.0).exp()
    clipped = ratio.clamp(0.8, 1.2)
    raw = ratio * adv[:, None]
    bounded = clipped * adv[:, None]
    loss = -torch.where(valid, torch.minimum(raw, bounded) * tis, 0.0).sum() / denominator
    return loss, ((raw > bounded) & valid).sum()


def cispo_token_loss(lp, prev, adv, valid, tis, denominator, clip_low=0.8, clip_high=1.2):
    """SkyRL CISPO clipped-ratio PG loss (stop-grad clip(ratio) * lp * adv * tis)."""
    ratio = torch.exp(lp - prev)
    clipped_weight = ratio.clamp(clip_low, clip_high).detach()
    loss = -torch.where(valid, clipped_weight * lp * adv[:, None] * tis, 0.0).sum() / denominator
    clipped_count = (((ratio < clip_low) | (ratio > clip_high)) & valid).sum()
    return loss, clipped_count


def score_centered_cispo_loss(lp, prev, adv, valid, tis, denominator, lp_topk, q_tilde_topk,
                              clip_low=0.8, clip_high=1.2):
    """CISPO loss with top-k=128 score centering.

    ``lp``          current log-probs of sampled tokens            [rows, T]
    ``prev``        old-policy log-probs of sampled tokens         [rows, T]
    ``lp_topk``     current log-probs of the old top-128 tokens    [rows, T, 128]
    ``q_tilde_topk`` renormalised old-policy probs over top-128   [rows, T, 128]
    """
    ratio = torch.exp(lp - prev)
    clipped_weight = ratio.clamp(clip_low, clip_high).detach()
    baseline_lp = (q_tilde_topk.detach() * lp_topk).sum(dim=-1)
    lp_centered = lp - baseline_lp
    loss = -torch.where(valid, clipped_weight * lp_centered * adv[:, None] * tis, 0.0).sum() / denominator
    clipped_count = (((ratio < clip_low) | (ratio > clip_high)) & valid).sum()
    return loss, clipped_count


def classify_group(rewards) -> str:
    """Difficulty class of one K-rollout group from its 0/1 rewards."""
    total = sum(float(r) for r in rewards)
    if total <= 0:
        return "all_fail"
    if total >= len(rewards):
        return "all_pass"
    return "mixed"


def collect_mixed_groups(reward_groups, target_groups=8, max_scan=24):
    """Pure mixed-difficulty selection over reward groups (unit-testable core).

    Scans groups sequentially, keeps ``0 < sum(rewards) < K`` groups until
    ``target_groups`` are collected or ``max_scan`` prompts were scanned.
    """
    kept, all_pass, all_fail, scanned = [], 0, 0, 0
    for index, rewards in enumerate(reward_groups):
        if scanned >= max_scan or len(kept) >= target_groups:
            break
        scanned += 1
        kind = classify_group(rewards)
        if kind == "mixed":
            kept.append(index)
        elif kind == "all_pass":
            all_pass += 1
        else:
            all_fail += 1
    return {"kept_indices": kept, "prompts_scanned": scanned,
            "mixed_groups": len(kept), "all_pass_groups": all_pass, "all_fail_groups": all_fail}


class PromptCursor:
    """Sequential cursor over a (SEED-shuffled) tokenized train pool."""

    def __init__(self, pool):
        self.pool = list(pool)
        self.index = 0

    def reset(self):
        self.index = 0

    def take(self, n):
        chunk = self.pool[self.index:self.index + n]
        self.index += len(chunk)
        return chunk


def is_saturated(evaluation) -> bool:
    """Saturation guard predicate: base pass@1 >= 0.90 stops training cleanly."""
    if not evaluation:
        return False
    value = evaluation.get("pass_at_1", evaluation.get("pass1"))
    return value is not None and float(value) >= 0.90


@torch.no_grad()
def _generate_batch(model, routers, tokenizer, prompts, seed, horizon, capture):
    """Left-padded batched generate; optionally capture routes + rollout log-probs.

    Training capture generates ``horizon + 1`` tokens (the extra position lets
    the route capture see every completion token as an input position) and
    pads short generations back to the fixed horizon, so Batch shapes are
    horizon-exact whether or not generation stopped early on EOS.
    """
    torch.manual_seed(seed)
    eos = tokenizer.eos_token_id
    pad = eos if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    width = max(map(len, prompts))
    left = [width - len(prompt) for prompt in prompts]
    ids = torch.tensor([[pad] * n + list(p) for p, n in zip(prompts, left)], device=model.device)
    attn = torch.tensor([[0] * n + [1] * len(p) for p, n in zip(prompts, left)], device=model.device)
    ids, attn = (x.repeat_interleave(K, dim=0) for x in (ids, attn))
    max_new = horizon + 1 if capture else horizon
    route_capture = RolloutCapture(routers, len(ids), width, max_new) if capture else None
    lp_capture = TemperedCapture(TEMPERATURE) if capture else None
    gen_kwargs = {}
    if capture:
        gen_kwargs["logits_processor"] = LogitsProcessorList([lp_capture])
    with ExitStack() as stack:
        if capture:
            route_capture.install(stack)
        seq = model.generate(
            input_ids=ids, attention_mask=attn, max_new_tokens=max_new, use_cache=True,
            disable_compile=True, eos_token_id=eos, pad_token_id=pad, do_sample=True,
            temperature=TEMPERATURE, top_k=0, top_p=1.0, **gen_kwargs,
        )
    generated = seq.shape[1] - width
    comp_actual = seq[:, width:width + horizon]
    trunc = ~comp_actual.eq(eos).any(1)
    if seq.shape[1] < width + horizon:
        seq = F.pad(seq, (0, width + horizon - seq.shape[1]), value=pad)
    comp = seq[:, width:width + horizon]
    mask = completion_mask(comp, eos)
    if not capture:
        return comp, mask, trunc, []
    routes = route_capture.finish(generated, terminal=False)
    lp_gen = lp_capture.finish(seq, width, generated)
    lp_h = lp_gen[:, :horizon]
    if lp_h.shape[1] < horizon:
        lp_h = F.pad(lp_h, (0, horizon - lp_h.shape[1]))
    batches = []
    for group, offset in enumerate(left):
        part = slice(group * K, (group + 1) * K)
        valid = torch.cat((attn[part, offset:].bool(), mask[part]), dim=1)
        batches.append(Batch(seq[part, offset:width + horizon], mask[part], lp_h[part],
                             routes.slice(part, slice(offset, width + horizon)), valid))
    return comp, mask, trunc, batches


def sample_routes(model, routers, tokenizer, prompts, seed, horizon):
    return _generate_batch(model, routers, tokenizer, prompts, seed, horizon, capture=True)


def reward_batch(scorer, tokenizer, data, completion):
    texts = tokenizer.batch_decode(completion.tolist(), skip_special_tokens=True)
    ids = [uid for uid, _ in data for _ in range(K)]
    return scorer.score(ids, texts)


def _teacher_chunks(model, routers, roll, plen, *, capture_routes=False, capture_topk=False, topk_ids=None):
    """Yield ``(part, lp, lp_topk, captured_topk, actual_routes)`` micro-chunks.

    ``lp`` is the tempered log-prob of completion tokens under the current
    forward. ``lp_topk`` (only when ``topk_ids`` is given) gathers current
    log-probs at those token ids. ``captured_topk`` (only when
    ``capture_topk``) is ``(topk_ids, q_tilde_topk)`` under this forward:
    top-128 tokens by old-logit/temperature log-prob with renormalised probs.
    Routes are R3-idx replayed (see ``teacher_routes``).
    """
    predictors = torch.arange(plen - 1, roll.seq.shape[1] - 1, device=model.device)
    valid = roll.valid(plen)
    step_rows = 1
    for begin in range(0, K, step_rows):
        part = slice(begin, begin + step_rows)
        seq = roll.seq[part]
        replay = roll.routes.slice(part) if roll.routes is not None else None
        with teacher_routes(routers, valid[part], replay, "R3-idx", capture_routes) as seen:
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=predictors).logits
            lsm = F.log_softmax(logits.float().div_(TEMPERATURE), dim=-1)
            del logits
            lp = lsm.gather(-1, seq[:, plen:, None]).squeeze(-1)
            lp_topk = lsm.gather(-1, topk_ids[part]) if topk_ids is not None else None
            captured_topk = None
            if capture_topk:
                k_top = min(TOPK_SC, lsm.shape[-1])
                top_vals, captured_ids = torch.topk(lsm, k_top, dim=-1)
                q_raw = top_vals.exp()
                q_tilde = q_raw / q_raw.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                captured_topk = (captured_ids.detach(), q_tilde.detach())
            del lsm
            yield part, lp, lp_topk, captured_topk, collected(seen, len(routers)) if capture_routes else None


def teacher(model, routers, roll, plen, capture):
    """Study-27-compatible teacher generator: yields (part, lp, actual_routes)."""
    for part, lp, _lp_topk, _captured, actual in _teacher_chunks(
            model, routers, roll, plen, capture_routes=capture):
        yield part, lp, actual


@torch.no_grad()
def old_logprobs(model, routers, groups, use_sc=False):
    """Old-policy log-probs per group.

    With ``use_sc=True`` returns ``(lp, topk_ids, q_tilde_topk)`` triples where
    the top-128 ids/probs are captured under ``old_logits / TEMPERATURE``.
    """
    if not use_sc:
        out = []
        for roll, plen, _adv in groups:
            parts = [lp for _p, lp, _t, _c, _a in _teacher_chunks(model, routers, roll, plen)]
            out.append(torch.cat(parts))
        return out
    out = []
    for roll, plen, _adv in groups:
        lp_parts, id_parts, q_parts = [], [], []
        for _part, lp, _lp_topk, captured, _actual in _teacher_chunks(
                model, routers, roll, plen, capture_topk=True):
            lp_parts.append(lp)
            id_parts.append(captured[0])
            q_parts.append(captured[1])
        out.append((torch.cat(lp_parts), torch.cat(id_parts), torch.cat(q_parts)))
    return out


def _group_stats(scores):
    all_pass = all_fail = mixed = 0
    for i in range(0, len(scores), K):
        kind = classify_group([s[0] for s in scores[i:i + K]])
        if kind == "mixed":
            mixed += 1
        elif kind == "all_pass":
            all_pass += 1
        else:
            all_fail += 1
    return {"mixed_groups": mixed, "all_pass_groups": all_pass, "all_fail_groups": all_fail}


def train_step(model, routers, tokenizer, scorer, learner, data, step, *, loss_type="tis",
               use_sc=False, filter_mixed=False, cursor=None, horizon=MAX_NEW):
    started = time.monotonic()
    groups = []
    if filter_mixed:
        if cursor is None:
            raise ValueError("filter_mixed requires a PromptCursor")
        all_scores, scanned_tokens, scanned_trunc = [], 0, 0
        prompts_scanned = all_pass = all_fail = 0
        chunk_idx = 0
        while len(groups) < PPS and prompts_scanned < 3 * PPS:
            take_n = min(2 * PPS, 3 * PPS - prompts_scanned)
            chunk = cursor.take(take_n)
            if not chunk:
                break
            prompts_scanned += len(chunk)
            comp, masks, trunc, batches = sample_routes(
                model, routers, tokenizer, [p for _, p in chunk],
                SEED + step * 100 + chunk_idx, horizon)
            chunk_idx += 1
            scores = reward_batch(scorer, tokenizer, chunk, comp)
            all_scores.extend(scores)
            scanned_tokens += int(masks.sum())
            scanned_trunc += int(trunc.sum())
            for index, (prompt, roll) in enumerate(zip([p for _, p in chunk], batches, strict=True)):
                rewards = torch.tensor([s[0] for s in scores[index * K:(index + 1) * K]], dtype=torch.float32)
                kind = classify_group(rewards.tolist())
                if kind == "mixed":
                    if len(groups) >= PPS:
                        continue
                    adv = advantages(rewards, "dr_grpo")
                    if adv is not None:
                        groups.append((roll, len(prompt), adv.to(model.device)))
                elif kind == "all_pass":
                    all_pass += 1
                else:
                    all_fail += 1
            if prompts_scanned >= 3 * PPS:
                break
        scores = all_scores
        scan_stats = {"prompts_scanned": prompts_scanned, "mixed_groups": len(groups),
                      "all_pass_groups": all_pass, "all_fail_groups": all_fail}
        rollout_tokens, rollout_trunc = scanned_tokens, scanned_trunc
    else:
        prompts = [prompt for _, prompt in data]
        comp, masks, trunc, batches = sample_routes(
            model, routers, tokenizer, prompts, SEED + step, horizon)
        scores = reward_batch(scorer, tokenizer, data, comp)
        for index, (prompt, roll) in enumerate(zip(prompts, batches, strict=True)):
            rewards = torch.tensor([s[0] for s in scores[index * K:(index + 1) * K]], dtype=torch.float32)
            adv = advantages(rewards, "dr_grpo")
            if adv is not None:
                groups.append((roll, len(prompt), adv.to(model.device)))
        scan_stats = {"prompts_scanned": len(data), **_group_stats(scores)}
        rollout_tokens, rollout_trunc = int(masks.sum()), int(trunc.sum())
    rollout_seconds = time.monotonic() - started

    epochs, tis_clip = [], None
    if groups:
        denom = torch.stack([roll.cmask.sum() for roll, _, _ in groups]).sum()
        old_out = old_logprobs(model, routers, groups, use_sc=use_sc)
        if use_sc:
            old = [item[0] for item in old_out]
            sc_topk = [(item[1], item[2]) for item in old_out]
        else:
            old, sc_topk = old_out, [(None, None)] * len(groups)
        tis = [tis_weights(lp, roll.rollout_lp, roll.cmask, "dr_grpo", 2.0)
               for lp, (roll, _, _) in zip(old, groups, strict=True)]
        tis_clipped = torch.stack([((lp - roll.rollout_lp > math.log(2)) & roll.cmask).sum()
                                   for lp, (roll, _, _) in zip(old, groups, strict=True)]).sum()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        try:
            for epoch in (1, 2):
                aggregate = torch.zeros(4, dtype=torch.float64, device=model.device)
                for (roll, plen, adv), prev, weight, (topk_ids, q_tilde) in zip(
                        groups, old, tis, sc_topk, strict=True):
                    for part, lp, lp_topk, _cap, actual in _teacher_chunks(
                            model, routers, roll, plen, capture_routes=True,
                            topk_ids=topk_ids if use_sc else None):
                        valid = roll.cmask[part]
                        wanted = roll.routes.ids[:, part, plen:]
                        changed = actual.ids[:, :, plen:].ne(wanted).any(-1).any(0)
                        if use_sc:
                            loss, clipped = score_centered_cispo_loss(
                                lp, prev[part], adv[part], valid, weight[part], denom, lp_topk, q_tilde[part])
                        elif loss_type == "cispo":
                            loss, clipped = cispo_token_loss(lp, prev[part], adv[part], valid, weight[part], denom)
                        else:
                            loss, clipped = token_loss(lp, prev[part], adv[part], valid, weight[part], denom)
                        loss.backward()
                        aggregate[0] += loss.detach()
                        aggregate[1] += clipped
                        aggregate[2] += (~torch.isfinite(lp) & valid).sum()
                        aggregate[3] += (changed & valid).sum()
                loss, clipped, bad, flips, tokens, tis_count = torch.cat(
                    (aggregate, torch.stack((denom, tis_clipped)))).tolist()
                if flips:
                    raise StudyStop("route_replay_mismatch")
                if tokens <= 0 or bad or not math.isfinite(loss):
                    raise StudyStop("nonfinite_loss_or_log_probability")
                try:
                    grad_norm, skipped = learner.update()
                except RuntimeError as exc:
                    if "non-finite" in str(exc):
                        raise StudyStop("nonfinite_gradient") from None
                    raise
                tis_clip = tis_count / tokens
                epochs.append({
                    "epoch": epoch, "loss": loss, "clip_frac": clipped / tokens,
                    "grad_norm": grad_norm, "zero_grad_skipped": skipped,
                    "tokens": int(tokens), "teacher_route_flip_rate": flips / tokens,
                })
        finally:
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    n = len(scores)
    return {
        "step": step, "rollouts": n, "rollout_temperature": TEMPERATURE,
        **scan_stats,
        "optimizer_updates": len(epochs), "epochs": epochs,
        "rollout_pass_rate": sum(s[0] for s in scores) / n if n else 0.0,
        "rollout_extraction_rate": sum(s[2] for s in scores) / n if n else 0.0,
        "rollout_mean_tokens": rollout_tokens / n if n else 0.0,
        "rollout_truncation_rate": rollout_trunc / n if n else 0.0,
        "rollout_outcomes": dict(Counter(s[1] for s in scores)),
        "tis_clip_frac": tis_clip, "teacher_route_flip_rate": 0.0 if epochs else None,
        "loss_ep1": epochs[0]["loss"] if epochs else None, "loss_ep2": epochs[1]["loss"] if epochs else None,
        "rollout_score_seconds": rollout_seconds, "seconds": time.monotonic() - started,
    }


def paired(evals):
    for evaluation in evals.values():
        counts = evaluation["success_counts"]
        if len(counts) != EVAL_ROWS_36B or any(type(c) is not int or not 0 <= c <= K for c in counts):
            raise ValueError("invalid held-out solve counts")
    if len({item["ordered_cohort_sha256"] for item in evals.values()}) > 1:
        raise ValueError("held-out cohort changed across arms")
    if len(evals) < 2:
        return {}
    generator = random.Random(SEED)
    indices = torch.tensor([generator.choices(range(EVAL_ROWS_36B), k=EVAL_ROWS_36B) for _ in range(10_000)])
    output = {}
    for a, b in combinations((arm for arm in ARMS if arm in evals), 2):
        x, y = (torch.tensor(evals[arm]["success_counts"]) for arm in (a, b))
        pair = {}
        for endpoint, diffs in (("pass1", (x - y).double() / K),
                                ("pass4", (x > 0).double() - (y > 0).double())):
            draws = diffs[indices].mean(dim=1)
            low, high = draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
            pair[endpoint] = {"delta": float(diffs.mean()), "ci95": [low, high],
                              "gained_problems": int((diffs > 0).sum()), "lost_problems": int((diffs < 0).sum())}
        output[f"{a} vs {b}"] = pair
    return output


def eval_policy_36b(model, routers, tokenizer, scorer, data, max_new=MAX_NEW, rows=EVAL_ROWS_36B, *, seed=SEED, progress_cb=None):
    counts, outcomes = [], Counter()
    tokens = truncated = extractable = 0
    batches = []
    start = time.monotonic()
    chunk_prompts = min(len(data), EVAL_CHUNK_PROMPTS) if data else 1
    for chunk_idx, begin in enumerate(range(0, len(data), chunk_prompts), 1):
        chunk = data[begin:begin + chunk_prompts]
        t0 = time.monotonic()
        comp, masks, trunc, _batches = _generate_batch(
            model, routers, tokenizer, [p for _, p in chunk], seed + 9000 + begin, max_new, capture=False)
        scores = reward_batch(scorer, tokenizer, chunk, comp)
        truncated += int(trunc.sum())
        tokens += int(masks.sum())
        extractable += sum(s[2] for s in scores)
        outcomes.update(s[1] for s in scores)
        counts.extend(sum(s[0] for s in scores[i:i + K]) for i in range(0, len(scores), K))
        batches.append(time.monotonic() - t0)
        if progress_cb is not None:
            progress_cb(chunk_idx, begin + len(chunk), len(data), batches[-1])
    n = len(counts)
    pass1 = sum(counts) / (n * K) if n else 0.0
    pass4 = sum(c > 0 for c in counts) / n if n else 0.0
    return {
        "success_counts": counts,
        "ordered_cohort_sha256": hashlib.sha256(json_bytes([uid for uid, _ in data])).hexdigest(),
        "problems": n, "samples": n * K, "pass1": pass1, "pass_at_1": pass1,
        "pass4": pass4, "pass_at_4": pass4, "truncation": truncated / (n * K) if n else 0.0,
        "extractable": extractable / (n * K) if n else 0.0, "mean_tokens": tokens / (n * K) if n else 0.0,
        "outcomes": dict(outcomes), "seconds": time.monotonic() - start, "batch_seconds": batches,
    }


def evaluate(model, routers, tokenizer, scorer, held, **kwargs):
    result = eval_policy_36b(model, routers, tokenizer, scorer, held, seed=SEED, rows=EVAL_ROWS_36B, **kwargs)
    result["temperature"] = TEMPERATURE
    return result


def arm_evaluation(name, learner, checkpoint, identity, training, evaluate_arm, out, commit):
    report = out / f"{name}.json"
    if report.exists():
        return json.loads(report.read_text())
    if not checkpoint.manifest.exists():
        if checkpoint.state.exists():
            raise StudyStop("incomplete_checkpoint")
        checkpoint.stage(learner, identity, training)
        commit()
    saved = checkpoint.restore(learner, identity)
    result = {"arm": name, "seed": SEED, **saved["training"], "evaluation": evaluate_arm()}
    write_report(out, report.name, result, reports=REPORTS)
    commit()
    return result


def execute(mount, weights, commit, started, hourly, reserve_usd):
    source, out, pending = (mount / name for name in ("inputs", "reports", "learner"))
    source.chmod(0o700)
    for name in PINS:
        (source / name).chmod(0o600)
    out.mkdir(exist_ok=True)
    if not pending.exists():
        prepare(pending)
    evals, step_seconds = {}, []
    phase, arm, reason = "initializing", None, None

    def mark(state, **fields):
        nonlocal phase
        phase = state
        data = {"phase": state, "arm": arm, "completed": list(evals),
                "elapsed_seconds": time.monotonic() - started, **fields}
        write_report(out, "progress.json", data, reports=REPORTS)
        with (mount / "watch.log").open("ab") as log:
            log.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        commit()
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)

    def time_gate(reserve):
        elapsed = time.monotonic() - started
        projected = elapsed + reserve
        if (projected + 30) * hourly / 3600 + reserve_usd > CAP_USD:
            raise StudyStop("projected_cost_above_cap")
        if elapsed + reserve >= SOFT_STOP_SECONDS:
            raise StudyStop("time_reserve")

    try:
        mark("verifying_inputs")
        with tempfile.TemporaryDirectory(prefix="study28-") as directory:
            inputs = Path(directory) / "inputs"
            shutil.copytree(source, inputs)
            train_raw, held_raw = verify(inputs)
            with closing(DetailedVerifier(inputs, (source, inputs, pending))) as scorer:
                mark("loading_model")
                model, tokenizer, routers = make_policy_36b(weights)
                learner = MuonLearner36B(model)
                train, held = tokenize(tokenizer, train_raw), tokenize(tokenizer, held_raw[:EVAL_ROWS_36B])
                pool = list(train)
                random.Random(SEED).shuffle(pool)
                batches = [matched_order(train, step, seed=SEED) for step in range(1, STEPS + 1)]
                identity = {
                    "revision": MODEL_REV, "pins": PINS, "seed": SEED, "steps": STEPS,
                    "cohort": hashlib.sha256(json_bytes([uid for uid, _ in held])).hexdigest(),
                    "batch_order": hashlib.sha256(json_bytes([[uid for uid, _ in b] for b in batches])).hexdigest(),
                    "pool_order": hashlib.sha256(json_bytes([uid for uid, _ in pool])).hexdigest(),
                    "code": {name: digest(HERE / name) for name in ("train_s28.py", "muon_learner_s28.py")},
                }
                eval_reserve = 150
                for arm in ARMS:
                    cfg = ARM_CONFIGS[arm]
                    checkpoint = Checkpoint(pending, arm)
                    report = out / f"{arm}.json"
                    routing_info = learner.configure(
                        muon_lr=cfg["muon_lr"], use_muonh=cfg["use_muonh"],
                        freeze_shared=cfg["freeze_shared"], partition_qkv=cfg["partition_qkv"])
                    training = None
                    if not report.exists() and not checkpoint.manifest.exists():
                        records, updates = [], 0
                        if arm != "Base_36B":
                            if torch.cuda.is_available():
                                torch.cuda.reset_peak_memory_stats()
                            cursor = PromptCursor(pool) if cfg["filter_mixed"] else None
                            mark("training")
                            for step, data in enumerate(batches, 1):
                                time_gate(eval_reserve + 35)
                                record = train_step(
                                    model, routers, tokenizer, scorer, learner, data, step,
                                    loss_type=cfg["loss_type"], use_sc=cfg["use_sc"],
                                    filter_mixed=cfg["filter_mixed"], cursor=cursor)
                                updates += record["optimizer_updates"]
                                record["optimizer_updates"] = updates
                                records.append(record)
                                step_seconds.append(record["seconds"])
                                mark("training", step=step, telemetry=record)
                        diag = learner.displacement_and_freeze_report()
                        if (not diag["frozen_routed_digest"]["pass"] or not diag["sphere_gate_pass"]
                                or (cfg["freeze_shared"] and not diag["frozen_shared_digest"]["pass"])):
                            raise StudyStop("frozen_or_sphere_gate_failed")
                        training = {
                            "steps": records, "optimizer_updates": updates, "scheme": SCHEME,
                            "arm_config": cfg, "optimizer_routing": routing_info,
                            "displacement_and_freeze": diag,
                            "batch_order_sha256": identity["batch_order"],
                            "pool_order_sha256": identity["pool_order"],
                            "total_mixed_groups": sum(row["mixed_groups"] for row in records),
                            "peak_allocated_gib": (torch.cuda.max_memory_allocated() / 2**30
                                                   if torch.cuda.is_available() else 0.0),
                        }
                    time_gate(eval_reserve)
                    mark("evaluating")
                    result = arm_evaluation(
                        arm, learner, checkpoint, identity | {"arm": arm}, training,
                        lambda: evaluate(
                            model, routers, tokenizer, scorer, held,
                            progress_cb=lambda ci, done, tot, dt: mark(
                                "evaluating", eval_chunk=ci, eval_done=done, eval_total=tot, chunk_seconds=round(dt, 2)
                            ),
                        ),
                        out, commit,
                    )
                    evals[arm] = result["evaluation"]
                    if training is None:
                        step_seconds.extend(row["seconds"] for row in result["steps"])
                    mark("arm_done", evaluation_seconds=evals[arm]["seconds"])
                    checkpoint.state.unlink(missing_ok=True)
                    checkpoint.manifest.unlink(missing_ok=True)
                    commit()
                    eval_reserve = max(eval_reserve, min(400.0, 1.10 * evals[arm]["seconds"] + 15.0))
                    if arm == "Base_36B" and is_saturated(evals[arm]):
                        # Saturation guard: record the ceiling, train nothing.
                        reason = "base_pass_at_1_ge_0.90"
                        mark("saturated_stop", reason=reason)
                        break
                else:
                    mark("complete")
    except StudyStop as exc:
        reason = str(exc)
        mark("stopped", reason=reason)
    except Exception as exc:
        reason = type(exc).__name__
        mark("error", reason=reason)
        raise
    finally:
        write_report(out, "paired.json", paired(evals), reports=REPORTS)
        write_report(out, "run.json", {"phase": phase, "reason": reason, "completed": list(evals), "seed": SEED,
                                       "revision": MODEL_REV, "model": MODEL_REPO,
                                       "elapsed_seconds": time.monotonic() - started}, reports=REPORTS)
        seal_harvest(out, create=True)
        commit()
    return {"phase": phase, "completed": list(evals), "reason": reason}


def seal_harvest(out, *, create=False):
    manifest = out / MANIFEST
    files = sorted(path for path in out.iterdir() if path.name != MANIFEST)
    with tempfile.TemporaryDirectory() as temp:
        for path in files:
            if path.name not in REPORTS or path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("unexpected file in harvested reports")
            shutil.copyfile(path, Path(temp) / path.name)
        validate_harvest(Path(temp), reports=REPORTS)
    contents = "".join(f"{digest(path)}  {path.name}\n" for path in files)
    if create:
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as pending:
            pending.write(contents.encode())
        Path(pending.name).replace(manifest)
    elif (manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_nlink != 1
          or manifest.read_text() != contents):
        raise ValueError("remote manifest mismatch")
    return contents
