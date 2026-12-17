"""Study 50: Frontier Cross-Architecture Transfer & 4-Branch Hyper-Connection Causal Ablation
on Qwen/Qwen4-35B-A3B (3:1 Gated DeltaNet + Qwen Sparse Attention + 256E MoE + Shared Expert +
20B CPU-resident N-gram PLE + 4-branch Hyper-Connections, 100% Muon-only, FreezeShared, seed 5050)."""
from __future__ import annotations

from collections import Counter
from contextlib import closing
from dataclasses import asdict, dataclass
from itertools import combinations
import json
import math
from pathlib import Path
import random
import shutil
import sys
import tempfile
import time
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study49_deltanet_normgate_stage_order",
    STUDIES / "study46_deltanet_s2_to_s3_composition",
    STUDIES / "study43_deltanet_rlvr_seed2_lowlr_cfa",
    STUDIES / "study42_deltanet_rlvr_hiddencfa_qrestore",
    STUDIES / "study40_deltanet_echo_amnesia_hiddencfa",
    STUDIES / "study38_deltanet_35b_muon_pref_cfa",
    STUDIES / "study28_qwen36_35b_deltanet_muon_rlvr",
    STUDIES / "study19_esrl_moe_rlvr",
    STUDIES / "study17_rdc_moe_rlvr",
    STUDIES / "study15_qwen15moe_rlvr",
    STUDIES / "study11_moe_transfer" / "exec",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.append(str(_p))

MODEL_REPO = "Qwen/Qwen4-35B-A3B"
MODEL_REV = "c93e56b88723044caa5fb44d752795e41f7a0cc8"
SEED = 5050
CODE_EVAL_SEED = 5050
EVAL_ROWS_PRIMARY = 96
EVAL_ROWS_MATCHED64 = 64
SATURATION_STOP_PASS1 = 0.88
S2_STEPS = 24
S2_BATCH_PAIRS = 8
S2_TRAIN_PAIRS = S2_STEPS * S2_BATCH_PAIRS  # 192 pairs
S3_STEPS = 4
S3_PPS = 8
S3_K = 4
S3_MAX_NEW = 768
CFA_POOL_N = 64
CFA_SEQ_LEN = 128
CFA_BATCH = 4
CFA_SEED = 50000
ECHO_PROBE_PAIRS = 16
ECHO_SEQ_LEN = 128
MANIFEST = "SHA256SUMS.txt"


@dataclass(frozen=True)
class ArmPlan50:
    name: str
    mode: str            # base | s2_s3_plain | s2_s3_hcfa2 | s2_s3_hcfa2_freezehc | s2_s3_hcfa2_qrestore
    s2_lr: float = 1e-4
    s3_lr: float = 1e-4
    s3_cfa_lambda: float = 0.0
    freeze_shared: bool = True
    freeze_hc: bool = False
    partition_qkv: bool = True


ARMS_50: tuple[ArmPlan50, ...] = (
    ArmPlan50("Base_Qwen4", "base", s2_lr=0.0, s3_lr=0.0, freeze_hc=False),
    ArmPlan50("S2_TrainHC_to_S3_PlainRLVR", "s2_s3_plain", s3_cfa_lambda=0.0, freeze_hc=False),
    ArmPlan50("S2_TrainHC_to_S3_FixedHCFA2", "s2_s3_hcfa2", s3_cfa_lambda=2.0, freeze_hc=False),
    ArmPlan50("S2_FreezeHC_to_S3_FixedHCFA2_FreezeHC", "s2_s3_hcfa2_freezehc", s3_cfa_lambda=2.0, freeze_hc=True),
    ArmPlan50("S2_TrainHC_to_S3_FixedHCFA2_QRestore", "s2_s3_hcfa2_qrestore", s3_cfa_lambda=2.0, freeze_hc=False),
)
ALL_ARM_NAMES = tuple(p.name for p in ARMS_50)


def _apply_chat_template_qwen4(tokenizer, messages: list[dict[str, str]]) -> list[int]:
    """Use Qwen4 native control tokens with thinking disabled (reasoning_effort='off')."""
    if hasattr(tokenizer, "apply_chat_template"):
        for kwargs in (
            {"tokenize": True, "add_generation_prompt": True, "enable_thinking": False},
            {"tokenize": True, "add_generation_prompt": True, "reasoning_effort": "off"},
            {"tokenize": True, "add_generation_prompt": True},
        ):
            try:
                toks = tokenizer.apply_chat_template(messages, **kwargs)
                if hasattr(toks, "input_ids"):
                    toks = toks["input_ids"]
                if toks and isinstance(toks[0], (list, tuple)):
                    toks = toks[0]
                return [int(t) for t in toks]
            except TypeError:
                continue
    prompt = "\n".join(f"{m['role']}: {m['content']}" for m in messages) + "\nassistant:\n"
    return [int(t) for t in tokenizer.encode(prompt, add_special_tokens=False)]


def encode_pref_pair_qwen4(tok, row: dict[str, Any], max_len: int = 512) -> dict[str, Any]:
    """Encode preference pair using Qwen4 native chat template control tokens."""
    p_ids = _apply_chat_template_qwen4(tok, [{"role": "user", "content": row["prompt"]}])
    c_ids = [int(t) for t in tok.encode(row["chosen"], add_special_tokens=False)]
    r_ids = [int(t) for t in tok.encode(row["rejected"], add_special_tokens=False)]
    eos = tok.eos_token_id if tok.eos_token_id is not None else 0
    if not c_ids or c_ids[-1] != eos:
        c_ids = c_ids + [eos]
    if not r_ids or r_ids[-1] != eos:
        r_ids = r_ids + [eos]
    max_p = max_len // 2
    if len(p_ids) > max_p:
        p_ids = p_ids[-max_p:]
    max_resp = max(16, max_len - len(p_ids))
    return {
        "id": row["id"],
        "chosen_ids": p_ids + c_ids[:max_resp],
        "chosen_plen": len(p_ids),
        "rejected_ids": p_ids + r_ids[:max_resp],
        "rejected_plen": len(p_ids),
    }


def tokenize_qwen4(tokenizer, data: list[dict[str, Any]]) -> list[tuple[str, list[int]]]:
    out = []
    for row in data:
        messages = [
            {
                "role": "system",
                "content": (
                    "Solve the programming problem in Python 3. "
                    "Read from standard input and write to standard output. "
                    "Put the complete program in a Python code fence."
                ),
            },
            {"role": "user", "content": row["text"]},
        ]
        out.append((row["id"], _apply_chat_template_qwen4(tokenizer, messages)))
    return out


def make_policy_qwen4(weights: Path, *, dry: bool = False):
    """Build (model, tokenizer, routers) for Qwen/Qwen4-35B-A3B.

    dry=True builds a tiny 4-layer Qwen4MoeForConditionalGeneration on CPU with
    3 linear_attention + 1 full_attention (QSA indexer), 4-branch Hyper-Connections,
    layer-2 PLE n-gram embedding, and 8 routed + 1 shared experts.
    dry=False loads Qwen/Qwen4-35B-A3B offline in BF16 on CUDA with the 20B layer-2
    PLE n-gram embedding explicitly placed on CPU host RAM (zero quantization, zero GPU bloat).
    """
    from transformers import (
        AutoTokenizer,
        Qwen4MoeConfig,
        Qwen4MoeForConditionalGeneration,
        Qwen4MoeTextConfig,
        Qwen4MoeVisionConfig,
    )
    from muon_learner_s28 import decoder_layers
    from train_s28 import FP32LMHead

    if dry:
        torch.manual_seed(0)
        text_config = Qwen4MoeTextConfig(
            num_hidden_layers=4,
            layer_types=["linear_attention", "linear_attention", "linear_attention", "full_attention"],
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
            hc_count=4,
            hc_lowrank=16,
            indexer_n_heads=2,
            indexer_kv_heads=1,
            indexer_head_dim=16,
            indexer_budget=64,
            indexer_compress_ratio=4,
            ple_layer_ids=[2],
            ple_embed_dim=64,
            ple_conv_kernel_size=4,
            ngram_size=3,
            heads_per_ngram=2,
            ngram_vocab_size_base=64,
            make_ngram_vocab_size_divisible_by=16,
            split_ngram_parts=4,
            vocab_size=256,
            eos_token_id=250,
            pad_token_id=251,
            bos_token_id=249,
            tie_word_embeddings=False,
        )
        vis_config = Qwen4MoeVisionConfig(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=2,
            out_hidden_size=64,
        )
        cfg = Qwen4MoeConfig(text_config=text_config, vision_config=vis_config, tie_word_embeddings=False)
        model = Qwen4MoeForConditionalGeneration(cfg)
        model.eval()
        model.lm_head = FP32LMHead(model.lm_head)
        class _DryTok:
            eos_token_id = 250
            pad_token_id = 251
            padding_side = "left"

            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [min(240, max(1, ord(c))) for c in text] or [1]

            def decode(self, ids, skip_special_tokens: bool = True) -> str:
                return " ".join(str(int(i)) for i in ids)

            def batch_decode(self, seqs, skip_special_tokens: bool = True) -> list[str]:
                return [self.decode(s, skip_special_tokens=skip_special_tokens) for s in seqs]

        tok = _DryTok()
        routers = [layer.mlp.gate for layer in decoder_layers(model)]
        return model, tok, routers

    tok = AutoTokenizer.from_pretrained(str(weights), trust_remote_code=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    tok.padding_side = "left"

    # Load cleanly on CPU (zero accelerate meta/offload hooks), then move all parameters & buffers
    # EXCEPT the 20B (40 GB) layer-2 PLE n-gram lookup table onto cuda:0.
    # modeling_qwen4_moe.py:900 natively runs `self.ngram_embedding(ngram_ids.to("cpu")).to("cuda:0")`.
    model = Qwen4MoeForConditionalGeneration.from_pretrained(
        str(weights),
        dtype=torch.bfloat16,
        low_cpu_mem_usage=True,
        local_files_only=True,
        use_kernels=False,
    )
    model.eval()
    ple_emb_mod = model.model.language_model.layers[1].ple.ple_embedding.ngram_embedding
    ple_emb_mod.weight.requires_grad_(False)
    for mod in model.modules():
        if mod is ple_emb_mod:
            continue
        for p in mod.parameters(recurse=False):
            p.data = p.data.to("cuda:0", non_blocking=True)
        for b in mod.buffers(recurse=False):
            b.data = b.data.to("cuda:0", non_blocking=True)
    torch.cuda.synchronize()

    ple_emb = ple_emb_mod.weight
    assert ple_emb.device.type == "cpu", f"Expected PLE ngram_embedding on CPU, got {ple_emb.device}"
    assert model.lm_head.weight.device.type == "cuda", f"Expected lm_head on CUDA, got {model.lm_head.weight.device}"
    model.lm_head = FP32LMHead(model.lm_head)
    alloc_gib = torch.cuda.memory_allocated() / (1024 ** 3)
    print(f"[S50] GPU placement verified! VRAM allocated={alloc_gib:.2f} GiB | PLE table={tuple(ple_emb.shape)} on {ple_emb.device}", flush=True)
    routers = [layer.mlp.gate for layer in decoder_layers(model)]
    return model, tok, routers


@torch.no_grad()
def apply_q_restore_from_snap_s50(learner, snap: dict[str, torch.Tensor]) -> dict[str, Any]:
    """Zero-training Q-Restore: roll back ONLY QSA self_attn.q_proj.weight matrices to `snap`."""
    restored = 0
    restored_names: list[str] = []
    sq_removed = 0.0
    for name, param, master in zip(learner.active_names, learner.params, learner.masters, strict=True):
        if "self_attn.q_proj" not in name:
            continue
        ref_w = snap[name].to(device=master.device, dtype=torch.float64)
        diff = master.detach().double() - ref_w
        sq_removed += float((diff * diff).sum().item())
        master.copy_(snap[name].to(device=master.device, dtype=master.dtype))
        param.copy_(snap[name].to(device=param.device, dtype=param.dtype))
        restored += 1
        restored_names.append(name)
    assert restored > 0, "apply_q_restore_from_snap_s50 found 0 self_attn.q_proj matrices"
    return {
        "restored_matrices": restored,
        "restored_names_sample": restored_names[:4],
        "delta_frobenius_removed": round(math.sqrt(max(sq_removed, 0.0)), 6),
    }


def _slice_code_eval(code_eval: dict[str, Any], n_first: int = EVAL_ROWS_MATCHED64) -> dict[str, Any]:
    """Extract matched first-64-problem sub-slice metrics for 1:1 comparison vs Qwen3.6 Studies 28-49."""
    counts = list(code_eval["success_counts"][:n_first])
    n = len(counts)
    p1 = sum(counts) / (n * S3_K) if n else 0.0
    p4 = sum(c > 0 for c in counts) / n if n else 0.0
    return {
        "problems": n,
        "samples": n * S3_K,
        "pass_count": int(sum(counts)),
        "pass1": p1,
        "pass4": p4,
        "solved_ge3": int(sum(c >= 3 for c in counts)),
    }


def _measure_grad_geom_s50(
    rl_grads_cpu: dict[int, torch.Tensor],
    trainable_params: list[torch.nn.Parameter],
) -> dict[str, float]:
    """Exact FP32 RL vs Hidden-CFA gradient-geometry telemetry."""
    rl_sq = 0.0
    cfa_sq = 0.0
    tot_sq = 0.0
    dot_rl_cfa = 0.0
    dot_tot_rl = 0.0
    for idx, p in enumerate(trainable_params):
        if p.grad is None:
            continue
        g_tot = p.grad.detach().to("cpu", dtype=torch.float32)
        g_rl = rl_grads_cpu.get(idx)
        if g_rl is None:
            g_cfa = g_tot
            cfa_sq += float((g_cfa * g_cfa).sum().item())
            tot_sq += float((g_tot * g_tot).sum().item())
        else:
            g_cfa = g_tot - g_rl
            rl_sq += float((g_rl * g_rl).sum().item())
            cfa_sq += float((g_cfa * g_cfa).sum().item())
            tot_sq += float((g_tot * g_tot).sum().item())
            dot_rl_cfa += float((g_rl * g_cfa).sum().item())
            dot_tot_rl += float((g_tot * g_rl).sum().item())
    rl_n = math.sqrt(max(rl_sq, 0.0))
    cfa_n = math.sqrt(max(cfa_sq, 0.0))
    tot_n = math.sqrt(max(tot_sq, 0.0))
    return {
        "rl_grad_norm": round(rl_n, 6),
        "cfa_scaled_grad_norm": round(cfa_n, 6),
        "total_grad_norm": round(tot_n, 6),
        "cfa_to_rl_grad_ratio": round(cfa_n / rl_n, 6) if rl_n > 0.0 else 0.0,
        "cos_rl_cfa": round(dot_rl_cfa / (rl_n * cfa_n), 6) if (rl_n > 0.0 and cfa_n > 0.0) else 0.0,
        "cos_total_rl": round(dot_tot_rl / (tot_n * rl_n), 6) if (tot_n > 0.0 and rl_n > 0.0) else 0.0,
    }


def train_rlvr_step_s50(
    model,
    routers,
    tokenizer,
    scorer,
    learner,
    data,
    step: int,
    *,
    cfa_cache: dict[str, Any] | None = None,
    cfa_lambda: float = 0.0,
    horizon: int = S3_MAX_NEW,
    seed: int = SEED,
) -> dict[str, Any]:
    """GRPO+TIS + R3-idx step with optional zero-VRAM Hidden-CFA on Qwen4-35B-A3B."""
    from grpo import advantages, tis_weights
    from pref_s38 import hidden_cfa_loss_36b
    from train_s28 import (
        StudyStop,
        TEMPERATURE,
        _group_stats,
        _teacher_chunks,
        old_logprobs,
        reward_batch,
        sample_routes,
        token_loss,
    )

    device = model.lm_head.weight.device
    started = time.monotonic()
    prompts = [prompt for _, prompt in data]
    comp, masks, trunc, batches = sample_routes(model, routers, tokenizer, prompts, seed + step, horizon)
    scores = reward_batch(scorer, tokenizer, data, comp)
    groups = []
    for index, (prompt, roll) in enumerate(zip(prompts, batches, strict=True)):
        rewards = torch.tensor([s[0] for s in scores[index * S3_K : (index + 1) * S3_K]], dtype=torch.float32)
        adv = advantages(rewards, "dr_grpo")
        if adv is not None:
            groups.append((roll, len(prompt), adv.to(device)))
    scan_stats = {"prompts_scanned": len(data), **_group_stats(scores)}
    rollout_tokens, rollout_trunc = int(masks.sum()), int(trunc.sum())
    rollout_seconds = time.monotonic() - started

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    epochs, tis_clip = [], None
    if groups:
        denom = torch.stack([roll.cmask.sum() for roll, _, _ in groups]).sum()
        old = old_logprobs(model, routers, groups, use_sc=False)
        tis = [tis_weights(lp, roll.rollout_lp, roll.cmask, "dr_grpo", 2.0) for lp, (roll, _, _) in zip(old, groups, strict=True)]
        tis_clipped = torch.stack([((lp - roll.rollout_lp > math.log(2)) & roll.cmask).sum() for lp, (roll, _, _) in zip(old, groups, strict=True)]).sum()
        if hasattr(model, "gradient_checkpointing_enable"):
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
            model.enable_input_require_grads()
        try:
            for epoch in (1, 2):
                aggregate = torch.zeros(4, dtype=torch.float64, device=device)
                for (roll, plen, adv), prev, weight in zip(groups, old, tis, strict=True):
                    for part, lp, _lp_topk, _cap, actual in _teacher_chunks(model, routers, roll, plen, capture_routes=True):
                        valid = roll.cmask[part]
                        wanted = roll.routes.ids[:, part, plen:]
                        changed = actual.ids[:, :, plen:].ne(wanted).any(-1).any(0)
                        loss, clipped = token_loss(lp, prev[part], adv[part], valid, weight[part], denom)
                        loss.backward()
                        aggregate[0] += loss.detach()
                        aggregate[1] += clipped
                        aggregate[2] += (~torch.isfinite(lp) & valid).sum()
                        aggregate[3] += (changed & valid).sum()

                cfa_val = 0.0
                grad_geom = None
                if cfa_cache is not None and cfa_lambda > 0.0:
                    rl_grads_cpu = {
                        idx: p.grad.detach().to("cpu", dtype=torch.float32)
                        for idx, p in enumerate(trainable_params)
                        if p.grad is not None
                    }
                    g_anc = torch.Generator().manual_seed(seed * 100 + step * 10 + epoch)
                    a_idx = torch.randint(0, int(cfa_cache["anchor_ids"].shape[0]), (CFA_BATCH,), generator=g_anc)
                    lcfa = hidden_cfa_loss_36b(
                        model,
                        cfa_cache["anchor_ids"][a_idx].to(device),
                        cfa_cache["h_star"][a_idx].to(device),
                        cfa_cache["w_tilde"][a_idx].to(device),
                    )
                    (cfa_lambda * lcfa).backward()
                    cfa_val = float(lcfa.detach().item())
                    grad_geom = _measure_grad_geom_s50(rl_grads_cpu, trainable_params)
                    del rl_grads_cpu

                loss, clipped, bad, flips, tokens, tis_count = torch.cat((aggregate, torch.stack((denom, tis_clipped)))).tolist()
                if flips:
                    raise StudyStop("route_replay_mismatch")
                if tokens <= 0 or bad or not math.isfinite(loss):
                    raise StudyStop("nonfinite_loss_or_log_probability")
                grad_norm, skipped = learner.update()
                tis_clip = tis_count / tokens
                ep_rec: dict[str, Any] = {
                    "epoch": epoch,
                    "loss": loss,
                    "cfa_loss": round(cfa_val, 5),
                    "clip_frac": clipped / tokens,
                    "grad_norm": grad_norm,
                    "zero_grad_skipped": skipped,
                    "tokens": int(tokens),
                    "teacher_route_flip_rate": flips / tokens,
                }
                if grad_geom is not None:
                    ep_rec["grad_geometry"] = grad_geom
                epochs.append(ep_rec)
        finally:
            if hasattr(model, "gradient_checkpointing_disable"):
                model.gradient_checkpointing_disable()

    n = len(scores)
    return {
        "step": step,
        "rollouts": n,
        "rollout_temperature": TEMPERATURE,
        **scan_stats,
        "optimizer_updates": len(epochs),
        "epochs": epochs,
        "rollout_pass_rate": sum(s[0] for s in scores) / n if n else 0.0,
        "rollout_extraction_rate": sum(s[2] for s in scores) / n if n else 0.0,
        "rollout_mean_tokens": rollout_tokens / n if n else 0.0,
        "rollout_truncation_rate": rollout_trunc / n if n else 0.0,
        "rollout_outcomes": dict(Counter(s[1] for s in scores)),
        "tis_clip_frac": tis_clip,
        "teacher_route_flip_rate": 0.0 if epochs else None,
        "rollout_score_seconds": round(rollout_seconds, 2),
        "seconds": round(time.monotonic() - started, 2),
    }


def summarize_grad_geometry_s50(step_logs: list[dict[str, Any]]) -> dict[str, Any] | None:
    geoms = [ep["grad_geometry"] for st in step_logs for ep in st.get("epochs", []) if "grad_geometry" in ep]
    if not geoms:
        return None
    def _avg(k: str) -> float:
        return float(sum(g[k] for g in geoms) / len(geoms))
    return {
        "n_updates": len(geoms),
        "mean_rl_grad_norm": _avg("rl_grad_norm"),
        "mean_cfa_scaled_grad_norm": _avg("cfa_scaled_grad_norm"),
        "mean_cfa_to_rl_grad_ratio": _avg("cfa_to_rl_grad_ratio"),
        "max_cfa_to_rl_grad_ratio": max(float(g["cfa_to_rl_grad_ratio"]) for g in geoms),
        "mean_cos_rl_cfa": _avg("cos_rl_cfa"),
        "mean_cos_total_rl": _avg("cos_total_rl"),
    }


def run_study50(
    mount: Path,
    model_dir: Path,
    *,
    max_seconds: int = 5000,
    hourly_usd: float = 4.54,
    cap_usd: float = 8.50,
    commit_fn=None,
) -> dict[str, Any]:
    from muon_learner_s50 import MuonLearnerQwen4
    from pref_s38 import (
        MAX_SEQ_LEN,
        branch_logp,
        build_hidden_cfa_cache_36b,
        eval_pref_split,
        paired_bootstrap_ci,
        sha256_file,
        simpo_pair_loss,
        strong_base_forgetting_breakdown,
        text_vocab_size,
        verify_pref_inputs,
    )
    from pref_s40 import build_echo_probe_tensors, compute_echo_metrics, extract_hidden_probe
    from study_io import verify as verify_rl
    from train_s28 import DetailedVerifier, eval_policy_36b

    started = time.monotonic()
    deadline = started + max_seconds
    source = mount / "inputs"
    out = mount / "reports"
    out.mkdir(parents=True, exist_ok=True)
    commit = commit_fn or (lambda: None)

    def save_manifest():
        paths = sorted(p for p in out.iterdir() if p.name != MANIFEST and p.is_file())
        tmp = out / ".manifest.tmp"
        tmp.write_text("".join(f"{sha256_file(p)}  {p.name}\n" for p in paths))
        tmp.replace(out / MANIFEST)
        commit()

    def write_json(name: str, obj: dict):
        (out / f"{name}.json").write_text(json.dumps(obj, indent=2) + "\n", encoding="utf-8")
        save_manifest()

    with tempfile.TemporaryDirectory(prefix="s50-work-") as td:
        inputs = Path(td) / "inputs"
        shutil.copytree(source, inputs)
        train_rl, held_rl = verify_rl(inputs)
        held_96 = held_rl[:EVAL_ROWS_PRIMARY]
        pref_train_raw, pref_eval_raw = verify_pref_inputs(inputs)

        print(f"[S50] Loading {MODEL_REPO}@{MODEL_REV[:10]} (3:1 DeltaNet + QSA + 256E + CPU PLE + 4-branch HC, seed {SEED})...", flush=True)
        model, tok, routers = make_policy_qwen4(model_dir, dry=False)
        model.config.use_cache = False
        device = model.lm_head.weight.device
        learner = MuonLearnerQwen4(model)
        print(f"[S50] Loaded cleanly! Routing summary: {learner.routing_summary()}", flush=True)

        pref_train_enc = [encode_pref_pair_qwen4(tok, r, MAX_SEQ_LEN) for r in pref_train_raw[:S2_TRAIN_PAIRS]]
        pref_eval_enc = [encode_pref_pair_qwen4(tok, r, MAX_SEQ_LEN) for r in pref_eval_raw]
        rng_rl = random.Random(SEED)
        train_shuffled = list(train_rl)
        rng_rl.shuffle(train_shuffled)
        rl_batches = [tokenize_qwen4(tok, train_shuffled[s * S3_PPS : (s + 1) * S3_PPS]) for s in range(S3_STEPS)]
        held_96_tok = tokenize_qwen4(tok, held_96)

        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
        echo_ids, echo_mask = build_echo_probe_tensors(pref_eval_enc, n_pairs=ECHO_PROBE_PAIRS, seq_len=ECHO_SEQ_LEN, pad_id=pad_id)

        print("[S50] Caching Base pref ref log-probs and ECHO hidden states...", flush=True)
        t_ref = time.monotonic()
        ref_eval_summary, ref_eval_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=None)
        h_base_echo = extract_hidden_probe(model, echo_ids, device, batch_size=8)
        print(
            f"[S50] Base caches built in {time.monotonic()-t_ref:.1f}s | base pref={ref_eval_summary['pref_acc_mean']*100:.2f}%",
            flush=True,
        )

        arms_done: dict[str, dict] = {}
        for name in ALL_ARM_NAMES:
            p = out / f"{name}.json"
            if p.is_file():
                arms_done[name] = json.loads(p.read_text())

        s2_trainhc_snap: dict[str, torch.Tensor] | None = None
        s2_trainhc_logs: list[dict[str, Any]] = []
        s2_trainhc_time = 0.0
        cfa_s2_trainhc: dict[str, Any] | None = None

        s2_freezehc_snap: dict[str, torch.Tensor] | None = None
        s2_freezehc_logs: list[dict[str, Any]] = []
        s2_freezehc_time = 0.0
        cfa_s2_freezehc: dict[str, Any] | None = None

        s3_hcfa2_snap: dict[str, torch.Tensor] | None = None
        intermediate_evals: dict[str, dict[str, Any]] = {}

        def run_simpo_stage(freeze_hc: bool, tag: str) -> tuple[dict[str, Any], list[dict[str, Any]], float]:
            t0 = time.monotonic()
            routing = learner.configure(
                muon_lr=1e-4, freeze_shared=True, freeze_hc=freeze_hc, partition_qkv=True, muon_wd=0.0, ns_steps=5
            )
            step_logs: list[dict[str, Any]] = []
            model.train()
            idx_pool = list(range(S2_TRAIN_PAIRS))
            rng = random.Random(SEED)
            rng.shuffle(idx_pool)
            for step in range(1, S2_STEPS + 1):
                batch_idxs = idx_pool[(step - 1) * S2_BATCH_PAIRS : step * S2_BATCH_PAIRS]
                loss_sum, margin_sum = 0.0, 0.0
                for bi in batch_idxs:
                    item = pref_train_enc[bi]
                    _, c_mean, _ = branch_logp(model, item["chosen_ids"], item["chosen_plen"], device)
                    _, r_mean, _ = branch_logp(model, item["rejected_ids"], item["rejected_plen"], device)
                    loss_i, margin_i = simpo_pair_loss(c_mean, r_mean)
                    (loss_i / float(S2_BATCH_PAIRS)).backward()
                    loss_sum += float(loss_i.detach().item())
                    margin_sum += float(margin_i)
                gn, skipped = learner.update()
                step_logs.append({
                    "step": step,
                    "loss": round(loss_sum / S2_BATCH_PAIRS, 5),
                    "margin": round(margin_sum / S2_BATCH_PAIRS, 5),
                    "grad_norm": round(gn, 5),
                    "zero_grad_skipped": skipped,
                })
                if step in (1, 12, S2_STEPS):
                    print(
                        f"  [{tag}] step {step}/{S2_STEPS} loss={step_logs[-1]['loss']:.4f} "
                        f"margin={step_logs[-1]['margin']:.4f} gn={gn:.4f}",
                        flush=True,
                    )
            model.eval()
            elapsed = time.monotonic() - t0
            return routing, step_logs, elapsed

        def ensure_s2(freeze_hc: bool):
            nonlocal s2_trainhc_snap, s2_trainhc_logs, s2_trainhc_time, cfa_s2_trainhc
            nonlocal s2_freezehc_snap, s2_freezehc_logs, s2_freezehc_time, cfa_s2_freezehc
            tag = "S2_PlainSimPO_FreezeHC" if freeze_hc else "S2_PlainSimPO_TrainHC"
            if (not freeze_hc and s2_trainhc_snap is not None) or (freeze_hc and s2_freezehc_snap is not None):
                return
            print(f"[S50] Running {tag} ({S2_STEPS} Muon steps, FreezeShared, freeze_hc={freeze_hc})...", flush=True)
            _routing, logs, dt = run_simpo_stage(freeze_hc=freeze_hc, tag=tag)
            snap = learner.snapshot_active_weights()
            fc = learner.freeze_checks()
            assert fc["routed_unchanged"] and fc["shared_unchanged"] and fc["ple_embed_unchanged"]
            if freeze_hc:
                assert fc["hc_unchanged"], "FreezeHC violation in Stage 2!"
            pref_s, _ = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_cur = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_m = compute_echo_metrics(h_cur, h_base_echo, echo_mask, model.lm_head.weight)
            disp = learner.displacement_by_family()
            cfa_cache = build_hidden_cfa_cache_36b(
                model, text_vocab_size(model), n_rows=CFA_POOL_N, seq_len=CFA_SEQ_LEN,
                seed=CFA_SEED + (200 if freeze_hc else 100), device=device, batch_size=4,
            )
            intermediate_evals[tag] = {
                "pref_eval": pref_s,
                "echo": echo_m,
                "displacement": disp,
                "freeze_checks": fc,
                "seconds": round(dt, 2),
                "step_logs": logs,
            }
            print(
                f"  [{tag} DONE] pref={pref_s['pref_acc_mean']*100:.2f}% "
                f"ECHO_cm={echo_m['common_mode_norm']:.4f} z={echo_m['vocab_well_z']:.2f} "
                f"dW={disp['total_delta_frob']:.4f} HC_dW={disp['hyper_connection']['delta_frob']:.4f} "
                f"LA/SA={disp['linear_to_self_attn_sq_ratio']} ({dt:.1f}s)",
                flush=True,
            )
            if freeze_hc:
                s2_freezehc_snap, s2_freezehc_logs, s2_freezehc_time, cfa_s2_freezehc = snap, logs, dt, cfa_cache
            else:
                s2_trainhc_snap, s2_trainhc_logs, s2_trainhc_time, cfa_s2_trainhc = snap, logs, dt, cfa_cache

        def evaluate_and_record(
            plan: ArmPlan50,
            scorer,
            *,
            stage_meta: dict[str, Any],
            routing: dict[str, Any],
            t_arm: float,
            s3_logs: list[dict[str, Any]],
            s2_logs: list[dict[str, Any]],
            q_restore_meta: dict[str, Any] | None = None,
        ) -> dict[str, Any]:
            model.eval()
            fc = learner.freeze_checks()
            assert fc["routed_unchanged"], "Routed experts changed!"
            assert fc["shared_unchanged"], "Shared expert changed under FreezeShared!"
            assert fc["ple_embed_unchanged"], "CPU PLE embedding changed!"
            if plan.freeze_hc:
                assert fc["hc_unchanged"], "Hyper-connections changed under FreezeHC!"

            pref_eval, pref_rows = eval_pref_split(model, pref_eval_enc, device, ref_scores=ref_eval_rows)
            h_cur = extract_hidden_probe(model, echo_ids, device, batch_size=8)
            echo_m = compute_echo_metrics(h_cur, h_base_echo, echo_mask, model.lm_head.weight)
            code_eval = eval_policy_36b(
                model, routers, tok, scorer, held_96_tok,
                max_new=S3_MAX_NEW, rows=EVAL_ROWS_PRIMARY, seed=CODE_EVAL_SEED,
            )
            code_eval["matched64"] = _slice_code_eval(code_eval, EVAL_ROWS_MATCHED64)
            disp = learner.displacement_by_family()
            base_counts = arms_done["Base_Qwen4"]["code_eval"]["success_counts"] if "Base_Qwen4" in arms_done else code_eval["success_counts"]
            fgt = strong_base_forgetting_breakdown(code_eval["success_counts"], base_counts)
            peak_gib = round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0

            rec = {
                "arm": plan.name,
                "plan": asdict(plan),
                "hardware": "one cloud GPU",
                "model_repo": MODEL_REPO,
                "model_rev": MODEL_REV,
                "seed": SEED,
                "code_eval_seed": CODE_EVAL_SEED,
                "routing": routing,
                "freeze_checks": fc,
                "stage_meta": stage_meta,
                "s2_logs": s2_logs,
                "s3_logs": s3_logs,
                "s3_grad_geometry_summary": summarize_grad_geometry_s50(s3_logs),
                "q_restore": q_restore_meta,
                "pref_eval": pref_eval,
                "pref_rows": pref_rows,
                "echo": echo_m,
                "code_eval": code_eval,
                "forgetting_vs_base": fgt,
                "displacement": disp,
                "peak_vram_gib": peak_gib,
                "seconds": round(time.monotonic() - t_arm, 2),
            }
            write_json(plan.name, rec)
            arms_done[plan.name] = rec
            m64 = code_eval["matched64"]
            print(
                f"[S50 ARM DONE] {plan.name}: pref={pref_eval['pref_acc_mean']*100:.2f}% "
                f"code96={code_eval['pass1']*100:.2f}% (p4={code_eval['pass4']*100:.2f}%) "
                f"code64={m64['pass1']*100:.2f}% "
                f"hard_fgt={fgt['hard_forgot_ge2']} ECHO_cm={echo_m['common_mode_norm']:.4f} "
                f"vram={peak_gib}GiB ({rec['seconds']:.1f}s)",
                flush=True,
            )
            return rec

        saturation_stopped = False
        with closing(DetailedVerifier(inputs, (source, inputs))) as scorer:
            for plan in ARMS_50:
                if plan.name in arms_done:
                    print(f"[S50] Resuming: {plan.name} already complete.", flush=True)
                    if plan.name == "Base_Qwen4" and arms_done["Base_Qwen4"]["code_eval"]["pass1"] >= SATURATION_STOP_PASS1:
                        saturation_stopped = True
                        break
                    continue

                elapsed_total = time.monotonic() - started
                est_usd = elapsed_total * hourly_usd / 3600.0
                if time.monotonic() > deadline or est_usd >= cap_usd * 0.94:
                    print(f"[S50] Stopping cleanly before {plan.name}: elapsed={elapsed_total:.1f}s est=${est_usd:.2f}", flush=True)
                    break

                t_arm = time.monotonic()
                if plan.mode == "base":
                    routing = learner.configure(muon_lr=0.0, freeze_shared=True, freeze_hc=False, partition_qkv=True, ns_steps=5)
                    base_rec = evaluate_and_record(
                        plan, scorer, stage_meta={"stage": "base"}, routing=routing,
                        t_arm=t_arm, s3_logs=[], s2_logs=[],
                    )
                    if base_rec["code_eval"]["pass1"] >= SATURATION_STOP_PASS1:
                        print(
                            f"[S50 SATURATION GUARD] Base_Qwen4 pass@1={base_rec['code_eval']['pass1']*100:.2f}% >= "
                            f"{SATURATION_STOP_PASS1*100:.1f}%; stopping cleanly without wasting RLVR GPU spend.",
                            flush=True,
                        )
                        saturation_stopped = True
                        break

                elif plan.mode in ("s2_s3_plain", "s2_s3_hcfa2", "s2_s3_hcfa2_freezehc"):
                    ensure_s2(freeze_hc=plan.freeze_hc)
                    snap_s2 = s2_freezehc_snap if plan.freeze_hc else s2_trainhc_snap
                    logs_s2 = s2_freezehc_logs if plan.freeze_hc else s2_trainhc_logs
                    dt_s2 = s2_freezehc_time if plan.freeze_hc else s2_trainhc_time
                    cfa_cache = (cfa_s2_freezehc if plan.freeze_hc else cfa_s2_trainhc) if plan.s3_cfa_lambda > 0.0 else None

                    routing = learner.load_snapshot_and_fresh_muon(
                        snap_s2, muon_lr=plan.s3_lr, freeze_shared=True, freeze_hc=plan.freeze_hc,
                        partition_qkv=True, muon_wd=0.0, ns_steps=5,
                    )
                    t_s3 = time.monotonic()
                    s3_logs = []
                    for st in range(S3_STEPS):
                        rec_st = train_rlvr_step_s50(
                            model, routers, tok, scorer, learner, rl_batches[st], st,
                            cfa_cache=cfa_cache, cfa_lambda=plan.s3_cfa_lambda,
                            horizon=S3_MAX_NEW, seed=SEED,
                        )
                        s3_logs.append(rec_st)
                        print(
                            f"  [{plan.name}] S3 step {st+1}/{S3_STEPS} upd={rec_st['optimizer_updates']} "
                            f"mixed={rec_st.get('mixed_groups', '?')} pass={rec_st['rollout_pass_rate']*100:.1f}% "
                            f"({rec_st['seconds']:.1f}s)",
                            flush=True,
                        )
                    if plan.mode == "s2_s3_hcfa2":
                        s3_hcfa2_snap = learner.snapshot_active_weights()

                    evaluate_and_record(
                        plan, scorer,
                        stage_meta={"s2_seconds": round(dt_s2, 2), "s3_seconds": round(time.monotonic() - t_s3, 2)},
                        routing=routing, t_arm=t_arm, s3_logs=s3_logs, s2_logs=logs_s2,
                    )

                elif plan.mode == "s2_s3_hcfa2_qrestore":
                    if s3_hcfa2_snap is None or s2_trainhc_snap is None:
                        print("[S50] Rebuilding S2_TrainHC + S3_FixedHCFA2 snapshot for Q-Restore...", flush=True)
                        ensure_s2(freeze_hc=False)
                        routing = learner.load_snapshot_and_fresh_muon(
                            s2_trainhc_snap, muon_lr=plan.s3_lr, freeze_shared=True, freeze_hc=False,
                            partition_qkv=True, muon_wd=0.0, ns_steps=5,
                        )
                        for st in range(S3_STEPS):
                            train_rlvr_step_s50(
                                model, routers, tok, scorer, learner, rl_batches[st], st,
                                cfa_cache=cfa_s2_trainhc, cfa_lambda=plan.s3_cfa_lambda,
                                horizon=S3_MAX_NEW, seed=SEED,
                            )
                        s3_hcfa2_snap = learner.snapshot_active_weights()
                    else:
                        routing = learner.load_snapshot_and_fresh_muon(
                            s3_hcfa2_snap, muon_lr=0.0, freeze_shared=True, freeze_hc=False,
                            partition_qkv=True, muon_wd=0.0, ns_steps=5,
                        )
                    q_meta = apply_q_restore_from_snap_s50(learner, s2_trainhc_snap)
                    print(f"  [Q-Restore] {q_meta}", flush=True)
                    evaluate_and_record(
                        plan, scorer,
                        stage_meta={"q_restore_target": "S2_PlainSimPO_TrainHC"},
                        routing=routing, t_arm=t_arm, s3_logs=[], s2_logs=[],
                        q_restore_meta=q_meta,
                    )

        # Build pairwise bootstrap contrasts over 96-problem primary, 64-problem matched, and 128-pair pref
        paired: dict[str, Any] = {
            "seed": SEED,
            "code_primary_problems": EVAL_ROWS_PRIMARY,
            "code_matched64_problems": EVAL_ROWS_MATCHED64,
            "pref_pairs": len(pref_eval_enc),
            "code_contrasts_96": {},
            "code_contrasts_64": {},
            "pref_contrasts": {},
        }
        done_names = [n for n in ALL_ARM_NAMES if n in arms_done]
        for a, b in combinations(done_names, 2):
            key = f"{b}__minus__{a}"
            ca = [c / float(S3_K) for c in arms_done[a]["code_eval"]["success_counts"]]
            cb = [c / float(S3_K) for c in arms_done[b]["code_eval"]["success_counts"]]
            paired["code_contrasts_96"][key] = paired_bootstrap_ci(cb, ca, n_boot=10_000, seed=SEED + 1)
            paired["code_contrasts_64"][key] = paired_bootstrap_ci(cb[:EVAL_ROWS_MATCHED64], ca[:EVAL_ROWS_MATCHED64], n_boot=10_000, seed=SEED + 2)
            pa = [float(r["win_mean"]) for r in arms_done[a]["pref_rows"]]
            pb = [float(r["win_mean"]) for r in arms_done[b]["pref_rows"]]
            paired["pref_contrasts"][key] = paired_bootstrap_ci(pb, pa, n_boot=10_000, seed=SEED + 3)
        write_json("paired", paired)

        run_rec = {
            "study": "study50_qwen4_35b_deltanet_ple_hc_muon_posttrain",
            "hardware": "one cloud GPU",
            "model_repo": MODEL_REPO,
            "model_rev": MODEL_REV,
            "seed": SEED,
            "code_eval_seed": CODE_EVAL_SEED,
            "saturation_stopped": saturation_stopped,
            "arms_completed": done_names,
            "intermediate_evals": intermediate_evals,
            "wall_seconds": round(time.monotonic() - started, 2),
        }
        write_json("run", run_rec)
        return run_rec
