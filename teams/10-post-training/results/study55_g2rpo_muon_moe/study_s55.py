"""Matched Study 55 preflight, training, and held-out evaluation."""
import argparse
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from pathlib import Path
import random
import statistics
import time

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from artifacts_s55 import ARMS, check_hashes, dump, now, read, seal, source_signature
from g2rpo_s55 import (BF16SRMuon, compute_g2rpo_bonuses, cosine_distances, dbscan_labels,
                       extract_gsm8k_answer, histogram, load_minilm)

ROOT = Path(__file__).resolve().parent
MODEL = "allenai/OLMoE-1B-7B-0125-Instruct"
MODEL_REV = "b89a7c4bc24fb9e55ce2543c9458ce0ca5c4650e"
GSM_REV = "740312add88f781978c0658806c59bc2815b9866"
TEXT_REV = "b08601e04326c79dfdd32d625aee71d232d685c3"
FALLBACK_REV = "218ec52e09a7e7462a5400043bb9a69a41d06b76"
SEED = 5555
EPS_GRID = (0.15, 0.25, 0.35, 0.45, 0.55, 0.65)
MINILM_EPS_GRID = (0.04, 0.06, 0.08, 0.10, 0.12, 0.16, 0.20, 0.25, 0.35)
NEURAL_EPS = 0.12
TARGET_K_GOOD = 2.5
STEP_CEILING = 75.0
FULL_TARGET = 65 * 60
GATE_RUNTIME = 240


@dataclass(frozen=True)
class Shape:
    steps: int = 16
    prompts: int = 8
    group: int = 12
    preflight: int = 16
    test: int = 64
    draws: int = 8
    passages: int = 64
    new_tokens: int = 256
    text_tokens: int = 128


class StudyStop(RuntimeError):
    pass


@dataclass(frozen=True)
class Problem:
    id: int
    prompt: str
    gold: object


def seeded(seed):
    torch.manual_seed(seed)


def log(message):
    print(f"[S55] {message}", flush=True)


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().view(torch.uint8).numpy()).hexdigest()


def router_hashes(model):
    router = {name: tensor_hash(p) for name, p in model.named_parameters()
              if name.endswith(".mlp.gate.weight") and not p.requires_grad}
    if len(router) != model.config.num_hidden_layers:
        raise StudyStop("Router freeze coverage mismatch")
    return router


def require_router(model, expected):
    observed = router_hashes(model)
    if observed != expected:
        raise StudyStop("Router SHA-256 drift")
    return observed


def configure_model(model):
    for name, param in model.named_parameters():
        if name.endswith((".embed_tokens.weight", ".mlp.gate.weight")) or name.startswith("lm_head."):
            param.requires_grad_(False)
        if param.dtype != torch.bfloat16:
            raise StudyStop(f"Unexpected model parameter dtype for {name}: {param.dtype}")
    model.lm_head.__class__ = FP32Head
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    return router_hashes(model)


class FP32Head(nn.Linear):
    """Keep the frozen head in BF16 and expose unrounded FP32 logits."""

    def forward(self, hidden):
        if hidden.is_cuda and not torch.is_grad_enabled():
            logits = torch.mm(hidden.reshape(-1, hidden.shape[-1]), self.weight.T,
                              out_dtype=torch.float32)
            return logits.view(*hidden.shape[:-1], self.out_features)
        return nn.functional.linear(hidden.float(), self.weight.float())


class Update:
    """Present individual expert matrices to Muon without duplicating the bank."""

    def __init__(self, model, seed):
        self.model = model
        self.banks = []
        matrices, norms = [], []
        for name, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if p.ndim == 1:
                norms.append(p)
            elif p.ndim == 2:
                matrices.append(p)
            elif p.ndim == 3 and name.endswith((".experts.gate_up_proj", ".experts.down_proj")):
                views = self.views(p.detach(), name.endswith(".gate_up_proj"))
                self.banks.append((p, views, name.endswith(".gate_up_proj")))
                matrices.extend(views)
            else:
                raise StudyStop(f"Unclassified trainable parameter {name}")
        self.muon = BF16SRMuon(matrices, sr_seed=seed)
        self.adam = torch.optim.AdamW(norms, lr=1e-5, weight_decay=0.0)

    @staticmethod
    def views(bank, split):
        return [matrix for expert in bank.unbind(0)
                for matrix in (expert.chunk(2, dim=0) if split else (expert,))]

    def step(self):
        for bank, ws, split in self.banks:
            if bank.grad is not None:
                for w, dw in zip(ws, self.views(bank.grad, split)):
                    w.grad = dw
        with torch.no_grad():
            result = self.muon.step()
            self.adam.step()
        self.muon.zero_grad(set_to_none=True)
        self.model.zero_grad(set_to_none=True)
        return result, self.muon.delta_stats


def load_data(tokenizer, shape):
    from datasets import load_dataset
    train, test = load_dataset("openai/gsm8k", "main", revision=GSM_REV, split=["train", "test"])
    train_ids = random.Random(SEED).sample(range(len(train)), shape.preflight + shape.steps * shape.prompts)
    test_ids = random.Random(SEED).sample(range(len(test)), shape.test)
    train_problems = problems(train, train_ids, tokenizer)
    eval_problems = problems(test, test_ids, tokenizer)
    questions = {train[i]["question"].strip() for i in train_ids}
    if any(test[i]["question"].strip() in questions for i in test_ids):
        raise StudyStop("Exact train/test question overlap")
    try:
        data = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test", revision=TEXT_REV)
        passages = [(i, row["text"].strip()) for i, row in enumerate(data)
                    if len(row["text"].split()) >= 40 and not row["text"].strip().startswith("=")]
        source = ["Salesforce/wikitext", "wikitext-2-raw-v1", "test", TEXT_REV]
    except (OSError, ConnectionError) as error:
        log(f"General text source unavailable ({type(error).__name__}). Using HellaSwag validation contexts.")
        data = load_dataset("Rowan/hellaswag", split="validation", revision=FALLBACK_REV)
        passages = [(i, row["ctx"].strip()) for i, row in enumerate(data)
                    if len(row["ctx"].split()) >= 20 and row["source_id"].startswith("activitynet")]
        source = ["Rowan/hellaswag", "validation", "activitynet contexts", FALLBACK_REV]
    selected = random.Random(SEED).sample(passages, shape.passages)
    return train_problems, eval_problems, [v for _, v in selected], {
        "gsm_revision": GSM_REV, "train_ids": train_ids, "test_ids": test_ids,
        "general_source": source, "general_ids": [i for i, _ in selected],
    }


def problems(data, ids, tokenizer):
    result = []
    for index in ids:
        row = data[index]
        gold = extract_gsm8k_answer(row["answer"])
        if gold is None:
            raise StudyStop(f"Malformed GSM8K reference at row {index}")
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": row["question"] +
              "\nSolve the problem. Finish with a line containing #### followed by the numeric answer."}],
            tokenize=False, add_generation_prompt=True,
        )
        result.append(Problem(index, prompt, gold))
    return result


@dataclass
class Rollouts:
    ids: torch.Tensor
    mask: torch.Tensor
    response: torch.Tensor
    rewards: torch.Tensor
    texts: list
    parsed: list
    eos: torch.Tensor
    old_logp: torch.Tensor | None


def response_mask(generated, eos_ids):
    eos = torch.isin(generated, generated.new_tensor(eos_ids))
    eos_count = eos.long()
    keep = (eos_count.cumsum(1) - eos_count) == 0
    return keep, eos.any(1)


class SamplerLogp:
    """Collect only sampled-token log-probabilities, using one-step lookback."""
    def __init__(self):
        self.previous = None
        self.values = []

    def __call__(self, input_ids, scores):
        self.record(input_ids)
        self.previous = scores
        return scores

    def record(self, input_ids):
        if self.previous is not None:
            selected = self.previous.gather(1, input_ids[:, -1:]).squeeze(1)
            self.values.append(selected - self.previous.logsumexp(1))

    def finish(self, sequences, width):
        self.record(sequences)
        logs = torch.stack(self.values, 1)
        return nn.functional.pad(logs, (width, 0))


@torch.no_grad()
def sample(model, tok, cohort, n, temperature, max_tokens, device, *, retain_old=False,
           generation_limit=None):
    model.eval()
    prompts = tok([p.prompt for p in cohort], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
    width = prompts.input_ids.shape[1]
    eos = model.generation_config.eos_token_id
    eos = eos if isinstance(eos, list) else [eos]
    capture = SamplerLogp() if retain_old else None
    deadline = time.monotonic() + generation_limit if generation_limit is not None else None

    def expired(ids, scores, **kwargs):
        return deadline is not None and time.monotonic() >= deadline

    sequences = model.generate(
        **prompts, max_new_tokens=max_tokens, do_sample=True, temperature=temperature,
        top_p=1.0, top_k=0, num_return_sequences=n, use_cache=True,
        eos_token_id=eos, pad_token_id=tok.pad_token_id,
        logits_processor=[capture] if capture is not None else None,
        stopping_criteria=[expired] if deadline is not None else None,
    )
    generated = sequences[:, width:]
    keep, ended = response_mask(generated, eos)
    full_mask = torch.cat((prompts.attention_mask.repeat_interleave(n, dim=0), keep), dim=1)
    response = torch.cat((torch.zeros_like(full_mask[:, :width], dtype=torch.bool), keep), dim=1)
    texts = tok.batch_decode(generated.masked_fill(~keep, tok.pad_token_id).cpu(), skip_special_tokens=True)
    parsed = [extract_gsm8k_answer(text) for text in texts]
    rewards = torch.tensor([parsed[i*n+j] == p.gold for i, p in enumerate(cohort) for j in range(n)],
                           dtype=torch.float64).view(len(cohort), n)
    old = capture.finish(sequences, width) if capture is not None else None
    return Rollouts(sequences, full_mask, response, rewards, texts, parsed, ended.cpu(), old)


def cluster_metrics(distance, correct, eps):
    good = torch.where(correct)[0]
    if len(good) == 0:
        return {"K_good": 0, "L_y": None, "K_eff": None}
    labels = dbscan_labels(distance[good[:, None], good], eps)
    y = histogram(labels, 0.05)
    ly = float(y.square().sum())
    return {"K_good": len(y), "L_y": ly, "K_eff": 1 / ly}


def metrics_for_group(texts, correct, embedder, eps, minilm_eps=NEURAL_EPS):
    return {name: cluster_metrics(cosine_distances(texts, name, embedder), correct, radius)
            for name, radius in (("zero_emb", eps), ("minilm", minilm_eps))}


def summarize_failures(rollouts, cohort, n, limit=4):
    counts, examples = Counter(), {}
    lengths = rollouts.response.sum(1).tolist()
    for i, got in enumerate(rollouts.parsed):
        p = cohort[i // n]
        if got == p.gold:
            reason = "correct"
        elif not rollouts.eos[i] and got is None:
            reason = "hit_token_limit_without_answer"
        elif got is None:
            reason = "unparseable_answer"
        else:
            reason = "wrong_answer"
        counts[reason] += 1
        if reason != "correct" and len(examples.get(reason, [])) < limit:
            examples.setdefault(reason, []).append(
                {"id": p.id, "draw": i % n, "expected": str(p.gold), "extracted": str(got) if got is not None else None,
                 "tokens": lengths[i], "completion_tail": rollouts.texts[i][-400:]})
    return counts, examples


def preflight(model, tok, train, embedder, shape, output, device, limit=GATE_RUNTIME):
    started = time.monotonic()
    zero = {eps: [] for eps in EPS_GRID}
    mini_by_eps = {eps: [] for eps in MINILM_EPS_GRID}
    totals, seconds = [], []
    failures, examples = Counter(), {}
    for start in range(0, shape.preflight, shape.prompts):
        cohort = train[start:start + shape.prompts]
        seeded(SEED + start)
        tick = time.monotonic()
        r = sample(model, tok, cohort, shape.group, 1.0, shape.new_tokens, device,
                   generation_limit=STEP_CEILING)
        seconds.append(time.monotonic() - tick)
        for j, rewards in enumerate(r.rewards):
            texts = r.texts[j*shape.group:(j+1)*shape.group]
            correct = rewards.bool()
            distances = cosine_distances(texts, "zero_emb")
            for eps in EPS_GRID:
                zero[eps].append(cluster_metrics(distances, correct, eps)["K_good"])
            mdist = cosine_distances(texts, "minilm", embedder)
            for meps in MINILM_EPS_GRID:
                mini_by_eps[meps].append(cluster_metrics(mdist, correct, meps)["K_good"])
        totals.extend(r.rewards.sum(1).int().tolist())
        batch_failures, batch_examples = summarize_failures(r, cohort, shape.group)
        failures.update(batch_failures)
        for key, rows in batch_examples.items():
            examples.setdefault(key, [])
            examples[key] = (examples[key] + rows)[:4]
        log(f"preflight {len(totals)}/{shape.preflight} generated in {seconds[-1]:.2f}s")
        if seconds[-1] > STEP_CEILING or time.monotonic() - started > limit:
            break
    active = [i for i, k in enumerate(totals) if 2 <= k < shape.group]
    mini_medians = {me: (statistics.median(xs[i] for i in active) if active else 0.0) for me, xs in mini_by_eps.items()}
    minilm_eps = min(MINILM_EPS_GRID, key=lambda e: (abs(mini_medians[e] - TARGET_K_GOOD), abs(e - NEURAL_EPS), e))
    mini = mini_by_eps[minilm_eps]
    mini_median = mini_medians[minilm_eps]
    medians = {eps: (statistics.median(xs[i] for i in active) if active else 0.0) for eps, xs in zero.items()}
    eps = min(EPS_GRID, key=lambda e: (abs(medians[e] - mini_median), abs(e - 0.45), e))
    avg_zero = statistics.mean(zero[eps][i] for i in active) if active else 0.0
    avg_mini = statistics.mean(mini[i] for i in active) if active else 0.0
    result = {
        "prompts": len(totals), "target_prompts": shape.preflight, "group": shape.group,
        "base_pass1": sum(totals) / (len(totals) * shape.group),
        "active_g2_frac": len(active) / len(totals), "correct_counts": totals,
        "avg_K_good_active": {"zero_emb": avg_zero, "minilm": avg_mini},
        "avg_K_good_all": {"zero_emb": statistics.mean(zero[eps]), "minilm": statistics.mean(mini)},
        "eps": eps, "minilm_eps": minilm_eps,
        "active_median_zero_by_eps": {str(k): v for k, v in medians.items()},
        "active_median_minilm_by_eps": {str(k): v for k, v in mini_medians.items()},
        "active_median_minilm": mini_median, "calibration_within_20_pct": bool(mini_median and
            abs(medians[eps] - mini_median) <= 0.2 * mini_median),
        "failure_counts": failures, "failure_examples": examples, "generation_batch_seconds": seconds,
        "wall_seconds": time.monotonic() - started,
    }
    if max(seconds) > STEP_CEILING:
        result["abort"] = f"generation exceeded {STEP_CEILING:.0f} seconds for one training-sized batch"
    elif len(totals) != shape.preflight or result["wall_seconds"] > limit:
        result["abort"] = "preflight wall deadline"
    elif result["active_g2_frac"] < 0.25 or min(avg_zero, avg_mini) < 1.35:
        result["abort"] = "preflight active fraction or mean good-cluster gate"
    elif not result["calibration_within_20_pct"]:
        result["abort"] = "no zero-embedder radius matched MiniLM median within 20%"
    result["passed"] = "abort" not in result
    dump(output / "preflight.json", result)
    seal(output)
    log(f"preflight passed={result['passed']} active={result['active_g2_frac']:.4f} "
        f"K_good={avg_zero:.4f}/{avg_mini:.4f} eps={eps} minilm_eps={minilm_eps}")
    return result


def positions(mask):
    return (mask.long().cumsum(1) - 1).masked_fill(~mask.bool(), 1)


def hidden_states(model, ids, mask):
    return model.model(input_ids=ids, attention_mask=mask, position_ids=positions(mask),
                       use_cache=False).last_hidden_state


def shifted(model, ids, mask, response):
    hidden = hidden_states(model, ids, mask)[:, :-1]
    active = response[:, 1:].nonzero(as_tuple=True)
    return hidden[active], ids[:, 1:][active], active[0]


def action_logp(head, hidden, labels):
    logits = head(hidden)
    return logits.gather(1, labels[:, None]).squeeze(1) - logits.logsumexp(1)


def surrogate(logp, old, advantages):
    ratio = (logp - old).exp()
    loss = -torch.minimum(ratio * advantages, ratio.clamp(0.80, 1.28) * advantages)
    return loss, (ratio < 0.80) | (ratio > 1.28)


def group_advantages(r, mode, eps, embedder, step, minilm_eps=NEURAL_EPS):
    rewards = r.rewards
    adv = (rewards - rewards.mean(1, keepdim=True)) / (rewards.std(1, correction=0, keepdim=True) + 1e-8)
    radius = minilm_eps if mode == "minilm" else eps
    for j, group in enumerate(rewards):
        text = r.texts[j*len(group):(j+1)*len(group)]
        adv[j] += compute_g2rpo_bonuses(group, text, mode=mode, eps=radius, rng=random.Random(
            (SEED + step) * 1024 + j), embedder=embedder)
    return adv.reshape(-1)


def train_step(model, tok, cohort, embedder, shape, mode, step, eps, optimizer, device, microbatch, minilm_eps=NEURAL_EPS):
    start = time.monotonic()
    seeded(SEED + 1000 + step)
    r = sample(model, tok, cohort, shape.group, 1.0, shape.new_tokens, device,
               retain_old=True, generation_limit=STEP_CEILING)
    generation_seconds = time.monotonic() - start
    if generation_seconds > STEP_CEILING:
        raise StudyStop(f"generation over {STEP_CEILING:.0f} seconds at step {step + 1}: {generation_seconds:.2f}s")
    adv = group_advantages(r, mode, eps, embedder, step, minilm_eps=minilm_eps)
    chosen = torch.where(adv != 0)[0]
    model.train()
    totals = []
    chosen_count = len(chosen)
    token_denominator = r.response.sum().clamp_min(1).float().reciprocal()
    for batch in chosen.split(microbatch):
        if not len(batch):
            break
        idx = batch.to(device)
        resp = r.response[idx]
        hs, labels, rows = shifted(model, r.ids[idx], r.mask[idx], resp)
        old = r.old_logp[idx][:, 1:][resp[:, 1:]]
        scales = token_denominator.expand(len(rows))
        weights = adv[batch].to(device=device, dtype=torch.float32)[rows]
        chunk_stats = []

        def token_loss(h, labels, old, weights, scales):
            lp = action_logp(model.lm_head, h, labels)
            loss, clipped = surrogate(lp, old, weights)
            return (loss * scales).sum(), (clipped * scales).sum().detach()

        for h, y, o, w, scale in zip(*(x.split(1024) for x in (hs, labels, old, weights, scales))):
            chunk_stats.append(checkpoint(token_loss, h, y, o, w, scale, use_reentrant=False))
        if not chunk_stats:
            raise StudyStop("An active group produced zero scored tokens")
        loss, clipped = (torch.stack(x).sum() for x in zip(*chunk_stats))
        loss.backward()
        totals.append(torch.stack((loss.detach(), clipped)))
    loss, clipped = torch.stack(totals).sum(0).tolist() if totals else (0.0, 0.0)
    if not math.isfinite(loss):
        raise StudyStop("Nonfinite training loss")
    optimizer.step()
    delta = optimizer.muon.delta_stats
    if not all(math.isfinite(v) for v in delta):
        raise StudyStop("Nonfinite Muon update")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return {"step": step + 1, "wall_seconds": time.monotonic() - start,
            "generation_seconds": generation_seconds, "loss": loss, "sampler_outside_clip": clipped,
            "reward_mean": float(r.rewards.mean()), "active_rows": chosen_count,
            "active_g2_frac": float(((r.rewards.sum(1) >= 2) & (r.rewards.sum(1) < shape.group)).double().mean()),
            "delta_stats": delta}


def pass_at_n(n, successes, k):
    return 1 - (math.comb(n - successes, k) / math.comb(n, k))


@torch.no_grad()
def token_entropy(model, r, microbatch):
    # Measure untempered policy entropy over valid response tokens, including EOS.
    values = []
    for i in range(0, len(r.ids), microbatch):
        end = i + microbatch
        hs, _, rows = shifted(model, r.ids[i:end], r.mask[i:end], r.response[i:end])
        sums = torch.zeros(len(r.ids[i:end]), device=r.ids.device)
        for h, row in zip(hs.split(1024), rows.split(1024)):
            lp = model.lm_head(h).log_softmax(-1)
            entropy = -(lp.exp() * lp).sum(-1)
            sums.scatter_add_(0, row, entropy)
        values.extend(sums.tolist())
    return values, r.response.sum(1).tolist()


@contextmanager
def capture_routes(model):
    routes = []
    hooks = [layer.mlp.gate.register_forward_hook(lambda _, __, out: routes.append(out[2]))
             for layer in model.model.layers]
    try:
        yield routes
    finally:
        for hook in hooks:
            hook.remove()


def route_summary(counts):
    p = counts.double() / counts.sum(1, keepdim=True)
    size = p.shape[1]
    sorted_p = p.sort(1).values
    rank = torch.arange(1, size + 1, device=p.device)
    return {"expert_entropy": float(-(p * p.clamp_min(1e-20).log()).sum(1).mean()),
            "expert_gini": float((sorted_p * (2*rank - size - 1)).sum(1).mean() / size),
            "expert_counts": counts.cpu().tolist()}


def k3_logps(current, base):
    logratio = base - current
    return (current.exp() * (logratio.expm1() - logratio)).sum(1)


@torch.no_grad()
def general_eval(model, tok, texts, shape, device, reference=None):
    encoded = tok(texts, return_tensors="pt", truncation=True, padding=True,
                  max_length=shape.text_tokens).to(device)
    new_reference, nll_parts, kl_parts, token_count = [], [], [], 0
    num_experts = model.config.num_experts
    counts = torch.zeros((model.config.num_hidden_layers, num_experts), device=device, dtype=torch.int64)
    for i in range(0, len(texts), 8):
        ids = encoded.input_ids[i:i+8]
        mask = encoded.attention_mask[i:i+8]
        valid = mask.flatten().bool()
        with capture_routes(model) as routes:
            h = hidden_states(model, ids, mask)
        if len(routes) != counts.shape[0]:
            raise StudyStop("Missing actual MoE dispatch indices")
        indices = torch.stack(routes).flatten(1)
        routed = valid.repeat_interleave(model.config.num_experts_per_tok).expand_as(indices)
        counts.scatter_add_(1, indices, routed.long())
        targets = (mask[:, :-1] & mask[:, 1:]).bool()
        hidden = h[:, :-1][targets]
        labels = ids[:, 1:][targets]
        token_count += len(labels)
        if reference is None:
            new_reference.append(hidden.cpu())
            base = hidden
        else:
            base = reference[i // 8].to(device)
            if hidden.shape != base.shape:
                raise StudyStop("General text reference token alignment failed")
        for h_chunk, b_chunk, y in zip(hidden.split(512), base.split(512), labels.split(512)):
            current = model.lm_head(h_chunk).log_softmax(-1)
            nll_parts.append(-current.gather(1, y[:, None]).sum(dtype=torch.float64))
            if reference is not None:
                base_lp = model.lm_head(b_chunk).log_softmax(-1)
                kl_parts.append(k3_logps(current, base_lp).sum(dtype=torch.float64))
    return ({"nll": float(torch.stack(nll_parts).sum()) / token_count,
             "k3": float(torch.stack(kl_parts).sum()) / token_count if kl_parts else 0.0,
             "tokens": token_count, **route_summary(counts)}, new_reference)


@torch.no_grad()
def evaluate(model, tok, cohort, embedder, shape, eps, device, microbatch, minilm_eps=NEURAL_EPS):
    rows, failures, samples = [], Counter(), {}
    n = shape.draws
    eval_prompts = max(1, min(32, 256 // max(1, n))) if device.type == "cuda" else 2 * shape.prompts
    for start in range(0, len(cohort), eval_prompts):
        batch = cohort[start:start + eval_prompts]
        seeded(SEED + 100_000 + start)
        r = sample(model, tok, batch, n, 0.7, shape.new_tokens, device)
        entropies, lengths = token_entropy(model, r, microbatch)
        counts, examples = summarize_failures(r, batch, n)
        failures.update(counts)
        for key, rr in examples.items():
            samples[key] = (samples.get(key, []) + rr)[:4]
        for j, p in enumerate(batch):
            idx = slice(j*n, (j+1)*n)
            hits = r.rewards[j].int().tolist()
            rows.append({"id": p.id, "hits": hits,
                         **{f"pass@{k}": pass_at_n(n, sum(hits), k) for k in (1, 4, 8)},
                         **metrics_for_group(r.texts[idx], r.rewards[j].bool(), embedder, eps, minilm_eps=minilm_eps),
                         "token_entropy": sum(entropies[idx]) / sum(lengths[idx]),
                         "tokens": sum(lengths[idx])})
        log(f"evaluation {len(rows)}/{len(cohort)}")
    summary = {key: statistics.mean(row[key] for row in rows) for key in ("pass@1", "pass@4", "pass@8")}
    summary["token_entropy"] = sum(row["token_entropy"]*row["tokens"] for row in rows) / sum(row["tokens"] for row in rows)
    for clusterer in ("zero_emb", "minilm"):
        for field in ("K_good", "L_y", "K_eff"):
            vals = [r[clusterer][field] for r in rows if r[clusterer][field] is not None]
            summary[f"{clusterer}_{field}"] = statistics.mean(vals) if vals else None
    return {"math": summary, "math_rows": rows, "failure_counts": failures, "failure_examples": samples}


def weight_displacement(model, frozen_base):
    totals = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        # Chunk along the leading dimension, including one packed expert at a time.
        for current, original in zip(p.detach().split(1 if p.ndim == 3 else max(1, len(p))),
                                     frozen_base[name].split(1 if p.ndim == 3 else max(1, len(p)))):
            totals.append((current.float() - original.to(device=p.device).float()).square().sum(dtype=torch.float64))
    return math.sqrt(float(torch.stack(totals).sum()))


@torch.no_grad()
def reset_weights(model, base):
    for name, param in model.named_parameters():
        if name in base:
            param.copy_(base[name])


def arm_checkpoint(path, model, signature, arm, history):
    state = {name: p.detach().cpu() for name, p in model.named_parameters() if p.requires_grad}
    stage = path.with_suffix(".tmp")
    torch.save({"signature": signature, "arm": arm, "history": history, "weights": state}, stage)
    stage.replace(path)


def eval_receipt(model, tok, cohort, passages, embedder, shape, eps, device, microbatch,
                 *, expected_router, before, ref, history, displacement, started, minilm_eps=NEURAL_EPS):
    model.eval()
    math_eval = evaluate(model, tok, cohort, embedder, shape, eps, device, microbatch, minilm_eps=minilm_eps)
    general, new_ref = general_eval(model, tok, passages, shape, device, ref)
    changed, proposed, stored_sq, intended_sq = map(sum, zip(*(s["delta_stats"] for s in history))) if history else (0,0,0,0)
    return ({"router_sha256_before": before, "router_sha256_after": require_router(model, expected_router),
             "steps": len(history), "step_rows": history, "general": general, "dW_F": displacement,
             "delta_survival": changed / proposed if proposed else None,
             "changed_entries": int(changed), "proposed_entries": int(proposed),
             "update_energy_ratio": stored_sq / intended_sq if intended_sq else None,
             "peak_vram_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else 0,
             "wall_seconds": time.monotonic() - started, **math_eval}, new_ref)


def record(output, report):
    dump(output / "run.json", report)
    seal(output)


def run_loaded(args, shape, model, tok, train, cohort, passages, data_ids, embedder, device):
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    local_start = time.monotonic()
    started_epoch = time.time()
    sig_files = [ROOT / name for name in ("g2rpo_s55.py", "study_s55.py", "artifacts_s55.py")]
    if (ROOT / "PREREG_STUDY55.md").is_file():
        sig_files.insert(0, ROOT / "PREREG_STUDY55.md")
    signature = source_signature(sig_files)
    routers = configure_model(model)
    config = {"model": MODEL, "model_revision": MODEL_REV, "seed": SEED, "shape": shape.__dict__,
              "dtype": "bfloat16", "muon_lr": 1e-4, "adamw_lr": 1e-5, "kl_coef": 0,
              "microbatch": args.microbatch, "temperature_train": 1.0, "temperature_eval": 0.7,
              "std_correction": 0, "group_loss": "mean over all valid response tokens"}
    prior = None
    if (output / "SHA256SUMS.txt").exists():
        check_hashes(output)
        prior = read(output, "run.json")
        if any(prior[key] != value for key, value in {"signature": signature, "config": config,
                                                      "data_ids": data_ids, "router_sha256": routers}.items()):
            raise StudyStop("Resume code, data or frozen router identity mismatch")
    report = prior or {"signature": signature, "config": config, "data_ids": data_ids,
                       "router_sha256": routers, "started_at": now(), "completed": []}
    if prior and set(report["completed"]) != {a for a in ("base", *ARMS) if (output / f"{a}.json").exists()}:
        raise StudyStop("Resume completion list differs from sealed arm results")
    if args.checkpoint.is_file() and report["completed"]:
        saved = torch.load(args.checkpoint, map_location="cpu", weights_only=True, mmap=True)
        if saved["signature"] == signature and saved["arm"] in report["completed"]:
            args.checkpoint.unlink()
        del saved
    if report.get("status") == "complete":
        return 0
    report["status"] = "preflight"
    record(output, report)
    try:
        gate = read(output, "preflight.json") if (output / "preflight.json").exists() else preflight(
            model, tok, train, embedder, shape, output, device, args.preflight_seconds)
        if not gate["passed"]:
            raise StudyStop(gate["abort"])
        if args.mode == "preflight":
            report["status"] = "preflight_passed"
            record(output, report)
            return 0
        eps = gate["eps"]
        minilm_eps = gate["minilm_eps"]
        report["status"] = "running"
        record(output, report)
        frozen_base = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
        if "base" not in report["completed"]:
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            t0 = time.monotonic()
            base, reference = eval_receipt(model, tok, cohort, passages, embedder, shape, eps, device,
                                           args.microbatch, expected_router=routers, before=routers,
                                           ref=None, history=[], displacement=0.0, started=t0,
                                           minilm_eps=minilm_eps)
            dump(output / "base.json", base)
            report["completed"].append("base")
            record(output, report)
        else:
            base = read(output, "base.json")
            model.eval()
            _, reference = general_eval(model, tok, passages, shape, device)
        checkpoint_path = args.checkpoint
        for arm, mode in ARMS.items():
            if arm in report["completed"]:
                continue
            t0 = time.monotonic()
            reset_weights(model, frozen_base)
            before = require_router(model, routers)
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            steps = report.get("steps", shape.steps)
            history = []
            if checkpoint_path.is_file():
                saved = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
                if saved["signature"] != signature or saved["arm"] != arm or len(saved["history"]) != steps:
                    raise StudyStop("Checkpoint is inconsistent with next arm and fixed horizon")
                reset_weights(model, saved["weights"])
                history = saved["history"]
                del saved
            else:
                opt = Update(model, SEED + 14_000)
                while len(history) < steps:
                    t = len(history)
                    offset = shape.preflight + t * shape.prompts
                    batch = train[offset:offset + shape.prompts]
                    row = train_step(model, tok, batch, embedder, shape, mode, t, eps, opt, device, args.microbatch, minilm_eps=minilm_eps)
                    history.append(row)
                    log(f"{arm} step={t+1} seconds={row['wall_seconds']:.2f} "
                        f"generation={row['generation_seconds']:.2f} active={row['active_rows']}")
                    report["progress"] = {"arm": arm, "step": row}
                    if row["wall_seconds"] > STEP_CEILING:
                        raise StudyStop(f"{arm} step {t + 1} exceeded {STEP_CEILING:.0f} seconds")
                    if arm == next(iter(ARMS)) and t == 1 and "steps" not in report:
                        per_step = max(r["wall_seconds"] for r in history)
                        elapsed = time.monotonic() - local_start + args.startup_seconds
                        budget = min(FULL_TARGET, elapsed + args.deadline - time.time()) if args.deadline else FULL_TARGET
                        horizons = [h for h in (steps, 12, 8) if h <= steps]
                        projections = {h: elapsed + (4 * h - 2) * per_step + 4 * base["wall_seconds"] for h in horizons}
                        chosen = next((h for h in horizons if projections[h] <= budget), None)
                        if chosen is None:
                            steps = horizons[-1]
                            report["steps"] = steps
                            record(output, report)
                            raise StudyStop("Four arms and held-out evaluations exceed the guarded window at the minimum authorized horizon")
                        if chosen != steps:
                            orig_steps = steps
                            steps = chosen
                            note = {"at": now(), "original_steps": orig_steps, "steps": steps, "target_seconds": budget,
                                    "projections": projections,
                                    "mean_observed_seconds_per_step": statistics.mean(r["wall_seconds"] for r in history)}
                            report["amendment"] = note
                            args.status.write_text(f"## {note['at']} horizon amendment\n\n"
                                                   f"A0 first two steps project {projections[orig_steps]:.1f} s at {orig_steps} steps; "
                                                   f"adapted to {steps} steps (projected {projections[steps]:.1f} s <= budget {budget:.1f} s).\n")
                        report["steps"] = steps
                        record(output, report)
                    if args.deadline and time.time() >= args.deadline:
                        raise StudyStop("Runtime deadline")
                del opt
                require_router(model, routers)
                arm_checkpoint(checkpoint_path, model, signature, arm, history)
            displacement = weight_displacement(model, frozen_base)
            result, _ = eval_receipt(model, tok, cohort, passages, embedder, shape, eps, device,
                                     args.microbatch, expected_router=routers, before=before,
                                     ref=reference, history=history, displacement=displacement, started=t0,
                                     minilm_eps=minilm_eps)
            result["arm"] = arm
            dump(output / f"{arm}.json", result)
            report["completed"].append(arm)
            report["steps"] = steps
            report.pop("progress", None)
            record(output, report)
            checkpoint_path.unlink(missing_ok=True)
        report["status"] = "complete"
        report["wall_seconds"] = time.time() - started_epoch + args.startup_seconds
        record(output, report)
        return 0
    except (StudyStop, torch.OutOfMemoryError) as error:
        report["status"] = "aborted"
        report["abort"] = str(error) if isinstance(error, StudyStop) else "CUDA out of memory"
        record(output, report)
        log(f"STOP {report['abort']}")
        return 2


def main():
    from transformers import AutoModelForCausalLM, AutoTokenizer
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("preflight", "run"), required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "out")
    parser.add_argument("--checkpoint", type=Path, default=ROOT / ".ops/awaiting_eval.pt")
    parser.add_argument("--status", type=Path, default=ROOT / ".ops/horizon_amendment.md")
    parser.add_argument("--microbatch", type=int, default=8)
    parser.add_argument("--deadline", type=float)
    parser.add_argument("--job-start", type=float, default=time.time())
    parser.add_argument("--preflight-seconds", type=float, default=GATE_RUNTIME)
    args = parser.parse_args()
    if args.microbatch < 1:
        parser.error("--microbatch must be positive")
    device = torch.device("cuda")
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise SystemExit("A CUDA GPU with native BF16 support is required.")
    shape = Shape()
    tok = AutoTokenizer.from_pretrained(MODEL, revision=MODEL_REV, padding_side="left")
    train, test, passages, ids = load_data(tok, shape)
    embedder = load_minilm()
    torch.set_num_threads(min(4, torch.get_num_threads()))
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=MODEL_REV, torch_dtype=torch.bfloat16, device_map="cuda",
        attn_implementation="sdpa", experts_implementation="grouped_mm",
    )
    if model.generation_config.eos_token_id is None or tok.pad_token_id is None:
        raise SystemExit("Pinned checkpoint requires explicit EOS and pad IDs.")
    # Warm up CUDA kernels (grouped_mm, SDPA, FP32 head) once before timing preflight.
    model.eval()
    with torch.no_grad():
        warm_in = tok([train[0].prompt], padding=True, add_special_tokens=False, return_tensors="pt").to(device)
        _ = model.generate(**warm_in, max_new_tokens=4, do_sample=False, use_cache=True,
                           eos_token_id=model.generation_config.eos_token_id, pad_token_id=tok.pad_token_id)
        torch.cuda.synchronize(device)
    from transformers.integrations import moe as _moe
    _e0 = model.model.layers[0].mlp.experts
    _can_gm = _moe._can_use_grouped_mm(
        torch.empty((16, _e0.hidden_dim), device=device, dtype=torch.bfloat16),
        _e0.gate_up_proj.transpose(-2, -1),
        torch.arange(1, _e0.num_experts + 1, device=device, dtype=torch.int32),
    )
    args.startup_seconds = max(0, time.time() - args.job_start)
    log(f"loaded+warmed pinned model, datasets and MiniLM in {args.startup_seconds:.2f}s "
        f"(torch={torch.__version__}, cap={torch.cuda.get_device_capability(device)}, grouped_mm={_can_gm})")
    return run_loaded(args, shape, model, tok, train, test, passages, ids, embedder, device)


if __name__ == "__main__":
    raise SystemExit(main())
