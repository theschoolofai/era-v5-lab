"""Draft heads for self-speculative decoding on a frozen base model: a t+2 head of Team 5's design against a DeepSeek-style
MTP module (proxy results on a public model, not a production claim).

Team 5's model has an optional MTP head (`teams/05-architecture/harness/week2/model.py`, `mtp_head`): one
Linear(n_embd, vocab) on the final hidden state h_t, trained on token t+2. DeepSeek-V3's MTP module also sees the next
token: it combines h_t with the embedding of token t+1, runs a block and uses the shared output head. This script trains
both on the same frozen base model, data and token budget, then uses each for greedy self-speculative decoding with one
draft token: the base model checks [x_{t+1}, draft] in one forward and keeps the draft only if it is its own greedy token.

  A  (Team 5's design): logits_{t+2} = W_A h_t, W_A a separate vocab x d matrix started from the base output head.
  B  (DeepSeek-style):  z = W_p [norm(h_t); norm(E x_{t+1})]; u = z + MLP(norm(z)); logits_{t+2} = head(norm(u)), with
     the base model's embedding E and output head frozen and shared (W_p, the MLP and the norms train).
  Bh (ablation): B without x_{t+1} (its embedding input is zero, so that half of W_p stays at zero).

Subcommands:
  prepare  --model DIR --train PARQUET --heldout PARQUET --out DIR [--train-tokens N] [--heldout-tokens N]
  train      --model DIR --data DIR --arm A|B|Bh --seed S --out FILE [--steps N] [--lr LR] [--stop-after N]
  eval       --model DIR --data DIR --ckpt FILE --out FILE [--prompts N] [--new-tokens N] [--draft-dtype fp32|bf16]
  diverge    --model DIR --data DIR --ckpt FILE --out FILE [--prompts N] [--new-tokens N] [--dtype bf16|fp32] [--cpu]
  data-check --train PARQUET --heldout PARQUET --data DIR --out FILE
  report     results/*.json
"""
import argparse
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

T = 1024          # tokens per training and teacher-forced row
B = 4             # rows per step
ROW = 4096        # decoding prompts: the first PROMPT_LEN tokens of each ROW-token slice of the held-out tokens
PROMPT_LEN = 128


def device():
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def sync(dev):
    if dev.type == "mps":
        torch.mps.synchronize()
    elif dev.type == "cuda":
        torch.cuda.synchronize()


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def load_base(model_dir, dev, dtype=torch.bfloat16):
    from transformers import AutoModelForCausalLM
    m = AutoModelForCausalLM.from_pretrained(model_dir, dtype=dtype).to(dev).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class HeadA(nn.Module):
    """Team 5's mtp_head: one vocab x d matrix on h_t (here started from the base output head, then trained)."""

    def __init__(self, base):
        super().__init__()
        self.W = nn.Parameter(base.lm_head.weight.detach().float().clone())

    def forward(self, h, next_ids=None):
        return (h.to(self.W.dtype) @ self.W.t()).float()


class HeadB(nn.Module):
    """DeepSeek-style MTP module with the base embedding and output head frozen and shared."""

    def __init__(self, base, hidden_mult=2, use_next=True):
        super().__init__()
        d = base.config.hidden_size
        self.use_next = use_next
        self.embed, self.head = base.model.embed_tokens, base.lm_head
        self.n_h, self.n_e, self.n_z, self.n_u = (nn.RMSNorm(d) for _ in range(4))
        self.proj = nn.Linear(2 * d, d, bias=False)
        with torch.no_grad():                       # start as z = norm(h_t): the first half is the identity, the second 0
            self.proj.weight.zero_()
            self.proj.weight[:, :d].copy_(torch.eye(d))
        self.up = nn.Linear(d, hidden_mult * d, bias=False)
        self.gate = nn.Linear(d, hidden_mult * d, bias=False)
        self.down = nn.Linear(hidden_mult * d, d, bias=False)
        nn.init.zeros_(self.down.weight)            # the block starts as the identity

    def forward(self, h, next_ids):
        e = self.embed(next_ids).float()
        if not self.use_next:                       # Bh: the same module without the next token
            e = torch.zeros_like(e)
        z = self.proj(torch.cat([self.n_h(h.float()), self.n_e(e)], -1))
        x = self.n_z(z)
        u = z + self.down(F.silu(self.gate(x)) * self.up(x))
        return self.head(self.n_u(u).to(self.head.weight.dtype)).float()


def make_head(arm, base):
    return {"A": lambda: HeadA(base), "B": lambda: HeadB(base), "Bh": lambda: HeadB(base, use_next=False)}[arm]()


def trainable(head):
    return [p for n, p in head.named_parameters() if p.requires_grad and not n.startswith(("embed.", "head."))]


def head_state(head):
    """What a checkpoint keeps: the head's own weights, not the shared embedding and output head."""
    return {k: v.detach().cpu() for k, v in head.state_dict().items() if not k.startswith(("embed.", "head."))}


def draft_logits(base, head, ids):
    """Teacher-forced drafts: from position t (hidden state h_t, true next token ids[t+1]), the logits for ids[t+2].
    Returns (logits [B, T-2, V], targets [B, T-2], h [B, T, d]); the base model runs without gradients."""
    with torch.no_grad():
        h = base.model(input_ids=ids).last_hidden_state          # after the final norm
    return head(h[:, :-2], ids[:, 1:-1]), ids[:, 2:], h


# ---------------------------------------------------------------- prepare
def prepare(a):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.model)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    weights = sorted(Path(a.model).glob("*.safetensors"))
    meta = {"model_weights_sha256": {w.name: sha256(w) for w in weights}, "eos": tok.eos_token_id}
    for name, path, limit in (("train", a.train, a.train_tokens), ("heldout", a.heldout, a.heldout_tokens)):
        ids, docs = [], 0
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=256):
            for text in batch.column(0).to_pylist():
                ids.extend(tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id])
                docs += 1
                if len(ids) >= limit:
                    break
            if len(ids) >= limit:
                break
        arr = np.asarray(ids[:limit], dtype=np.int32)
        np.save(out / f"{name}.npy", arr)
        meta[name] = {"source_sha256": sha256(path), "docs": docs, "tokens": int(arr.size),
                      "npy_sha256": sha256(out / f"{name}.npy")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(meta))


# ---------------------------------------------------------------- train
def train(a):
    dev = device()
    torch.manual_seed(a.seed)
    base = load_base(a.model, dev)
    head = make_head(a.arm, base).to(dev)
    data = np.load(Path(a.data) / "train.npy")
    rows = data[: (data.size // T) * T].reshape(-1, T)
    order = np.random.default_rng(a.seed).permutation(len(rows))
    steps = min(a.steps, len(order) // B)
    params = trainable(head)
    opt = torch.optim.AdamW(params, lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    warm = max(1, steps // 20)
    log = []
    t0 = time.time()
    for step in range(min(steps, a.stop_after or steps)):
        lr = a.lr * min(1.0, (step + 1) / warm) * 0.5 * (1 + math.cos(math.pi * step / steps))
        for g in opt.param_groups:
            g["lr"] = lr
        ids = torch.from_numpy(rows[order[step * B:(step + 1) * B]].astype(np.int64)).to(dev)
        logits, target, _ = draft_logits(base, head, ids)
        loss = F.cross_entropy(logits.reshape(-1, logits.shape[-1]), target.reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if step % 25 == 0 or step == steps - 1:
            sync(dev)
            log.append({"step": step, "loss": round(loss.item(), 4), "lr": lr, "s": round(time.time() - t0, 1)})
            print(json.dumps(log[-1]), flush=True)
    if a.stop_after:
        return                                       # a check run: the log above is the output
    torch.save({"arm": a.arm, "seed": a.seed, "steps": steps, "tokens": steps * B * T, "lr": a.lr,
                "state": head_state(head), "log": log, "seconds": round(time.time() - t0, 1)}, a.out)


# ---------------------------------------------------------------- decoding
def top2_gap(logits):
    v = logits.float().topk(2).values
    return (v[0] - v[1]).item()


@torch.no_grad()
def plain_greedy(base, prompt, n, gaps=None):
    """n greedy tokens, one forward per token. With `gaps`, appends each token's top-2 logit gap."""
    from transformers import DynamicCache
    out = base.model(input_ids=prompt, past_key_values=DynamicCache(), use_cache=True)
    toks = []
    while True:
        lg = base.lm_head(out.last_hidden_state[:, -1])[0]
        if gaps is not None:
            gaps.append(top2_gap(lg))
        nxt = lg.argmax().view(1, 1)
        toks.append(nxt.item())
        if len(toks) == n:
            return toks
        out = base.model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)


@torch.no_grad()
def spec_greedy(base, head, prompt, n, gaps=None):
    """n greedy tokens with one draft per forward: the base model checks [x1, draft] together and keeps the draft only
    if it is its own greedy token after x1. Returns (tokens, {"forwards", "accepted"})."""
    from transformers import DynamicCache
    out = base.model(input_ids=prompt, past_key_values=DynamicCache(), use_cache=True)
    h = out.last_hidden_state[:, -1:]                        # hidden state whose greedy next token is x1
    lg = base.lm_head(h)[0, 0]
    if gaps is not None:
        gaps.append(top2_gap(lg))
    x1 = lg.argmax().view(1, 1)
    toks, cache = [x1.item()], out.past_key_values
    forwards = accepted = 0
    while len(toks) < n:
        d = head(h, x1).argmax(-1)                           # [1, 1]: the draft for the token after x1
        out = base.model(input_ids=torch.cat([x1, d], 1), past_key_values=cache, use_cache=True)
        forwards += 1
        hs = out.last_hidden_state                           # [1, 2, d]
        lgs = base.lm_head(hs)[0]                            # [2, V]: the greedy token after x1, and after d
        g = lgs.argmax(-1)
        if g[0].item() == d.item():                          # accepted: d follows x1, and g[1] follows d
            accepted += 1
            toks += [d.item(), g[1].item()]
            if gaps is not None:
                gaps += [top2_gap(lgs[0]), top2_gap(lgs[1])]
            h, x1 = hs[:, 1:2], g[1].view(1, 1)
        else:                                                # rejected: keep the base model's token, drop d from the cache
            toks.append(g[0].item())
            if gaps is not None:
                gaps.append(top2_gap(lgs[0]))
            out.past_key_values.crop(-1)
            h, x1 = hs[:, 0:1], g[0].view(1, 1)
        cache = out.past_key_values
    return toks[:n], {"forwards": forwards, "accepted": accepted}


def prompt_rows(held, prompts):
    rows = held[: (held.size // ROW) * ROW].reshape(-1, ROW)
    if prompts >= len(rows):
        raise SystemExit(f"--prompts {prompts}: the held-out tokens give only {len(rows) - 1} prompts and a warm-up")
    return rows


def as_prompt(row, dev):
    return torch.from_numpy(row[:PROMPT_LEN].astype(np.int64))[None].to(dev)


# ---------------------------------------------------------------- eval
@torch.no_grad()
def teacher_forced(base, head, held, n_rows=48):
    """Held-out, teacher-forced, every head given the true t+1 (as in training): how often the draft for t+2 is the true
    t+2 token, and how often it is the base model's own greedy choice for t+2 after the true t+1 (what a check compares
    it with); and the base model's own top-1 for t+1 on the same rows, for scale."""
    dev = base.lm_head.weight.device
    rows = held[: (held.size // T) * T].reshape(-1, T)[:n_rows]
    hit2 = hit_g = n2 = hit1 = n1 = 0
    for i in range(0, len(rows), B):
        ids = torch.from_numpy(rows[i:i + B].astype(np.int64)).to(dev)
        logits, target, h = draft_logits(base, head, ids)
        draft = logits.argmax(-1)                                    # [B, T-2]: from position t, for token t+2
        greedy = base.lm_head(h[:, :-1]).argmax(-1)                  # [B, T-1]: from position t, for token t+1
        hit2 += (draft == target).sum().item()
        hit_g += (draft == greedy[:, 1:]).sum().item()               # the base model's choice for t+2, from t+1
        n2 += target.numel()
        hit1 += (greedy == ids[:, 1:]).sum().item()
        n1 += ids[:, 1:].numel()
    return {"heldout_positions": n2, "draft_top1_t2": hit2 / n2, "draft_top1_vs_base_greedy_t2": hit_g / n2,
            "base_top1_t1": hit1 / n1}


@torch.no_grad()
def speculative(base, head, held, prompts, new_tokens):
    """Timed greedy decoding, plain and speculative, on the same prompts; the order alternates per prompt, after an
    untimed warm-up of both on the last slice (not a timed prompt)."""
    dev = base.lm_head.weight.device
    rows = prompt_rows(held, prompts)
    warm = as_prompt(rows[-1], dev)
    plain_greedy(base, warm, 32)
    spec_greedy(base, head, warm, 32)
    per = []
    for p in range(prompts):
        prompt = as_prompt(rows[p], dev)
        r = {}
        for which in (("plain", "spec") if p % 2 == 0 else ("spec", "plain")):
            sync(dev)
            t = time.perf_counter()
            if which == "plain":
                r["plain"] = plain_greedy(base, prompt, new_tokens)
            else:
                r["spec"], r["stats"] = spec_greedy(base, head, prompt, new_tokens)
            sync(dev)
            r[which + "_s"] = time.perf_counter() - t
        first = next((i for i, (x, y) in enumerate(zip(r["plain"], r["spec"])) if x != y), None)
        per.append({"prompt": p, "plain_s": round(r["plain_s"], 4), "spec_s": round(r["spec_s"], 4), **r["stats"],
                    "first_difference": first})
    t_plain = sum(x["plain_s"] for x in per)
    t_spec = sum(x["spec_s"] for x in per)
    fw = sum(x["forwards"] for x in per)
    acc = sum(x["accepted"] for x in per)
    ratio = sorted(x["plain_s"] / x["spec_s"] for x in per)
    return {"prompts": prompts, "new_tokens": new_tokens, "prompt_len": PROMPT_LEN, "drafts": fw, "accepted": acc,
            "acceptance": acc / fw,
            "tokens_per_forward": prompts * (new_tokens - 1) / fw,      # tokens after the first, per checking forward
            "plain_tok_s": prompts * new_tokens / t_plain, "spec_tok_s": prompts * new_tokens / t_spec,
            "speedup": t_plain / t_spec,
            "speedup_per_prompt": {"min": ratio[0], "median": float(np.median(ratio)), "max": ratio[-1]},
            # one checking forward (draft + 2-token forward) against one plain forward, prompt passes included
            "check_step_vs_plain_step": (t_spec / fw) / (t_plain / (prompts * (new_tokens - 1))),
            "prompts_differing_from_plain_greedy": sum(x["first_difference"] is not None for x in per),
            "per_prompt": per}


def load_head(a, base, dev):
    ck = torch.load(a.ckpt, map_location="cpu")
    head = make_head(ck["arm"], base).to(dev)
    missing = head.load_state_dict({k: v.to(dev) for k, v in ck["state"].items()}, strict=False)
    assert not [k for k in missing.missing_keys if not k.startswith(("embed.", "head."))], missing
    return ck, head.eval()


def evaluate(a):
    import transformers
    dev = device()
    base = load_base(a.model, dev)
    ck, head = load_head(a, base, dev)
    if a.draft_dtype == "bf16":
        if ck["arm"] != "A":
            raise SystemExit("--draft-dtype bf16 is for head A (its own vocab x d matrix)")
        head.W.data = head.W.data.to(torch.bfloat16)
    held = np.load(Path(a.data) / "heldout.npy")
    res = {"arm": ck["arm"], "seed": ck["seed"], "train_tokens": ck["tokens"], "lr": ck["lr"], "draft_dtype": a.draft_dtype,
           "final_train_loss": ck["log"][-1]["loss"] if ck["log"] else None, "train_seconds": ck["seconds"],
           "trainable_params": sum(v.numel() for v in ck["state"].values()),
           **teacher_forced(base, head, held),
           **speculative(base, head, held, a.prompts, a.new_tokens),
           "device": str(dev), "torch": torch.__version__, "transformers": transformers.__version__,
           "data": json.loads((Path(a.data) / "meta.json").read_text())}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps({k: v for k, v in res.items() if k not in ("per_prompt", "data")}))


@torch.no_grad()
def diverge(a):
    """Where speculative and plain greedy text first differ, and the base model's top-2 logit gap there in each path.
    A gap near zero means an argmax tie broken differently by rounding (the 2-token checking forward against the
    1-token plain forward), not a checking error."""
    dev = torch.device("cpu") if a.cpu else device()
    base = load_base(a.model, dev, torch.float32 if a.dtype == "fp32" else torch.bfloat16)
    _, head = load_head(a, base, dev)
    rows = prompt_rows(np.load(Path(a.data) / "heldout.npy"), a.prompts)
    out_rows = []
    for p in range(a.prompts):
        prompt = as_prompt(rows[p], dev)
        g_plain, g_spec = [], []
        plain = plain_greedy(base, prompt, a.new_tokens, g_plain)
        spec, _ = spec_greedy(base, head, prompt, a.new_tokens, g_spec)
        first = next((i for i, (x, y) in enumerate(zip(plain, spec)) if x != y), None)
        out_rows.append({"prompt": p, "first_difference": first,
                         "gap_plain_at_first": g_plain[first] if first is not None else None,
                         "gap_spec_at_first": g_spec[first] if first is not None else None,
                         "median_gap_plain": float(np.median(g_plain))})
        print(json.dumps(out_rows[-1]), flush=True)
    diverged = [r for r in out_rows if r["first_difference"] is not None]
    summary = {"prompts": a.prompts, "new_tokens": a.new_tokens, "diverged": len(diverged),
               "max_gap_at_first_difference": max((max(r["gap_plain_at_first"], r["gap_spec_at_first"])
                                                   for r in diverged), default=None),
               "median_of_median_gap_plain": float(np.median([r["median_gap_plain"] for r in out_rows])),
               "dtype": a.dtype, "device": str(dev), "torch": torch.__version__}
    Path(a.out).write_text(json.dumps({"summary": summary, "rows": out_rows}, indent=1))
    print(json.dumps(summary))


def data_check(a):
    """Whether any held-out document used is in the training file (all its documents, not only the slice used):
    sha256 of the whitespace-normalised, lower-cased text."""
    import pyarrow.parquet as pq
    meta = json.loads((Path(a.data) / "meta.json").read_text())

    def keys(path, limit=None):
        out = []
        for batch in pq.ParquetFile(path).iter_batches(columns=["text"], batch_size=1024):
            out += [hashlib.sha256(" ".join(t.split()).lower().encode()).hexdigest() for t in batch.column(0).to_pylist()]
            if limit and len(out) >= limit:
                break
        return out[:limit] if limit else out

    train_all = keys(a.train)
    train_used = set(train_all[: meta["train"]["docs"]])
    held = keys(a.heldout, meta["heldout"]["docs"])
    res = {"train_source_sha256": sha256(a.train), "heldout_source_sha256": sha256(a.heldout),
           "train_docs_in_file": len(train_all), "train_docs_used": len(train_used), "heldout_docs_used": len(held),
           "heldout_docs_in_training_slice": sum(k in train_used for k in held),
           "heldout_docs_in_training_file": sum(k in set(train_all) for k in held),
           "rule": "sha256 of the whitespace-normalised, lower-cased document text"}
    Path(a.out).write_text(json.dumps(res, indent=1))
    print(json.dumps(res))


def bootstrap_speedup(per, n=2000, seed=0):
    """95% interval of the speed-up (total plain time / total speculative time) over prompts resampled with replacement."""
    plain = np.array([x["plain_s"] for x in per])
    spec = np.array([x["spec_s"] for x in per])
    idx = np.random.default_rng(seed).integers(0, len(per), (n, len(per)))
    r = plain[idx].sum(1) / spec[idx].sum(1)
    return float(np.quantile(r, 0.025)), float(np.quantile(r, 0.975))


def label(r):
    if r["train_tokens"] == 0:
        return r["arm"] + " (untrained)"
    default = 1e-4 if r["arm"] == "A" else 1e-3
    extra = [f"lr {r['lr']:g}"] if r["lr"] != default else []
    extra += ["bf16 draft"] if r.get("draft_dtype") == "bf16" else []
    return r["arm"] + (f" ({', '.join(extra)})" if extra else "")


def report(a):
    """The README's tables, from the results files."""
    order = {"A": 0, "B": 1, "Bh": 2}
    evals = sorted((json.loads(Path(f).read_text()) for f in a.files if f.endswith(".eval.json")),
                   key=lambda r: (r["train_tokens"] > 0, order[r["arm"]], r["lr"], r.get("draft_dtype", ""), r["seed"]))
    print("| head | seed | trainable | t+2 top-1 (true / base greedy) | acceptance | tokens per forward | plain tok/s | "
          "speculative tok/s | speed-up (95% bootstrap) | checking step / plain step | prompts with other text |")
    print("|:--|--:|--:|--:|--:|--:|--:|--:|:--|--:|--:|")
    for r in evals:
        lo, hi = bootstrap_speedup(r["per_prompt"])
        print(f"| {label(r)} | {r['seed'] if r['train_tokens'] else ''} | {r['trainable_params'] / 1e6:.1f}M | "
              f"{100 * r['draft_top1_t2']:.1f}% / {100 * r['draft_top1_vs_base_greedy_t2']:.1f}% | "
              f"{100 * r['acceptance']:.1f}% | {r['tokens_per_forward']:.3f} | {r['plain_tok_s']:.1f} | "
              f"{r['spec_tok_s']:.1f} | {r['speedup']:.3f}× ({lo:.2f} to {hi:.2f}) | "
              f"{r['check_step_vs_plain_step']:.3f} | {r['prompts_differing_from_plain_greedy']}/{r['prompts']} |")
    if evals:
        print(f"\nthe base model's own t+1 top-1 on the same rows: {100 * evals[0]['base_top1_t1']:.1f}% "
              f"({evals[0]['heldout_positions']:,} t+2 positions)")
    for f in a.files:
        if f.endswith(".diverge.json"):
            s = json.loads(Path(f).read_text())["summary"]
            print(f"{Path(f).name} ({s['dtype']}, {s['device']}): {s['diverged']}/{s['prompts']} prompts differ; "
                  f"largest top-2 gap at a first difference {s['max_gap_at_first_difference']}; median over prompts "
                  f"of each prompt's median top-2 gap in plain greedy {s['median_of_median_gap_plain']:.2f}")
        if f.endswith("data_check.json"):
            d = json.loads(Path(f).read_text())
            print(f"data check: {d['heldout_docs_in_training_file']} of {d['heldout_docs_used']} held-out documents in "
                  f"the training file ({d['train_docs_in_file']:,} documents)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--model", required=True); p.add_argument("--train", required=True)
    p.add_argument("--heldout", required=True); p.add_argument("--out", required=True)
    p.add_argument("--train-tokens", type=int, default=3_000_000)
    p.add_argument("--heldout-tokens", type=int, default=400_000)
    p = sub.add_parser("train")
    p.add_argument("--model", required=True); p.add_argument("--data", required=True)
    p.add_argument("--arm", choices=["A", "B", "Bh"], required=True); p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--out", required=True); p.add_argument("--steps", type=int, default=700)
    p.add_argument("--lr", type=float, default=None, help="default 1e-4 for A, 1e-3 for B and Bh")
    p.add_argument("--stop-after", type=int, default=0, help="stop after N steps of the --steps schedule; saves nothing")
    for name in ("eval", "diverge"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True); p.add_argument("--data", required=True)
        p.add_argument("--ckpt", required=True); p.add_argument("--out", required=True)
        p.add_argument("--prompts", type=int, default=32); p.add_argument("--new-tokens", type=int, default=128)
    sub.choices["eval"].add_argument("--draft-dtype", choices=["fp32", "bf16"], default="fp32",
                                     help="head A's matrix in bf16 instead of fp32")
    sub.choices["diverge"].add_argument("--dtype", choices=["bf16", "fp32"], default="bf16")
    sub.choices["diverge"].add_argument("--cpu", action="store_true")
    p = sub.add_parser("data-check")
    p.add_argument("--train", required=True); p.add_argument("--heldout", required=True)
    p.add_argument("--data", required=True); p.add_argument("--out", required=True)
    p = sub.add_parser("report")
    p.add_argument("files", nargs="+")
    a = ap.parse_args()
    if a.cmd == "train" and a.lr is None:
        a.lr = 1e-4 if a.arm == "A" else 1e-3
    {"prepare": prepare, "train": train, "eval": evaluate, "diverge": diverge, "data-check": data_check,
     "report": report}[a.cmd](a)
