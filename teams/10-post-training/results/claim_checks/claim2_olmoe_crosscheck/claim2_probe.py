#!/usr/bin/env python3
"""TSAI's 2 Dec check, claim 2: how much of the decode-versus-train log-probability gap does a change of batching alone reproduce, and how often
does a token's top-1 expert flip with it, layer by layer?

    python claim2_probe.py --model allenai/OLMoE-1B-7B-0924 --revision <40 hex> --seed 1234 --out claim2.json \\
        [--n-prompts 16] [--k 4] [--max-new 64] [--micro 8] [--device cuda]

My reading of the claim (the claim's author has not posted a command, so these definitions are mine and are written into the output):
  * decode  : HF generate with the KV cache, temperature 1, no top-k or top-p; the log-probability of each sampled token from the RAW logits
              (output_logits), in the model's bf16.
  * train   : the same sequences (prompt + completion), one teacher-forced forward, micro-batch `--micro` rows, rows in the sampled order.
  * variant : the same teacher-forced forward with the row order REVERSED and the micro-batch HALVED (`--micro // 2`).
  * gap_decode_train = mean |lp_decode - lp_train| over completion tokens; gap_variant = mean |lp_variant - lp_train|;
    ratio = gap_variant / gap_decode_train (also on the mean of squares). The claim's "98.2%" is read as this ratio.
  * top-1 flip at a layer: a completion-input token whose argmax router expert differs between train and variant.
  * floor: train against train again (a second identical forward).
No prompt or completion text is written, only aggregates, token counts and a sha256 of the prompt list. Needs torch and transformers (OLMoE).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
import time

PROMPTS = [  # short generic prompts written for this probe (not model-written, no benchmark text)
    "Explain in two sentences why the sky is blue.", "Write a Python function that returns the n-th Fibonacci number.",
    "List three differences between a list and a tuple in Python.", "What is the capital of Australia, and why is it not Sydney?",
    "Describe how a binary search works.", "Give a short recipe for tea with ginger.", "Summarize what a hash table is.",
    "Why do we need version control when writing software?", "Translate 'good morning, how are you' into French and Spanish.",
    "What does the word 'idempotent' mean in programming?", "Write a haiku about monsoon rain.", "Explain what overfitting is in machine learning.",
    "How many minutes are there in a week? Show the steps.", "Name four uses of a stack data structure.",
    "What is the difference between a process and a thread?", "Describe the water cycle in simple words.",
    "Write a SQL query that counts rows per country in a table named visits.", "Explain recursion to a ten year old.",
    "Why is the ocean salty?", "Give two reasons to write unit tests.", "What is a prime number? Give the first six.",
    "Explain big-O notation with an example.", "How does a rainbow form?", "Write a short note thanking a teacher.",
]


def seed_all(seed: int):
    import numpy as np, torch
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def sample(model, tok, prompts, k, max_new, device):
    """HF generate with the KV cache. Returns [(prompt_ids, completion_ids, decode_logprobs)] with the sampler's raw-logit log-probs."""
    import torch
    out = []
    for p in prompts:
        enc = tok(p, return_tensors="pt", return_token_type_ids=False).to(device)
        with torch.no_grad():
            g = model.generate(**enc, do_sample=True, temperature=1.0, top_k=0, top_p=1.0, max_new_tokens=max_new, num_return_sequences=k,
                               pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id, return_dict_in_generate=True, output_logits=True)
        plen = enc["input_ids"].shape[1]
        logits = torch.stack(g.logits, dim=1).float()                      # [k, new, V], raw (before any warper)
        lp = torch.log_softmax(logits, dim=-1)
        for r in range(k):
            comp = g.sequences[r, plen:]
            n = len(comp)
            if tok.eos_token_id is not None:
                hit = (comp == tok.eos_token_id).nonzero()
                n = int(hit[0]) + 1 if len(hit) else n
            comp = comp[:n]
            out.append((enc["input_ids"][0].tolist(), comp.tolist(), lp[r, torch.arange(n), comp].cpu()))
    return out


def teacher_forced(model, seqs, order, micro, device, pad_id):
    """Per-sequence completion log-probs and per-layer top-1 expert of the completion-input tokens; rows visited in `order`, `micro` rows per forward."""
    import torch
    lps, routes = {}, {}
    for i in range(0, len(order), micro):
        idx = order[i:i + micro]
        rows = [seqs[j][0] + seqs[j][1] for j in idx]
        L = max(len(r) for r in rows)
        ids = torch.full((len(rows), L), pad_id, dtype=torch.long); mask = torch.zeros((len(rows), L), dtype=torch.long)
        for b, r in enumerate(rows): ids[b, :len(r)] = torch.tensor(r); mask[b, :len(r)] = 1
        with torch.no_grad():
            o = model(input_ids=ids.to(device), attention_mask=mask.to(device), output_router_logits=True)
        logp = torch.log_softmax(o.logits.float(), dim=-1)
        rl = [x.view(len(rows), L, -1).argmax(-1).cpu() for x in o.router_logits]          # per layer [B, L]
        for b, j in enumerate(idx):
            plen, n = len(seqs[j][0]), len(seqs[j][1])
            tgt = torch.tensor(seqs[j][1], device=logp.device)
            lps[j] = logp[b, plen - 1:plen - 1 + n].gather(-1, tgt[:, None])[:, 0].cpu()
            routes[j] = torch.stack([x[b, plen - 1:plen - 1 + n] for x in rl])                 # [layers, n]
    return lps, routes


def summarize(seqs, lp_train, lp_var, lp_train2, r_train, r_var):
    import torch
    cat = lambda f: torch.cat([f(j) for j in range(len(seqs))]).double()
    dec, tr, va, tr2 = cat(lambda j: seqs[j][2]), cat(lambda j: lp_train[j]), cat(lambda j: lp_var[j]), cat(lambda j: lp_train2[j])
    ge, gv, gf = (dec - tr).abs(), (va - tr).abs(), (tr2 - tr).abs()
    out = {"tokens": int(dec.numel()),
           "gap_decode_train_mean_abs": float(ge.mean()), "gap_variant_train_mean_abs": float(gv.mean()), "gap_floor_mean_abs": float(gf.mean()),
           "ratio_variant_over_decode_mean_abs": float(gv.mean() / ge.mean()) if ge.mean() > 0 else None,
           "ratio_variant_over_decode_mean_sq": float((gv ** 2).mean() / (ge ** 2).mean()) if (ge ** 2).mean() > 0 else None,
           "outside_0.8_1.2_decode_vs_train": float(((torch.exp(tr - dec) < 0.8) | (torch.exp(tr - dec) > 1.2)).double().mean()),
           "outside_0.8_1.2_variant_vs_train": float(((torch.exp(va - tr) < 0.8) | (torch.exp(va - tr) > 1.2)).double().mean())}
    A = torch.cat([r_train[j] for j in range(len(seqs))], dim=1); B = torch.cat([r_var[j] for j in range(len(seqs))], dim=1)
    out["top1_flip_rate_by_layer"] = [float(x) for x in (A != B).double().mean(dim=1)]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--revision"); ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--n-prompts", type=int, default=16); ap.add_argument("--k", type=int, default=4); ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--micro", type=int, default=8); ap.add_argument("--device", default="cuda" if __import__("torch").cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default="bfloat16"); ap.add_argument("--tokenizer"); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    import torch, transformers
    seed_all(a.seed); t0 = time.time()
    tok = transformers.AutoTokenizer.from_pretrained(a.tokenizer or a.model, revision=a.revision) if not a.tokenizer or not a.tokenizer.endswith(".json") \
        else transformers.PreTrainedTokenizerFast(tokenizer_file=a.tokenizer)
    if tok.pad_token_id is None: tok.pad_token_id = tok.eos_token_id if tok.eos_token_id is not None else 0
    kw = {"device_map": "auto"} if a.device == "cuda" else {}
    model = transformers.AutoModelForCausalLM.from_pretrained(a.model, revision=a.revision, dtype=getattr(torch, a.dtype), **kw).eval()
    if a.device != "cuda": model.to(a.device)
    dev = next(model.parameters()).device
    prompts = PROMPTS[:a.n_prompts]
    seqs = sample(model, tok, prompts, a.k, a.max_new, dev)
    order = list(range(len(seqs)))
    lp_train, r_train = teacher_forced(model, seqs, order, a.micro, dev, tok.pad_token_id)
    lp_train2, _ = teacher_forced(model, seqs, order, a.micro, dev, tok.pad_token_id)
    lp_var, r_var = teacher_forced(model, seqs, order[::-1], max(1, a.micro // 2), dev, tok.pad_token_id)
    res = summarize(seqs, lp_train, lp_var, lp_train2, r_train, r_var)
    res["config"] = {"model": a.model, "revision": a.revision, "seed": a.seed, "n_prompts": len(prompts), "k": a.k, "max_new": a.max_new, "micro": a.micro,
                     "variant": f"rows reversed, micro {max(1, a.micro // 2)}", "dtype": a.dtype, "device": str(dev), "torch": torch.__version__,
                     "transformers": transformers.__version__, "prompts_sha256": hashlib.sha256("\n".join(prompts).encode()).hexdigest(),
                     "sequences": len(seqs), "seconds": round(time.time() - t0, 1),
                     "script_sha256": hashlib.sha256(open(__file__, "rb").read()).hexdigest()}
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({k: v for k, v in res.items() if k != "top1_flip_rate_by_layer"}, indent=1))
    print("top1 flip rate by layer:", [round(x, 4) for x in res["top1_flip_rate_by_layer"]])
    return 0


if __name__ == "__main__":
    sys.exit(main())
