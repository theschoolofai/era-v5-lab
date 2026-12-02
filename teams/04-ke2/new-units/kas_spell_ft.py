"""KE2 design task 3 (Lab 5): spelling of unseen words after a short fine-tune, on Team 5's model.

Port of TSAI's spell_ft.py (ke2-head 81cf1c0) to Team 5's LanguageModel and Team 5's optimizer
(Muon for 2D matrices, AdamW for the rest, as the Lab 5 rule asks). Works for the KAS head
(head_mode kas_v2) and the dense head, so the two can be compared on the same setup.

Words: every p1536 unit whose bytes are " " + 4 to 10 lowercase letters (one unit per word, so its
letters can only come from that unit's row). Split once with seed 0: 500 test words never appear
in the fine-tune text. Fine-tune text: "\\n<word> = w o r d." for training words, --tokens tokens.
Test: greedy decoding after "\\n<word> ="; exact = whole word right, letters = share of letters
right by position. Reported before and after the fine-tune, for 200 seen and the 500 unseen words.

    python kas_spell_ft.py --config <resolved_config.json | arm.yaml> --checkpoint <ckpt.pt> \\
        --table <raw_table_P32.npz> --tokenizer <tokenizer.json> --out out.json
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

import kas_new_units as K
from week2.optim import build_optimizer, set_lr_scale  # Team 5's harness (path set by kas_new_units)


def word_split(rows, lengths, n_test=500, seed=0, pattern=r" [a-z]{4,10}"):
    words = sorted({rows[i, :int(lengths[i])].tobytes().decode("ascii")[1:]
                    for i in range(len(rows))
                    if re.fullmatch(pattern.encode(), rows[i, :int(lengths[i])].tobytes())})
    rng = np.random.default_rng(seed)
    rng.shuffle(words)
    return words[n_test:], words[:n_test]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config", required=True)
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--table", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--tokens", type=int, default=1_000_000)
    ap.add_argument("--lr-scale", type=float, default=0.1,
                    help="fine-tune learning rates = the run's lr and muon_lr times this (constant, 50-step warm-up)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=256)
    ap.add_argument("--eval-words", type=int, default=None,
                    help="smoke checks only: spell just the first N test (and seen) words; results then are not comparable")
    ap.add_argument("--tok-dropout", type=float, default=None,
                    help="KAS head only: vocabulary dropout during the fine-tune (default: Team 5's KASHead value); "
                         "give each dropout arm its own training rate")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    t0 = time.time()

    from tokenizers import Tokenizer
    rows, lengths, table_id = K.load_table(a.table)
    if K.sha256_file(a.tokenizer) != table_id["tokenizer_sha256"]:
        raise ValueError("tokenizer.json is not the tokenizer of this table")
    tok = Tokenizer.from_file(a.tokenizer)
    enc = lambda s: tok.encode(s, add_special_tokens=False).ids
    piece = lambda i: rows[i, :int(lengths[i])].tobytes()

    cfg = K.load_config(a.config)
    model, load_report = K.build(cfg, rows, lengths, a.checkpoint, a.device)
    if a.tok_dropout is not None:
        if not hasattr(model.head, "tok_dropout"):
            raise ValueError("--tok-dropout needs a KAS v2 head")
        model.head.tok_dropout = a.tok_dropout
    tok_dropout = getattr(model.head, "tok_dropout", None)
    train_w, test_w = word_split(rows, lengths)
    if len(test_w) < 500 or len(train_w) < 1000:
        raise ValueError(f"too few single-unit words: {len(train_w)} train, {len(test_w)} test")

    rng = np.random.default_rng(1)
    ids = []
    while len(ids) < a.tokens:
        w = train_w[rng.integers(len(train_w))]
        ids += enc(f"\n{w} = {' '.join(w)}.")
    data = torch.tensor(ids[:a.tokens], dtype=torch.long)

    stops = {i for i in range(len(rows)) if piece(i) in (b".", b"\n")}
    # same precision as the run that made the checkpoint (the free-GPU screen trains fp32: T4s have no native bf16)
    bf16 = a.device.startswith("cuda") and cfg.get("run", {}).get("dtype") == "bf16"
    amp = (torch.autocast("cuda", dtype=torch.bfloat16) if bf16
           else torch.autocast("cuda" if a.device.startswith("cuda") else "cpu", enabled=False))

    def spell(w):
        x = enc(f"\n{w} =")
        with torch.no_grad(), amp:
            for _ in range(2 * len(w) + 3):
                t = torch.tensor([x[-a.seq:]], device=a.device)
                nx = int(torch.argmax(model(t, torch.ones_like(t, dtype=torch.bool))[0, -1]))
                x.append(nx)
                if nx in stops:
                    break
        out = b"".join(piece(i) for i in x).decode("utf-8", "replace").split("=", 1)[1]
        return "".join(out.split(".")[0].split())

    def evaluate(words):
        model.eval()
        got = [spell(w) for w in words]
        model.train()
        exact = float(np.mean([g == w for g, w in zip(got, words)]))
        letters = sum(sum(x == y for x, y in zip(g, w)) for g, w in zip(got, words)) / sum(map(len, words))
        return exact, float(letters), list(zip(words[:8], got[:8]))

    seen = train_w[:200]
    if a.eval_words:
        test_w, seen = test_w[:a.eval_words], seen[:a.eval_words]
    res = {"config": str(a.config), "checkpoint": Path(a.checkpoint).name, "table": table_id,
           "head_mode": cfg["model"].get("head_mode", "dense"), "load": load_report, "bf16_autocast": bf16,
           "tok_dropout": tok_dropout,
           "words": {"train": len(train_w), "test": len(test_w), "seen": len(seen)}, "tokens": a.tokens, "before": {}, "after": {}}
    res["before"]["unseen"] = evaluate(test_w)[:2]

    o = dict(cfg["optim"])
    o["schedule"] = "constant"
    for k in ("lr", "muon_lr"):
        if k in o:
            o[k] = o[k] * a.lr_scale
    res["optim"] = o
    opt = build_optimizer(model, o)
    steps = a.tokens // (a.batch * a.seq)
    g = torch.Generator().manual_seed(0)
    model.train()
    t_ft = time.time()
    for s in range(steps):
        st = torch.randint(0, len(data) - a.seq - 1, (a.batch,), generator=g)
        w = torch.stack([data[i:i + a.seq + 1] for i in st]).to(a.device)
        set_lr_scale(opt, min(1.0, (s + 1) / 50))
        with amp:
            logits = model(w[:, :-1], torch.ones_like(w[:, :-1], dtype=torch.bool))
        loss = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), w[:, 1:].reshape(-1))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        opt.zero_grad(set_to_none=True)
        if s % 100 == 0:
            print(f"  step {s}/{steps}  loss {loss.item():.3f}", flush=True)
    res["finetune_s"] = round(time.time() - t_ft, 1)
    res["after"]["seen"] = evaluate(seen)[:2]
    ex, le, sample = evaluate(test_w)
    res["after"]["unseen"] = [ex, le]
    res["sample"] = sample
    res["wall_s"] = round(time.time() - t0, 1)
    if a.device.startswith("cuda"):
        res["peak_gpu_mib"] = round(torch.cuda.max_memory_allocated() / 2**20)
    print("KAS_SPELL_FT_JSON " + json.dumps(res))
    Path(a.out).write_text(json.dumps(res, indent=1), encoding="utf8")


if __name__ == "__main__":
    main()
