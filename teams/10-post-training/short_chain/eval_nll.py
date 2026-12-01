#!/usr/bin/env python3
"""Held-out numbers for the short SFT comparison: target NLL on the eval slice, and a forgetting check on general text.

    python eval_nll.py --model <HF folder> --tokenizer <tokenizer.json> --rows eval.tok.jsonl --out eval_<arm>.json \\
        [--text wikitext_test.jsonl --text-windows 100 --window 512] [--device cuda]

target_nll    mean negative log-likelihood (nats per token) of the supervised tokens of the eval rows, with the same contract as
              `sft/bench/train.py`: the logit at t predicts token t+1 and counts only if loss_mask[t+1] is 1; fp32 logits.
text_bpb      bits per UTF-8 byte of the model on windows of general text (WikiText-2 test, one `text` field per line of the
              jsonl). It is the forgetting check: the same text and windows for every arm, so the difference to the base model
              is the forgetting. It is NOT G5's held-out v1 (a private lab file), and the report must say so.
Both are computed in fp32 on the saved folder (the model the arm produced), so they score what a user would load.
"""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path


def nll_on_rows(model, rows: list[dict], device: str, batch_tokens: int = 4096) -> dict:
    import torch
    total, count = 0.0, 0
    model.eval()
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["input_ids"]))
    i = 0
    with torch.no_grad():
        while i < len(order):
            longest = len(rows[order[i]]["input_ids"]); chunk = [order[i]]; i += 1
            while i < len(order) and (len(chunk) + 1) * len(rows[order[i]]["input_ids"]) <= batch_tokens:
                chunk.append(order[i]); longest = max(longest, len(rows[order[i]]["input_ids"])); i += 1
            ids = torch.zeros(len(chunk), longest, dtype=torch.long); attn = torch.zeros(len(chunk), longest, dtype=torch.long)
            tgt = torch.full((len(chunk), longest - 1), -100, dtype=torch.long)
            for b, j in enumerate(chunk):
                r = rows[j]; n = len(r["input_ids"])
                ids[b, :n] = torch.tensor(r["input_ids"]); attn[b, :n] = 1
                for t in range(n - 1):
                    if r["loss_mask"][t + 1]:
                        tgt[b, t] = r["input_ids"][t + 1]
            logits = model(input_ids=ids.to(device), attention_mask=attn.to(device)).logits[:, :-1].float()
            loss = torch.nn.functional.cross_entropy(logits.reshape(-1, logits.size(-1)), tgt.to(device).reshape(-1), ignore_index=-100, reduction="sum")
            total += float(loss); count += int((tgt != -100).sum())
    if count == 0:
        raise ValueError("no supervised target in the eval rows")
    return {"target_nll": total / count, "target_tokens": count, "rows": len(rows)}


def bpb_on_text(model, tok, texts: list[str], windows: int, window: int, device: str) -> dict:
    """Bits per byte over the first `windows` windows of `window` tokens cut from the concatenated texts (no padding)."""
    import torch
    ids: list[int] = []
    for t in texts:
        ids += tok.encode(t).ids
        if len(ids) >= windows * window:
            break
    n = min(windows, len(ids) // window)
    if n == 0:
        raise ValueError("not enough text for one window")
    nats, nbytes = 0.0, 0
    model.eval()
    with torch.no_grad():
        for w in range(n):
            chunk = ids[w * window:(w + 1) * window]
            x = torch.tensor([chunk], device=device)
            logits = model(input_ids=x).logits[:, :-1].float()
            nats += float(torch.nn.functional.cross_entropy(logits[0], x[0, 1:], reduction="sum"))
            nbytes += len(tok.decode(chunk[1:]).encode("utf-8"))        # the bytes that the scored tokens stand for
    return {"text_bpb": nats / (math.log(2) * nbytes), "text_windows": n, "text_window_tokens": window, "text_bytes": nbytes}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True); ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--rows", required=True, type=Path); ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--text", type=Path); ap.add_argument("--text-windows", type=int, default=100); ap.add_argument("--window", type=int, default=512)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    import torch
    from tokenizers import Tokenizer
    from transformers import AutoModelForCausalLM
    tok = Tokenizer.from_file(str(a.tokenizer))
    model = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32, attn_implementation="sdpa").to(a.device)
    rows = [json.loads(l) for l in a.rows.read_text(encoding="utf-8").splitlines() if l.strip()]
    if any(r.get("split") != "eval" for r in rows):
        sys.exit(f"{a.rows}: every row must have split 'eval'")
    out = {"model": a.model, **nll_on_rows(model, rows, a.device)}
    if a.text:
        texts = [json.loads(l)["text"] for l in a.text.read_text(encoding="utf-8").splitlines() if l.strip()]
        out.update(bpb_on_text(model, tok, texts, a.text_windows, a.window, a.device))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in out.items() if k != "model"}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
