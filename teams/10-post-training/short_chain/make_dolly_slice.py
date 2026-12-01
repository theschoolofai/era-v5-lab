#!/usr/bin/env python3
"""A small SFT slice from a public dataset (Dolly-15k) in Qwen's chat format, for the short SFT and DT-then-RL rehearsal.

    python make_dolly_slice.py --dolly databricks-dolly-15k.jsonl --tokenizer tokenizer.json --out-dir slice \\
        --n-train 2000 --n-eval 200 --max-tokens 512 --seed 1 [--dolly-revision <sha>]

Output rows are what `sft/bench/train.py` reads: {id, split, input_ids, loss_mask}. Each row is one chat in Qwen2.5's template

    <|im_start|>system\\nYou are a helpful assistant.<|im_end|>\\n<|im_start|>user\\n{instruction[\\n\\n{context}]}<|im_end|>\\n
    <|im_start|>assistant\\n{response}<|im_end|>\\n

tokenized in ONE pass over the whole text, and the loss mask is 1 on the tokens whose characters lie inside
`{response}<|im_end|>` (taken from the tokenizer's offsets, so a merge across a boundary cannot move the mask), 0 elsewhere:
loss on assistant tokens only, the closing `<|im_end|>` included so the model learns to stop.

Selection is by hash, not by position: a row goes to eval when sha256(seed:index) mod 10 is 0, else to train, so the two splits
never share a row; then the first `n-train` / `n-eval` rows in hash order that fit in `--max-tokens` are kept. Rows with an empty
response, or whose instruction/response already contains a chat special token, are dropped. Writes train.tok.jsonl (split
"train"), eval.tok.jsonl (split "eval") and slice_manifest.json (counts, drops, sha256 of every input and output, licence).
This is a public stand-in for the OCR-2 slice: it has no code and no Indic share, and the report must say so.
"""
from __future__ import annotations

import argparse, hashlib, json, sys
from pathlib import Path

SYSTEM = "You are a helpful assistant."
SPECIALS = ("<|im_start|>", "<|im_end|>", "<|endoftext|>")
LICENCE = "CC BY-SA 3.0 (Hugging Face dataset card of databricks/databricks-dolly-15k)"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def render(instruction: str, context: str, response: str) -> tuple[str, int, int]:
    """(text, start, end): the chat text, and the character span of `{response}<|im_end|>` inside it."""
    user = instruction.strip() + (f"\n\n{context.strip()}" if context and context.strip() else "")
    head = f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
    body = response.strip() + "<|im_end|>"
    return head + body + "\n", len(head), len(head) + len(body)


def encode_row(tok, text: str, start: int, end: int) -> tuple[list[int], list[int]]:
    enc = tok.encode(text)
    ids = list(enc.ids)
    mask = [1 if (o[0] >= start and o[1] <= end and o[1] > o[0]) else 0 for o in enc.offsets]
    return ids, mask


def bucket(seed: int, index: int) -> int:
    return int(hashlib.sha256(f"{seed}:{index}".encode()).hexdigest(), 16) % 10


def build(rows: list[dict], tok, n_train: int, n_eval: int, max_tokens: int, seed: int) -> tuple[list[dict], list[dict], dict]:
    drops = {"empty_response": 0, "chat_special_in_text": 0, "too_long": 0, "no_target": 0}
    order = sorted(range(len(rows)), key=lambda i: hashlib.sha256(f"{seed}:order:{i}".encode()).hexdigest())
    train, ev = [], []
    for i in order:
        if len(train) >= n_train and len(ev) >= n_eval:
            break
        r = rows[i]
        instruction, context, response = r.get("instruction", ""), r.get("context", ""), r.get("response", "")
        is_eval = bucket(seed, i) == 0
        if (is_eval and len(ev) >= n_eval) or (not is_eval and len(train) >= n_train):
            continue
        if not response or not response.strip():
            drops["empty_response"] += 1; continue
        if any(s in (instruction + context + response) for s in SPECIALS):
            drops["chat_special_in_text"] += 1; continue
        text, a, b = render(instruction, context, response)
        ids, mask = encode_row(tok, text, a, b)
        if len(ids) > max_tokens:
            drops["too_long"] += 1; continue
        if sum(mask[1:]) == 0:
            drops["no_target"] += 1; continue
        row = {"id": f"dolly-{i}", "split": "eval" if is_eval else "train", "input_ids": ids, "loss_mask": mask}
        (ev if is_eval else train).append(row)
    return train, ev, drops


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dolly", required=True, type=Path); ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--out-dir", required=True, type=Path); ap.add_argument("--n-train", type=int, default=2000)
    ap.add_argument("--n-eval", type=int, default=200); ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--seed", type=int, default=1); ap.add_argument("--dolly-revision", default=None)
    a = ap.parse_args()
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(a.tokenizer))
    rows = [json.loads(l) for l in a.dolly.read_text(encoding="utf-8").splitlines() if l.strip()]
    train, ev, drops = build(rows, tok, a.n_train, a.n_eval, a.max_tokens, a.seed)
    if len(train) < a.n_train or len(ev) < a.n_eval:
        sys.exit(f"only {len(train)} train and {len(ev)} eval rows fit (asked {a.n_train} and {a.n_eval}); drops {drops}")
    a.out_dir.mkdir(parents=True, exist_ok=True)
    write_jsonl(a.out_dir / "train.tok.jsonl", train); write_jsonl(a.out_dir / "eval.tok.jsonl", ev)
    manifest = {"source": "databricks/databricks-dolly-15k", "source_revision": a.dolly_revision, "licence": LICENCE,
                "template": "Qwen2.5 chat (system 'You are a helpful assistant.'), loss on the assistant reply and its <|im_end|>",
                "seed": a.seed, "max_tokens": a.max_tokens, "rows_in_source": len(rows), "drops": drops,
                "train_rows": len(train), "eval_rows": len(ev),
                "train_target_tokens": sum(sum(r["loss_mask"][1:]) for r in train), "eval_target_tokens": sum(sum(r["loss_mask"][1:]) for r in ev),
                "sha256": {"dolly_input": sha256_file(a.dolly), "tokenizer": sha256_file(a.tokenizer),
                           "train.tok.jsonl": sha256_file(a.out_dir / "train.tok.jsonl"), "eval.tok.jsonl": sha256_file(a.out_dir / "eval.tok.jsonl")},
                "note": "public stand-in for the OCR-2 slice: general instructions, no code and no Indic share"}
    (a.out_dir / "slice_manifest.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(json.dumps({k: manifest[k] for k in ("train_rows", "eval_rows", "train_target_tokens", "drops")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
