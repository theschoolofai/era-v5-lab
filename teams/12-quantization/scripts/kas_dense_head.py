#!/usr/bin/env python3
"""The KAS head as a dense output layer: W [V, width] and a bias [V], exact in eval mode (G12, KAS head serving).

    from kas_dense_head import dense_head
    W, b = dense_head(head)            # head: head_v5.embedding_head.KASHead (Team 6, the production head)
    # logits = softcap * tanh((h @ W.T + b) / softcap) equals softcap * tanh(head(h) / softcap) in eval mode

Why. llama.cpp has no KAS head. In eval mode (no row dropout; KASHead.forward applies the dropout mask only in training)
the head is linear in the hidden state: the byte-code score sums (h @ W_out) over each row's (position, byte) cells with fixed
scales and beta[length], the unigram is a constant per row, and the token correction is (h @ tok_c.T) @ tok_u.T. So
logits = h @ W.T + b with W[v] = the head's response to each unit vector and b = unigram. A dense head of V rows with an
output bias and the final logit softcap is what Team 12's llama.cpp patch reads (llama_cpp_patch/granite_head.patch:
output.bias and <arch>.final_logit_softcapping, written by scripts/gguf_add_head.py), so the dense path needs no new
llama.cpp code. Its cost is size: V x width weights (1,288,064 x 4,096 for indic3 at width 4,096: 5.28 billion).

dense_head() reads the head through its own forward pass (one identity block at a time), so it follows whatever codec,
scales and lengths the head was built with; nothing of the KAS maths is copied here.
"""
from __future__ import annotations

import torch


@torch.no_grad()
def dense_head(head, chunk: int = 256) -> tuple[torch.Tensor, torch.Tensor]:
    """(W [V, width] fp32, b [V] fp32) with head(h) == h @ W.T + b in eval mode. The head is put in eval mode for the
    export and restored after; `chunk` identity rows are pushed through the head at a time (memory chunk x V floats)."""
    was_training = head.training
    head.eval()
    try:
        V, H = head.out_features, head.in_features
        b = head(torch.zeros(1, H)).reshape(V).float()          # the response to h = 0 is the bias (the unigram term)
        W = torch.empty(V, H, dtype=torch.float32)
        eye = torch.eye(H)
        for i in range(0, H, chunk):
            W[:, i:i + chunk] = (head(eye[i:i + chunk]).float() - b).t()
        return W, b
    finally:
        head.train(was_training)


def size_table(V: int, width: int) -> dict:
    """Bytes of a dense V x width output layer per GGUF type (block formats include their scales)."""
    n = V * width
    bits = {"F32": 32, "BF16": 16, "Q8_0": 8.5, "Q6_K": 6.5625, "Q5_K": 5.5, "Q4_K": 4.5}
    return {k: round(n * v / 8 / 2**30, 2) for k, v in bits.items()} | {"parameters": n}


if __name__ == "__main__":
    import json
    print(json.dumps(size_table(1288064, 4096), indent=1))
