"""Experimental Team 5 Muon callback. The caller supplies the week2.optim module."""
import torch

# (number of active matrices, rows, columns) -> partitions per axis.
_PARTS = {(4, 4096, 4096): 4, (4, 2048, 4096): 4, (2, 4096, 2048): 2}


def _symmetric(x, parts):
    """Compute X X^T, mirroring the lower off-diagonal blocks."""
    n, rows, _ = x.shape
    out = x.new_empty(n, rows, rows)
    size = (rows + parts - 1) // parts
    for i in range(0, rows, size):
        left = x[:, i:i + size]
        for j in range(0, i + 1, size):
            block = out[:, i:i + size, j:j + size]
            torch.bmm(left, x[:, j:j + size].mT, out=block)
            if i != j:
                out[:, j:j + size, i:i + size].copy_(block.mT)
    return out


def _iterate(x, parts, coefficients, steps, eps):
    a, b, c = coefficients
    flip = x.size(1) > x.size(2)
    if flip:
        x = x.mT
    x = x / (x.flatten(1).norm(dim=1)[:, None, None] + eps)
    for _ in range(steps):
        gram = _symmetric(x, parts)
        # gram is constructed symmetric. Rounding can still differ from full GEMMs.
        update = b * gram + c * _symmetric(gram, parts)
        x = a * x + update @ x
    return x.mT if flip else x


def make_zeropower(optim, *, enabled=False):
    """Return a local callback with Team 5's signature. Never patch module globals."""
    stock = optim.zeropower_batched
    if not enabled:
        return stock

    @torch.no_grad()
    def zeropower_batched(G, steps=5, eps=1e-7):
        parts = _PARTS.get(tuple(G.shape))
        if (parts is None or not G.is_cuda or G.dtype != torch.float32
                or steps != 5 or eps != 1e-7 or not G.is_contiguous()
                or torch.is_autocast_enabled("cuda") or torch.backends.cuda.matmul.allow_tf32):
            return stock(G, steps, eps)
        with torch.cuda.device(G.device):
            if optim._native_bf16():
                return stock(G, steps, eps)
            return _iterate(G, parts, optim.NS_COEFFS, steps, eps)

    return zeropower_batched
