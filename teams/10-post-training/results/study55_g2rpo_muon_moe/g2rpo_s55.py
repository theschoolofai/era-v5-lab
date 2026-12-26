"""Study 55 reward, clustering and stochastic BF16 Muon."""
from collections import Counter
from fractions import Fraction
from math import log, sqrt
import random
import re

import torch


_NUMBER = r"[+\-−]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?"
_VALUE = rf"{_NUMBER}(?:\s*/\s*{_NUMBER})?"
_LATEX_FRACTION = re.compile(rf"([+\-−]?)\\(?:d?frac)\s*\{{\s*({_NUMBER})\s*\}}\s*\{{\s*({_NUMBER})\s*\}}")
_BOX = re.compile(r"\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}")
_FINAL = re.compile(r"^\s*(?:the\s+)?(?:final\s+)?answer\s*(?:is\b|[:=])\s*(.*)$", re.I)


def _fraction(text):
    value = text.strip().removeprefix("$").removesuffix("$").strip()
    if value.endswith("."):
        value = value[:-1].rstrip()
    boxed = _BOX.fullmatch(value)
    if boxed:
        value = boxed[1].strip()
    latex = _LATEX_FRACTION.fullmatch(value)
    try:
        if latex:
            sign, num, den = latex.groups()
            parts = [num, den]
        elif re.fullmatch(_VALUE, value):
            sign, parts = "", re.split(r"\s*/\s*", value)
        else:
            return None
        numbers = [Fraction(part.replace(",", "").replace("−", "-")) for part in parts]
        result = numbers[0] / numbers[1] if len(numbers) == 2 else numbers[0]
        return -result if sign in {"-", "−"} else result
    except (ValueError, ZeroDivisionError):
        return None


def extract_gsm8k_answer(text):
    """Parse an explicit final answer or a standalone numeric final line."""
    if not isinstance(text, str) or not text.strip():
        return None
    lines = text.strip().splitlines()
    candidates = []
    for idx, line in enumerate(lines):
        if "####" in line:
            after = line.rsplit("####", 1)[1].strip()
            if not after:
                nxt = next((ln.strip() for ln in lines[idx + 1:] if ln.strip()), "")
                after = nxt
            candidates.append(after)
    if not candidates:
        for line in lines:
            explicit = _FINAL.fullmatch(line)
            if explicit:
                candidates.append(explicit[1])
            elif r"\boxed" in line:
                boxes = list(_BOX.finditer(line))
                tail = line[boxes[-1].end():].strip() if boxes else ""
                tail_clean = re.sub(r"^(?:\\\)|\\\]|\$+)", "", tail).strip()
                tail_ok = (
                    bool(re.fullmatch(r"[\s.$%]*([A-Za-z]+(?:\s+[A-Za-z]+){0,3})?[.\s$!]*", tail_clean))
                    and not re.search(r"\b(or|nor)\b", tail_clean, re.I)
                )
                if not boxes or not tail_ok:
                    candidates.append("")
                else:
                    candidates.extend(box[0] for box in boxes)
    if candidates:
        # Conflicting or malformed answer declarations do not receive reward.
        answers = [_fraction(candidate) for candidate in candidates]
        return answers[0] if answers[0] is not None and all(x == answers[0] for x in answers) else None
    return _fraction(text.strip().splitlines()[-1])


def gsm8k_exact_match(pred, gold):
    expected = extract_gsm8k_answer(gold)
    return expected is not None and extract_gsm8k_answer(pred) == expected


def tfidf_vectors(texts):
    """Sublinear TF with smoothed IDF on the prompt group and two feature blocks."""
    blocks = []
    for kind in ("word", "char"):
        docs = []
        for text in texts:
            words = re.findall(r"[^\W\d_]+|[=+*/×÷−-]|[0-9]+", text.casefold())
            units = words if kind == "word" else " ".join(words)
            sizes = (1, 2) if kind == "word" else (3, 4, 5)
            docs.append(Counter(tuple(units[i:i+n]) if kind == "word" else units[i:i+n]
                                for n in sizes for i in range(len(units)-n+1)))
        df = Counter(term for doc in docs for term in doc)
        vocab = {term: i for i, term in enumerate(sorted(df))}
        dense = torch.zeros((len(texts), len(vocab)), dtype=torch.float64)
        for row, doc in zip(dense, docs):
            if doc:
                terms = list(doc)
                row[[vocab[t] for t in terms]] = torch.tensor(
                    [(1 + log(doc[t])) * (1 + log((1 + len(texts)) / (1 + df[t]))) for t in terms],
                    dtype=dense.dtype)
        blocks.append(torch.nn.functional.normalize(dense, dim=1))
    return torch.cat(blocks, dim=1)


def load_minilm():
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as error:
        raise RuntimeError("MiniLM requires sentence-transformers. No fallback is permitted.") from error
    return SentenceTransformer(
        "sentence-transformers/all-MiniLM-L6-v2",
        revision="1110a243fdf4706b3f48f1d95db1a4f5529b4d41", device="cpu",
    ).eval()


def cosine_distances(texts, mode, embedder=None):
    if mode == "zero_emb":
        features = tfidf_vectors(texts)
    elif mode == "minilm":
        if embedder is None:
            raise RuntimeError("mode=minilm requires a loaded MiniLM embedder")
        features = torch.as_tensor(embedder.encode(list(texts), convert_to_tensor=True,
                                                   show_progress_bar=False)).detach().cpu().double()
    else:
        raise ValueError(f"Unknown clusterer {mode}")
    vectors = torch.nn.functional.normalize(features, dim=1)
    distances = (1 - vectors @ vectors.T).clamp_(0, 2)
    # Identical blank or featureless completions are one mode.
    equal = torch.tensor([[a == b for b in texts] for a in texts], dtype=torch.bool)
    return distances.masked_fill_(equal.reshape(distances.shape), 0)


def dbscan_labels(distances, eps, min_samples=1):
    """Cosine DBSCAN. Each noise point is counted as its own mode."""
    if eps < 0 or min_samples < 1:
        raise ValueError("eps must be nonnegative and min_samples must be positive")
    neighbors = distances.le(eps)
    core = neighbors.sum(1).ge(min_samples).tolist()
    adjacency = [torch.where(row)[0].tolist() for row in neighbors]
    labels = [-1] * len(adjacency)
    cluster = 0
    for i, is_core in enumerate(core):
        if not is_core or labels[i] >= 0:
            continue
        labels[i] = cluster
        queue = [i]
        for j in queue:
            for k in adjacency[j]:
                if labels[k] < 0:
                    labels[k] = cluster
                    if core[k]:
                        queue.append(k)
        cluster += 1
    for i, label in enumerate(labels):
        if label < 0:
            labels[i] = cluster
            cluster += 1
    return torch.tensor(labels, dtype=torch.long)


def histogram(labels, rho=0.0):
    counts = torch.bincount(labels).double()
    if not len(counts):
        return counts
    y = (counts / counts.sum()).clamp_min(rho)
    return y / y.sum()


def listing1(good_labels, bad_labels, lambda0, rho, b_max, bad_neutral, attenuate):
    y, z = histogram(good_labels, rho), histogram(bad_labels)
    ly, lz = y.square().sum(), z.square().sum()
    p = len(bad_labels) / (len(good_labels) + len(bad_labels))
    lam = lambda0 * sqrt(p / max(1e-8, 1 - p)) if 0 < p < 1 else 0.0
    if attenuate and p:
        lam = lam * (ly + lz) / (lz + 1 / len(y))
    raw = lam * (1 / (len(y) * y) - 1)
    centered = raw - y @ raw
    good = centered.clamp(-b_max, b_max)
    bad = 0.0
    if bad_neutral and p:
        m1 = y @ good
        mass = y.square() @ good
        bad = float(((mass - m1 * ((1 - p) * ly - p * lz)) / (p * (ly + lz))).clamp(-b_max, b_max))
    return centered, good, bad


def compute_g2rpo_bonuses(rewards, texts, *, mode, lambda0=1.5, rho=0.05, b_max=2.0,
                          bad_mass_neutral=True, use_lambda_attenuation=True, eps=0.35,
                          min_samples=1, rng=None, embedder=None):
    """Compute Listing 1 bonuses for one problem. Return a CPU float64 vector."""
    if mode not in {"grpo", "zero_emb", "matched_random", "minilm"}:
        raise ValueError(f"Unknown mode {mode}")
    r = torch.as_tensor(rewards, device="cpu")
    if r.ndim != 1 or len(r) != len(texts) or not ((r == 0) | (r == 1)).all():
        raise ValueError("Expected one binary reward for each rollout")
    if mode == "minilm" and embedder is None:
        raise RuntimeError("mode=minilm requires a loaded MiniLM embedder")
    good = torch.where(r == 1)[0]
    bonus = torch.zeros(len(r), dtype=torch.float64)
    if mode == "grpo" or len(good) < 2 or len(good) == len(r) or lambda0 == 0:
        return bonus
    bad = torch.where(r == 0)[0]
    embed_mode = "zero_emb" if mode == "matched_random" else mode
    distances = cosine_distances(texts, embed_mode, embedder)
    gl = dbscan_labels(distances[good[:, None], good], eps, min_samples)
    bl = dbscan_labels(distances[bad[:, None], bad], eps, min_samples)
    _, good_by_mode, bad_bonus = listing1(gl, bl, lambda0, rho, b_max,
                                         bad_mass_neutral, use_lambda_attenuation)
    good_bonus = good_by_mode[gl]
    if mode == "matched_random":
        if isinstance(rng, torch.Generator):
            order = torch.randperm(len(good), generator=rng)
        elif rng is not None and hasattr(rng, "permutation"):
            order = rng.permutation(len(good)).tolist()
        else:
            order = list(range(len(good)))
            (rng if rng is not None else random.Random(0)).shuffle(order)
        good_bonus = good_bonus[order]
    bonus[good], bonus[bad] = good_bonus, bad_bonus
    return bonus


# Muon math and RNG behavior from PR #2349.
NS_COEFFS = (3.4445, -4.7750, 2.0315)

def _active_muon_params(params: list[torch.Tensor], skip_zero: bool) -> list[torch.Tensor]:
    """Filter parameters with gradients and optionally drop identically-zero grads.

    On accelerators (`cuda` / `mps`), replaces per-parameter `int(torch.count_nonzero(p.grad))` host-device syncs with
    batched transfers:
      - `cuda`: fused `torch._foreach_norm(..., 1.0)`, one transfer per device and dtype
        (L1 avoids float underflow on subnormals and preserves NaN/Inf)
      - other accelerators: `torch.stack([p.grad.any() ...]).tolist()` (one device-to-host sync, zero temp masks)
      - `cpu`: direct `int(torch.count_nonzero(p.grad)) != 0` (no host-device sync on CPU)
    """
    present = [p for p in params if p.grad is not None]
    if not skip_zero or not present:
        return present
    by_dev: dict[torch.device, list[torch.Tensor]] = {}
    for p in present:
        by_dev.setdefault(p.grad.device, []).append(p)
    active: list[torch.Tensor] = []
    for dev, bucket in by_dev.items():
        if dev.type == "cpu":
            active.extend(p for p in bucket if int(torch.count_nonzero(p.grad)) != 0)
        elif dev.type == "cuda":
            by_dtype: dict[torch.dtype, list[torch.Tensor]] = {}
            for p in bucket:
                if p.grad.numel() > 0:
                    by_dtype.setdefault(p.grad.dtype, []).append(p)
            for dt_bucket in by_dtype.values():
                norms = torch._foreach_norm([p.grad for p in dt_bucket], 1.0)
                keep = torch.stack(norms).ne(0).tolist()
                active.extend(p for p, ok in zip(dt_bucket, keep) if ok)
        else:
            keep = torch.stack([p.grad.any() for p in bucket]).tolist()
            active.extend(p for p, ok in zip(bucket, keep) if ok)
    return active


def _native_bf16() -> bool:
    if not torch.cuda.is_available():
        return False
    try:
        return bool(torch.cuda.is_bf16_supported(including_emulation=False))
    except TypeError:
        return torch.cuda.get_device_capability()[0] >= 8


def zeropower_batched(G: torch.Tensor, steps: int = 5, eps: float = 1e-7) -> torch.Tensor:
    """Approximate orthogonal factor U V^T for a stack G[n, rows, cols] of same-shape 2D matrices."""
    a, b, c = NS_COEFFS
    dtype = torch.bfloat16 if (not G.is_cuda or _native_bf16()) else torch.float32
    X = G.to(dtype)
    transpose = X.size(1) > 0 and X.size(1) > X.size(2)
    if transpose:
        X = X.transpose(1, 2)
    X = X / (X.flatten(1).norm(dim=1)[:, None, None] + eps)
    for _ in range(steps):
        A = X @ X.transpose(1, 2)
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X.transpose(1, 2) if transpose else X


def to_bf16_stochastic(
    x_fp32: torch.Tensor,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Vectorized IEEE-754 FP32-to-BF16 stochastic rounding (zero extra model/optimizer state).

    Adds a uniform 16-bit integer draw in [0, 65536) to the low 16 bits of each finite FP32
    value before truncating to BF16. Because FP32 is sign-magnitude, adding 1 to the high 16
    bits moves either sign away from zero with probability low/65536, preserving exact values
    (low == 0), NaN payloads, infinities, and unbiased expectation for both signs.
    """
    if x_fp32.dtype != torch.float32:
        raise TypeError(f"to_bf16_stochastic requires float32 input, got {x_fp32.dtype}")
    bits = x_fp32.contiguous().view(torch.int32)
    high = bits >> 16
    low = bits & 0xFFFF
    threshold = torch.randint(
        0, 65536, bits.shape, dtype=torch.int32, device=bits.device, generator=generator
    )
    rounded = high + (threshold < low).to(torch.int32)
    special = (bits & 0x7F800000) == 0x7F800000
    special_high = high | ((low != 0) & ((high & 0x7F) == 0)).to(torch.int32)
    return torch.where(special, special_high, rounded).to(torch.int16).contiguous().view(torch.bfloat16)


class BF16SRMuon(torch.optim.Optimizer):
    """PR #2349 BF16-SR Muon with a bounded Newton-Schulz batch.

    A packed expert bank may supply 2D leaf views attached to its gradient.
    This keeps per-expert idle skipping and avoids duplicating the BF16 bank.
    """

    def __init__(self, params, lr=1e-4, *, sr_seed=5555, batch_limit=32, diagnostics=True):
        if batch_limit < 1:
            raise ValueError("batch_limit must be positive")
        super().__init__(params, dict(lr=lr, momentum=0.95, nesterov=True, ns_steps=5,
                                      weight_decay=0.0, skip_zero_grad=True, sr_seed=sr_seed))
        self._sr_generators = {}
        params = self.param_groups[0]["params"]
        if any(p.ndim != 2 or p.dtype != torch.bfloat16 for p in params):
            raise ValueError("BF16SRMuon expects 2D BF16 matrices")
        self.batch_limit = batch_limit
        self.diagnostics = diagnostics
        self.delta_stats = None

    def _sr_generator(self, device: torch.device, seed: int | None) -> torch.Generator | None:
        if seed is None:
            return None
        key = (device.type, device.index)
        gen = self._sr_generators.get(key)
        if gen is None:
            gen = torch.Generator(device=device)
            gen.manual_seed(seed)
            self._sr_generators[key] = gen
        return gen

    def state_dict(self):
        sd = super().state_dict()
        if self._sr_generators:
            sd["sr_generator_states"] = {
                f"{dev_type}:{'' if dev_idx is None else dev_idx}": gen.get_state().cpu()
                for (dev_type, dev_idx), gen in self._sr_generators.items()
            }
        return sd

    def load_state_dict(self, state_dict):
        sr_states = state_dict.get("sr_generator_states")
        clean = {k: v for k, v in state_dict.items() if k != "sr_generator_states"} if sr_states is not None else state_dict
        super().load_state_dict(clean)
        self._sr_generators.clear()
        if sr_states:
            for key_str, raw_state in sr_states.items():
                dev_type, idx_str = key_str.split(":", 1)
                dev_idx = None if idx_str == "" else int(idx_str)
                dev = torch.device(dev_type) if dev_idx is None else torch.device(dev_type, dev_idx)
                gen = torch.Generator(device=dev)
                gen.set_state(raw_state.to(dtype=torch.uint8, device="cpu") if dev.type == "cpu" else raw_state.to(dtype=torch.uint8))
                self._sr_generators[(dev_type, dev_idx)] = gen

    @torch.no_grad()
    def step(self, closure=None):
        if closure is not None:
            raise ValueError("Study 55 performs one explicit backward pass")
        group = self.param_groups[0]
        by_shape = {}
        for p in _active_muon_params(group["params"], True):
            self.state[p].setdefault("buf", None)
            if self.state[p]["buf"] is None:
                self.state[p]["buf"] = torch.zeros_like(p.grad)
            by_shape.setdefault((p.device, tuple(p.shape)), []).append(p)
        stats = []
        for (device, shape), matrices in by_shape.items():
            alpha = -group["lr"] * sqrt(max(1.0, shape[0] / shape[1]))
            gen = self._sr_generator(device, group["sr_seed"])
            for start in range(0, len(matrices), self.batch_limit):
                ps = matrices[start:start + self.batch_limit]
                bufs = [self.state[p]["buf"] for p in ps]
                grads = [p.grad for p in ps]
                torch._foreach_lerp_(bufs, grads, 1.0 - group["momentum"])
                gs = torch._foreach_lerp(grads, bufs, group["momentum"])
                directions = zeropower_batched(torch.stack(gs), group["ns_steps"])
                for p, u in zip(ps, directions.unbind(0)):
                    w = p.float()
                    update = u.float()
                    w.add_(update, alpha=alpha)
                    rounded = to_bf16_stochastic(w, generator=gen)
                    if self.diagnostics:
                        stats.append(torch.stack(((rounded != p).sum().double(),
                                                  (update != 0).sum().double(),
                                                  (rounded.float() - p.float()).square().sum().double(),
                                                  update.square().sum().double() * alpha**2)))
                    p.copy_(rounded)
        self.delta_stats = torch.stack(stats).sum(0).tolist() if stats else [0.0] * 4
