"""Study 69 one-writer runner. Persist a cell only after verified readback."""

import argparse
import contextlib
import errno
import fcntl
import gc
import json
import os
import time
import uuid
from pathlib import Path

import data_s69 as data
import numpy as np
import rb_rlvr_s69 as rb
import torch
from data_s69 import MODEL_ID, MODEL_REV, Item, digest
from torch import nn
from torch.utils.checkpoint import checkpoint

HERE = Path(__file__).resolve().parent
SEEDS = (6911, 6912)
CELLS = ["base"] + [f"{s}_{a}" for s, order in zip(SEEDS, (rb.ARMS, rb.ARMS[::-1])) for a in order]
SOURCES = ("data_s69", "rb_rlvr_s69", "study_s69", "verify_s69", "veto_s69_cpu", "test_s69")


def encode(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def config(tiny):
    return {
        "tiny": tiny,
        "model": MODEL_REV,
        "seeds": SEEDS,
        "steps": 1 if tiny else 24,
        "p": 2 if tiny else 8,
        "k": 8,
        "H": 8 if tiny else 448,
        "data_sha256": digest(encode(data.DATA)),
        "code_sha256": digest(
            encode({n: digest((HERE / (n + ".py")).read_bytes()) for n in SOURCES})
        ),
    }


class FP32Head(nn.Linear):
    """Keep frozen lm_head weights in BF16 while exposing exact unrounded FP32 logits."""

    def cache_weight(self):
        self.weight.requires_grad_(False)
        if not hasattr(self, "_weight_fp32"):
            self.register_buffer(
                "_weight_fp32",
                self.weight.detach().float().contiguous(),
                persistent=False,
            )

    def forward(self, hidden: torch.Tensor) -> torch.Tensor:
        if not hasattr(self, "_weight_fp32"):
            self.cache_weight()
        return nn.functional.linear(hidden.float(), self._weight_fp32)


HEAD_CHUNK = 32


def configure_olmoe_model(model: nn.Module) -> None:
    """Apply Study 64 model configuration: dropout off, FP32Head, non-reentrant grad checkpointing."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        model.lm_head.__class__ = FP32Head
        model.lm_head.cache_weight()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.eval()


def left_pad_sequences(
    seqs: list[tuple[int, ...]], pad_id: int, device: torch.device, width=None
) -> tuple[torch.Tensor, torch.Tensor]:
    B = len(seqs)
    max_len = width or max(len(s) for s in seqs)
    ids = torch.full((B, max_len), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros((B, max_len), dtype=torch.long, device=device)
    for i, s in enumerate(seqs):
        L = len(s)
        ids[i, max_len - L :] = torch.tensor(s, dtype=torch.long, device=device)
        mask[i, max_len - L :] = 1
    return ids, mask


def compute_positions(mask: torch.Tensor) -> torch.Tensor:
    return (mask.long().cumsum(dim=1) - 1).masked_fill(mask == 0, 0)


def check_dispatch(model):
    if model.config._experts_implementation != "grouped_mm" or not model._grouped_mm_can_dispatch():
        raise RuntimeError("grouped_mm expert dispatch unavailable")


def load_base():
    from transformers import OlmoeForCausalLM

    model = OlmoeForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        experts_implementation="grouped_mm",
    )
    cfg = model.config
    check_dispatch(model)
    if (cfg.num_experts, cfg.num_experts_per_tok, cfg.num_hidden_layers) != (
        64,
        8,
        16,
    ) or any(p.dtype != torch.bfloat16 for p in model.parameters()):
        raise ValueError("wrong model or precision")
    configure_olmoe_model(model)
    return model


class TinyTokenizer:
    pad_token_id = 0
    eos_token_id = 1

    def decode(self, ids, **kwargs):
        return "".join(("", "", r"\boxed{1}", r"\boxed{2}", " ", ".", " ", " ")[i] for i in ids)


def tiny_base():
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(69)
    cfg = OlmoeConfig(
        vocab_size=8,
        hidden_size=16,
        intermediate_size=16,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=2,
        num_experts_per_tok=2,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = OlmoeForCausalLM(cfg).bfloat16()
    configure_olmoe_model(model)
    return model


def uniforms(keys, purpose, step, H, device):
    return torch.from_numpy(
        np.stack(
            [
                rb.generator("s69", purpose, seed, step, key, draw).random(H)
                for seed, key, draw in keys
            ]
        )
    ).to(device)


@torch.no_grad()
def decode(model, tok, prompts, keys, step, H, *, absorb=None, probe=False):
    """No gold enters sampling. Only the absorption callback may truncate RB."""
    model.eval()
    device = model.device
    eos = tok.eos_token_id
    stream = "train" if step else "eval"
    u, v = (uniforms(keys, stream + s, step, H, device) for s in ("-stop", "-content"))
    ids, mask = left_pad_sequences(prompts, tok.pad_token_id, device)
    pos = compute_positions(mask)
    past = None
    n = len(keys)
    ys = torch.full((n, H), tok.pad_token_id, device=device, dtype=torch.long)
    hs = torch.zeros((n, H), device=device, dtype=torch.float64)
    stops = torch.full((n,), H, dtype=torch.long, device=device)
    lengths = stops.clone()
    finite = torch.tensor(True, device=device)
    for t in range(H):
        out = model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=pos,
            past_key_values=past,
            use_cache=True,
        )
        past = out.past_key_values
        z = model.lm_head(out.last_hidden_state[:, -1])
        finite &= torch.isfinite(z).all()
        e = z[:, eos].clone()
        z[:, eos] = -torch.inf
        h = (e - z.logsumexp(-1)).double().sigmoid()
        # Accumulate FP32 categorical probabilities in FP64. Normalize by
        # the actual sum so a rounding gap cannot put mass on masked EOS.
        cdf = z.softmax(-1).cumsum(-1, dtype=torch.float64)
        y = torch.searchsorted(cdf, (v[:, t] * cdf[:, -1])[:, None], right=True).squeeze(1)
        y.clamp_max_(z.shape[-1] - 1)
        active = t < lengths
        hit = active & (u[:, t] < h)
        stops.masked_fill_(hit & (stops == H), t)
        if not probe:
            lengths.masked_fill_(hit if absorb is None else active & (h == 1), t + 1)
        hs[:, t] = torch.where(active, h, 0.0)
        ys[:, t] = torch.where(
            active, torch.where(hit if absorb is None else h == 1, eos, y), tok.pad_token_id
        )
        if t + 1 == H:
            break
        if not probe and (t + 1) % 16 == 0:
            if absorb is not None:
                bounds = absorb(ys[:, : t + 1].tolist(), H)
                lengths = torch.minimum(lengths, torch.tensor(bounds, device=device))
            if (lengths <= t + 1).all():
                break
        ids = ys[:, t : t + 1]
        mask = torch.cat((mask, active[:, None].long()), 1)
        pos = pos[:, -1:] + active[:, None]
    if not finite:
        raise FloatingPointError("nonfinite decode")
    return ys.tolist(), hs.cpu(), stops.cpu(), lengths.cpu()


def rollout(model, tok, batch, seed, step, arm, k, H):
    rows = [r for r in batch for _ in range(k)]
    keys = [(seed, r.id, i) for r in batch for i in range(k)]

    def absorb(paths, horizon):
        return [
            len(ids)
            if data.is_absorbing_strict(tok.decode(ids, skip_special_tokens=False), r.gold)
            else horizon
            for ids, r in zip(paths, rows, strict=True)
        ]

    integrated = arm in ("B", "BN")
    paths, h, stop, lengths = decode(
        model, tok, [r.prompt for r in rows], keys, step, H, absorb=absorb if integrated else None
    )
    sampled = time.monotonic()
    rewards = torch.zeros_like(h)
    shared, full = [], []
    for i, (ids, row) in enumerate(zip(paths, rows, strict=True)):
        length = int(lengths[i])
        bits, dead = data.prefix_rewards(tok, ids[:length], row.gold)
        rewards[i, :length] = torch.tensor(bits)
        if integrated:
            lengths[i] = dead
        if step == 1:
            t = int(stop[i])
            # Hash step-0 decision (before any row in the B=64 grouped_mm batch diverges on EOS)
            # across all 4 arms, plus full trajectory hash within each estimator family (G==N, B==BN).
            shared.append((keys[i], ids[0] if t > 0 else tok.eos_token_id, float(h[i, 0])))
            full.append(
                (keys[i], ids[: int(lengths[i])], min(t, int(lengths[i])), bits[: int(lengths[i])])
            )
    w = rb.coefficients(arm, h, rewards, stop, lengths, k)
    return rows, paths, lengths, w, sampled, [digest(encode(x)) for x in (shared, full)]


def backward(model, tok, rows, paths, lengths, w):
    model.train()
    dev = model.device

    def project(h, y, weight):
        a, q = rb.project(model.lm_head(h), y, tok.eos_token_id)
        return rb.surrogate(a, q, weight)

    total = torch.zeros((), device=dev)
    for i in range(0, len(rows), 2):
        sl = slice(i, i + 2)
        width = int(lengths[sl].max())
        prefix, mask = left_pad_sequences([r.prompt for r in rows[sl]], tok.pad_token_id, dev)
        y = torch.tensor(paths[sl], device=dev)[:, :width]
        valid = torch.arange(width, device=dev) < lengths[sl, None].to(dev)
        ids = torch.cat([prefix, y[:, :-1]], 1)
        mask = torch.cat([mask, valid[:, :-1].long()], 1)
        out = model.model(
            input_ids=ids,
            attention_mask=mask,
            position_ids=compute_positions(mask),
            use_cache=False,
        )
        h = out.last_hidden_state[:, -width:]
        weights = w[sl, :width].to(dev)
        loss = sum(
            checkpoint(project, *args, use_reentrant=False)
            for args in zip(*(x.split(HEAD_CHUNK, 1) for x in (h, y, weights)), strict=True)
        )
        total += loss.detach()
        loss.backward()
    if not torch.isfinite(total):
        raise FloatingPointError("nonfinite loss")


def sync(model):
    if model.device.type == "cuda":
        torch.cuda.synchronize()


def probe(model, tok, opt, train):
    rb.verify_gpu_sr_parity()
    torch.cuda.reset_peak_memory_stats()
    width = max(len(r.prompt) for r in train)
    prompts = [(3,) * width] * 64
    keys = [(6900, str(i), 0) for i in range(64)]
    head = model.lm_head
    old = lambda x: nn.functional.linear(x.float(), head.weight.float())

    def timed(fn, H):
        head.forward = fn
        sync(model)
        t = time.monotonic()
        try:
            result = decode(model, tok, prompts, keys, 0, H, probe=True)
        finally:
            del head.forward
        return result, time.monotonic() - t

    before = opt.frozen_sha256()
    timed(head.forward, 2)
    original, t0 = timed(old, 16)
    cached, t1 = timed(head.forward, 16)
    if original[0] != cached[0] or not torch.equal(original[1], cached[1]):
        raise RuntimeError("cached head drift")
    (paths, _, _, _), elapsed = timed(head.forward, 448)
    # Run two consecutive microbatches (4 rows) so accumulated grads overlap backward.
    backward(
        model,
        tok,
        [Item("", prompts[0], 0)] * 4,
        paths[:4],
        torch.tensor([448, 448, 448, 448]),
        torch.full((4, 448, 4), 1e-5),
    )
    opt.step(probe_only=True)
    model.zero_grad(set_to_none=True)
    torch.cuda.empty_cache()
    peak = torch.cuda.max_memory_allocated()
    total_mem = torch.cuda.get_device_properties(0).total_memory
    limit = min(74 * 2**30, int(0.95 * total_mem))
    if peak > limit or before != opt.frozen_sha256() or opt.step_count:
        raise RuntimeError(f"probe failed peak={peak} limit={limit} total={total_mem}")
    print(
        "S69_PROBE_OK",
        {
            "peak_bytes": peak,
            "total_bytes": total_mem,
            "uncached_s": t0,
            "cached_s": t1,
            "full_s": elapsed,
        },
        flush=True,
    )


def evaluate(model, tok, items, seeds, H):
    draws = [(s, item, d) for item in items for s in seeds for d in range(2)]
    result = []
    for i in range(0, len(draws), 64):
        group = draws[i : i + 64]
        paths, *_ = decode(
            model, tok, [r.prompt for _, r, _ in group], [(s, r.id, d) for s, r, d in group], 0, H
        )
        result.extend(
            data.outcome(tok, ids, r.gold) for ids, (_, r, _) in zip(paths, group, strict=True)
        )
    return result


def execute(cell, cfg, directory, preflight):
    start = time.monotonic()
    tiny = cfg["tiny"]
    model = tiny_base() if tiny else load_base()
    tok = TinyTokenizer() if tiny else data.tokenizer()

    def items(part):
        if tiny:
            return [
                Item(digest(f"{part}{i}".encode()), (4,) * (1 + i), 1 + i % 2) for i in range(2)
            ]
        return data.load(tok, part, directory)

    base = cell == "base"
    seed, arm = (0, "") if base else cell.split("_")
    seed = int(seed)
    opt = rb.StrictMuonOnlyBF16SR(model, seed=seed)
    if len(opt.entries) != (10 if tiny else 3136):
        raise ValueError("matrix count")
    train = items("train")
    if preflight and not tiny:
        probe(model, tok, opt, train)
    frozen = digest(encode(opt.frozen_sha256()))
    watch = opt.entries[0][1]
    initial = watch.detach().clone()
    times = []
    first = []
    rng = np.random.Generator(np.random.PCG64(seed))
    k, p, H = cfg["k"], cfg["p"], cfg["H"]
    order = np.concatenate([rng.permutation(len(train)) for _ in range(2)])
    sync(model)
    training = time.monotonic()
    for i in range(0 if base else cfg["steps"]):
        begin = time.monotonic()
        batch = [train[j] for j in order[i * p : (i + 1) * p]]
        rows, paths, lengths, w, sampled, hashes = rollout(
            model, tok, batch, seed, i + 1, arm, k, H
        )
        if i == 0:
            first = hashes
        verified = time.monotonic()
        backward(model, tok, rows, paths, lengths, w)
        sync(model)
        grad = time.monotonic()
        opt.step()
        sync(model)
        times.append(
            [sampled - begin, verified - sampled, grad - verified, time.monotonic() - grad]
        )
        if not tiny:
            print("S69_STEP", cell, i + 1, times[-1], flush=True)
    train_s = time.monotonic() - training if not base else 0
    if not base and torch.equal(initial, watch):
        raise RuntimeError("no attention weight update survived rounding")
    steps = opt.step_count
    matrices = len(opt.entries)
    del opt
    evaluation = time.monotonic()
    sealed = items("sealed")
    outcomes = evaluate(model, tok, sealed, SEEDS if base else [seed], H)
    eval_s = time.monotonic() - evaluation
    after = digest(
        encode(
            {
                n: digest(p.detach().contiguous().view(torch.uint8).cpu().numpy())
                for n, p in model.named_parameters()
                if not p.requires_grad
            }
        )
    )
    if frozen != after:
        raise RuntimeError("frozen weight drift")
    return {
        "cell": cell,
        "ids": [r.id for r in sealed],
        "outcomes": outcomes,
        "steps": steps,
        "first": first,
        "frozen": [frozen, after],
        "matrices": matrices,
        "train_s": train_s,
        "eval_s": eval_s,
        "wall_s": time.monotonic() - start,
        "times": times,
        "rng_sha256": digest(encode([seed, order.tolist(), H, k, p, SEEDS])),
    }


@contextlib.contextmanager
def lease(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lease").open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
        yield


def durable(path, raw):
    with path.open("xb") as f:
        f.write(raw)
        f.flush()
        try:
            os.fsync(f.fileno())
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
    if path.read_bytes() != raw:
        raise OSError("readback mismatch")


def sync_dir(root):
    try:
        fd = os.open(root, os.O_RDONLY)
    except OSError:
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL, errno.EBADF):
            raise
    finally:
        os.close(fd)


def publish(root, cfg, result, fault=lambda phase: None):
    start = time.monotonic()
    cell = result["cell"]
    key = uuid.uuid4().hex
    raw = encode(result)
    durable(root / f"{key}.json", raw)
    sync_dir(root)
    manifest = {
        "cell": cell,
        "key": key,
        "sha256": digest(raw),
        "config_sha256": digest(encode(cfg)),
        "code_sha256": cfg["code_sha256"],
        "data_sha256": cfg["data_sha256"],
        "seal_s": time.monotonic() - start,
    }
    manifest["checksum"] = digest(encode(manifest))
    manifest_raw = encode(manifest)
    tmp = root / f".{key}"
    durable(tmp, manifest_raw)
    fault("before")
    dest = root / f"COMMITTED_{cell}.json"
    # Atomic create-if-absent on POSIX; clean replace fallback on FUSE mounts lacking hard links.
    try:
        os.link(tmp, dest)
        tmp.unlink()
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
            raise
        if dest.exists():
            tmp.unlink()
            raise FileExistsError(f"already committed: {dest}") from exc
        os.replace(tmp, dest)
    sync_dir(root)
    if dest.read_bytes() != manifest_raw:
        raise OSError("manifest readback mismatch")
    fault("after")


def run(root, directory=None, *, tiny=False, resume=False):
    from verify_s69 import read_cells, validate

    if tiny:
        torch.set_num_threads(1)
    cfg = config(tiny)
    if not tiny:
        for part in data.DATA:
            data.checked_bytes(directory, part)
    with lease(root):
        cells = read_cells(root, cfg, partial=True)
        if cells and not resume:
            raise FileExistsError("existing work requires --resume")
        count = 0
        if len(cells) < len(CELLS):
            # Verify write/replace/readback persistence before loading model weights.
            probe_file = root / (".readback-" + uuid.uuid4().hex)
            durable(probe_file, encode(cfg))
            link = probe_file.with_suffix(".link")
            try:
                os.link(probe_file, link)
                probe_file.unlink()
            except OSError as exc:
                if exc.errno not in (errno.ENOSYS, errno.EPERM, errno.EOPNOTSUPP, errno.EXDEV):
                    raise
                os.replace(probe_file, link)
            sync_dir(root)
            if link.read_bytes() != encode(cfg):
                raise OSError("persistence probe")
            link.unlink()
        for cell in CELLS:
            if cell in cells:
                continue
            result = execute(cell, cfg, directory, count == 0)
            validate({**cells, cell: result}, cfg)
            publish(root, cfg, result)
            cells = read_cells(root, cfg, partial=True)
            if cell not in cells:
                raise OSError(f"committed cell missing on readback: {cell}")
            count += 1
            print("S69_COMMITTED", cell, flush=True)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return count


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--persist-dir", type=Path, required=True)
    parser.add_argument("--data-dir", type=Path, default=HERE / ".ops")
    parser.add_argument("--smoke-tiny", action="store_true")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    count = run(args.persist_dir, args.data_dir, tiny=args.smoke_tiny, resume=args.resume)
    if args.smoke_tiny:
        if run(args.persist_dir, tiny=True, resume=True) != 0:
            raise RuntimeError("resume replayed valid cells")
        print("S69_TINY_PASS", count)
