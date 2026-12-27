"""Study 72. Teacher forcing only, with one durable manifest per completed cell."""

import argparse
import contextlib
import errno
import fcntl
import gc
import os
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import data_s72 as data
import muon_s72 as mu
from data_s72 import MODEL_ID, MODEL_REV, digest, encode, require, sha
from verify_s72 import CELLS, config, read_cells, validate

HEAD_CHUNK = 32


def configure_olmoe_model(model: nn.Module) -> None:
    """Apply Study 72 model configuration: dropout off, frozen head, non-reentrant grad checkpointing."""
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.p = 0.0
    for layer in model.model.layers:
        layer.self_attn.attention_dropout = 0.0
    if hasattr(model, "lm_head") and isinstance(model.lm_head, nn.Linear):
        model.lm_head.weight.requires_grad_(False)
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(
            gradient_checkpointing_kwargs={"use_reentrant": False}
        )
    model.eval()


def check_dispatch(model):
    if (
        model.config._experts_implementation != "grouped_mm"
        or not model._grouped_mm_can_dispatch()
    ):
        raise RuntimeError("grouped_mm expert dispatch unavailable")


def load_base():
    from transformers import OlmoeForCausalLM

    model = OlmoeForCausalLM.from_pretrained(
        MODEL_ID,
        revision=MODEL_REV,
        dtype=torch.bfloat16,
        device_map={"": "cuda"},
        experts_implementation="grouped_mm",
        token=False,
        trust_remote_code=False,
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


@contextlib.contextmanager
def lease(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lease").open("a+b") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL):
                raise
            # Some mounts lack advisory locks. Serialize writers on the job host.
            import tempfile

            local = Path(tempfile.gettempdir()) / ("s72-" + sha(str(root.resolve())))
            with local.open("a+b") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                yield
                return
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
    except OSError as exc:
        if exc.errno not in (errno.EINVAL, errno.ENOSYS, errno.EOPNOTSUPP):
            raise
        return
    try:
        os.fsync(fd)
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP, errno.EINVAL, errno.EBADF):
            raise
    finally:
        os.close(fd)


def no_fault(phase):
    pass


def publish(root, cfg, result, fault=no_fault):
    start = time.monotonic()
    cell = result["cell"]
    key = uuid.uuid4().hex
    raw = encode(result)
    require(len(raw) < 120000, "payload too large")
    fault("before_payload")
    durable(root / f"{key}.json", raw)
    fault("after_payload")
    sync_dir(root)
    fault("after_payload_sync")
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
    fault("before_manifest")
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
    fault("published")
    sync_dir(root)
    fault("synced")
    if dest.read_bytes() != manifest_raw:
        raise OSError("manifest readback mismatch")
    fault("after")


def tiny_base(k=2, layers=2, hidden=16, normalize=False):
    from transformers import OlmoeConfig, OlmoeForCausalLM

    torch.manual_seed(70)
    cfg = OlmoeConfig(
        vocab_size=32,
        hidden_size=hidden,
        intermediate_size=16,
        num_hidden_layers=layers,
        norm_topk_prob=normalize,
        num_attention_heads=2,
        num_key_value_heads=2,
        num_experts=4,
        num_experts_per_tok=k,
        pad_token_id=0,
        eos_token_id=1,
    )
    model = OlmoeForCausalLM(cfg).bfloat16()
    configure_olmoe_model(model)
    return model


def batch(rows, device):
    lengths = [len(r["ids"]) - 1 for r in rows]
    t = torch.arange(max(lengths), device=device)[None, :]
    prefix = t < torch.tensor(lengths, device=device)[:, None]
    supervised = prefix & (
        t >= torch.tensor([r["start"] - 1 for r in rows], device=device)[:, None]
    )
    ids = torch.tensor(
        [r["ids"] + [0] * (max(lengths) - n) for r, n in zip(rows, lengths)],
        device=device,
    )
    return ids[:, :-1], ids[:, 1:], prefix, supervised


def forward(m, traffic, rows, train=False, routes=False):
    x, y, prefix, mask = batch(rows, m.device)
    traffic.live = (prefix, mask) if train else None
    traffic.capture = routes
    try:
        h = m.model(
            input_ids=x, attention_mask=prefix.long(), use_cache=False
        ).last_hidden_state
    finally:
        traffic.live = None
        traffic.capture = False
    return h[mask], y[mask], mask, prefix


def backward(m, traffic, rows):
    require(
        len(rows) == 8 and [r["source"] for r in rows] == ["math"] * 4 + ["code"] * 4,
        "training domains",
    )
    m.train()
    traffic.reset()
    m.zero_grad(set_to_none=True)

    # One transient cast per backward call, reused by all checkpoint chunks.
    head = m.lm_head.weight.float()

    def loss(h, y, w):
        return (
            nn.functional.cross_entropy(
                nn.functional.linear(h.float(), head), y, reduction="none"
            )
            * w
        ).sum()

    total = 0.0
    for j in range(0, 8, 2):
        h, y, mask, _ = forward(m, traffic, rows[j : j + 2], train=True)
        weight = (1.0 / (8 * mask.sum(1, keepdim=True))).expand_as(mask)[mask]
        value = sum(
            checkpoint(loss, *chunk, use_reentrant=False)
            for chunk in zip(
                *(v.split(HEAD_CHUNK) for v in (h, y, weight)), strict=True
            )
        )
        total = total + value.detach()
        value.backward()
    require(bool(torch.isfinite(total)), "loss")
    return traffic.finish(4)


def kl(base, fit):
    # Renormalize log scores in double precision for very small drift.
    b = base.double().log_softmax(-1)
    q = fit.double().log_softmax(-1)
    return (b.exp() * (b - q)).sum(-1)


def fixed_gate(ids):
    """Replace only membership. Follow OlmoeTopKRouter's FP32 arithmetic."""

    def hook(module, inputs, output):
        logits, _, selected = output
        require(not module.training and not torch.is_grad_enabled(), "inference only")
        require(
            ids.shape == selected.shape and ids.dtype == selected.dtype, "route layout"
        )
        weights = logits.softmax(dim=-1, dtype=torch.float).gather(-1, ids)
        if module.norm_topk_prob:
            weights /= weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), ids

    return hook


@contextlib.contextmanager
def clamp(model, early_ids):
    layers = model.model.layers
    require(len(early_ids) == len(layers) // 2, "early depth")
    with contextlib.ExitStack() as stack:
        for layer, ids in zip(layers, early_ids):
            # Prepend so Traffic measures actual dispatched IDs.
            stack.enter_context(
                layer.mlp.gate.register_forward_hook(fixed_gate(ids), prepend=True)
            )
        yield


@torch.no_grad()
def logs(model, traffic, rows, early_ids=None, capture=True):
    model.eval()
    traffic.reset()
    with clamp(model, early_ids) if early_ids is not None else contextlib.nullcontext():
        h, y, mask, prefix = forward(model, traffic, rows, routes=capture)
    head = model.lm_head.weight.float()
    logp = torch.cat(
        [
            nn.functional.linear(x.float(), head).log_softmax(-1)
            for x in h.split(HEAD_CHUNK)
        ]
    )
    tok = -logp.gather(1, y[:, None]).flatten()
    nll = torch.zeros(len(rows), device=model.device)
    nll.scatter_add_(0, mask.nonzero()[:, 0], tok)
    ids = (
        torch.stack([traffic.routes[i] for i in range(traffic.layers)])
        if capture
        else None
    )
    return logp, nll / mask.sum(1), ids, prefix


def per_prompt_overlap(ids, reference, prefix):
    # Preserve padded positions for replay, exclude them from every statistic.
    hits = (ids[..., None] == reference[..., None, :]).any(-1).sum(-1)
    hits = hits.view(len(ids), *prefix.shape)
    return (hits * prefix).sum(-1).double() / (prefix.sum(-1) * ids.shape[-1])


@torch.no_grad()
def evaluate(m, traffic, parts, cache, base):
    scores = []
    for i in range(0, 256, 8):
        scores.extend(
            logs(m, traffic, parts["eval"][i : i + 8], capture=False)[1].tolist()
        )
    out = {"L_math": scores[:128], "L_code": scores[128:]}
    half = traffic.layers // 2
    for mode in ("free", "clamped"):
        drift, scores, overlaps = [], [], []
        for i in range(0, 256, 8):
            rows = parts["ret"][i : i + 8]
            early = None if mode == "free" else cache[i][1][:half].to(m.device)
            lp, nll, ids, prefix = logs(m, traffic, rows, early)
            if base and mode == "free":
                cache[i] = (lp.cpu(), ids.cpu())
            ref, top = cache[i]
            drift.extend(kl(ref.to(m.device), lp).view(len(rows), 8).mean(1).tolist())
            scores.extend(nll.tolist())
            overlaps.append(per_prompt_overlap(ids, top.to(m.device), prefix))
        overlap = torch.cat(overlaps, dim=1)
        out["K_openbookqa_" + mode] = drift[:128]
        out["K_winogrande_" + mode] = drift[128:]
        out["general_nll_" + mode] = scores
        out["overlap_" + mode] = overlap.mean(1).tolist()
        out["late_churn_" + mode] = (1 - overlap[half:].mean(0)).tolist()
    return out


def batches(parts, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    a, b = rng.permutation(256), rng.permutation(256) + 256
    for i in range(0, 256, 4):
        yield [parts["train"][j] for j in [*a[i : i + 4], *b[i : i + 4]]]


def memory(tiny):
    if tiny:
        return 0, 0
    torch.cuda.synchronize()
    return torch.cuda.max_memory_allocated(), min(
        int(0.95 * torch.cuda.get_device_properties(0).total_memory), int(42.17 * 2**30)
    )


def parity(device):
    require(device.type == "cpu" or mu._HAS_TRITON, "missing fused SR")
    x = torch.randn((3, 7, 1031), generator=torch.Generator().manual_seed(70))
    k = torch.tensor(
        [mu.philox_key_u32_s60(7211, i) for i in (0, 1, 3135)]
    ).T.contiguous()
    cpu = mu.fused_philox_sr_bf16(x, *k, 13)
    actual = mu.fused_philox_sr_bf16(x.to(device), *k.to(device), 13)
    require(torch.equal(cpu, actual.cpu()), "SR parity")


def probe(m, traffic, parts, tiny):
    check_dispatch(m)
    parity(m.device)
    if not tiny:
        torch.cuda.reset_peak_memory_stats()
    before = mu.frozen(m)
    opt = mu.Muon(m, "P", 7211)
    rows = next(batches(parts, 7211))
    # Force even expert coverage through both original and checkpoint forwards.
    traffic.force = True
    try:
        with torch.autograd.profiler.profile() as profile, torch.no_grad():
            forward(m, traffic, rows[:2])
        require(
            any("grouped_mm" in e.key for e in profile.key_averages()),
            "grouped dispatch",
        )
        width = 16 if tiny else 256
        full = [dict(r, ids=(r["ids"] * width)[:width], start=1) for r in rows]
        counts, weights = backward(m, traffic, full)
        covered = opt.coverage()
        require(covered == opt.matrices == (32 if tiny else 3136), "gradient coverage")
        opt.step(counts, weighted=weights)
    finally:
        traffic.force = False
    peak, limit = memory(tiny)
    require((tiny or peak < limit) and mu.frozen(m) == before, "peak or frozen")
    return {
        "covered": covered,
        "peak_bytes": peak,
        "limit_bytes": limit,
        "frozen": before,
        "grouped": True,
        "sr": True,
    }


def make(tiny):
    model = tiny_base() if tiny else load_base()
    mu.entries(model)
    return model, mu.Traffic(model)


def startup(parts, tiny):
    m, t = make(tiny)
    result = probe(m, t, parts, tiny)
    print("S72_PROBE_OK", result, flush=True)
    return result


def execute(cell, cfg, parts, cache, probe_result):
    start = time.monotonic()
    tiny = cfg["tiny"]
    if not tiny:
        torch.cuda.reset_peak_memory_stats()
    model, traffic = make(tiny)
    before = mu.frozen(model)
    base = cell == "base"
    trace = []
    order = []
    train_s = 0.0
    if not base:
        s, arm = cell.split("_")
        seed = int(s)
        torch.manual_seed(seed)
        opt = mu.Muon(model, arm, seed)
        start_train = time.monotonic()
        for i, rows in zip(range(cfg["steps"]), batches(parts, seed)):
            order.extend(r["id"] for r in rows)
            hits, weights = backward(model, traffic, rows)
            trace.append(opt.step(hits, weights))
            if not tiny:
                print("S72_STEP", cell, i + 1, flush=True)
        memory(tiny)
        train_s = time.monotonic() - start_train
        model.zero_grad(set_to_none=True)
        del opt
    eval_start = time.monotonic()
    result = evaluate(model, traffic, parts, cache, base)
    eval_s = time.monotonic() - eval_start
    after = mu.frozen(model)
    peak, _ = memory(tiny)
    result.update(
        cell=cell,
        trace=trace,
        frozen=[before, after],
        order_sha256=sha(order),
        peak_bytes=peak,
        train_s=train_s,
        eval_s=eval_s,
        wall_s=time.monotonic() - start,
    )
    if base:
        result.update(
            groups=data.groups(parts),
            probe=probe_result,
            split_hashes=data.hashes(parts),
        )
    return result


def budget(cells):
    if "S72_DEADLINE" not in os.environ:
        return
    now = time.time()
    times = [v["wall_s"] for k, v in cells.items() if k != "base"]
    estimate = max(times, default=300.0)
    require(now + estimate + 90 < float(os.environ["S72_DEADLINE"]), "reserve teardown")
    if times:
        projection = (
            now
            - float(os.environ["S72_START"])
            + np.mean(times) * (len(CELLS) - 1 - len(times))
            + 90
        ) * float(os.environ["S72_RATE"]) / 3600 + float(os.environ["S72_PRIOR"])
        print("S72_REFORECAST_USD", projection, flush=True)
        require(
            projection <= float(os.environ.get("S72_FORECAST", "2.55")),
            "cost reforecast",
        )


def run(root, tiny=False, resume=False, probe_only=False):
    if tiny:
        torch.set_num_threads(1)
    cfg = config(tiny)
    parts = data.synthetic() if tiny else data.load()
    with lease(root):
        cells = read_cells(root, cfg, partial=True)
        if cells and not resume:
            raise FileExistsError("use --resume")
        if len(cells) == len(CELLS) and not probe_only:
            return 0
        budget(cells)
        probe_result = startup(parts, tiny)
        gc.collect()
        if probe_only:
            return 0
        cache = {}
        if "base" in cells:
            m, t = make(tiny)
            require(
                mu.frozen(m) == probe_result["frozen"] == cells["base"]["frozen"][0],
                "resumed backbone",
            )
            rebuilt = evaluate(m, t, parts, cache, True)
            require(
                all(
                    abs(v) <= 1e-6
                    for k in ("K_openbookqa_clamped", "K_winogrande_clamped")
                    for v in rebuilt[k]
                )
                and min(rebuilt["overlap_clamped"]) == 1,
                "resumed clamp",
            )
            del m, t
            gc.collect()
        n = 0
        for cell in CELLS:
            if cell in cells:
                continue
            budget(cells)
            result = execute(cell, cfg, parts, cache, probe_result)
            validate({**cells, cell: result}, cfg)
            publish(root, cfg, result)
            cells = read_cells(root, cfg, partial=True)
            require(cell in cells, "readback")
            n += 1
            print("S72_COMMITTED", cell, flush=True)
            gc.collect()
            if not tiny:
                torch.cuda.empty_cache()
        return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--persist-dir", type=Path, default=Path("out"))
    args = parser.parse_args()
    print("S72_DONE", run(args.persist_dir, args.tiny, args.resume, args.probe_only))
