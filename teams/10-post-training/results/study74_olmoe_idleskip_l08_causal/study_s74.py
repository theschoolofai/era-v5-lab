"""Study 74. Teacher forcing only, with one durable manifest per completed cell."""

import argparse
import contextlib
import errno
import fcntl
import gc
import hashlib
import json
import os
import shutil
import time
import uuid
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import data_s74 as data
import muon_s74 as mu
from data_s74 import MODEL_ID, MODEL_REV, digest, encode, require, sha
from verify_s74 import (
    CELLS,
    CORNERS,
    FROZEN,
    LIMIT,
    config,
    identity_delta,
    layout,
    read_cells,
    reconstruct,
    validate,
    vector_delta,
)

HEAD_CHUNK = 32


def configure_olmoe_model(model: nn.Module) -> None:
    """Apply Study 74 model configuration: dropout off, frozen head, non-reentrant grad checkpointing."""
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

            local = Path(tempfile.gettempdir()) / ("s74-" + sha(str(root.resolve())))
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
    require(len(raw) < LIMIT, "payload too large")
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


def tiny_base(k=2, layers=16, hidden=16, normalize=False):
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
    if traffic.diagnostic is not None:
        traffic.diagnostic.mask = prefix
    traffic.live = (prefix, mask) if train else None
    traffic.capture = routes
    try:
        h = m.model(
            input_ids=x, attention_mask=prefix.long(), use_cache=False
        ).last_hidden_state
    finally:
        traffic.live = None
        if traffic.diagnostic is not None:
            traffic.diagnostic.mask = None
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


def fixed_gate(ids, traffic=None, i=None):
    """Replace only membership. Follow OlmoeTopKRouter's FP32 arithmetic."""

    def hook(module, inputs, output):
        logits, _, selected = output
        require(not module.training and not torch.is_grad_enabled(), "inference only")
        require(
            ids.shape == selected.shape and ids.dtype == selected.dtype, "route layout"
        )
        if traffic is not None and traffic.diagnostic is not None:
            traffic.diagnostic.proposed[i] = selected
        weights = logits.softmax(dim=-1, dtype=torch.float).gather(-1, ids)
        if module.norm_topk_prob:
            weights /= weights.sum(dim=-1, keepdim=True)
        return logits, weights.to(logits.dtype), ids

    return hook


@contextlib.contextmanager
def clamp(model, early_ids, traffic=None):
    layers = model.model.layers
    require(len(early_ids) == len(layers) // 2, "early depth")
    with contextlib.ExitStack() as stack:
        for i, (layer, ids) in enumerate(zip(layers, early_ids)):
            # Prepend so Traffic measures actual dispatched IDs.
            stack.enter_context(
                layer.mlp.gate.register_forward_hook(
                    fixed_gate(ids, traffic, i), prepend=True
                )
            )
        yield


@torch.no_grad()
def logs(model, traffic, rows, early_ids=None, capture=True):
    model.eval()
    traffic.reset()
    with (
        clamp(model, early_ids, traffic)
        if early_ids is not None
        else contextlib.nullcontext()
    ):
        h, y, mask, prefix = forward(model, traffic, rows, routes=capture)
    return score(model, h, y, mask, prefix, traffic, capture, 0)


def score(model, h, y, mask, prefix, traffic, capture, first):
    head = model.lm_head.weight.float()
    logp = torch.cat(
        [
            nn.functional.linear(x.float(), head).log_softmax(-1)
            for x in h.split(HEAD_CHUNK)
        ]
    )
    tok = -logp.gather(1, y[:, None]).flatten()
    # A fixed reduction tree avoids unordered floating-point atomic adds
    # when comparing the replayed corner to its full-model identity.
    nll = tok.new_zeros(mask.shape).masked_scatter_(mask, tok).sum(1)
    ids = (
        torch.stack([traffic.routes[i] for i in range(first, traffic.layers)])
        if capture
        else None
    )
    return logp, nll / mask.sum(1), ids, prefix


def per_prompt_overlap(ids, reference, prefix):
    # Preserve padded positions for replay, exclude them from every statistic.
    hits = (ids[..., None] == reference[..., None, :]).any(-1).sum(-1)
    hits = hits.view(len(ids), *prefix.shape)
    return (hits * prefix).sum(-1).double() / (prefix.sum(-1) * ids.shape[-1])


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


def make(tiny):
    model = tiny_base() if tiny else load_base()
    mu.entries(model)
    return model, mu.Traffic(model)


def groups(model):
    return {
        "q": [
            getattr(l.self_attn, k + "_proj").weight
            for l in model.model.layers[8:]
            for k in "qk"
        ],
        "v": [
            getattr(l.self_attn, k + "_proj").weight
            for l in model.model.layers[8:]
            for k in "vo"
        ],
        "x": [
            getattr(l.mlp.experts, k)
            for l in model.model.layers[8:]
            for k in ("gate_up_proj", "down_proj")
        ],
    }


def host_tail(model):
    return {
        k: [p.detach().to("cpu", copy=True) for p in ps]
        for k, ps in groups(model).items()
    }


@torch.no_grad()
def install(model, tails, code, current="---"):
    for (key, ps), src, old in zip(groups(model).items(), code, current, strict=True):
        if src != old:
            for p, x in zip(ps, tails[src][key], strict=True):
                require(
                    x.device.type == "cpu"
                    and x.shape == p.shape
                    and p.dtype == x.dtype == torch.bfloat16,
                    "tail layout",
                )
                p.copy_(x)


def row_key(rows):
    return sha([[r["id"], r["ids"], r["start"]] for r in rows])


@torch.no_grad()
def replay(m, t, rows, residual):
    from transformers.masking_utils import create_causal_mask

    key, h, mask, pos = residual
    _, y, prefix, supervised = batch(rows, m.device)
    require(
        key == row_key(rows)
        and torch.equal(mask, prefix.cpu())
        and h.shape == (*mask.shape, m.config.hidden_size)
        and h.dtype == torch.bfloat16
        and torch.equal(pos, torch.arange(mask.size(1))[None, :]),
        "stale residual",
    )
    t.reset()
    t.capture = True
    if t.diagnostic is not None:
        t.diagnostic.mask = prefix
    h = h.to(m.device)
    pos = pos.to(m.device)
    causal = create_causal_mask(
        config=m.config,
        inputs_embeds=h,
        attention_mask=prefix.long(),
        past_key_values=None,
        position_ids=pos,
    )
    emb = m.model.rotary_emb(h, pos)
    try:
        for layer in m.model.layers[8:]:
            h = layer(
                h,
                position_embeddings=emb,
                attention_mask=causal,
                position_ids=pos,
                past_key_values=None,
                use_cache=False,
            )
    finally:
        t.capture = False
    return score(
        m, m.model.norm(h)[supervised], y[supervised], supervised, prefix, t, True, 8
    )


def capture(m, t, rows, early, store):
    def save(module, inputs):
        h = inputs[0]
        prefix = batch(rows, "cpu")[2]
        store.append(
            (
                row_key(rows),
                h.detach().to("cpu", copy=True),
                prefix,
                torch.arange(prefix.size(1))[None, :],
            )
        )

    with m.model.layers[8].register_forward_pre_hook(save):
        return logs(m, t, rows, early)


def target(m, t, rows):
    t.diagnostic = mu.Diagnostics()
    scores = []
    for i in range(0, len(rows), 8):
        scores.extend(logs(m, t, rows[i : i + 8], capture=False)[1].tolist())
    diag = t.diagnostic.report()
    t.diagnostic = None
    return scores, diag


def layer_means(churn, store):
    # Match the replay reduction shape without changing non-donor cells.
    if store is not None:
        return torch.cat([x.mean(1) for x in churn.split(8, dim=0)])
    return churn.mean(1)


@torch.no_grad()
def retention(
    m,
    t,
    panel,
    cache,
    base=False,
    clamped=False,
    store=None,
    residuals=None,
    reduction_check=None,
):
    t.diagnostic = mu.Diagnostics()
    drift, scores, overlap = [], [], []
    for i in range(0, len(panel), 8):
        rows = panel[i : i + 8]
        if residuals is not None:
            lp, nll, ids, prefix = replay(m, t, rows, residuals[i // 8])
        else:
            if clamped:
                require(cache[i][2] == row_key(rows), "stale base")
            early = cache[i][1][:8].to(m.device) if clamped else None
            lp, nll, ids, prefix = (
                logs(m, t, rows, early)
                if store is None
                else capture(m, t, rows, early, store)
            )
        if base and not clamped:
            cache[i] = (lp.cpu(), ids.cpu(), row_key(rows))
        ref, top, key = cache[i]
        require(key == row_key(rows), "stale base")
        drift.append(kl(ref.to(m.device), lp).view(len(rows), 8).mean(1))
        scores.append(nll)
        overlap.append(per_prompt_overlap(ids, top[-len(ids) :].to(m.device), prefix))
    churn = 1 - torch.cat(overlap, dim=1)
    diag = t.diagnostic.report()
    t.diagnostic = None
    layers = layer_means(churn, store).tolist()
    if reduction_check is not None:
        unsplit = churn.mean(1).tolist()
        reduction_check.update(vector_delta(layers, unsplit))
        # Nonnegative double means have monotonically ordered bit patterns.
        bits = np.asarray([layers, unsplit], dtype=np.float64).view(np.int64)
        reduction_check["max_ulp"] = int(np.abs(bits[0] - bits[1]).max())
    return {
        "K": torch.cat(drift).tolist(),
        "G": torch.cat(scores).tolist(),
        "layers": layers,
        "churn": (
            churn[-8:].contiguous().mean(0)
            if store is not None or residuals is not None
            else churn[-8:].mean(0)
        ).tolist(),
        "diag": diag,
    }


def checkpoint_eval(m, t, parts, cache, final=None):
    scores, diag = target(m, t, parts["dev"])
    ret = final or retention(m, t, parts["fresh"], cache["fresh"])
    return {
        "L": scores,
        "K": ret["K"],
        "G": ret["G"],
        "dev_diag": diag,
        "ret_diag": ret["diag"],
    }


def swap(m, t, parts, cache, tails, residuals, seed):
    keys = {a: f"{seed}_{a}" for a in "QEJ"}
    require(set(tails) == set(residuals) == set(keys.values()), "cross-seed donors")
    tails = {a: tails[k] for a, k in keys.items()}
    residuals = {a: residuals[k] for a, k in keys.items()}
    result = {"ret": {}, "fresh": {}}
    current = "JJJ"
    try:

        def tail_key(code):
            return code[1:]

        for code in sorted(CORNERS, key=tail_key):
            install(m, tails, code[1:], current)
            current = code[1:]
            for panel, output in result.items():
                output[code] = retention(
                    m,
                    t,
                    parts[panel],
                    cache[panel],
                    residuals=residuals[code[0]][panel],
                )
    finally:
        install(m, tails, "JJJ")
    return result


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def snapshot(path, identity, obj):
    # Immutable data first. The pointer is the only commit operation.
    path.parent.mkdir(exist_ok=True, parents=True)
    p = path.with_name(uuid.uuid4().hex + ".pt")
    with p.open("xb") as f:
        torch.save(obj, f)
        f.flush()
        os.fsync(f.fileno())
    tmp = p.with_suffix(".pending")
    durable(tmp, encode({"name": p.name, "sha": checksum(p), "identity": identity}))
    old = path.parent / json.loads(path.read_bytes())["name"] if path.exists() else None
    tmp.replace(path)
    sync_dir(path.parent)
    if old:
        old.unlink()


def restore(path, identity):
    info = json.loads(path.read_bytes())
    p = path.parent / info["name"]
    require(
        info["identity"] == identity
        and p.parent == path.parent
        and p.suffix == ".pt"
        and checksum(p) == info["sha"],
        "checkpoint integrity",
    )
    return torch.load(p, weights_only=True, map_location="cpu", mmap=True)


def state(opt, trace, checks, order, elapsed):
    return {
        "params": [b[0].detach() for b in opt.blocks],
        "momentum": opt.momentum,
        "ema": torch.from_numpy(opt.scale.ema),
        "cursor": opt.step_count,
        "cumulative": opt.cumulative,
        "rng": torch.get_rng_state(),
        "device_rng": torch.cuda.get_rng_state() if opt.keys.is_cuda else None,
        "trace": trace,
        "checks": checks,
        "order": order,
        "elapsed": elapsed,
    }


@torch.no_grad()
def apply_state(opt, x):
    require(x["cursor"] == len(x["trace"]) == len(x["order"]), "cursor")
    for (p, *_), v, buf, b in zip(
        opt.blocks, x["params"], opt.momentum, x["momentum"], strict=True
    ):
        require(
            p.shape == v.shape == b.shape and v.dtype == b.dtype == torch.bfloat16,
            "resume layout",
        )
        p.copy_(v)
        buf.copy_(b)
    opt.scale.ema = x["ema"].numpy().copy()
    opt.cumulative = x["cumulative"]
    opt.step_count = x["cursor"]
    torch.set_rng_state(x["rng"])
    if opt.keys.is_cuda:
        torch.cuda.set_rng_state(x["device_rng"])


def ephemeral():
    return os.environ.get("S74_EPHEMERAL") == "1"


def execute(cell, cfg, parts, cache, tails, residuals, work, base_checks=None):
    start = time.monotonic()
    tiny = cfg["tiny"]
    if not tiny:
        torch.cuda.reset_peak_memory_stats()
    m, t = make(tiny)
    if not tiny:
        check_dispatch(m)
    before = mu.frozen(m)
    require(tiny or before == FROZEN, "wrong frozen backbone")
    base = cell == "base"
    result = {"cell": cell, "trace": [], "train_s": 0.0, "order": []}
    arm = None
    if base:
        result.update(layout=layout(parts), config=json.loads(encode(cfg)))
        parity(m.device)
    else:
        s, arm = cell.split("_", 1)
        torch.manual_seed(int(s))
        opt = mu.Muon(m, arm, int(s))
        check = arm in ("B_1", "P_1")
        checks = {"0": base_checks} if check else {}
        path = work / (cell + ".cursor")
        identity = sha([cfg, cell])
        if path.exists():
            x = restore(path, identity)
            apply_state(opt, x)
            checks = x["checks"]
            result.update(trace=x["trace"], order=x["order"], train_s=x["elapsed"])
            start -= x["elapsed"]
            del x
        for i, rows in zip(range(cfg["steps"]), batches(parts, int(s))):
            if i < opt.step_count:
                continue
            tick = time.monotonic()
            result["order"].append(sha([r["id"] for r in rows]))
            t.diagnostic = mu.Diagnostics()
            hits, weights = backward(m, t, rows)
            diag = t.diagnostic.report()
            t.diagnostic = None
            step = opt.step(hits, weights)
            step["diag"] = diag
            result["trace"].append(step)
            m.zero_grad(set_to_none=True)
            peak, limit = memory(tiny)
            require(tiny or peak < limit, "training peak")
            result["train_s"] += time.monotonic() - tick
            if (i + 1) % (cfg["steps"] // 4) == 0 and i + 1 < cfg["steps"]:
                if check:
                    checks[str(i + 1)] = checkpoint_eval(m, t, parts, cache)
                # Disposable workers resume only from durable cell commits.
                # A full optimizer checkpoint on ephemeral disk cannot survive a spot loss.
                if not ephemeral():
                    snapshot(
                        path,
                        identity,
                        state(
                            opt,
                            result["trace"],
                            checks,
                            result["order"],
                            result["train_s"],
                        ),
                    )
            if not tiny:
                print("S74_STEP", cell, i + 1, flush=True)
        del opt
        gc.collect()
        if not tiny:
            torch.cuda.empty_cache()
    m.eval()
    donor = arm in ("Q", "E", "J")
    if donor:
        tails[cell] = host_tail(m)
        residuals[cell] = {"ret": [], "fresh": []}
    for key in ("eval", "target"):
        result[key], result[key + "_diag"] = target(m, t, parts[key])
    for key in ("ret", "fresh"):
        reduction_check = {} if arm == "Q" else None
        result[key] = {
            "free": retention(m, t, parts[key], cache[key], base),
            "clamped": retention(
                m,
                t,
                parts[key],
                cache[key],
                base,
                True,
                residuals[cell][key] if donor else None,
                reduction_check=reduction_check,
            ),
        }
        if arm == "Q":
            replayed = retention(
                m, t, parts[key], cache[key], residuals=residuals[cell][key]
            )
            delta = identity_delta(replayed, result[key]["clamped"])
            print(
                "S74_DONOR_SELF_CHECK",
                cell,
                key,
                encode({**delta, "split_vs_unsplit": reduction_check}).decode(),
                flush=True,
            )
            require(all(d["count"] == 0 for d in delta.values()), "donor self replay")
    if base:
        result["initial"] = checkpoint_eval(m, t, parts, cache, result["fresh"]["free"])
    elif check:
        checks[str(cfg["steps"])] = checkpoint_eval(
            m, t, parts, cache, result["fresh"]["free"]
        )
        result["checks"] = checks
    if arm == "J":
        tick = time.monotonic()
        result["swaps"] = swap(m, t, parts, cache, tails, residuals, s)
        result["swap_s"] = time.monotonic() - tick
    after = mu.frozen(m)
    peak, limit = memory(tiny)
    require(tiny or peak < limit, "evaluation peak")
    result.update(
        frozen=[before, after],
        peak_bytes=peak,
        wall_s=time.monotonic() - start,
    )
    return result


def rebuild_cache(tiny, parts, cache, base):
    # Only the per-token log probabilities and route IDs are absent from
    # the committed base. Do not execute or publish another base cell.
    m, t = make(tiny)
    if not tiny:
        check_dispatch(m)
    require(mu.frozen(m) == base["frozen"][0], "wrong frozen backbone")
    parity(m.device)
    for key in ("ret", "fresh"):
        for i in range(0, len(parts[key]), 8):
            rows = parts[key][i : i + 8]
            lp, nll, ids, _ = logs(m, t, rows)
            require(nll.tolist() == base[key]["free"]["G"][i : i + 8], "base replay")
            cache[key][i] = (lp.cpu(), ids.cpu(), row_key(rows))


def budget(cells):
    if "S74_DEADLINE" not in os.environ:
        return
    elapsed = [
        v["wall_s"] - v.get("swap_s", 0) for k, v in cells.items() if k != "base"
    ]
    swaps = [v["swap_s"] for v in cells.values() if "swap_s" in v]
    estimate = (
        (22 - len(elapsed)) * (np.mean(elapsed) if elapsed else 245)
        + (2 - len(swaps)) * (max(swaps) if swaps else 300)
        + 90
    )
    require(
        time.time() + estimate < float(os.environ["S74_DEADLINE"]),
        "full matrix forecast",
    )
    print("S74_REMAINING_SECONDS", estimate, flush=True)


def run(root, tiny=False, resume=False):
    if tiny:
        torch.set_num_threads(1)
    import transformers

    require(transformers.__version__ == "5.22.1", "model implementation")
    cfg = config(tiny)
    parts = data.synthetic(True) if tiny else data.load()
    work = Path(os.environ.get("S74_WORK", root / ".state"))
    if not tiny:
        require(
            "S74_DEADLINE" in os.environ and cfg["data_sha256"], "sealed launch only"
        )
        total = torch.cuda.get_device_properties(0).total_memory
        torch.cuda.set_per_process_memory_fraction(min(0.98, 44 * 2**30 / total), 0)
        require(
            shutil.disk_usage(work.parent).free > (20 if ephemeral() else 100) * 2**30,
            "checkpoint disk",
        )
        require(
            os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") > 40 * 2**30,
            "host memory",
        )
    with lease(root):
        cells = read_cells(root, cfg, partial=True)
        if cells and not resume:
            raise FileExistsError("use --resume")
        if len(cells) == len(CELLS):
            return 0
        cache = {"ret": {}, "fresh": {}}
        tails, residuals = {}, {}
        budget(cells)
        if cells:
            rebuild_cache(tiny, parts, cache, cells["base"])
            gc.collect()
            if not tiny:
                torch.cuda.empty_cache()
        n = 0
        for cell in CELLS:
            if cell in cells:
                if cell.endswith(("_Q", "_E")) and cell[:5] + "J" not in cells:
                    tails[cell], residuals[cell] = restore(
                        work / (cell + ".donor"), sha([cfg, cell, cells[cell]["order"]])
                    )
                continue
            budget(cells)
            result = execute(
                cell,
                cfg,
                parts,
                cache,
                tails,
                residuals,
                work,
                cells.get("base", {}).get("initial"),
            )
            validate({**cells, cell: result}, cfg)
            if cell.endswith(("_Q", "_E")) and not ephemeral():
                snapshot(
                    work / (cell + ".donor"),
                    sha([cfg, cell, result["order"]]),
                    (tails[cell], residuals[cell]),
                )
            publish(root, cfg, result)
            cells[cell] = result
            print("S74_COMMITTED", cell, flush=True)
            if cell == CELLS[-1] and not tiny:
                reconstruct(cells)
            if cell.endswith("_J"):
                tails.clear()
                residuals.clear()
            for path in [work / (cell + ".cursor")] + (
                [work / (cell[:5] + a + ".donor") for a in "QE"]
                if cell.endswith("_J")
                else []
            ):
                if path.exists():
                    blob = work / json.loads(path.read_bytes())["name"]
                    path.unlink()
                    blob.unlink()
            n += 1
            gc.collect()
            if not tiny:
                torch.cuda.empty_cache()
        read_cells(root, cfg)
        return n


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--tiny", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--persist-dir", type=Path, default=Path("out"))
    args = parser.parse_args()
    print("S74_DONE", run(args.persist_dir, args.tiny, args.resume))
