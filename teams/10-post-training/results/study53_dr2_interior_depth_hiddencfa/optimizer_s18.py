"""Observe the pinned Muon step while keeping the native matrix update intact."""
import inspect
import textwrap

import torch


class RoutingError(RuntimeError):
    pass


def active_parameters(parameters, skip_zero):
    present = [p for p in parameters if p.grad is not None]
    if not skip_zero or not present:
        return present, 0
    # Infinity norm is zero exactly for an all-zero dense gradient. Transfer one mask
    # for the whole group instead of synchronizing once per matrix inside the native loop.
    norms = torch._foreach_norm([p.grad for p in present], float("inf"))
    active = torch.stack(norms).ne(0).tolist()
    return [p for p, update in zip(present, active, strict=True) if update], active.count(False)


def tracked_class(native):
    original = native.Muon
    source = textwrap.dedent(inspect.getsource(original.step))
    scan = """        for p in group["params"]:
            if p.grad is None:
                continue
            if skip_zero and int(torch.count_nonzero(p.grad)) == 0:
                continue
"""
    if source.count(scan) != 1:
        raise RoutingError("pinned Muon guard changed")
    source = source.replace(scan, """        active, skipped = _study18_active(group["params"], skip_zero)
        self.zero_grad_skipped_total += skipped
        for p in active:
""")
    namespace = {**vars(native), "_study18_active": active_parameters}
    exec(compile(source, "<study18 Muon guard>", "exec"), namespace)

    class TrackedMuon(original):
        step = namespace["step"]

        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            self.zero_grad_skipped_total = 0

        def state_dict(self):
            return {**super().state_dict(), "zero_grad_skipped_total": self.zero_grad_skipped_total}

        def load_state_dict(self, state_dict):
            self.zero_grad_skipped_total = state_dict["zero_grad_skipped_total"]
            super().load_state_dict({k: state_dict[k] for k in ("state", "param_groups")})

    return TrackedMuon


def routing(opt, weights, marker, marker_ids, kind, lr, muon_lr):
    ids = {id(p) for p in weights.values()}
    if len(ids) != len(weights) or id(marker) in ids or marker.ndim != 2 or len(set(marker_ids)) != 9:
        raise RoutingError("trainable matrix or marker inventory differs")
    optimizers = dict(opt.named)
    hybrid = kind == "hybrid_muon"
    if opt.meta["kind"] != kind or set(optimizers) != ({"muon", "adamw"} if hybrid else {"adamw"}):
        raise RoutingError("optimizer kind differs")
    adam = optimizers["adamw"]
    if not isinstance(adam, torch.optim.AdamW):
        raise RoutingError("marker optimizer is not AdamW")
    groups = adam.param_groups
    marker_groups = [g for g in groups if any(p is marker for p in g["params"])]
    if (len(marker_groups) != 1 or len(marker_groups[0]["params"]) != 1
            or marker_groups[0]["base_lr"] != 0.01 or any(g["weight_decay"] != 0.0 for g in groups)):
        raise RoutingError("marker is not alone on AdamW with marker LR and zero weight decay")
    adam_ids = {id(p) for g in groups for p in g["params"]}
    if adam_ids != ({id(marker)} if hybrid else ids | {id(marker)}):
        raise RoutingError("AdamW parameter set differs")
    if not hybrid and any(g["base_lr"] != lr for g in groups if g is not marker_groups[0]):
        raise RoutingError("AdamW matrix LR differs")
    mlp_elements = sum(p.numel() for p in weights.values())
    if opt.meta["muon_params"] != (mlp_elements if hybrid else 0):
        raise RoutingError("reported Muon element count differs")
    if hybrid:
        muon = optimizers["muon"]
        mgroups = muon.param_groups
        if (not hasattr(muon, "zero_grad_skipped_total")
                or {id(p) for g in mgroups for p in g["params"]} != ids
                or sum(len(g["params"]) for g in mgroups) != len(ids)
                or any(g["base_lr"] != muon_lr or g["weight_decay"] != 0.0 or not g["skip_zero_grad"]
                       or g["momentum"] != 0.95 or not g["nesterov"] or g["ns_steps"] != 5 for g in mgroups)):
            raise RoutingError("Muon group differs from preregistered scope or defaults")
    return {"mlp_matrices": len(ids), "mlp_matrix_elements": mlp_elements,
            "muon_matrices": len(ids) if hybrid else 0, "muon_params": opt.meta["muon_params"],
            "marker_rows": len(marker_ids), "marker_optimizer": "adamw", "marker_lr": 0.01,
            "weight_decay": 0.0, "skip_zero_grad": hybrid}


def skipped_total(opt):
    muon = dict(opt.named).get("muon")
    return muon.zero_grad_skipped_total if muon is not None else 0


def guard_benchmark(native, device, shapes):
    """Compare native and tracked whole Muon steps under identical idle-expert history."""
    from statistics import median
    import time

    generator = torch.Generator(device=device).manual_seed(1802)
    values = [torch.randn(tuple(shape), device=device, generator=generator) * 0.02 for shape in shapes]
    grads = [torch.randn(v.shape, device=device, generator=generator) for v in values]
    zeros = [torch.zeros_like(v) for v in values]
    tracked = tracked_class(native)

    def timed(opt_class):
        params = [torch.nn.Parameter(v.clone()) for v in values]
        opt = opt_class(params, lr=0.002)
        for p, grad in zip(params, grads, strict=True):
            p.grad = grad
        opt.step()
        for i, p in enumerate(params):
            p.grad = None if i % 16 == 0 else zeros[i] if i % 4 == 0 else grads[i]
        durations = []
        for _ in range(3):
            if device == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            opt.step()
            if device == "cuda":
                torch.cuda.synchronize()
            durations.append(time.perf_counter() - t0)
        return params, opt, median(durations)

    old_weights, old, old_time = timed(native.Muon)
    new_weights, new, new_time = timed(tracked)
    for a, b in zip(old_weights, new_weights, strict=True):
        if not torch.equal(a, b) or not torch.equal(old.state[a]["buf"], new.state[b]["buf"]):
            raise RoutingError("tracked Muon differs from native updates or momentum")
    expected = 3 * sum(i % 16 != 0 and i % 4 == 0 for i in range(len(shapes)))
    if new.zero_grad_skipped_total != expected:
        raise RoutingError("tracked Muon skip count differs from exact fixture")
    from collections import Counter

    return {"native_seconds": old_time, "tracked_seconds": new_time, "matrices": len(shapes),
            "shapes": dict(Counter("x".join(map(str, shape)) for shape in shapes)),
            "storage": "float32", "timed_steps_per_path": 3, "matched_weights_and_momentum": True,
            "matched_zero_skips": expected}
