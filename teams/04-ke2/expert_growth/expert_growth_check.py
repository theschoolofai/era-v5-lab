"""T04 C16 CPU proof: prime a production optimizer, grow 96 -> 384 experts with the state carried, verify, bind Team 5's gate,
run 200 carried updates.

Sizes, step counts and the optimizer source are inputs (flags). The toy model (toy_moe.py) stands in for the production model,
whose code is not public; the optimizer IS the production code (pinned or a review checkout). The step-0 loss change and the
recovery trace are recorded, not gated: TSAI sets the proxy config, the evaluation pin and the tolerance. Prints
EXPERT_GROWTH_PASS or EXPERT_GROWTH_FAIL.

CPU-only by design: the model and batches are built on CPU; a GPU rerun at the proxy size needs a --device flag and
.to(device) on model and batches, which is out of this proof's scope.

  python -B teams/04-ke2/expert_growth/expert_growth_check.py --json teams/04-ke2/expert_growth/results/expert_growth_cpu.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import expand_experts as eg  # noqa: E402
import source  # noqa: E402
from toy_moe import ToyConfig, ToyMoE, loss_sum, make_batches, optimizer_config, train_step  # noqa: E402

TEAMS = HERE.parents[1]
PARITY = TEAMS / "05-architecture" / "harness" / "week2" / "growth_loss_parity.py"  # #1299's checker, on main
CLOSURE_DEFAULT = (
    TEAMS / "05-architecture" / "lab5" / "readiness_r2" / "expert_closure.py"
)  # Team 5's gate (#1396), when merged
GATED = ("source", "primed", "expansion", "team5_gate", "parent_unchanged", "continuation", "state_after_training")


@dataclass(frozen=True)
class CheckConfig:
    old: int = 96
    new: int = 384
    d_model: int = 16
    hidden: int = 8
    n_blocks: int = 2
    vocab: int = 64
    seq: int = 8
    batch: int = 4
    top_k: int = 2
    prime_steps: int = 30
    steps: int = 200
    train_batches: int = 256  # > steps, so the 200 carried updates stay under one epoch of the training set
    eval_batches: int = 2
    seed: int = 1234
    review: str | None = None
    closure: str | None = None  # path to Team 5's expert_closure.py; default: the lab location if present


def load_by_path(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _tensor_bytes(v: torch.Tensor) -> bytes:
    return v.detach().cpu().contiguous().numpy().tobytes()


def state_sha256(model: torch.nn.Module) -> str:
    h = hashlib.sha256()
    for k, v in sorted(model.state_dict().items()):
        h.update(k.encode())
        h.update(_tensor_bytes(v))
    return h.hexdigest()


def _hash_value(h, v) -> None:
    if isinstance(v, torch.Tensor):
        h.update(_tensor_bytes(v))
    elif isinstance(v, dict):  # ZeRO-1 `bufs`: {expert: tensor}
        for key in sorted(v, key=repr):
            h.update(repr(key).encode())
            _hash_value(h, v[key])
    else:
        h.update(repr(v).encode())


def optimizer_sha256(optimizers) -> str:
    """Hash of every optimizer state entry (not the hyperparameters): sorted by optimizer name, parameter index, state key."""
    h = hashlib.sha256()
    for name, opt in sorted(optimizers.named, key=lambda t: t[0]):
        h.update(name.encode())
        state = opt.state_dict()["state"]
        for idx in sorted(state):
            h.update(str(idx).encode())
            for key in sorted(state[idx]):
                h.update(key.encode())
                _hash_value(h, state[idx][key])
    return h.hexdigest()


def hardware_type() -> str:
    return f"cpu, {torch.get_num_threads()} threads"


def mean_eval_loss(model, batches) -> float:
    was = model.training
    model.eval()
    with torch.no_grad():
        total = sum(float(loss_sum(model, b)) for b in batches)
        tokens = sum(int((b["y"] != -100).sum()) for b in batches)
    model.train(was)
    return total / tokens


def expert_state_presence(model, optimizers, layers) -> dict:
    experts, _ = eg.carry_records(model, optimizers, layers)
    missing = [
        k
        for k, rec in experts.items()
        if "buf" not in rec["state"]
        or rec["state"]["buf"].shape != rec["weight"].shape
        or not torch.isfinite(rec["state"]["buf"]).all()
    ]
    return {
        "pass": not missing,
        "missing": [list(map(str, k)) for k in missing[:8]],
        "nonempty_experts": len(experts) - len(missing),
        "n": len(experts),
    }


def topk_within_one_parent(model, layers, batches, *, old: int, top_k: int) -> float:
    """Fraction of (token, MoE block) routing decisions whose top-k expert ids are all copies of one parent (congruent mod old).

    Forward hooks on each block's router gate (the module behind `<moe>.router.gate.weight`) read the router logits on the
    eval batches; no model code is touched.
    """
    counts = [0, 0]

    def hook(_mod, _inp, logits):
        ids = logits.detach().reshape(-1, logits.shape[-1]).topk(top_k, dim=-1).indices
        counts[0] += int((ids % old == ids[:, :1] % old).all(-1).sum())
        counts[1] += ids.shape[0]

    handles = [model.get_submodule(lay.router[: -len(".weight")]).register_forward_hook(hook) for lay in layers]
    was = model.training
    model.eval()
    try:
        with torch.no_grad():
            for b in batches:
                model(b["x"])
    finally:
        for hd in handles:
            hd.remove()
        model.train(was)
    return counts[0] / max(counts[1], 1)


def distinct_expert_matrices(model, layers) -> int:
    """Summed over blocks: how many distinct W_gate expert matrices exist (old * blocks if the copy symmetry never broke).

    W_gate only: W_up and W_down of an expert get gradient exactly when its W_gate does, so one stack tells the story."""
    params = dict(model.named_parameters())
    return sum(int(torch.unique(params[lay.experts["gate"]].detach().flatten(1), dim=0).shape[0]) for lay in layers)


def muon_buf_witness(model, optimizers, layers) -> tuple[dict[str, int], tuple[str, torch.Tensor] | None]:
    """data_ptr of every grown expert stack's Muon `buf` plus a clone of the first one: the buffers must stay in place
    (the CUDA-graph capture needs fixed addresses) while their values move with training."""
    muon = dict(optimizers.named)["muon"]
    params = dict(model.named_parameters())
    addresses, sample = {}, None
    for lay in layers:
        for role in eg.ROLES:
            k = lay.experts[role]
            buf = muon.state.get(params[k], {}).get("buf")
            if isinstance(buf, torch.Tensor):
                addresses[k] = buf.data_ptr()
                if sample is None:
                    sample = (k, buf.detach().clone())
    return addresses, sample


def run(cfg: CheckConfig) -> dict:
    config = asdict(cfg)
    config["review"] = Path(cfg.review).name if cfg.review else None  # basenames only: no absolute path in the record
    config["closure"] = Path(cfg.closure).name if cfg.closure else None
    report: dict = {"config": config, "torch": torch.__version__, "hardware_type": hardware_type()}
    root, kind = source.resolve_source(cfg.review)
    info = source.source_info(root, kind)
    groups_mod, optim_mod = source.load_optim(root)
    report["source"] = {"pass": True, **info}

    torch.manual_seed(cfg.seed)
    tcfg = ToyConfig(
        vocab=cfg.vocab,
        d_model=cfg.d_model,
        hidden=cfg.hidden,
        n_blocks=cfg.n_blocks,
        n_experts=cfg.old,
        top_k=cfg.top_k,
        seq=cfg.seq,
        batch=cfg.batch,
    )
    parent = ToyMoE(tcfg)
    opt_cfg = optimizer_config()
    parent_opt = optim_mod.build_optimizers(groups_mod.build_groups(parent), opt_cfg)
    train = make_batches(tcfg, cfg.train_batches, cfg.seed + 1)
    evals = make_batches(tcfg, cfg.eval_batches, cfg.seed + 2)
    t0 = time.perf_counter()
    for i in range(cfg.prime_steps):
        train_step(parent, parent_opt, train[i % len(train)])
    muon = dict(parent_opt.named)["muon"]
    unprimed = [n for n, p in parent.named_parameters() if p.ndim == 3 and "buf" not in muon.state.get(p, {})]
    report["primed"] = {
        "pass": cfg.prime_steps > 0 and not unprimed,
        "steps": cfg.prime_steps,
        "unprimed_stacks": unprimed,
        "seconds": round(time.perf_counter() - t0, 3),
    }
    if not report["primed"]["pass"]:
        report["overall"] = {"pass": False, "failed": ["primed"]}
        return report
    parent_model_sha, parent_optim_sha = state_sha256(parent), optimizer_sha256(parent_opt)

    t0 = time.perf_counter()
    grown = eg.grow(
        parent,
        parent_opt,
        lambda n: ToyMoE(replace(tcfg, n_experts=n)),
        opt_cfg,
        new=cfg.new,
        groups_mod=groups_mod,
        optim_mod=optim_mod,
    )
    report["expansion"] = {
        **grown.report,
        "seconds": round(time.perf_counter() - t0, 3),
        "layers": [{"prefix": lay.prefix, "extra": list(lay.extra)} for lay in grown.plan.layers],
        "parent_rule": "child c copies parent c % old; experts 0..old-1 stay themselves",
    }
    layers = grown.plan.layers
    buf_addresses, buf_sample = muon_buf_witness(grown.model, grown.optimizers, layers)

    closure_path = Path(cfg.closure) if cfg.closure else CLOSURE_DEFAULT
    if closure_path.exists():
        src_e, src_r = eg.carry_records(parent, parent_opt, layers)
        dst_e, dst_r = eg.carry_records(grown.model, grown.optimizers, layers)
        maps = {lay.prefix: list(grown.plan.parent) for lay in layers}
        try:
            closure = load_by_path("expert_closure", closure_path)
            res = closure.verify_expert_carry(
                src_e, dst_e, src_r, dst_r, maps, source_count=cfg.old, target_count=cfg.new
            )
            report["team5_gate"] = {
                "pass": bool(res.get("interface_contract_verified")),
                "file": closure_path.name,
                **{k: v for k, v in res.items() if k != "scope"},
            }
        except ImportError as exc:
            report["team5_gate"] = {
                "pass": False,
                "file": closure_path.name,
                "error": f"could not import the gate ({exc.__class__.__name__}: {exc.msg}); Team 5's expert_closure.py "
                "imports its siblings relative to its own location; it must sit inside its Team 5 tree "
                "(teams/05-architecture/lab5/readiness_r2/)",
            }
        except ValueError as exc:
            report["team5_gate"] = {"pass": False, "file": closure_path.name, "error": str(exc)}
    elif cfg.closure:
        report["team5_gate"] = {
            "pass": False,
            "file": closure_path.name,
            "error": "the --closure path does not exist (the gate was asked for and could not run)",
        }
    else:
        report["team5_gate"] = {
            "pass": None,
            "info": "not run: Team 5's expert_closure.py (#1396) is not in this checkout; pass --closure PATH",
        }

    if not PARITY.exists():
        raise FileNotFoundError(
            "teams/05-architecture/harness/week2/growth_loss_parity.py (#1299) is needed; run from a full lab checkout"
        )
    parity = load_by_path("growth_loss_parity", PARITY)
    step0 = parity.measure_step0_parity(parent, grown.model, evals, loss_sum, atol=0.0, rtol=0.0)
    growth_factor = cfg.new // cfg.old
    if growth_factor >= cfg.top_k:
        structure = (
            f"growth factor {growth_factor} >= top_k {cfg.top_k}, so every token's top-{cfg.top_k} are copies of one "
            "parent: the grown model routes top-1 on the parent's best expert at step 0 and the loss change is "
            "structural to exact copies"
        )
    else:
        structure = (
            f"growth factor {growth_factor} < top_k {cfg.top_k}, so a token's top-{cfg.top_k} can mix a parent's "
            "copies with other parents; the step-0 change comes from ties between identical router rows"
        )
    report["step0"] = {
        "info": f"recorded, not gated. {structure} (no perturbation applied, per #1396). Tolerance is TSAI's",
        "growth_factor": growth_factor,
        "top_k": cfg.top_k,
        "parent_loss": step0["parent_loss"],
        "grown_loss": step0["grown_loss"],
        "change": step0["grown_loss"] - step0["parent_loss"],
        "relative_change": step0["relative_difference"],
        "scored_tokens": step0["scored_tokens"],
    }
    within_step0 = topk_within_one_parent(grown.model, layers, evals, old=cfg.old, top_k=cfg.top_k)
    distinct_step0 = distinct_expert_matrices(grown.model, layers)

    t0 = time.perf_counter()
    observations = [(0, mean_eval_loss(grown.model, evals))]
    for step in range(1, cfg.steps + 1):
        train_step(grown.model, grown.optimizers, train[(step - 1) % len(train)])
        observations.append((step, mean_eval_loss(grown.model, evals)))
    elapsed = time.perf_counter() - t0

    adam = dict(grown.optimizers.named)["adamw"]
    grown_params = dict(grown.model.named_parameters())
    router_state = {lay.router: adam.state.get(grown_params[lay.router], {}) for lay in layers}
    routers_without_state = sorted(k for k, st in router_state.items() if "step" not in st)
    router_steps = sorted({int(st["step"]) for st in router_state.values() if "step" in st})
    counter_ok = not routers_without_state and router_steps == [cfg.prime_steps + cfg.steps]
    addresses_after, _ = muon_buf_witness(grown.model, grown.optimizers, layers)
    addresses_stable = bool(buf_addresses) and addresses_after == buf_addresses
    values_changed = buf_sample is not None and not torch.equal(
        buf_sample[1], dict(grown.optimizers.named)["muon"].state[grown_params[buf_sample[0]]]["buf"]
    )
    report["continuation"] = {
        "pass": cfg.steps > 0 and counter_ok and addresses_stable and values_changed,
        "completed_updates": cfg.steps,
        "router_adamw_step_counter": router_steps,
        "expected_counter": cfg.prime_steps + cfg.steps,
        "routers_without_state": routers_without_state,
        "muon_buf_addresses_stable": addresses_stable,
        "muon_buf_stacks_witnessed": len(buf_addresses),
        "muon_buf_values_changed": values_changed,
        "muon_buf_sampled": buf_sample[0] if buf_sample else None,
        "seconds": round(elapsed, 3),
        "ms_per_update": round(1000 * elapsed / max(cfg.steps, 1), 2),
    }
    model_unchanged = state_sha256(parent) == parent_model_sha
    optimizer_unchanged = optimizer_sha256(parent_opt) == parent_optim_sha
    report["parent_unchanged"] = {
        "pass": model_unchanged and optimizer_unchanged,
        "model_unchanged": model_unchanged,
        "optimizer_unchanged": optimizer_unchanged,
    }
    report["state_after_training"] = expert_state_presence(grown.model, grown.optimizers, layers)
    report["routing"] = {
        "info": "diagnostics on the eval batches via router hooks; recorded, not gated. distinct_expert_matrices_* count "
        "distinct W_gate expert matrices per block, summed over blocks (W_up and W_down move with their W_gate)",
        "fraction_topk_within_one_parent": {
            "step0": within_step0,
            "after_training": topk_within_one_parent(grown.model, layers, evals, old=cfg.old, top_k=cfg.top_k),
        },
        "distinct_expert_matrices_at_step0": distinct_step0,
        "distinct_expert_matrices_after_training": distinct_expert_matrices(grown.model, layers),
        "expected_if_symmetry_held": cfg.old * len(layers),
        "max_distinct": cfg.new * len(layers),
    }

    parent_loss = step0["parent_loss"]
    rec = parity.check_recovery(parent_loss, observations, max_steps=min(cfg.steps, 200) or 1, atol=0.0, rtol=0.0)
    min_step, min_loss = min(observations, key=lambda t: t[1])
    above = [s for s, loss in observations[1:] if loss > parent_loss]
    report["recovery"] = {
        "info": "zero-slack reference (#1299 check_recovery). A return at step 0 follows from the step-0 change, not from "
        "training; the accepted tolerance and criterion are TSAI's",
        "recovered_at_step": rec["recovered_at_step"],
        "min_loss": min_loss,
        "min_step": min_step,
        "steps_above_parent": len(above),
        "first_above_parent_step": above[0] if above else None,
        "loss_at_end": observations[-1][1],
        "end_change": observations[-1][1] - parent_loss,
        "observations": [[s, round(loss, 6)] for s, loss in observations],
    }

    failed = [k for k in GATED if report[k]["pass"] is False]
    report["overall"] = {"pass": not failed, "failed": failed}
    return report


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for f in (
        "old",
        "new",
        "d_model",
        "hidden",
        "n_blocks",
        "vocab",
        "seq",
        "batch",
        "top_k",
        "prime_steps",
        "steps",
        "train_batches",
        "eval_batches",
        "seed",
    ):
        ap.add_argument("--" + f.replace("_", "-"), type=int, default=getattr(CheckConfig, f))
    ap.add_argument("--review", help=f"Team 5 review checkout (default: ${source.ENV_VAR} or the pinned copy)")
    ap.add_argument(
        "--closure",
        help="path to Team 5's expert_closure.py (#1396); default: its lab location if present. The file imports its "
        "siblings relative to its own location, so it must sit inside its Team 5 tree "
        "(teams/05-architecture/lab5/readiness_r2/)",
    )
    ap.add_argument("--json", type=Path, help="write the report here")
    a = ap.parse_args(argv)
    cfg = CheckConfig(
        **{f: getattr(a, f) for f in CheckConfig.__dataclass_fields__ if f not in ("review", "closure")},
        review=a.review,
        closure=a.closure,
    )
    report = run(cfg)
    for k in GATED:
        if k not in report:
            print(f"SKIP {k}: not run")
            continue
        r = report[k]
        tag = "PASS" if r.get("pass") else ("INFO" if r.get("pass") is None else "FAIL")
        shown = ("info", "error", "failed", "n", "seconds", "matches_pin", "completed_updates", "nonempty_experts")
        extra = {kk: vv for kk, vv in r.items() if kk in shown}
        print(f"{tag:4s} {k}: {extra}")
    if "step0" in report:
        s0, rc, rt = report["step0"], report["recovery"], report["routing"]
        print(
            f"INFO step0: parent {s0['parent_loss']:.6f} grown {s0['grown_loss']:.6f} "
            f"change {s0['change']:+.6f} (recorded, not gated; see step0.info)"
        )
        print(
            f"INFO recovery: zero-slack return at step {rc['recovered_at_step']}; min {rc['min_loss']:.6f} at step "
            f"{rc['min_step']}; {rc['steps_above_parent']}/{report['continuation']['completed_updates']} updates above "
            f"the parent loss; loss at end {rc['loss_at_end']:.6f} (change {rc['end_change']:+.6f})"
        )
        w = rt["fraction_topk_within_one_parent"]
        print(
            f"INFO routing: top-k within one parent {w['step0']:.3f} at step 0 -> {w['after_training']:.3f} after "
            f"training; distinct W_gate matrices {rt['distinct_expert_matrices_after_training']} "
            f"(expected {rt['expected_if_symmetry_held']} if the copy symmetry held, max {rt['max_distinct']})"
        )
        print(
            f"INFO hardware: {report['hardware_type']}; "
            f"{report['continuation']['ms_per_update']} ms per carried update at the toy size"
        )
    if a.json:
        a.json.parent.mkdir(parents=True, exist_ok=True)
        a.json.write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(
        "EXPERT_GROWTH_PASS" if report["overall"]["pass"] else "EXPERT_GROWTH_FAIL " + str(report["overall"]["failed"])
    )
    return 0 if report["overall"]["pass"] else 1


if __name__ == "__main__":
    sys.exit(main())
