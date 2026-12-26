"""Study 54 Phase A on the same native inputs and trainer as Study 53."""
from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import sys
import time
from types import SimpleNamespace

import torch

from bf16_sr_muon import BF16SRMuon, MODES, prepare_muon_weights
from verify_s54 import ARMS, CHECKPOINT_SHA256, ORACLE_GATE, gate_oracle, sha256, verify_arm

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from study_s53 import (
    ALL_TARGET_BLOCKS, ANCHOR_POOL_N, ANCHOR_SEQ_LEN, CFA_RAND_SEED,
    Plan53, _make_arm53_class, arm_args_39, build_multidepth_cfa_cache,
    build_random_anchor_ids, cluster_dev_prompts, load_harness_s36,
)

SOFT_STOP_SECONDS = 2400
PINNED_REPO = "724dbd8d862091c0874e9c4d68a8a149b83fe85c"
SAVE_STEPS = (61, 122, 183, 243)
ANCHOR_FIELDS = ("anchor_wall_seconds", "anchor_loss_sum", "anchor_steps", "chat_gn_sum", "anchor_gn_sum")


@dataclass(frozen=True)
class Plan54(Plan53):
    rounding_mode: str = "fp32_master"

    def config(self):
        return {**super().config(), "rounding_mode": self.rounding_mode}


def plan_for(name):
    seed, lr, mode = ARMS[name]
    return Plan54(
        name, seed, muon_lr=lr, shared_lr=lr / 10, anchor_mode="hidden", anchor_lambda=10.0,
        compass_start_step=61, target_blocks=(5, 7), rounding_mode=mode, checkpoints=(243,),
    )


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


class Journal:
    def __init__(self, out, hardware, signature, input_hashes):
        self.root, self.hardware, self.signature = out, hardware, signature
        self.arm_dir = self.root / "arms"
        self.arm_dir.mkdir(parents=True, exist_ok=True)
        self.state = {"arms": {}}
        self.metadata = {"study": 54, "hardware": hardware, "signature": signature,
                         "input_sha256": input_hashes, "pinned_repo": PINNED_REPO,
                         "oracle_gate": ORACLE_GATE,
                         "marker_rows": 9, "marker_optimizer": "pinned elementwise control",
                         "displacement_reference": "native checkpoint before any storage conversion",
                         "eval_steps": [243], "trainer_save_steps": list(SAVE_STEPS)}

    def commit(self):
        pass  # The native trainer atomically renames its local resume file.

    def hydrate(self):
        for path in self.arm_dir.iterdir():
            if path.stem not in ARMS or path.suffix != ".json" or path.is_symlink():
                raise ValueError("unexpected arm checkpoint")
            report = json.loads(path.read_text())
            if report["status"] == "COMPLETE":
                verify_arm(path.stem, report, self.signature, self.hardware)
                self.state["arms"][path.stem] = report
            else:
                raise RuntimeError(f"Existing terminal arm failure {path.stem}")

    def save(self, **fields):
        self.metadata.update(fields)
        self.metadata["completed_arms"] = [name for name in ARMS if name in self.state["arms"]]
        write_json(self.root / "run.json", self.metadata)
        files = [self.root / "run.json", *sorted(self.arm_dir.glob("*.json"))]
        pending = self.root / ".manifest.tmp"
        pending.write_text("".join(f"{sha256(p)}  {p.relative_to(self.root).as_posix()}\n" for p in files))
        pending.replace(self.root / "SHA256SUMS.txt")

    def update_arm(self, name, report, **fields):
        # The complete aggregate goes in out/. Study 53's resumable binary state
        # and partial evaluation checkpoint belong to the private work directory.
        if report["status"] == "RUNNING":
            return
        report.update(name=name, hardware=self.hardware, signature=self.signature)
        seed, lr, mode = ARMS[name]
        report.update(seed=seed, muon_lr=lr, rounding_mode=mode)
        if report["status"] == "COMPLETE":
            verify_arm(name, report, self.signature, self.hardware)
            self.state["arms"][name] = report
        write_json(self.arm_dir / f"{name}.json", report)
        self.save(**fields)


class Displacement:
    """Immutable CPU evaluation reference, allocated only for final weight distance."""
    def __init__(self, weights):
        groups = {}
        for name, p in weights.items():
            groups.setdefault(tuple(p.shape), []).append(name)
        self.references = [(names, torch.stack([weights[n].detach() for n in names]).cpu())
                           for names in groups.values()]

    @torch.no_grad()
    def measure(self, weights):
        terms = []
        for names, reference in self.references:
            # Work in bounded chunks instead of materializing an FP32 shadow of the model.
            for offset in range(0, len(names), 16):
                selected = names[offset:offset + 16]
                delta = torch.stack([weights[n] for n in selected]).double()
                delta.sub_(reference[offset:offset + len(selected)].to(delta.device))
                terms.append(delta.square_().sum())
        return {"weight_fro": torch.stack(terms).sum().sqrt().item()}


def metric_aliases(row, peak):
    slices = row["delta_bpb_by_slice"]
    row.update(peak_vram_mb=peak / (1024 ** 2), delta_w_fro=row["weight_fro"],
               slices_gt_005=row["slices_over_0.05"], code=slices["code"], te=slices["te"])


def closure45(s16, sft, bundle, rows, clusters):
    representatives = [rows[indices[0]] for indices in clusters["clusters"].values()]
    prompts = s16.ids_for_probe(representatives, len(representatives))
    with torch.no_grad():
        gens = s16.greedy_many(bundle, prompts, s16.CONFIG["max_new"])
    records = [sft.judge(bundle, p, g) for p, g in zip(prompts, gens, strict=True)]
    return {"cl45": sum(r["closed_im_end"] for r in records),
            "rep45": sum(r["rep_loop"] for r in records) / len(records),
            "distinct_prompt_clusters": len(records)}


def make_arm_class():
    import hybrid_optim as native
    import study_s26 as s26
    Arm53 = _make_arm53_class()

    class Arm54(Arm53):
        def enable_mlp(self, lm, dtmask):
            self.weights = s26.partition(s26.target_weights(lm, dtmask))[self.plan.scope]
            s26.set_scope(lm, self.weights)
            prepare_muon_weights(lm, list(self.weights.values()), self.plan.rounding_mode)
            return {"method": "mlp", "targets": len(self.weights)}

        def bind(self, *args):
            s26.Arm.bind(self, *args)
            muon = dict(self.opt.named)["muon"]
            self._compass_opt = BF16SRMuon.attach(
                muon, native, param_names={id(p): n for n, p in self.weights.items()},
                rounding_mode=self.plan.rounding_mode,
                arm_seed=f"{self.plan.name}:{self.plan.seed}",
                compass_start_step=self.plan.compass_start_step,
            )

        def before_clip(self, step, lm, opt):
            super().before_clip(step, lm, opt)
            self.check_loss(self.anchor_loss_sum, step, "hidden_cfa_loss")
            self._compass_opt.training_metrics = {key: getattr(self, key) for key in ANCHOR_FIELDS}

        def restore_counter(self, total):
            super().restore_counter(total)
            for name, value in self._compass_opt.training_metrics.items():
                setattr(self, name, value)

        def due(self, step):
            return step in SAVE_STEPS or step == self.plan.steps

        def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
            if step != self.plan.steps or self.checkpoints:
                return
            peak = self._compass_opt.training_peak_bytes()
            # Collect the device events before evaluating additional forward paths.
            telemetry = self._compass_opt.telemetry()
            super().evaluate(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds)
            row = self.checkpoints[-1]
            row.update(telemetry)
            row["anchor_steps"] = self.anchor_steps
            metric_aliases(row, peak)
            write_json(self.partial, self.checkpoints)

    return Arm54


def _run_native(mount, repo, base_source, max_seconds, preflight):
    import modal_s12 as s12
    import modal_s16 as s16
    import study_s18 as s18
    import study_s26 as s26
    import study_s29 as s29

    started = time.monotonic()
    deadline = started + max_seconds
    device = "cpu" if preflight else "cuda"
    if not preflight and not torch.cuda.is_bf16_supported(including_emulation=False):
        raise RuntimeError("Native BF16 GPU required")
    torch.set_float32_matmul_precision("highest")
    work = mount / ("_cpu" if preflight else "_work")
    work.mkdir(parents=True, exist_ok=True)
    s16.REPO = repo
    checkpoint_hash = sha256(mount / "t5_out" / "checkpoint.pt")
    if checkpoint_hash != CHECKPOINT_SHA256:
        raise ValueError("Model-only checkpoint digest differs")
    # The inherited probe generator refuses to overwrite its outputs on resume.
    for filename in ("probe.json", "adapter.yaml"):
        (work / "work" / filename).unlink(missing_ok=True)
    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = load_harness_s36(repo)
    counts = s18.audit_staged(sft, staged)
    input_hashes = {name: sha256(path) for name, path in {
        "train": staged / "a4_train.jsonl", "dev": staged / "dev.jsonl",
        "heldout": inp / "heldout/heldout_v1.jsonl",
        "heldout_sources": inp / "heldout/heldout_v1_sources.jsonl",
        "forgetting": repo / "teams/10-post-training/sft/tests/forgetting.py",
        "decoder": repo / "teams/10-post-training/rl-loop/g5_decode.py",
    }.items()}
    input_hashes["checkpoint"] = checkpoint_hash
    if not preflight:
        torch.cuda.reset_peak_memory_stats()
    bundle, weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    # The immutable Study 20 aggregate must be imported into an empty journal
    # before any Study 54 arm checkpoints are hydrated.
    verified_base = work / "verified_base"
    verified_base.mkdir(exist_ok=True)
    state = {"arms": {}}
    s26.import_base(base_source, SimpleNamespace(root=verified_base, state=state, save=state.update), checks)
    lm = bundle.model
    scoped_frozen = {"all": checks["frozen_sha256"]}
    eval_rows = [json.loads(line) for line in (staged / "dev.jsonl").read_text().splitlines() if line]
    clusters = cluster_dev_prompts(eval_rows)
    if clusters["n_unique_prompts"] != 45:
        raise ValueError("Study 53 closure prompt coverage differs")
    prompts = s16.ids_for_probe([eval_rows[idxs[0]] for idxs in clusters["clusters"].values()], 45)
    input_hashes["closure_prompts"] = hashlib.sha256(json.dumps(prompts).encode()).hexdigest()
    prereg_path = HERE / "PREREG_STUDY54.md"
    signature = hashlib.sha256("".join((
        sha256(HERE / "study_s54.py"), sha256(HERE / "bf16_sr_muon.py"),
        sha256(HERE / "verify_s54.py"), sha256(prereg_path) if prereg_path.is_file() else "",
        sha256(HERE / "depth_cfa_s53.py"),
        json.dumps(input_hashes, sort_keys=True),
    )).encode()).hexdigest()

    if preflight:
        journal = SimpleNamespace(state=state, commit=lambda: None, update_arm=lambda *args, **kwargs: None)
    else:
        journal = Journal(mount / "out", "one cloud GPU", signature, input_hashes)
        journal.hydrate()
        journal.save(status="RUNNING", stage="base")
    journal.state.update(base_heldout=state["base_heldout"], scoped_frozen_sha256=scoped_frozen)
    if not preflight and "Base_DR2" not in journal.state["arms"]:
        base = state["arms"]["Base"]
        row = base["checkpoints"][-1]
        row.update(closure45(s16, sft, bundle, eval_rows, clusters))
        metric_aliases(row, torch.cuda.max_memory_allocated())
        after = s26.verify_step_zero(lm, marker, marker_ids, s12.INPUT_ARCHIVE_SHA256)
        for field, digest in (("frozen_sha256", checks["frozen_sha256"]),
                              ("router_checksum", checks["router_checksum"]),
                              ("router_bias_checksum", checks["router_bias_checksum"])):
            base[field] = {"before": digest, "after": after[field], "pass": digest == after[field]}
        base["optimizer_steps"] = 0
        journal.update_arm("Base_DR2", base)

    vocab = int(bundle.spec.get("vocab_size", bundle.artifacts.tokenizer.get_vocab_size()))
    n_rows, seq_len = (4, 16) if preflight else (ANCHOR_POOL_N, ANCHOR_SEQ_LEN)
    anchor_ids = build_random_anchor_ids(vocab, forbidden_ids=set(marker_ids),
                                         n_rows=n_rows, seq_len=seq_len, seed=CFA_RAND_SEED)
    cache = build_multidepth_cfa_cache(
        lm, anchor_ids, ALL_TARGET_BLOCKS, device=device, batch_size=min(8, n_rows),
        use_bf16=not preflight, apply_final_norm_on_last=True, use_varentropy=True,
    )
    geometry = None if preflight else Displacement(weights)
    del lm, weights, marker, bundle
    if not preflight:
        torch.cuda.empty_cache()
        journal.save(staged_rows=counts, cfa_multidepth_stats=cache["stats"])
    Arm54 = make_arm_class()

    if preflight:
        native_preflight(Arm54, sft, inp, adapter, staged, work, journal, deadline, cache)
        return None

    def run_one(name):
        if name in journal.state["arms"]:
            return journal.state["arms"][name]
        if deadline - time.monotonic() < 90:
            raise s26.StopStudy("WALL_DEADLINE")
        plan = plan_for(name)
        resume = work / "resume" / name
        resume.mkdir(parents=True, exist_ok=True)
        journal.save(stage=name)
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        t0 = time.monotonic()
        arm = Arm54(plan, sft, inp, geometry, journal, device, resume, deadline,
                    checkpoints=plan.checkpoints, cfa_cache=cache, dev_clusters=clusters)
        print(f"[S54] BEGIN {name}", flush=True)
        try:
            report = s26.run_arm(arm, sft.parse_args(arm_args_39(
                plan, adapter, staged / "a4_train.jsonl", staged / "dev.jsonl", resume, device,
            )))
        finally:
            del sft.study
        report.update(arm_wall_seconds=time.monotonic() - t0)
        journal.update_arm(name, report)
        if report["status"] == "NONFINITE":
            raise RuntimeError(f"NONFINITE {name} step={report['nonfinite_step']}")
        shutil.rmtree(resume)
        row = report["checkpoints"][-1]
        print(f"[S54] DONE {name} nll={row['eval_nll']:.6f} max_slice={row['max_slice']:.6f}", flush=True)
        return report

    try:
        for name in tuple(ARMS)[1:]:
            result = run_one(name)
            if name == "SFT_FP32Master_4e3":
                row = result["checkpoints"][-1]
                if not gate_oracle(row):
                    journal.save(status="ERROR", stop_reason="ORACLE_OUTSIDE_TOLERANCE")
                    raise RuntimeError(f"ORACLE_OUTSIDE_TOLERANCE nll={row['eval_nll']} max_slice={row['max_slice']}")
    except s26.StopStudy as exc:
        journal.save(status="STOPPED", stop_reason=str(exc), session_wall_seconds=time.monotonic() - started)
    except BaseException:
        if journal.metadata["status"] != "ERROR":
            journal.save(status="ERROR", stop_reason="ARM_FAILED", session_wall_seconds=time.monotonic() - started)
        raise
    else:
        journal.save(status="DONE", stage="complete", stop_reason=None, session_wall_seconds=time.monotonic() - started)
    return journal.metadata


def native_preflight(Arm54, sft, inp, adapter, staged, work, journal, deadline, cache):
    from dataclasses import replace
    import modal_s16 as s16
    import study_s26 as s26

    chat = work / "tiny_train.jsonl"
    dev = work / "tiny_dev.jsonl"
    for source, dest in ((staged / "a4_train.jsonl", chat), (staged / "dev.jsonl", dev)):
        rows = []
        with source.open() as f:
            for line in f:
                row = json.loads(line)
                first_target = next((i for i, mask in enumerate(row["loss_mask"]) if i and mask), None)
                if first_target is not None:
                    start = max(0, first_target - 16)
                    stop = min(len(row["input_ids"]), first_target + 8)
                    row["input_ids"] = row["input_ids"][start:stop]
                    row["loss_mask"] = row["loss_mask"][start:stop]
                    row["n_tokens"] = stop - start
                    row["n_trained"] = sum(row["loss_mask"])
                    row["prompt_len"] = first_target - start
                    rows.append(row)
                if len(rows) == 4:
                    break
        if len(rows) != 4:
            raise ValueError("missing short smoke rows")
        dest.write_text("".join(json.dumps(row) + "\n" for row in rows))

    class PreflightArm(Arm54):
        def evaluate(self, step, bundle, wrapper, rows, micro_tokens, opt, train_seconds):
            if self.checkpoints:
                return
            bundle.model.eval()
            prompts = s16.ids_for_probe(rows, 1)
            gens = s16.greedy_many(bundle, prompts, 2)
            assert len(gens) == 1
            bundle.model.train()
            self.checkpoints.append({"step": step, "train_seconds": train_seconds})

    for name in ("LowLR_FP32Master_2e4", "LowLR_BF16_RTN_2e4", "LowLR_BF16_SR_2e4"):
        plan = replace(plan_for(name), steps=2, checkpoints=(2,), ns_steps=1, compass_start_step=1)
        resume = work / ("preflight_" + name)
        if resume.exists():
            shutil.rmtree(resume)
        arm = PreflightArm(plan, sft, inp, None, journal, "cpu", resume, deadline,
                           checkpoints=(2,), cfa_cache=cache, anchor_batch=2, anchor_micro=1)
        args = arm_args_39(plan, adapter, chat, dev, resume, "cpu")
        args[args.index("--batch") + 1] = "2"
        report = s26.run_arm(arm, sft.parse_args(args))
        telemetry = arm._compass_opt.telemetry()
        dtype = str(MODES[plan.rounding_mode])
        assert report["status"] == "COMPLETE" and report["router_checksum"]["pass"]
        assert all(telemetry[k] == dtype for k in ("param_dtype", "grad_dtype", "buf_dtype"))
        assert arm.anchor_steps == 2 and all(r["intended_update_fro"] > 0 for r in telemetry["diagnostic_steps"])
        print(f"[S54] NATIVE_CPU {name} dtype={dtype} router=pass", flush=True)
        del sft.study, arm
        shutil.rmtree(resume)
    print("STUDY54_NATIVE_CPU_PASS", flush=True)


def smoke(repo):
    sys.path.insert(0, str(repo / "teams/10-post-training/capstone"))
    import hybrid_optim as native

    torch.set_num_threads(1)
    rng = torch.Generator().manual_seed(54)
    initial = torch.ones(192, 192) + torch.rand((192, 192), generator=rng)
    grads = [torch.randn(initial.shape, generator=rng) for _ in range(2)]
    scores = {}
    for mode in MODES:
        model = torch.nn.Module()
        model.expert = torch.nn.Linear(192, 192, bias=False)
        model.router = torch.nn.Linear(192, 2, bias=False).requires_grad_(False)
        weight = model.expert.weight
        weight.data.copy_(initial)
        def router_sha():
            return hashlib.sha256(model.router.weight.detach().numpy().tobytes()).hexdigest()
        before = router_sha()
        prepare_muon_weights(model, [weight], mode)
        optimizer = BF16SRMuon.build(native, [weight], lr=2e-4, weight_decay=0.1,
                                      rounding_mode=mode, arm_seed=1234, compass_start_step=1)
        for grad in grads:
            weight.grad = grad.to(weight.dtype)
            optimizer.step()
        rows = optimizer.diagnostics()
        assert len(rows) == 2 and all(r["intended_update_fro"] > 0 for r in rows)
        assert weight.dtype == optimizer.state[weight]["buf"].dtype == MODES[mode]
        assert router_sha() == before
        scores[mode] = optimizer.telemetry()["mean_delta_survival_ratio"]
    assert 0.90 <= scores["bf16_sr"] <= 1.10 and scores["bf16_sr"] > scores["bf16_rtn"], scores
    print("STUDY54_SMOKE_PASS", json.dumps(scores, sort_keys=True))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mount", type=Path)
    parser.add_argument("--repo", type=Path, default=HERE.parents[3])
    parser.add_argument("--base-source", type=Path)
    parser.add_argument("--max-seconds", type=int, default=SOFT_STOP_SECONDS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--native-preflight", action="store_true")
    args = parser.parse_args()
    if args.smoke:
        smoke(args.repo)
    else:
        if not args.mount or not args.base_source:
            parser.error("--mount and --base-source are required for native runs")
        if not os.environ.get("PYTHONDONTWRITEBYTECODE"):
            parser.error("set PYTHONDONTWRITEBYTECODE=1")
        result = _run_native(args.mount.resolve(), args.repo.resolve(), args.base_source.resolve(),
                             args.max_seconds, args.native_preflight)
        if result:
            print(f"STUDY54_EXIT {result['status']}", flush=True)


if __name__ == "__main__":
    main()
