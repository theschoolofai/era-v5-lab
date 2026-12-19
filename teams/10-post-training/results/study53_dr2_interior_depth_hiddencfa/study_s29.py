"""Study 29: Zero-Memory Base Self-Replay (KL(p_base || p_theta)) on real dryrun2-1234 (one cloud GPU)."""
from __future__ import annotations

import argparse
from copy import copy
from dataclasses import asdict, dataclass
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

import torch

if importlib.util.find_spec("modal") is None:
    class _ModalStub:
        def __getattr__(self, _):
            return _ModalStub()

        def __call__(self, *args, **kwargs):
            return _ModalStub()

    sys.modules["modal"] = _ModalStub()

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study26_muonh_polar_express_dr2",
    STUDIES / "study18_muon_vs_adamw_fullft_mlp_dr2",
    STUDIES / "study16_sst_vs_dt_dr2",
    STUDIES / "study12_dr2_pareto",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from self_replay_s29 import (  # noqa: E402
    build_mixed_train_file,
    generate_base_self_replay,
    generate_random_token_control,
    write_jsonl,
)

BATCH = 16
SEQ_LEN = 512
REPLAY_SEED = 29000
RAND_SEED = 29999
SOFT_STOP_SECONDS = 5400  # 90 min (~7.2 cloud compute units max, under 12-unit cap)
EXPECTED_MODEL_STATE_SHA256 = "39dfcf3b4c583abc5337eb47e152fcd2077beaee71d6db4a7bd39c965301b720"


def _model_state_sha256(state_dict: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(state_dict):
        t = state_dict[k].detach().cpu().contiguous()
        h.update(f"{k}|{tuple(t.shape)}|{t.dtype}|".encode())
        h.update(t.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def stage_compact_inputs(work: Path, mount: Path, repo: Path, device: str):
    """Stage pre-verified SFT/heldout inputs + bit-exact model_only checkpoint (skipping 1.3 GB unused archive/optim)."""
    import modal_s12 as s12
    import modal_s16 as s16

    inp = work / "inputs"
    swork = work / "work"
    inp.mkdir(parents=True, exist_ok=True)
    swork.mkdir(parents=True, exist_ok=True)
    compact_tar = mount / "inputs" / "s29_staged_inputs.tar.gz"
    if not compact_tar.is_file():
        return s16.stage_inputs(work, mount, repo, device)

    with tarfile.open(compact_tar, "r:gz") as tf:
        tf.extractall(inp, filter="data")
    staged = inp / "sft_inputs"
    for name, expected in s16.TRAIN_PINS.items():
        if s12.sha256(staged / name) != expected:
            raise ValueError(f"Study 14 pin mismatch: {name}")

    # Verify model weights bit-identically against full dryrun2-1234 checkpoint.pt (03378a4e...)
    ckpt_src = mount / "t5_out"
    ckpt_file = ckpt_src / "checkpoint.pt"
    ckpt_obj = torch.load(ckpt_file, map_location="cpu", weights_only=False)
    got_model_sha = _model_state_sha256(ckpt_obj["model"])
    if got_model_sha != EXPECTED_MODEL_STATE_SHA256:
        raise ValueError(f"model_state_sha256 mismatch: {got_model_sha} != {EXPECTED_MODEL_STATE_SHA256}")
    if s12.read_json(ckpt_src / "summary.json")["steps"] != 1221:
        raise ValueError("wrong checkpoint step")

    # Build a local symlinked checkpoint dir with matching sha256.txt for checkpoint_model_only.pt
    ckpt_dir = swork / "t5_out"
    if ckpt_dir.exists():
        shutil.rmtree(ckpt_dir)
    ckpt_dir.mkdir(parents=True)
    for fn in ("checkpoint.pt", "manifest.json", "summary.json"):
        os.symlink((ckpt_src / fn).resolve(), ckpt_dir / fn)
    orig_lines = (ckpt_src / "sha256.txt").read_text(encoding="utf-8").splitlines()
    new_lines = []
    ckpt_file_sha = s12.sha256(ckpt_file)
    for line in orig_lines:
        parts = line.strip().split()
        if len(parts) == 2 and parts[1].endswith("checkpoint.pt"):
            new_lines.append(f"{ckpt_file_sha}  {parts[1]}")
        elif line.strip():
            new_lines.append(line.strip())
    (ckpt_dir / "sha256.txt").write_text("\n".join(new_lines) + "\n", encoding="utf-8")

    capstone = repo / s16.CAPSTONE
    env = {**os.environ, "PYTHONPATH": str(repo / "teams/07-infrastructure")}

    def command(script, *args):
        result = subprocess.run([sys.executable, str(capstone / script), *map(str, args)],
                                env=env, capture_output=True, text=True, timeout=240)
        if result.returncode:
            print(result.stderr, file=sys.stderr)
            raise RuntimeError(f"pinned setup failed in {script}")
        return result.stdout.strip()

    table = repo / "teams/04-ke2/results/tables/p1536-s0/raw_table_P32.npz"
    g5 = command("g5_source_resolver.py", "--g5-root", repo, "--manifest", ckpt_dir / "manifest.json", "--work", swork)
    tokenizer = inp / "artifacts/tokenizer_p1536.json"
    probe, adapter = swork / "probe.json", swork / "adapter.yaml"
    command("make_probe_file.py", "--g5-root", g5, "--run", ckpt_dir, "--tokenizer", tokenizer,
            "--byte-table", table, "--device", device, "--out", probe)
    command("make_adapter_config.py", "--g5-root", g5, "--run-folder", ckpt_dir,
            "--tokenizer", tokenizer, "--byte-table", table, "--origin", "g5_delivery",
            "--probe-file", probe, "--out", adapter)
    return inp, adapter, staged


@dataclass(frozen=True)
class Plan29:
    name: str
    seed: int
    muon_lr: float
    muon_wd: float = 0.1
    ns_steps: int = 5
    scope: str = "all"
    shared_lr: float | None = 0.0004
    muon_mode: str = "standard"
    ns_schedule: str = "keller"
    replay_kind: str = "none"   # "none" | "base_self_replay" | "random_token"
    replay_frac: float = 0.0
    steps: int = 243
    checkpoints: tuple[int, ...] = (183, 243)
    lr: float = 1e-4
    kind: str = "hybrid_muon"

    def config(self) -> dict:
        return {
            "muon_lr": self.muon_lr,
            "muon_wd": self.muon_wd,
            "ns_steps": self.ns_steps,
            "scope": self.scope,
            "shared_lr": self.shared_lr,
            "muon_mode": self.muon_mode,
            "ns_schedule": self.ns_schedule,
            "replay_kind": self.replay_kind,
            "replay_frac": self.replay_frac,
            "steps": self.steps,
            "checkpoints": self.checkpoints,
        }


PHASE1: tuple[Plan29, ...] = (
    Plan29("Muon_diff_0pct_s1234", 1234, 0.004, muon_wd=0.1, scope="all", shared_lr=0.0004,
           replay_kind="none", replay_frac=0.0, steps=243, checkpoints=(183, 219, 243)),
    Plan29("Muon_diff_selfreplay10_s1234", 1234, 0.004, muon_wd=0.1, scope="all", shared_lr=0.0004,
           replay_kind="base_self_replay", replay_frac=0.10, steps=243, checkpoints=(183, 243)),
    Plan29("Muon_diff_selfreplay20_s1234", 1234, 0.004, muon_wd=0.1, scope="all", shared_lr=0.0004,
           replay_kind="base_self_replay", replay_frac=0.20, steps=243, checkpoints=(183, 243)),
    Plan29("Muon_diff_selfreplay10_matched270_s1234", 1234, 0.004, muon_wd=0.1, scope="all", shared_lr=0.0004,
           replay_kind="base_self_replay", replay_frac=0.10, steps=270, checkpoints=(243, 270)),
    Plan29("MuonH_routed_selfreplay10_s1234", 1234, 0.0032, muon_wd=0.0, scope="routed_only", shared_lr=None,
           muon_mode="muonh_per_matrix", replay_kind="base_self_replay", replay_frac=0.10, steps=243, checkpoints=(183, 243)),
    Plan29("Muon_diff_randtok10_ctrl_s1234", 1234, 0.004, muon_wd=0.1, scope="all", shared_lr=0.0004,
           replay_kind="random_token", replay_frac=0.10, steps=243, checkpoints=(243,)),
)
PHASE1_CANDIDATES = (
    PHASE1[1],  # selfreplay10
    PHASE1[2],  # selfreplay20
    PHASE1[3],  # selfreplay10_matched270
    PHASE1[4],  # muonh_routed_selfreplay10
)
PHASE2_NAME = "Muon_s29_winner_s4242"
ARM_NAMES = ("Base", *(p.name for p in PHASE1), PHASE2_NAME)
REPORTS = frozenset({"summary.json", *(f"{name}.json" for name in ARM_NAMES)})
MANIFEST = "SHA256SUMS.txt"


def final_row(report: dict) -> dict | None:
    cps = report.get("checkpoints") or []
    return cps[-1] if cps else None


def select_s29_winner(arms: dict[str, dict]) -> dict:
    """Deterministic Phase-1 winner selection among replay arms (Arms 3-6)."""
    finite = []
    for plan in PHASE1_CANDIDATES:
        row = final_row(arms.get(plan.name, {}))
        if row and all(math.isfinite(row[k]) for k in ("eval_nll", "closed", "max_slice")):
            finite.append((plan, row))
    tier1 = [item for item in finite if item[1]["closed"] >= 22 and item[1]["eval_nll"] <= 5.235]
    if tier1:
        plan, _ = min(tier1, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier1_closed_ge_22_nll_le_5.235_min_max_slice"
    elif finite:
        plan, _ = min(finite, key=lambda x: (x[1]["max_slice"], x[1]["eval_nll"]))
        reason = "tier2_fallback_min_max_slice"
    else:
        return {"selected_source_arm": None, "selected_config": None, "selected_reason": "no_finite_candidate"}
    return {"selected_source_arm": plan.name, "selected_config": plan.config(), "selected_reason": reason}


def arm_args_29(plan: Plan29, adapter: Path, train_jsonl: Path, eval_jsonl: Path, out_dir: Path, device: str) -> list[str]:
    return [
        "--adapter-config", str(adapter),
        "--train", str(train_jsonl),
        "--eval", str(eval_jsonl),
        "--method", "mlp",
        "--optimizer", plan.kind,
        "--lr", str(plan.lr),
        "--wd", "0",
        "--muon-lr", str(plan.muon_lr),
        "--marker-rows", "--marker-lr", "0.01",
        "--steps", str(plan.steps),
        "--batch", str(BATCH),
        "--seed", str(plan.seed),
        "--device", device,
        "--save-every", str(plan.steps),
        "--no-before",
        "--out", str(out_dir),
    ]


def run_gpu_study(mount: Path, repo: Path, base_source: Path, *, max_seconds: int = SOFT_STOP_SECONDS,
                  device: str = "cuda", smoke: bool = False, commit_fn=None,
                  hourly_usd: float = 0.0, cap_usd: float = 0.0, reserve_usd: float = 0.0,
                  work_dir: Path | None = None) -> dict:
    import study_s26 as s26
    import study_s18 as s18
    import modal_s16 as s16
    import modal_s12 as s12

    started = time.monotonic()
    deadline = started + max_seconds
    if device == "cuda":
        if not torch.cuda.is_bf16_supported():
            raise RuntimeError("native CUDA BF16 required")
        torch.set_float32_matmul_precision("highest")

    out_dir = mount / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    work = work_dir if work_dir is not None else (mount / "_work")
    work.mkdir(parents=True, exist_ok=True)

    # Patch s16.REPO to our local checkout on Colab
    s16.REPO = repo

    class Journal29(s26.Journal):
        def save(self, **fields):
            self.state.update(fields)
            s12.write_json(self.path, self.state)
            paths = sorted(p for p in self.root.iterdir() if p.name != MANIFEST)
            if any(p.name not in REPORTS or p.is_symlink() or not p.is_file() for p in paths):
                raise ValueError(f"unexpected report file in {self.root}: {[p.name for p in paths]}")
            tmp = self.root / ".manifest.tmp"
            tmp.write_text("".join(f"{s12.sha256(p)}  {p.name}\n" for p in paths))
            tmp.replace(self.root / MANIFEST)
            self.commit()

        def update_arm(self, name, report, **fields):
            if name not in ARM_NAMES:
                raise ValueError(f"unknown arm {name}")
            s12.write_json(self.root / f"{name}.json", report)
            self.state["arms"][name] = report
            self.save(**fields)

    sig = hashlib.sha256(
        (Path(__file__).read_bytes() + (HERE / "self_replay_s29.py").read_bytes())
    ).hexdigest()
    journal = Journal29(out_dir, commit_fn or (lambda: None), sig)
    journal.state.update(
        study="study29_base_self_replay_muon_dr2",
        hardware=torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
        seq_len=SEQ_LEN,
        replay_seed=REPLAY_SEED,
        rand_seed=RAND_SEED,
    )
    journal.save(status="RUNNING", phase="staging")

    # Stage checkpoint & compact SFT inputs identically to Studies 16-26
    inp, adapter, staged = stage_compact_inputs(work, mount, repo, device)
    sft = s26.load_harness(repo)
    counts = s18.audit_staged(sft, staged)

    # Build Base model once: verifies step-zero BASE_CHECKSUMS, computes per-scope frozen digests & spectral refs,
    # and generates Base Self-Replay buffer!
    bundle, weights, marker, marker_ids, checks = s26.base_model(sft, adapter, device, s12.INPUT_ARCHIVE_SHA256)
    s26.import_base(base_source, journal, checks)
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    scopes = s26.partition(weights)
    scoped_frozen = s26.scoped_frozen(lm, scopes, marker, marker_ids)
    if scoped_frozen["all"] != checks["frozen_sha256"]:
        raise s26.RoutingError("all-MLP freeze digest differs from step-zero Base")
    geometry = {key: s26.SpectralReference(scopes[key]) for key in ("routed_only", "shared_only")}
    geometry["all"] = copy(geometry["routed_only"])
    geometry["all"].groups = geometry["routed_only"].groups + geometry["shared_only"].groups

    vocab_size = int(bundle.spec.get("vocab_size", tok.get_vocab_size()))
    bos_id = tok.token_to_id("<|begin_of_text|>")
    eos_id = tok.token_to_id("<|end_of_text|>")
    if bos_id is None:
        bos_id = int(bundle.special["bos_id"])
    if eos_id is None:
        eos_id = int(bundle.special["eos_id"])

    n_gen = 4 if smoke else 980
    gen_len = 16 if smoke else SEQ_LEN
    replay_cache = work / "base_self_replay.jsonl"
    if replay_cache.is_file() and not smoke:
        base_replay_rows = [json.loads(l) for l in replay_cache.read_text().splitlines() if l.strip()]
        replay_stats = {"cached": True, "n_rows": len(base_replay_rows)}
    else:
        print(f"[S29] Generating {n_gen} Base Self-Replay sequences (seq_len={gen_len}, T=1.0)...", flush=True)
        base_replay_rows, replay_stats = generate_base_self_replay(
            lm, bos_id, eos_id, vocab_size, forbidden_ids=marker_ids,
            n_rows=n_gen, seq_len=gen_len, seed=REPLAY_SEED, batch_size=min(64, n_gen),
            device=device, use_bf16=(device == "cuda"),
        )
        replay_stats["sha256"] = write_jsonl(replay_cache, base_replay_rows)
        print(f"[S29] Base Self-Replay ready: {json.dumps(replay_stats)}", flush=True)

    if smoke:
        # Verify KV-cached g5_decode parity against full-context lm(x, valid) on real dryrun2-1234
        import g5_decode
        test_ids = torch.tensor([base_replay_rows[0]["input_ids"][:8]], dtype=torch.long, device=device)
        with torch.no_grad():
            full_out = lm(test_ids, torch.ones_like(test_ids, dtype=torch.bool))
            full_logits = (full_out[0] if isinstance(full_out, tuple) else full_out)[:, -1, :vocab_size].float()
            caches = [{"size": 8} for _ in lm.blocks]
            key_ok = torch.ones((1, 8), dtype=torch.bool, device=device)
            for t in range(8):
                h = g5_decode.forward_rows(lm, test_ids[:, t:t+1], caches, t,
                                           torch.full((1, 1), t, dtype=torch.long, device=device), key_ok)[:, -1]
            kv_logits = lm.head(h)[:, :vocab_size].float()
        kv_max_diff = float((full_logits - kv_logits).abs().max().item())
        assert kv_max_diff < 1e-4, f"g5_decode parity failed: {kv_max_diff}"

    rand_rows, rand_stats = generate_random_token_control(
        vocab_size, forbidden_ids=marker_ids, n_rows=4 if smoke else 434, seq_len=gen_len, seed=RAND_SEED,
    )
    del lm, bundle, weights, marker, scopes
    if device == "cuda":
        torch.cuda.empty_cache()

    if smoke:
        # Execute 1 real training step on CPU for BOTH scope="all" (Muon_diff) and scope="routed_only" (MuonH)!
        journal.save(staged_rows=counts, scoped_frozen_sha256=scoped_frozen)
        smoke_chat = work / "smoke_chat.jsonl"
        def _trim(row, max_len=24):
            ids = row["input_ids"][:max_len]
            lm_m = row["loss_mask"][:max_len]
            if sum(lm_m) == 0:
                lm_m[-1] = 1
            return {**row, "input_ids": ids, "loss_mask": lm_m, "n_tokens": len(ids), "n_trained": sum(lm_m),
                    "prompt_len": min(row.get("prompt_len", 1), len(ids) - 1)}
        full_chat = [_trim(json.loads(l)) for l in (staged / "a4_train.jsonl").read_text().splitlines() if l.strip()][:18]
        write_jsonl(smoke_chat, full_chat)
        smoke_eval = work / "smoke_eval.jsonl"
        write_jsonl(smoke_eval, [_trim(json.loads(l)) for l in (staged / "dev.jsonl").read_text().splitlines() if l.strip()][:2])
        m10 = build_mixed_train_file(smoke_chat, base_replay_rows, work / "smoke_sr10.jsonl", 0.10)
        smoke_results = {}
        for base_plan in (PHASE1[1], PHASE1[4]):  # Muon_diff_selfreplay10 (all) & MuonH_routed_selfreplay10 (routed_only)
            sp = Plan29(base_plan.name, base_plan.seed, base_plan.muon_lr, muon_wd=base_plan.muon_wd,
                        ns_steps=1 if device == "cpu" else base_plan.ns_steps, scope=base_plan.scope, shared_lr=base_plan.shared_lr,
                        muon_mode=base_plan.muon_mode, ns_schedule=base_plan.ns_schedule,
                        replay_kind=base_plan.replay_kind, replay_frac=base_plan.replay_frac,
                        steps=1, checkpoints=(1,))
            rdir = work / f"smoke_{sp.scope}"
            if rdir.exists():
                shutil.rmtree(rdir)
            rdir.mkdir(parents=True, exist_ok=True)
            arm = s26.Arm(sp, sft, inp, geometry[sp.scope], journal, device, rdir, deadline, checkpoints=(1,))
            def _fast_eval(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds, _arm=arm):
                _arm.finish_checks()
                drift = s26.sphere_drift_stats(_arm.initial_norms, _arm.weights)
                if _arm.plan.muon_mode == "muonh_per_matrix" and drift["max_rel_matrix_norm_drift"] > 1e-4:
                    raise s26.RoutingError(f"MuonH drift > 1e-4: {drift}")
                _arm.checkpoints.append({"step": step, "train_seconds": train_seconds, **drift})
            arm.evaluate = _fast_eval
            sargs = arm_args_29(sp, adapter, work / "smoke_sr10.jsonl", smoke_eval, rdir, device)
            sargs[sargs.index("--batch") + 1] = "2"
            res = s26.run_arm(arm, sft.parse_args(sargs))
            assert res["status"] == "COMPLETE" and res["frozen_sha256"]["pass"] and res["router_checksum"]["pass"]
            assert res["router_bias_checksum"]["pass"]
            smoke_results[sp.name] = {
                "steps": res["optimizer_steps"],
                "max_rel_matrix_norm_drift": res["checkpoints"][-1]["max_rel_matrix_norm_drift"],
                "zero_grad_skipped_total": res["zero_grad_skipped_total"],
            }
            del sft.study, arm
        journal.save(status="SMOKE_PASS", smoke_mix=m10, kv_parity_max_diff=kv_max_diff, smoke_results=smoke_results)
        print("STUDY29_LOCAL_SMOKE_PASS", json.dumps({
            "kv_max_diff": kv_max_diff, "replay_stats": replay_stats, "smoke_results": smoke_results,
        }), flush=True)
        return journal.state

    # Build mixed JSONL files for each mix type
    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"
    mix_paths = {"none_0.0": chat_path}
    mix_meta = {
        "none_0.0": build_mixed_train_file(chat_path, [], work / "train_0pct.jsonl", 0.0),
        "base_self_replay_0.1": build_mixed_train_file(chat_path, base_replay_rows, work / "train_sr10.jsonl", 0.10),
        "base_self_replay_0.2": build_mixed_train_file(chat_path, base_replay_rows, work / "train_sr20.jsonl", 0.20),
        "random_token_0.1": build_mixed_train_file(chat_path, rand_rows, work / "train_rand10.jsonl", 0.10),
    }
    mix_paths["base_self_replay_0.1"] = work / "train_sr10.jsonl"
    mix_paths["base_self_replay_0.2"] = work / "train_sr20.jsonl"
    mix_paths["random_token_0.1"] = work / "train_rand10.jsonl"

    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        base_self_replay_stats=replay_stats,
        random_control_stats=rand_stats,
        mix_metadata=mix_meta,
    )

    def run_one(plan: Plan29):
        if journal.state["arms"].get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            print(f"[S29] Skipping already completed arm {plan.name}", flush=True)
            return
        if time.monotonic() >= deadline:
            raise s26.StopStudy("WALL_DEADLINE")
        resume_dir = work / "_resume" / plan.name
        if resume_dir.exists():
            shutil.rmtree(resume_dir)
        resume_dir.mkdir(parents=True, exist_ok=True)
        journal.save(phase=plan.name)
        print(f"[S29] === BEGIN {plan.name} (steps={plan.steps}, mix={plan.replay_kind}:{plan.replay_frac}, seed={plan.seed}) ===", flush=True)
        t0 = time.monotonic()
        arm = s26.Arm(plan, sft, inp, geometry[plan.scope], journal, device, resume_dir, deadline, checkpoints=plan.checkpoints)
        key = f"{plan.replay_kind}_{plan.replay_frac}"
        train_file = mix_paths[key]
        args = sft.parse_args(arm_args_29(plan, adapter, train_file, eval_path, resume_dir, device))
        res = s26.run_arm(arm, args)
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        res["mix_meta"] = mix_meta[key]
        journal.update_arm(plan.name, res)
        cp = final_row(res)
        if cp:
            print(
                f"[S29] DONE {plan.name}: step={cp['step']} nll={cp['eval_nll']:.4f} closed={cp['closed']}/32 "
                f"rep={cp['rep_rate']*100:.1f}% dbpb={cp['delta_bpb_all']:+.4f} max_slice={cp['max_slice']:+.4f} "
                f"slices>0.05={cp['slices_over_0.05']} wall={res['arm_wall_seconds']}s",
                flush=True,
            )
        del sft.study, arm
        shutil.rmtree(resume_dir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()
        if hourly_usd > 0 and cap_usd > 0:
            elapsed = time.monotonic() - started
            measured = [r["arm_wall_seconds"] for n, r in journal.state["arms"].items()
                        if n != "Base" and r.get("status") == "COMPLETE" and "arm_wall_seconds" in r]
            if measured:
                avg_arm = sum(measured) / len(measured)
                next_proj = (elapsed + avg_arm) * hourly_usd / 3600.0 + reserve_usd
                journal.save(projected_next_arm_usd=round(next_proj, 4))
                if next_proj > cap_usd:
                    raise s26.StopStudy(f"BUDGET_CAP_NEXT_ARM USD={next_proj:.4f} > {cap_usd:.2f}")

    status = "DONE"
    stop_reason = None
    try:
        for plan in PHASE1:
            run_one(plan)
        sel = select_s29_winner(journal.state["arms"])
        journal.save(**sel)
        print(f"[S29] PHASE2_SELECTION: {json.dumps(sel)}", flush=True)
        if sel["selected_config"] is not None:
            p2 = Plan29(PHASE2_NAME, 4242, **sel["selected_config"])
            run_one(p2)
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
        print(f"[S29] STOPPED: {stop_reason}", flush=True)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S29] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        journal.save(status=status, stop_reason=stop_reason, total_wall_seconds=round(time.monotonic() - started, 2))
    return journal.state


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", type=Path, required=True)
    ap.add_argument("--repo", type=Path, required=True)
    ap.add_argument("--base-source", type=Path, required=True)
    ap.add_argument("--max-seconds", type=int, default=SOFT_STOP_SECONDS)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    state = run_gpu_study(args.mount, args.repo, args.base_source, max_seconds=args.max_seconds,
                          device=args.device, smoke=args.smoke)
    print("STUDY29_EXIT", json.dumps({"status": state["status"], "arms": list(state["arms"].keys())}), flush=True)


if __name__ == "__main__":
    main()
