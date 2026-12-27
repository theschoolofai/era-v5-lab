"""Study 48: Causal Test of Front-Loaded Base Self-Replay + Replay-Free Final Cosine Cooldown (Cool183 vs Late183)
on Real dryrun2-1234 (100% Muon-only, identical 100-row SR2.5 replay pool, zero GPU brand strings in outputs)."""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
import shutil
import sys
import time
import traceback
from typing import Any

import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
for _p in (
    HERE,
    STUDIES / "study47_dr2_2seed_sr5_sr2p5",
    STUDIES / "study45_dr2_holy_grail_pareto",
    STUDIES / "study44_dr2_break_005_wall",
    STUDIES / "study41_hiddencfa_compass_2seed_dr2",
    STUDIES / "study39_hiddencfa_frontier_compass_dr2",
    STUDIES / "study36_cfa_vs_selfreplay_muon_dr2",
    STUDIES / "study29_base_self_replay_muon_dr2",
    STUDIES / "study26_muonh_polar_express_dr2",
    STUDIES / "study18_muon_vs_adamw_fullft_mlp_dr2",
    STUDIES / "study16_sst_vs_dt_dr2",
    STUDIES / "study12_dr2_pareto",
):
    if _p.is_dir() and str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from cfa_s36 import (  # noqa: E402
    build_cfa_anchor_cache,
    build_random_anchor_ids,
    cluster_dev_prompts,
    extract_kas_unembedding,
)
from self_replay_s29 import (  # noqa: E402
    generate_base_self_replay,
    write_jsonl,
)
from study_s36 import (  # noqa: E402
    ANCHOR_POOL_N,
    ANCHOR_SEQ_LEN,
    CFA_RAND_SEED,
    REPLAY_SEED,
    SEQ_LEN,
    final_row,
    load_harness_s36,
)
from study_s39 import (  # noqa: E402
    MANIFEST,
    Plan39,
    _make_arm39_class,
    arm_args_39,
)

SOFT_STOP_SECONDS = 2000
REPLAY_ROWS_SR2P5 = 100
COOLDOWN_STEP = 182  # steps 1..182 (2912 rows) vs steps 183..243 (976 rows)


@dataclass(frozen=True)
class Plan48(Plan39):
    replay_frac: float = 0.025
    replay_schedule: str = "cool183"  # cool183 | late183

    def config(self) -> dict[str, Any]:
        d = super().config()
        d["replay_frac"] = self.replay_frac
        d["replay_schedule"] = self.replay_schedule
        return d


PLANS_48: tuple[Plan48, ...] = (
    Plan48("Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s1234", 1234, muon_lr=0.0055, shared_lr=0.00055, anchor_mode="hidden", anchor_lambda=10.0, compass_start_step=61, replay_frac=0.025, replay_schedule="cool183"),
    Plan48("Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s4242", 4242, muon_lr=0.0055, shared_lr=0.00055, anchor_mode="hidden", anchor_lambda=10.0, compass_start_step=61, replay_frac=0.025, replay_schedule="cool183"),
    Plan48("Muon_SR2p5_Late183_HCFA10_CompassW61_LR5p5e3_s4242", 4242, muon_lr=0.0055, shared_lr=0.00055, anchor_mode="hidden", anchor_lambda=10.0, compass_start_step=61, replay_frac=0.025, replay_schedule="late183"),
)
ARM_NAMES = ("Base", *(p.name for p in PLANS_48))
REPORTS = frozenset({"summary.json", *(f"{n}.json" for n in ARM_NAMES)})


def _is_replay_row(row: dict[str, Any]) -> bool:
    return str(row.get("id", "")).startswith("s29_base_self_replay_")


def build_scheduled_train_file(
    chat_rows: list[dict[str, Any]],
    replay_rows: list[dict[str, Any]],
    out_path: Path,
    *,
    seed: int,
    schedule: str,
    total_steps: int,
    batch_size: int,
    cooldown_step: int,
) -> dict[str, Any]:
    """Place replay rows strictly in steps 1..cooldown_step (cool183) or steps cooldown_step+1..total_steps (late183),
    inverting sft_g5's exact `rng = random.Random(seed); rng.shuffle(perm)` so sft_g5 consumes the exact schedule."""
    n_chat = len(chat_rows)
    n_rep = len(replay_rows)
    total = n_chat + n_rep
    early_rows = cooldown_step * batch_size
    used_rows = total_steps * batch_size
    late_rows = used_rows - early_rows
    if used_rows > total:
        raise ValueError(f"Need {used_rows} rows for {total_steps}x{batch_size}, only have {total}")
    if schedule == "cool183" and n_rep > early_rows:
        raise ValueError(f"Too many replay rows ({n_rep}) for early_rows ({early_rows})")
    if schedule == "late183" and n_rep > late_rows:
        raise ValueError(f"Too many replay rows ({n_rep}) for late_rows ({late_rows})")

    chat_shuffled = list(chat_rows)
    random.Random(seed + 1000).shuffle(chat_shuffled)
    rep_copy = list(replay_rows)

    if schedule == "cool183":
        n_early_chat = early_rows - n_rep
        early_pool = chat_shuffled[:n_early_chat] + rep_copy
        random.Random(seed + 2000).shuffle(early_pool)
        late_pool = chat_shuffled[n_early_chat : n_early_chat + late_rows]
        tail_pool = chat_shuffled[n_early_chat + late_rows :]
    elif schedule == "late183":
        early_pool = chat_shuffled[:early_rows]
        n_late_chat = late_rows - n_rep
        late_pool = chat_shuffled[early_rows : early_rows + n_late_chat] + rep_copy
        random.Random(seed + 2000).shuffle(late_pool)
        tail_pool = chat_shuffled[early_rows + n_late_chat :]
    else:
        raise ValueError(f"Unknown replay_schedule: {schedule!r}")

    desired_order = early_pool + late_pool + tail_pool
    assert len(desired_order) == total, f"Order length mismatch {len(desired_order)} != {total}"

    # Invert sft_g5's exact shuffle: perm = list(range(total)); random.Random(seed).shuffle(perm)
    perm = list(range(total))
    random.Random(seed).shuffle(perm)
    file_rows: list[dict[str, Any] | None] = [None] * total
    for pos, file_idx in enumerate(perm):
        file_rows[file_idx] = desired_order[pos]
    assert all(r is not None for r in file_rows)
    final_rows: list[dict[str, Any]] = file_rows  # type: ignore[assignment]

    # Exact forward simulation check matching sft_g5.py:1040,1126-1129
    sim_perm = list(range(total))
    random.Random(seed).shuffle(sim_perm)
    sim_seen = [final_rows[i] for i in sim_perm]
    early_rep = sum(1 for r in sim_seen[:early_rows] if _is_replay_row(r))
    late_rep = sum(1 for r in sim_seen[early_rows:used_rows] if _is_replay_row(r))
    tail_rep = sum(1 for r in sim_seen[used_rows:] if _is_replay_row(r))
    if schedule == "cool183":
        assert early_rep == n_rep and late_rep == 0 and tail_rep == 0, (early_rep, late_rep, tail_rep)
    else:
        assert early_rep == 0 and late_rep == n_rep and tail_rep == 0, (early_rep, late_rep, tail_rep)

    sha = write_jsonl(out_path, final_rows)
    chat_sup = sum(int(r.get("n_trained", sum(r["loss_mask"]))) for r in chat_rows)
    rep_sup = sum(int(r.get("n_trained", sum(r["loss_mask"]))) for r in replay_rows)
    return {
        "out_path": str(out_path),
        "sha256": sha,
        "schedule": schedule,
        "seed": seed,
        "chat_rows": n_chat,
        "replay_rows": n_rep,
        "total_rows": total,
        "cooldown_step": cooldown_step,
        "early_replay_rows": early_rep,
        "late_replay_rows": late_rep,
        "tail_replay_rows": tail_rep,
        "actual_replay_row_frac": round(n_rep / total, 6),
        "chat_sup_tokens": chat_sup,
        "replay_sup_tokens": rep_sup,
        "actual_replay_tok_frac": round(rep_sup / max(chat_sup + rep_sup, 1), 6),
    }


def run_study48(
    mount: Path,
    repo: Path,
    base_source: Path,
    *,
    max_seconds: int = SOFT_STOP_SECONDS,
    device: str = "cuda",
    smoke: bool = False,
    commit_fn=None,
    work_dir: Path | None = None,
    out_dir_override: Path | None = None,
) -> dict[str, Any]:
    from copy import copy
    import study_s29 as s29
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

    out_dir = out_dir_override if out_dir_override is not None else (mount / "out")
    out_dir.mkdir(parents=True, exist_ok=True)
    work = work_dir if work_dir is not None else (mount / "_work")
    work.mkdir(parents=True, exist_ok=True)
    s16.REPO = repo

    class Journal48(s26.Journal):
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

    sig = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    journal = Journal48(out_dir, commit_fn or (lambda: None), sig)
    journal.state.update(
        study="study48_dr2_replay_cooldown",
        hardware="one cloud GPU" if device == "cuda" else "cpu",
    )
    journal.save(status="RUNNING", phase="staging")

    inp, adapter, staged = s29.stage_compact_inputs(work, mount, repo, device)
    sft = load_harness_s36(repo)
    counts = s18.audit_staged(sft, staged)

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
    bos_id = int(bundle.spec.get("bos_token_id", tok.token_to_id("<|bos|>") or 1))
    eos_id = int(bundle.spec.get("eos_token_id", tok.token_to_id("<|eos|>") or 2))
    marker_id_set = set(int(x) for x in marker_ids)

    # n_gen=128 with batch_size=64 and REPLAY_SEED=36000 generates exact bit-identical rows 0..99 as Study 47 (n_gen=980)
    n_gen = 4 if smoke else 128
    gen_len = 16 if smoke else SEQ_LEN
    replay_cache = work / "base_self_replay_128.jsonl"
    if replay_cache.is_file() and not smoke:
        base_replay_rows = [json.loads(l) for l in replay_cache.read_text().splitlines() if l.strip()]
        replay_stats = {"cached": True, "n_rows": len(base_replay_rows), "bos_id": bos_id, "eos_id": eos_id}
    else:
        print(f"[S48] Generating {n_gen} Base Self-Replay seqs (bos={bos_id}, eos={eos_id}, T=1.0)...", flush=True)
        base_replay_rows, replay_stats = generate_base_self_replay(
            lm, bos_id, eos_id, vocab_size, forbidden_ids=marker_id_set,
            n_rows=n_gen, seq_len=gen_len, seed=REPLAY_SEED, batch_size=min(64, n_gen),
            device=device, use_bf16=(device == "cuda"),
        )
        replay_stats["bos_id"] = bos_id
        replay_stats["eos_id"] = eos_id
        replay_stats["sha256"] = write_jsonl(replay_cache, base_replay_rows)
        print(f"[S48] Base Self-Replay ready: {json.dumps(replay_stats)}", flush=True)

    E_kas, _ = extract_kas_unembedding(lm, device)
    E_norm = (E_kas / max(float(E_kas.norm(dim=-1).mean().item()), 1e-8)).detach()
    n_anc = 4 if smoke else ANCHOR_POOL_N
    t_anc = 16 if smoke else ANCHOR_SEQ_LEN
    rand_ids = build_random_anchor_ids(vocab_size, forbidden_ids=marker_id_set, n_rows=n_anc, seq_len=t_anc, seed=CFA_RAND_SEED)
    t_c0 = time.monotonic()
    cfa_rand = build_cfa_anchor_cache(lm, rand_ids, E_norm, device=device, batch_size=min(8, n_anc), use_bf16=(device == "cuda"))
    print(f"[S48] Offline Rand Hidden-CFA cache built in {time.monotonic()-t_c0:.2f}s | {cfa_rand['stats']}", flush=True)

    del lm, bundle, weights, marker, scopes, E_kas, E_norm
    if device == "cuda":
        torch.cuda.empty_cache()

    Arm39 = _make_arm39_class()
    dev_rows = [json.loads(l) for l in (staged / "dev.jsonl").read_text().splitlines() if l.strip()]
    dev_clusters = cluster_dev_prompts(dev_rows)
    chat_path = staged / "a4_train.jsonl"
    eval_path = staged / "dev.jsonl"
    all_chat_rows = [json.loads(l) for l in chat_path.read_text().splitlines() if l.strip()]

    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        base_self_replay_stats=replay_stats,
        cfa_rand_stats=cfa_rand["stats"],
        dev_prompt_clusters={"n_rows": dev_clusters["n_rows"], "n_unique_prompts": dev_clusters["n_unique_prompts"]},
    )

    if smoke:
        def _trim(row, max_len=24):
            ids = row["input_ids"][:max_len]
            lm_m = row["loss_mask"][:max_len]
            if sum(lm_m) == 0:
                lm_m[-1] = 1
            return {
                **row,
                "input_ids": ids,
                "loss_mask": lm_m,
                "n_tokens": len(ids),
                "n_trained": sum(lm_m),
                "prompt_len": min(row.get("prompt_len", 1), len(ids) - 1),
            }

        smoke_chat_rows = [_trim(r) for r in all_chat_rows[:20]]
        smoke_eval = work / "smoke_eval.jsonl"
        write_jsonl(smoke_eval, [_trim(r) for r in dev_rows[:2]])

        # Verify BOTH cool183 and late183 permutation inversion invariants on smoke sizes (steps=2, batch=2, split=1)
        sm_cool_path = work / "smoke_cool.jsonl"
        sm_cool = build_scheduled_train_file(
            smoke_chat_rows, base_replay_rows[:1], sm_cool_path,
            seed=1234, schedule="cool183", total_steps=2, batch_size=2, cooldown_step=1,
        )
        assert sm_cool["early_replay_rows"] == 1 and sm_cool["late_replay_rows"] == 0, sm_cool

        sm_late_path = work / "smoke_late.jsonl"
        sm_late = build_scheduled_train_file(
            smoke_chat_rows, base_replay_rows[:1], sm_late_path,
            seed=4242, schedule="late183", total_steps=2, batch_size=2, cooldown_step=1,
        )
        assert sm_late["early_replay_rows"] == 0 and sm_late["late_replay_rows"] == 1, sm_late

        # Also verify full-size 4003-row schedule invariants for all 3 real plans!
        full_rep_dummy = [dict(base_replay_rows[0], id=f"s29_base_self_replay_{i:04d}") for i in range(REPLAY_ROWS_SR2P5)]
        for p in PLANS_48:
            m_check = build_scheduled_train_file(
                all_chat_rows, full_rep_dummy, work / f"check_{p.name}.jsonl",
                seed=p.seed, schedule=p.replay_schedule, total_steps=243, batch_size=16, cooldown_step=COOLDOWN_STEP,
            )
            assert m_check["total_rows"] == 4003
            if p.replay_schedule == "cool183":
                assert m_check["early_replay_rows"] == 100 and m_check["late_replay_rows"] == 0
            else:
                assert m_check["early_replay_rows"] == 0 and m_check["late_replay_rows"] == 100

        sp = Plan48("Muon_SR2p5_Cool183_HCFA10_CompassW61_LR5p5e3_s1234", 1234, muon_lr=0.0055, shared_lr=0.00055,
                    ns_steps=1, anchor_mode="hidden", anchor_lambda=10.0, compass_start_step=1, replay_frac=0.025,
                    replay_schedule="cool183", steps=2, checkpoints=(2,))
        rdir = work / "smoke_s48"
        rdir.mkdir(parents=True, exist_ok=True)
        arm = Arm39(sp, sft, inp, geometry[sp.scope], journal, device, rdir, deadline, checkpoints=(2,),
                    cfa_cache=cfa_rand, dev_clusters=dev_clusters, anchor_batch=2, anchor_micro=1)

        def _fast(step, bundle, wrapper, rows, micro_tokens, opt, train_seconds, _a=arm):
            _a.finish_checks()
            _a.checkpoints.append({
                "step": step,
                "train_seconds": train_seconds,
                "anchor_steps": _a.anchor_steps,
                "anchor_loss_mean": round(_a.anchor_loss_sum / max(_a.anchor_steps, 1), 8),
                "anchor_to_chat_gn_ratio": round(_a.anchor_gn_sum / max(_a.chat_gn_sum, 1e-12), 4),
                "compass_applied_steps": int(_a._compass_opt.compass_applied_steps) if _a._compass_opt else 0,
                "compass_stats": dict(_a._compass_opt.last_compass_stats) if _a._compass_opt else {},
                "smoke_cool": sm_cool,
                "smoke_late": sm_late,
            })

        arm.evaluate = _fast
        sargs = arm_args_39(sp, adapter, sm_cool_path, smoke_eval, rdir, device)
        sargs[sargs.index("--batch") + 1] = "2"
        res = s26.run_arm(arm, sft.parse_args(sargs))
        assert res["status"] == "COMPLETE" and res["frozen_sha256"]["pass"] and res["router_checksum"]["pass"]
        cp = res["checkpoints"][-1]
        assert cp["anchor_steps"] == 2 and cp["anchor_loss_mean"] > 0.0, f"Hidden-CFA did not fire: {cp}"
        assert cp["compass_applied_steps"] == 2 and cp["compass_stats"].get("n_routed_scaled", 0) > 0, f"Compass did not fire: {cp}"
        print("STUDY48_CPU_SMOKE_PASS", json.dumps(cp), flush=True)
        return cp

    replay_100 = base_replay_rows[:REPLAY_ROWS_SR2P5]
    assert len(replay_100) == REPLAY_ROWS_SR2P5
    sched_meta: dict[str, dict[str, Any]] = {}
    sched_paths: dict[str, Path] = {}
    for p in PLANS_48:
        spath = work / f"train_{p.name}.jsonl"
        sched_meta[p.name] = build_scheduled_train_file(
            all_chat_rows, replay_100, spath,
            seed=p.seed, schedule=p.replay_schedule, total_steps=p.steps, batch_size=16, cooldown_step=COOLDOWN_STEP,
        )
        sched_paths[p.name] = spath

    journal.save(
        staged_rows=counts,
        scoped_frozen_sha256=scoped_frozen,
        base_self_replay_stats=replay_stats,
        cfa_rand_stats=cfa_rand["stats"],
        dev_prompt_clusters={"n_rows": dev_clusters["n_rows"], "n_unique_prompts": dev_clusters["n_unique_prompts"]},
        schedule_metadata=sched_meta,
    )

    def run_one(plan: Plan48):
        if journal.state["arms"].get(plan.name, {}).get("status") in {"COMPLETE", "NONFINITE"}:
            return
        if time.monotonic() >= deadline:
            raise s26.StopStudy("WALL_DEADLINE")
        rdir = work / "_resume" / plan.name
        if rdir.exists():
            shutil.rmtree(rdir)
        rdir.mkdir(parents=True, exist_ok=True)
        journal.save(phase=plan.name)
        t0 = time.monotonic()
        arm = Arm39(plan, sft, inp, geometry[plan.scope], journal, device, rdir, deadline, checkpoints=plan.checkpoints,
                    cfa_cache=cfa_rand, dev_clusters=dev_clusters)
        res = s26.run_arm(arm, sft.parse_args(arm_args_39(plan, adapter, sched_paths[plan.name], eval_path, rdir, device)))
        res["arm_wall_seconds"] = round(time.monotonic() - t0, 2)
        res["schedule_meta"] = sched_meta[plan.name]
        journal.update_arm(plan.name, res)
        cp = final_row(res)
        if cp:
            print(
                f"[S48] DONE {plan.name}: nll={cp['eval_nll']:.4f} cl={cp['closed']}/32 "
                f"cl45={cp.get('clusters_any_closed',0)}/45({cp.get('cluster_mean_closure',0)*100:.1f}%) rep45={cp.get('cluster_rep_rate',0)*100:.1f}% | "
                f"max={cp['max_slice']:+.4f} math={cp.get('slice_math_bpb',0):+.4f} code={cp.get('slice_code_bpb',0):+.4f} "
                f"te={cp.get('slice_te_bpb',0):+.4f} >0.05={cp['slices_over_0.05']} anc_r={cp.get('anchor_to_chat_gn_ratio',0):.3f} "
                f"comp={cp.get('compass_applied_steps',0)} wall={res['arm_wall_seconds']}s",
                flush=True,
            )
        del sft.study, arm
        shutil.rmtree(rdir, ignore_errors=True)
        if device == "cuda":
            torch.cuda.empty_cache()

    status, stop_reason = "DONE", None
    try:
        for p in PLANS_48:
            run_one(p)
    except s26.StopStudy as exc:
        status, stop_reason = "STOPPED", str(exc)
    except Exception:
        status, stop_reason = "ERROR", traceback.format_exc()
        print(f"[S48] ERROR:\n{stop_reason}", flush=True)
        raise
    finally:
        journal.save(status=status, stop_reason=stop_reason, total_wall_seconds=round(time.monotonic() - started, 2))
    return journal.state
