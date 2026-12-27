"""Study 24: Fixed 5-arm Muon-only MoE RLVR operating-regime study on Qwen1.5-MoE-A2.7B-Chat."""
from __future__ import annotations

from collections import Counter
from contextlib import ExitStack, closing
import hashlib
from itertools import combinations
import json
import math
import os
from pathlib import Path
import random
import shutil
import subprocess
import sys
import tempfile
import time

import torch
import torch.nn.functional as F
from torch import no_grad
from transformers import LogitsProcessorList

HERE = Path(__file__).resolve().parent

from train_s17 import Checkpoint, StudyStop, prepare, token_loss
from grpo import advantages, tis_weights
from model_specs import MODELS
from moe_adapters import replay_routes
from muon_learner_s24 import MuonLearner
from rollout import completion_mask
from s7_capture import LPCapture
from s8_capture import Batch, RolloutCapture, collected
from study_io import PINS, digest, json_bytes, validate_harvest, verify, write_report
from train_s15 import (K, MAX_NEW, TEMPERATURE, Quantizer, Verifier, eval_policy, make_policy,
                       matched_order, reward_batch, tokenize)
from vm_s11 import decode_context

SEED = 7777
STEPS = 12
SCHEME = "W8-NoGate-NoShared"
ARMS = (
    "Base",
    "Muon_1e5_WithShared",
    "Muon_1e4_WithShared",
    "Muon_3e4_WithShared",
    "Muon_3e4_FreezeShared",
)
ARM_CONFIGS = {
    "Base": {"muon_lr": 0.0, "freeze_shared": False},
    "Muon_1e5_WithShared": {"muon_lr": 1e-5, "freeze_shared": False},
    "Muon_1e4_WithShared": {"muon_lr": 1e-4, "freeze_shared": False},
    "Muon_3e4_WithShared": {"muon_lr": 3e-4, "freeze_shared": False},
    "Muon_3e4_FreezeShared": {"muon_lr": 3e-4, "freeze_shared": True},
}
SOFT_STOP_SECONDS = 2280
CAP_USD = 4.50
REPORTS = frozenset(f"{name}.json" for name in (*ARMS, "paired", "progress", "run"))
MANIFEST = "SHA256SUMS.txt"
BASE_COUNTS = (5, 3, 73)


class DetailedVerifier(Verifier):
    def __init__(self, root, private_paths, verifier_script):
        self.process = subprocess.Popen(
            [sys.executable, str(verifier_script), str(root / "cc.jsonl"),
             os.pathsep.join(map(str, private_paths))],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1,
        )
        if self.process.stdout.readline().strip() != "READY":
            self.close()
            raise RuntimeError("isolated scorer did not start")


class TemperedCapture(LPCapture):
    def __init__(self, temperature):
        super().__init__()
        self.temperature = temperature

    def __call__(self, input_ids, scores):
        super().__call__(input_ids, scores / self.temperature)
        return scores


@no_grad()
def sample_routes(model, routers, tokenizer, prompts, seed, horizon):
    torch.manual_seed(seed)
    eos = tokenizer.eos_token_id
    pad = eos if tokenizer.pad_token_id is None else tokenizer.pad_token_id
    width = max(map(len, prompts))
    left = [width - len(prompt) for prompt in prompts]
    ids = torch.tensor([[pad] * n + list(p) for p, n in zip(prompts, left, strict=True)], device=model.device)
    attn = torch.tensor([[0] * n + [1] * len(p) for p, n in zip(prompts, left, strict=True)], device=model.device)
    ids, attn = (x.repeat_interleave(K, dim=0) for x in (ids, attn))
    max_new = horizon + 1
    capture = RolloutCapture(routers, len(ids), width, max_new)
    lp_capture = TemperedCapture(TEMPERATURE)
    with decode_context(model, width, max_new, any(left)), ExitStack() as stack:
        capture.install(stack)
        seq = model.generate(
            input_ids=ids, attention_mask=attn, max_new_tokens=max_new, use_cache=True,
            disable_compile=True, eos_token_id=eos, pad_token_id=pad, do_sample=True,
            temperature=TEMPERATURE, top_k=0, top_p=1.0,
            logits_processor=LogitsProcessorList([lp_capture]),
        )
    end = width + horizon
    comp = seq[:, width:end]
    mask = completion_mask(seq[:, width:], eos)[:, :horizon]
    trunc = ~comp.eq(eos).any(1)
    routes = capture.finish(seq.shape[1] - width, terminal=False)
    lp = torch.where(mask, lp_capture.finish(seq, width, horizon), 0)
    batches = []
    for group, offset in enumerate(left):
        part = slice(group * K, (group + 1) * K)
        valid = torch.cat((attn[part, offset:].bool(), mask[part]), dim=1)
        batches.append(Batch(seq[part, offset:end], mask[part], lp[part], routes.slice(part, slice(offset, end)), valid))
    return comp, mask, trunc, batches


def teacher(model, routers, roll, plen, capture):
    predictors = torch.arange(plen - 1, roll.seq.shape[1] - 1, device=model.device)
    valid = roll.valid(plen)
    for begin in range(0, K, K // 2):
        part = slice(begin, begin + K // 2)
        seq = roll.seq[part]
        with replay_routes(routers, valid[part], roll.routes.slice(part), "R3-idx", capture) as seen:
            logits = model(input_ids=seq, use_cache=False, logits_to_keep=predictors).logits
            lp = F.log_softmax(logits.float().div_(TEMPERATURE), dim=-1).gather(-1, seq[:, plen:, None]).squeeze(-1)
            del logits
            yield part, lp, collected(seen, len(routers)) if capture else None


@no_grad()
def old_logprobs(model, routers, groups):
    return [torch.cat([lp for _, lp, _ in teacher(model, routers, roll, plen, False)]) for roll, plen, _ in groups]


def train_step(model, routers, tokenizer, scorer, learner, quant, data, step, horizon=MAX_NEW):
    started = time.monotonic()
    prompts = [prompt for _, prompt in data]
    with quant.active():
        comp, masks, trunc, batches = sample_routes(model, routers, tokenizer, prompts, SEED + step, horizon)
    scores = reward_batch(scorer, tokenizer, data, comp)
    rollout_seconds = time.monotonic() - started
    groups = []
    for index, (prompt, roll) in enumerate(zip(prompts, batches, strict=True)):
        rewards = torch.tensor([item[0] for item in scores[index * K:(index + 1) * K]], dtype=torch.float32)
        adv = advantages(rewards, "dr_grpo")
        if adv is not None:
            groups.append((roll, len(prompt), adv.to(model.device)))

    epochs, tis_clip = [], None
    if groups:
        denom = torch.stack([roll.cmask.sum() for roll, _, _ in groups]).sum()
        old = old_logprobs(model, routers, groups)
        tis = [tis_weights(lp, roll.rollout_lp, roll.cmask, "dr_grpo", 2.0)
               for lp, (roll, _, _) in zip(old, groups, strict=True)]
        tis_clipped = torch.stack([((lp - roll.rollout_lp > math.log(2)) & roll.cmask).sum()
                                   for lp, (roll, _, _) in zip(old, groups, strict=True)]).sum()
        for epoch in (1, 2):
            aggregate = torch.zeros(4, dtype=torch.float64, device=model.device)
            for (roll, plen, adv), prev, weight in zip(groups, old, tis, strict=True):
                for part, lp, actual in teacher(model, routers, roll, plen, True):
                    valid = roll.cmask[part]
                    wanted = roll.routes.ids[:, part, plen:]
                    changed = actual.ids[:, :, plen:].ne(wanted).any(-1).any(0)
                    loss, clipped = token_loss(lp, prev[part], adv[part], valid, weight[part], denom)
                    loss.backward()
                    aggregate[0] += loss.detach()
                    aggregate[1] += clipped
                    aggregate[2] += (~torch.isfinite(lp) & valid).sum()
                    aggregate[3] += (changed & valid).sum()
            loss, clipped, bad, flips, tokens, tis_count = torch.cat(
                (aggregate, torch.stack((denom, tis_clipped)))
            ).tolist()
            if flips:
                raise StudyStop("route_replay_mismatch")
            if tokens <= 0 or bad or not math.isfinite(loss):
                raise StudyStop("nonfinite_loss_or_log_probability")
            try:
                grad_norm, skipped = learner.update()
            except RuntimeError as exc:
                if "non-finite" in str(exc):
                    raise StudyStop("nonfinite_gradient") from None
                raise
            tis_clip = tis_count / tokens
            epochs.append({
                "epoch": epoch, "loss": loss, "ppo_clip_frac": clipped / tokens,
                "grad_norm": grad_norm, "zero_grad_skipped": skipped,
                "tokens": int(tokens), "teacher_route_flip_rate": flips / tokens,
            })

    n = len(scores)
    return {
        "step": step, "rollouts": n, "rollout_temperature": TEMPERATURE,
        "mixed_groups": len(groups), "optimizer_updates": len(epochs), "epochs": epochs,
        "rollout_pass_rate": sum(s[0] for s in scores) / n,
        "rollout_extraction_rate": sum(s[2] for s in scores) / n,
        "rollout_mean_tokens": int(masks.sum()) / n, "rollout_truncation_rate": int(trunc.sum()) / n,
        "rollout_outcomes": dict(Counter(s[1] for s in scores)),
        "tis_clip_frac": tis_clip, "teacher_route_flip_rate": 0.0 if epochs else None,
        "loss_ep1": epochs[0]["loss"] if epochs else None, "loss_ep2": epochs[1]["loss"] if epochs else None,
        "rollout_score_seconds": rollout_seconds, "seconds": time.monotonic() - started,
    }


def paired(evals):
    for evaluation in evals.values():
        counts = evaluation["success_counts"]
        if len(counts) != 64 or any(type(c) is not int or not 0 <= c <= K for c in counts):
            raise ValueError("invalid held-out solve counts")
    if len({item["ordered_cohort_sha256"] for item in evals.values()}) > 1:
        raise ValueError("held-out cohort changed across arms")
    if len(evals) < 2:
        return {}
    generator = random.Random(SEED)
    indices = torch.tensor([generator.choices(range(64), k=64) for _ in range(10_000)])
    output = {}
    for a, b in combinations((arm for arm in ARMS if arm in evals), 2):
        x, y = (torch.tensor(evals[arm]["success_counts"]) for arm in (a, b))
        pair = {}
        for endpoint, diffs in (("pass1", (x - y).double() / K),
                                ("pass4", (x > 0).double() - (y > 0).double())):
            draws = diffs[indices].mean(dim=1)
            low, high = draws.quantile(torch.tensor([0.025, 0.975], dtype=draws.dtype)).tolist()
            pair[endpoint] = {"delta": float(diffs.mean()), "ci95": [low, high],
                              "gained_problems": int((diffs > 0).sum()), "lost_problems": int((diffs < 0).sum())}
        output[f"{a} vs {b}"] = pair
    return output


def verify_base(evaluation):
    n, rows = 64, 64 * K
    if ((evaluation["problems"], evaluation["samples"]) != (n, rows)
            or (evaluation["pass1"] * rows, evaluation["pass4"] * n,
                evaluation["extractable"] * rows) != BASE_COUNTS):
        raise StudyStop("base_parity_mismatch")


def evaluate(model, routers, tokenizer, scorer, quant, held, **kwargs):
    with quant.active():
        result = eval_policy(model, routers, tokenizer, scorer, held, seed=SEED, **kwargs)
    result["temperature"] = TEMPERATURE
    return result


def arm_evaluation(name, learner, checkpoint, identity, training, evaluate_arm, out, commit):
    report = out / f"{name}.json"
    if report.exists():
        return json.loads(report.read_text())
    if not checkpoint.manifest.exists():
        if checkpoint.state.exists():
            raise StudyStop("incomplete_checkpoint")
        checkpoint.stage(learner, identity, training)
        commit()
    saved = checkpoint.restore(learner, identity)
    result = {"arm": name, "seed": SEED, **saved["training"], "evaluation": evaluate_arm()}
    write_report(out, report.name, result, reports=REPORTS)
    commit()
    return result


def execute(mount, source, weights, verifier_script, commit, started, hourly, reserve_usd, *, arms=ARMS):
    out, pending = (mount / name for name in ("reports", "learner"))
    out.mkdir(exist_ok=True)
    if not pending.exists():
        prepare(pending)
    evals, step_seconds = {}, []
    phase, arm, reason = "initializing", None, None

    def mark(state, **fields):
        nonlocal phase
        phase = state
        data = {"phase": state, "arm": arm, "completed": list(evals),
                "elapsed_seconds": time.monotonic() - started, **fields}
        write_report(out, "progress.json", data, reports=REPORTS)
        with (mount / "watch.log").open("ab") as log:
            log.write(json.dumps(data, allow_nan=False, separators=(",", ":")).encode() + b"\n")
        commit()
        print(json.dumps(data, allow_nan=False, separators=(",", ":")), flush=True)

    def time_gate(reserve):
        elapsed = time.monotonic() - started
        train_left = sum(name != "Base" for name in arms) * STEPS - len(step_seconds)
        train_mean = sum(step_seconds) / len(step_seconds) if step_seconds else 20
        eval_mean = sum(e["seconds"] for e in evals.values()) / len(evals) if evals else 60
        projected = elapsed + train_left * (train_mean + 2) + (len(arms) - len(evals)) * (eval_mean + 25)
        if (projected + 30) * hourly / 3600 + reserve_usd > CAP_USD:
            raise StudyStop("projected_cost_above_cap")
        if elapsed + reserve >= SOFT_STOP_SECONDS:
            raise StudyStop("time_reserve")

    spec = MODELS["qwen15_moe"]
    try:
        mark("verifying_inputs")
        with tempfile.TemporaryDirectory(prefix="study24-") as directory:
            inputs = Path(directory) / "inputs"
            inputs.mkdir(mode=0o700)
            for name in PINS:
                path = inputs / name
                shutil.copyfile(source / name, path)
                path.chmod(0o600)
            train_raw, held_raw = verify(inputs)
            with closing(DetailedVerifier(inputs, (source, inputs, pending), verifier_script)) as scorer:
                mark("loading_model")
                model, tokenizer, routers = make_policy(weights)
                learner, quant = MuonLearner(model), Quantizer(model)
                quant.prepare(SCHEME)
                train, held = tokenize(tokenizer, train_raw), tokenize(tokenizer, held_raw[:64])
                batches = [matched_order(train, step, seed=SEED) for step in range(1, STEPS + 1)]
                identity = {
                    "revision": spec["revision"], "pins": PINS, "seed": SEED, "steps": STEPS,
                    "cohort": hashlib.sha256(json_bytes([uid for uid, _ in held])).hexdigest(),
                    "batch_order": hashlib.sha256(json_bytes([[uid for uid, _ in b] for b in batches])).hexdigest(),
                    "code": {name: digest(HERE / name) for name in ("train_s24.py", "muon_learner_s24.py")},
                }
                eval_reserve = 120
                for arm in arms:
                    cfg = ARM_CONFIGS[arm]
                    checkpoint = Checkpoint(pending, arm)
                    report = out / f"{arm}.json"
                    routing_info = learner.configure(muon_lr=cfg["muon_lr"], freeze_shared=cfg["freeze_shared"])
                    training = None
                    if not report.exists() and not checkpoint.manifest.exists():
                        records, updates = [], 0
                        if arm != "Base":
                            torch.cuda.reset_peak_memory_stats()
                            mark("training")
                            for step, data in enumerate(batches, 1):
                                time_gate(eval_reserve + 30)
                                record = train_step(model, routers, tokenizer, scorer, learner, quant, data, step)
                                updates += record["optimizer_updates"]
                                record["optimizer_updates"] = updates
                                records.append(record)
                                step_seconds.append(record["seconds"])
                                mark("training", step=step, telemetry=record)
                        diag = learner.displacement_and_freeze_report()
                        if not diag["frozen_routed_sha256"]["pass"] or not diag["frozen_shared_sha256"]["pass"]:
                            raise StudyStop("frozen_weight_gate_failed")
                        training = {
                            "steps": records, "optimizer_updates": updates, "scheme": SCHEME,
                            "arm_config": cfg, "optimizer_routing": routing_info,
                            "displacement_and_freeze": diag,
                            "batch_order_sha256": identity["batch_order"],
                            "total_mixed_groups": sum(row["mixed_groups"] for row in records),
                            "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                        }
                    time_gate(eval_reserve)
                    mark("evaluating")
                    result = arm_evaluation(arm, learner, checkpoint, identity | {"arm": arm}, training,
                                            lambda: evaluate(model, routers, tokenizer, scorer, quant, held), out, commit)
                    evals[arm] = result["evaluation"]
                    if training is None:
                        step_seconds.extend(row["seconds"] for row in result["steps"])
                    if arm == "Base":
                        verify_base(evals[arm])
                    mark("arm_done", evaluation_seconds=evals[arm]["seconds"])
                    checkpoint.state.unlink(missing_ok=True)
                    checkpoint.manifest.unlink(missing_ok=True)
                    commit()
                    eval_reserve = max(eval_reserve, 1.5 * evals[arm]["seconds"] + 30)
        mark("complete")
    except StudyStop as exc:
        reason = str(exc)
        mark("stopped", reason=reason)
    except Exception as exc:
        reason = type(exc).__name__
        mark("error", reason=reason)
        raise
    finally:
        write_report(out, "paired.json", paired(evals), reports=REPORTS)
        write_report(out, "run.json", {"phase": phase, "reason": reason, "completed": list(evals), "seed": SEED,
                                       "revision": spec["revision"], "model": spec["repo"],
                                       "elapsed_seconds": time.monotonic() - started}, reports=REPORTS)
        seal_harvest(out, create=True)
        commit()
    return {"phase": phase, "completed": list(evals), "reason": reason}


def seal_harvest(out, *, create=False):
    manifest = out / MANIFEST
    files = sorted(path for path in out.iterdir() if path.name != MANIFEST)
    with tempfile.TemporaryDirectory() as temp:
        for path in files:
            if path.name not in REPORTS or path.is_symlink() or not path.is_file() or path.stat().st_nlink != 1:
                raise ValueError("unexpected file in harvested reports")
            shutil.copyfile(path, Path(temp) / path.name)
        validate_harvest(Path(temp), reports=REPORTS)
    contents = "".join(f"{digest(path)}  {path.name}\n" for path in files)
    if create:
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as pending:
            pending.write(contents.encode())
        Path(pending.name).replace(manifest)
    elif (manifest.is_symlink() or not manifest.is_file() or manifest.stat().st_nlink != 1
          or manifest.read_text() != contents):
        raise ValueError("remote manifest mismatch")
    return contents
