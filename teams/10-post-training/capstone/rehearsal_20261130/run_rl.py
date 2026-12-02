"""Part B: the RL input folder, the RL calls with a weight-hash check before each, the kill and the resume, the final
model (prereg 5.5 items 2-3, 5.6; defects B4, B5, B6).

    python run_rl.py rl-input --arm-dir W/sft/A5 [--canary W/keep_canary/dt] --prep W/prep --out W/rl_in/A5
    python run_rl.py run --name B1 --rl-in W/rl_in/A5 --canary W/keep_canary/dt --prep W/prep --out W/rl/B1 \
        --device cuda [--kill-after-step 7 | --pause-at N] [--no-keep-zero --log-zero-share] [--train JSON]
    python run_rl.py swap-test --rl-in W/rl_in/A5 --other W/src/model/model.safetensors --prep W/prep --out W/rl/C_B8

rl-input copies the saved model folder, installs G10's chat template (kaggle_e2e/stage.py install_template) and a
neutral generation_config.json, and checks: weight file hash unchanged (= canary), the stop id is <|im_end|>, and the
prompt ids the RL loop builds equal the SFT rows' prompt ids (L5). model.init_state is not used (B4: a tied-head model
saved by save_pretrained cannot load strictly), so the weights are bound by this driver: the file hash is checked
before every trainer call and the folder is read-only in between (B5).
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

TRAIN_PY = C.TEAM / "rl-loop" / "train.py"


def set_readonly(folder: Path, ro: bool) -> None:
    for p in [*folder.iterdir(), folder]:
        mode = p.stat().st_mode
        p.chmod(mode & ~(stat.S_IWUSR | stat.S_IWGRP | stat.S_IWOTH) if ro else mode | stat.S_IWUSR)


def prompt_parity_installed(model_dir: Path, rows: list[dict], limit: int = 300) -> dict:
    """L5 as the RL loop renders: the folder's own chat template (tasks.RewardEnvTask), effort 1k."""
    from transformers import AutoTokenizer  # noqa: PLC0415

    render = C.load_module("g10_render_reh", C.TEAM / "chat-format" / "render.py")
    tok = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    bad = 0
    for r in rows[:limit]:
        user = next(m["content"] for m in render.parse(r["text"])["messages"] if m["role"] == "user")
        ids = tok.apply_chat_template([{"role": "user", "content": user}], add_generation_prompt=True, tokenize=True,
                                      effort=C.EFFORT)
        ids = list(ids["input_ids"] if hasattr(ids, "keys") else ids)
        bad += ids != r["input_ids"][:r["prompt_len"]]
    return {"checked": min(limit, len(rows)), "mismatch": bad}


def cmd_rl_input(a) -> int:
    st = C.stage()
    src = a.arm_dir / "model"
    out = a.out
    if out.exists():
        set_readonly(out, False)
        shutil.rmtree(out)
    out.mkdir(parents=True)
    for f in src.iterdir():
        if f.is_file():
            shutil.copyfile(f, out / f.name)
    st.install_template(out)
    gc_path = out / "generation_config.json"
    gc = json.loads(gc_path.read_text()) if gc_path.exists() else {}
    removed = {k: gc.pop(k) for k in ("repetition_penalty", "no_repeat_ngram_size", "top_p", "top_k", "temperature")
               if k in gc}
    gc["do_sample"] = False
    gc_path.write_text(json.dumps(gc, indent=1))
    w = C.sha256_file(out / "model.safetensors")
    want = C.sha256_file(a.canary / "model.safetensors") if a.canary else C.sha256_file(src / "model.safetensors")
    from transformers import AutoTokenizer  # noqa: PLC0415
    tok = AutoTokenizer.from_pretrained(str(out), local_files_only=True)
    stop_ids = tok.encode(C.STOP_TOKEN, add_special_tokens=False)
    retok = C.load_module("g10_bench_retok", C.TEAM / "sft" / "bench" / "retok.py")
    rows = C.read_jsonl(a.prep / "sft_train.tok.jsonl")
    parity = prompt_parity_installed(out, rows)
    rec = {"arm": a.arm_dir.name, "model_safetensors_sha256": w, "expected_sha256": want, "hash_equal": w == want,
           "stop_token_ids": stop_ids, "im_end_id": retok.IM_END_ID, "stop_ok": stop_ids == [retok.IM_END_ID],
           "generation_config_removed": removed, "template_installed": True, "L5": parity,
           "pass": w == want and stop_ids == [retok.IM_END_ID] and parity["mismatch"] == 0}
    C.write_json(out.parent / f"{out.name}.rl_input.json", rec)
    set_readonly(out, True)
    print(json.dumps({k: rec[k] for k in ("arm", "hash_equal", "stop_ok", "L5", "pass")}))
    if not rec["pass"]:
        raise SystemExit("STOP_PARITY: RL input folder check failed " + json.dumps(rec))
    return 0


def rl_config(a, out: Path) -> dict:
    train = copy.deepcopy(C.RL_TRAIN)
    train.update(state_dir=str(out / "rl_state"), save_trainable=str(out / "trainable_fp32.pt"))
    if not a.device.startswith("cuda"):
        train.pop("autocast", None)
    if a.canary and not a.no_keep_zero:
        kz = C.load_module("g10_keep_zero_reh", C.TEAM / "rl-loop" / "keep_zero.py")
        _, dig = kz.load_masks_with_digests(a.canary / "dt_keep_masks.bin")
        train["keep_zero"] = {"path": str(a.canary / "dt_keep_masks.bin"), "sha256": dig["sha256"],
                              "metadata_sha256": dig["metadata_sha256"], "enforce": False}
    if a.log_zero_share:
        train["log_zero_share"] = True
    for k, v in json.loads(a.train or "{}").items():
        if v is None:
            train.pop(k, None)
        else:
            train[k] = v
    task = {"kind": "math", "tasks": str(a.prep / "gsm_tasks.jsonl"),
            "train_ids": str(a.train_ids or a.prep / "gsm_train_ids.txt"),
            "heldout_ids": str(a.heldout_ids or a.prep / "gsm_heldout_ids.txt"), "instruction_file": None,
            "chat_template_kwargs": {"effort": C.EFFORT}}
    if a.toy:  # amendment A3 (prereg 9): guaranteed mixed groups, a real reward, no skill; named as such
        vocab = json.loads((a.rl_in / "config.json").read_text())["vocab_size"]
        task = {"kind": "toy", "rule": "even", "vocab": vocab, "prompt_len": 8, "n_train": 256, "n_heldout": 64,
                "seed": 7}
    return {"seed": C.RL_SEED, "device": a.device, "out_dir": str(out),
            "model": {"kind": "hf", "path": str(a.rl_in), "dtype": "float32", "stop_at_eos": True,
                      "stop_token": C.STOP_TOKEN, "dense": True}, "task": task, "train": train}


def expected_hash(rl_in: Path) -> str:
    return json.loads((rl_in.parent / f"{rl_in.name}.rl_input.json").read_text())["model_safetensors_sha256"]


def bound_call(cfg_path: Path, rl_in: Path, log: Path, kill_after: int | None = None, prekill: Path | None = None,
               extra_env: dict | None = None) -> dict:
    """Refuse when the weight file is not the one the RL input was built from; run the trainer in its own process
    group; optionally SIGKILL the group when the metrics row of step kill_after is printed (copies saved first)."""
    got, want = C.sha256_file(rl_in / "model.safetensors"), expected_hash(rl_in)
    if got != want:
        raise SystemExit(f"CONTENT_BINDING: {rl_in}/model.safetensors sha256 {got} != {want}; refusing to call the trainer")
    set_readonly(rl_in, True)
    t0 = time.time()
    cmd = [C.PY, str(TRAIN_PY), "--config", str(cfg_path)]
    out = Path(json.loads(json.dumps(__import__("yaml").safe_load(cfg_path.read_text())))["out_dir"])
    killed = None
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                                start_new_session=True, env={**os.environ, **(extra_env or {})})
        for line in proc.stdout:
            f.write(line)
            f.flush()
            if kill_after is not None and line.startswith("{") and '"train_reward"' in line:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if row.get("step") == kill_after:
                    prekill.mkdir(parents=True, exist_ok=True)
                    for n in ("metrics.jsonl", "evals.jsonl"):
                        if (out / n).exists():
                            shutil.copyfile(out / n, prekill / n)
                    (prekill / "killed_row.json").write_text(json.dumps(row))
                    os.killpg(proc.pid, signal.SIGKILL)
                    killed = {"step": kill_after, "at_unix": time.time()}
                    break
        rc = proc.wait()
    rec = {"cmd": cmd, "rc": rc, "seconds": round(time.time() - t0, 1), "weights_sha256": got, "killed": killed}
    if killed:
        latest = out / "rl_state" / "LATEST.json"
        rec["latest_state_after_kill"] = json.loads(latest.read_text()) if latest.exists() else None
    return rec


def cmd_run(a) -> int:
    import yaml  # noqa: PLC0415

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = rl_config(a, out)
    log = out / "train.log"
    calls = []
    if a.pause_at:
        c1 = copy.deepcopy(cfg)
        c1["train"]["max_steps_this_call"] = a.pause_at
        (out / "config_call1.yaml").write_text(yaml.safe_dump(c1, sort_keys=False))
        calls.append({"role": "paused", **bound_call(out / "config_call1.yaml", a.rl_in, log)})
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    if a.kill_after_step:
        r = bound_call(out / "config.yaml", a.rl_in, log, kill_after=a.kill_after_step, prekill=out / "prekill")
        calls.append({"role": "killed", **r})
        if not r["killed"]:
            C.write_json(out / "rl_run.json", {"name": a.name, "calls": calls})
            raise SystemExit(f"{a.name}: the kill at step {a.kill_after_step} did not happen (rc {r['rc']})")
    n0 = len(log.read_text().splitlines()) if log.exists() else 0
    r = bound_call(out / "config.yaml", a.rl_in, log)
    calls.append({"role": "final", **r})
    tail = log.read_text().splitlines()[n0:]
    resumed = [json.loads(x) for x in tail if x.startswith('{"resumed_from"')]
    rec = {"name": a.name, "calls": calls, "resumed": resumed[0] if resumed else None,
           "rl_input": json.loads((a.rl_in.parent / f"{a.rl_in.name}.rl_input.json").read_text())}
    summ = out / "summary.json"
    status = None
    if summ.exists():  # without train.state_dir the trainer writes no status key for a finished run
        sj = json.loads(summ.read_text())
        status = sj.get("status") or ("COMPLETE" if "heldout_reward_end" in sj else None)
    rec["status"] = status
    if r["rc"] not in (0, 4) or status is None:
        C.write_json(out / "rl_run.json", rec)
        raise SystemExit(f"{a.name}: trainer exit {r['rc']}, status {status}")
    if (out / "trainable_fp32.pt").exists() and status == "COMPLETE":
        st = C.stage()
        set_readonly(a.rl_in, True)
        st.build_final_model(a.rl_in, out / "trainable_fp32.pt", out / "final_model")
        rec["final_model_sha256"] = C.sha256_file(out / "final_model" / "model.safetensors")
    C.write_json(out / "rl_run.json", rec)
    print(json.dumps({"name": a.name, "status": status, "resumed": rec["resumed"],
                      "seconds": sum(c["seconds"] for c in calls)}))
    return 0


def cmd_swap(a) -> int:
    """C-B8 on CPU: a paused run, then the weight file is replaced. The driver refuses; the trainer alone continues."""
    import yaml  # noqa: PLC0415

    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    cfg = rl_config(a, out)
    c1 = copy.deepcopy(cfg)
    c1["train"]["max_steps_this_call"] = a.pause_at or 1
    (out / "config_call1.yaml").write_text(yaml.safe_dump(c1, sort_keys=False))
    (out / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    log = out / "train.log"
    rec = {"call1": bound_call(out / "config_call1.yaml", a.rl_in, log), "cases": {}}
    original = C.sha256_file(a.rl_in / "model.safetensors")
    backup = out / "_original_model.safetensors"
    shutil.copyfile(a.rl_in / "model.safetensors", backup)
    from safetensors.torch import load_file, save_file  # noqa: PLC0415
    sd = load_file(str(backup))
    emb = next(k for k in sd if k.endswith("embed_tokens.weight"))
    sd[emb] = sd[emb] + 1e-3  # every DT-deleted entry stays exactly 0: only the frozen embedding differs
    pert = out / "_embed_perturbed.safetensors"
    save_file(sd, str(pert), metadata={"format": "pt"})
    del sd
    for case, other in (("other_weights", a.other), ("embedding_perturbed_mask_consistent", pert)):
        if other is None:
            continue
        rec["cases"][case] = swap_case(a, out, log, backup, Path(other), original)
    pert.unlink()
    backup.unlink()
    rec["driver"] = {"refused": all(c["driver"]["refused"] for c in rec["cases"].values())}
    rec["trainer_alone"] = rec["cases"].get("embedding_perturbed_mask_consistent", {}).get("trainer_alone")
    rec["restored_sha256_equal"] = C.sha256_file(a.rl_in / "model.safetensors") == original
    C.write_json(out / "swap_test.json", rec)
    print(json.dumps({c: {"driver_refused": v["driver"]["refused"],
                          "trainer_alone_continued": v["trainer_alone"]["continued_on_swapped_weights"]}
                      for c, v in rec["cases"].items()}))
    return 0


def swap_case(a, out: Path, log: Path, backup: Path, other: Path, original: str) -> dict:
    """Swap `other` in, call through the driver (must refuse), then run the trainer alone; restore the original."""
    rec = {}
    st = out / "rl_state"
    keep = out / "_state_backup"
    if keep.exists():
        shutil.rmtree(keep)
    shutil.copytree(st, keep)  # each case continues from the same paused state
    set_readonly(a.rl_in, False)
    shutil.copyfile(other, a.rl_in / "model.safetensors")
    try:
        try:
            bound_call(out / "config.yaml", a.rl_in, log)
            rec["driver"] = {"refused": False}
        except SystemExit as exc:
            rec["driver"] = {"refused": True, "message": str(exc)[:200]}
        n0 = len(log.read_text().splitlines())
        r = subprocess.run([C.PY, str(TRAIN_PY), "--config", str(out / "config.yaml")], capture_output=True, text=True)
        log.open("a").write(r.stdout + r.stderr)
        tail = (r.stdout or "").splitlines()
        rec["trainer_alone"] = {"rc": r.returncode,
                                "resumed": next((json.loads(x) for x in tail if x.startswith('{"resumed_from"')), None),
                                "error_tail": (r.stderr or "")[-300:] if r.returncode else None,
                                "swapped_sha256": C.sha256_file(a.rl_in / "model.safetensors"),
                                "original_sha256": original}
        rec["trainer_alone"]["continued_on_swapped_weights"] = bool(rec["trainer_alone"]["resumed"]) and r.returncode in (0, 4)
        del n0
    finally:
        shutil.copyfile(backup, a.rl_in / "model.safetensors")
        set_readonly(a.rl_in, True)
        shutil.rmtree(st, ignore_errors=True)
        shutil.copytree(keep, st)
        shutil.rmtree(keep)
        for n in ("summary.json", "trainable_fp32.pt"):
            (out / n).unlink(missing_ok=True)
    rec["restored"] = C.sha256_file(a.rl_in / "model.safetensors") == original
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    i = sub.add_parser("rl-input")
    i.add_argument("--arm-dir", type=Path, required=True)
    i.add_argument("--canary", type=Path)
    i.add_argument("--prep", type=Path, required=True)
    i.add_argument("--out", type=Path, required=True)
    for name in ("run", "swap-test"):
        r = sub.add_parser(name)
        r.add_argument("--name", default=name)
        r.add_argument("--rl-in", type=Path, required=True)
        r.add_argument("--canary", type=Path)
        r.add_argument("--prep", type=Path, required=True)
        r.add_argument("--out", type=Path, required=True)
        r.add_argument("--device", default="cuda")
        r.add_argument("--kill-after-step", type=int)
        r.add_argument("--pause-at", type=int)
        r.add_argument("--no-keep-zero", action="store_true")
        r.add_argument("--log-zero-share", action="store_true")
        r.add_argument("--train", help="JSON merged into the train block (null removes a key)")
        r.add_argument("--train-ids", type=Path)
        r.add_argument("--heldout-ids", type=Path)
        r.add_argument("--other", type=Path, help="swap-test: the weight file swapped in")
        r.add_argument("--toy", action="store_true", help="task: toy rule even (amendment A3 / CPU dry run)")
    a = ap.parse_args(argv)
    return {"rl-input": cmd_rl_input, "run": cmd_run, "swap-test": cmd_swap}[a.cmd](a)


if __name__ == "__main__":
    raise SystemExit(main())
