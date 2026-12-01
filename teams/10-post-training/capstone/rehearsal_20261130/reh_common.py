"""Shared pins, arm table, RL settings, hashing and small helpers for the 30 Nov 2026 TSAI rehearsal (Lab 5, Team 10).

Surrogate models only (Qwen2.5-0.5B base, SmolLM2-135M for the CPU dry run, a 10.5M Team 5 stand-in). Nothing here is a
capstone setting. Every value that ran is in ARMS, SFT_COMMON, RL_TRAIN and PARTC below; collect.py prints them.
"""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
TEAM = HERE.parents[1]
REPO = TEAM.parents[1]
PY = sys.executable

PINS = {
    "qwen": ("Qwen/Qwen2.5-0.5B", "060db6499f32faf8b98477b0a26969ef7d8b9987", "model"),
    "smollm2": ("HuggingFaceTB/SmolLM2-135M", "93efa2f097d58c2a74874c7e644dbc9b0cee75a2", "model"),
    "dolly": ("databricks/databricks-dolly-15k", "bdd27f4d94b9c1f951818a7da7fd7aeea5dbff1a", "dataset"),
    "gsm": ("allenai/RLVR-GSM", "b14884519de816306cf8ce7fc74547284b9ac548", "dataset"),
}
PROFILE_OF = {"qwen": "qwen3", "smollm2": "smollm2"}
DOLLY_TEST, DOLLY_DEV = 200, 200
TEST_SALT, DEV_SALT = "g10-dolly-test", "g10-reh-dolly-dev"
GSM_HELDOUT, GSM_EVAL = 256, 128
MAX_TOKENS = 1024
GEN_PROMPT_MAX, GEN_LIMIT, GEN_TOTAL = 384, 200, 640
EFFORT = "1k"
STOP_TOKEN = "<|im_end|>"

# Part A, prereg 5.4. "rate" None = the method's selected rate (dev NLL, selection.json).
SFT_COMMON = {"steps": 120, "batch_target_tokens": 2000, "max_tokens": MAX_TOKENS, "micro_tokens": 4096, "warmup": 10,
              "min_lr_ratio": 0.1, "clip": 1.0, "wd": 0.0, "seed": 1, "log_every": 1}
LORA = {"lora_r": 16, "lora_alpha": 32}
DT = {"dt_targets": "gate", "dt_eta": 0.00048828125, "dt_alpha_start": 100, "dt_alpha_end": 1000, "dt_lambda": 1e-5,
      "dt_prior_strength": 3.0, "dt_calib_rows": 64}
ARMS = {
    "A0": {"method": None, "role": "base model, evaluation only"},
    "A1": {"method": "full", "lr": 3e-5, "role": "core"},
    "A2": {"method": "full", "lr": 1e-4, "role": "core"},
    "A3": {"method": "lora", "lr": 3e-4, "markers": True, "role": "core"},
    "A4": {"method": "lora", "lr": 1e-3, "markers": True, "role": "core"},
    "A5": {"method": "dt", "lr": 5e-4, "markers": True, "role": "core; selected DT arm is the RL input"},
    "A6": {"method": "dt", "lr": 2e-3, "markers": True, "role": "core; selected DT arm is the RL input"},
    "A7": {"method": "markers", "markers": True, "role": "floor arm (marker rows only)"},
    "A8": {"method": "dt", "lr": None, "markers": False, "role": "control: DT without marker rows, selected DT rate"},
    "A9": {"method": "lora", "lr": None, "markers": False, "role": "control: LoRA without marker rows, selected rate"},
}
MARKER_LR = 1e-4
RATE_PAIRS = {"full": ("A1", "A2"), "lora": ("A3", "A4"), "dt": ("A5", "A6")}
KILL_ARMS = {"save_every": 40, "kill_after_state_step": 80}  # the selected full FT and LoRA arms, killed and resumed

# Part B, prereg 5.6 (rl-loop/train.py `train:` block; paths are added by run_rl.py)
RL_TRAIN = {"algo": "objective_v1", "steps": 12, "prompts_per_step": 16, "k": 8, "max_new": 256, "temperature": 1.0,
            "lr": 1.0e-5, "ppo_epochs": 1, "kl_coef": 0.0, "grad_clip": 1.0, "weight_decay": 0.0, "tr_epsilon": 0.2,
            "fp32_master": True, "autocast": "bf16", "trainable": [r"^model\.layers\."], "sampler": "hf_batch",
            "sampler_max_rows": 128, "micro_rows": 8, "eval_every": 6, "eval_k": 4, "logprob_gate": True,
            "time_sync": True, "screen": {"n": 192, "k": 8, "min_mixed": 8, "max_truncated": 0.9}, "state_every": 6,
            "save_trainable_dtype": "float32"}
RL_SEED = 1234
B1_KILL_AFTER_STEP = 7

# Part C, prereg 5.7 and brief section 6
PARTC = {
    "standin_steps": 40,
    "sft_common": ["--drop-over-block", "--steps", "60", "--batch", "16", "--micro-tokens", "2048", "--warmup", "10",
                   "--log-every", "1", "--log-routing", "--gen-limit", "16", "--gen-max-new", "48", "--seed", "1"],
    "arms": {
        "full": ["--method", "full", "--lr", "1e-4"],
        "lora": ["--method", "lora", "--lr", "1e-3", "--lora-r", "16", "--lora-alpha", "32", "--marker-rows",
                 "--marker-lr", "1e-2"],
        "dt": ["--method", "dt", "--lr", "5e-4", "--dt-targets", "g5_gate", "--dt-eta", "0.00048828125",
               "--dt-alpha-start", "100", "--dt-alpha-end", "1000", "--dt-lambda", "1e-5", "--dt-prior-strength", "3.0",
               "--dt-unseen", "keep", "--marker-rows", "--marker-lr", "1e-2"],
    },
    "rl_task": {"kind": "toy", "rule": "even", "vocab": 131072, "prompt_len": 8, "n_train": 256, "n_heldout": 64,
                "seed": 7},
    "rl_train": {"steps": 40, "lr": 1.0e-3, "max_new": 2, "prompts_per_step": 16, "k": 8, "eval_every": 10,
                 "eval_k": 4, "sampler": "g5_batch", "micro_rows": 8, "state_every": 10},
    "rl_pause_at": 20,
}


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def feature_problems(team: Path = TEAM) -> list[str]:
    """What this harness needs from main (#195 to #198 via #1022): empty when every feature is present."""
    out = []
    train_py = team / "rl-loop" / "train.py"
    policy_py = team / "rl-loop" / "policy.py"
    if not train_py.is_file() or "def stop_id" not in train_py.read_text(encoding="utf-8"):
        out.append("rl-loop/train.py has no stop_id (model.stop_token)")
    if not policy_py.is_file() or "def neutral_generate_kwargs" not in policy_py.read_text(encoding="utf-8"):
        out.append("rl-loop/policy.py has no neutral_generate_kwargs")
    if not (team / "capstone" / "kaggle_e2e" / "stage.py").is_file():
        out.append("capstone/kaggle_e2e/stage.py is missing")
    return out


def require_features() -> None:
    bad = feature_problems()
    if bad:
        raise SystemExit("this harness needs main at or after #1022: " + "; ".join(bad))


def stage():
    require_features()
    return load_module("g10_kaggle_stage", TEAM / "capstone" / "kaggle_e2e" / "stage.py")


def run(cmd: list[str], log: Path, env: dict | None = None, timeout: float | None = None, check: bool = True) -> dict:
    """Run one command with its exact text logged; output appended to `log`. Returns rc and seconds."""
    log.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    with open(log, "a") as f:
        f.write(f"\n$ {' '.join(cmd)}\n")
        f.flush()
        proc = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT, env={**os.environ, **(env or {})},
                              timeout=timeout, check=False)
    rec = {"cmd": cmd, "rc": proc.returncode, "seconds": round(time.time() - t0, 1)}
    if check and proc.returncode:
        tail = log.read_text(errors="replace").splitlines()[-30:]
        raise RuntimeError(f"exit {proc.returncode}: {' '.join(cmd[:4])} ...\n" + "\n".join(tail))
    return rec


def write_json(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(x) for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip()]


def write_sha256sums(folder: Path, names: list[str], out_name: str = "SHA256SUMS") -> Path:
    """`shasum -a 256` format: '<hex>  <name>' per line, names relative to `folder`."""
    lines = [f"{sha256_file(folder / n)}  {n}\n" for n in sorted(names)]
    p = folder / out_name
    p.write_text("".join(lines))
    return p


def check_sha256sums(folder: Path, name: str = "SHA256SUMS") -> list[str]:
    """Names whose hash differs or that are missing; empty when every line checks."""
    bad = []
    for line in (folder / name).read_text().splitlines():
        if not line.strip():
            continue
        want, fname = line.split(None, 1)
        fname = fname.strip().lstrip("*")
        p = folder / fname
        if not p.is_file() or sha256_file(p) != want:
            bad.append(fname)
    return bad


def resume_verdict(unbroken: list[float], resumed: list[float], kill_step: int,
                   state_equal: bool | None = None) -> dict:
    """C-A6: EXACT (every loss and the final state equal), WITHIN_RUN_NOISE (largest difference after the kill at most
    3x the largest before it, both nonzero), else RESUME_DIVERGES. Steps are 1-based; kill_step is the last saved step."""
    if len(unbroken) != len(resumed):
        return {"verdict": "RESUME_DIVERGES", "reason": f"lengths {len(unbroken)} vs {len(resumed)}"}
    diffs = [abs(a - b) for a, b in zip(unbroken, resumed)]
    before, after = diffs[:kill_step], diffs[kill_step:]
    mb, ma = max(before, default=0.0), max(after, default=0.0)
    rec = {"max_diff_before_kill": mb, "max_diff_after_kill": ma, "state_equal": state_equal, "kill_step": kill_step}
    if mb == 0.0 and ma == 0.0 and state_equal is True:
        return {**rec, "verdict": "EXACT"}
    if mb > 0.0 and ma > 0.0 and ma <= 3 * mb:
        return {**rec, "verdict": "WITHIN_RUN_NOISE"}
    return {**rec, "verdict": "RESUME_DIVERGES"}


def select_rate(dev_reports: dict[str, dict]) -> dict:
    """C-A9: per method, the arm of RATE_PAIRS with the lower dev NLL (nats per target token). Every report must be a
    dev evaluation (split 'dev'); a test report raises, so the choice cannot see test rows."""
    for arm, rep in dev_reports.items():
        if rep.get("split") != "dev":
            raise ValueError(f"{arm}: selection reads dev reports only, got split {rep.get('split')!r}")
    out = {}
    for method, (a, b) in RATE_PAIRS.items():
        have = [x for x in (a, b) if x in dev_reports]
        if not have:
            continue
        nll = {x: dev_reports[x]["target_bpb"]["nats_per_target_token"] for x in have}
        pick = min(have, key=lambda x: (nll[x], x))
        out[method] = {"arm": pick, "lr": ARMS[pick]["lr"], "dev_nats_per_target_token": nll,
                       "dev_split_sha256": {x: dev_reports[x].get("split_file_sha256") for x in have}}
    return out


def shingles(text: str, n: int = 8) -> set[str]:
    words = text.split()
    return {" ".join(words[i:i + n]) for i in range(len(words) - n + 1)}


def leak_scan(files: list[Path], private: set[str], n: int = 8) -> dict:
    """C-X2: 8-word shingles of every staged file against the shingles of private rows; {file: hits} for files with hits."""
    hits = {}
    for f in files:
        try:
            text = Path(f).read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        k = len(shingles(text, n) & private)
        if k:
            hits[str(f)] = k
    return {"files": len(files), "private_shingles": len(private), "hits": hits, "pass": not hits}


def ist() -> str:
    return subprocess.run(["date", "+%Y-%m-%d %H:%M:%S %Z"], env={**os.environ, "TZ": "Asia/Kolkata"},
                          capture_output=True, text=True).stdout.strip()
