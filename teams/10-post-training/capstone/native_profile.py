"""Final-native post-training throughput profile (V3-PT-010): the record, its validation, and the matrix of EXISTING supported controls to measure.

A profile is measured on the actual model and device: valid and head vocabulary, model shape, compute and storage dtype, context, prompt and
action lengths, groups, decoder, verifier and optimizer, the phase seconds (warmup/compilation, sampling, verifier, rescoring, update, restart:
none may be dropped), accepted target tokens, complete updates, and peak memory. Rates are computed from the measured seconds. An extrapolation
or a product of component speedups is refused. Nothing here runs a model: the command plan below is what is run once the final checkpoint exists.

    python native_profile.py plan --dictionary-dir DIR --encoder FILE --out DIR
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

PHASES = ("warmup", "sample", "verify", "rescore", "update", "restart")
REQUIRED = ("valid_vocab_size", "head_vocab_size", "model", "compute_dtype", "storage_dtype", "context", "prompt_tokens", "action_tokens", "groups", "k",
            "decoder", "verifier", "optimizer", "device", "phases_s", "accepted_target_tokens", "updates", "peak_memory_gib")
DECODERS = ("policy", "g5_batch")


class ProfileError(ValueError):
    pass


def head_logits_gib(positions: int, head_vocab: int, bytes_per: int) -> float:
    """Memory of one logits tensor over `positions` positions at the head width (arithmetic, not a measured peak)."""
    return positions * head_vocab * bytes_per / 2**30


def build_profile(raw: dict) -> dict:
    for key in REQUIRED:
        if key not in raw or raw[key] is None:
            raise ProfileError(f"{key} is required")
    if "extrapolated_from" in raw or raw.get("measured") is False:
        raise ProfileError("a profile is measured on the chosen model and device; an extrapolation (for example from the B5 proxy) is not one")
    if not 0 < raw["valid_vocab_size"] <= raw["head_vocab_size"] or raw["valid_vocab_size"] == raw["head_vocab_size"]:
        raise ProfileError("valid_vocab_size must be below head_vocab_size (the padded-only columns exist) and positive")
    if raw["decoder"] not in DECODERS:
        raise ProfileError(f"decoder must be one of {DECODERS}")
    if raw["prompt_tokens"] + raw["action_tokens"] > raw["context"]:
        raise ProfileError("prompt_tokens + action_tokens exceed the context")
    for key in ("updates", "accepted_target_tokens"):
        if not isinstance(raw[key], int) or isinstance(raw[key], bool) or raw[key] <= 0:
            raise ProfileError(f"{key} must be a positive integer")
    if not isinstance(raw["peak_memory_gib"], (int, float)) or raw["peak_memory_gib"] <= 0:
        raise ProfileError("peak_memory_gib must be a positive measured number")
    phases = raw["phases_s"]
    for ph in PHASES:
        if ph not in phases:
            raise ProfileError(f"phases_s.{ph} is required: warmup, verifier, rescoring and restart costs stay visible")
        if not isinstance(phases[ph], (int, float)) or phases[ph] < 0:
            raise ProfileError(f"phases_s.{ph} must be a non-negative number of seconds")
    paid = float(sum(phases[p] for p in PHASES))
    if paid <= 0:
        raise ProfileError("no paid seconds were measured")
    return {**raw, "measured": True, "paid_seconds": paid, "accepted_tokens_per_paid_second": raw["accepted_target_tokens"] / paid,
            "updates_per_paid_second": raw["updates"] / paid,
            "head_logits_gib_1024": head_logits_gib(1024, raw["head_vocab_size"], 4)}


def matrix() -> list[dict]:
    """The small matrix of the existing supported controls: policy versus g5_batch, bounded sampler rows, micro rows and head checkpointing."""
    out = []
    for dec, rows, micro, ck in itertools.product(DECODERS, (32, 128), (1, 4), (False, True)):
        if dec == "policy" and rows != 128:
            continue          # sampler_max_rows only bounds g5_batch
        out.append({"decoder": dec, "sampler_max_rows": rows, "micro_rows": micro, "head_checkpoint": ck})
    return out


def plan_commands(dictionary_dir: str, encoder: str, out: str, extra: str = "") -> list[str]:
    cmds = []
    for i, c in enumerate(matrix()):
        cmds.append(f"python capstone/rl_job_v1.py --native-config native.yaml --sampler {c['decoder']} --sampler-max-rows {c['sampler_max_rows']} "
                    f"--micro-rows {c['micro_rows']}" + (" --head-checkpoint" if c["head_checkpoint"] else "") +
                    f" --out {out}/cell{i:02d} {extra}".rstrip() + f"   # native.yaml: dictionary_dir {dictionary_dir}, encoder {encoder}")
    return cmds


def blockers(model_checkpoint, dictionary_dir, encoder) -> list[str]:
    out = []
    if not model_checkpoint or not Path(model_checkpoint).is_file():
        out.append("final model checkpoint")
    if not Path(dictionary_dir).is_dir() or not any(Path(dictionary_dir).glob("MANIFEST.json")):
        out.append("dictionary_dir contents (MANIFEST.json)")
    if not Path(encoder).is_file():
        out.append("encoder binary")
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan")
    p.add_argument("--dictionary-dir", required=True)
    p.add_argument("--encoder", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model-checkpoint")
    a = ap.parse_args(argv)
    b = blockers(a.model_checkpoint, a.dictionary_dir, a.encoder)
    print(json.dumps({"blockers": b, "commands": plan_commands(a.dictionary_dir, a.encoder, a.out)}, indent=1))
    return 2 if b else 0


if __name__ == "__main__":
    sys.exit(main())
