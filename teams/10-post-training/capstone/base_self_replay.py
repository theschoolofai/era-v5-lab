"""Offline zero-memory Base Self-Replay generator and SFT JSONL mixer for Team 5 / G10 models.

Generates marker-free continuations directly from a frozen base checkpoint (default T=1.0, top_p=1.0,
top_k=0) and interleaves them deterministically into a legacy `sft_g5.py` training JSONL stream.
Training standard causal NLL on these rows adds no extra reference-model memory, no extra optimizer
state, and no external data during Muon-only SFT.

Default prefixes alternate the adapter's BOS and end-of-sequence IDs. This is
a replay mixture. The DR2 pretraining loader used BOS at document starts.
Earlier study scripts used a different second prefix. Do not pool their results
with a new run without checking the IDs and sampling policy.

Usage:
    python capstone/base_self_replay.py \
        --adapter-config <run_folder/adapter.yaml> \
        --chat-train <a4_train.jsonl> \
        --out <output_dir> \
        --replay-frac 0.05 \
        --seq-len 512 \
        --seed 29000
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import sys
import time
import warnings
from collections.abc import Iterable, Sequence
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
TEAM10 = HERE.parent
for _p in (TEAM10 / "rl-loop", HERE):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

NATIVE_SCHEMA = "sft-record-v1"
NATIVE_UNSUPPORTED = "Base Self-Replay emits legacy train rows and cannot be used with native SFT"

MARKER_NAMES = (
    "im_start",
    "tool_call",
    "tool_result",
    "im_end",
    "endoftext",
    "think",
    "think_end",
    "tool_call_end",
    "tool_result_end",
)


def _load(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    try:
        spec.loader.exec_module(mod)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return mod


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def write_jsonl(path: Path, rows: Iterable[dict], *, exclusive: bool = False) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x" if exclusive else "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    return sha256_file(path)


def required_replay_rows(chat_rows: int, replay_frac: float) -> int:
    if chat_rows <= 0:
        raise ValueError(f"chat_rows must be > 0, got {chat_rows}")
    if not (0.0 < replay_frac < 1.0):
        raise ValueError(f"replay_frac must lie in (0, 1), got {replay_frac}")
    return max(1, round(chat_rows * replay_frac / (1.0 - replay_frac)))


def _try_g5_decode(lm: torch.nn.Module):
    if not (hasattr(lm, "blocks") and hasattr(lm, "head")):
        return None
    try:
        import g5_decode as _g5_decode

        _g5_decode.check_supported(lm)
        return _g5_decode
    except Exception:  # noqa: BLE001 - the optional decoder falls back to the model forward
        return None


@torch.no_grad()
def generate_base_self_replay(
    lm: torch.nn.Module,
    bos_id: int,
    eos_id: int,
    vocab_size: int,
    forbidden_ids: Sequence[int] | set[int],
    *,
    n_rows: int,
    seq_len: int = 512,
    temperature: float = 1.0,
    seed: int = 29000,
    batch_size: int = 64,
    device: str = "cuda",
    use_bf16: bool = True,
    seed_prefixes: Sequence[Sequence[int]] | None = None,
) -> tuple[list[dict], dict]:
    """Sample marker-free continuations from a frozen base LM.

    Uses Team 10's batched KV-cache `g5_decode.forward_rows` when supported by `lm`, falling back to
    full-context forward for generic models. Prefix tokens receive `loss_mask=0` and all generated
    continuation tokens receive `loss_mask=1`.
    """
    if n_rows <= 0:
        raise ValueError(f"n_rows must be > 0, got {n_rows}")
    if seq_len < 2:
        raise ValueError(f"seq_len must be >= 2, got {seq_len}")
    if temperature <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature}")
    if abs(temperature - 1.0) > 1e-6:
        warnings.warn(
            f"Base Self-Replay temperature={temperature} != 1.0 departs from exact forward KL "
            "KL(p_base || p_theta); Study 30 showed T=0.8 reduces buffer diversity and worsens retention.",
            UserWarning,
            stacklevel=2,
        )

    t0 = time.monotonic()
    lm.eval()
    forbidden = sorted({int(i) for i in forbidden_ids if 0 <= int(i) < vocab_size})
    forb_tensor = torch.tensor(forbidden, dtype=torch.long, device=device) if forbidden else None
    forbidden_set = set(forbidden)
    gen = torch.Generator(device=device)
    gen.manual_seed(int(seed))
    amp_enabled = bool(use_bf16 and str(device).startswith("cuda"))
    g5_decode = _try_g5_decode(lm)

    if seed_prefixes:
        clean_prefixes = [list(map(int, p)) for p in seed_prefixes if len(p) > 0]
        if not clean_prefixes:
            raise ValueError("seed_prefixes contained no non-empty prefix")
        prefix_len = len(clean_prefixes[0])
        if any(len(p) != prefix_len for p in clean_prefixes):
            raise ValueError("all seed_prefixes must have equal token length for batched decoding")
        if prefix_len >= seq_len:
            raise ValueError(f"prefix length {prefix_len} must be < seq_len {seq_len}")
    else:
        clean_prefixes = [[int(bos_id)], [int(eos_id)]]
        prefix_len = 1

    rows: list[dict] = []
    uniq_ratios: list[float] = []
    marker_hits = 0

    for start in range(0, n_rows, batch_size):
        bs = min(batch_size, n_rows - start)
        init_rows = [clean_prefixes[(start + i) % len(clean_prefixes)] for i in range(bs)]
        x = torch.tensor(init_rows, dtype=torch.long, device=device)

        if g5_decode is not None:
            caches = [{"size": seq_len} for _ in lm.blocks]
            key_ok = torch.ones((bs, seq_len), dtype=torch.bool, device=device)
            seq_buf = torch.empty((bs, seq_len), dtype=torch.long, device=device)
            seq_buf[:, :prefix_len] = x
            # Prefill prefix tokens
            for p_step in range(prefix_len):
                pos = torch.full((bs, 1), p_step, dtype=torch.long, device=device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    hidden = g5_decode.forward_rows(lm, x[:, p_step : p_step + 1], caches, p_step, pos, key_ok)[:, -1]
            # Autoregressive continuation
            cur = x[:, -1:]
            for step in range(prefix_len - 1, seq_len - 1):
                if step >= prefix_len:
                    pos = torch.full((bs, 1), step, dtype=torch.long, device=device)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                        hidden = g5_decode.forward_rows(lm, cur, caches, step, pos, key_ok)[:, -1]
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    logits = lm.head(hidden)[:, :vocab_size]
                logits = logits.float()
                if abs(temperature - 1.0) > 1e-6:
                    logits = logits / float(temperature)
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                seq_buf[:, step + 1] = nxt[:, 0]
                cur = nxt
            seqs = seq_buf.cpu().tolist()
        else:
            for _ in range(seq_len - prefix_len):
                valid = torch.ones_like(x, dtype=torch.bool)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                    out = lm(x, valid)
                    logits = (out[0] if isinstance(out, tuple) else out)[:, -1, :vocab_size]
                logits = logits.float()
                if abs(temperature - 1.0) > 1e-6:
                    logits = logits / float(temperature)
                if forb_tensor is not None:
                    logits.index_fill_(-1, forb_tensor, float("-inf"))
                probs = torch.softmax(logits, dim=-1)
                nxt = torch.multinomial(probs, num_samples=1, generator=gen)
                x = torch.cat([x, nxt], dim=1)
            seqs = x.cpu().tolist()

        loss_mask = [0] * prefix_len + [1] * (seq_len - prefix_len)
        n_trained = seq_len - prefix_len
        for offset, ids in enumerate(seqs):
            idx = start + offset
            if any(tid in forbidden_set for tid in ids[prefix_len:]):
                marker_hits += 1
            uniq_ratios.append(len(set(ids)) / len(ids))
            rows.append({
                "id": f"base_self_replay_{idx:05d}",
                "input_ids": ids,
                "loss_mask": list(loss_mask),
                "prompt_len": prefix_len,
                "n_tokens": seq_len,
                "n_trained": n_trained,
                "split": "train",
            })

    if marker_hits != 0:
        raise RuntimeError(f"forbidden chat markers leaked into {marker_hits} generated replay rows")

    stats = {
        "n_rows": len(rows),
        "seq_len": seq_len,
        "prefix_len": prefix_len,
        "temperature": float(temperature),
        "seed": int(seed),
        "kv_cached": g5_decode is not None,
        "forbidden_count": len(forbidden),
        "chat_marker_hits": marker_hits,
        "mean_unique_ratio": round(sum(uniq_ratios) / max(len(uniq_ratios), 1), 4),
        "min_unique_ratio": round(min(uniq_ratios), 4) if uniq_ratios else 0.0,
        "seconds": round(time.monotonic() - t0, 2),
    }
    return rows, stats


def _reject_output_aliases(inputs: Sequence[Path], outputs: Sequence[Path]) -> None:
    def identity(path: Path) -> tuple[Path, tuple[int, int] | None]:
        resolved = path.resolve()
        try:
            stat = resolved.stat()
        except FileNotFoundError:
            return resolved, None
        return resolved, (stat.st_dev, stat.st_ino)

    checked = [(path, *identity(path)) for path in inputs]
    for output in outputs:
        resolved, inode = identity(output)
        for path, other_resolved, other_inode in checked:
            if resolved == other_resolved or (inode is not None and inode == other_inode):
                raise ValueError(f"output {output} aliases {path}")
        checked.append((output, resolved, inode))


def _legacy_supervised_tokens(row: dict, where: str) -> int:
    if not isinstance(row, dict):
        raise TypeError(f"{where}: expected a legacy SFT row object")
    if row.get("schema") == NATIVE_SCHEMA:
        raise ValueError(f"{where}: {NATIVE_SCHEMA} record: {NATIVE_UNSUPPORTED}")
    if row.get("split") != "train":
        raise ValueError(f"{where}: expected split='train', got {row.get('split')!r}")
    ids, mask = row.get("input_ids"), row.get("loss_mask")
    if "id" not in row or not isinstance(ids, list) or not ids:
        raise ValueError(f"{where}: a legacy SFT train row requires id and nonempty input_ids")
    if not isinstance(mask, list) or len(mask) != len(ids):
        raise ValueError(f"{where}: loss_mask must be a list as long as input_ids")
    supervised = mask.count(1)
    if supervised + mask.count(0) != len(mask):
        raise ValueError(f"{where}: loss_mask values must be binary")
    if mask[0] != 0:
        raise ValueError(f"{where}: loss_mask must mask the first token")
    if supervised == 0:
        raise ValueError(f"{where}: loss_mask must include a supervised next-token target")
    return supervised


def _load_chat(path: Path) -> tuple[list[dict], str, int]:
    rows = []
    sha = hashlib.sha256()
    tokens = 0
    with path.open("rb") as stream:
        for line_no, raw in enumerate(stream, 1):
            sha.update(raw)
            line = raw.decode("utf-8")
            if not line.strip():
                continue
            where = f"{path}:{line_no}"
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{where}: invalid JSON: {exc.msg}") from exc
            tokens += _legacy_supervised_tokens(row, where)
            rows.append(row)
    return rows, sha.hexdigest(), tokens


def mix_chat_and_replay(
    chat_path: Path,
    replay_rows: Sequence[dict],
    out_path: Path,
    replay_frac: float,
) -> dict:
    """Interleave replay rows deterministically into legacy SFT training JSONL."""
    _reject_output_aliases([chat_path], [out_path])
    chat_rows, _, chat_tok = _load_chat(chat_path)
    selected, rep_tok = _validated_replay(replay_rows, required_replay_rows(len(chat_rows), replay_frac))
    return _mix_legacy_rows(chat_rows, chat_tok, selected, rep_tok, out_path, replay_frac)


def _validated_replay(replay_rows: Sequence[dict], n_rep: int) -> tuple[Sequence[dict], int]:
    if len(replay_rows) < n_rep:
        raise ValueError(f"need {n_rep} replay rows, got {len(replay_rows)}")
    selected = replay_rows[:n_rep]
    rep_tok = sum(_legacy_supervised_tokens(row, f"replay row {i}") for i, row in enumerate(selected, 1))
    return selected, rep_tok


def _mix_legacy_rows(
    chat_rows: Sequence[dict],
    chat_tok: int,
    selected: Sequence[dict],
    rep_tok: int,
    out_path: Path,
    replay_frac: float,
    *,
    exclusive: bool = False,
) -> dict:
    n_chat, n_rep = len(chat_rows), len(selected)
    total = n_chat + n_rep

    def interleaved() -> Iterable[dict]:
        # Keep the target replay fraction in every prefix, up to rounding.
        chat = iter(chat_rows)
        replay = iter(selected)
        emitted = 0
        for pos in range(1, total + 1):
            want_replay = pos * n_rep // total
            if emitted < want_replay:
                yield next(replay)
                emitted += 1
            else:
                yield next(chat)

    sha = write_jsonl(out_path, interleaved(), exclusive=exclusive)
    return {
        "mixed_file": out_path.name,
        "mixed_sha256": sha,
        "chat_rows": n_chat,
        "replay_rows": n_rep,
        "total_rows": total,
        "target_replay_row_frac": float(replay_frac),
        "actual_replay_row_frac": round(n_rep / total, 6),
        "chat_supervised_tokens": chat_tok,
        "replay_supervised_tokens": rep_tok,
        "actual_replay_token_frac": round(rep_tok / max(chat_tok + rep_tok, 1), 6),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Generate marker-free Base Self-Replay rows and mix into SFT JSONL.")
    ap.add_argument("--adapter-config", type=Path, required=True, help="Team 5 run-folder adapter YAML.")
    ap.add_argument("--chat-train", type=Path, required=True, help="Input legacy chat SFT train JSONL.")
    ap.add_argument("--out", type=Path, required=True, help="Use a fresh output directory. The manifest is written last. Retry interrupted writes in a new directory.")
    ap.add_argument("--replay-frac", type=float, default=0.05, help="Target replay row fraction in (0, 1) (default: 0.05).")
    ap.add_argument("--seq-len", type=int, default=512, help="Replay sequence length (default: 512).")
    ap.add_argument("--temperature", type=float, default=1.0, help="Sampling temperature (default: 1.0, with chat markers excluded).")
    ap.add_argument("--seed", type=int, default=29000, help="Sampling RNG seed.")
    ap.add_argument("--batch-size", type=int, default=64, help="Generation batch size.")
    ap.add_argument("--device", default="cuda", help="Device (cuda, cpu, mps).")
    ap.add_argument("--no-bf16", action="store_true", help="Disable CUDA BF16 autocast during generation.")
    ap.add_argument("--seed-prefixes-json", type=Path, default=None, help="Optional JSON file with list of equal-length token-ID prefixes.")
    args = ap.parse_args(argv)

    replay_path = args.out / "replay.jsonl"
    mixed_path = args.out / "mixed_train.jsonl"
    manifest_path = args.out / "manifest.json"
    inputs = [args.chat_train, args.adapter_config]
    if args.seed_prefixes_json is not None:
        inputs.append(args.seed_prefixes_json)
    outputs = [replay_path, mixed_path, manifest_path]
    _reject_output_aliases(inputs, outputs)
    for output in outputs:
        if output.exists() or output.is_symlink():
            raise ValueError(f"output already exists: {output}; choose an unused output path")

    import team5_adapter as ta

    config, base = ta.load_config(args.adapter_config)
    if not isinstance(config, dict):
        raise TypeError(f"{args.adapter_config}: adapter YAML must be a mapping")
    if config.get("native") is not None:
        raise ValueError(f"{args.adapter_config}: {NATIVE_UNSUPPORTED}")
    chat_rows, chat_sha, chat_tok = _load_chat(args.chat_train)
    n_rep = required_replay_rows(len(chat_rows), args.replay_frac)
    seed_prefixes = json.loads(args.seed_prefixes_json.read_text(encoding="utf-8")) if args.seed_prefixes_json else None

    bundle = ta.build({**config, "_base": base}, device=args.device).require_bundle()
    if getattr(bundle, "native", None) is not None:
        raise ValueError(NATIVE_UNSUPPORTED)
    render = _load("g10_render_for_base_self_replay", TEAM10 / "chat-format" / "render.py")
    lm = bundle.model
    tok = bundle.artifacts.tokenizer
    vocab_size = int(bundle.spec["vocab_size"])
    # p1536 contains two similarly named tokens. Only the adapter pins the intended EOS.
    bos_id = int(bundle.special["bos_id_g5"])
    eos_id = int(bundle.special["tokens"]["end_of_sequence"]["id"])
    marker_ids = [tid for n in MARKER_NAMES if (tid := tok.token_to_id(render.T[n])) is not None]

    rows, stats = generate_base_self_replay(
        lm, bos_id, eos_id, vocab_size, marker_ids,
        n_rows=n_rep, seq_len=args.seq_len, temperature=args.temperature,
        seed=args.seed, batch_size=args.batch_size, device=args.device,
        use_bf16=not args.no_bf16, seed_prefixes=seed_prefixes,
    )

    selected, rep_tok = _validated_replay(rows, n_rep)
    stats["prefix_source"] = "custom" if seed_prefixes else "adapter_bos_eos"
    if not seed_prefixes:
        stats.update(bos_id=bos_id, eos_id=eos_id)
    stats["replay_file"] = replay_path.name
    stats["replay_sha256"] = write_jsonl(replay_path, selected, exclusive=True)

    mix_meta = _mix_legacy_rows(chat_rows, chat_tok, selected, rep_tok, mixed_path, args.replay_frac, exclusive=True)

    manifest = {
        "chat_train_sha256": chat_sha,
        "replay": stats,
        "mix": mix_meta,
    }
    with manifest_path.open("x", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print("BASE_SELF_REPLAY_OK", json.dumps(manifest))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
