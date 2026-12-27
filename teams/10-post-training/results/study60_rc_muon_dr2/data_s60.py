"""Study 60 sealed dual-source data pipeline and exact causal exposure counter on native dryrun2-1234.

Follows the Study 60 locked design with provenance-cleared, firewalled ERA V5 training pools:
- Target Source A ('code'): firewalled a4_train.jsonl (sft-code-opencodereasoning-2, <=256 tokens,
  prompt-deduplicated).
- Target Source B ('math'): `sft-math-hendrycks-math-train` (`EleutherAI/hendrycks_math` `train` split
  at revision `21a5633873b6a120296cce3e2df9d5550074f4a3`, test split and MATH-500 held out; formatted in
  exact native chat template with `<|im_start|>/<|im_end|>/<|endoftext|>`, <=256 tokens, prompt-deduplicated,
  deterministically capped to 500 smallest-H rows).
- Drift/Retention ('indic'): official held-out Indic retention split from heldout_v1.jsonl (256 passages
  balanced across all 11 Indic scripts, <=256 tokens, never trained on).
Zero closed-model data, zero Dolly, zero MBPP, zero eval-only prompt files.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from typing import Any
import unicodedata

import torch
import torch.nn.functional as F
from tokenizers import Tokenizer

EXPECTED_CKPT_SHA256 = "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
EXPECTED_TOK_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
EXPECTED_A4_SHA256 = "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5"

SEEDS: tuple[int, ...] = (6011, 6012, 6013, 6014)
STEPS_PER_FIT = 64
BIN_DRAW_COUNTS: tuple[int, ...] = (1, 2, 4, 8)
MAX_ADAPT_TOKENS = 256
MAX_DRIFT_TOKENS = 256
MATH_POOL_CAP = 500
DRIFT_PASSAGE_CAP = 256


@dataclass(frozen=True)
class SftRow:
    row_id: str
    source: str  # "code" or "math"
    h_int: int
    input_ids: tuple[int, ...]
    loss_mask: tuple[int, ...]
    prompt_len: int
    n_tokens: int
    n_trained: int


@dataclass(frozen=True)
class DriftRow:
    row_id: str
    slice_name: str
    input_ids: tuple[int, ...]
    n_tokens: int


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def normalize_prompt(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).casefold()
    return re.sub(r"\s+", " ", s).strip()


def _encode_ids(tok: Tokenizer, text: str) -> list[int]:
    if hasattr(tok, "encode"):
        return list(tok.encode(text).ids)
    raise RuntimeError("Tokenizer lacks .encode(); pin tokenizers==0.23.3")


def _row_sha256(ids: list[int], mask: list[int]) -> str:
    h = hashlib.sha256()
    h.update(json.dumps({"i": ids, "m": mask}, separators=(",", ":")).encode("ascii"))
    return h.hexdigest()


def build_study60_data(
    a4_path: Path,
    math_path: Path,
    heldout_path: Path,
    heldout_sources_path: Path,
    tok_path: Path,
) -> dict[str, Any]:
    tok_sha = sha256_file(tok_path)
    if tok_sha != EXPECTED_TOK_SHA256:
        raise ValueError(f"Tokenizer SHA mismatch: {tok_sha} != {EXPECTED_TOK_SHA256}")
    a4_sha = sha256_file(a4_path)
    if a4_sha != EXPECTED_A4_SHA256:
        raise ValueError(f"a4_train.jsonl SHA mismatch: {a4_sha} != {EXPECTED_A4_SHA256}")
    math_sha = sha256_file(math_path)
    heldout_sha = sha256_file(heldout_path)
    heldout_src_sha = sha256_file(heldout_sources_path)

    tok = Tokenizer.from_file(str(tok_path))
    im_start = tok.token_to_id("<|im_start|>")
    im_end = tok.token_to_id("<|im_end|>")
    eot = tok.token_to_id("<|endoftext|>")
    if im_start is None or im_end is None or eot is None:
        raise RuntimeError(f"Missing special tokens: {im_start}, {im_end}, {eot}")
    nl_ids = _encode_ids(tok, "\n")
    user_hdr = [im_start] + _encode_ids(tok, "user\n")
    asst_hdr = [im_end] + nl_ids + [im_start] + _encode_ids(tok, "assistant\n")
    tail_eos = [im_end] + nl_ids + [eot]

    # 1. Load & normalize prompts across both sources; drop cross-source overlaps; keep smallest SHA256 rendered row.
    grouped: dict[str, list[tuple[str, str, str, list[int], list[int], int]]] = {}

    # Source A: code (a4_train.jsonl)
    with a4_path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            ids = [int(x) for x in o["input_ids"]]
            mask = [int(x) for x in o["loss_mask"]]
            if len(ids) != len(mask) or len(ids) < 2 or len(ids) > MAX_ADAPT_TOKENS:
                continue
            if sum(mask[1:]) <= 0:
                continue
            plen = int(o["prompt_len"])
            ptxt = tok.decode(ids[:plen], skip_special_tokens=True)
            norm_p = normalize_prompt(ptxt)
            if not norm_p:
                continue
            rsha = _row_sha256(ids, mask)
            grouped.setdefault(norm_p, []).append(("code", str(o["id"]), rsha, ids, mask, plen))

    # Source B: math (sft-math-hendrycks-math-train, EleutherAI/hendrycks_math train @ 21a56338; test & MATH-500 held out)
    math_candidates: list[tuple[int, str, str, str, list[int], list[int], int]] = []
    with math_path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            txt = str(o.get("text", ""))
            if "\n\n" not in txt:
                continue
            prob, ans = txt.rsplit("\n\n", 1)
            prob, ans = prob.strip(), ans.strip()
            if not prob or not ans:
                continue
            if len(prob) + len(ans) > 1200:
                continue
            p_ids = user_hdr + _encode_ids(tok, prob) + asst_hdr
            a_ids = _encode_ids(tok, ans) + tail_eos
            ids = p_ids + a_ids
            if len(ids) > MAX_ADAPT_TOKENS or len(a_ids) <= 0:
                continue
            mask = [0] * len(p_ids) + [1] * len(a_ids)
            norm_p = normalize_prompt(prob)
            if not norm_p:
                continue
            h_int = int.from_bytes(hashlib.sha256(f"S60|{norm_p}".encode("utf-8")).digest(), "big")
            rsha = _row_sha256(ids, mask)
            math_candidates.append((h_int, norm_p, str(o["id"]), rsha, ids, mask, len(p_ids)))

    # Deterministic cap on math rows by smallest H before grouping
    math_candidates.sort(key=lambda x: (x[0], x[2]))
    for _h, norm_p, rid, rsha, ids, mask, plen in math_candidates[:MATH_POOL_CAP]:
        grouped.setdefault(norm_p, []).append(("math", rid, rsha, ids, mask, plen))

    train_by_src: dict[str, list[SftRow]] = {"code": [], "math": []}
    test_by_src: dict[str, list[SftRow]] = {"code": [], "math": []}
    for norm_p, items in grouped.items():
        srcs = {it[0] for it in items}
        if len(srcs) > 1:
            continue  # drop cross-source overlap
        items.sort(key=lambda it: (it[2], it[1]))
        src, rid, _rsha, ids, mask, plen = items[0]
        h_int = int.from_bytes(hashlib.sha256(f"S60|{norm_p}".encode("utf-8")).digest(), "big")
        row = SftRow(
            row_id=rid,
            source=src,
            h_int=h_int,
            input_ids=tuple(ids),
            loss_mask=tuple(mask),
            prompt_len=plen,
            n_tokens=len(ids),
            n_trained=sum(mask[1:]),
        )
        if h_int % 5 == 0:
            test_by_src[src].append(row)
        else:
            train_by_src[src].append(row)

    # Sort train per source by (n_trained, h_int) and partition into 4 quartiles
    bins_by_src: dict[str, list[list[SftRow]]] = {}
    for src in ("code", "math"):
        train_by_src[src].sort(key=lambda r: (r.n_trained, r.h_int))
        test_by_src[src].sort(key=lambda r: (r.h_int, r.row_id))
        n_s = len(train_by_src[src])
        bs: list[list[SftRow]] = [[], [], [], []]
        for r_idx, row in enumerate(train_by_src[src]):
            bs[(4 * r_idx) // n_s].append(row)
        bins_by_src[src] = bs

    # Sealed per-seed 64-step schedule: bins 0,1,2,3 draw 1,2,4,8; alternate sources each 4 steps starting 'code'.
    schedules: dict[int, list[list[SftRow]]] = {}
    for seed in SEEDS:
        cursors = {s: [0, 0, 0, 0] for s in ("code", "math")}
        epochs = {s: [0, 0, 0, 0] for s in ("code", "math")}
        orders: dict[str, list[list[SftRow]]] = {}
        for s in ("code", "math"):
            orders[s] = [
                sorted(
                    bins_by_src[s][b],
                    key=lambda r, sd=seed: hashlib.sha256(f"{sd}:0:{r.h_int}".encode("ascii")).hexdigest(),
                )
                for b in range(4)
            ]

        seed_steps: list[list[SftRow]] = []
        for step in range(STEPS_PER_FIT):
            src = "code" if ((step // 4) % 2 == 0) else "math"
            b_idx = step % 4
            k_draw = BIN_DRAW_COUNTS[b_idx]
            drawn: list[SftRow] = []
            for _ in range(k_draw):
                if cursors[src][b_idx] >= len(orders[src][b_idx]):
                    epochs[src][b_idx] += 1
                    ep = epochs[src][b_idx]
                    orders[src][b_idx] = sorted(
                        bins_by_src[src][b_idx],
                        key=lambda r, sd=seed, e=ep: hashlib.sha256(f"{sd}:{e}:{r.h_int}".encode("ascii")).hexdigest(),
                    )
                    cursors[src][b_idx] = 0
                drawn.append(orders[src][b_idx][cursors[src][b_idx]])
                cursors[src][b_idx] += 1
            seed_steps.append(drawn)
        schedules[seed] = seed_steps

    # 3. Official Indic held-out retention passages from heldout_v1.jsonl (fw2-*)
    slice_map: dict[str, str] = {}
    with heldout_sources_path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            slice_map[str(o["id"])] = str(o.get("slice", o.get("lang", "unknown")))

    indic_slices = {"or", "kn", "mr", "ta", "hi", "gu", "ml", "bn", "pa", "te", "as"}
    indic_by_slice: dict[str, list[DriftRow]] = {s: [] for s in sorted(indic_slices)}
    with heldout_path.open("r", encoding="utf-8") as f:
        for line in f:
            o = json.loads(line)
            rid = str(o["id"])
            sl = slice_map.get(rid, "")
            if sl not in indic_slices:
                continue
            ids = _encode_ids(tok, str(o["text"]))[:MAX_DRIFT_TOKENS]
            if len(ids) < 8:
                continue
            indic_by_slice[sl].append(DriftRow(row_id=rid, slice_name=sl, input_ids=tuple(ids), n_tokens=len(ids)))

    for sl in indic_by_slice:
        indic_by_slice[sl].sort(key=lambda r: r.row_id)
    drift_rows: list[DriftRow] = []
    idx_per_slice = {sl: 0 for sl in sorted(indic_slices)}
    while len(drift_rows) < DRIFT_PASSAGE_CAP:
        progressed = False
        for sl in sorted(indic_slices):
            if len(drift_rows) >= DRIFT_PASSAGE_CAP:
                break
            cur = idx_per_slice[sl]
            if cur < len(indic_by_slice[sl]):
                drift_rows.append(indic_by_slice[sl][cur])
                idx_per_slice[sl] = cur + 1
                progressed = True
        if not progressed:
            break

    all_train = train_by_src["code"] + train_by_src["math"]
    all_test = test_by_src["code"] + test_by_src["math"]

    manifest_payload = {
        "a4_sha256": a4_sha,
        "math_sha256": math_sha,
        "heldout_sha256": heldout_sha,
        "heldout_sources_sha256": heldout_src_sha,
        "tok_sha256": tok_sha,
        "n_train_code": len(train_by_src["code"]),
        "n_train_math": len(train_by_src["math"]),
        "n_test_code": len(test_by_src["code"]),
        "n_test_math": len(test_by_src["math"]),
        "n_drift": len(drift_rows),
        "bin_sizes": {s: [len(b) for b in bins_by_src[s]] for s in ("code", "math")},
        "train_ids": [r.row_id for r in all_train],
        "test_ids": [r.row_id for r in all_test],
        "drift_ids": [r.row_id for r in drift_rows],
        "schedules": {str(s): [[r.row_id for r in st] for st in schedules[s]] for s in SEEDS},
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "train": all_train,
        "train_by_src": train_by_src,
        "test": all_test,
        "test_by_src": test_by_src,
        "drift": drift_rows,
        "bins_by_src": bins_by_src,
        "schedules": schedules,
        "manifest_sha256": manifest_sha,
        "a4_sha256": a4_sha,
        "math_sha256": math_sha,
        "heldout_sha256": heldout_sha,
        "tok_sha256": tok_sha,
    }


def collate_sft_batch(
    rows: list[SftRow],
    device: torch.device | str,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz = len(rows)
    max_l = max(r.n_tokens - 1 for r in rows)
    inp = torch.zeros((bsz, max_l), dtype=torch.long)
    tgt = torch.full((bsz, max_l), -100, dtype=torch.long)
    valid = torch.zeros((bsz, max_l), dtype=torch.bool)
    s_mask = torch.zeros((bsz, max_l), dtype=torch.bool)
    p_mask = torch.zeros((bsz, max_l), dtype=torch.bool)

    for i, r in enumerate(rows):
        seq_l = r.n_tokens - 1
        inp[i, :seq_l] = torch.tensor(r.input_ids[:-1], dtype=torch.long)
        valid[i, :seq_l] = True
        last_s = -1
        for t in range(seq_l):
            if r.loss_mask[t + 1]:
                tgt[i, t] = r.input_ids[t + 1]
                s_mask[i, t] = True
                last_s = t
        if last_s >= 0:
            p_mask[i, : last_s + 1] = True

    return (
        inp.to(device),
        tgt.to(device),
        valid.to(device),
        s_mask.to(device),
        p_mask.to(device),
    )


def compute_causal_exposure_counts(
    lm: Any,
    inp: torch.Tensor,
    valid: torch.Tensor,
    s_mask: torch.Tensor,
    p_mask: torch.Tensor,
    trainable_names: list[str],
    route_choices_by_layer: list[torch.Tensor],
) -> dict[str, int]:
    n_blocks = len(lm.blocks)
    last_blk = n_blocks - 1
    p_count = int(p_mask.sum().item())
    s_count = int(s_mask.sum().item())

    expert_counts: list[list[int]] = []
    for li in range(n_blocks):
        choice = route_choices_by_layer[li]
        E = int(lm.blocks[li].moe.router.weight.shape[0])
        mask = s_mask if li == last_blk else p_mask
        active_experts = choice[mask].reshape(-1)
        if active_experts.numel() == 0:
            expert_counts.append([0] * E)
        else:
            cnt = torch.bincount(active_experts, minlength=E).tolist()
            expert_counts.append([int(c) for c in cnt])

    counts: dict[str, int] = {}
    for name in trainable_names:
        parts = name.split(".")
        li = int(parts[1])
        if parts[2] == "attn":
            proj = parts[3]
            if li == last_blk and proj in ("q", "o"):
                counts[name] = s_count
            else:
                counts[name] = p_count
        elif parts[2] == "moe" and parts[3] == "experts":
            e_idx = int(parts[4])
            counts[name] = expert_counts[li][e_idx]
        else:
            raise ValueError(f"Unexpected trainable parameter name: {name}")
    return counts


class RouteCaptureHooks:
    def __init__(self, lm: Any) -> None:
        self.lm = lm
        self.choices: list[torch.Tensor | None] = [None] * len(lm.blocks)
        self._handles: list[Any] = []
        for li, blk in enumerate(lm.blocks):
            self._handles.append(blk.moe.register_forward_hook(self._make_hook(li, blk.moe)))

    def _make_hook(self, li: int, moe: Any):
        def _hook(_mod: Any, inp: tuple[torch.Tensor, ...], _out: Any) -> None:
            x = inp[0]
            with torch.no_grad():
                flat = x.reshape(-1, x.shape[-1]).float()
                scores = F.linear(flat, moe.router.weight.float()).softmax(-1)
                if getattr(moe, "balance_gamma", 0.0) != 0.0:
                    choice = (scores + moe.router_bias.to(scores.dtype)).topk(moe.topk, dim=-1).indices
                else:
                    choice = scores.topk(moe.topk, dim=-1).indices
                self.choices[li] = choice.view(x.shape[0], x.shape[1], moe.topk)
        return _hook

    def clear(self) -> None:
        for i in range(len(self.choices)):
            self.choices[i] = None

    def get_choices(self) -> list[torch.Tensor]:
        out: list[torch.Tensor] = []
        for i, c in enumerate(self.choices):
            if c is None:
                raise RuntimeError(f"Missing router capture for layer {i}")
            out.append(c)
        return out

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def compute_fixed_mref(
    lm: Any,
    schedules: dict[int, list[list[SftRow]]],
    trainable_names: list[str],
    device: torch.device | str,
) -> dict[str, float]:
    n_blocks = len(lm.blocks)
    last_blk = n_blocks - 1
    p_sum = 0
    s_sum = 0
    n_steps = 0
    for seed in SEEDS:
        for step_rows in schedules[seed]:
            _inp, _tgt, _valid, s_mask, p_mask = collate_sft_batch(step_rows, "cpu")
            p_sum += int(p_mask.sum().item())
            s_sum += int(s_mask.sum().item())
            n_steps += 1
    mean_p = float(p_sum) / float(n_steps)
    mean_s = float(s_sum) / float(n_steps)
    E = int(lm.blocks[0].moe.router.weight.shape[0])
    K = int(lm.blocks[0].moe.topk)
    exp_scale = float(K) / float(E)

    mref: dict[str, float] = {}
    for name in trainable_names:
        parts = name.split(".")
        li = int(parts[1])
        if parts[2] == "attn":
            proj = parts[3]
            mref[name] = mean_s if (li == last_blk and proj in ("q", "o")) else mean_p
        elif parts[2] == "moe" and parts[3] == "experts":
            base_dense = mean_s if li == last_blk else mean_p
            mref[name] = base_dense * exp_scale
        else:
            raise ValueError(f"Unexpected trainable parameter name: {name}")
    return mref
