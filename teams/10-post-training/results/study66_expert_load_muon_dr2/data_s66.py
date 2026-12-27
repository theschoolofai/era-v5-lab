"""Study 66 sealed dual-source data pipeline and exact causal exposure counter on native dryrun2-1234.

Follows the Study 66 locked design with provenance-cleared, firewalled ERA V5 training pools:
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
import numpy as np
from tokenizers import Tokenizer

EXPECTED_CKPT_SHA256 = (
    "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
)
EXPECTED_TOK_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
EXPECTED_A4_SHA256 = "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5"

SEEDS: tuple[int, ...] = (6611, 6612, 6613, 6614)
STEPS_PER_FIT = 64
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


def build_study66_data(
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
        raise ValueError(
            f"a4_train.jsonl SHA mismatch: {a4_sha} != {EXPECTED_A4_SHA256}"
        )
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
            grouped.setdefault(norm_p, []).append(
                ("code", str(o["id"]), rsha, ids, mask, plen)
            )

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
            h_int = int.from_bytes(
                hashlib.sha256(f"S60|{norm_p}".encode("utf-8")).digest(), "big"
            )
            rsha = _row_sha256(ids, mask)
            math_candidates.append(
                (h_int, norm_p, str(o["id"]), rsha, ids, mask, len(p_ids))
            )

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
        h_int = int.from_bytes(
            hashlib.sha256(f"S60|{norm_p}".encode("utf-8")).digest(), "big"
        )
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

    # Keep the exact Study 60 hash split and within-source ordering.
    for src in ("code", "math"):
        train_by_src[src].sort(key=lambda r: (r.n_trained, r.h_int))
        test_by_src[src].sort(key=lambda r: (r.h_int, r.row_id))
    schedules = {seed: iid_schedule(train_by_src, seed) for seed in SEEDS}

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
            indic_by_slice[sl].append(
                DriftRow(
                    row_id=rid, slice_name=sl, input_ids=tuple(ids), n_tokens=len(ids)
                )
            )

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

    splits = [
        train_by_src["code"],
        test_by_src["code"],
        train_by_src["math"],
        test_by_src["math"],
        drift_rows,
    ]
    if (
        list(map(len, splits)) != [205, 48, 404, 96, 256]
        or {r.slice_name for r in drift_rows} != indic_slices
    ):
        raise ValueError("Unexpected split sizes or scripts")
    combined = all_train + all_test + drift_rows
    if (
        len({r.row_id for r in combined}) != len(combined)
        or len({r.h_int for r in all_train + all_test}) != 753
    ):
        raise ValueError("Split overlap")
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
        "train_ids": [r.row_id for r in all_train],
        "test_ids": [r.row_id for r in all_test],
        "drift_ids": [r.row_id for r in drift_rows],
        "schedules": {
            str(s): [[r.row_id for r in st] for st in schedules[s]] for s in SEEDS
        },
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()

    if manifest_sha != EXPECTED_MANIFEST:
        raise ValueError("Source or schedule hash changed")
    return {
        "inputs": {k: v for k, v in manifest_payload.items() if k.endswith("_sha256")},
        "schedule_sha256": {
            str(sd): digest([[r.row_id for r in batch] for batch in rows])
            for sd, rows in schedules.items()
        },
        "train": all_train,
        "train_by_src": train_by_src,
        "test": all_test,
        "test_by_src": test_by_src,
        "drift": drift_rows,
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


def digest(value):
    return hashlib.sha256(
        json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        ).encode()
    ).hexdigest()


def iid_schedule(train, seed):
    rng = np.random.Generator(np.random.PCG64(seed))
    return [
        [
            train[s][i]
            for s in ("code", "math")
            for i in rng.integers(len(train[s]), size=2)
        ]
        for _ in range(STEPS_PER_FIT)
    ]


class RouteCapture(torch.overrides.TorchFunctionMode):
    """Observe the native topk return values directly, without re-running the router."""

    def __init__(self):
        super().__init__()
        self.choices = []

    def __torch_function__(self, func, types, args=(), kwargs=None):
        result = func(*args, **(kwargs or {}))
        if func.__name__ == "topk" and args[0].shape[-1] == 16:
            self.choices.append(result.indices.detach())
        return result


EXPECTED_MANIFEST = "428366cb960ee19e5288f13faaf7bf79cb033bdc1a9b9dcfe0d7b3605172abee"
EXPECTED_SCHEDULES = {
    "6611": "18599affc523159071d31bf856a836ea78f127699b70244fc08a6c0084ed3b82",
    "6612": "ec13d8bc1dfca4575987c0ce938449787c4023e13fc192a825ee1955bc62e2d2",
    "6613": "965172220b92b4f10194488b27993bc909cab927c5ddceb2a3f649915b5ddcef",
    "6614": "9f47e9f2b245cc54acfea3d139bc7f66e17e5a621045c187be5f8d21adfa1118",
}


def route_counts(choices, valid, supervised, prefix, topk=2):
    """Per-example integer counts, returning [batch, layer, expert]."""
    if len(choices) != 8 or any(x.shape[-1] != topk for x in choices):
        raise ValueError("Missing, duplicated or unexpected top-k routes")
    b, t = valid.shape
    masks = torch.stack([prefix] * 7 + [supervised], dim=1)
    idx = torch.stack([x.reshape(b, t * topk) for x in choices], dim=1)
    counts = idx.new_zeros((b, 8, 16))
    counts.scatter_add_(2, idx, masks.repeat_interleave(topk, dim=2).long())
    expected = topk * masks.sum(-1)
    if not (
        (counts.sum(-1) == expected).all()
        & ~(prefix & ~valid).any()
        & ~(supervised & ~prefix).any()
    ):
        raise ValueError("Invalid masked exposure")
    return counts.cpu().numpy()


def routed_hidden(lm, batch):
    inp, _, valid, supervised, prefix = batch
    with (
        RouteCapture() as routes,
        torch.autocast(inp.device.type, dtype=torch.bfloat16),
    ):
        hidden = lm.hidden(inp, valid)
    counts = route_counts(
        routes.choices, valid, supervised, prefix, lm.blocks[0].moe.topk
    )
    return hidden, counts


@torch.no_grad()
def calibrate(lm, schedules, device, batch_size=8):
    unique = {
        r.row_id: r
        for batches in schedules.values()
        for batch in batches
        for r in batch
    }
    rows = sorted(unique.values(), key=lambda r: r.n_tokens)
    cached = {}
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        _, counts = routed_hidden(lm, collate_sft_batch(chunk, device))
        cached.update((r.row_id, c) for r, c in zip(chunk, counts, strict=True))
    totals = {
        sd: np.sum([cached[r.row_id] for batch in batches for r in batch], axis=0)
        for sd, batches in schedules.items()
    }
    return totals, len(cached)


def balanced_loss(lm, hidden, target, supervised):
    if len(target) != 4:
        raise ValueError("Expected two rows per source")
    logits = lm.head(hidden[supervised].float()).float()
    ce = torch.nn.functional.cross_entropy(logits, target[supervised], reduction="none")
    code = supervised.nonzero()[:, 0] < 2
    return (ce[code].mean() + ce[~code].mean()) * 0.5
