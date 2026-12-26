"""Study 68 sealed dual-source data pipeline and exact causal exposure counter on native dryrun2-1234.

Follows the Study 68 locked design with provenance-cleared, firewalled ERA V5 training pools:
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

import hashlib
import json
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from tokenizers import Tokenizer

EXPECTED_CKPT_SHA256 = (
    "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
)
EXPECTED_TOK_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"
EXPECTED_A4_SHA256 = "c39626735fe7c25f28821a6252e65df394201396d713460f781e4685f0e9b3e5"

SEEDS: tuple[int, ...] = (6811, 6812, 6813, 6814)
STEPS_PER_FIT = 128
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


def build_study68_data(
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
    if (
        tok.get_vocab_size(),
        tok.token_to_id("<|begin_of_text|>"),
        tok.token_to_id("<|end_of_text|>"),
    ) != (VOCAB, BOS, EOS):
        raise ValueError("Base vocabulary")
    if any(
        not tok.id_to_token(i).startswith("<|g10_slot_") for i in range(130827, 130886)
    ):
        raise ValueError("Unexpected reserved marker map")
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
                hashlib.sha256(f"S60|{norm_p}".encode()).digest(), "big"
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
        h_int = int.from_bytes(hashlib.sha256(f"S60|{norm_p}".encode()).digest(), "big")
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

    for bucket in indic_by_slice.values():
        bucket.sort(key=lambda r: r.row_id)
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
        "schedules": {str(s): [chat_record(st) for st in schedules[s]] for s in SEEDS},
    }
    manifest_sha = hashlib.sha256(
        json.dumps(manifest_payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()

    if manifest_sha != EXPECTED_MANIFEST:
        raise ValueError("Source or schedule hash changed")
    result = {
        "inputs": {k: v for k, v in manifest_payload.items() if k.endswith("_sha256")},
        "schedule_sha256": {
            str(sd): digest([chat_record(batch) for batch in rows])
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
    if (
        result["inputs"] != EXPECTED_INPUTS
        or result["schedule_sha256"] != EXPECTED_SCHEDULES
    ):
        raise ValueError("Input seal mismatch")
    return result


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
    pool = train["code"] + train["math"]
    indices = np.random.Generator(np.random.PCG64(seed)).integers(
        len(pool), size=(STEPS_PER_FIT, 4)
    )
    return [[pool[i] for i in step] for step in indices]


def chat_record(batch):
    if len(batch) != 4 or any(
        r.n_trained != sum(r.loss_mask[1:]) or r.n_trained <= 0 for r in batch
    ):
        raise ValueError("Invalid chat labels")
    return {
        "rows_sha256": digest(
            [(r.source, r.row_id, r.input_ids, r.loss_mask, r.n_trained) for r in batch]
        ),
        "code": sum(r.n_trained for r in batch if r.source == "code"),
        "math": sum(r.n_trained for r in batch if r.source == "math"),
        "prefix": sum(
            max(i for i, bit in enumerate(r.loss_mask) if bit) for r in batch
        ),
    }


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


EXPECTED_MANIFEST = "b166f0d56ca175e6824bc6e8e78b4fcb76ba8dd550067e41821ff4f47a77b2e0"
EXPECTED_INPUTS = {
    "a4_sha256": EXPECTED_A4_SHA256,
    "tok_sha256": EXPECTED_TOK_SHA256,
    "math_sha256": "5148ce7a52f8767755957d8981bc9db3a62d8049fcc3369835223762d8180de4",
    "heldout_sha256": "21c6e4b2df8dae9d69e254f4a00fc934d2a3c70f0675065a03724299d94312bb",
    "heldout_sources_sha256": "95585a25bdccb077130432d49b6427c5ff5f756d5b43b9c7033803326f65e0d6",
}
EXPECTED_SCHEDULES = {
    "6811": "e5840c5ae9424390b153b938d3bfa7ad150027b40bef2d7f8715160ef808330d",
    "6812": "137fdbb4ec5bcb2ff616c81bdaefd386f3d9d2a7dbfaaa607632dffd3a7b4a1b",
    "6813": "6a13e1d17a70f409ffdd5d61008da9a96db287e364e40aca95d89cc5ff52bf32",
    "6814": "e57078d73d3887fdb27fd5d39eab02f25b1113b953738c6352e8a6ad94f72afd",
}
SUPPORT = {
    "code_tokens": 2499,
    "math_tokens": 697,
    "D_tokens": 62123,
    "K_tokens": 62123,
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


def routed_hidden(lm, batch, *, detail=False):
    inp, _, valid, supervised, prefix = batch
    with (
        RouteCapture() as routes,
        torch.autocast(inp.device.type, dtype=torch.bfloat16),
    ):
        hidden = lm.hidden(inp, valid)
    if lm.blocks[0].moe.topk != 2:
        raise ValueError("Top two required")
    if detail:
        # Both masks are observed on the same forward. Replay uses all predictors.
        pre = route_counts(routes.choices, valid, prefix, prefix)
        labels = route_counts(routes.choices, valid, supervised, supervised)
        if (labels > pre).any() or (supervised & ~prefix).any():
            raise ValueError("Label traffic outside causal prefix")
        return hidden, (pre, labels)
    counts = route_counts(routes.choices, valid, supervised, prefix)
    return hidden, counts


# Base document delimiters are distinct from the added chat EOT.
BOS, EOS, VOCAB = 130725, 36, 131072
MARKERS = sorted(
    {
        128512,
        128601,
        129279,
        129411,
        129994,
        130174,
        130226,
        *range(130733, 130741),
        *range(130773, 130781),
        130816,
        130819,
        130820,
        130821,
        *range(130822, 130886),
    }
)
SHARD = 245
GENERATION = {
    "seed": 68000,
    "bos_id": BOS,
    "eos_id": EOS,
    "top_k": 0,
    "top_p": 1,
    "temperature": 1.0,
    "n_rows": 980,
    "seq_len": 256,
    "batch_size": 64,
    "forbidden_ids": MARKERS,
    "ckpt_sha256": EXPECTED_CKPT_SHA256,
    "tok_sha256": EXPECTED_TOK_SHA256,
}


@torch.no_grad()
def draw_rows(lm, device, n_rows=980, seq_len=256, tick=None):
    """One deterministic, unconditional stream. Only sampled prefixes enter the loss."""
    import g5_decode

    g5_decode.check_supported(lm)
    lm.eval()
    gen = torch.Generator(device=device).manual_seed(68000)
    forbidden = torch.tensor(MARKERS, device=device)
    rows = []
    for start in range(0, n_rows, 64):
        if tick:
            tick()
        bs = min(64, n_rows - start)
        seq = torch.empty((bs, seq_len), dtype=torch.long, device=device)
        seq[:, 0] = BOS
        caches = [{"size": seq_len} for _ in lm.blocks]
        valid = torch.ones_like(seq, dtype=torch.bool)
        cur = seq[:, :1].contiguous()
        for step in range(seq_len - 1):
            pos = torch.full((bs, 1), step, dtype=torch.long, device=device)
            with torch.autocast(torch.device(device).type, dtype=torch.bfloat16):
                h = g5_decode.forward_rows(lm, cur, caches, step, pos, valid)[:, -1]
                logits = lm.head(h)[:, :VOCAB].float()
            if logits.shape != (bs, VOCAB):
                raise ValueError("Base head vocabulary")
            logits.index_fill_(-1, forbidden, -torch.inf)
            cur = torch.multinomial(logits.softmax(-1), 1, generator=gen)
            seq[:, step + 1] = cur[:, 0]
        rows.extend(seq.cpu().tolist())
    validate_draws(rows, n_rows, seq_len)
    return rows


def validate_draws(rows, n_rows=980, seq_len=256):
    ids = np.asarray(rows)
    if (
        ids.shape != (n_rows, seq_len)
        or ids.dtype.kind not in "iu"
        or (ids[:, 0] != BOS).any()
        or ids.min() < 0
        or ids.max() >= VOCAB
        or np.isin(ids, MARKERS).any()
    ):
        raise ValueError("Replay shape, BOS, vocabulary or chat marker")


def replay_quotas(counts):
    from fractions import Fraction

    if len(counts) != 128 or min(counts) < 1:
        raise ValueError("Invalid chat schedule")
    total = round(Fraction(157 * sum(counts), 843))
    early = sum(counts[:97])
    result = []
    previous = cumulative = 0
    for count in counts[:97]:
        cumulative += count
        upto = round(Fraction(total * cumulative, early))
        result.append(upto - previous)
        previous = upto
    return result + [0] * 31


def slice_shard(rows, seed, quotas):
    cursor = SEEDS.index(seed) * SHARD
    limit = cursor + SHARD
    batches = []
    for quota in quotas:
        batch = []
        while quota > 0:
            if cursor >= limit:
                raise ValueError("Replay shard exhausted")
            ids = rows[cursor]
            end = ids.index(EOS, 1) if EOS in ids[1:] else len(ids) - 1
            n = min(255, quota, end)
            if n < 1 or ids[0] != BOS:
                raise ValueError("Empty replay prefix or missing BOS")
            batch.append(
                SftRow(
                    f"replay_{cursor}",
                    "replay",
                    cursor,
                    tuple(ids[: n + 1]),
                    (0,) + (1,) * n,
                    1,
                    n + 1,
                    n,
                )
            )
            quota -= n
            cursor += 1
        batches.append(batch)
    return batches


def replay_record(batch):
    return digest([(r.h_int, r.input_ids, r.loss_mask) for r in batch])


def plan_replay(schedules, draws):
    validate_draws(draws)
    manifest = {
        "generation": GENERATION,
        "chat_marker_hits": 0,
        "rows": draws,
        "sha256": digest(draws),
        "shards": {},
    }
    batches = {}
    for i, seed in enumerate(SEEDS):
        chat = [chat_record(batch) for batch in schedules[seed]]
        if digest(chat) != EXPECTED_SCHEDULES[str(seed)]:
            raise ValueError("Unsealed chat schedule")
        counts = [row["code"] + row["math"] for row in chat]
        quotas = replay_quotas(counts)
        batches[seed] = slice_shard(draws, seed, quotas)
        manifest["shards"][str(seed)] = {
            "offset": i * SHARD,
            "sha256": digest(draws[i * SHARD : (i + 1) * SHARD]),
            "chat": chat,
            "quotas": quotas,
            "prefixes": [replay_record(batch) for batch in batches[seed]],
            "rows_used": sum(map(len, batches[seed])),
            "share": sum(quotas) / (sum(counts) + sum(quotas)),
            "mean_share": sum(r / (r + c) for r, c in zip(quotas, counts)) / 128,
        }
    return manifest, batches


def stream_ce(lm, hidden, target, supervised):
    logits = lm.head(hidden[supervised].float()).float()
    return torch.nn.functional.cross_entropy(
        logits, target[supervised], reduction="sum"
    )


def objective(chat_ce, replay_ce, chat_labels, replay_labels, replay_on):
    if chat_labels <= 0 or replay_labels < 0:
        raise ValueError("Empty chat or negative replay")
    return (chat_ce + float(replay_on) * replay_ce) / (chat_labels + replay_labels)
