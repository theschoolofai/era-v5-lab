"""Study 57 pure programmatic arithmetic quartet generator, splits, and counter streams.

Strictly follows ASTRA2_STUDY57_DESIGN.md:
- Lexicographic pairs 10 <= a < b <= 99 shuffled with PCG64(5700).
- Repeatedly take first 4 remaining pairs with distinct sums, removing only those 4.
- Stop at 752 quartets; allocate in exact order:
  64 cpu_grad, 16 cpu_probe, 384 train, 16 gpu_probe, 16 retention, 256 final.
- Exact ASCII prompt without specials:
  '{a} + {b} = ?\\nA) {s0}\\nB) {s1}\\nC) {s2}\\nD) {s3}\\nAnswer:'
- One common cyclic left rotation per quartet so every label A/B/C/D wins once.
- Retention scores plain '{a} + {b} = {sum}\\n' after first token.
- Independent counter-stream action uniforms keyed by (seed, step, prompt_idx, draw_idx).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any

import numpy as np

MASTER_SEED = 5700
ANSWER_LETTERS = (" A", " B", " C", " D")
EXPECTED_ANSWER_IDS = (356, 419, 364, 416)
TOTAL_QUARTETS = 752
SPLIT_SIZES = (
    ("cpu_grad", 64),
    ("cpu_probe", 16),
    ("train", 384),
    ("gpu_probe", 16),
    ("retention", 16),
    ("final", 256),
)
QUARTETS_PER_BATCH = 8
GROUP_SIZE = 8


@dataclass(frozen=True)
class PromptItem:
    quartet_id: str
    pair_idx: int
    a: int
    b: int
    answer: int
    choices: tuple[int, int, int, int]
    rotation: int
    correct_pos: int
    prompt_text: str
    prompt_ids: tuple[int, ...]


@dataclass(frozen=True)
class Quartet:
    quartet_id: str
    split: str
    pairs: tuple[tuple[int, int], tuple[int, int], tuple[int, int], tuple[int, int]]
    sums: tuple[int, int, int, int]
    # Pre-verified prompts for all 4 cyclic left rotations (rot = 0, 1, 2, 3)
    by_rotation: tuple[tuple[PromptItem, ...], ...]


@dataclass(frozen=True)
class RetentionItem:
    item_id: str
    a: int
    b: int
    answer: int
    text: str
    token_ids: tuple[int, ...]
    predicted_utf8_bytes: int


def format_prompt(a: int, b: int, choices: tuple[int, int, int, int]) -> str:
    s0, s1, s2, s3 = choices
    return f"{a} + {b} = ?\nA) {s0}\nB) {s1}\nC) {s2}\nD) {s3}\nAnswer:"


def verify_answer_tokens(tokenizer: Any) -> tuple[int, int, int, int]:
    ids: list[int] = []
    for letter in ANSWER_LETTERS:
        enc = tokenizer.encode(letter, add_special_tokens=False).ids
        if len(enc) != 1:
            raise ValueError(f"Answer letter {letter!r} is not a single token: {enc}")
        ids.append(int(enc[0]))
    if tuple(ids) != EXPECTED_ANSWER_IDS:
        raise ValueError(f"Expected answer token IDs {EXPECTED_ANSWER_IDS}, got {tuple(ids)}")
    return tuple(ids)  # type: ignore[return-value]


def build_quartet_splits(tokenizer: Any, master_seed: int = MASTER_SEED) -> dict[str, Any]:
    """Build all 752 disjoint quartets, verify 100% boundary parity & verifier labels, and hash."""
    ans_ids = verify_answer_tokens(tokenizer)
    lex_pairs = [(a, b) for a in range(10, 100) for b in range(a + 1, 100)]
    rng = np.random.Generator(np.random.PCG64(master_seed))
    perm = rng.permutation(len(lex_pairs))
    remaining = [lex_pairs[int(i)] for i in perm]

    raw_quartets: list[tuple[tuple[int, int], ...]] = []
    for _ in range(TOTAL_QUARTETS):
        picked_idx: list[int] = []
        picked_pairs: list[tuple[int, int]] = []
        seen_sums: set[int] = set()
        for idx, (a, b) in enumerate(remaining):
            s = a + b
            if s not in seen_sums:
                seen_sums.add(s)
                picked_idx.append(idx)
                picked_pairs.append((a, b))
                if len(picked_pairs) == 4:
                    break
        if len(picked_pairs) != 4:
            raise RuntimeError(f"Could not form quartet {len(raw_quartets)}")
        # Remove only those four pairs in reverse index order
        for idx in reversed(picked_idx):
            remaining.pop(idx)
        raw_quartets.append(tuple(picked_pairs))

    assert len(raw_quartets) == TOTAL_QUARTETS
    # Verify zero operand-pair reuse even reversed across all 752 quartets
    seen_unordered: set[tuple[int, int]] = set()
    for q_pairs in raw_quartets:
        sums = [a + b for a, b in q_pairs]
        if len(set(sums)) != 4:
            raise ValueError(f"Duplicate sums inside quartet {q_pairs}")
        for a, b in q_pairs:
            if not (10 <= a < b <= 99):
                raise ValueError(f"Out-of-range pair {(a, b)}")
            key = (min(a, b), max(a, b))
            if key in seen_unordered:
                raise ValueError(f"Duplicate operand pair {key}")
            seen_unordered.add(key)
    assert len(seen_unordered) == 4 * TOTAL_QUARTETS

    # Allocate splits sequentially
    splits: dict[str, list[Quartet]] = {}
    retention_items: list[RetentionItem] = []
    boundary_checked = 0
    boundary_failed = 0
    verifier_wrong = 0

    cursor = 0
    for split_name, count in SPLIT_SIZES:
        q_list: list[Quartet] = []
        for qi in range(count):
            q_pairs = raw_quartets[cursor]
            cursor += 1
            q_id = f"{split_name}_q{qi:03d}"
            sums = tuple(a + b for a, b in q_pairs)
            assert len(sums) == 4

            by_rot: list[tuple[PromptItem, ...]] = []
            for rot in range(4):
                # Common cyclic left rotation by rot
                choices = tuple(sums[(i + rot) % 4] for i in range(4))
                rot_items: list[PromptItem] = []
                winners: list[int] = []
                for pi, (a, b) in enumerate(q_pairs):
                    ans = a + b
                    c_pos = (pi - rot) % 4
                    if choices[c_pos] != ans:
                        verifier_wrong += 1
                    winners.append(c_pos)
                    prompt = format_prompt(a, b, choices)
                    p_ids = tuple(int(x) for x in tokenizer.encode(prompt, add_special_tokens=False).ids)
                    for letter, exp_id in zip(ANSWER_LETTERS, ans_ids):
                        boundary_checked += 1
                        full_ids = tuple(
                            int(x) for x in tokenizer.encode(prompt + letter, add_special_tokens=False).ids
                        )
                        if full_ids != (*p_ids, exp_id):
                            boundary_failed += 1
                    rot_items.append(
                        PromptItem(
                            quartet_id=q_id,
                            pair_idx=pi,
                            a=a,
                            b=b,
                            answer=ans,
                            choices=choices,  # type: ignore[arg-type]
                            rotation=rot,
                            correct_pos=c_pos,
                            prompt_text=prompt,
                            prompt_ids=p_ids,
                        )
                    )
                if sorted(winners) != [0, 1, 2, 3]:
                    verifier_wrong += 1
                by_rot.append(tuple(rot_items))

            q_list.append(
                Quartet(
                    quartet_id=q_id,
                    split=split_name,
                    pairs=q_pairs,  # type: ignore[arg-type]
                    sums=sums,      # type: ignore[arg-type]
                    by_rotation=tuple(by_rot),
                )
            )

            if split_name == "retention":
                for pi, (a, b) in enumerate(q_pairs):
                    ans = a + b
                    txt = f"{a} + {b} = {ans}\n"
                    enc = tokenizer.encode(txt, add_special_tokens=False)
                    t_ids = tuple(int(x) for x in enc.ids)
                    if len(t_ids) < 2:
                        raise ValueError(f"Retention text too short: {txt!r} -> {t_ids}")
                    first_end = int(enc.offsets[0][1])
                    pred_bytes = len(txt[first_end:].encode("utf-8"))
                    if pred_bytes <= 0:
                        raise ValueError(f"Nonpositive predicted bytes for {txt!r}")
                    retention_items.append(
                        RetentionItem(
                            item_id=f"{q_id}_p{pi}",
                            a=a,
                            b=b,
                            answer=ans,
                            text=txt,
                            token_ids=t_ids,
                            predicted_utf8_bytes=pred_bytes,
                        )
                    )
        splits[split_name] = q_list

    assert cursor == TOTAL_QUARTETS
    if boundary_failed != 0 or verifier_wrong != 0:
        raise ValueError(
            f"Verification failed: boundary_failed={boundary_failed}, verifier_wrong={verifier_wrong}"
        )

    manifest_obj = {
        "master_seed": master_seed,
        "answer_letters": list(ANSWER_LETTERS),
        "answer_token_ids": list(ans_ids),
        "total_quartets": TOTAL_QUARTETS,
        "splits": {
            sname: [
                {
                    "quartet_id": q.quartet_id,
                    "pairs": [list(p) for p in q.pairs],
                    "sums": list(q.sums),
                }
                for q in splits[sname]
            ]
            for sname, _ in SPLIT_SIZES
        },
        "retention_items": [
            {
                "item_id": it.item_id,
                "text_hex": it.text.encode("ascii").hex(),
                "token_ids": list(it.token_ids),
                "predicted_utf8_bytes": it.predicted_utf8_bytes,
            }
            for it in retention_items
        ],
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "master_seed": master_seed,
        "answer_token_ids": ans_ids,
        "splits": splits,
        "retention": retention_items,
        "manifest_sha256": manifest_sha256,
        "manifest_obj": manifest_obj,
        "verification": {
            "total_quartets": TOTAL_QUARTETS,
            "unique_unordered_pairs": len(seen_unordered),
            "split_collisions": 0,
            "boundary_checked": boundary_checked,
            "boundary_failed": boundary_failed,
            "verifier_wrong": verifier_wrong,
        },
    }


def make_cpu_grad_batches(quartets: list[Quartet], seed: int = 5702) -> list[list[PromptItem]]:
    """Manifest order, 8 batches of 8 quartets (32 prompts/batch), rotations uniform 0..3 from PCG64(seed)."""
    assert len(quartets) == 64
    rng = np.random.Generator(np.random.PCG64(seed))
    rotations = rng.integers(0, 4, size=len(quartets))
    batches: list[list[PromptItem]] = []
    for bi in range(8):
        batch: list[PromptItem] = []
        for qi in range(bi * QUARTETS_PER_BATCH, (bi + 1) * QUARTETS_PER_BATCH):
            rot = int(rotations[qi])
            batch.extend(quartets[qi].by_rotation[rot])
        assert len(batch) == 32
        batches.append(batch)
    return batches


def make_train_batches(quartets: list[Quartet], seed: int) -> list[list[PromptItem]]:
    """PCG64(seed) permutes 384 train quartets then draws rotations uniformly 0..3 -> 48 batches of 32 prompts."""
    assert len(quartets) == 384
    rng = np.random.Generator(np.random.PCG64(seed))
    perm = rng.permutation(len(quartets))
    rotations = rng.integers(0, 4, size=len(quartets))
    ordered = [quartets[int(i)] for i in perm]
    batches: list[list[PromptItem]] = []
    for bi in range(48):
        batch: list[PromptItem] = []
        for qi in range(bi * QUARTETS_PER_BATCH, (bi + 1) * QUARTETS_PER_BATCH):
            rot = int(rotations[qi])
            batch.extend(ordered[qi].by_rotation[rot])
        assert len(batch) == 32
        batches.append(batch)
    return batches


def all_rotation_prompts(quartets: list[Quartet]) -> list[PromptItem]:
    """Expand quartets across all 4 cyclic left rotations (16 prompts/quartet)."""
    out: list[PromptItem] = []
    for q in quartets:
        for rot in range(4):
            out.extend(q.by_rotation[rot])
    return out


def action_uniforms_counter(seed: int, step: int, n_prompts: int = 32, group_size: int = GROUP_SIZE) -> np.ndarray:
    """Independent counter stream keyed by (seed, step, prompt_idx, draw_idx), shared across arms."""
    out = np.empty((n_prompts, group_size), dtype=np.float64)
    for pi in range(n_prompts):
        for di in range(group_size):
            digest = hashlib.sha256(f"s57_act|{seed}|{step}|{pi}|{di}".encode("ascii")).digest()
            u64 = int.from_bytes(digest[:8], "little")
            # Exact 53-bit uniform in [0, 1)
            out[pi, di] = (u64 >> 11) * (2.0**-53)
    return out
