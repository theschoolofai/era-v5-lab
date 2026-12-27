"""Study 59 synthetic digit copy/reverse & drift addition tasks (Study 59 locked design).

Strictly implements:
- PCG64(5900) generating successive 8-tuples of integers in [0, 10), rejecting palindromes
  and repeats modulo reversal, preserving leading zeros.
- Splits: 1,280 train, 32 CPU probe, 512 sealed test, 512 sealed drift.
- Singleton symbol IDs from pinned tokenizer (e6b93a93...), no special tokens:
  - Copy:    C<x>=<x>          (18 tokens, score exact 8 answer tokens)
  - Reverse: R<x>=<rev(x)>     (18 tokens, score exact 8 answer tokens)
  - Drift:   <x[:4]>+<x[4:]>=<5-digit zero-padded sum> (15 tokens, score exact 5 answer tokens)
- Seeds 5911..5914 each permute 1,280 train IDs once via fresh PCG64(seed); pair order C, R.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from tokenizers import Tokenizer

EXPECTED_CKPT_SHA256 = "010db1b2640783941b05033d5e4b599c14ce4ddaefc2299c821f1d0f58b226d1"
EXPECTED_TOK_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"

DATA_SEED = 5900
N_TRAIN = 1280
N_PROBE = 32
N_TEST = 512
N_DRIFT = 512
SEEDS = (5911, 5912, 5913, 5914)
SYMBOLS = tuple("0123456789CR=+")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_symbol_ids(tok_path: Path) -> tuple[dict[str, int], str]:
    tok_sha = sha256_file(tok_path)
    if tok_sha != EXPECTED_TOK_SHA256:
        raise ValueError(f"Tokenizer SHA-256 mismatch: {tok_sha} != {EXPECTED_TOK_SHA256}")
    tok = Tokenizer.from_file(str(tok_path))
    sym_ids: dict[str, int] = {}
    for ch in SYMBOLS:
        if hasattr(tok, "encode"):
            enc = tok.encode(ch, add_special_tokens=False)
            if len(enc.ids) != 1:
                raise ValueError(f"Symbol {ch!r} is not a singleton token: {enc.ids}")
            dec = tok.decode(enc.ids)
            if dec != ch:
                raise ValueError(f"Symbol {ch!r} failed round-trip decode: {dec!r}")
            sym_ids[ch] = int(enc.ids[0])
        else:
            tid = tok.token_to_id(ch)
            if tid is None:
                raise ValueError(f"Symbol {ch!r} missing from tokenizer vocabulary")
            if tok.id_to_token(tid) != ch:
                raise ValueError(f"Symbol {ch!r} failed id_to_token round-trip: {tok.id_to_token(tid)!r}")
            sym_ids[ch] = int(tid)
    if len(set(sym_ids.values())) != len(SYMBOLS):
        raise ValueError("Duplicate token IDs across symbols")
    return sym_ids, tok_sha


@dataclass(frozen=True)
class TaskPair:
    idx: int
    digits: str
    c_ids: tuple[int, ...]     # len 18: C + x + = + x
    r_ids: tuple[int, ...]     # len 18: R + x + = + rev(x)
    c_mask: tuple[bool, ...]   # len 18: False*10 + True*8
    r_mask: tuple[bool, ...]   # len 18: False*10 + True*8


@dataclass(frozen=True)
class DriftItem:
    idx: int
    digits: str
    sum_str: str
    ids: tuple[int, ...]       # len 15: x[:4] + '+' + x[4:] + '=' + sum_str(5)
    mask: tuple[bool, ...]     # len 15: False*10 + True*5


def _encode_chars(s: str, sym_ids: dict[str, int]) -> tuple[int, ...]:
    return tuple(sym_ids[ch] for ch in s)


def build_study59_data(tok_path: Path) -> dict[str, Any]:
    sym_ids, tok_sha = load_symbol_ids(tok_path)
    total_needed = N_TRAIN + N_PROBE + N_TEST + N_DRIFT
    rng = np.random.Generator(np.random.PCG64(DATA_SEED))

    strings: list[str] = []
    seen_canon: set[str] = set()
    while len(strings) < total_needed:
        tup = rng.integers(0, 10, size=8)
        s = "".join(str(int(d)) for d in tup)
        rev = s[::-1]
        if s == rev:
            continue
        canon = s if s < rev else rev
        if canon in seen_canon:
            continue
        seen_canon.add(canon)
        strings.append(s)

    train_strs = strings[:N_TRAIN]
    probe_strs = strings[N_TRAIN : N_TRAIN + N_PROBE]
    test_strs = strings[N_TRAIN + N_PROBE : N_TRAIN + N_PROBE + N_TEST]
    drift_strs = strings[N_TRAIN + N_PROBE + N_TEST :]

    pair_mask = (False,) * 10 + (True,) * 8
    drift_mask = (False,) * 10 + (True,) * 5

    def make_pairs(xs: list[str]) -> list[TaskPair]:
        out: list[TaskPair] = []
        for i, x in enumerate(xs):
            rev = x[::-1]
            c_str = f"C{x}={x}"
            r_str = f"R{x}={rev}"
            out.append(
                TaskPair(
                    idx=i,
                    digits=x,
                    c_ids=_encode_chars(c_str, sym_ids),
                    r_ids=_encode_chars(r_str, sym_ids),
                    c_mask=pair_mask,
                    r_mask=pair_mask,
                )
            )
        return out

    def make_drifts(xs: list[str]) -> list[DriftItem]:
        out: list[DriftItem] = []
        for i, x in enumerate(xs):
            a = int(x[:4])
            b = int(x[4:])
            s_str = f"{a + b:05d}"
            full = f"{x[:4]}+{x[4:]}={s_str}"
            out.append(
                DriftItem(
                    idx=i,
                    digits=x,
                    sum_str=s_str,
                    ids=_encode_chars(full, sym_ids),
                    mask=drift_mask,
                )
            )
        return out

    train_pairs = make_pairs(train_strs)
    probe_pairs = make_pairs(probe_strs)
    test_pairs = make_pairs(test_strs)
    drift_items = make_drifts(drift_strs)

    # Seed permutations of 1,280 train IDs
    seed_perms: dict[int, list[int]] = {}
    for sd in SEEDS:
        prng = np.random.Generator(np.random.PCG64(sd))
        seed_perms[sd] = [int(i) for i in prng.permutation(N_TRAIN)]

    # Strict zero-overlap modulo reversal across all four splits
    def canon_set(xs: list[str]) -> set[str]:
        return {min(s, s[::-1]) for s in xs}

    sets = [canon_set(train_strs), canon_set(probe_strs), canon_set(test_strs), canon_set(drift_strs)]
    pairwise_overlaps = 0
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            pairwise_overlaps += len(sets[i] & sets[j])
    palindromes = sum(1 for s in strings if s == s[::-1])

    manifest_obj = {
        "data_seed": DATA_SEED,
        "tok_sha256": tok_sha,
        "sym_ids": sym_ids,
        "n_train": len(train_pairs),
        "n_probe": len(probe_pairs),
        "n_test": len(test_pairs),
        "n_drift": len(drift_items),
        "train_sha": hashlib.sha256("\n".join(train_strs).encode()).hexdigest(),
        "probe_sha": hashlib.sha256("\n".join(probe_strs).encode()).hexdigest(),
        "test_sha": hashlib.sha256("\n".join(test_strs).encode()).hexdigest(),
        "drift_sha": hashlib.sha256("\n".join(drift_strs).encode()).hexdigest(),
        "seed_perms_sha": {
            str(sd): hashlib.sha256(json.dumps(seed_perms[sd]).encode()).hexdigest() for sd in SEEDS
        },
        "pair_mask": list(pair_mask),
        "drift_mask": list(drift_mask),
    }
    manifest_sha256 = hashlib.sha256(
        json.dumps(manifest_obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    return {
        "sym_ids": sym_ids,
        "tok_sha256": tok_sha,
        "train": train_pairs,
        "probe": probe_pairs,
        "test": test_pairs,
        "drift": drift_items,
        "seed_perms": seed_perms,
        "manifest_obj": manifest_obj,
        "manifest_sha256": manifest_sha256,
        "audit": {
            "n_train": len(train_pairs),
            "n_probe": len(probe_pairs),
            "n_test": len(test_pairs),
            "n_drift": len(drift_items),
            "palindromes": palindromes,
            "reversal_overlaps": pairwise_overlaps,
            "all_lengths_ok": all(len(p.c_ids) == 18 and len(p.r_ids) == 18 and sum(p.c_mask) == 8 for p in train_pairs + probe_pairs + test_pairs)
            and all(len(d.ids) == 15 and sum(d.mask) == 5 for d in drift_items),
            "pass": (
                len(train_pairs) == N_TRAIN
                and len(probe_pairs) == N_PROBE
                and len(test_pairs) == N_TEST
                and len(drift_items) == N_DRIFT
                and palindromes == 0
                and pairwise_overlaps == 0
            ),
        },
    }
