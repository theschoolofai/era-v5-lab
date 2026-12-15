"""Correctness of the KAS V2 input embedding and output head on every token ID of the frozen p1536 byte table.

``test_every_id.py`` covers the older z-normalised KE2 input and the dense head. It does not touch the KAS V2 path the
V5 model trains: ``head_v5.embedding_head.KASInput`` (byte lookup + ``embedding_bag``, never the token x D code) and
``KASHead`` (position scores, ``embedding_bag`` over the byte occupancy, ``beta[L]``, unigram, rank-64 correction).
This file checks both against the contract written out in float64 (``teams/04-ke2/fixtures/kas_v2/README.md``):

    code[v]    = (positions[v] @ Phi).reshape(D)            positions[v] = G[byte_p] / sqrt(L) in column p < L, else 0
    E[v]       = code[v] @ W_proj.T
    logit[n,v] = beta[L_v] * <positions[v], (h_n @ W_out).reshape(C, 32)>_F + unigram[v] + (h_n @ tok_c.T) @ tok_u[v]

Codecs: ``onehot8192`` (G = I(256), Phi = I(32), D = 8192, the production default) on every check, and ``lab2048``
(the public #765 fixture's G 256x64 and Phi 32x32, D = 2048) on the input and head checks and the code norm.

1. Table: 131,072 distinct byte rows, lengths 1..32 (the frozen p1536 table, pinned by its content hash).
2. Codec: every ``onehot8192`` code has unit L2 norm (float64, 1e-12), exactly L non-zeros each equal to 1/sqrt(L), and
   the bytes read back from the non-zero cells are the table row and look up to the same ID. The code equals an
   independent construction from the bytes. ``lab2048`` codes have unit norm, and the fixture's 48 codes are
   reproduced from the table's own rows.
3. KASInput: ``forward(ids)`` equals the float64 ``codes @ projection.weight.T`` for every ID (widths 64 and 512; the
   framework's fp32 tolerance 1e-5 on each row's relative error), and the gradient with respect to
   ``projection.weight`` over a chunk equals the float64 gradient (fp32 gradient tolerance 5e-5).
4. KASHead: eval, ``tok_dropout = 0``, random hidden states and random non-trivial parameters, the logits of ALL
   131,072 IDs equal the float64 formula. The full logit and each term alone (byte term, unigram, correction) are
   compared, so a small term is not hidden behind a large one.
5. Negative controls: the checks above must be able to fail. Two IDs' byte rows swapped in the table given to the
   input (or to the head) but not to the reference are flagged on exactly those two IDs; one projection weight cell
   perturbed is flagged on exactly the IDs that use that cell.

Environment:
  KE2_FROZEN_TABLE=PATH     the p1536 raw_table_P32.npz; default: the committed ``results/tables/p1536-s0/raw_table_P32.npz``
  KE2_EVERY_ID_FULL=1       all 131,072 IDs for checks 1-3 (default: a fixed sample, see ``ids_under_test``); the head
                            check always covers all 131,072 IDs
  KE2_EVERY_ID_REPORT=PATH  append one JSON line per check (worst errors) for the run log
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import pytest
import torch

from ke2.config import TEAM_DIR
from ke2.tables import ByteTable

TEAMS_DIR = TEAM_DIR.parent
for _p in (TEAMS_DIR / "06-performance",):
    if str(_p) not in sys.path:
        sys.path.append(str(_p))

from correctness.framework import TOLERANCES  # noqa: E402  Team 6
from head_v5.embedding_head import KAS, KASCodec, KASHead, KASInput  # noqa: E402  Team 6

# Aliases: pr-guard's email check misreads dotted pytest decorators as addresses.
fixture = pytest.fixture
parametrize = pytest.mark.parametrize
pytestmark = pytest.mark.no_kronecker  # nothing here imports kronecker_embeddings

P = 32
V = 131_072
FROZEN_TOKENIZER_SHA256 = "e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b"  # frozen tokenizer notice, 16 Nov
FROZEN_RAW_TABLE_SHA256 = "21072027b19ef6f05d57ead7a2fc9fb4c52129e491186bf38d0ba079e8d5168a"  # build_tables.py, P = 32
ROLE_IDS = (36, 130725, 130726, 130727, 130822)  # <|end_of_text|>, bos, pad, unk, eos: same ids in C3 and p1536
DEFAULT_TABLE = Path(__file__).resolve().parents[1] / "results" / "tables" / "p1536-s0" / f"raw_table_P{P}.npz"
FULL = os.environ.get("KE2_EVERY_ID_FULL") == "1"
REPORT = os.environ.get("KE2_EVERY_ID_REPORT")
CHUNK = 2048  # IDs per chunk: an fp64 code chunk is CHUNK x 8,192 x 8 bytes = 128 MiB
FIXTURE_NPZ = TEAM_DIR / "fixtures" / "kas_v2" / "kas_v2_fixture.npz"
FP32_OUT_TOL, FP32_GRAD_TOL = TOLERANCES[torch.float32]  # 1e-5, 5e-5
CODECS = ["onehot8192", "lab2048"]
WIDTHS = [64, 512]
HEAD_WIDTH = 64
N_HIDDEN = 4


def record(**fields) -> None:
    """One JSON line per check for the run log (KE2_EVERY_ID_REPORT)."""
    fields.update(full=FULL, device="cpu")
    if REPORT:
        with open(REPORT, "a", encoding="utf-8", newline="\n") as f:
            f.write(json.dumps(fields, sort_keys=True) + "\n")


def chunks(ids: np.ndarray, size: int) -> Iterator[np.ndarray]:
    for s in range(0, len(ids), size):
        yield ids[s : s + size]


@fixture(scope="module")
def table() -> ByteTable:
    path = Path(os.environ.get("KE2_FROZEN_TABLE") or DEFAULT_TABLE)
    if not path.is_file():
        pytest.skip(
            f"frozen p1536 table not found at {path}: set KE2_FROZEN_TABLE to its raw_table_P{P}.npz "
            f"(tokenizer sha256 {FROZEN_TOKENIZER_SHA256[:8]}…)"
        )
    return ByteTable.load(path, tokenizer_sha256=FROZEN_TOKENIZER_SHA256)


def ids_under_test(t: ByteTable) -> np.ndarray:
    """Every ID with KE2_EVERY_ID_FULL=1. Otherwise both ends, the special-role IDs, the longest and the shortest
    tokens, and 2,000 random IDs (seed 0): the same sample as test_every_id.py."""
    if FULL:
        return np.arange(t.vocab_size)
    L = t.lengths
    rng = np.random.default_rng(0)
    picks = [
        np.array([0, 1, V - 2, V - 1]),
        np.array(ROLE_IDS),
        np.flatnonzero(L.max() == L)[:64],
        np.flatnonzero(L == 1)[:64],
        rng.choice(V, 2000, replace=False),
    ]
    return np.unique(np.concatenate(picks))


def rows_of(t: ByteTable, ids=None) -> tuple[torch.Tensor, torch.Tensor]:
    """(uint8 rows [n, 32], int64 lengths [n]) of the table, or of the given IDs."""
    rows = torch.from_numpy(np.ascontiguousarray(t.bytes))
    lengths = torch.from_numpy(t.lengths.astype(np.int64))
    if ids is not None:
        idx = torch.as_tensor(np.asarray(ids), dtype=torch.long)
        return rows[idx], lengths[idx]
    return rows, lengths


def make_codec(name: str) -> KASCodec:
    if name == "onehot8192":
        return KASCodec.onehot8192()
    with np.load(FIXTURE_NPZ, allow_pickle=False) as f:  # the public fixture's constants
        return KASCodec(torch.from_numpy(f["G"].copy()), torch.from_numpy(f["Phi"].copy()))


@fixture(scope="module", params=CODECS)
def codec(request) -> KASCodec:
    return make_codec(request.param)


def codec_name(c: KASCodec) -> str:
    return "onehot8192" if c.D == 8192 else "lab2048"


def reference_codes(c: KASCodec, rows: torch.Tensor, lengths: torch.Tensor) -> torch.Tensor:
    """Float64 [n, D] code from the contract, written here from the bytes and the codec's G and Phi (not
    codec.positions): column p < L of the position matrix is G[byte_p] / sqrt(L)."""
    n, p = rows.shape
    pos = torch.zeros(n, c.C, 32, dtype=torch.float64)
    scale = lengths.double().rsqrt()
    for j in range(p):
        live = (j < lengths).nonzero().flatten()
        pos[live, :, j] = c.G[rows[live, j].long()] * scale[live, None]
    return (pos @ c.Phi).reshape(n, c.D)


# --- 1. table ----------------------------------------------------------------------------------------------------


def test_table_is_the_frozen_one(table):
    t = table
    assert (t.kind, t.pos_dim, t.vocab_size) == ("raw", P, V)
    assert t.tokenizer_sha256 == FROZEN_TOKENIZER_SHA256
    assert t.sha256() == FROZEN_RAW_TABLE_SHA256, "not the frozen p1536 raw table"
    assert t.n_truncated == 0 and t.n_empty_rows == 0
    assert int(t.lengths.min()) >= 1 and int(t.lengths.max()) <= P
    distinct = len({t.row(i) for i in range(V)})
    assert distinct == V, f"only {distinct} distinct byte rows of {V}: no code can separate the repeated IDs"
    record(check="kas_table", sha256=t.sha256(), rows=V, distinct_rows=distinct, min_len=int(t.lengths.min()), max_len=int(t.lengths.max()))


# --- 2. codec ----------------------------------------------------------------------------------------------------


def test_onehot_code_structure_and_round_trip(table):
    c = KASCodec.onehot8192()
    t = table
    id_of = {t.row(i): i for i in range(V)}
    ids = ids_under_test(t)
    worst_norm = worst_cell = worst_vs_ref = 0.0
    wrong = []
    for chunk in chunks(ids, CHUNK):
        rows, lengths = rows_of(t, chunk)
        codes = c.codes(rows, lengths)
        assert codes.dtype == torch.float64 and codes.shape == (len(chunk), 8192)
        worst_norm = max(worst_norm, float((codes.norm(dim=1) - 1).abs().max()))
        nz = codes != 0
        L = lengths.numpy()
        assert (nz.sum(1).numpy() == L).all(), "a code does not have exactly L non-zero cells"
        want = lengths.double().rsqrt()
        worst_cell = max(worst_cell, float((codes - nz * want[:, None]).abs().max()))
        worst_vs_ref = max(worst_vs_ref, float((codes - reference_codes(c, rows, lengths)).abs().max()))
        # read the bytes back from the non-zero cells: cell index = byte * 32 + position
        r, cell = nz.nonzero(as_tuple=True)
        byte, pos = cell // 32, cell % 32
        seen = torch.zeros(len(chunk), 32, dtype=torch.int64)
        seen[r, pos] += 1
        assert (seen == (torch.arange(32)[None, :] < lengths[:, None]).long()).all(), "positions are not exactly 0..L-1, once each"
        back = torch.zeros(len(chunk), 32, dtype=torch.uint8)
        back[r, pos] = byte.to(torch.uint8)
        for k, i in enumerate(chunk):
            if id_of.get(back[k, : L[k]].numpy().tobytes()) != i:
                wrong.append(int(i))
    record(check="kas_codec_onehot8192", ids=len(ids), worst_norm_err=worst_norm, worst_cell_err=worst_cell, worst_vs_independent=worst_vs_ref, wrong=len(wrong))
    assert worst_norm <= 1e-12, f"code norm off by {worst_norm:.3e}"
    assert worst_cell <= 1e-15, f"a non-zero cell is not 1/sqrt(L): {worst_cell:.3e}"
    assert worst_vs_ref <= 1e-15, f"codec.codes differs from the contract construction by {worst_vs_ref:.3e}"
    assert not wrong, f"{len(wrong)} IDs do not read back to themselves, first {wrong[:10]}"


def test_lab2048_code_norm_and_fixture(table):
    c = make_codec("lab2048")
    t = table
    ids = ids_under_test(t)
    worst_norm = worst_vs_ref = 0.0
    for chunk in chunks(ids, CHUNK):
        rows, lengths = rows_of(t, chunk)
        codes = c.codes(rows, lengths)
        worst_norm = max(worst_norm, float((codes.norm(dim=1) - 1).abs().max()))
        worst_vs_ref = max(worst_vs_ref, float((codes - reference_codes(c, rows, lengths)).abs().max()))
    with np.load(FIXTURE_NPZ, allow_pickle=False) as f:  # the fixture's 48 real tokens: bytes and codes from the table
        fid = f["ids"].astype(np.int64)
        rows, lengths = rows_of(t, fid)
        assert np.array_equal(rows.numpy(), f["bytes"]) and np.array_equal(lengths.numpy(), f["lengths"]), (
            "fixture bytes differ from the table's rows at the fixture's IDs"
        )
        fixture_err = float((c.codes(rows, lengths) - torch.from_numpy(f["K"])).abs().max())
    record(check="kas_codec_lab2048", ids=len(ids), worst_norm_err=worst_norm, worst_vs_independent=worst_vs_ref, fixture_code_err=fixture_err)
    assert worst_norm <= 1e-12, f"lab2048 code norm off by {worst_norm:.3e}"
    assert worst_vs_ref <= 1e-12, f"codec.codes differs from the contract construction by {worst_vs_ref:.3e}"
    assert fixture_err <= 1e-12, f"codes differ from the fixture's K by {fixture_err:.3e}"


# --- 3. KASInput ----------------------------------------------------------------------------------------------------


def input_module(c: KASCodec, rows, lengths, width: int, seed: int = 0) -> KASInput:
    torch.manual_seed(seed)
    return KASInput(rows, lengths, width, c)


def input_rel_errors(m: KASInput, c: KASCodec, ref_rows, ref_lengths, ids: np.ndarray, w_ref=None) -> tuple[np.ndarray, float]:
    """(per-ID relative error [n], max abs error) of m(ids) against the float64 dense codes @ W.T, on the reference's rows."""
    if w_ref is None:
        w_ref = m.projection.weight.detach().double()
    errs, absmax = [], 0.0
    with torch.no_grad():
        for chunk in chunks(ids, CHUNK):
            sel = torch.from_numpy(chunk)
            ref = c.codes(ref_rows[sel], ref_lengths[sel]) @ w_ref.T
            got = m(sel).double()
            errs.append(((got - ref).norm(dim=1) / ref.norm(dim=1)).numpy())
            absmax = max(absmax, float((got - ref).abs().max()))
    return np.concatenate(errs), absmax


@parametrize("width", WIDTHS)
def test_input_matches_float64_dense_codes(table, codec, width):
    t = table
    rows, lengths = rows_of(t)
    ids = ids_under_test(t)
    m = input_module(codec, rows, lengths, width)
    errs, absmax = input_rel_errors(m, codec, rows, lengths, ids)
    k = int(errs.argmax())

    # gradient wrt projection.weight over one chunk against the float64 dense gradient, same cotangent
    first = torch.from_numpy(ids[:CHUNK])
    g = torch.Generator().manual_seed(1)
    cot = torch.randn(len(first), width, generator=g, dtype=torch.float64)
    (m(first).double() * cot).sum().backward()
    w_ref = m.projection.weight.detach().double().clone().requires_grad_(True)
    ((codec.codes(rows[first], lengths[first]) @ w_ref.T) * cot).sum().backward()
    grad_err = float((m.projection.weight.grad.double() - w_ref.grad).norm() / w_ref.grad.norm())
    grad_abs = float((m.projection.weight.grad.double() - w_ref.grad).abs().max())

    record(
        check="kas_input",
        codec=codec_name(codec),
        width=width,
        ids=len(ids),
        tol=FP32_OUT_TOL,
        worst_row_rel_err=float(errs[k]),
        worst_row_id=int(ids[k]),
        max_abs_err=absmax,
        grad_ids=len(first),
        grad_rel_err=grad_err,
        grad_max_abs_err=grad_abs,
        grad_tol=FP32_GRAD_TOL,
    )
    assert errs[k] <= FP32_OUT_TOL, f"ID {ids[k]}: row rel_err {errs[k]:.3e} > {FP32_OUT_TOL}"
    assert grad_err <= FP32_GRAD_TOL, f"projection gradient rel_err {grad_err:.3e} > {FP32_GRAD_TOL}"


# --- 4. KASHead --------------------------------------------------------------------------------------------------


def head_module(c: KASCodec, rows, lengths, width: int = HEAD_WIDTH, seed: int = 0) -> KASHead:
    """Eval head, no dropout, every term non-trivial: beta in [0.5, 1.5] for every length, unigram amplitude 20,
    tok_u std 0.1 (the default init std is 0.0025, so the correction would be nearly nothing)."""
    torch.manual_seed(seed)
    head = KASHead(rows, lengths, width, c, tok_dropout=0.0).eval()
    with torch.no_grad():
        head.beta.copy_(0.5 + torch.rand(33))
        head.unigram.copy_(torch.randn(len(rows)) * 20.0)
        head.tok_u.copy_(torch.randn(len(rows), 64) * 0.1)
    return head


def reference_logits(head: KASHead, c: KASCodec, rows, lengths, h: torch.Tensor) -> dict[str, torch.Tensor]:
    """Float64 logit terms [n, V] from the contract: byte term (beta[L] * Frobenius inner product of the position
    matrix with S = (h @ W_out).reshape(C, 32)), unigram, correction."""
    h64 = h.double()
    S = (h64 @ head.W_out.detach().double()).reshape(len(h), c.C, 32)
    byte = torch.empty(len(h), len(rows), dtype=torch.float64)
    for s in range(0, len(rows), CHUNK):
        pos = c.positions(rows[s : s + CHUNK], lengths[s : s + CHUNK])  # [m, C, 32]
        byte[:, s : s + CHUNK] = torch.einsum("vcp,ncp->nv", pos, S)
    byte *= head.beta.detach().double()[lengths][None, :]
    uni = head.unigram.detach().double()[None, :].expand(len(h), -1)
    corr = (h64 @ head.tok_c.detach().double().T) @ head.tok_u.detach().double().T
    return {"byte": byte, "unigram": uni, "correction": corr}


def head_hidden(width: int = HEAD_WIDTH, n: int = N_HIDDEN) -> torch.Tensor:
    return torch.randn(n, width, generator=torch.Generator().manual_seed(2)) * 3.0


def isolate(head: KASHead, term: str) -> None:
    """Zero the other terms in place so that this term alone is compared."""
    with torch.no_grad():
        if term != "byte":
            head.beta.zero_()
        if term != "unigram":
            head.unigram.zero_()
        if term != "correction":
            head.tok_u.zero_()


def logit_errors(head: KASHead, ref: torch.Tensor, h: torch.Tensor) -> tuple[float, float, np.ndarray]:
    """(max abs err, max abs err / max |logit|, per-ID worst scaled error [V])."""
    with torch.no_grad():
        got = head(h).double()
    diff = (got - ref).abs()
    scale = float(ref.abs().max())
    return float(diff.max()), float(diff.max()) / scale, (diff.max(dim=0).values / scale).numpy()


def test_head_matches_float64_formula_on_every_id(table, codec):
    rows, lengths = rows_of(table)
    h = head_hidden()
    out = {}
    for term in ("full", "byte", "unigram", "correction"):
        head = head_module(codec, rows, lengths)
        ref_terms = reference_logits(head, codec, rows, lengths, h)  # from the random parameters, before isolating
        if term != "full":
            isolate(head, term)
            ref = ref_terms[term]
        else:
            ref = ref_terms["byte"] + ref_terms["unigram"] + ref_terms["correction"]
        abs_err, rel_err, _ = logit_errors(head, ref, h)
        out[term] = (abs_err, rel_err, float(ref.abs().max()))
    record(
        check="kas_head",
        codec=codec_name(codec),
        width=HEAD_WIDTH,
        ids=V,
        n_hidden=N_HIDDEN,
        tol=FP32_OUT_TOL,
        **{f"{k}_max_abs_err": v[0] for k, v in out.items()},
        **{f"{k}_rel_to_max_logit": v[1] for k, v in out.items()},
        **{f"{k}_max_abs_logit": v[2] for k, v in out.items()},
    )
    for term, (abs_err, rel_err, _) in out.items():
        assert rel_err <= FP32_OUT_TOL, f"{term}: max abs err {abs_err:.3e} is {rel_err:.3e} of the largest logit > {FP32_OUT_TOL}"


# --- 5. negative controls ----------------------------------------------------------------------------------------


def swap_two_ids(rows: torch.Tensor, lengths: torch.Tensor, a: int, b: int) -> tuple[torch.Tensor, torch.Tensor]:
    r, n = rows.clone(), lengths.clone()
    r[[a, b]], n[[a, b]] = rows[[b, a]], lengths[[b, a]]
    return r, n


def pick_swap(t: ByteTable, ids: np.ndarray) -> tuple[int, int]:
    """Two tested IDs with different lengths and different first bytes, so the swap changes both their codes and beta[L]."""
    a = int(ids[0])
    for b in ids[1:]:
        if t.lengths[b] != t.lengths[a] and t.bytes[b, 0] != t.bytes[a, 0]:
            return a, int(b)
    raise AssertionError("no swap partner in the sample")


def test_control_swapped_rows_in_input_are_detected(table):
    t = table
    codec = KASCodec.onehot8192()
    rows, lengths = rows_of(t)
    ids = ids_under_test(t)
    a, b = pick_swap(t, ids)
    bad_rows, bad_lengths = swap_two_ids(rows, lengths, a, b)
    m = input_module(codec, bad_rows, bad_lengths, 64)  # input built on the swapped table, reference on the true one
    errs, _ = input_rel_errors(m, codec, rows, lengths, ids)
    flagged = ids[errs > FP32_OUT_TOL]
    record(check="kas_control_input_swap", swapped=[a, b], flagged=flagged.tolist(), worst_flagged_err=float(errs.max()))
    assert sorted(flagged.tolist()) == sorted([a, b]), f"expected exactly the swapped IDs {a}, {b}, flagged {flagged[:10].tolist()}"
    # and the same module built on the true table is clean on those IDs
    clean = input_module(codec, rows, lengths, 64)
    assert input_rel_errors(clean, codec, rows, lengths, np.array([a, b]))[0].max() <= FP32_OUT_TOL


def test_control_swapped_rows_in_head_are_detected(table):
    t = table
    codec = KASCodec.onehot8192()
    rows, lengths = rows_of(t)
    a, b = pick_swap(t, ids_under_test(t))
    bad_rows, bad_lengths = swap_two_ids(rows, lengths, a, b)
    h = head_hidden()
    head = head_module(codec, bad_rows, bad_lengths)  # head built on the swapped table, reference on the true one
    ref_terms = reference_logits(head, codec, rows, lengths, h)
    ref = ref_terms["byte"] + ref_terms["unigram"] + ref_terms["correction"]
    _, rel, per_id = logit_errors(head, ref, h)
    flagged = np.flatnonzero(per_id > FP32_OUT_TOL)
    record(check="kas_control_head_swap", swapped=[a, b], flagged=flagged.tolist(), worst_rel_to_max_logit=rel)
    assert sorted(flagged.tolist()) == sorted([a, b]), f"expected exactly the swapped IDs {a}, {b}, flagged {flagged[:10].tolist()}"
    ok = head_module(codec, rows, lengths)  # the same head on the true table agrees everywhere
    ok_terms = reference_logits(ok, codec, rows, lengths, h)
    assert logit_errors(ok, ok_terms["byte"] + ok_terms["unigram"] + ok_terms["correction"], h)[1] <= FP32_OUT_TOL


@parametrize("delta", [1e-3, 1e-4])
def test_control_perturbed_cell_weight_is_detected(table, delta):
    t = table
    codec = KASCodec.onehot8192()
    rows, lengths = rows_of(t)
    ids = ids_under_test(t)
    m = input_module(codec, rows, lengths, 64)
    w_true = m.projection.weight.detach().double().clone()
    first = int(ids[0])
    byte, pos = int(t.bytes[first, 0]), 0  # the cell (byte, position 0) of the first tested ID
    with torch.no_grad():
        m.projection.weight[0, byte * 32 + pos] += delta  # reference keeps the unperturbed weight
    errs, _ = input_rel_errors(m, codec, rows, lengths, ids, w_ref=w_true)
    uses_cell = (t.bytes[ids, pos] == byte) & (pos < t.lengths[ids])
    flagged = errs > FP32_OUT_TOL
    record(check="kas_control_cell", delta=delta, ids_using_cell=int(uses_cell.sum()), flagged=int(flagged.sum()), min_err_on_users=float(errs[uses_cell].min()))
    assert uses_cell.sum() >= 1
    assert np.array_equal(flagged, uses_cell), "the flagged IDs are not exactly the IDs that use the perturbed cell"


def test_kas_wrapper_shares_one_codec(table):
    """KAS(...) is what the model builds: its input and head must be the modules checked above, on one codec."""
    t = table
    rows, lengths = rows_of(t)
    kas = KAS(rows, lengths, 64, tok_dropout=0.0)
    assert kas.input.codec is kas.head.codec is kas.codec
    ids = torch.from_numpy(ids_under_test(t)[:CHUNK])
    with torch.no_grad():
        ref = kas.codec.codes(rows[ids], lengths[ids]) @ kas.input.projection.weight.detach().double().T
        err = float(((kas.input(ids).double() - ref).norm(dim=1) / ref.norm(dim=1)).max())
    assert err <= FP32_OUT_TOL
