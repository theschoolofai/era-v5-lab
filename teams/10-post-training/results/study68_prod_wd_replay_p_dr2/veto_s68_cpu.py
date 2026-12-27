"""Local CPU vetoes on the native model and sealed inputs."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import data_s68 as data
import load_muon_s68 as mu
import numpy as np
import study_s68 as study
import torch

HERE = Path(__file__).resolve().parent
STUDIES = HERE.parent
REPO = STUDIES / "pr_worktrees/g10_study59_muon_master_vs_sr"
for rel in (
    "teams/10-post-training/rl-loop",
    "teams/10-post-training/capstone",
    "teams/07-infrastructure",
    "teams/05-architecture",
):
    p = str(REPO / rel)
    if p not in sys.path:
        sys.path.insert(0, p)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

ADAPTER_YAML = STUDIES / "study54_bf16_sr_muon/.ops/mount/_cpu/work/adapter.yaml"
TOK_PATH = (
    STUDIES
    / "study54_bf16_sr_muon/.ops/mount/_cpu/inputs/artifacts/tokenizer_p1536.json"
)
CKPT_PATH = STUDIES / "study54_bf16_sr_muon/.ops/mount/_cpu/work/t5_out/checkpoint.pt"
A4_PATH = (
    STUDIES / "study54_bf16_sr_muon/.ops/mount/_cpu/inputs/sft_inputs/a4_train.jsonl"
)
MATH_PATH = (
    STUDIES.parent
    / "sft-v1-firewall-2026-11-16/rl_rebuild/run2/pool/rl-math-hendrycks-math-train.v1.pool.jsonl"
)
HELDOUT_PATH = (
    STUDIES / "study54_bf16_sr_muon/.ops/mount/_cpu/inputs/heldout/heldout_v1.jsonl"
)
HELDOUT_SRC_PATH = (
    STUDIES
    / "study54_bf16_sr_muon/.ops/mount/_cpu/inputs/heldout/heldout_v1_sources.jsonl"
)


def native():

    assert data.sha256_file(CKPT_PATH) == data.EXPECTED_CKPT_SHA256
    rows = data.build_study68_data(
        A4_PATH, MATH_PATH, HELDOUT_PATH, HELDOUT_SRC_PATH, TOK_PATH
    )
    assert rows["schedule_sha256"] == data.EXPECTED_SCHEDULES
    with MATH_PATH.open() as f:
        math_ids = [json.loads(x)["id"] for x in f]
    assert len(set(math_ids)) == len(math_ids) == 7234
    assert all(
        i.startswith("math-") and i.rsplit("-", 1)[1].isdigit() for i in math_ids
    )
    with A4_PATH.open() as f:
        assert all(
            o["split"] == "train"
            and o["id"].startswith("sft-code-opencodereasoning-2/")
            for o in map(json.loads, f)
        )
    print("Inputs and splits sealed", rows["manifest_sha256"], flush=True)
    lm = study.load_dr2_bundle(REPO, ADAPTER_YAML, "cpu").model
    train, _ = mu.prepare_dr2_study68_model(lm)
    assert [n for n, p in train] == mu.NAMES and all(
        p.dtype == torch.bfloat16 for n, p in train
    )
    print("Allowlist", len(train), "frozen", mu.FROZEN, flush=True)
    with (
        torch.no_grad(),
        data.RouteCapture() as capture,
        torch.autocast("cpu", dtype=torch.bfloat16),
    ):
        batch = data.collate_sft_batch(rows["schedules"][6811][0], "cpu")
        lm.hidden(batch[0], batch[2])
    replay(capture.choices, *batch[2:])
    del capture
    assert [p.numel() for _, p in train] == mu.NUMEL.tolist()
    assert (
        json.loads(A4_PATH.with_name("slice.json").read_text())["files"][
            "a4_train.jsonl"
        ]["sha256"]
        == data.EXPECTED_A4_SHA256
    )
    pin = json.loads((MATH_PATH.parents[1] / "math_pin.json").read_text())
    assert (pin["licence"], pin["split"], pin["revision"]) == (
        "MIT",
        "train only",
        "21a5633873b6a120296cce3e2df9d5550074f4a3",
    )
    clean = MATH_PATH.parents[1] / "decontam/rl-math-hendrycks-math-train.clean.jsonl"
    with clean.open() as f:
        allowed = {r["id"]: r["text"] for r in map(json.loads, f)}
    with MATH_PATH.open() as f:
        assert all(allowed[r["id"]] == r["text"] for r in map(json.loads, f))
    with HELDOUT_SRC_PATH.open() as f:
        licenses = {r["id"]: r["licence"] for r in map(json.loads, f)}
    assert {licenses[r.row_id] for r in rows["drift"]} == {"ODC-By-1.0"}
    samples = data.draw_rows(lm, "cpu", n_rows=2, seq_len=9)
    assert samples == data.draw_rows(lm, "cpu", n_rows=2, seq_len=9)

    assert study.check_frozen(lm) == mu.FROZEN
    capacity = schedules(rows)
    print("Replay capacity fixtures", capacity, flush=True)
    rule6 = study.rule6(
        lm,
        train,
        study.coverage_batch(rows, "cpu"),
        torch.device("cpu"),
        study.coverage_replay(samples, "cpu"),
    )
    from verify_s68 import check_rule6

    check_rule6(rule6)
    for path in ("off", "on"):
        receipt = rule6["all_active"][path]
        assert receipt["grad_nonzero"] == sorted(mu.NAMES)
        assert (
            receipt["grad_none"]
            == receipt["grad_all_zero"]
            == receipt["frozen_grads"]
            == []
        )
    assert mu.frozen_all_sha256(lm) == mu.FROZEN
    return {
        "capacity": capacity,
        "splits": [205, 48, 404, 96, 256],
        "math_pool": "sft-math-hendrycks-math-train",
        "math_revision": "21a56338",
        "math_ids": len(math_ids),
        "rule6_grad_coverage": rule6,
        "licenses": {"code": "cc-by-4.0", "math": "MIT", "heldout": "ODC-By-1.0"},
        "inputs": rows["inputs"],
        "manifest_sha256": rows["manifest_sha256"],
        "schedule_sha256": rows["schedule_sha256"],
        "ckpt_sha256": data.EXPECTED_CKPT_SHA256,
        "trainables": len(train),
        "frozen_sha256": mu.FROZEN,
    }


def replay(choices, valid, s, p):
    got = data.route_counts(choices, valid, s, p)
    ref = np.zeros_like(got)
    for layer, x in enumerate(choices):
        for i, seq in enumerate(x.reshape(*valid.shape, 2).tolist()):
            for j, top in enumerate(seq):
                if (s if layer == 7 else p)[i, j]:
                    for e in top:
                        ref[i, layer, e] += 1
    assert np.array_equal(ref, got)
    exp = mu.exposures(got.sum(0), int(p.sum()), int(s.sum()))
    for name, n in zip(mu.NAMES, exp, strict=True):
        bits = name.split(".")
        l = int(bits[1])
        if bits[2] == "attn":
            assert n == int((s if l == 7 and bits[3] in ("q", "o") else p).sum())
        else:
            assert n == ref[:, l, int(bits[4])].sum()


def masks():
    rows = [
        data.SftRow(
            str(i), "code", i, tuple(range(len(m))), tuple(m), 1, len(m), sum(m)
        )
        for i, m in enumerate([[0, 0, 1, 0, 1, 0], [0, 1, 0]])
    ]
    _, t, valid, s, p = data.collate_sft_batch(rows, "cpu")
    assert s.tolist() == [
        [False, True, False, True, False],
        [True, False, False, False, False],
    ]
    assert p.tolist() == [[True] * 4 + [False], [True] + [False] * 4]
    assert torch.equal(t != -100, s)
    replay([(torch.arange(20) + i).reshape(10, 2) % 16 for i in range(8)], valid, s, p)
    return True


def schedules(rows):
    from verify_s68 import check_manifest

    # Exercise packing for all real schedules with a conservative short EOS fixture.
    draws = [
        [data.BOS, i + 100] + [5] * 14 + [data.EOS] + [5] * 239 for i in range(980)
    ]
    manifest, batches = data.plan_replay(rows["schedules"], draws)
    check_manifest(manifest)
    audit = {}
    for seed in data.SEEDS:
        shard = manifest["shards"][str(seed)]
        c = r = 0
        for step, (chat, replay_rows) in enumerate(
            zip(rows["schedules"][seed], batches[seed], strict=True)
        ):
            assert len(chat) == 4 and all(x in rows["train"] for x in chat)
            for items in (chat, replay_rows):
                if not items:
                    continue
                inp, tgt, valid, s, p = data.collate_sft_batch(items, "cpu")
                assert torch.equal(tgt != -100, s) and not (p & ~valid).any()
                for j, row in enumerate(items):
                    assert inp[j, : row.n_tokens - 1].tolist() == list(
                        row.input_ids[:-1]
                    )
                    assert tgt[j, s[j]].tolist() == [
                        x for x, m in zip(row.input_ids[1:], row.loss_mask[1:]) if m
                    ]
                    assert int(s[j].sum()) == row.n_trained
                    assert int(p[j].sum()) == max(
                        i for i, bit in enumerate(row.loss_mask) if bit
                    )
            c += sum(row.n_trained for row in chat)
            n = sum(row.n_trained for row in replay_rows)
            assert n == shard["quotas"][step] and (step < 97 or n == 0)
            r += n
        assert r == round(157 * c / 843) and shard["rows_used"] <= 245
        audit[seed] = {"C": c, "R": r, "rows_at_16": shard["rows_used"]}
    return audit


def loss_parity():
    from types import SimpleNamespace

    import torch.nn.functional as F

    gen = torch.Generator().manual_seed(68)
    w = torch.randn(5, 11, generator=gen, requires_grad=True)
    lm = SimpleNamespace(head=lambda h: h @ w)
    chat = torch.randn(4, 5, 5, generator=gen, requires_grad=True)
    rep = torch.randn(2, 5, 5, generator=gen, requires_grad=True)
    y = torch.randint(11, (6, 5), generator=gen)
    y[0, :3] = -100
    c = int((y[:4] != -100).sum())
    r = 10
    ref = F.cross_entropy(
        (chat @ w).flatten(0, 1), y[:4].flatten(), reduction="sum"
    ) / (c + r)
    ref_grad = torch.autograd.grad(ref, (w, chat))
    for on in (False, True):
        lhs = data.stream_ce(lm, chat, y[:4], y[:4] != -100)
        rhs = data.stream_ce(lm, rep, y[4:], y[4:] != -100)
        loss = data.objective(lhs, rhs, c, r, on)
        grads = torch.autograd.grad(loss, (w, chat, rep))
        torch.testing.assert_close(grads[1], ref_grad[1])
        if on:
            joint = torch.cat([chat, rep]) @ w
            expected = F.cross_entropy(joint.flatten(0, 1), y.flatten())
            torch.testing.assert_close(loss, expected)
            assert grads[2].abs().max() > 0
        else:
            torch.testing.assert_close(grads[0], ref_grad[0])
            torch.testing.assert_close(loss, ref)
            assert grads[2].count_nonzero() == 0
    return True


def scaling():
    chat = np.tile([8, 4, 2, 2] + [0] * 12, (8, 1))
    spike = np.tile([1000] + [0] * 14 + [1000], (8, 1))
    zero = np.zeros_like(chat)
    logs = {}
    for arm in mu.ARMS:
        for rep in (zero, spike):
            scale = mu.Scaling(arm)
            raw, first = scale.factors(chat)
            assert np.all(first == 1)
            assert np.all(
                raw[mu.ATTENTION] == (0.69 if arm in ("PR", "P0", "PT") else 1)
            )
            scale.after_write(chat, rep)
            mult, a = scale.factors(chat)
            assert np.allclose(a[:, :4].mean(1), 1, rtol=0, atol=1e-12)
            assert np.all(a[:, 4:] == 1) and np.all(scale.factors(zero)[1] == 1)
            assert np.array_equal(mult[~mu.ATTENTION], np.repeat(a.ravel(), 3))
            logs[arm, bool(rep.any())] = a
            old = scale.ema.copy()
            scale.after_write(zero, zero)
            assert np.array_equal(scale.ema, 0.9 * old)
        assert np.array_equal(logs[arm, False], logs[arm, True]) == (arm != "PT")
    assert np.array_equal(logs["PR", True], logs["PT", False])
    return True


def reference_words(seed, block, step, size):
    import hashlib

    key = hashlib.sha256(f"S60|{seed}|{block}".encode()).digest()
    mask = 2**32 - 1
    result = []
    for i in range(size):
        a, b, c, d = step & mask, step >> 32, i & mask, i >> 32
        u, v = int.from_bytes(key[:4], "little"), int.from_bytes(key[4:8], "little")
        for _ in range(10):
            h, l = divmod(a * 0xD2511F53, 2**32)
            j, k = divmod(c * 0xCD9E8D57, 2**32)
            a, b, c, d = j ^ b ^ u, k, h ^ d ^ v, l
            u, v = (u + 0x9E3779B9) & mask, (v + 0xBB67AE85) & mask
        result.append(a >> 16)
    return torch.tensor(result, dtype=torch.int32)


def parity():
    draws = torch.arange(65536, dtype=torch.int32)
    for val in (1.001, -1.001, 0.0, -0.5, 0.1251, -0.1251):
        values = torch.full((65536,), val)
        bits = values.view(torch.int32)
        expected = ((bits + (65535 - draws)) >> 16).to(torch.int16)
        assert torch.equal(
            mu.sr_bf16_from_u16_s60(values, draws).view(torch.int16), expected
        )
    for i in (0, 43, 415):
        keys = torch.tensor(mu.philox_key_u32_s60(6811, i)).view(2, 1)
        for step in (1, 128):
            x = torch.linspace(-2, 2, 1024).reshape(1, 32, 32)
            words = reference_words(6811, i, step, 1024)
            expected = ((x.view(torch.int32).flatten() + 65535 - words) >> 16).short()
            actual = mu.fused_philox_sr_bf16(x, *keys, step).view(torch.int16).flatten()
            assert torch.equal(actual, expected)
    return True


def optimizer():
    gen = torch.Generator().manual_seed(6811)
    ids = [0, 1, 4, 7, 49]
    initial = [torch.randn(8, 16, generator=gen).bfloat16() for i in ids]
    chat = np.tile([8, 8] + [0] * 14, (8, 1))
    grads = [
        [torch.randn(8, 16, generator=gen).bfloat16() for i in ids] for _ in range(5)
    ]
    targets = []
    products = []
    errors = []
    for arm in mu.ARMS:
        pairs = [
            (mu.NAMES[i], torch.nn.Parameter(x.clone())) for i, x in zip(ids, initial)
        ]
        opt = mu.Study68MuonOptimizer(pairs, arm=arm, seed=6811, tiny=True)
        product = 1.0
        for i, stream in enumerate(grads):
            for (_, p), grad in zip(pairs, stream):
                p.grad = grad
            idle = pairs[-1][1]
            idle.grad = None if i % 2 else torch.zeros_like(idle)
            old = idle.float().detach()
            stats = opt.step(chat, chat, 8, 8, 8, targets[i] if arm == "CR" else None)
            if arm == "PR":
                targets.append(stats["proposed"])
            if arm == "CR":
                errors.append(abs(stats["proposed"] / targets[i] - 1))
            words = reference_words(6811, ids[-1], i + 1, old.numel())
            expect = mu.sr_bf16_from_u16_s60(old * 0.9999, words)
            assert (
                torch.equal(expect, idle)
                and opt.tau[-1] == 0
                and opt.m_bufs[-1].count_nonzero() == 0
            )
            assert stats["rng_draws"] == (i + 1) * len(ids) * 128
            product *= stats["decay"]
        products.append(product)
    assert len(set(products)) == 1 and abs(products[0] - 0.9999**5) < 1e-15
    assert max(errors) <= 1e-5 and any(x != 1 for x in targets)
    return max(errors)


def main():
    if not __debug__:
        raise RuntimeError("Assertions required")
    torch.set_num_threads(4)
    start = time.perf_counter()
    files = (*study.RUNNERS, "veto_s68_cpu.py", "test_s68.py")
    hashes = {name: data.sha256_file(HERE / name) for name in files}
    report = {
        "masks": masks(),
        "scaling": scaling(),
        "sr": parity(),
        "loss": loss_parity(),
        "max_cr_error": optimizer(),
    }
    print("Fixtures", report, flush=True)
    report.update(native())
    assert all(data.sha256_file(HERE / n) == v for n, v in hashes.items())
    print("Seals", json.dumps(hashes, sort_keys=True), flush=True)
    print(f"Elapsed {time.perf_counter() - start:.2f}s", flush=True)
    print("STUDY68_CPU_VETO_PASS", flush=True)


if __name__ == "__main__":
    main()
