"""Offline CPU tests of the rehearsal harness (no download). Every checker has a case where it must fail.

    python -m pytest teams/10-post-training/capstone/rehearsal_20261130/test_rehearsal.py -q

On the team branch alone (before main's #1022) every test skips with the reason below; on main none skips.
C-B9 (constant, singleton and mixed groups through the trainer's own advantage function; a dropped group leaves the
mixed group's update unchanged; an all-dropped batch takes no optimizer step) is covered by rl-loop's existing
test_objective_v1_trainer.py: test_v1_advantages_match_the_reference_for_constant_singleton_and_mixed_groups,
test_v1_adding_a_dropped_group_leaves_the_update_unchanged, test_v1_all_dropped_skips_the_optimizer_and_creates_no_state.
"""
from __future__ import annotations

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import reh_common as C  # noqa: E402  (not "common": that name is Team 7's package)

MISSING = C.feature_problems()
pytestmark = pytest.mark.skipif(bool(MISSING), reason="needs main at or after #1022: " + "; ".join(MISSING))
parametrize = pytest.mark.parametrize
torch = pytest.importorskip("torch")
nn = torch.nn


# ---------------------------------------------------------------- 1. canary


def _tiny_dt_arm(tmp: Path) -> Path:
    from safetensors.torch import save_file

    dtmask = C.load_module("g10_dt_mask", C.TEAM / "dt" / "mask.py")

    class MLP(nn.Module):
        def __init__(self):
            super().__init__()
            self.gate_proj = nn.Linear(8, 16, bias=False)
            self.up_proj = nn.Linear(8, 16, bias=False)

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.mlp = MLP()

    class Inner(nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = nn.ModuleList([Layer(), Layer()])

    class Tiny(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = Inner()

    torch.manual_seed(0)
    m = Tiny()
    dtmask.convert(m, dtmask.TARGET_SETS["gate"], 100.0, 1000.0, 10, seed=0)
    for _, ml in dtmask.masked_layers(m):
        ml.gate.data = torch.randn_like(ml.gate)
    masks = dtmask.bake(m)
    arm = tmp / "arm"
    (arm / "model").mkdir(parents=True)
    save_file({k: v.contiguous() for k, v in m.state_dict().items()}, str(arm / "model" / "model.safetensors"))
    blob, meta = dtmask.pack_masks(masks)
    (arm / "dt_mask.bin").write_bytes(blob)
    (arm / "dt_mask.json").write_text(json.dumps(meta))
    deleted = sum(int((~k).sum()) for k in masks.values())
    (arm / "train_report.json").write_text(json.dumps({"method": {"deletion_final": {"deleted": deleted}}}))
    return arm


def test_canary_export_verify_and_keep_zero_reads_the_pair(tmp_path):
    import canary

    arm = _tiny_dt_arm(tmp_path)
    can = tmp_path / "can"
    rec = canary.export(arm, can)
    assert all(rec["byte_identical_to_bench"].values())
    assert subprocess.run(["shasum", "-a", "256", "-c", "SHA256SUMS"], cwd=can, capture_output=True).returncode == 0
    v = canary.verify(can, arm / "train_report.json")
    assert v["pass"], v["failures"]
    assert v["deleted"] > 0 and v["deleted_nonzero"] == 0
    kz = C.load_module("g10_keep_zero_reh", C.TEAM / "rl-loop" / "keep_zero.py")
    masks, dig = kz.load_masks_with_digests(can / "dt_keep_masks.bin")
    assert set(masks) == {"model.layers.0.mlp.gate_proj.weight", "model.layers.1.mlp.gate_proj.weight"}
    assert dig["sha256"] == C.sha256_file(can / "dt_keep_masks.bin")


def test_count_regrown_finds_one_regrown_weight_and_matches_the_loop(tmp_path):
    import canary

    arm = _tiny_dt_arm(tmp_path)
    can = tmp_path / "can"
    canary.export(arm, can)
    masks, _ = canary.load_masks(can)
    w = canary.load_weights(can / "model.safetensors", list(masks))
    ref = {k: v.clone() for k, v in w.items()}
    assert canary.count(masks, w, ref)["deleted_nonzero"] == 0
    name = sorted(masks)[0]
    flat = (~masks[name]).flatten().nonzero()[0, 0]
    w[name].view(-1)[flat] = 0.5
    got = canary.count(masks, w, ref)
    assert got["deleted_nonzero"] == 1 == canary.count_loop(masks, w)
    assert got["kept_changed"] == 0


def test_verify_fails_on_wrong_shape_missing_json_and_wrong_hash(tmp_path):
    import canary

    arm = _tiny_dt_arm(tmp_path)
    for case in ("shape", "json", "hash"):
        can = tmp_path / f"can_{case}"
        canary.export(arm, can)
        if case == "shape":
            meta = json.loads((can / "dt_keep_masks.bin.json").read_text())
            n = sorted(meta["shapes"])[0]
            meta["shapes"][n] = [meta["shapes"][n][1], meta["shapes"][n][0]]
            (can / "dt_keep_masks.bin.json").write_text(json.dumps(meta))
            C.write_sha256sums(can, list(canary.FILES))
        elif case == "json":
            (can / "dt_keep_masks.bin.json").unlink()
        else:
            lines = (can / "SHA256SUMS").read_text().splitlines()
            lines[0] = "0" * 64 + lines[0][64:]
            (can / "SHA256SUMS").write_text("\n".join(lines) + "\n")
        v = canary.verify(can, arm / "train_report.json")
        assert not v["pass"] and v["failures"], case


def test_verify_fails_when_the_report_count_differs(tmp_path):
    import canary

    arm = _tiny_dt_arm(tmp_path)
    can = tmp_path / "can"
    canary.export(arm, can)
    (arm / "train_report.json").write_text(json.dumps({"method": {"deletion_final": {"deleted": 1}}}))
    assert not canary.verify(can, arm / "train_report.json")["pass"]


# ---------------------------------------------------------------- 2. kill shim


FAKE = """
import json, os, sys
from pathlib import Path
out = Path(sys.argv[sys.argv.index("--out") + 1])
out.mkdir(parents=True, exist_ok=True)
def train():
    for step in range(6):
        (out / "train_state.pt.tmp").write_text(str(step + 1))
        os.replace(out / "train_state.pt.tmp", out / "train_state.pt")
        (out / "last.txt").write_text(str(step + 1))
train()
"""


@parametrize("k,rc,last", [(3, 86, "3"), (99, 0, "6")])
def test_kill_shim_exits_86_only_after_the_kth_state(tmp_path, k, rc, last):
    fake = tmp_path / "fake_train.py"
    fake.write_text(FAKE)
    out = tmp_path / "o"
    code = (f"import sys; sys.path.insert(0, {str(HERE)!r}); import run_sft_arm as r; from pathlib import Path; "
            f"r.shim({k}, ['--out', {str(out)!r}], script=Path({str(fake)!r}))")
    p = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert p.returncode == rc, p.stderr
    assert (out / "train_state.pt").read_text() == last
    assert (out / "last.txt").read_text() == (str(k - 1) if rc == 86 else last)


# ---------------------------------------------------------------- 3. resume verdict


def test_resume_verdicts():
    a = [3.0, 2.5, 2.0, 1.8, 1.7, 1.6]
    assert C.resume_verdict(a, list(a), 3, True)["verdict"] == "EXACT"
    assert C.resume_verdict(a, list(a), 3, False)["verdict"] == "RESUME_DIVERGES"
    assert C.resume_verdict(a, list(a), 3, None)["verdict"] == "RESUME_DIVERGES"
    assert C.resume_verdict(a, list(a), 3)["verdict"] == "RESUME_DIVERGES"
    noisy = [x + d for x, d in zip(a, [1e-6, -1e-6, 2e-6, 3e-6, -2e-6, 1e-6])]
    assert C.resume_verdict(a, noisy, 3)["verdict"] == "WITHIN_RUN_NOISE"
    big = [x + d for x, d in zip(a, [1e-6, -1e-6, 2e-6, 1e-3, -2e-6, 1e-6])]
    assert C.resume_verdict(a, big, 3)["verdict"] == "RESUME_DIVERGES"
    only_after = a[:3] + [x + 1e-6 for x in a[3:]]
    assert C.resume_verdict(a, only_after, 3)["verdict"] == "RESUME_DIVERGES"
    assert C.resume_verdict(a, a[:5], 3)["verdict"] == "RESUME_DIVERGES"


# ---------------------------------------------------------------- 4. leak scan


def test_leak_scan_finds_a_planted_row_and_passes_numbers(tmp_path):
    import collect

    private_row = "the quick brown fox jumps over the lazy dog near the river bank today"
    priv = C.shingles(private_row)
    planted = tmp_path / "staged.md"
    planted.write_text("results\n" + private_row + "\n")
    nums = tmp_path / "nums.json"
    nums.write_text(json.dumps({"bpb": [1.23, 4.56], "ids": ["dolly/1", "dolly/2"]}))
    assert not C.leak_scan([planted], priv)["pass"]
    assert C.leak_scan([nums], priv)["pass"]
    # Scrubbing handles paths with spaces and mid-path traceback tails
    msg = "CONTENT_BINDING: /private/tmp/my spaced dir/sub/A5/model.safetensors sha256 deadbeef"
    assert collect.scrub(msg) == "CONTENT_BINDING: <path>/A5/model.safetensors sha256 deadbeef"
    tail = 'dir/my spaced dir/sub/rl-loop/train.py", line 1057, in train\nValueError: bad'
    assert collect.scrub(tail) == '<path>/rl-loop/train.py", line 1057, in train\nValueError: bad'


# ---------------------------------------------------------------- 5. split and leak helpers


def test_l1_and_l2_helpers():
    import prep_public as pp

    assert pp.l1_overlaps({"train": {"a", "b"}, "dev": {"c"}, "test": {"d"}}) == []
    assert pp.l1_overlaps({"train": {"a", "b"}, "dev": {"b"}, "test": {"d"}}) == ["dev&train"]
    instr = {"t1": "Name a  Fruit.", "t2": "who wrote hamlet", "d1": "name a fruit.", "x1": "Name a vegetable"}
    assert pp.l2_near_dup(instr, {"d1"}) == {"t1"}
    assert pp.l2_near_dup(instr, {"x1"}) == set()


# ---------------------------------------------------------------- 6. selection reads dev only


def _dev(nll, split="dev"):
    return {"split": split, "split_file_sha256": "x", "target_bpb": {"nats_per_target_token": nll}}


def test_select_rate_picks_lower_dev_nll_and_refuses_test():
    sel = C.select_rate({"A1": _dev(2.0), "A2": _dev(1.5), "A3": _dev(1.9), "A4": _dev(2.1), "A5": _dev(1.8),
                         "A6": _dev(1.7)})
    assert sel["full"]["arm"] == "A2" and sel["lora"]["arm"] == "A3" and sel["dt"]["arm"] == "A6"
    assert sel["dt"]["lr"] == 2e-3
    with pytest.raises(ValueError):
        C.select_rate({"A1": _dev(2.0, "test"), "A2": _dev(1.5)})


# ---------------------------------------------------------------- 7. router proof on a tiny Team 5 MoE


def _team5():
    H5 = C.REPO / "teams" / "05-architecture" / "harness"
    if str(H5) not in sys.path:
        sys.path.insert(0, str(H5))
    from week2 import config as T5C
    from week2.model import LanguageModel
    return T5C, LanguageModel


def _make_moe(gamma=0.001, bias=0.3):
    T5C, LanguageModel = _team5()
    m = copy.deepcopy(T5C.load_runtime(str(C.REPO / "teams" / "05-architecture" / "configs" / "arms" / "t2.yaml"))["model"])
    m.update(vocab_size=256, block_size=32, n_layer=2, n_head=2, n_kv_head=1, n_embd=64)
    m["moe"] = dict(m["moe"], num_experts=4, top_k=2, num_shared=1, ffn_hidden=32, bias_gamma=gamma)
    rows = torch.randint(0, 255, (256, 32), generator=torch.Generator().manual_seed(1)).to(torch.uint8)
    lengths = torch.randint(1, 5, (256,), generator=torch.Generator().manual_seed(2))
    torch.manual_seed(0)
    lm = LanguageModel(m, rows, lengths).eval()
    with torch.no_grad():
        for n, b in lm.named_buffers():
            if n.endswith("router_bias"):
                b.zero_()
                if bias:
                    b[0], b[1] = bias, -bias
    return lm


def _probe_rows():
    g = torch.Generator().manual_seed(5)
    return [{"input_ids": torch.randint(0, 256, (16,), generator=g).tolist(), "loss_mask": [1] * 16} for _ in range(2)]


def test_router_proof_passes_on_unchanged_and_fails_on_each_wrong_reader():
    import moe_chain as mc

    lm = _make_moe()
    sd = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    assert mc.bias_live(sd)["pass"]
    assert mc.compare_router(sd, {k: v.clone() for k, v in sd.items()})["pass"]
    cases = mc.wrong_reader_cases(lm, sd, _probe_rows(), "cpu", 64)
    assert cases["a_pass"] and cases["a_gamma0_set_flip_share"] > 0
    assert cases["b_pass"] and cases["b_load_error"] is None
    assert cases["c_pass"]
    moved = {k: v.clone() for k, v in sd.items()}
    k0 = sorted(k for k in moved if mc.ROUTER_W.search(k))[0]
    moved[k0].view(-1)[0] += 1e-3
    assert not mc.compare_router(sd, moved)["pass"]
    zero_b = {k: (torch.zeros_like(v) if k.endswith("router_bias") else v.clone()) for k, v in sd.items()}
    assert not mc.compare_router(sd, zero_b)["pass"]
    recast = {k: v.clone() for k, v in sd.items()}
    recast[k0] = recast[k0].double()  # same values, other bytes: a reader that changed the dtype is not "unchanged"
    assert not mc.compare_router(sd, recast)["pass"]
    # Proof pass requires all three SFT arms plus post-RL
    ok_c1, ok_c5 = {"pass": True}, {"a_pass": True, "b_pass": True, "c_pass": True}
    all_arms = {k: {"pass": True} for k in ("full", "lora", "dt", "after_rl")}
    assert mc.proof_pass(ok_c1, all_arms, ok_c5)
    assert not mc.proof_pass(ok_c1, {}, ok_c5)
    assert not mc.proof_pass(ok_c1, {k: {"pass": True} for k in ("full", "lora", "dt")}, ok_c5)
    assert not mc.proof_pass(ok_c1, {k: {"pass": True} for k in ("full", "lora", "after_rl")}, ok_c5)


def test_all_zero_bias_fails_c_c1_and_gamma0_reader_cannot_flip():
    import moe_chain as mc

    lm = _make_moe(bias=0.0)
    sd = {k: v.detach().clone() for k, v in lm.state_dict().items()}
    assert not mc.bias_live(sd)["pass"]
    cases = mc.wrong_reader_cases(lm, sd, _probe_rows(), "cpu", 64)
    assert not cases["a_pass"]


# ---------------------------------------------------------------- hot path oracle: batched row stats = row at a time


def test_row_stats_batched_equals_row_at_a_time():
    from transformers import Qwen2Config, Qwen2ForCausalLM

    import eval_arm

    torch.manual_seed(0)
    cfg = Qwen2Config(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                      num_key_value_heads=2, max_position_embeddings=64, tie_word_embeddings=True)
    model = Qwen2ForCausalLM(cfg).eval()
    g = torch.Generator().manual_seed(3)
    rows = []
    for n in (9, 14, 20, 5, 17):
        ids = torch.randint(3, 64, (n,), generator=g).tolist()
        ids[-1] = 2
        mask = [0] * (n // 2) + [1] * (n - n // 2)
        rows.append({"input_ids": ids, "loss_mask": mask})
    one = eval_arm.row_stats(model, rows, "cpu", 2, budget=0)
    many = eval_arm.row_stats(model, rows, "cpu", 2, budget=64)
    for a, b in zip(one["row_nll"], many["row_nll"]):
        assert abs(a - b) <= 1e-4 * max(abs(a), 1e-9)
    assert one["row_targets"] == many["row_targets"] == [sum(r["loss_mask"][1:]) for r in rows]
    assert one["closure"]["turn_end_positions"] == 5


def test_bench_reh_signatures_and_cleanup_fail_closed(tmp_path):
    import bench_reh

    work = tmp_path / "work"
    work.mkdir()
    done = work / "done.marker"
    done.write_text("ok\n")
    # Signatures must fail closed when 0 generation files/records exist
    assert bench_reh.capture_generations(work, done) == 1
    partc_gen = work / "partc" / "sft" / "full" / "generations.jsonl"
    partc_gen.parent.mkdir(parents=True)
    partc_gen.write_text('{"generation": "one two three four five six seven eight nine"}\n')
    assert bench_reh.capture_generations(work, done) == 0
    # Cleanup must remove Part C generations.jsonl as well as _private and weights
    assert partc_gen.is_file()
    assert bench_reh.verify_cleanup(work) == 0
    assert not partc_gen.exists()


def test_collect_c_x2_fails_when_any_private_source_missing(tmp_path):
    import collect

    raw = tmp_path / "raw"
    (raw / "prep").mkdir(parents=True)
    (raw / "prep" / "manifest.json").write_text("{}\n")
    real_priv = tmp_path / "priv.jsonl"
    real_priv.write_text('{"text": "alpha beta gamma delta epsilon zeta eta theta iota"}\n')
    missing_priv = tmp_path / "does_not_exist.jsonl"
    ev = tmp_path / "ev"
    res = tmp_path / "res.md"
    collect.main(["--raw", str(raw), "--evidence", str(ev), "--results", str(res),
                  "--private-texts", str(real_priv), str(missing_priv)])
    checks = json.loads((ev / "checks.json").read_text())["checks"]
    assert checks["C-X2"]["status"] == "fail"
    assert checks["C-X2"]["detail"]["missing_private_sources"] == ["does_not_exist.jsonl"]


# ---------------------------------------------------------------- c4_local.py: same C-C4 condition as collect.py

def _smoke_ok(**over):
    s = {"router_checksum_before": "a", "router_checksum_after": "a", "router_unchanged": True,
         "router_bias_unchanged": True, "keep_zero": {"max_deleted_nonzero": 0, "deleted_at_start": 10},
         "objective": {"steps_with_optimizer_update": 40}, "steps": 40, "resumed_from_step": C.PARTC["rl_pause_at"]}
    s.update(over)
    return s


def test_c4_local_condition_matches_collect():
    import c4_local  # noqa: PLC0415
    assert c4_local.c4(_smoke_ok())["pass"]
    # Part C's failing GPU run: router held, but only 5 of 40 steps updated
    assert not c4_local.c4(_smoke_ok(objective={"steps_with_optimizer_update": 5}))["pass"]
    assert c4_local.c4(_smoke_ok(objective={"steps_with_optimizer_update": 30}))["pass"]  # 0.75 x 40
    assert not c4_local.c4(_smoke_ok(objective={"steps_with_optimizer_update": 29}))["pass"]
    assert not c4_local.c4(_smoke_ok(router_checksum_after="b", router_unchanged=False))["pass"]
    assert not c4_local.c4(_smoke_ok(router_bias_unchanged=False))["pass"]
    assert not c4_local.c4(_smoke_ok(keep_zero={"max_deleted_nonzero": 1, "deleted_at_start": 10}))["pass"]
    assert not c4_local.c4(_smoke_ok(keep_zero={"max_deleted_nonzero": 0, "deleted_at_start": 0}))["pass"]
    assert not c4_local.c4(_smoke_ok(resumed_from_step=None))["pass"]
