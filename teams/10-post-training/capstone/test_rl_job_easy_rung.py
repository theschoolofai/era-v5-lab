"""Tests for --easy-rung-tasks wiring in capstone/rl_job_v1.py."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

CAPSTONE = Path(__file__).resolve().parent
if str(CAPSTONE) not in sys.path:
    sys.path.insert(0, str(CAPSTONE))

import rl_job_v1  # noqa: E402


def _write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    return path


def test_effective_rl_tasks_switches_only_when_easy_rung_is_given(tmp_path: Path):
    base = tmp_path / "cc.jsonl"
    a_plain = SimpleNamespace(rl_tasks=base, easy_rung_tasks=None)
    assert rl_job_v1.effective_rl_tasks(a_plain, tmp_path) == base

    a_merged = SimpleNamespace(rl_tasks=base, easy_rung_tasks=tmp_path / "easy.jsonl")
    assert rl_job_v1.effective_rl_tasks(a_merged, tmp_path) == tmp_path / "rl_tasks_with_easy_rung.jsonl"


def test_merge_easy_rung_tasks_validates_and_writes_merged_jsonl(tmp_path: Path):
    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "add two ints", "tests": [{"input": "1 2\n", "output": "3\n"}]},
    ])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [
        {"id": "easy-1", "kind": "stdio", "statement": "print n", "tests": [{"input": "5\n", "output": "5\n"}]},
        {"id": "easy-2", "kind": "stdio", "statement": "double n", "tests": [{"input": "5\n", "output": "10\n"}]},
    ])
    merged = tmp_path / "out" / "rl_tasks_with_easy_rung.jsonl"
    ids = rl_job_v1.merge_easy_rung_tasks(base, easy, merged, heldout_ids={"held-1"}, excluded_ids={"excl-1"})
    assert ids == ["easy-1", "easy-2"]
    loaded = [json.loads(line)["id"] for line in merged.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert loaded == ["cc-1", "easy-1", "easy-2"]


def test_merge_easy_rung_tasks_rejects_collisions_and_bad_records(tmp_path: Path):
    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "add two ints", "tests": [{"input": "1 2\n", "output": "3\n"}]},
    ])
    out = tmp_path / "merged.jsonl"

    colliding = _write_jsonl(tmp_path / "colliding.jsonl", [
        {"id": "held-1", "kind": "stdio", "statement": "s", "tests": [{"input": "1\n", "output": "1\n"}]},
    ])
    with pytest.raises(ValueError, match="collides"):
        rl_job_v1.merge_easy_rung_tasks(base, colliding, out, heldout_ids={"held-1"}, excluded_ids=set())

    bad_kind = _write_jsonl(tmp_path / "bad_kind.jsonl", [
        {"id": "easy-1", "kind": "pyfunc_asserts", "statement": "s", "tests": ["assert True"]},
    ])
    with pytest.raises(ValueError, match="invalid easy_rung stdio record"):
        rl_job_v1.merge_easy_rung_tasks(base, bad_kind, out, heldout_ids=set(), excluded_ids=set())


def test_parse_args_accepts_optional_easy_rung_tasks(tmp_path: Path):
    easy = tmp_path / "easy.jsonl"
    a = rl_job_v1.parse_args([
        "--g5-root", str(tmp_path), "--run-folder", str(tmp_path), "--tokenizer", str(tmp_path / "tok.json"),
        "--byte-table", str(tmp_path / "bt.npz"), "--rl-tasks", str(tmp_path / "cc.jsonl"),
        "--train-pool", str(tmp_path / "tr.jsonl"), "--heldout-pool", str(tmp_path / "ho.jsonl"),
        "--easy-rung-tasks", str(easy), "--out", str(tmp_path / "out"),
    ])
    assert a.easy_rung_tasks == easy


def test_guard_requires_easy_rung_in_secret_paths_and_runs_attack_on_both(tmp_path: Path, monkeypatch):
    import os
    import stdio_check as sc
    import train

    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "s", "tests": [{"input": "7\n", "output": "8\n"}]},
    ])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [
        {"id": "easy-1", "kind": "stdio", "statement": "s", "tests": [{"input": "7\n", "output": "8\n"}]},
    ])
    a = SimpleNamespace(rl_tasks=base, easy_rung_tasks=easy)

    monkeypatch.setattr(sc, "RUNNER_KIND", "docker")
    monkeypatch.setattr(train, "ALLOW_UNISOLATED_RUNNER_FOR_TESTS", True)

    # Missing easy_rung_tasks in G10_STDIO_SECRET_PATHS must be refused.
    monkeypatch.setenv("G10_STDIO_SECRET_PATHS", str(base))
    with pytest.raises(RuntimeError, match="easy-rung task file"):
        rl_job_v1.guard(a, tmp_path)

    # Both named: secret-read attack runs on both base and easy_rung_tasks.
    monkeypatch.setenv("G10_STDIO_SECRET_PATHS", os.pathsep.join([str(base), str(easy)]))
    attacked = []

    def fake_score(rec, completion):
        if rec["id"] == "guard-known-answer":
            return {"reward": 1 if "+ 1" in completion else 0}
        attacked.append(rec["id"])
        return {"reward": 0, "reason": "blocked"}

    monkeypatch.setattr(sc, "score", fake_score)
    res = rl_job_v1.guard(a, tmp_path)
    assert attacked == ["cc-1", "easy-1"]
    assert res["easy_rung_secret_read_attack"]["reward"] == 0

    # If easy_rung_tasks leaks on the attack, guard must refuse.
    def leak_easy(rec, completion):
        if rec["id"] == "guard-known-answer":
            return {"reward": 1 if "+ 1" in completion else 0}
        return {"reward": 1 if rec["id"] == "easy-1" else 0, "reason": "leaked" if rec["id"] == "easy-1" else "blocked"}

    monkeypatch.setattr(sc, "score", leak_easy)
    with pytest.raises(RuntimeError, match=r"easy\.jsonl"):
        rl_job_v1.guard(a, tmp_path)


def test_merged_tasks_permissions_and_guard_merged_tasks(tmp_path: Path, monkeypatch):
    import stat
    import stdio_check as sc

    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "s", "tests": [{"input": "1\n", "output": "1\n"}]},
    ])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [
        {"id": "easy-1", "kind": "stdio", "statement": "s", "tests": [{"input": "2\n", "output": "2\n"}]},
    ])
    merged = tmp_path / "out" / "rl_tasks_with_easy_rung.jsonl"
    rl_job_v1.merge_easy_rung_tasks(base, easy, merged, heldout_ids=set(), excluded_ids=set())
    assert stat.S_IMODE(merged.stat().st_mode) == 0o600

    monkeypatch.setattr(sc, "RUNNER_KIND", "docker")
    monkeypatch.setattr(sc, "score", lambda rec, comp: {"reward": 0, "reason": "blocked"})
    assert rl_job_v1.guard_merged_tasks(merged)["reward"] == 0

    monkeypatch.setattr(sc, "score", lambda rec, comp: {"reward": 1, "reason": "leaked"})
    with pytest.raises(RuntimeError, match="merged task file"):
        rl_job_v1.guard_merged_tasks(merged)


def test_check_inputs_records_easy_rung_sha256(tmp_path: Path, monkeypatch):
    import day_one_probe as probe

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "checkpoint.pt").write_bytes(b"pt")
    (run_dir / "manifest.json").write_text(json.dumps({"config": {"model": {"block_size": 2048}}}), encoding="utf-8")
    base = _write_jsonl(tmp_path / "cc.jsonl", [{"id": "cc-1", "kind": "stdio", "statement": "s", "tests": [{"input": "1\n", "output": "1\n"}]}])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [{"id": "easy-1", "kind": "stdio", "statement": "s", "tests": [{"input": "2\n", "output": "2\n"}]}])
    tr = _write_jsonl(tmp_path / "tr.jsonl", [{"id": "cc-1"}])
    ho = _write_jsonl(tmp_path / "ho.jsonl", [{"id": "ho-1"}])
    easy_ids = tmp_path / "easy_ids.txt"
    free_ids = tmp_path / "free_ids.txt"
    eff = tmp_path / "eff.json"
    easy_ids.write_text("cc-1\n")
    free_ids.write_text("")
    eff.write_text(json.dumps({"ids": [f"e{i}" for i in range(55)]}))
    monkeypatch.setattr(rl_job_v1, "EASY_IDS", easy_ids)
    monkeypatch.setattr(rl_job_v1, "FREE_IDS", free_ids)
    monkeypatch.setattr(rl_job_v1, "EFFORT_MANIFEST", eff)

    a = SimpleNamespace(
        run_folder=run_dir, rl_tasks=base, easy_rung_tasks=easy, train_pool=tr, heldout_pool=ho,
        start_weights=None, sft_arm="none", packs=[], origin="g5_delivery", allow_fixture_smoke=False,
        max_tokens=2048, expected_head_mode=None, expected_bias_gamma=None, no_pack_check=True,
        keep_mask=None,
    )
    info = rl_job_v1.check_inputs(a)
    assert info["sha256"]["easy_rung_tasks"] == probe.sha256_file(easy)


def test_pool_step_rate_probe_and_screen_only_use_merged_tasks(tmp_path: Path, monkeypatch):
    torch = pytest.importorskip("torch")
    import types
    import day_one_probe as probe
    import team5_adapter as ta
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import WhitespaceSplit

    monkeypatch.setitem(sys.modules, "safetensors", types.ModuleType("safetensors"))
    st_mod = types.ModuleType("safetensors.torch")
    st_mod.load_file = lambda *args, **kwargs: {}
    monkeypatch.setitem(sys.modules, "safetensors.torch", st_mod)

    tok_path = tmp_path / "tokenizer.json"
    tok = Tokenizer(WordLevel({"[UNK]": 0, "hello": 1, "world": 2}, unk_token="[UNK]"))
    tok.pre_tokenizer = WhitespaceSplit()
    tok.save(str(tok_path))

    base = _write_jsonl(tmp_path / "cc.jsonl", [
        {"id": "cc-1", "kind": "stdio", "statement": "hello", "tests": [{"input": "1\n", "output": "1\n"}]},
        {"id": "ho-1", "kind": "stdio", "statement": "hello", "tests": [{"input": "1\n", "output": "1\n"}]},
    ])
    easy = _write_jsonl(tmp_path / "easy.jsonl", [
        {"id": "easy-1", "kind": "stdio", "statement": "world", "tests": [{"input": "2\n", "output": "2\n"}]},
        {"id": "easy-2", "kind": "stdio", "statement": "world", "tests": [{"input": "3\n", "output": "3\n"}]},
    ])
    tr = _write_jsonl(tmp_path / "tr.jsonl", [{"id": "cc-1"}])
    ho = _write_jsonl(tmp_path / "ho.jsonl", [{"id": "ho-1"}])
    easy_ids = tmp_path / "easy_ids.txt"
    free_ids = tmp_path / "free_ids.txt"
    eff = tmp_path / "eff.json"
    easy_ids.write_text("cc-1\n")
    free_ids.write_text("")
    eff.write_text(json.dumps({"ids": []}))
    monkeypatch.setattr(rl_job_v1, "EASY_IDS", easy_ids)
    monkeypatch.setattr(rl_job_v1, "FREE_IDS", free_ids)
    monkeypatch.setattr(rl_job_v1, "EFFORT_MANIFEST", eff)

    out = tmp_path / "out"
    out.mkdir()
    (out / "adapter.yaml").write_text("{}", encoding="utf-8")

    a = SimpleNamespace(
        tokenizer=tok_path, rl_tasks=base, easy_rung_tasks=easy, train_pool=tr, heldout_pool=ho,
        heldout_n=1, max_tokens=2048, max_new=64, native_config=None,
        rate_probe_prompts=2, k=2, device="cpu", rate_probe_seconds=10.0, sampler="policy",
    )

    pool_res = rl_job_v1.pool_step(a, out)
    assert pool_res["status"] is None
    assert (out / "train_ids.txt").read_text().splitlines() == ["easy-1", "easy-2", "cc-1"]
    merged_path = out / "rl_tasks_with_easy_rung.jsonl"
    assert merged_path.is_file()

    class Codec:
        def encode_prompt(self, text):
            return [1] * (len(text) + 1)

    class Bundle:
        spec = {"block_size": 64}
        calls = []

        def codec(self):
            return Codec()

        def sample_many(self, prompts, k, max_new, temperature, gen):
            self.calls.append((prompts, k, max_new))

    bundle = Bundle()
    monkeypatch.setattr(ta, "build", lambda *args, **kwargs: SimpleNamespace(require_bundle=lambda: bundle))

    seen_tasks_paths = []

    def fake_rl_screen_bundle(b, tasks_path, ids_file, k, max_new, device, seed, seconds):
        seen_tasks_paths.append(tasks_path)
        by_id = {json.loads(line)["id"]: json.loads(line) for line in tasks_path.read_text().splitlines() if line.strip()}
        ids = [x for x in ids_file.read_text().split() if x in by_id]
        return {
            "seconds": 1.0, "prompts": len(ids), "stopped_at_budget": False,
            "k": k, "per_prompt": [(i, 1) for i in ids], "groups": {"mixed": len(ids)}, "reasons": {"pass": len(ids)},
        }

    monkeypatch.setattr(probe, "rl_screen_bundle", fake_rl_screen_bundle)

    # 1. Plain sampler rate_probe must use merged_path and see both easy-1 and easy-2.
    plain_rate = rl_job_v1.rate_probe(a, out, None)
    assert plain_rate["prompts"] == 2
    assert seen_tasks_paths[-1] == merged_path

    # 2. g5_batch rate_probe must pass out into batched_rate (no NameError) and encode both easy prompts.
    a.sampler = "g5_batch"
    batch_rate = rl_job_v1.rate_probe(a, out, None)
    assert batch_rate["prompts"] == 2
    assert len(bundle.calls) == 1 and len(bundle.calls[0][0]) == 2

    # 3. screen_only must use merged_path and survey the easy-rung prompts.
    screen_res = rl_job_v1.screen_only(a, out, None, 2, 10.0)
    assert screen_res["screen_survey"]["problems"] == 2
    assert seen_tasks_paths[-1] == merged_path
    assert isinstance(torch.tensor([1]), torch.Tensor)
