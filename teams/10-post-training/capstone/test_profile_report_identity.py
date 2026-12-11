"""V8-PT-001: the profile producer derives the workload identity from the run's own artifacts and refuses what does not match.

The real producer CLI (native_gpu/profile_report.py) runs on small fixture run folders. The workload is derived from the admitted checkpoint's content,
the codec and template pins, the ordered task cohort and its prompt content, the verifier and stop protocol and the full semantic train config
(minus the allowlisted performance controls and output paths); an operator declaration is only checked against it. Two runs that differ in any of those
cannot be compared as the same work; runs that differ only in the allowlisted controls and the decoder can."""
from __future__ import annotations

import contextlib
import hashlib
import io
import json
import runpy
import sys
import types
from pathlib import Path
from unittest.mock import patch

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_profile as np_  # noqa: E402

POOL = [{"id": f"t{i}", "statement": f"task statement {i}"} for i in range(6)]
THRESHOLDS = {"min_reward": 0.5}
PINS = {"dictionary_sha256": "d" * 64, "encoder_sha256": "e" * 64}


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


class Home:
    """A fake lab home: the producer's fixed paths live under it."""

    def __init__(self, root):
        self.root = Path(root)
        (self.root / "gpu_work/run").mkdir(parents=True)
        (self.root / "gpu_work/fixture").mkdir(parents=True)
        model = {"vocab_size": 1288064, "n_layer": 2, "n_embd": 128, "n_head": 4, "n_kv_head": 2, "block_size": 512, "ke_max_pos": 512, "moe": {"experts": 4}}
        (self.root / "gpu_work/run/manifest.json").write_text(json.dumps({"config": {"model": model}}))
        (self.root / "gpu_work/native.yaml").write_text("{}")
        self.write_pool(POOL)

    def write_pool(self, rows):
        (self.root / "gpu_work/fixture/cc.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


def make_run(home, name, ckpt=b"checkpoint A", train_ids=("t0", "t1"), heldout_ids=("t2",), **train_over):
    out = home.root / name
    (out / "rl").mkdir(parents=True)
    train = {"max_new": 32, "prompts_per_step": 2, "k": 2, "lr": 0.0001, "algo": "objective_v1", "ppo_epochs": 1, "steps": 1, "temperature": 1.0,
             "micro_rows": 1}
    train.update(train_over)
    ck = out / "init_state.bin"
    ck.write_bytes(ckpt)
    adapter = out / "adapter.yaml"
    adapter.write_text(json.dumps({"checkpoint_path": str(ck), "checkpoint_sha256": sha(ck)}))
    cfg = {"seed": 1, "model": {"kind": "team5_adapter", "adapter_config": str(adapter), "init_state": str(ck), "init_state_sha256": sha(ck)},
           "task": {"kind": "stdio", "tasks": str(home.root / "gpu_work/fixture/cc.jsonl"), "train_ids": str(out / "train_ids.txt"),
                    "heldout_ids": str(out / "heldout_ids.txt"), "timeout_s": 10},
           "train": train, "out_dir": str(out / "rl")}
    (out / "rl_config.yaml").write_text(json.dumps(cfg))
    (out / "train_ids.txt").write_text("\n".join(train_ids) + "\n")
    (out / "heldout_ids.txt").write_text("\n".join(heldout_ids) + "\n")
    step = {"step": 1, "optimizer_stepped": True, "optimizer_steps": 1, "tokens": 100, "sampled_tokens": 128, "step_s": 4.0,
            "times_s": {"rollout": 1.0, "reward": 1.0, "old_logprobs": 1.0, "train": 1.0}, "peak_torch_gb": 1.0, "rollout_tokens_per_s": 128.0}
    (out / "rl/metrics.jsonl").write_text(json.dumps(step) + "\n")
    (out / "rl.json").write_text(json.dumps({"seconds": 4.0}))
    (out / "adapter_config.json").write_text(json.dumps({"seconds": 1.0}))
    (out / "summary.json").write_text(json.dumps({"outer_wall_seconds": 5.0}))
    return out


def produce(home, out, decoder="policy", declaration=None, thresholds=THRESHOLDS):
    """Run the real producer script as the command line does; returns its printed profile (or raises what it raises)."""
    fake_job = types.ModuleType("rl_job_v1")
    fake_job.prompt_lengths = lambda *_a, **_kw: {"a": 27, "b": 25}
    fake_np = types.ModuleType("native_protocol")
    fake_np.NativeProtocol = types.SimpleNamespace(from_config=lambda *_a: types.SimpleNamespace(pins=dict(PINS)))
    argv = [str(HERE / "native_gpu/profile_report.py"), str(out), out.name, decoder, "cpu-fixture"]
    side = home.root / f"{out.name}_declaration.json"
    doc = dict(declaration or {})
    if thresholds is not None:
        doc.setdefault("thresholds", thresholds)
    side.write_text(json.dumps(doc))
    argv.append(str(side))
    buf = io.StringIO()
    with patch.object(Path, "home", return_value=home.root), patch.object(sys, "argv", argv), \
            patch.dict(sys.modules, {"rl_job_v1": fake_job, "native_protocol": fake_np, "native_profile": np_}), contextlib.redirect_stdout(buf):
        runpy.run_path(str(HERE / "native_gpu/profile_report.py"), run_name="__main__")
    return json.loads(buf.getvalue())["profile"]


@pytest.fixture
def home(tmp_path):
    return Home(tmp_path)


def matched(a, b):
    return np_.compare_profiles(a, b)


def test_two_runs_with_the_same_artifacts_compare_as_the_same_work(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b"))
    assert a["workload_sha256"] == b["workload_sha256"] and matched(a, b)["same_work"] is True
    assert a["run_identity"]["workload_sha256"] == a["workload_sha256"] and a["workload_source"] == "derived"


@pytest.mark.parametrize("over", [{"algo": "cispo"}, {"lr": 0.03}, {"ppo_epochs": 2}, {"steps": 3}, {"temperature": 0.7}, {"kl_coef": 0.1},
                                  {"max_new": 16}])
def test_a_changed_algorithm_learning_rate_schedule_or_stop_protocol_is_not_matched_work(home, over):
    a = produce(home, make_run(home, "a"))
    kw = {"max_new": over["max_new"]} if "max_new" in over else over
    b = produce(home, make_run(home, "b", **kw))
    with pytest.raises(np_.ProfileError, match="workload"):
        matched(a, b)
    assert np_.compare_profiles(a, b, exploratory=True)["same_work"] is False


def test_changed_checkpoint_content_is_not_matched_work(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b", ckpt=b"checkpoint B"))
    with pytest.raises(np_.ProfileError, match="checkpoint_sha256"):
        matched(a, b)


def test_a_changed_ordered_cohort_or_prompt_content_is_not_matched_work(home):
    a = produce(home, make_run(home, "a"))
    reordered = produce(home, make_run(home, "b", train_ids=("t1", "t0")))
    other_ids = produce(home, make_run(home, "c", train_ids=("t3", "t4")))
    for b in (reordered, other_ids):
        with pytest.raises(np_.ProfileError, match="task_split_sha256"):
            matched(a, b)
    home.write_pool([{**r, "statement": r["statement"] + " (edited)"} for r in POOL])
    edited = produce(home, make_run(home, "d"))
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        matched(a, edited)


def test_the_optimizer_label_comes_from_the_actual_configuration(home):
    a, b = produce(home, make_run(home, "a")), produce(home, make_run(home, "b", algo="cispo", lr=0.03))
    assert "objective_v1" in a["optimizer"] and "0.0001" in a["optimizer"]
    assert "cispo" in b["optimizer"] and "0.03" in b["optimizer"]


def test_only_the_decoder_and_the_allowlisted_controls_may_differ_under_one_derived_identity(home):
    a = produce(home, make_run(home, "a"))
    b = produce(home, make_run(home, "b", micro_rows=4, head_checkpoint=True, sampler_max_rows=32, sampler="g5_batch"), decoder="g5_batch")
    c = matched(a, b)
    assert c["same_work"] is True and b["controls"] == {"micro_rows": 4, "head_checkpoint": True, "sampler_max_rows": 32}


def test_an_operator_declaration_that_disagrees_with_the_run_artifacts_is_refused_before_a_profile(home):
    out = make_run(home, "a")
    with pytest.raises(np_.ProfileError, match="checkpoint_sha256"):
        produce(home, out, declaration={"checkpoint_sha256": "1" * 64})
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        produce(home, make_run(home, "b"), declaration={"task_split_sha256": "2" * 64})
    with pytest.raises(np_.ProfileError, match="semantic_config_sha256"):
        produce(home, make_run(home, "c"), declaration={"semantic_config_sha256": "3" * 64})


def test_a_declaration_that_agrees_is_accepted_and_recorded(home):
    first = produce(home, make_run(home, "a"))
    declared = produce(home, make_run(home, "b"), declaration={"checkpoint_sha256": first["workload"]["checkpoint_sha256"],
                                                              "task_split_sha256": first["workload"]["task_split_sha256"]})
    assert declared["workload_source"] == "derived, declaration checked"


def test_a_checkpoint_whose_recorded_hash_is_not_its_content_is_refused(home):
    out = make_run(home, "a")
    cfg = json.loads((out / "rl_config.yaml").read_text())
    cfg["model"]["init_state_sha256"] = "0" * 64
    (out / "rl_config.yaml").write_text(json.dumps(cfg))
    with pytest.raises(np_.ProfileError, match="checkpoint"):
        produce(home, out)


def test_missing_artifacts_are_refused_not_guessed(home):
    out = make_run(home, "a", train_ids=("t0", "absent"))
    with pytest.raises(np_.ProfileError, match="absent"):
        produce(home, out)
    out2 = make_run(home, "b")
    (out2 / "init_state.bin").unlink()
    with pytest.raises(np_.ProfileError, match="checkpoint"):
        produce(home, out2)
    with pytest.raises(np_.ProfileError, match="thresholds"):
        produce(home, make_run(home, "c"), thresholds=None)


def test_the_run_identity_receipt_is_persisted_once_and_never_rewritten_with_other_content(home):
    out = make_run(home, "a")
    produce(home, out)
    receipt = json.loads((out / "run_identity.json").read_text())
    assert receipt["workload_sha256"] == np_.workload_digest(receipt["workload"])
    produce(home, out)                                                                 # the same run again: the same receipt
    cfg = json.loads((out / "rl_config.yaml").read_text())
    cfg["train"]["lr"] = 0.5
    (out / "rl_config.yaml").write_text(json.dumps(cfg))
    with pytest.raises(np_.ProfileError, match="run_identity"):
        produce(home, out)


def test_a_workload_attached_by_hand_without_a_run_identity_cannot_be_promoted():
    from test_native_profile_workload import raw, workload
    hand = np_.build_profile({k: v for k, v in raw().items() if k != "run_identity"})
    ok = np_.build_profile(raw())
    with pytest.raises(np_.ProfileError, match="run identity"):
        np_.compare_profiles(hand, ok)
    assert np_.compare_profiles(hand, ok, exploratory=True)["same_work"] is False
    with pytest.raises(np_.ProfileError, match="run_identity"):
        np_.build_profile(raw(run_identity={"workload_sha256": "0" * 64, "receipt_sha256": "f" * 64}))


# ---------------------------------------------------------------------------- V9-PT-002: the producer reads what the writers really emit

def rewrite(out, mutate):
    f = out / "rl_config.yaml"
    cfg = json.loads(f.read_text())
    mutate(cfg)
    f.write_text(json.dumps(cfg))


def test_v9_the_real_adapter_yaml_with_a_run_folder_gives_the_checkpoint_identity_without_an_init_state(home):
    """make_adapter_config writes YAML with a nested run_folder (path, checkpoint_sha256); with no model.init_state that is the only checkpoint identity."""
    import yaml
    out = make_run(home, "a")
    ck = out / "run_folder"
    ck.mkdir()
    (ck / "checkpoint.pt").write_bytes(b"run folder checkpoint")
    (out / "adapter.yaml").write_text(yaml.safe_dump({"mode": "run_folder", "g5": {"root": "/somewhere/else"},
                                                      "run_folder": {"path": str(ck), "checkpoint_sha256": sha(ck / "checkpoint.pt")}}))

    def mutate(cfg):
        cfg["model"].pop("init_state"), cfg["model"].pop("init_state_sha256")
    rewrite(out, mutate)
    prof = produce(home, out)
    assert prof["workload_source"] == "derived" and len(prof["workload"]["checkpoint_sha256"]) == 64
    wrong = make_run(home, "b")
    (wrong / "adapter.yaml").write_text(yaml.safe_dump({"run_folder": {"path": str(ck), "checkpoint_sha256": "0" * 64}}))
    rewrite(wrong, lambda cfg: [cfg["model"].pop("init_state"), cfg["model"].pop("init_state_sha256")])
    with pytest.raises(np_.ProfileError, match="records sha256"):
        produce(home, wrong)


def test_v9_two_identical_runs_with_different_launch_deadlines_and_output_folders_are_the_same_work(home):
    a = make_run(home, "a", deadline_unix=1000.0)
    b = make_run(home, "b", deadline_unix=2000.0)
    assert matched(produce(home, a), produce(home, b))["same_work"] is True


def test_v9_the_decoder_comes_from_train_sampler_and_a_wrong_label_is_refused(home):
    pol = produce(home, make_run(home, "a", sampler="policy"), decoder="policy")
    g5 = produce(home, make_run(home, "b", sampler="g5_batch"), decoder="g5_batch")
    assert matched(pol, g5)["same_work"] is True                       # the decoder is a permitted difference, not a semantic one
    with pytest.raises(SystemExit, match="train.sampler"):
        produce(home, make_run(home, "c", sampler="policy"), decoder="g5_batch")


def test_v9_a_task_file_with_the_same_ids_and_changed_statements_is_a_different_workload(home):
    a = make_run(home, "a")
    other = home.root / "other_pool.jsonl"
    other.write_text("".join(json.dumps({"id": f"t{i}", "statement": f"CHANGED statement {i}"}) + "\n" for i in range(6)))
    b = make_run(home, "b")
    rewrite(b, lambda cfg: cfg["task"].update(tasks=str(other)))
    pa, pb = produce(home, a), produce(home, b)
    assert pa["workload"]["task_split_sha256"] != pb["workload"]["task_split_sha256"]
    with pytest.raises(np_.ProfileError, match="task_split_sha256"):
        matched(pa, pb)
