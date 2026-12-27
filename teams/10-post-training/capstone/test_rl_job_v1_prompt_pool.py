"""capstone/rl_job_v1.py and the prompt pool: with the new flags off the trainer config is the one of before; --prompt-pool writes the
train.prompt_sampler block (no screen, MAX_UPDATES not applied, --max-steps and the stop rule on its own stop split instead);
--max-tokens stays 2,048 without the pool and follows the run folder's block_size with it; --exposure-budget is passed through; the pool's time table, scan survey and NO_GO statuses.

    python -m pytest teams/10-post-training/capstone/test_rl_job_v1_prompt_pool.py -q -p no:cacheprovider
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rl_job_v1 as job  # noqa: E402

BASE = ["--g5-root", "g", "--run-folder", "r", "--tokenizer", "t", "--byte-table", "b", "--rl-tasks", "cc.jsonl",
        "--train-pool", "tp", "--heldout-pool", "hp", "--device", "cpu"]


def args(tmp_path, *extra):
    return job.parse_args(BASE + ["--out", str(tmp_path), *extra])


def train_cfg(tmp_path, a):
    return yaml.safe_load(job.write_train_config(a, tmp_path, None, None, 1234.0, 64).read_text())["train"]


# ---------------------------------------------------------------- flags off: as before
def test_without_the_new_flags_the_config_is_the_one_of_before(tmp_path):
    a = args(tmp_path)
    assert a.max_tokens == 2048 and not a.prompt_pool and a.exposure_budget is None and not a.paid_launch
    t = train_cfg(tmp_path, a)
    assert t["steps"] == job.MAX_UPDATES == 10 and t["eval_every"] == 10
    assert t["screen"] == {"n": 64, "k": 8, "min_mixed": 4, "max_truncated": 0.9}
    assert not {"prompt_sampler", "exposure_budget", "paid_launch"} & set(t)
    with pytest.raises(SystemExit):
        args(tmp_path, "--updates", "11")


@pytest.mark.parametrize("flag", [["--max-steps", "50"], ["--pool-mixed-groups", "8"], ["--no-stop-rule"], ["--eval-every-steps", "5"],
                                  ["--stop-split-n", "32"]])
def test_a_pool_flag_without_prompt_pool_is_refused(tmp_path, flag):
    with pytest.raises(SystemExit):
        args(tmp_path, *flag)


# ---------------------------------------------------------------- --prompt-pool
def test_prompt_pool_writes_the_block_and_lifts_max_updates(tmp_path):
    t = train_cfg(tmp_path, args(tmp_path, "--prompt-pool"))
    assert "screen" not in t and t["steps"] == 100 and t["eval_every"] == 10
    assert t["prompt_sampler"] == {"mixed_groups_per_step": 16, "oversample": 2.0, "max_oversample": 4.0, "scan_n": 512,
                                   "min_mixed_share": 0.05, "max_truncated": 0.9, "max_visits_per_prompt": 4,
                                   "max_refill_rounds": 0, "stop_rule": {"patience": 3, "min_delta": 0.0, "split_n": 64}}
    t = train_cfg(tmp_path, args(tmp_path, "--prompt-pool", "--max-steps", "500", "--eval-every-steps", "25", "--pool-mixed-groups", "32",
                                 "--pool-refill-rounds", "2", "--stop-patience", "5", "--stop-split-n", "32",
                                 "--max-truncated", "0.5"))
    assert t["steps"] == 500 > job.MAX_UPDATES and t["eval_every"] == 25
    ps = t["prompt_sampler"]
    assert (ps["mixed_groups_per_step"], ps["max_refill_rounds"], ps["stop_rule"]["patience"], ps["max_truncated"]) == (32, 2, 5, 0.5)
    assert ps["stop_rule"]["split_n"] == 32
    assert train_cfg(tmp_path, args(tmp_path, "--prompt-pool", "--no-stop-rule"))["prompt_sampler"]["stop_rule"] is None


def test_the_written_block_passes_the_trainers_own_checks(tmp_path):
    import capability_gate  # noqa: PLC0415  rl-loop (rl_job_v1 put it on the path)
    import prompt_pool  # noqa: PLC0415
    cfg = yaml.safe_load(job.write_train_config(args(tmp_path, "--prompt-pool"), tmp_path, None, None, 1234.0, 64).read_text())
    assert capability_gate.check_capabilities(cfg) == "single_turn_sync"
    resolved = prompt_pool.resolve_config(cfg["train"]["prompt_sampler"], cfg["train"]["k"])
    prompt_pool.check_combination(resolved, sampler_kind=cfg["train"]["sampler"], route_replay=False, screen=cfg["train"].get("screen"))
    assert resolved["scan_k"] == 8 and resolved["recheck_every"] == 50


@pytest.mark.parametrize("bad", [["--max-steps", "0"], ["--pool-oversample", "0.5"], ["--pool-oversample", "5", "--pool-max-oversample", "4"],
                                 ["--pool-max-oversample", "inf"], ["--pool-min-mixed-share", "1.5"], ["--pool-min-mixed-share", "nan"],
                                 ["--pool-refill-rounds", "-1"], ["--stop-min-delta", "-0.1"], ["--stop-min-delta", "nan"],
                                 ["--pool-max-visits", "0"]])
def test_bad_pool_values_are_refused(tmp_path, bad):
    with pytest.raises(SystemExit):
        args(tmp_path, "--prompt-pool", *bad)


def test_the_pool_time_table_and_the_time_rule():
    kw = dict(scan_n=512, target=16, oversample=2.0, heldout_n=64, eval_k=4, k=8, update_s=16.0, score_s=0.5)
    t = job.pool_time_table(3.0, steps=100, eval_every=10, fixed_s=100.0, sft_s=0.0, recheck_every=50, recheck_n=16, k_hard=32, **kw)
    rows = dict(t["rows"])
    assert rows["scan 512 prompts"] == pytest.approx(512 * 3.5)
    assert rows["100 steps (32 prompts drawn x 8 samples, at most 16 trained)"] == pytest.approx(100 * (32 * 3.5 + 16))
    assert rows["2 re-checks (at most 16 prompts x 32)"] == pytest.approx(2 * 16 * 3.5 * 4)
    assert rows["11 evaluations (64 prompts x 4)"] == pytest.approx(11 * 64 * 3.5 * 0.5)
    assert t["total_s"] == pytest.approx(sum(s for _, s in t["rows"]), abs=0.5)
    need = job.pool_enough_time(1e9, 3.0, eval_every=10, **kw)["needed_s"]
    assert need == pytest.approx(512 * 3.5 + 3 * (32 * 3.5 + 16) + 64 * 3.5 * 0.5)
    assert job.pool_enough_time(need + 1, 3.0, eval_every=10, **kw)["ok"] is True
    assert job.pool_enough_time(need - 1, 3.0, eval_every=10, **kw)["ok"] is False
    # after the scan and the last evaluation, each step costs 128 s plus a tenth of an evaluation (11.2 s): 10.5 of them fit
    fit = job.pool_enough_time(512 * 3.5 + 112.0 + 10.5 * 139.2, 3.0, eval_every=10, **kw)["steps_that_fit"]
    assert fit == 10


# ---------------------------------------------------------------- --max-tokens: 2,048 without the pool, the run folder's with it
def _inputs(tmp_path, block, *extra):
    a = args(tmp_path, *extra)
    a.run_folder = tmp_path / "run"
    a.run_folder.mkdir(exist_ok=True)
    (a.run_folder / "checkpoint.pt").write_bytes(b"fixture")
    (a.run_folder / "manifest.json").write_text(json.dumps({"config": {"model": {"block_size": block}}}))
    for key in ("rl_tasks", "train_pool", "heldout_pool"):
        path = tmp_path / key
        path.write_text("")
        setattr(a, key, path)
    a.no_pack_check = True
    return a


def test_without_the_pool_max_tokens_is_2048_as_on_main(tmp_path):
    with pytest.raises(ValueError, match="block_size 4096 != --max-tokens 2048"):
        job.check_inputs(_inputs(tmp_path, 4096))                             # a 4,096 folder is refused as before
    assert job.check_inputs(_inputs(tmp_path, 2048))["block_size"] == 2048
    assert job.check_inputs(_inputs(tmp_path, 4096, "--max-tokens", "4096"))["block_size"] == 4096


def test_with_the_pool_max_tokens_defaults_to_the_run_folders_block_size(tmp_path):
    a = _inputs(tmp_path, 4096, "--prompt-pool")
    assert job.check_inputs(a)["block_size"] == 4096 and a.max_tokens == 4096
    with pytest.raises(ValueError, match="block_size 4096 != --max-tokens 2048"):
        job.check_inputs(_inputs(tmp_path, 4096, "--prompt-pool", "--max-tokens", "2048"))  # an explicit value must still match
    with pytest.raises(ValueError, match="max-new"):
        job.check_inputs(_inputs(tmp_path, 1024, "--prompt-pool", "--max-new", "1536"))  # the default context is checked once known
    with pytest.raises(SystemExit):
        args(tmp_path, "--max-tokens", "1024", "--max-new", "1536")           # an explicit one as before, at parse time


# ---------------------------------------------------------------- exposure budget
def test_the_exposure_budget_is_passed_to_the_trainer_only_when_given(tmp_path):
    block = {"ledger_path": str(tmp_path / "ledger.db"), "cap": 1000, "contract": "c", "stage": "rl", "source": "code", "language": "en"}
    f = tmp_path / "budget.json"
    f.write_text(json.dumps(block))
    t = train_cfg(tmp_path, args(tmp_path, "--exposure-budget", str(f), "--paid-launch"))
    assert t["exposure_budget"] == block and t["paid_launch"] is True
    t = train_cfg(tmp_path, args(tmp_path, "--exposure-budget", str(f)))
    assert t["exposure_budget"] == block and "paid_launch" not in t
    with pytest.raises(SystemExit):
        args(tmp_path, "--exposure-budget", str(tmp_path / "missing.json"))


# ---------------------------------------------------------------- reports and statuses
def _scan():
    return {"k": 8, "n": 2, "per_task": [{"id": "a", "passes": 0}, {"id": "b", "passes": 0}], "mixed": 0, "mixed_share": 0.0,
            "min_mixed_share": 0.05, "histogram": {"0": 2}, "min_mixed": 1, "reasons": {"wrong_answer": 16}, "truncated": 0.1,
            "mean_tokens": 300.0, "rollout_s": 1.0, "score_s": 2.0}


def test_a_cold_start_stop_is_a_result_with_a_scan_survey(tmp_path, monkeypatch):
    import train  # noqa: PLC0415
    a = args(tmp_path, "--prompt-pool")
    a.rl_tasks = tmp_path / "tasks.jsonl"
    a.rl_tasks.write_text("")
    (tmp_path / "rl").mkdir()
    (tmp_path / "rl" / "scan.json").write_text(json.dumps(_scan()))
    monkeypatch.setattr(job, "install_detector", lambda *x: None)
    monkeypatch.setattr(train, "train", lambda cfg: {"status": "NO_GO_COLD_START", "prompt_pool": {"prompts": 2}})
    res = job.rl_step(a, tmp_path, None, None, 1234.0, 64)
    assert res["status"] == "NO_GO_COLD_START" and res.get("ok", True) and res["prompt_pool"] == {"prompts": 2}
    assert res["scan_survey"]["mixed"] == 0 and res["scan_survey"]["min_mixed_share"] == 0.05
    assert (tmp_path / "scan_survey.json").is_file() and "screen_survey" not in res


@pytest.mark.parametrize("status", ["NO_GO_COLD_START", "NO_GO_POOL_EXHAUSTED"])
def test_main_deletes_rl_state_after_a_pool_gate_stop(tmp_path, monkeypatch, status):
    def stopped(a, out):
        (out / "rl").mkdir()
        (out / "rl" / "summary.json").write_text(json.dumps({"status": status}))
        (out / "rl_state").mkdir()
        return 0
    monkeypatch.setattr(job, "run", stopped)
    assert job.main(BASE + ["--out", str(tmp_path / "o"), "--prompt-pool"]) == 0 and not (tmp_path / "o" / "rl_state").exists()


def test_the_jobs_pool_settings_stop_a_run_whose_samples_all_hit_the_cap(tmp_path):
    import train  # noqa: PLC0415
    from test_objective_v1_trainer import _toy_cfg  # noqa: PLC0415  rl-loop: a tiny model with no eos

    block = train_cfg(tmp_path, args(tmp_path, "--prompt-pool"))["prompt_sampler"]
    toy = {**block, "scan_n": 16, "stop_rule": {**block["stop_rule"], "split_n": 8}}  # the toy pool has 64 prompts, the job's split 64
    s = train.train(_toy_cfg(tmp_path, "cut", prompt_sampler=toy))
    assert s["status"] == "NO_GO_TRUNCATED" and s["scan"]["truncated"] == 1.0 > block["max_truncated"]
    assert (tmp_path / "cut" / "scan.json").is_file() and (tmp_path / "cut" / "metrics.jsonl").read_text() == ""


# ---------------------------------------------------------------- frontier flags
def test_frontier_flags_write_their_sub_blocks_only_when_given(tmp_path):
    plain = train_cfg(tmp_path, args(tmp_path, "--prompt-pool"))["prompt_sampler"]
    assert not {"selection", "priors", "pre_filter", "budget"} & set(plain)
    (tmp_path / "pri.jsonl").write_text("")
    ps = train_cfg(tmp_path, args(tmp_path, "--prompt-pool", "--pool-selection", "learnability", "--pool-priors", str(tmp_path / "pri.jsonl"),
                                  "--pool-prefilter", "--pool-budget-max", "32"))["prompt_sampler"]
    assert ps["selection"] == "learnability" and ps["pre_filter"] is True and ps["budget"] == {"n_low": 2, "n_up": 32}
    assert Path(ps["priors"]["file"]).name == "pri.jsonl"
    import prompt_pool  # noqa: PLC0415
    prompt_pool.resolve_config(ps, 8)   # the trainer accepts what the job writes


@pytest.mark.parametrize("bad", [["--pool-prefilter"], ["--pool-budget-max", "32"], ["--pool-selection", "learnability"]])
def test_frontier_flags_need_prompt_pool(tmp_path, bad):
    with pytest.raises(SystemExit):
        args(tmp_path, *bad)
