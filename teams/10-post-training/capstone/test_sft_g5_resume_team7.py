"""`sft_g5.py --save-every` with `--team7-ckpt-remote`: the resume state goes through Team 7's Checkpointer.

The same tiny CPU model and stand-in adapter result as test_sft_g5_resume.py, with Team 7's real Checkpointer writing to a
directory store. A run stopped mid-way and started again must match an unbroken run in every loss and in the saved model's
sha256, and Team 7's own checks (strict keys, state digest, probe loss, next batch, environment) must pass on the way.
The `real_standin` test kills the trainer's command line with SIGKILL on a G10 stand-in run folder (G10_STANDIN_ADAPTER).
Mechanics only.

    python -m pytest capstone/test_sft_g5_resume_team7.py -q
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("torch.distributed.checkpoint")
import test_sft_g5_resume as local  # noqa: E402
from test_sft_g5_resume import _die_in_update, _losses, _run, _same_saved_model, _with_dropout  # noqa: E402
from test_sft_router_freeze import _py, _standin_args, needs_standin  # noqa: E402
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402

_parametrize = pytest.mark.parametrize
deterministic, standin = local.deterministic, local.standin  # the same fixtures
MUON = ["--optimizer", "hybrid_muon", "--muon-lr", "0.01"]
METHODS = [("full", []), ("full", MUON), ("lora", []), ("dt", []), ("dt", MUON),
           ("dt", MUON + ["--grad-checkpointing"]), ("markers", ["--marker-rows"])]
IDS = ["full", "full-muon", "lora", "dt", "dt-muon", "dt-recompute", "markers"]


def _t7(d: Path, out: str, every: int = 2) -> list:
    return ["--save-every", str(every), "--team7-ckpt-remote", str(d / f"store-{out}")]


def _store(d: Path, out: str) -> Path:
    return d / f"store-{out}" / f"{out}.resume"


def _wait_committed(d: Path, out: str, step: int, seconds: float = 60.0) -> None:
    """Team 7 commits in a background thread, which outlives a simulated crash: wait for it before starting again."""
    latest = _store(d, out) / "latest.json"
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if latest.exists() and json.loads(latest.read_text()).get("step") == step:
            for t in threading.enumerate():
                if t is not threading.current_thread() and t.daemon and "_upload_and_commit" in t.name:
                    t.join(seconds)
            return
        time.sleep(0.05)
    raise AssertionError(f"step {step} of {out} was not committed")


def _crash(d: Path, monkeypatch, out: str, method: str, *extra: str, update: int = 6, committed: int = 4,
           device: str = "cpu") -> None:
    restore = _die_in_update(monkeypatch, update)
    with pytest.raises(KeyboardInterrupt):
        _run(d, out, method, *extra, *_t7(d, out), device=device)
    restore()
    _wait_committed(d, out, committed)


def _resume_equals_whole(d: Path, monkeypatch, method: str, extra: list, device: str = "cpu") -> dict:
    whole = _run(d, "whole", method, *extra, *_t7(d, "whole"), device=device)
    _crash(d, monkeypatch, "crashed", method, *extra, device=device)
    done = _run(d, "crashed", method, *extra, *_t7(d, "crashed"), device=device)
    assert done["resumed_from_step"] == 4 and "resumed_from_step" not in whole
    assert _losses(done) == _losses(whole) and len(done["log"]) == 7
    assert _same_saved_model(d, "whole", "crashed") and done["reload_parity"]["pass"]
    assert done["optimizer"]["optim_steps"] == whole["optimizer"]["optim_steps"] == 7
    assert whole["team7_resume"]["saved_steps"] == [2, 4, 6] and done["team7_resume"]["saved_steps"] == [6]
    assert not (d / "crashed" / "train_state.pt").exists() and not (d / "whole" / "train_state.pt").exists()
    return done


@_parametrize("method,extra", METHODS, ids=IDS)
def test_crash_and_resume_through_team7_equals_uninterrupted(standin, monkeypatch, method, extra):
    done = _resume_equals_whole(standin, monkeypatch, method, extra)
    if method == "dt":
        whole = json.loads((standin / "whole" / "sft_report.json").read_text())
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]
        assert (standin / "crashed" / "dt_keep_masks.bin").read_bytes() == (standin / "whole" / "dt_keep_masks.bin").read_bytes()


@_parametrize("method,extra", METHODS, ids=IDS)
def test_saving_through_team7_leaves_the_training_unchanged(standin, monkeypatch, method, extra):
    """A save only reads the model, the optimizer and the generators: a run that saves after every update has the losses
    and the saved model of a run that never saves."""
    _with_dropout(monkeypatch)
    never = _run(standin, "never", method, *extra)
    saving = _run(standin, "saving", method, *extra, *_t7(standin, "saving", 1))
    assert saving["team7_resume"]["saved_steps"] == [1, 2, 3, 4, 5, 6]
    assert _losses(saving) == _losses(never) and _same_saved_model(standin, "never", "saving")


@_parametrize("method", ["full", "lora", "dt"])
def test_crash_and_resume_through_team7_with_dropout(standin, monkeypatch, method):
    """Every update draws from torch's generator, which Team 7 restores; its probe runs in eval mode and draws nothing."""
    _with_dropout(monkeypatch)
    _resume_equals_whole(standin, monkeypatch, method, [])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@_parametrize("method,extra", [("full", []), ("full", MUON), ("lora", []), ("dt", [])],
              ids=["full", "full-muon", "lora", "dt"])
def test_crash_and_resume_through_team7_with_dropout_on_cuda(standin, monkeypatch, method, extra):
    monkeypatch.setenv("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    _with_dropout(monkeypatch)
    _resume_equals_whole(standin, monkeypatch, method, extra, device="cuda")


def test_a_damaged_newest_commit_falls_back_to_the_one_before(standin, monkeypatch):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole"))
    _crash(standin, monkeypatch, "a", "full")
    newest = _store(standin, "a") / json.loads((_store(standin, "a") / "latest.json").read_text())["path"]
    data = sorted(newest.glob("__0_*"))[0]
    raw = bytearray(data.read_bytes())
    raw[len(raw) // 2] ^= 1
    data.write_bytes(bytes(raw))
    done = _run(standin, "a", "full", *_t7(standin, "a"))
    assert done["resumed_from_step"] == 2
    assert _losses(done) == _losses(whole) and _same_saved_model(standin, "whole", "a")


@_parametrize("change", ["lr", "train_rows", "base_model"])
def test_a_commit_from_a_different_run_is_refused_with_exit_78(standin, monkeypatch, capsys, change):
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    commits = (_store(standin, "a") / "commits.jsonl").read_bytes()
    lr = "1e-2"
    if change == "lr":
        lr = "2e-2"
    elif change == "train_rows":
        p = standin / "train.jsonl"
        p.write_text("".join(p.read_text(encoding="utf-8").splitlines(keepends=True)[:-1]), encoding="utf-8")
    else:
        real = ta.build

        def other(config, device="cpu"):
            result = real(config, device)
            with torch.no_grad():
                result.require_bundle().model.blocks[0].attn.q.weight.add_(1e-3)
            return result

        monkeypatch.setattr(ta, "build", other)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"), lr=lr)
    assert stop.value.code == 78
    assert "belongs to a different run" in capsys.readouterr().err
    assert (_store(standin, "a") / "commits.jsonl").read_bytes() == commits
    assert not (standin / "a" / "sft_report.json").exists()


def test_a_run_stopped_by_the_time_cap_commits_and_continues(standin):
    whole = _run(standin, "whole", "full", *_t7(standin, "whole", 5))
    first = _run(standin, "capped", "full", *_t7(standin, "capped", 5), "--max-train-seconds", "1e-9")
    assert first["stopped_early"]["after_step"] == 1 and first["team7_resume"]["saved_steps"] == [1]
    done = _run(standin, "capped", "full", *_t7(standin, "capped", 5))
    assert done["resumed_from_step"] == 1 and "stopped_early" not in done
    assert _losses(done) == _losses(whole) and _same_saved_model(standin, "whole", "capped")


def test_the_same_command_after_a_finished_run_repeats_its_tail(standin):
    """Commits stay in the store (retention is Team 7's job), so a second start continues from the last periodic one."""
    first = _run(standin, "a", "lora", *_t7(standin, "a"))
    sha = first["reload_parity"]["state_sha256"]
    again = _run(standin, "a", "lora", *_t7(standin, "a"))
    assert again["resumed_from_step"] == 6 and _losses(again) == _losses(first)
    assert again["reload_parity"]["state_sha256"] == sha


@_parametrize("failing,fenced,code", [(1, False, 75), (1, True, 78), (3, False, 75)],
              ids=["first-retry", "first-fenced", "last-retry"])
def test_a_commit_that_fails_stops_the_run(standin, monkeypatch, capsys, failing, fenced, code):
    """Of the commits after updates 2, 4 and 6, one fails: the next save, or the end of training, must stop the run."""
    t7 = sft_g5._load_team7_ckpt()
    real, calls = t7.Checkpointer._upload_and_commit, []

    def commit(self, *args, **kwargs):
        calls.append(None)
        if len(calls) != failing:
            return real(self, *args, **kwargs)
        self._ok, self.fenced = False, fenced

    monkeypatch.setattr(sft_g5, "_load_team7_ckpt", lambda: t7)
    monkeypatch.setattr(t7.Checkpointer, "_upload_and_commit", commit)
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == code
    assert "commit failed" in capsys.readouterr().err
    assert not (standin / "a" / "sft_report.json").exists()


@_parametrize("idle,extra", [("expert", MUON), ("spare", [])], ids=["muon-idle-expert", "adamw-no-gradient"])
def test_a_never_updated_parameter_resumes_or_is_refused_before_the_first_commit(standin, monkeypatch, capsys, idle,
                                                                                 extra):
    """An expert that sees no tokens has no Muon state, and a parameter that never gets a gradient has no AdamW state.
    A torch that cannot load such a state must say so at the first save, not after a crash."""
    if idle == "expert":
        real = ta.build

        def build(config, device="cpu"):
            result = real(config, device)
            result.require_bundle().model.blocks[0].moe.experts[1].gate.weight.register_hook(torch.zeros_like)
            return result

        monkeypatch.setattr(ta, "build", build)
    else:
        init = local.LanguageModel.__init__

        def with_spare(self, *args, **kwargs):  # in every model, the reloaded one too
            init(self, *args, **kwargs)
            self.blocks[0].register_parameter("spare", torch.nn.Parameter(torch.ones(3, 3)))

        monkeypatch.setattr(local.LanguageModel, "__init__", with_spare)
    if sft_g5._torch_reads_absent_optim_state():
        _resume_equals_whole(standin, monkeypatch, "full", extra)
        assert any(json.loads(p.read_text())["optim_state_absent"] for p in
                   _store(standin, "whole").glob("main/*/MANIFEST.json"))
    else:
        with pytest.raises(SystemExit) as stop:
            _run(standin, "a", "full", *extra, *_t7(standin, "a"))
        assert stop.value.code == 78
        assert "never updated" in capsys.readouterr().err
        assert not (_store(standin, "a") / "commits.jsonl").exists()


def test_when_every_commit_is_damaged_the_run_is_refused_not_restarted(standin, monkeypatch, capsys):
    monkeypatch.delenv("V5_EVENTS_DIR", raising=False)
    _crash(standin, monkeypatch, "a", "full", update=4, committed=2)
    for data in _store(standin, "a").glob("main/*/__0_*"):
        raw = bytearray(data.read_bytes())
        raw[len(raw) // 2] ^= 1
        data.write_bytes(bytes(raw))
    with pytest.raises(SystemExit) as stop:
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert stop.value.code == 78
    err = capsys.readouterr().err
    assert "no usable checkpoint" in err and "V5_EVENTS_DIR" in err
    assert not (standin / "a" / "sft_report.json").exists()


def test_a_local_state_file_is_not_silently_ignored(standin, monkeypatch):
    restore = _die_in_update(monkeypatch, 4)
    with pytest.raises(KeyboardInterrupt):
        _run(standin, "a", "full", "--save-every", "2")
    restore()
    kept = (standin / "a" / "train_state.pt").read_bytes()
    with pytest.raises(SystemExit, match="without --team7-ckpt-remote"):
        _run(standin, "a", "full", *_t7(standin, "a"))
    assert (standin / "a" / "train_state.pt").read_bytes() == kept


# sft_g5's command line, killed with SIGKILL at the start of update G10_KILL_IN_UPDATE, once G10_WAIT_FOR (a
# latest.json) names update 2
_KILLED_RUN = r"""
import json, os, signal, sys, time
sys.path.insert(0, "capstone")
import sft_g5
real, calls = sft_g5.bench.lr_at, []
def lr_at(step, args):
    calls.append(step)
    if len(calls) == int(os.environ["G10_KILL_IN_UPDATE"]):
        path = os.environ["G10_WAIT_FOR"]
        for _ in range(1200):
            if os.path.exists(path) and json.load(open(path)).get("step") == 2:
                os.kill(os.getpid(), signal.SIGKILL)
            time.sleep(0.05)
        raise SystemExit("update 2 was never committed")
    return real(step, args)
sft_g5.bench.lr_at = lr_at
sys.exit(sft_g5.main(sys.argv[1:]))
"""


@needs_standin
@_parametrize("method", [
    ["--method", "full"],
    ["--method", "full", "--optimizer", "hybrid_muon"],
    ["--method", "lora", "--marker-rows", "--wd", "0"],
    ["--method", "dt", "--dt-targets", "g5_gate", "--dt-calib-rows", "3", "--optimizer", "hybrid_muon",
     "--grad-checkpointing"],
    ["--method", "markers", "--marker-rows", "--wd", "0", "--marker-lr", "1e-2"],
], ids=["full", "full-muon", "lora-markers", "dt-muon-recompute", "markers"])
def test_real_standin_killed_and_resumed_through_team7_equals_unbroken(tmp_path, monkeypatch, method):
    monkeypatch.setenv("OMP_NUM_THREADS", "1")  # same-seed CPU runs are then bit-equal
    common = _standin_args(tmp_path) + ["--steps", "5", *method]
    whole = _py(common + [*_t7(tmp_path, "whole"), "--out", str(tmp_path / "whole")], tmp_path)
    if whole.returncode == 78 and "never updated" in whole.stderr and not sft_g5._torch_reads_absent_optim_state():
        pytest.skip(whole.stderr.strip().splitlines()[-1])
    assert whole.returncode == 0, whole.stderr[-3000:]
    cut = common + [*_t7(tmp_path, "cut"), "--out", str(tmp_path / "cut")]
    latest = _store(tmp_path, "cut") / "latest.json"
    monkeypatch.setenv("G10_KILL_IN_UPDATE", "4")
    monkeypatch.setenv("G10_WAIT_FOR", str(latest))
    killed = _py(["-c", _KILLED_RUN, *cut[1:]], tmp_path)
    assert killed.returncode == -9, (killed.returncode, killed.stderr[-3000:])
    assert not (tmp_path / "cut" / "sft_report.json").exists() and not (tmp_path / "cut" / "model.safetensors").exists()
    assert json.loads(latest.read_text())["step"] == 2
    again = _py(cut, tmp_path)
    assert again.returncode == 0, again.stderr[-3000:]
    whole, done = (json.loads((tmp_path / x / "sft_report.json").read_text()) for x in ("whole", "cut"))
    assert done["resumed_from_step"] == 2 and "resumed_from_step" not in whole
    assert _losses(done) == _losses(whole) and len(done["log"]) == 5
    assert _same_saved_model(tmp_path, "whole", "cut")
    for rep in (whole, done):
        assert rep["reload_parity"]["pass"] and rep["router_weights"]["pass"] and rep["router_bias_unchanged"]["pass"]
    assert done["optimizer"]["optim_steps"] == 5
    assert done.get("writeback_step1") == whole.get("writeback_step1")
    assert done.get("frozen_weights_unchanged") == whole.get("frozen_weights_unchanged")
    if "dt" in method:
        assert done["method"]["deletion_final"] == whole["method"]["deletion_final"]
