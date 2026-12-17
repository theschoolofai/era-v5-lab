"""rollout_scorer.py: a score file counts as done only for the same profile and tokenizer as the job (no torch needed).

The scorer's own stand-in writes the score file minibench_lab.py would write: the same model_revision, step, rule, profile
and tokenizer_sha256 as its arguments. test_rollout_scorer.py covers the rest of the job with the real minibench stand-in.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_rollout_scorer_identity.py -q
"""
import json
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rollout_scorer as rs  # noqa: E402

TOK_A, TOK_B = "cd" * 32, "ef" * 32


def make_step(root, step=10, role="rollout"):
    """A step folder as rollout_check.py exports it: request.json, one weights file, its model config."""
    step_dir = root / f"step_{step:06d}"
    step_dir.mkdir(parents=True)
    weights = step_dir / f"{role}.safetensors"
    weights.write_bytes(f"{role} weights at step {step}".encode())
    (step_dir / "model_config.json").write_text("{}")
    (step_dir / "request.json").write_text(json.dumps({
        "step": step, "model_config": "model_config.json",
        "weights": {role: {"file": weights.name, "sha256": rs.file_sha256(weights)}},
        "scores": {role: f"{role}.score.json"}}))
    return step_dir


class FakeMinibench:
    """Stands in for eval_watcher.run_scorer: writes a score file from the command line, optionally edited by `edit`."""

    def __init__(self, edit=None):
        self.calls, self.edit = [], edit

    def __call__(self, argv, log_path, timeout, stop):
        a = dict(zip(argv[2::2], argv[3::2]))
        self.calls.append(a)
        doc = {"model_revision": a["--weights-sha256"], "step": int(a["--step"]), "rule": a["--rule"],
               "profile": a["--profile"], "tokenizer_sha256": a["--tokenizer-sha256"]}
        if self.edit:
            self.edit(doc)
        Path(a["--out"]).write_text(json.dumps(doc), encoding="utf-8")
        return 0


def job(tmp_path, root, *, profile="quick", tokenizer=TOK_A):
    return ["--check-dir", str(root), "--device", "cpu", "--profile", profile, "--tokenizer", "t.json",
            "--tokenizer-sha256", tokenizer, "--byte-table", "b.npz", "--cache", "cache",
            "--slot-lock", str(tmp_path / "gpu_slot.lock"), "--max-batch-tokens", "4096"]


def run(argv, scorer):
    return rs.main(argv, run=scorer, stop=threading.Event())


def score_doc(step_dir, role="rollout"):
    return json.loads((step_dir / f"{role}.score.json").read_text(encoding="utf-8"))


def test_a_quick_score_is_scored_again_by_a_full_profile_job(tmp_path):
    root = tmp_path / "run"
    step_dir = make_step(root)
    scorer = FakeMinibench()
    assert run(job(tmp_path, root, profile="quick"), scorer) == 0
    assert run(job(tmp_path, root, profile="full"), scorer) == 0
    assert [c["--profile"] for c in scorer.calls] == ["quick", "full"]
    assert score_doc(step_dir)["profile"] == "full"


def test_a_score_under_another_tokenizer_is_scored_again(tmp_path):
    root = tmp_path / "run"
    step_dir = make_step(root)
    scorer = FakeMinibench()
    assert run(job(tmp_path, root, tokenizer=TOK_A), scorer) == 0
    assert run(job(tmp_path, root, tokenizer=TOK_B), scorer) == 0
    assert [c["--tokenizer-sha256"] for c in scorer.calls] == [TOK_A, TOK_B]
    assert score_doc(step_dir)["tokenizer_sha256"] == TOK_B


def test_a_score_with_the_same_profile_and_tokenizer_is_skipped_on_restart(tmp_path):
    root = tmp_path / "run"
    make_step(root)
    scorer = FakeMinibench()
    assert run(job(tmp_path, root), scorer) == 0
    assert run(job(tmp_path, root), scorer) == 0
    assert len(scorer.calls) == 1


def test_a_legacy_score_without_profile_or_tokenizer_is_scored_once_then_skipped(tmp_path):
    """A score file from before the keys existed: it is scored once more, the new file carries both keys, and stays done."""
    root = tmp_path / "run"
    step_dir = make_step(root)
    (step_dir / "rollout.score.json").write_text(json.dumps(
        {"model_revision": json.loads((step_dir / "request.json").read_text())["weights"]["rollout"]["sha256"],
         "step": 10, "rule": "production"}), encoding="utf-8")
    scorer = FakeMinibench()
    assert run(job(tmp_path, root), scorer) == 0
    assert len(scorer.calls) == 1
    assert (score_doc(step_dir)["profile"], score_doc(step_dir)["tokenizer_sha256"]) == ("quick", TOK_A)
    assert run(job(tmp_path, root), scorer) == 0
    assert len(scorer.calls) == 1


def test_a_score_that_keeps_the_wrong_profile_is_given_up_not_rescored_forever(tmp_path):
    """If minibench_lab.py wrote a profile other than the one asked for, the file is never done: it fails, then gives up."""
    root = tmp_path / "run"
    make_step(root)
    scorer = FakeMinibench(edit=lambda doc: doc.update(profile="smoke"))
    for _ in range(3):
        assert run(job(tmp_path, root), scorer) == 1
    assert len(scorer.calls) == 2
    rows = [json.loads(x) for x in (root / rs.LOG).read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["failed", "failed", "gave_up"]
