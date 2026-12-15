"""val_bpb_lab.py (#2057): the eval watcher's bits-per-byte scorer for Team 7 store commits (CPU, no network).

A Team 5 LanguageModel at val_bpb's test size is saved through Team 7's Checkpointer (one commit at step 10). It is scored
by run_lab_ckpt.py --scorer val_bpb_lab:team5 on native test shards, under each eval profile mode, and the number is
compared with val_bpb.py --shards --weights-safetensors on a strip of the same commit (#2064): the same scoring code, so
the same bits. Needs torch >= 2.14.1, safetensors, pyarrow and lm-eval (lm_eval_lab.py imports it); skipped otherwise.

    python -m pytest teams/09-evaluation/harness_lab/tests/test_val_bpb_lab.py -q
"""
import importlib
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
pytest.importorskip("lm_eval")
HERE = Path(__file__).resolve().parent
LAB = HERE.parent
VAL_BPB = LAB.parent / "val_bpb"
_spec = importlib.util.spec_from_file_location("run_lab_ckpt", LAB / "run_lab_ckpt.py")
rl = importlib.util.module_from_spec(_spec)
sys.modules["run_lab_ckpt"] = rl
_spec.loader.exec_module(rl)   # puts Team 5's harness and Team 7's folders on sys.path
if rl.version_key(torch.__version__) < rl.version_key(rl.MIN_TORCH):
    pytest.skip(f"run_lab_ckpt.py needs torch {rl.MIN_TORCH}", allow_module_level=True)
for p in (LAB, VAL_BPB, VAL_BPB / "tests"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import shard_contract as sc  # noqa: E402
import strip_ckpt  # noqa: E402
import test_shard_contract_v6 as v6  # noqa: E402
import test_val_bpb as base  # noqa: E402
import val_bpb_lab  # noqa: E402
from test_val_bpb import art  # noqa: E402,F401

RUN_ID = "run-b"
COMMIT = "main/step_00000010-e1"


@pytest.fixture
def store(tmp_path, art, monkeypatch):
    """One commit at step 10 of a val_bpb-test-size Team 5 model (kas_v2 head), probe bits for cpu, saved with the
    probe lm_eval_lab.probe_loss that run_lab_ckpt.py's export compares. The scorer loads the stand-in artifacts."""
    import lm_eval_lab
    from ckpt.ckpt import Checkpointer
    from trainer.tiny import SyntheticLoader

    monkeypatch.setattr(art, "eos_id", base.EOS, raising=False)
    monkeypatch.setattr(val_bpb_lab, "load_artifacts", lambda a, m: art)
    monkeypatch.setenv("V5_EVENTS_DIR", str(tmp_path / "events"))
    monkeypatch.setenv("TOKENIZER_SHA", art.tokenizer_sha)             # MANIFEST.json env.tokenizer_sha
    importlib.import_module("week2.kas_v2")
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    model = lm_eval_lab.build_model(base.TINY, art)
    optim = torch.optim.AdamW(model.parameters(), lr=1e-2)
    ids = torch.arange(32).reshape(2, 16)
    torch.nn.functional.cross_entropy(model(ids, torch.ones_like(ids, dtype=torch.bool)).flatten(0, 1).float(),
                                      ids.flatten()).backward()
    optim.step()                                                        # weights differ from a fresh build
    ck = Checkpointer(RUN_ID, str(tmp_path / "local"), str(tmp_path / "store"), seed=0)
    assert ck.save(10, model, optim, SyntheticLoader(0, 2, 0, 1), lm_eval_lab.probe_loss, tokens=40) and ck.wait()
    torch.use_deterministic_algorithms(False)
    config = tmp_path / "model.json"
    config.write_text(json.dumps({"model": base.TINY}), encoding="utf-8")
    root, pin = v6._native(tmp_path, art)
    yield {"run": tmp_path / "store" / RUN_ID, "config": config, "root": root, "pin": pin, "tmp": tmp_path}


def run_profile(s, run_id=RUN_ID, **over) -> Path:
    path = s["tmp"] / f"run_profile_{run_id}.json"
    kw = dict(run_id=run_id, tokenizer_sha="stand-in", valid_vocab=131072, eos_id=base.EOS, dictionary_sha=v6.DICT,
              encoder_sha=v6.ENC)
    kw.update(over)
    path.write_text(json.dumps(sc.make_run_profile(**kw)), encoding="utf-8")
    return path


def commit_profile(s, commit=COMMIT, bound_to=None) -> Path:
    """<profile dir>/<commit path>.json, bound to the commit's MANIFEST.json (or to another file, bound_to)."""
    folder = s["tmp"] / "profiles"
    path = folder / f"{commit}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    ep = sc.make_eval_profile(bound_to or s["run"] / commit / "MANIFEST.json", RUN_ID, "stand-in", 131072, base.EOS,
                              v6.DICT, v6.ENC)
    path.write_text(json.dumps(ep), encoding="utf-8")
    return folder


def score(s, *profile, extra=()) -> dict:
    out = s["tmp"] / f"out{len(list(s['tmp'].glob('out*.json')))}.json"
    argv = ["--run-dir", str(s["run"]), "--step", "10", "--scorer", "val_bpb_lab:team5", "--out", str(out), *extra,
            "--model-config", str(s["config"]), "--tokenizer", "unused", "--tokenizer-sha256", "stand-in",
            "--byte-table", str(base.REPO / base.val_bpb.BYTE_TABLE), "--shards", str(s["root"]),
            "--manifest-list", str(s["pin"]), "--dictionary-sha256", v6.DICT, "--encoder-sha256", v6.ENC,
            "--max-batch-tokens", "64", *profile]
    assert rl.main(argv) == 0
    return json.loads(out.read_text(encoding="utf-8"))


def test_run_mode_scores_the_commit_with_the_bits_of_val_bpb_on_its_strip(store, monkeypatch):
    """The watcher's number equals val_bpb.py --shards --weights-safetensors on a strip of the same commit."""
    doc = score(store, "--profile-mode", "run", "--run-profile", str(run_profile(store)))
    total = next(r for r in doc["records"] if r["task"] == "val_bpb")
    strip = store["tmp"] / "step10.safetensors"
    strip_ckpt.strip(store["run"], 10, strip)
    ep = store["tmp"] / "strip_profile.json"   # val_bpb.py's own way: a profile pinned on the strip file (#2064)
    ep.write_text(json.dumps(sc.make_eval_profile(strip, RUN_ID, "stand-in", 131072, base.EOS, v6.DICT, v6.ENC)),
                  encoding="utf-8")
    ref = base.run(store["tmp"], val_bpb_lab.load_artifacts(None, None), monkeypatch, "--shards", str(store["root"]),
                   "--manifest-list", str(store["pin"]), "--dictionary-sha256", v6.DICT, "--encoder-sha256", v6.ENC,
                   "--eval-profile", str(ep), weights=("--weights-safetensors", str(strip)))
    assert total["value"] == round(ref["result"]["all"]["bpb_pooled"], 6)
    assert total["detail"]["nll_nats"] == ref["result"]["all"]["nll_nats"]
    assert total["detail"]["scored_tokens"] == ref["result"]["all"]["scored_tokens"]
    assert total["model_revision"] == json.loads((strip.with_name(strip.name + ".json")).read_text())["model_revision"]


def test_the_records_name_what_was_scored_and_pass_the_v1_check(store):
    doc = score(store, "--profile-mode", "run", "--run-profile", str(run_profile(store)))
    tasks = {r["task"]: r for r in doc["records"]}
    assert set(tasks) == {"val_bpb", "val_bpb.en-dclm", f"val_bpb.lane.{tasks['val_bpb.en-dclm']['detail']['lane']}"}
    assert [t for t, r in tasks.items() if r["primary"]] == ["val_bpb"]
    total = tasks["val_bpb"]
    assert (total["metric"], total["decoding"], total["format"], total["checkpoint"]["step"]) == ("bpb", "loglikelihood", "fp32", 10)
    assert total["detail"]["profile_source"] == f"eval-run-profile:{RUN_ID}" and total["detail"]["profile"]["native"] is True
    assert total["detail"]["shard_catalog"]["selection"] and total["item_set"].startswith("shards:")
    assert any("lower is better" in n for n in total["notes"])
    assert rl.load_converter().check(doc, 0)


def test_commit_mode_gives_the_same_number_from_a_profile_pinned_on_the_commit(store):
    by_run = score(store, "--profile-mode", "run", "--run-profile", str(run_profile(store)))
    by_commit = score(store, "--profile-mode", "commit", "--profile-dir", str(commit_profile(store)))
    a, b = (next(r for r in d["records"] if r["task"] == "val_bpb") for d in (by_run, by_commit))
    assert a["value"] == b["value"] and b["detail"]["profile_source"] == f"eval-profile:{RUN_ID}"


def test_commit_mode_refuses_a_commit_with_no_profile_and_writes_nothing(store):
    empty = store["tmp"] / "no_profiles"
    empty.mkdir()
    with pytest.raises(SystemExit, match="no eval profile pinned for commit main/step_00000010-e1"):
        score(store, "--profile-mode", "commit", "--profile-dir", str(empty))
    assert not list(store["tmp"].glob("out*.json"))


def test_commit_mode_refuses_a_profile_pinned_on_another_file(store):
    other = store["tmp"] / "other.bin"
    other.write_bytes(b"another checkpoint")
    with pytest.raises(SystemExit, match="names checkpoint"):
        score(store, "--profile-mode", "commit", "--profile-dir", str(commit_profile(store, bound_to=other)))


def test_run_mode_refuses_the_profile_of_another_run(store):
    with pytest.raises(SystemExit, match="a profile from another run"):
        score(store, "--profile-mode", "run", "--run-profile", str(run_profile(store, run_id="run-other")))


def test_a_profile_that_disagrees_with_the_loaded_artifacts_is_refused_before_the_export(store, capsys):
    with pytest.raises(SystemExit, match="eval profile refused"):
        score(store, "--profile-mode", "run", "--run-profile", str(run_profile(store, eos_id=7)))
    assert "export ok" not in capsys.readouterr().out


@pytest.mark.parametrize("flags, message", [
    (["--profile-mode", "commit"], "takes --profile-dir"),
    (["--profile-mode", "run"], "takes --run-profile"),
    (["--profile-mode", "run", "--run-profile", "p.json", "--profile-dir", "d"], "takes --run-profile, not --profile-dir"),
    ([], "--profile-mode"),
])
def test_the_profile_mode_has_no_default_and_takes_only_its_own_input(flags, message, capsys):
    with pytest.raises(SystemExit):
        val_bpb_lab.team5(["--model-config", "m.json", "--tokenizer", "t", "--tokenizer-sha256", "x", "--byte-table", "b",
                           "--shards", "s", "--max-batch-tokens", "64", *flags])
    assert message in capsys.readouterr().err


def test_make_run_profile_names_no_file_and_make_profile_needs_one(tmp_path):
    script = VAL_BPB / "shard_contract.py"
    common = ["--run-id", RUN_ID, "--tokenizer-sha", "t", "--valid-vocab", "10", "--eos-id", "1"]
    ok = subprocess.run([sys.executable, str(script), "make-run-profile", *common, "--out", str(tmp_path / "p.json")],
                        capture_output=True, text=True)
    assert ok.returncode == 0, ok.stderr
    assert json.loads((tmp_path / "p.json").read_text())["schema"] == sc.EVAL_RUN_PROFILE_SCHEMA
    for cmd, extra in (("make-run-profile", ["--checkpoint", str(script)]), ("make-profile", [])):
        bad = subprocess.run([sys.executable, str(script), cmd, *common, *extra, "--out", str(tmp_path / "q.json")],
                             capture_output=True, text=True)
        assert bad.returncode != 0 and "--checkpoint is required by make-profile" in bad.stderr


def test_a_run_profile_is_not_an_eval_profile_and_the_other_way_round(tmp_path):
    rp = tmp_path / "run.json"
    rp.write_text(json.dumps(sc.make_run_profile(RUN_ID, "t", 10, 1)), encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="is not an eval-profile/1 profile"):
        sc.load_eval_profile(rp, rp)
    ep = tmp_path / "ep.json"
    ep.write_text(json.dumps(sc.make_eval_profile(rp, RUN_ID, "t", 10, 1)), encoding="utf-8")
    with pytest.raises(sc.ShardContractError, match="is not an eval-run-profile/1 profile"):
        sc.load_run_profile(ep, {"run_id": RUN_ID})
