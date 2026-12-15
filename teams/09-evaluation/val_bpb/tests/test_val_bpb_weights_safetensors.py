"""#2057: val_bpb.py scores the weights-only file of a Team 7 store commit, as harness_lab/strip_ckpt.py writes it.

The trainer writes checkpoint.pt only after the loop, so before this the production model could be scored at the
dictionary vocabulary only at the end of the run. --weights-safetensors takes the strip file and its record
(<file>.json), checks the record as run_lab_ckpt.py --weights does, and loads the tensors strictly. Same stand-in
tokenizer and tiny model as test_val_bpb.py.
"""
import hashlib
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import test_shard_contract_v6 as v6  # noqa: E402
import test_val_bpb as base  # noqa: E402
import val_bpb  # noqa: E402
from test_val_bpb import art, run, write_shards  # noqa: E402,F401


def _model(art, seed=1):
    """A tiny model with other weights than --random-init's (seed 0), so a score that loads nothing would differ."""
    import torch

    t5 = val_bpb.Team5(base.REPO)
    __import__("importlib").import_module("week2.kas_v2")
    torch.manual_seed(seed)
    return t5.LanguageModel(base.TINY, art.bytes, art.lengths)


def _strip(tmp_path, model, **record):
    """The file and the record strip_ckpt.py writes for one commit (schema strip_v1)."""
    from safetensors.torch import save_file

    path = tmp_path / "step_00000040.safetensors"
    save_file({k: v.detach().clone().contiguous() for k, v in model.state_dict().items()}, str(path))
    rec = {"schema": "strip_v1", "path": "step_00000040", "step": 40, "model_revision": "d" * 64,
           "weights_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "dtype": "float32", "converted": 0,
           "verify": "fingerprints"}
    rec.update(record)
    path.with_name(path.name + ".json").write_text(json.dumps(rec), encoding="utf-8")
    return path


def _checkpoint(tmp_path, model):
    import torch

    path = tmp_path / "checkpoint.pt"
    torch.save({"model": model.state_dict()}, path)
    return path


def test_a_strip_scores_the_same_bits_as_the_checkpoint_of_the_same_weights(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art)
    model = _model(art)
    ckpt, strip = _checkpoint(tmp_path, model), _strip(tmp_path, model)
    shards = ("--shards", str(tmp_path / "shards"), "--allow-flat-shards")
    a = run(tmp_path, art, monkeypatch, *shards, weights=("--checkpoint", str(ckpt)))
    b = run(tmp_path, art, monkeypatch, *shards, weights=("--weights-safetensors", str(strip)))
    rand = run(tmp_path, art, monkeypatch, *shards)
    assert b["result"]["all"]["bpb_pooled"] == a["result"]["all"]["bpb_pooled"]
    for x, y in zip(a["result"]["packs"], b["result"]["packs"]):
        assert (x["pack"], x["scored_tokens"], x["nll_nats"]) == (y["pack"], y["scored_tokens"], y["nll_nats"])
    assert rand["result"]["all"]["bpb_pooled"] != b["result"]["all"]["bpb_pooled"]  # the strip's weights were really loaded
    wa, wb = a["header"]["weights"], b["header"]["weights"]
    assert wb["weights_sha256"] == wa["weights_sha256"]  # Team 5's model hash: the same weights either way
    assert (wb["step"], wb["model_revision"], wb["random_init"]) == (40, "d" * 64, False)
    assert wb["weights_file_sha256"] == hashlib.sha256(strip.read_bytes()).hexdigest()
    assert wb["weights_safetensors"] == strip.name  # outside the repo: the name only


def test_weights_sha256_is_checked_against_the_loaded_strip(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art)
    strip = _strip(tmp_path, _model(art))
    shards = ("--shards", str(tmp_path / "shards"), "--allow-flat-shards")
    good = run(tmp_path, art, monkeypatch, *shards, weights=("--weights-safetensors", str(strip)))["header"]["weights"]
    ok = run(tmp_path, art, monkeypatch, *shards, "--weights-sha256", good["weights_sha256"],
             weights=("--weights-safetensors", str(strip)))["header"]["weights"]
    assert ok["weights_sha256_checked"] is True
    with pytest.raises(SystemExit, match="differs from --weights-sha256"):
        run(tmp_path, art, monkeypatch, *shards, "--weights-sha256", "0" * 64, weights=("--weights-safetensors", str(strip)))


@pytest.mark.parametrize("change, message", [
    ("no record", "not found: strip_ckpt.py writes it last"),
    ({"schema": "other_v1"}, "expected strip_v1"),
    ({"verify": "none"}, "not checked against the commit"),
    ({"converted": 3, "dtype": "bfloat16"}, "converted to bfloat16"),
    ({"weights_sha256": "e" * 64}, "its record says"),
])
def test_a_strip_the_record_does_not_vouch_for_is_refused_before_scoring(tmp_path, art, monkeypatch, change, message):
    write_shards(tmp_path / "shards", art)
    strip = _strip(tmp_path, _model(art), **({} if change == "no record" else change))
    if change == "no record":
        strip.with_name(strip.name + ".json").unlink()
    with pytest.raises(SystemExit, match=message):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"), "--allow-flat-shards",
            weights=("--weights-safetensors", str(strip)))
    assert not list(tmp_path.glob("out*/val_bpb.json"))


def test_a_changed_file_is_refused(tmp_path, art, monkeypatch):
    write_shards(tmp_path / "shards", art)
    strip = _strip(tmp_path, _model(art))
    strip.write_bytes(strip.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="its record says"):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path / "shards"), "--allow-flat-shards",
            weights=("--weights-safetensors", str(strip)))


def test_the_eval_profile_is_pinned_on_the_strip_file(tmp_path, art, monkeypatch):
    root, pin = v6._native(tmp_path, art)
    monkeypatch.setattr(art, "eos_id", v6.EOS, raising=False)
    strip = _strip(tmp_path, _model(art))
    native = ("--shards", str(root), "--manifest-list", str(pin), "--dictionary-sha256", v6.DICT, "--encoder-sha256", v6.ENC)
    ep = v6._profile_file(tmp_path, art, strip)
    out = run(tmp_path, art, monkeypatch, *native, "--eval-profile", str(ep), weights=("--weights-safetensors", str(strip)))
    assert json.dumps(out).count("eval-profile:run-a") >= 1
    other = v6._profile_file(tmp_path, art, v6._ckpt(tmp_path, art), name="other_profile.json")  # pinned on another file
    with pytest.raises(SystemExit, match="names checkpoint"):
        run(tmp_path, art, monkeypatch, *native, "--eval-profile", str(other), weights=("--weights-safetensors", str(strip)))


def test_a_strip_and_a_checkpoint_together_are_refused(tmp_path, art, monkeypatch, capsys):
    strip = _strip(tmp_path, _model(art))
    with pytest.raises(SystemExit):
        run(tmp_path, art, monkeypatch, "--shards", str(tmp_path), "--allow-flat-shards",
            weights=("--weights-safetensors", str(strip), "--checkpoint", str(strip)))
    assert "not allowed with argument" in capsys.readouterr().err
