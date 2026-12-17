"""jobs/g5_config.py: the one G5 config_v1.yaml -> base.yaml mapping used by the dryrun1 prof and nsys jobs.

  * the signed config_v1.yaml still gives exactly the overrides both jobs used before the move (same model timed)
  * prof and nsys call the same function, so they cannot drift apart again
  * a non-null G5 setting with no mapping, an unknown loss.train_on or a different tokenizer stops the job
  * a tokenizer.vocab_size other than the perfkit tokenizer's 131,072 stops the job (#2040's 1,287,967 included)
  * the dry run 1 jobs read a pinned copy of the signed config, checked by sha256, not Team 5's live file
  * null values keep base.yaml defaults; a plain perfkit config gives no overrides
"""
from __future__ import annotations

import hashlib
import importlib.util
import shutil
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
JOBS = ROOT / "jobs"

sys.path.insert(0, str(JOBS))
import g5_config  # noqa: E402

SIGNED_COPY = ROOT / "configs" / "dryrun1_config_v1.yaml"

# What run_dryrun1_prof.py and run_dryrun1_nsys.py each produced from the signed config_v1.yaml before this change.
SIGNED_CONFIG_V1_OVERRIDES = [
    "model.ffn=moe",
    "run.seed=1234",
    "run.grad_clip=1.0",
    "optim.name=muon",
    "optim.lr=0.001",
    "optim.muon_lr=0.006",
    "model.embedding=ke2",
    "model.ke_max_pos=32",
    "model.attn_impl=eager",
    "model.moe.num_experts=16",
    "model.moe.num_shared=1",
    "model.moe.top_k=2",
    "model.moe.bias_gamma=0.001",   # G5 #748, loss-free balancing (TSAI, 23 Nov)
    "model.mtp=false",
    "model.moe.dispatch=sorted",
]


def _job(name: str):
    spec = importlib.util.spec_from_file_location(f"g5cfg_{name}", JOBS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _settings(tmp_path, *rows: str) -> Path:
    cfg = tmp_path / "config_v1.yaml"
    cfg.write_text("settings:\n" + "".join(f"  - {r}\n" for r in rows))
    return cfg


def test_signed_config_v1_maps_unchanged():
    """The pinned copy of the signed config gives the same model as before; the vocabulary is base.yaml's own."""
    overrides, applied = g5_config.load_g5_overrides(SIGNED_COPY)
    assert overrides == SIGNED_CONFIG_V1_OVERRIDES
    assert applied["tokenizer.name"] == g5_config.TOKENIZER_NAME
    assert applied["tokenizer.vocab_size"] == g5_config.TOKENIZER_VOCAB_SIZE


def test_signed_copy_is_pinned_by_sha256():
    assert g5_config.SIGNED_CONFIG_V1 == SIGNED_COPY
    assert hashlib.sha256(SIGNED_COPY.read_bytes()).hexdigest() == g5_config.SIGNED_CONFIG_V1_SHA256


def test_signed_copy_with_crlf_line_endings_still_loads(tmp_path, monkeypatch):
    """A Windows checkout (core.autocrlf) must not turn the pinned copy into a refused one."""
    crlf = tmp_path / "dryrun1_config_v1.yaml"
    crlf.write_bytes(SIGNED_COPY.read_bytes().replace(b"\n", b"\r\n"))
    monkeypatch.setattr(g5_config, "SIGNED_CONFIG_V1", crlf)
    assert g5_config.load_g5_overrides(crlf)[0] == SIGNED_CONFIG_V1_OVERRIDES


def test_edited_signed_copy_stops_the_job(tmp_path, monkeypatch):
    edited = tmp_path / "dryrun1_config_v1.yaml"
    shutil.copy(SIGNED_COPY, edited)
    edited.write_text(edited.read_text().replace("value: 1234", "value: 7", 1))
    monkeypatch.setattr(g5_config, "SIGNED_CONFIG_V1", edited)
    with pytest.raises(ValueError, match=r"sha256"):
        g5_config.load_g5_overrides(edited)


def test_dryrun1_jobs_default_to_the_signed_copy():
    for name in ("run_dryrun1_prof", "run_dryrun1_nsys"):
        assert Path(_job(name).DEFAULT_G5_CONFIG) == g5_config.SIGNED_CONFIG_V1, name


def test_prof_and_nsys_share_one_mapping():
    prof, nsys = _job("run_dryrun1_prof"), _job("run_dryrun1_nsys")
    assert prof.load_g5_overrides is g5_config.load_g5_overrides
    assert nsys.load_g5_overrides is g5_config.load_g5_overrides
    assert not hasattr(prof, "G5_TO_BASE_KEY") and not hasattr(nsys, "G5_TO_BASE_KEY")


def test_unmapped_key_stops_the_job(tmp_path):
    cfg = _settings(tmp_path, "{key: moe.top_k, value: 2}", "{key: attention.n_kv_head, value: 2}",
                    "{key: model.activation, value: swiglu}")
    with pytest.raises(ValueError, match=r"attention\.n_kv_head=2.*model\.activation=swiglu"):
        g5_config.load_g5_overrides(cfg)


def test_unknown_train_on_stops_the_job(tmp_path):
    with pytest.raises(ValueError, match=r"loss\.train_on=both"):
        g5_config.load_g5_overrides(_settings(tmp_path, "{key: loss.train_on, value: both}"))


@pytest.mark.parametrize("mode, expected", [("ntp", "model.mtp=false"), ("MTP", "model.mtp=true")])
def test_train_on_maps(tmp_path, mode, expected):
    overrides, _ = g5_config.load_g5_overrides(_settings(tmp_path, f"{{key: loss.train_on, value: {mode}}}"))
    assert overrides == [expected]


def test_router_on_muon_true_needs_no_override(tmp_path):
    """perfkit's Muon already includes the router (G5 #736 default), so true maps to nothing."""
    overrides, applied = g5_config.load_g5_overrides(_settings(tmp_path, "{key: optim.router_on_muon, value: true}"))
    assert overrides == [] and applied == {"optim.router_on_muon": True}


def test_router_on_adamw_stops_the_job(tmp_path):
    with pytest.raises(ValueError, match=r"optim\.router_on_muon=False"):
        g5_config.load_g5_overrides(_settings(tmp_path, "{key: optim.router_on_muon, value: false}"))


def test_bias_gamma_maps(tmp_path):
    """G5 #748's loss-free balancing step size reaches perfkit's SparseMoE (same update rule)."""
    overrides, _ = g5_config.load_g5_overrides(_settings(tmp_path, "{key: moe.bias_gamma, value: 0.001}"))
    assert "model.moe.bias_gamma=0.001" in overrides


def test_other_tokenizer_stops_the_job(tmp_path):
    with pytest.raises(ValueError, match=r"tokenizer\.name=OtherTok"):
        g5_config.load_g5_overrides(_settings(tmp_path, "{key: tokenizer.name, value: OtherTok}"))


@pytest.mark.parametrize("vocab", [1287967, 1288064, 65536, True])
def test_other_vocab_size_stops_the_job(tmp_path, vocab):
    """#2040 sets 1,287,967 (the final dictionary's rows); perfkit's loader holds only 131,072 ids, so the job
    stops here, naming the setting, instead of in dataio/loader.py."""
    with pytest.raises(ValueError, match=rf"tokenizer\.vocab_size={vocab}.*131072"):
        g5_config.load_g5_overrides(_settings(tmp_path, f"{{key: tokenizer.vocab_size, value: {vocab}}}"))


def test_pinned_vocab_size_passes_with_no_override(tmp_path):
    """131,072 is base.yaml's model.vocab_size already, so nothing is passed on."""
    overrides, applied = g5_config.load_g5_overrides(_settings(tmp_path, "{key: tokenizer.vocab_size, value: 131072}"))
    assert overrides == [] and applied == {"tokenizer.vocab_size": 131072}


def test_pinned_tokenizer_passes_with_no_override(tmp_path):
    overrides, applied = g5_config.load_g5_overrides(
        _settings(tmp_path, f"{{key: tokenizer.name, value: {g5_config.TOKENIZER_NAME}}}"))
    assert overrides == [] and applied == {"tokenizer.name": g5_config.TOKENIZER_NAME}


def test_null_values_keep_base_defaults(tmp_path):
    overrides, applied = g5_config.load_g5_overrides(
        _settings(tmp_path, "{key: model.n_layer, value: null}", "{key: some.future_key, value: null}",
                  "{key: run.seed, value: 7}"))
    assert overrides == ["run.seed=7"] and applied == {"run.seed": 7}


def test_plain_perfkit_config_gives_no_overrides(tmp_path):
    cfg = tmp_path / "arm.yaml"
    cfg.write_text("model:\n  n_layer: 2\nrun:\n  seed: 1\n")
    assert g5_config.load_g5_overrides(cfg) == ([], {})


def test_tokenizer_name_is_the_one_dataio_pins():
    """One source of truth: the check accepts exactly the tokenizer dataio/tokenizer.py loads, and bench.py records it.
    A re-pin (p1536) then changes the loader, this check and the run record together."""
    from dataio import tokenizer
    assert g5_config.TOKENIZER_NAME == tokenizer.NAME
    assert g5_config.TOKENIZER_SHA256 == tokenizer.SHA256
    assert g5_config.TOKENIZER_VOCAB_SIZE == tokenizer.VOCAB_SIZE
    bench_src = (ROOT / "perfkit" / "bench.py").read_text()
    assert '"name": TOKENIZER_NAME' in bench_src and f'"{tokenizer.NAME}"' not in bench_src

