"""TOOL-04: SWE and terminal records carry an environment identity (image digest, repo commit, task id) and an explicit flag that tells a
recorded transcript from a runnable backend. Missing or malformed values fail closed; the flag has no default."""
import importlib.util
import json
import pathlib
import sys

import pytest

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
spec = importlib.util.spec_from_file_location("convert_env_test", HERE / "convert.py")
convert = importlib.util.module_from_spec(spec)
sys.modules["convert_env_test"] = convert
spec.loader.exec_module(convert)
import env_identity as ei  # noqa: E402

DIGEST = "sha256:" + "ab" * 32
COMMIT = "da2b658e6185b5ae69abcefe755077336024a5e6"
SWE_ROW = {"trajectory_id": "z1", "instance_id": "pallets__click-1934", "base_commit": COMMIT,
           "image_name": f"docker.io/swerebench/sweb.eval.x86_64.pallets_1776_click-1934@{DIGEST}",
           "model_patch": "diff --git a/x b/x",
           "trajectory": [{"role": "user", "content": "fix it"}, {"role": "assistant", "content": "ok"}]}
SET_SWE = "sft-code-swe-zero-openhands"
SET_TERM = "sft-code-nemotron-terminal"


def conv(set_id, rows, allow=None):
    """allow: the caller's explicit allowance for rows skipped on purpose (tests of the skip itself state it)."""
    return convert.convert(set_id, rows, None, None, allow_identity_skips=allow)


# ---------------------------------------------------------------- the record carries the identity

def test_a_swe_record_carries_image_digest_commit_task_id_and_the_transcript_flag():
    lines, manifest = conv(SET_SWE, [SWE_ROW])
    assert manifest["rows"] == 1
    env = json.loads(lines[0])["environment"]
    assert env == {"image_digest": DIGEST, "repo_commit": COMMIT, "task_id": "pallets__click-1934", "backend_kind": "recorded_transcript"}


def test_the_manifest_declares_which_sets_must_carry_an_identity():
    assert convert.ENV_SET_KINDS[SET_SWE] == "recorded_transcript"
    assert convert.ENV_SET_KINDS["sft-code-swe-rebench-openhands"] == "recorded_transcript"
    assert convert.ENV_SET_KINDS[SET_TERM] == "recorded_transcript"


@pytest.mark.parametrize("drop,reason", [("instance_id", "task_id"), ("base_commit", "repo_commit"), ("image_name", "image_digest")])
def test_a_row_missing_one_identity_field_is_skipped_with_a_counted_reason(drop, reason):
    row = {k: v for k, v in SWE_ROW.items() if k != drop}
    lines, manifest = conv(SET_SWE, [row, SWE_ROW], allow=1)
    assert len(lines) == 1 and manifest["rows_in"] == 2
    assert list(manifest["skipped"].values()) == [1]
    (key,) = manifest["skipped"]
    assert key.startswith("environment identity:") and reason in key


@pytest.mark.parametrize("field,bad", [
    ("base_commit", "da2b658"), ("base_commit", "main"), ("base_commit", COMMIT.upper()), ("base_commit", COMMIT + "0"),
    ("instance_id", ""), ("instance_id", "a b"), ("instance_id", "x\ny"), ("instance_id", 5),
    ("image_name", "python:3.9-slim"), ("image_name", "python:latest"), ("image_name", "x@sha256:abc"), ("image_name", "x@sha256:" + "AB" * 32),
    ("image_name", ""),
])
def test_a_malformed_identity_value_fails_closed(field, bad):
    row = dict(SWE_ROW, **{field: bad})
    lines, manifest = conv(SET_SWE, [row], allow=1)
    assert lines == [] and sum(manifest["skipped"].values()) == 1
    assert next(iter(manifest["skipped"])).startswith("environment identity:")


def test_terminal_rows_need_the_same_identity():
    term = {"conversations": [{"role": "user", "content": "ls?"}, {"role": "assistant", "content": "<think>\nList.\n</think>\nls -la"}]}
    lines, manifest = conv(SET_TERM, [term], allow=1)
    assert lines == [] and next(iter(manifest["skipped"])).startswith("environment identity:")
    ok = dict(term, instance_id="term-001", base_commit=COMMIT, image_name=f"img@{DIGEST}")
    lines, manifest = conv(SET_TERM, [ok])
    assert json.loads(lines[0])["environment"]["task_id"] == "term-001"


def test_sets_that_are_not_environment_data_get_no_environment_field():
    lines, _ = conv("sft-oasst2", [{"id": "t", "lang": "en", "messages": [{"role": "user", "text": "Hi"}, {"role": "assistant", "text": "Hello"}]}])
    assert "environment" not in json.loads(lines[0])


# ---------------------------------------------------------------- the module itself

def test_the_backend_flag_has_no_default_and_only_two_values():
    assert set(ei.KINDS) == {"recorded_transcript", "runnable_backend"}
    with pytest.raises(TypeError):
        ei.make(DIGEST, COMMIT, "t1")                                   # no kind: refused, no default
    for bad in ("", "recorded", "RUNNABLE_BACKEND", None, True, "runnable"):
        with pytest.raises(ei.EnvIdentityError):
            ei.make(DIGEST, COMMIT, "t1", bad)


def test_validate_is_closed_over_keys_and_types():
    good = ei.make(DIGEST, COMMIT, "t1", "runnable_backend")
    assert ei.validate(dict(good)) == good
    for mutate in ({"extra": 1}, {"task_id": None}, {"image_digest": "sha256:xyz"}, {"repo_commit": 12}, {"backend_kind": "x"}):
        with pytest.raises(ei.EnvIdentityError):
            ei.validate({**good, **mutate})
    for key in good:
        with pytest.raises(ei.EnvIdentityError):
            ei.validate({k: v for k, v in good.items() if k != key})
    with pytest.raises(ei.EnvIdentityError):
        ei.validate("not a dict")


def test_a_runnable_backend_identity_comes_from_a_real_swe_env_folder():
    folder = HERE.parent / "swe-envs" / "pallets__click-1934"
    env = ei.from_swe_env_dir(folder)
    assert env["backend_kind"] == "runnable_backend" and env["task_id"] == "pallets__click-1934"
    assert env["repo_commit"] == json.loads((folder / "env.json").read_text())["base_commit"]
    assert env["image_digest"] == "sha256:2d97f6910b16bd338d3060f261f53f144965f755599aab1acda1e13cf1731b1b"


def test_a_swe_env_folder_without_a_pinned_digest_is_refused(tmp_path):
    (tmp_path / "env.json").write_text(json.dumps({"instance_id": "a__b-1", "base_commit": COMMIT}))
    (tmp_path / "Dockerfile").write_text("FROM python:3.9-slim\n")
    with pytest.raises(ei.EnvIdentityError, match="digest"):
        ei.from_swe_env_dir(tmp_path)


# ---------------------------------------------------------------- the identity gate: a real run cannot silently lose its rows

def rows_with_bad(n_total, n_bad):
    bad = {k: v for k, v in SWE_ROW.items() if k != "instance_id"}
    return [bad] * n_bad + [SWE_ROW] * (n_total - n_bad)


def test_zero_converted_rows_is_an_error_not_a_counted_skip():
    with pytest.raises(convert.IdentityGateError, match="no row"):
        convert.convert(SET_SWE, [dict(SWE_ROW, model_patch="")] * 10, None, None)     # every row skipped for another reason
    with pytest.raises(convert.IdentityGateError, match="5%"):
        convert.convert(SET_SWE, rows_with_bad(10, 10), None, None)                    # every row lacks the identity


def test_six_percent_identity_skips_is_an_error():
    with pytest.raises(convert.IdentityGateError, match="5%"):
        convert.convert(SET_SWE, rows_with_bad(100, 6), None, None)


def test_four_percent_identity_skips_pass_and_stay_counted():
    lines, manifest = convert.convert(SET_SWE, rows_with_bad(100, 4), None, None)
    assert manifest["rows"] == 96 and sum(v for k, v in manifest["skipped"].items() if k.startswith("environment identity:")) == 4


def test_exactly_five_percent_passes_and_the_gate_only_counts_the_identity_reason():
    other = dict(SWE_ROW, model_patch="")                              # skipped for another reason: does not count against the gate
    rows = rows_with_bad(100, 5) + [other] * 20
    lines, manifest = convert.convert(SET_SWE, rows, None, None)
    assert manifest["rows"] == 95


def test_an_explicit_allowance_lets_a_known_bad_source_through():
    lines, manifest = convert.convert(SET_SWE, rows_with_bad(100, 40), None, None, allow_identity_skips=40)
    assert manifest["rows"] == 60
    with pytest.raises(convert.IdentityGateError):
        convert.convert(SET_SWE, rows_with_bad(100, 41), None, None, allow_identity_skips=40)   # one over the stated allowance
    lines, manifest = convert.convert(SET_SWE, rows_with_bad(10, 10), None, None, allow_identity_skips=10)
    assert lines == [] and manifest["skipped"]                         # even all rows, when the caller said so explicitly


def test_sets_without_an_identity_requirement_are_not_gated():
    lines, manifest = convert.convert("sft-oasst2", [{"id": "t", "lang": "en", "messages": [{"role": "user", "text": "Hi"}]}], None, None)
    assert lines == [] and manifest["skipped"]                         # converted nothing, no gate error


def test_the_cli_has_the_allowance_flag():
    import re
    assert re.search(r'add_argument\("--allow-identity-skips", type=int', (HERE / "convert.py").read_text())
