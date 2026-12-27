"""Native receipts must keep training rows and their prompts out of evaluation."""
import json

import pytest

import sft_slice_v1 as sl
from test_sft_job_native import g10, stub_codec, write_pack


def prepare(directory, **splits):
    """Render and seal (prompt, answer) pairs. Only the id and split depend on role."""
    codec = stub_codec()
    files = {}
    for role, pairs in splits.items():
        rows = []
        for i, (prompt, answer) in enumerate(pairs):
            messages = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
            effort, text, spans = g10.finish_row(messages, [codec.count(s) for s in g10.prepare_row(messages)])
            row = g10._native().build_record(f"{role}/{i}", "test", codec, text, spans, messages, effort)
            rows.append(dict(row, split=role))
        files[role] = directory / f"{role}.jsonl"
        write_pack(files[role], rows)
    return files, codec.expectation(), 512, directory / "slice.json"


A, B = ("add one", "two"), ("add two", "three")


@pytest.mark.parametrize("train, evaluation", [
    pytest.param([A], [A], id="relabeled-id-and-split"),
    pytest.param([A, B], [B, A], id="reordered"),
    pytest.param([(f"q{i}", "a") for i in range(20)], [(f"q{i}", "a") for i in range(39, 18, -1)], id="one-shared-row"),
])
def test_exact_overlap_is_refused(tmp_path, train, evaluation):
    args = prepare(tmp_path, train=train, eval=evaluation)
    with pytest.raises(ValueError, match="exact row overlap"):
        sl.write_native_receipt(*args)
    assert not args[-1].exists()


def test_same_file_is_refused(tmp_path):
    files, pins, limit, out = prepare(tmp_path, train=[A])
    files["eval"] = files["train"]
    with pytest.raises(ValueError, match="basename|same file"):
        sl.write_native_receipt(files, pins, limit, out)


def test_different_answer_to_held_out_prompt_is_refused(tmp_path):
    args = prepare(tmp_path, eval=[(A[0], "another answer")], train=[B, A])
    with pytest.raises(ValueError, match="prompt overlap"):
        sl.write_native_receipt(*args)
    assert not args[-1].exists()


def test_every_permitted_non_train_role_is_checked(tmp_path, monkeypatch):
    # The current consumer permits train and eval only. Exercise an expanded role list.
    monkeypatch.setattr(sl, "ROLES", (*sl.ROLES, "dev", "heldout"))
    args = prepare(tmp_path, eval=[B], train=[A], dev=[B], heldout=[(A[0], "different")])
    with pytest.raises(ValueError, match="prompt overlap"):
        sl.write_native_receipt(*args)


def test_exact_key_includes_mask_and_empty_prefix_has_no_prompt_key():
    ids = [7, 8, 9]
    exact, prompt = sl._overlap_keys(ids, bytes([1, 1, 1]))
    assert prompt is None
    assert exact != sl._overlap_keys(ids, bytes([1, 0, 1]))[0]


def test_disjoint_roles_allow_internal_duplicates_and_record_counts(tmp_path):
    args = prepare(tmp_path, train=[A, A, (A[0], "other")], eval=[B, B])
    rec = sl.write_native_receipt(*args)
    assert rec == json.loads(args[-1].read_text(encoding="utf-8"))
    assert rec["cross_role_overlap_check"] == "v1"
    assert rec["cross_role_checked_rows"] == {"train": 3, "eval": 2}
    assert rec["cross_role_intersections"] == {"exact": 0, "prompt": 0}
