"""`sft_g5.py` and #2055: an id whose bytes repeat a lower id's is trained as that first id.

TSAI's ruling of 17 Dec: each of the final dictionary's 85,488 repeated ids counts as its first id. Team 5's KAS head gives a repeated
id no logit (#2285), and the native encoder writes the higher of the two ids (Team 1's audit, "Duplicate rows"), so an SFT target can be
a repeated id, and a target the head cannot score gives an infinite loss. `sft_g5.run` therefore writes the rows' ids as their first ids
after both routes have loaded them. Here:

- the helper writes the first id, touches nothing else in a row, and stops on a chat marker that is itself a repeated id;
- a table in which an id below the base rows maps to another id is refused whole (every special id, chat marker, FIM id and reserved id is a base row);
- a model whose head has no such rule (p1536, a dense head) trains exactly as before, and its resume key does not change;
- a run on rows with repeated ids saves the model a run on the hand-mapped rows saves, and not the model it saves without the rule;
- the rule is part of the resume key, and the report says what was changed;
- `run()` hands the nine chat marker ids to the helper, so a marker that is a repeated id stops the run;
- with the logit -inf at every repeated id (what Team 5's KAS head gives), a correct reload reads a zero gap and a changed weight still fails: `-inf - -inf` is nan, which failed the reload;
- on the native route, with a `duplicate_rows.tsv` read by Team 5's own reader, no repeated id reaches the loss, as an input or as a target.

The head here is the stand-in's dense one with Team 5's `first_ids` attached, so what is tested is the rows' path into the loss, not the
KAS head's `-inf` (Team 5's tests cover it). Mechanics only.

    python -m pytest capstone/test_sft_g5_repeated_ids.py -q
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
np = pytest.importorskip("numpy")
pytest.importorskip("safetensors")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sft_g5  # noqa: E402
import team5_adapter as ta  # noqa: E402
import test_sft_g5_native as nat  # noqa: E402
from test_sft_g5_native import native_standin  # noqa: E402,F401  (fixture)
from test_sft_g5_resume import VOCAB, _run, deterministic, standin  # noqa: E402,F401  (fixtures)

# every id from 200 on repeats an id 100 below it, so the stand-in's random rows (ids 0..255) contain many repeated ids
FIRST = np.arange(VOCAB, dtype=np.int64)
FIRST[200:] -= 100


def _with_rule(monkeypatch, first=FIRST):
    """The stand-in adapter, with Team 5's `head.first_ids` attached to the model it builds."""
    build = ta.build

    def build_with_rule(config, device="cpu"):
        result = build(config, device)
        bundle = result.require_bundle()
        bundle.model.head.first_ids = torch.as_tensor(first)
        return result

    monkeypatch.setattr(ta, "build", build_with_rule)


def _mapped_copy(d: Path, name: str) -> Path:
    """The fixture's rows with every repeated id written as its first id, in a new folder."""
    out = d / name
    out.mkdir()
    for split in ("train", "eval"):
        rows = [json.loads(line) for line in (d / f"{split}.jsonl").read_text().splitlines()]
        for r in rows:
            r["input_ids"] = [int(FIRST[i]) for i in r["input_ids"]]
        (out / f"{split}.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return out


def _saved(d: Path, out: str) -> str:
    return hashlib.sha256((d / out / "model.safetensors").read_bytes()).hexdigest()


def _row(ids, mask=None):
    return {"id": "r", "input_ids": list(ids), "loss_mask": mask or [0] * (len(ids) - 1) + [1]}


def test_the_helper_writes_the_first_id_and_touches_nothing_else():
    rows = [_row([1, 250, 3, 201]), _row([4, 5, 6])]
    keep = rows[1]["input_ids"]
    got = sft_g5.map_repeated_ids(rows, FIRST)
    assert rows[0]["input_ids"] == [1, 150, 3, 101]
    assert rows[0]["loss_mask"] == [0, 0, 0, 1] and rows[0]["id"] == "r"
    assert rows[1]["input_ids"] is keep                       # a row with no repeated id is not rewritten
    assert got == {"rows_changed": 1, "ids_changed": 2, "repeated_ids_in_table": int((FIRST != np.arange(VOCAB)).sum())}


def test_the_helper_is_idempotent_and_leaves_first_ids_alone():
    rows = [_row([150, 101, 7, 250])]
    sft_g5.map_repeated_ids(rows, FIRST)
    once = list(rows[0]["input_ids"])
    again = sft_g5.map_repeated_ids(rows, FIRST)
    assert rows[0]["input_ids"] == once == [150, 101, 7, 150]
    assert again["rows_changed"] == 0 and again["ids_changed"] == 0


def test_an_id_outside_the_table_stops_the_run_with_the_row_named():
    with pytest.raises(SystemExit, match="row bad"):
        sft_g5.map_repeated_ids([{"id": "bad", "input_ids": [1, VOCAB], "loss_mask": [0, 1]}], FIRST)
    with pytest.raises(SystemExit, match="row neg"):
        sft_g5.map_repeated_ids([{"id": "neg", "input_ids": [-1, 3], "loss_mask": [0, 1]}], FIRST)


def test_a_chat_marker_that_is_a_repeated_id_stops_the_run_and_one_that_is_not_does_not():
    rows = [_row([1, 2, 3])]
    sft_g5.map_repeated_ids(rows, FIRST, [5, 7, None])        # unique ids, and a marker the tokenizer does not know
    with pytest.raises(SystemExit, match=r"chat marker id\(s\) \[250\]"):
        sft_g5.map_repeated_ids(rows, FIRST, [5, 250])
    assert rows[0]["input_ids"] == [1, 2, 3]                  # refused before any row was written


def test_a_head_without_the_rule_gives_none_and_a_head_with_it_gives_numpy():
    plain = torch.nn.Module()
    plain.head = torch.nn.Linear(4, VOCAB)
    assert sft_g5.head_first_ids(plain) is None               # a dense head: nothing to map
    plain.head.register_buffer("first_ids", None)
    assert sft_g5.head_first_ids(plain) is None               # Team 5's head on a table with no repeated row (p1536)
    plain.head.first_ids = torch.as_tensor(FIRST)
    got = sft_g5.head_first_ids(plain)
    assert isinstance(got, np.ndarray) and got.dtype == np.int64 and np.array_equal(got, FIRST)


def test_rows_with_repeated_ids_train_as_the_hand_mapped_rows_and_not_as_the_unmapped_ones(standin, monkeypatch):
    mapped = _mapped_copy(standin, "mapped")
    plain = _run(standin, "plain", "full")                    # control: no rule, the repeated ids are trained as they are
    assert "repeated_ids" not in plain
    _with_rule(monkeypatch)
    ruled = _run(standin, "ruled", "full")                    # the rule, on the unmapped rows
    by_hand = _run(mapped, "by_hand", "full")                 # the rule's result written out, no rule
    assert ruled["repeated_ids"]["rows_changed"] > 0 and ruled["repeated_ids"]["ids_changed"] > 0
    assert [r["loss"] for r in ruled["log"]] == [r["loss"] for r in by_hand["log"]]
    assert ruled["after"]["eval_loss"] == by_hand["after"]["eval_loss"]
    assert _saved(standin, "ruled") == _saved(mapped, "by_hand")                       # the same saved model, byte for byte
    assert [r["loss"] for r in ruled["log"]] != [r["loss"] for r in plain["log"]]     # the control differs, so the test can fail
    assert _saved(standin, "plain") != _saved(mapped, "by_hand")


def test_the_rule_is_part_of_the_resume_key(standin, monkeypatch):
    args = sft_g5.parse_args(["--adapter-config", str(standin / "adapter.yaml"), "--train", str(standin / "train.jsonl"),
                              "--eval", str(standin / "eval.jsonl"), "--method", "full", "--out", str(standin / "k")])
    model = torch.nn.Module()
    model.head = torch.nn.Linear(2, 2)
    spec = {"vocab_size": VOCAB}
    without = sft_g5.resume_key(args, spec, model)
    assert "first_ids_sha256" not in without                  # a head with no rule keeps the key it always had
    model.head.first_ids = torch.as_tensor(FIRST)
    with_rule = sft_g5.resume_key(args, spec, model)
    other = FIRST.copy()
    other[150] = 3
    model.head.first_ids = torch.as_tensor(other)
    assert with_rule != without and json.loads(with_rule)["first_ids_sha256"] != json.loads(sft_g5.resume_key(args, spec, model))["first_ids_sha256"]


def _write_duplicate_rows(path: Path, pairs: dict) -> Path:
    path.write_text("id\tfirst_id_with_same_bytes\n" + "".join(f"{a}\t{b}\n" for a, b in pairs.items()), encoding="ascii")
    return path


def test_the_mapping_is_the_one_a_duplicate_rows_tsv_lists_read_by_team_5s_reader(tmp_path):
    from week2.repeated_ids import read_first_ids

    listed = {200: 100, 201: 101, 250: 150, 251: 100}      # id -> the first id with the same bytes, as #1510's export writes them
    first = read_first_ids(_write_duplicate_rows(tmp_path / "duplicate_rows.tsv", listed), VOCAB)
    rows = [_row([1, 200, 201, 5, 250, 251, 100]), _row([7, 8])]
    got = sft_g5.map_repeated_ids(rows, first, [5, 7])
    assert rows[0]["input_ids"] == [1, 100, 101, 5, 150, 100, 100] and rows[1]["input_ids"] == [7, 8]
    assert got["ids_changed"] == 4 and got["repeated_ids_in_table"] == len(listed)
    model = torch.nn.Module()
    model.head = torch.nn.Linear(2, 2)
    model.head.first_ids = torch.as_tensor(first)           # what Team 5's head holds for this table
    assert np.array_equal(sft_g5.head_first_ids(model), first)
    with pytest.raises(SystemExit, match=r"chat marker id\(s\) \[200\]"):
        sft_g5.map_repeated_ids([_row([1, 2])], first, [200])   # a marker the file lists as repeated is refused


def _rule_for(rows):
    """A first-id table in which the three most used ordinary ids of `rows` repeat three unused ids' bytes (written as the unused id),
    read through Team 5's reader from a duplicate_rows.tsv."""
    used = {i for r in rows for i in r["input_ids"]}
    ordinary = sorted(used - set(nat.MK.values()))[:3]
    spare = [i for i in range(nat.VALID) if i not in used and i not in set(nat.MK.values())][:3]
    return dict(zip(ordinary, spare)), set(ordinary), set(spare)


def _attach(monkeypatch, tmp_path, listed: dict):
    """The native stand-in adapter, with the head's `first_ids` read from a duplicate_rows.tsv of `listed`."""
    from week2.repeated_ids import read_first_ids

    first = read_first_ids(_write_duplicate_rows(tmp_path / "duplicate_rows.tsv", listed), nat.VOCAB)
    build = ta.build

    def build_with_rule(config, device="cpu"):
        result = build(config, device)
        result.require_bundle().model.head.first_ids = torch.as_tensor(first)
        return result

    monkeypatch.setattr(ta, "build", build_with_rule)


def _spy(monkeypatch):
    """Every id that reaches `bench.collate` as an input or as a target (the loss's two sides)."""
    seen, real = set(), sft_g5.bench.collate

    def collate(group, pad):
        b = real(group, pad)
        seen.update(b.input_ids.flatten().tolist())
        seen.update(x for x in b.labels.flatten().tolist() if x >= 0)
        return b

    monkeypatch.setattr(sft_g5.bench, "collate", collate)
    return seen


def test_on_the_native_route_no_repeated_id_reaches_the_loss_and_without_the_rule_they_do(native_standin, monkeypatch, tmp_path):
    d, codec = native_standin
    nat.write(d / "eval.jsonl", _eval_records(codec, 3))
    listed, repeated, replacing = _rule_for(nat.records(codec, 8, "train") + _eval_records(codec, 3))
    assert repeated and replacing
    seen = _spy(monkeypatch)
    control = nat._run(d, "control", "full", steps=3)                    # no rule: the repeated ids are trained
    assert "repeated_ids" not in control and repeated <= seen and not replacing & seen
    seen.clear()
    _attach(monkeypatch, tmp_path, listed)
    ruled = nat._run(d, "ruled", "full", steps=3)
    assert not repeated & seen                                           # none reaches the loss, as an input or as a target
    assert replacing <= seen                                             # the ids that replace them do
    assert ruled["repeated_ids"]["rows_changed"] > 0 and ruled["repeated_ids"]["repeated_ids_in_table"] == len(listed)


def _eval_records(codec, n):
    """Evaluation records whose source content differs from every training record's."""
    out = []
    for i in range(n):
        msgs = [{"role": "user", "content": f"evaluation question {i}"}, {"role": "assistant", "content": f"evaluation answer {i}"}]
        effort, text, spans = nat.g10.finish_row(msgs, [codec.count(x) for x in nat.g10.prepare_row(msgs)])
        rec = nat.g10._native().build_record(f"eval/{i}", "t", codec, text, spans, msgs, effort)
        rec["split"] = "eval"
        out.append(rec)
    return out


def test_an_id_below_the_base_rows_that_maps_stops_the_run_before_any_row_is_written():
    first = np.arange(300, dtype=np.int64)
    first[250] = 100                                          # a repeated row above the base rows: fine
    rows = [_row([1, 250, 3])]
    sft_g5.map_repeated_ids(rows, first, [5], protected_below=200)
    assert rows[0]["input_ids"] == [1, 100, 3]
    first[150] = 100                                          # a base row that maps (a FIM id, a reserved id, ...): not this dictionary's table
    first[7] = 2
    first[199] = 4                                            # the last base row counts too
    rows = [_row([1, 250, 3])]
    with pytest.raises(SystemExit, match=r"3 id\(s\) below 200.*the first are \[7, 150, 199\]"):
        sft_g5.map_repeated_ids(rows, first, [5], protected_below=200)
    assert rows[0]["input_ids"] == [1, 250, 3]                # nothing was rewritten


def test_the_base_rows_rule_applies_only_to_a_table_with_rows_above_the_base():
    rows = [_row([1, 250, 3])]
    got = sft_g5.map_repeated_ids(rows, FIRST, [5], protected_below=len(FIRST))      # as large as the base: no row above it
    assert rows[0]["input_ids"] == [1, 150, 3] and got["ids_changed"] == 1
    sft_g5.map_repeated_ids([_row([1, 2])], FIRST, [5], protected_below=1_000_000)  # smaller than the base (p1536, a stand-in)
    sft_g5.map_repeated_ids([_row([1, 2])], FIRST, [5])                              # and the default is no base rows at all


def test_the_final_dictionarys_base_rows_are_the_ones_team_1_names():
    assert sft_g5.FINAL_DICTIONARY_BASE_ROWS == 131_072


def test_run_protects_the_base_rows_of_the_table_the_head_holds(standin, monkeypatch):
    low = FIRST.copy()
    low[50] = 10                                              # an id below the base rows (here 100) maps
    monkeypatch.setattr(sft_g5, "FINAL_DICTIONARY_BASE_ROWS", 100)
    _with_rule(monkeypatch, low)
    with pytest.raises(SystemExit, match=r"1 id\(s\) below 100"):
        _run(standin, "refused", "full")
    assert not (standin / "refused" / "model.safetensors").exists()                  # refused before any training
    _with_rule(monkeypatch, FIRST)                            # the same base rows, a table that maps only above them
    assert _run(standin, "allowed", "full")["repeated_ids"]["rows_changed"] > 0


def test_run_hands_the_chat_marker_ids_to_the_helper_so_a_repeated_marker_stops_the_run(standin, monkeypatch):
    first = FIRST.copy()
    first[7] = 3                                              # the stand-in tokenizer answers 7 for every marker: a marker that repeats id 3's bytes
    _with_rule(monkeypatch, first)
    with pytest.raises(SystemExit, match=r"chat marker id\(s\) \[7, 7, 7, 7, 7, 7, 7, 7, 7\] repeat the bytes of a lower id"):
        _run(standin, "marker", "full")
    assert not (standin / "marker" / "model.safetensors").exists()


def test_max_gap_treats_equal_infinities_as_no_gap_and_keeps_every_real_gap():
    inf = float("inf")
    a = torch.tensor([1.0, -inf, inf, 3.0])
    assert sft_g5._max_gap(a, a.clone()) == 0.0
    assert sft_g5._max_gap(a, torch.tensor([1.5, -inf, inf, 3.0])) == 0.5
    assert sft_g5._max_gap(torch.tensor([1.0, -inf]), torch.tensor([1.0, 2.0])) == inf
    assert torch.isnan(torch.tensor(sft_g5._max_gap(torch.tensor([float("nan")]), torch.tensor([1.0]))))
    assert sft_g5._max_gap(torch.tensor([[1.0, 2.0]]), torch.tensor([[1.25, 2.0]])) == 0.25


def _minus_inf_at_repeated_ids(monkeypatch):
    """The dense head gives a repeated id the logit -inf, as Team 5's `KASHead.class_bias()` does (#2285). A hook on every module with the vocabulary as
    its output width covers the run's model and the fresh one the reload check builds. The real head's own `-inf` is covered by Team 5's tests."""
    mask = torch.as_tensor(FIRST != np.arange(VOCAB))

    def hook(module, args, out):
        if isinstance(module, torch.nn.Linear) and module.out_features == VOCAB:
            return out.masked_fill(mask, float("-inf"))

    handle = torch.nn.modules.module.register_module_forward_hook(hook)
    return handle


def test_a_correct_reload_on_a_head_with_minus_inf_at_repeated_ids_reads_a_zero_gap_and_passes(standin, monkeypatch):
    _with_rule(monkeypatch)
    handle = _minus_inf_at_repeated_ids(monkeypatch)
    try:
        report = _run(standin, "inf", "full")
    finally:
        handle.remove()
    assert report["repeated_ids"]["repeated_ids_in_table"] == 56
    parity = report["reload_parity"]
    assert parity["logits_max_abs_diff"] == 0.0 and parity["pass"] is True


def test_a_reload_that_changed_a_weight_still_fails_on_a_head_with_minus_inf_at_repeated_ids(standin, monkeypatch):
    _with_rule(monkeypatch)
    handle = _minus_inf_at_repeated_ids(monkeypatch)
    real = sft_g5.save_state

    def save_changed(lm, path, meta):
        with torch.no_grad():
            next(p for p in lm.parameters() if p.dtype.is_floating_point and p.numel() > 8).view(-1)[0] += 0.5   # the saved file is not the model
        sha = real(lm, path, meta)
        with torch.no_grad():
            next(p for p in lm.parameters() if p.dtype.is_floating_point and p.numel() > 8).view(-1)[0] -= 0.5
        return sha

    monkeypatch.setattr(sft_g5, "save_state", save_changed)
    try:
        parity = _run(standin, "changed", "full")["reload_parity"]
    finally:
        handle.remove()
    assert parity["pass"] is False and parity["logits_max_abs_diff"] > 0.0
