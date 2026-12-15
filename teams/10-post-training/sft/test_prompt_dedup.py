"""Tests for prompt_dedup.py. Synthetic prompts only (generated words)."""

import gzip
import importlib.util
import json
import random
import sys
import unicodedata
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import prompt_dedup as pd  # noqa: E402

_spec = importlib.util.spec_from_file_location("g10_render_pd_test", HERE.parent / "chat-format" / "render.py")
render = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(render)


def words(seed: int, n: int = 30) -> str:
    rng = random.Random(seed)
    return " ".join("".join(rng.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(rng.randint(3, 8))) for _ in range(n))


def row(set_id: str, n: int, prompt: str, answer: str = "ok", system: str | None = None) -> dict:
    messages = ([{"role": "system", "content": system}] if system else []) + [
        {"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    return {"id": f"{set_id}/{n}", "set": set_id, "effort": "4k", "text": render.render(messages, "4k")}


def write(path: Path, rows: list[dict], gz: bool = False) -> Path:
    data = "".join(json.dumps(r) + "\n" for r in rows)
    if gz:
        with gzip.open(path, "wt", encoding="utf-8") as h:
            h.write(data)
    else:
        path.write_text(data, encoding="utf-8")
    return path


def ids(out: Path, name: str) -> list[str]:
    return (out / f"{name}.prompt_dup_ids.txt").read_text(encoding="utf-8").split()


def test_markers_are_the_renderers():
    assert pd.IM_START_USER == render.T["im_start"] + "user\n"
    assert pd.IM_END == render.T["im_end"]


@pytest.mark.parametrize("messages", [
    [{"role": "user", "content": "plain"}, {"role": "assistant", "content": "a"}],
    [{"role": "system", "content": "be brief"}, {"role": "user", "content": "line one\n\nline two  x"}, {"role": "assistant", "content": "a"}],
    [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"}, {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}],
    [{"role": "user", "content": "क्षेत्र‍फल"}, {"role": "assistant", "content": "ठीक"}],
])
def test_fast_prompt_equals_the_parsed_first_user_turn(messages):
    text = render.render(messages, "4k")
    parsed = render.parse(text)["messages"]
    want = next(m["content"] for m in parsed if m["role"] == "user")
    assert pd.first_user_prompt(text) == want


def test_no_user_turn_has_no_prompt():
    text = render.render([{"role": "system", "content": "s"}, {"role": "assistant", "content": "a"}], "4k")
    assert pd.first_user_prompt(text) is None
    assert pd.first_user_prompt("not a transcript") is None
    assert pd.first_user_prompt(None) is None
    assert pd.first_user_prompt("<|im_start|>user\nunfinished") is None


def test_key_is_the_family_rule_not_more():
    base = words(1)
    assert pd.prompt_key(base) == pd.prompt_key("  " + base.replace(" ", "  ", 3) + "\n")
    assert pd.prompt_key("é") == pd.prompt_key(unicodedata.normalize("NFC", "é"))
    assert pd.prompt_key(base) != pd.prompt_key(base.upper())            # no case folding
    assert pd.prompt_key("क्ष‍त्र") != pd.prompt_key("क्षत्र")      # a joiner is part of the prompt
    assert pd.prompt_key("ﬁne") != pd.prompt_key("fine")                  # no NFKC


def test_first_set_owns_the_prompt_and_later_sets_lose_the_copy(tmp_path):
    shared, only_a, only_b = words(1), words(2), words(3)
    a = write(tmp_path / "a.jsonl", [row("a", 0, shared), row("a", 1, only_a)])
    b = write(tmp_path / "b.jsonl", [row("b", 0, only_b), row("b", 1, shared), row("b", 2, only_b + " again")])
    report = pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert ids(tmp_path / "out", "a") == []
    assert ids(tmp_path / "out", "b") == ["b/1"]
    assert report["totals"]["rows_dropped"] == 1 and report["totals"]["rows_kept"] == 4
    assert report["shared_prompt_pairs"] == [{"owner": "a", "other": "b", "shared_prompts": 1}]


def test_order_decides_the_owner(tmp_path):
    shared = words(4)
    a = write(tmp_path / "a.jsonl", [row("a", 0, shared)])
    b = write(tmp_path / "b.jsonl", [row("b", 0, shared)])
    pd.run([("a", a), ("b", b)], tmp_path / "ab")
    pd.run([("b", b), ("a", a)], tmp_path / "ba")
    assert (ids(tmp_path / "ab", "a"), ids(tmp_path / "ab", "b")) == ([], ["b/0"])
    assert (ids(tmp_path / "ba", "a"), ids(tmp_path / "ba", "b")) == (["a/0"], [])


def test_whitespace_and_nfc_variants_match_but_a_joiner_does_not(tmp_path):
    base = "सुरक्षित " + words(5)
    a = write(tmp_path / "a.jsonl", [row("a", 0, base), row("a", 1, "क्ष‍त्र " + words(6))])
    b = write(tmp_path / "b.jsonl", [
        row("b", 0, "  " + base.replace(" ", "   ") + "\n"),          # same prompt, other whitespace
        row("b", 1, "क्षत्र " + words(6)),                              # joiner removed: another prompt
    ])
    pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert ids(tmp_path / "out", "b") == ["b/0"]


def test_repeats_inside_the_owning_set_are_kept_and_counted(tmp_path):
    shared = words(7)
    a = write(tmp_path / "a.jsonl", [row("a", 0, shared, "first answer"), row("a", 1, shared, "second answer"), row("a", 2, words(8))])
    b = write(tmp_path / "b.jsonl", [row("b", 0, shared), row("b", 1, shared, "other")])
    report = pd.run([("a", a), ("b", b)], tmp_path / "out")
    sa, sb = report["sets"]
    assert ids(tmp_path / "out", "a") == [] and sa["rows_in_set_repeats"] == 1 and sa["rows_dropped"] == 0
    assert ids(tmp_path / "out", "b") == ["b/0", "b/1"] and sb["prompts_owned_elsewhere"] == 1


def test_a_row_that_is_not_checked_is_counted_and_kept(tmp_path):
    no_user = {"id": "a/0", "set": "a", "effort": "4k",
               "text": render.render([{"role": "system", "content": "s"}, {"role": "assistant", "content": "x"}], "4k")}
    garbage = {"id": "b/0", "set": "b", "text": "not a transcript"}
    a = write(tmp_path / "a.jsonl", [no_user, no_user | {"id": "a/1"}])
    b = write(tmp_path / "b.jsonl", [garbage, garbage | {"id": "b/1"}])
    report = pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert report["totals"]["rows_not_checked"] == 4 and report["totals"]["rows_dropped"] == 0
    assert report["totals"]["rows_not_checked_by_reason"] == {"no_user_turn": 4, "multi_user_turn": 0, "tool_list": 0}


def test_the_system_text_is_not_the_prompt(tmp_path):
    prompt = words(9)
    a = write(tmp_path / "a.jsonl", [row("a", 0, prompt, system="system one")])
    b = write(tmp_path / "b.jsonl", [row("b", 0, prompt, system="a different system text"), row("b", 1, words(10), system="system one")])
    pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert ids(tmp_path / "out", "b") == ["b/0"]


def test_folder_gz_and_tmp_parts(tmp_path):
    shared = words(11)
    part_dir = tmp_path / "b"
    part_dir.mkdir()
    write(part_dir / "u000.part0001.jsonl.gz", [row("b", 0, words(12))], gz=True)
    write(part_dir / "u000.part0002.jsonl", [row("b", 1, shared)])
    (part_dir / "u000.part0003.jsonl.tmp").write_text("{not read", encoding="utf-8")
    a = write(tmp_path / "a.jsonl.gz", [row("a", 0, shared)], gz=True)
    pd.run([("a", a), ("b", part_dir)], tmp_path / "out")
    assert ids(tmp_path / "out", "b") == ["b/1"]


def test_report_is_deterministic_and_holds_no_text(tmp_path):
    shared = words(13)
    a = write(tmp_path / "a.jsonl", [row("a", 0, shared, "ANSWER-A")])
    b = write(tmp_path / "b.jsonl", [row("b", 0, shared, "ANSWER-B")])
    pd.run([("a", a), ("b", b)], tmp_path / "o1")
    pd.run([("a", a), ("b", b)], tmp_path / "o2")
    r1 = (tmp_path / "o1" / "prompt_dedup_report.json").read_text()
    assert r1 == (tmp_path / "o2" / "prompt_dedup_report.json").read_text()
    assert shared not in r1 and "ANSWER" not in r1
    rep = json.loads(r1)
    assert rep["sets"][1]["drop_ids_sha256"] and rep["key_bits"] == 64 and rep["expected_accidental_key_collisions"] < 1e-9


def test_cli(tmp_path, capsys):
    shared = words(14)
    a = write(tmp_path / "a.jsonl", [row("a", 0, shared)])
    b = write(tmp_path / "b.jsonl", [row("b", 0, shared)])
    assert pd.main(["run", "--out-dir", str(tmp_path / "o"), "--set", f"a={a}", "--set", f"b={b}"]) == 0
    assert "dropped 1" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        pd.main(["run", "--out-dir", str(tmp_path / "o2"), "--set", "no-path"])


def test_duplicate_set_names_and_a_changed_input_are_refused(tmp_path):
    a = write(tmp_path / "a.jsonl", [row("a", 0, words(15))])
    with pytest.raises(SystemExit):
        pd.run([("a", a), ("a", a)], tmp_path / "o")
    keys, status = pd.scan_set([a])
    mask = status == 0
    write(a, [row("a", 0, words(15)), row("a", 1, words(16))])           # grows after pass 1
    with pytest.raises(SystemExit, match="more rows"):
        pd.write_drop_ids([a], mask & False, tmp_path / "ids.txt")
    write(a, [])
    with pytest.raises(SystemExit, match="fewer rows"):
        pd.write_drop_ids([a], mask, tmp_path / "ids2.txt")


def test_a_line_that_is_not_a_row_object_is_refused(tmp_path):
    bad = tmp_path / "manifest.jsonl"
    bad.write_text('"u000.part0001.jsonl"\n', encoding="utf-8")
    with pytest.raises(SystemExit, match="not a row object"):
        pd.scan_set([bad])


def tool_row(set_id: str, n: int, prompt: str, tools: str) -> dict:
    """A row the way convert.py writes a tool row: the tool list is a `Tools:` block in the system turn."""
    messages = [{"role": "system", "content": f"Tools:\n{tools}"},
                {"role": "user", "content": prompt}, {"role": "assistant", "content": "ok"}]
    return {"id": f"{set_id}/{n}", "set": set_id, "effort": "4k", "text": render.render(messages, "4k")}


def test_the_same_user_turn_with_another_tool_list_is_not_dropped(tmp_path):
    question = words(20)
    a = write(tmp_path / "a.jsonl", [row("a", 0, question), tool_row("a", 1, question, '[{"name": "f1"}]')])
    b = write(tmp_path / "b.jsonl", [tool_row("b", 0, question, '[{"name": "other"}]'), tool_row("b", 1, question, '[{"name": "f1"}]'),
                                     row("b", 2, question)])
    report = pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert ids(tmp_path / "out", "b") == ["b/2"]          # only the plain single-turn copy is a duplicate
    assert report["totals"]["rows_not_checked_by_reason"]["tool_list"] == 3


def test_a_multi_turn_row_is_not_dropped_for_sharing_its_first_user_turn(tmp_path):
    a = write(tmp_path / "a.jsonl", [row("a", 0, "Hi")])
    multi = [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "x"},
             {"role": "user", "content": "prove it"}, {"role": "assistant", "content": "y"}]
    b = write(tmp_path / "b.jsonl", [{"id": "b/0", "set": "b", "effort": "4k", "text": render.render(multi, "4k")}])
    report = pd.run([("a", a), ("b", b)], tmp_path / "out")
    assert ids(tmp_path / "out", "b") == [] and report["sets"][1]["rows_not_checked_by_reason"]["multi_user_turn"] == 1


def test_checked_prompt_reasons_and_what_is_not_a_tool_list():
    plain = render.render([{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}], "4k")
    assert pd.checked_prompt(plain) == ("q", None)
    mid_line = render.render([{"role": "system", "content": "Use Tools:\nsparingly"}, {"role": "user", "content": "q"},
                              {"role": "assistant", "content": "a"}], "4k")
    assert pd.checked_prompt(mid_line) == ("q", None)                   # "Tools:" inside a line is text, not a tool list
    assert pd.checked_prompt(tool_row("a", 0, "q", "[]")["text"]) == (None, "tool_list")
    user_text_has_tools = render.render([{"role": "user", "content": "Tools:\n[]"}, {"role": "assistant", "content": "a"}], "4k")
    assert pd.checked_prompt(user_text_has_tools) == ("Tools:\n[]", None)   # only the system turn is looked at
    # a `Tools:` line before the user turn counts even when the text does not open with the system marker
    shifted = "preamble\n<|im_start|>system\nrules\nTools:\n[]<|im_end|>\n" + plain[plain.index("<|im_start|>user"):]
    assert pd.checked_prompt(shifted) == (None, "tool_list")
    assert pd.checked_prompt("Tools:\n[]\n" + plain[plain.index("<|im_start|>user"):]) == (None, "tool_list")
    assert pd.checked_prompt("not a transcript") == (None, "no_user_turn")
    assert pd.checked_prompt(None) == (None, "no_user_turn")
    multi = render.render([{"role": "user", "content": "a"}, {"role": "assistant", "content": "x"},
                           {"role": "user", "content": "b"}, {"role": "assistant", "content": "y"}], "4k")
    assert pd.checked_prompt(multi) == (None, "multi_user_turn")


def test_the_checked_rule_agrees_with_the_parsed_messages():
    cases = [
        [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        [{"role": "system", "content": "Tools:\n[1]"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
        [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}, {"role": "assistant", "content": "a"},
         {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}],
    ]
    for messages in cases:
        parsed = render.parse(render.render(messages, "4k"))["messages"]
        users = [m for m in parsed if m["role"] == "user"]
        system = next((m["content"] for m in parsed if m["role"] == "system"), "")
        expect_tool = ("\n" + system).find("\nTools:\n") >= 0
        prompt, reason = pd.checked_prompt(render.render(messages, "4k"))
        if len(users) != 1:
            assert reason == "multi_user_turn"
        elif expect_tool:
            assert reason == "tool_list"
        else:
            assert (prompt, reason) == (users[0]["content"], None)


def test_an_unfinished_part_given_as_a_file_is_refused(tmp_path):
    part = tmp_path / "u000.part0001.jsonl.tmp"
    write(part, [row("a", 0, words(30))])
    with pytest.raises(SystemExit, match="unfinished"):
        pd.input_files(part)


def test_keys_mode_reads_key_files_and_refuses_anything_else(tmp_path):
    a = tmp_path / "a.prompt_keys.jsonl"
    b = tmp_path / "b.prompt_keys.jsonl"
    k = f"{pd.prompt_key('q one'):016x}"
    a.write_text(json.dumps({"id": "a/0", "key": k}) + "\n" + json.dumps({"id": "a/1", "skip": "tool_list"}) + "\n", encoding="utf-8")
    b.write_text(json.dumps({"id": "b/0", "key": k}) + "\n" + json.dumps({"id": "b/1", "skip": "multi_user_turn"}) + "\n", encoding="utf-8")
    rep = pd.run([("a", a), ("b", b)], tmp_path / "out", from_keys=True)
    assert rep["totals"]["rows_dropped"] == 1 and (tmp_path / "out" / "b.prompt_dup_ids.txt").read_text() == "b/0\n"
    assert rep["totals"]["rows_not_checked_by_reason"] == {"no_user_turn": 0, "multi_user_turn": 1, "tool_list": 1}
    rows = tmp_path / "rows.jsonl"
    rows.write_text(json.dumps({"id": "r/0", "text": "plain"}) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="neither a key nor a known skip reason"):
        pd.run([("r", rows)], tmp_path / "o2", from_keys=True)
    bad = tmp_path / "bad.prompt_keys.jsonl"
    for line, why in ((json.dumps({"id": "x", "key": "zz"}), "not hexadecimal"), (json.dumps({"id": "x", "key": "1" + "0" * 16}), "does not fit")):
        bad.write_text(line + "\n", encoding="utf-8")
        with pytest.raises(SystemExit, match=why):
            pd.run([("bad", bad)], tmp_path / "o3", from_keys=True)
