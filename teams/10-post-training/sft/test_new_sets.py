"""Adapters added 15 Dec 2026 for the post-training pick: OpenCodeInstruct, OpenThoughts-114k, Toucan (and the sets after them in this file).

Each adapter is tested on rows shaped like the first rows of the real pinned file, then through convert.convert_row (render.py must accept the
messages) and the train spans (only assistant turns are targets; tool results and the tools turn never are). The run on the first 400 real rows with the
real dictionary is in KE2_SFT_ADAPTERS_15Dec.md.
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TEAM = HERE.parent
sys.path.insert(0, str(TEAM / "chat-format"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_newsets", HERE / "convert.py")
render = convert.render


def through_render(messages):
    """The converter's own path: render the transcript, find the train spans. Returns (text, spans)."""
    effort, text, spans = convert.convert_row(messages, lambda s: len(s) // 4)
    assert render.parse(text)["messages"], "render and parse disagree"
    return text, spans


def trained_text(text, spans):
    return [text[a:b] for a, b in spans]


# ------------------------------------------------------------------------------ OpenCodeInstruct
J5 = json.dumps({"requirement_conformance": {"score": 5, "justification": "x"}, "logical_correctness": {"score": 5, "justification": "x"}, "edge_case_consideration": {"score": 5, "justification": "x"}})
J4 = json.dumps({"requirement_conformance": {"score": 5, "justification": "x"}, "logical_correctness": {"score": 4, "justification": "x"}, "edge_case_consideration": {"score": 5, "justification": "x"}})
PASS10 = json.dumps(["pass"] * 10)


def oci(**kw):
    row = {"id": "4d61a897c0f86467f5c504a62a5f7282", "input": "Write max_non_overlapping_tasks(tasks).", "output": "```python\ndef max_non_overlapping_tasks(tasks):\n    return 0\n```",
           "domain": "generic", "generation_algorithm": "self-instruct", "llm_judgement": J5, "unit_tests": "[]", "tests_execution_status": PASS10, "average_test_score": 1.0}
    row.update(kw)
    return row


@pytest.mark.parametrize("row,keep", [(oci(), True), (oci(tests_execution_status=json.dumps(["pass"] * 9 + ["fail"])), False), (oci(llm_judgement=J4), False),
                                      (oci(llm_judgement="not json"), False), (oci(tests_execution_status="[]"), False), (oci(llm_judgement="{}"), False),
                                      (oci(tests_execution_status=None), False)])
def test_opencodeinstruct_keeps_only_rows_that_pass_every_test_and_score_5_on_every_criterion(row, keep):
    assert convert.opencodeinstruct_keep(row) is keep


def test_opencodeinstruct_row_is_one_user_and_one_trained_assistant_turn():
    msgs = convert.opencodeinstruct(oci())
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    text, spans = through_render(msgs)
    assert len(spans) == 1 and trained_text(text, spans)[0].startswith("```python") and trained_text(text, spans)[0].endswith("<|im_end|>")
    for bad in (oci(input=" "), oci(output="")):
        with pytest.raises(convert.Skip):
            convert.opencodeinstruct(bad)


# ------------------------------------------------------------------------------ OpenThoughts-114k
def ot(thought="Let me think.\n\nOkay.", solution="The answer is 42."):
    return {"system": "Your role as an assistant involves thoroughly exploring questions...",
            "conversations": [{"from": "user", "value": "What is 6*7?"},
                              {"from": "assistant", "value": f"<|begin_of_thought|>\n\n{thought}\n\n<|end_of_thought|>\n\n<|begin_of_solution|>\n\n{solution}\n\n<|end_of_solution|>"}]}


def test_openthoughts_splits_thought_and_solution_and_drops_the_r1_system_prompt():
    msgs = convert.openthoughts_114k(ot())
    assert msgs == [{"role": "user", "content": "What is 6*7?"}, {"role": "assistant", "think": "Let me think.\n\nOkay.", "content": "The answer is 42."}]
    text, spans = through_render(msgs)
    assert "Your role as an assistant" not in text and "<|begin_of_thought|>" not in text
    assert "<|think|>" in trained_text(text, spans)[0] and trained_text(text, spans)[0].rstrip().endswith("The answer is 42.<|im_end|>")


@pytest.mark.parametrize("bad", [
    {"conversations": [{"from": "user", "value": "q"}]},
    {"conversations": [{"from": "user", "value": "q"}, {"from": "assistant", "value": "no blocks"}]},
    {"conversations": [{"from": "user", "value": "q"}, {"from": "assistant", "value": "<|begin_of_thought|>t<|end_of_thought|>"}]},
    {"conversations": [{"from": "assistant", "value": "a"}, {"from": "user", "value": "q"}]},
    ot(solution="  "), ot(thought="a <|begin_of_thought|> b")])
def test_openthoughts_refuses_rows_without_one_thought_and_one_solution_block(bad):
    with pytest.raises(convert.Skip):
        convert.openthoughts_114k(bad)


# ------------------------------------------------------------------------------ Toucan
TOOLS = [{"type": "function", "function": {"name": "get_price", "description": "Latest price", "parameters": {"type": "object", "properties": {"instrument": {"type": "string"}}}}}]


def toucan_row(messages=None):
    msgs = messages if messages is not None else [
        {"role": "system", "content": "# Tools\n\nYou may call one or more functions...\n<tools>\n{}\n</tools>"},
        {"role": "user", "content": "Price of BTC?"},
        {"role": "assistant", "content": "", "reasoning_content": "Call get_price."},
        {"role": "assistant", "content": "", "function_call": {"name": "get_price", "arguments": "{\n  \"instrument\": \"BTC-USDT\"\n}", "call_id": "call_697a8e2017f64fb6b6f07774c5301961"}},
        {"role": "function", "content": "{\"lastPrice\": \"117701.9\"}", "name": "get_price"},
        {"role": "assistant", "content": "", "reasoning_content": "Report it."},
        {"role": "assistant", "content": "BTC is 117,701.9 USDT."}]
    return {"uuid": "2061cc04-6150-5535-9378-fbe5fad3c3e7", "subset_name": "single-turn-original", "messages": json.dumps(msgs), "available_tools": json.dumps(TOOLS)}


def test_toucan_rebuilds_steps_tool_ids_and_the_tools_turn():
    msgs = convert.toucan(toucan_row())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[0]["content"].startswith("Tools:\n[") and "Hermes" not in msgs[0]["content"] and "<tools>" not in msgs[0]["content"]
    step, result, final = msgs[2], msgs[3], msgs[4]
    assert step["think"] == "Call get_price." and step["tool_calls"][0]["id"] == "call_697a8e2017f64fb6b6f07774c5301961" and step["content"] == ""
    assert result["tool_call_id"] == step["tool_calls"][0]["id"] and result["content"] == "{\"lastPrice\": \"117701.9\"}"
    assert final == {"role": "assistant", "think": "Report it.", "content": "BTC is 117,701.9 USDT."}


def test_toucan_through_render_trains_assistant_turns_only():
    msgs = convert.toucan(toucan_row())
    text, spans = through_render(msgs)
    bodies = trained_text(text, spans)
    assert len(bodies) == 2 and "<|tool_call|>" in bodies[0] and bodies[1].rstrip().endswith("BTC is 117,701.9 USDT.<|im_end|>")
    assert all("lastPrice" not in b for b in bodies), "the tool result must not be a training target"
    assert "Tools:\n[" in text.split("<|im_start|>user")[0]


def test_toucan_two_calls_in_one_step_are_answered_in_order():
    base = toucan_row()
    raw = json.loads(base["messages"])
    call2 = {"role": "assistant", "content": "", "function_call": {"name": "get_price", "arguments": "{}", "call_id": "call_second"}}
    raw = raw[:4] + [call2] + [{"role": "function", "content": "A", "name": "get_price"}, {"role": "function", "content": "B", "name": "get_price"}] + raw[5:]
    msgs = convert.toucan({**base, "messages": json.dumps(raw)})
    calls = msgs[2]["tool_calls"]
    assert [c["id"] for c in calls] == ["call_697a8e2017f64fb6b6f07774c5301961", "call_second"]
    assert [(m["tool_call_id"], m["content"]) for m in msgs if m["role"] == "tool"] == [(calls[0]["id"], "A"), (calls[1]["id"], "B")]
    through_render(msgs)


def raw_of(**drop):
    return json.loads(toucan_row()["messages"])


@pytest.mark.parametrize("mutate", [
    lambda r: r[:5],                                                               # ends with a tool result
    lambda r: r[:4],                                                               # ends with the call, no result
    lambda r: r[:2] + [r[4]] + r[5:],                                              # result without a call
    lambda r: [{"role": "user", "content": "q"}] + r[2:],                          # no system turn first
    lambda r: r[:3] + [{"role": "assistant", "content": "", "function_call": {"name": "x", "arguments": "{}"}}] + r[4:],   # call without call_id
    lambda r: r + [{"role": "alien", "content": "x"}],                             # unknown role
    lambda r: r[:-1] + [{"role": "assistant", "content": ""}]])                    # empty final answer
def test_toucan_refuses_broken_trajectories(mutate):
    row = toucan_row(mutate(raw_of()))
    with pytest.raises(convert.Skip):
        convert.toucan(row)


def test_toucan_refuses_rows_whose_messages_are_not_json():
    for bad in ({**toucan_row(), "messages": "not json"}, {**toucan_row(), "available_tools": "nope"}, {"uuid": "x"}):
        with pytest.raises(convert.Skip):
            convert.toucan(bad)


# ------------------------------------------------------------------------------ registry rows
@pytest.mark.parametrize("set_id", ["sft-code-opencodeinstruct", "sft-reasoning-openthoughts-114k", "sft-agentic-toucan"])
def test_the_set_has_an_adapter_row_and_a_licence_row(set_id):
    adapter, id_field, source, select, note = convert.ADAPTERS[set_id]
    assert callable(adapter) and source[0] == "file" and note
    row = convert.licence_row(set_id)
    convert.check_allowed(row)


# ------------------------------------------------------------------------------ SWE-Hero (shape of the first row of data/train-00000-of-00014.parquet)
def hero(**kw):
    traj = [{"role": "system", "content": "You are OpenHands agent, a helpful AI assistant.", "tool_calls": None},
            {"role": "user", "content": "<uploaded_files>\n/workspace/pandas__1.0\n</uploaded_files>\nFix the issue.", "tool_calls": None},
            {"role": "assistant", "content": "I'll start by reading.", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "think", "arguments": "{\"thought\": \"Let me analyze.\"}"}}]},
            {"role": "tool", "content": "Your thought has been logged.", "tool_calls": None},
            {"role": "assistant", "content": "Done.", "tool_calls": None}]
    row = {"instance_id": "pandas-dev__pandas-dbf8aaf4", "repo": "pandas-dev/pandas", "license": "BSD-3-Clause", "trajectory_id": "56b10de8-32a3-4ff7-ae0a-9a95aac4f12f",
           "trajectory": traj, "model_patch": "diff --git a/x b/x\n", "dataset": "R2E-Gym/R2E-Gym-Subset"}
    row.update(kw)
    return row


@pytest.mark.parametrize("lic,ok", [("MIT", True), ("Apache-2.0", True), ("BSD-2-Clause", True), ("BSD-3-Clause", True), ("GPL-3.0", False), ("", False), (None, False)])
def test_swe_hero_keeps_only_the_licences_the_card_allows(lic, ok):
    assert convert.swe_hero_license_ok(hero(license=lic)) is ok


def test_swe_hero_row_renders_with_assistant_turns_trained_and_tool_results_not():
    msgs = convert.swe_zero(hero())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "think"
    text, spans = through_render(msgs)
    bodies = trained_text(text, spans)
    assert len(bodies) == 2 and all("Your thought has been logged" not in b for b in bodies)
    with pytest.raises(convert.Skip):
        convert.swe_zero(hero(model_patch="  "))


def test_swe_hero_row_is_registered_with_its_licence_filter():
    adapter, id_field, source, select, note = convert.ADAPTERS["sft-code-swe-hero-openhands"]
    assert adapter is convert.swe_zero and select is convert.swe_hero_license_ok and id_field == "trajectory_id"
    convert.check_allowed(convert.licence_row("sft-code-swe-hero-openhands"))
