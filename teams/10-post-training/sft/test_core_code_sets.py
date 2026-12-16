"""Adapters added 16 Dec 2026 for the core code SFT sets. Rows are shaped like the first rows of the pinned files."""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "chat-format"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


convert = _load("g10_convert_core_code", HERE / "convert.py")
render = convert.render
Skip = convert.Skip


def through(messages):
    effort, text, spans = convert.convert_row(messages, lambda s: len(s) // 4)
    assert render.parse(text)["messages"]
    return text, [text[a:b] for a, b in spans]


def test_every_new_set_has_a_row_an_adapter_and_a_licence_row_id():
    new = ["sft-code-codefeedback", "sft-code-magicoder-oss", "sft-code-self-oss-instruct", "sft-code-swe-fixer", "sft-code-afm-codeagent", "sft-rl-code-rstar-coder",
           "sft-code-open-swe-traces", "sft-code-nemotron-swe-v3", "sft-agentic-swe-smith-trajectories", "sft-code-swe-gym-trajectories", "sft-indic-code-oss-codes-cs",
           "sft-indic-code-oss-codes-coding"]
    for sid in new:
        adapter, idf, source, select, note = convert.ADAPTERS[sid]
        assert callable(adapter) and source[0] == "file" and note, sid


# ---------------------------------------------------------------- plain instruction pairs
@pytest.mark.parametrize("fn,row", [
    (convert.codefeedback, {"query": "Create a nested loop.", "answer": "Here is an example.", "resource": "evolinstruct", "lang": "python"}),
    (convert.magicoder_oss, {"lang": "cpp", "raw_index": 1, "index": 4626, "seed": "int n;", "openai_fingerprint": "fp_x", "problem": "You are given two arrays.", "solution": "```cpp\nint main(){}\n```"}),
    (convert.self_oss_instruct, {"id": 165808, "instruction": "Write get_value.", "response": "To handle the index error.", "prompt": "meta prompt", "seed": "def f(): pass"}),
])
def test_instruction_pairs_are_one_user_and_one_trained_assistant_turn(fn, row):
    msgs = fn(row)
    assert [m["role"] for m in msgs] == ["user", "assistant"]
    assert "meta prompt" not in json.dumps(msgs) and "fp_x" not in json.dumps(msgs) and "int n;" not in msgs[0]["content"]
    text, trained = through(msgs)
    assert len(trained) == 1 and trained[0].rstrip().endswith("<|im_end|>")


@pytest.mark.parametrize("fn,bad", [
    (convert.codefeedback, {"query": " ", "answer": "a"}), (convert.codefeedback, {"query": "q", "answer": ""}),
    (convert.magicoder_oss, {"problem": "p"}), (convert.self_oss_instruct, {"instruction": None, "response": "r"})])
def test_empty_prompt_or_answer_is_skipped(fn, bad):
    with pytest.raises(Skip):
        fn(bad)


# ---------------------------------------------------------------- SWE-Fixer
FIXER = {"repo": "conda/conda", "pull_number": 620, "instance_id": "conda__conda-620", "problem_statement": "Don't bail when a dependency can't be found",
         "patch": "diff --git a/conda/resolve.py b/conda/resolve.py\n--- a/conda/resolve.py\n+++ b/conda/resolve.py\n@@ -1 +1 @@\n-a\n+b\n", "test_patch": "diff --git a/t b/t\n", "hints_text": "hint"}


def test_swe_fixer_builds_issue_to_patch_and_leaves_out_tests_and_hints():
    msgs = convert.swe_fixer(FIXER)
    assert msgs[0]["content"].startswith("Repository: conda/conda") and "Don't bail" in msgs[0]["content"]
    assert msgs[1]["content"].startswith("```diff\ndiff --git a/conda/resolve.py") and msgs[1]["content"].endswith("```")
    assert "hint" not in json.dumps(msgs) and "test_patch" not in json.dumps(msgs) and "diff --git a/t b/t" not in json.dumps(msgs)
    through(msgs)


@pytest.mark.parametrize("change", [{"patch": " "}, {"problem_statement": ""}, {"patch": "```\nx\n```"}])
def test_swe_fixer_refuses_rows_it_cannot_frame(change):
    with pytest.raises(Skip):
        convert.swe_fixer({**FIXER, **change})


# ---------------------------------------------------------------- AFM
def test_afm_pairs_history_then_the_last_turn_and_refuses_odd_history():
    row = {"instruction": "Solve it.", "input": "", "output": "<plan>x</plan>", "history": []}
    assert [m["role"] for m in convert.afm_codeagent(row)] == ["user", "assistant"]
    two = convert.afm_codeagent({**row, "history": [["first q", "first a"]]})
    assert [m["content"] for m in two][:2] == ["first q", "first a"] and len(two) == 4
    assert convert.afm_codeagent({**row, "input": "data"})[0]["content"] == "Solve it.\n\ndata"
    with pytest.raises(Skip):
        convert.afm_codeagent({**row, "history": [{"role": "user"}]})


def test_afm_think_tags_are_written_with_brackets_and_other_tags_stay_and_the_row_renders():
    row = {"instruction": "Use <think>\n[reasoning]\n</think> then <code>.", "input": "", "history": [],
           "output": "<plan>1. step</plan>\n\n<think>\nLet's go.\n</think>\n\n<code>\n```python\nprint(1)\n```\n</code>\n<observation>1</observation>\n<answer>\n```python\nprint(1)\n```\n</answer>"}
    msgs = convert.afm_codeagent(row)
    assert "<think>" not in json.dumps(msgs) and "[think]" in msgs[0]["content"] and "[think]\nLet's go.\n[/think]" in msgs[1]["content"]
    assert "<plan>1. step</plan>" in msgs[1]["content"] and "<answer>" in msgs[1]["content"]
    text, trained = through(msgs)
    assert len(trained) == 1


# ---------------------------------------------------------------- rStar-Coder
RSTAR = {"question_id": "seed_0", "question": "Chef has a die.", "starter_code": "", "response": "Okay, so I need to think.\nMore thought.\n</think>\n\nThe answer:\n```python\nprint(1)\n```",
         "code": "print(1)", "verified": True, "is_passed": True}


def test_rstar_splits_at_the_single_closing_think_tag_and_adds_starter_code():
    msgs = convert.rstar_seed_sft(RSTAR)
    assert msgs[1]["think"].startswith("Okay, so I need") and msgs[1]["content"].startswith("The answer:") and "</think>" not in json.dumps(msgs)
    with_code = convert.rstar_seed_sft({**RSTAR, "starter_code": "def f():\n    pass"})
    assert "Starter code:\n```python\ndef f():" in with_code[0]["content"]
    text, trained = through(msgs)
    assert "<|think|>" in trained[0] or "think" in trained[0]


@pytest.mark.parametrize("change", [{"response": "no tag at all"}, {"response": "a</think>b</think>c"}, {"response": "<think>a</think>b"}, {"response": "thought</think>  "}, {"question": " "}])
def test_rstar_refuses_malformed_responses(change):
    with pytest.raises(Skip):
        convert.rstar_seed_sft({**RSTAR, **change})


def test_rstar_selection_matches_the_post_adapters_rule():
    spec = importlib.util.spec_from_file_location("pa_t", HERE.parent / "adapters" / "post_adapters.py")
    pa = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pa)
    for v in (True, False, None):
        for p in (True, False, None):
            r = {"verified": v, "is_passed": p}
            assert convert.rstar_seed_sft_ok(r) == pa.rstar_seed_sft_positive(r)


# ---------------------------------------------------------------- Nemotron-style agent traces
def swe_row(**kw):
    row = {"instance_id": "x_pr1", "repo": "demisto/demisto-sdk", "license": "MIT", "language": "python", "trajectory_id": "t1", "resolved": 1,
           "tools": [json.dumps({"name": "Bash", "description": "execute shell commands", "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}})],
           "messages": [{"role": "system", "content": "You are an agent.", "tool_calls": None},
                        {"role": "user", "content": "Fix the bug.", "tool_calls": None},
                        {"role": "assistant", "content": "", "reasoning_content": "List files first.", "tool_calls": [{"function": {"name": "Bash", "arguments": "{\"command\": \"ls\"}"}}]},
                        {"role": "tool", "content": "a.py\nb.py", "reasoning_content": None, "tool_calls": None},
                        {"role": "assistant", "content": "Done.", "tool_calls": None}]}
    row.update(kw)
    return row


def test_open_swe_traces_parses_tool_schemas_and_keeps_steps_and_results():
    msgs = convert.open_swe_traces(swe_row())
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "tool", "assistant"]
    assert msgs[0]["content"].startswith("You are an agent.\n\nTools:\n[") and '"name": "Bash"' in msgs[0]["content"]
    assert msgs[2]["think"] == "List files first." and msgs[2]["tool_calls"][0]["function"]["name"] == "Bash"
    text, trained = through(msgs)
    assert len(trained) == 2 and all("a.py" not in t for t in trained)


@pytest.mark.parametrize("row,ok", [(swe_row(), True), (swe_row(resolved=0), False), (swe_row(license="GPL-3.0"), False), (swe_row(license=None), False), (swe_row(resolved=None), False)])
def test_open_swe_traces_keeps_resolved_permissive_rows(row, ok):
    assert convert.open_swe_traces_ok(row) is ok


def test_open_swe_traces_refuses_a_tool_schema_that_is_not_json():
    with pytest.raises(Skip):
        convert.open_swe_traces(swe_row(tools=["{not json"]))


@pytest.mark.parametrize("lic,ok", [("cc-by-4.0", True), ("apache-2.0", True), ("MIT", True), ("bsd-3-clause", True), ("gpl-3.0", False), (None, False)])
def test_nemotron_swe_v3_licence_filter(lic, ok):
    assert convert.nemotron_swe_v3_ok({"license": lic}) is ok


def v3_row(calls=None):
    calls = calls if calls is not None else json.dumps([{"id": "chatcmpl-tool-bafaaed6b78a5370", "type": "function", "function": {"name": "execute_bash", "arguments": "{\"command\": \"ls\"}"}}])
    return {"uuid": "u", "license": "cc-by-4.0", "messages": [{"role": "system", "content": "OpenHands agent"}, {"role": "user", "content": "Fix."},
            {"role": "assistant", "content": None, "reasoning_content": "think", "tool_calls": calls}, {"role": "tool", "content": "ok"}, {"role": "assistant", "content": "Done.", "tool_calls": None}]}


def test_nemotron_swe_v3_reads_tool_calls_written_as_a_json_string():
    adapter = convert.ADAPTERS["sft-code-nemotron-swe-v3"][0]
    assert adapter is convert.nemotron_swe_v3
    msgs = adapter(v3_row())
    assert msgs[2]["tool_calls"][0]["function"]["name"] == "execute_bash" and msgs[2]["tool_calls"][0]["id"] == "chatcmpl-tool-bafaaed6b78a5370"
    text, trained = through(msgs)
    assert len(trained) == 2 and all("ok" != t for t in trained)
    for bad in ("{not json", json.dumps({"a": 1}), json.dumps(["x"])):
        with pytest.raises(Skip):
            adapter(v3_row(bad))


# ---------------------------------------------------------------- SWE-smith, SWE-Gym
def test_swe_smith_reads_the_json_string_and_keeps_resolved_rows_only():
    raw = [{"role": "system", "content": "helper"}, {"role": "user", "content": "PR text"}, {"role": "assistant", "content": "I'll look.\n```bash\nls\n```"},
           {"role": "user", "content": "OBSERVATION: a.py"}, {"role": "assistant", "content": "Done."}]
    row = {"messages": json.dumps(raw), "instance_id": "i", "resolved": True, "model": "m", "traj_id": "t", "patch": "diff"}
    msgs = convert.swe_smith_trajectories(row)
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant"]
    through(msgs)
    assert convert.swe_smith_resolved(row) and not convert.swe_smith_resolved({**row, "resolved": False}) and not convert.swe_smith_resolved({**row, "resolved": None})
    for bad in ({**row, "messages": "nope"}, {**row, "messages": json.dumps(raw[:-1])}, {**row, "messages": "[]"}):
        with pytest.raises(Skip):
            convert.swe_smith_trajectories(bad)


def test_swe_gym_keeps_the_text_tool_calls_and_requires_an_assistant_end():
    raw = [{"content": "You are a helpful assistant.", "role": "system"}, {"content": "Fix mypy.", "role": "user"},
           {"content": "<function=str_replace_editor>\n<parameter=command>view</parameter>\n</function>", "role": "assistant"},
           {"content": "EXECUTION RESULT of [str_replace_editor]:\nfiles", "role": "user"}, {"content": "Done.", "role": "assistant"}]
    msgs = convert.swe_gym_openhands({"messages": raw})
    text, trained = through(msgs)
    assert len(trained) == 2 and all("EXECUTION RESULT" not in t for t in trained)
    with pytest.raises(Skip):
        convert.swe_gym_openhands({"messages": raw[:-1]})


# ---------------------------------------------------------------- Indic conversational
def test_conversational_indic_alternation_is_enforced():
    conv = [{"role": "user", "content": "مرحباً"}, {"role": "assistant", "content": "أهلاً"}, {"role": "user", "content": "شرح"}, {"role": "assistant", "content": "نعم"}]
    msgs = convert.conversations_roles({"conversations": conv, "language": "ar"})
    text, trained = through(msgs)
    assert len(trained) == 2
    for bad in (conv[1:], conv[:3], [conv[0], conv[0]], [conv[0], {"role": "assistant", "content": " "}], conv[:1], []):
        with pytest.raises(Skip):
            convert.conversations_roles({"conversations": bad})


def test_think_inline_chat_moves_the_think_block_and_brackets_user_tags():
    row = {"messages": [{"role": "user", "content": "Solve <think> x"},
                        {"role": "assistant", "content": "<think>\nstep one\n</think>\n\nThe answer is 4."}]}
    out = convert.think_inline_chat(row)
    assert out[0]["content"] == "Solve [think] x"
    assert out[1] == {"role": "assistant", "content": "The answer is 4.", "think": "step one"}


def test_think_inline_chat_keeps_an_answer_without_a_think_block():
    row = {"messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "hello"}]}
    assert convert.think_inline_chat(row)[1] == {"role": "assistant", "content": "hello"}


def test_glaive_reasoning_and_messages_plain():
    assert convert.glaive_reasoning({"prompt": "q", "response": "<think>t</think>a"})[1]["think"] == "t"
    with pytest.raises(convert.Skip):
        convert.glaive_reasoning({"prompt": "q", "response": "no think"})
    ok = [{"role": "system", "content": ""}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "a"}]
    assert [m["role"] for m in convert.messages_plain({"messages": ok})] == ["user", "assistant"]
    with pytest.raises(convert.Skip):
        convert.messages_plain({"messages": ok[1:2]})


def test_toolmind_moves_think_and_keeps_tool_calls():
    row = {"conversations": [{"role": "user", "content": "time in NY?"},
                             {"role": "assistant", "content": "<think>\ncall it\n</think>", "tool_calls": [{"function": {"name": "get_time", "arguments": {"tz": "NY"}}}]},
                             {"role": "tool", "content": "10:00"},
                             {"role": "assistant", "content": "It is 10:00."}],
           "tools": [{"type": "function", "function": {"name": "get_time", "description": "t", "parameters": {"type": "object", "properties": {}}}}]}
    out = convert.toolmind(row)
    assert out[0]["role"] == "system" and "get_time" in out[0]["content"]
    asst = [m for m in out if m["role"] == "assistant"]
    assert asst[0]["think"] == "call it" and asst[0]["tool_calls"][0]["function"]["name"] == "get_time"
    with pytest.raises(convert.Skip):
        convert.toolmind({"conversations": []})


def test_openorca_builds_system_user_assistant_and_skips_empty():
    out = convert.openorca({"system_prompt": "be brief", "question": "q", "response": "a"})
    assert [m["role"] for m in out] == ["system", "user", "assistant"]
    assert [m["role"] for m in convert.openorca({"system_prompt": "", "question": "q", "response": "a"})] == ["user", "assistant"]
    with pytest.raises(convert.Skip):
        convert.openorca({"question": "q", "response": " "})


def test_smolagents_traces_brackets_plain_tool_tags():
    row = {"messages": [{"role": "user", "content": "go"},
                        {"role": "assistant", "content": "<tool_call>\n{\"name\": \"f\"}\n</tool_call>"},
                        {"role": "user", "content": "<tool_response>ok</tool_response>"},
                        {"role": "assistant", "content": "done"}]}
    out = convert.smolagents_traces(row)
    assert out[1]["content"].startswith("[tool_call]") and "[/tool_call]" in out[1]["content"] and out[2]["content"] == "[tool_response]ok[/tool_response]"


def test_swe_zero_12m_keeps_submitted_runs_whatever_the_case():
    assert convert.swe_zero_12m_ok({"exit_status": "Submitted"}) and convert.swe_zero_12m_ok({"exit_status": "submitted"})
    assert not convert.swe_zero_12m_ok({"exit_status": "incomplete"}) and not convert.swe_zero_12m_ok({})

def test_flan_pair_reads_inputs_and_targets():
    row = {"inputs": "Q?", "targets": "A", "_task_name": "super_glue/rte:1.0.2"}
    assert convert.flan_pair(row) == [{"role": "user", "content": "Q?"}, {"role": "assistant", "content": "A"}]
    with pytest.raises(convert.Skip):
        convert.flan_pair({**row, "targets": " "})


# task names as they appear in the flan, t0 and niv2 zero-shot parts of Open-Orca/FLAN
FLAN_BENCHMARK_TASKS = ["hellaswag:1.1.0", "ai2_arc/ARC-Challenge:1.0.0", "ai2_arc/ARC-Easy:1.0.0", "winogrande:1.1.0", "piqa:1.0.0",
                        "openbookqa:0.1.0", "story_cloze/2016:1.0.0", "super_glue/copa:1.0.2", "bool_q:1.0.0",
                        "task1389_hellaswag_completion", "task228_arc_answer_generation_easy", "task229_arc_answer_generation_hard",
                        "task033_winogrande_answer_generation", "task080_piqa_answer_generation", "task1286_openbookqa_question_answering",
                        "task105_story_cloze-rocstories_sentence_generation", "task296_storycloze_correct_end_classification",
                        "task827_copa_commonsense_reasoning", "task942_copa_mr_commonsense_reasoning", "task1176_xcopa_commonsense_reasoning_ta",
                        "task380_boolq_yes_no_question", "task062_bigbench_repeat_copy_logic"]
FLAN_KEPT_TASKS = ["super_glue/rte:1.0.2", "super_glue/record:1.0.2", "task1488_sarcasmdetection_headline_classification",
                   "task292_storycommonsense_character_text_generation", "task1507_boolean_temporal_reasoning", "task870_msmarco_answer_generation",
                   "adversarial_qa_dbert_answer_the_following_q", "race_high_Write_a_multi_choice_question_options_given_", "task755_find_longest_substring"]


@pytest.mark.parametrize("task", FLAN_BENCHMARK_TASKS)
def test_flan_pair_drops_benchmark_tasks_counted_by_task_name(task):
    assert convert.flan_benchmark(task)
    with pytest.raises(convert.Skip, match=re.escape(f"eval firewall, benchmark task: {task}")):
        convert.flan_pair({"inputs": "Q?", "targets": "A", "_task_name": task})


@pytest.mark.parametrize("task", FLAN_KEPT_TASKS)
def test_flan_pair_keeps_tasks_that_only_look_like_a_benchmark(task):
    assert convert.flan_benchmark(task) is None
    assert convert.flan_pair({"inputs": "Q?", "targets": "A", "_task_name": task})[1]["content"] == "A"


def test_flan_pair_without_a_task_name_is_skipped():
    for row in ({"inputs": "Q?", "targets": "A"}, {"inputs": "Q?", "targets": "A", "_task_name": " "}):
        with pytest.raises(convert.Skip, match="benchmark filter cannot run"):
            convert.flan_pair(row)


def test_every_flan_set_uses_the_filtered_adapter():
    flan_sets = [k for k in convert.ADAPTERS if k.startswith("sft-chat-flan-")]
    assert len(flan_sets) == 3 and all(convert.ADAPTERS[k][0] is convert.flan_pair for k in flan_sets)
