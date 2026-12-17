import json
import claude_sessions as cs


def ev(role, content, **kw):
    return json.dumps({"type": role, "sessionId": "s1", "message": {"role": role, "content": content, **({"id": kw.pop("mid")} if "mid" in kw else {})}, **kw})


def run(*events):
    return cs.session_to_row(list(events))


def test_a_tool_session_becomes_user_assistant_tool_turns():
    row = run(
        ev("user", "<command-name>/model</command-name>"),
        ev("user", "list the files"),
        ev("assistant", [{"type": "thinking", "thinking": "I will run ls"}], mid="m1"),
        ev("assistant", [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "ls"}}], mid="m1"),
        ev("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "a.py\nb.py"}]),
        ev("assistant", [{"type": "text", "text": "Two files."}], mid="m2"))
    m = row["messages"]
    assert [x["role"] for x in m] == ["user", "assistant", "tool", "assistant"]
    assert m[1]["reasoning_content"] == "I will run ls" and m[1]["tool_calls"][0]["function"] == {"name": "Bash", "arguments": {"command": "ls"}}
    assert m[2] == {"role": "tool", "content": "a.py\nb.py", "tool_call_id": "t1"} and m[3]["content"] == "Two files."


def test_unusable_sessions_are_dropped():
    u, a = ev("user", "hi"), ev("assistant", [{"type": "text", "text": "yes"}], mid="x")
    assert run(u, a) is not None
    assert run(u, ev("assistant", [{"type": "tool_use", "id": "t9", "name": "Bash", "input": {}}], mid="y")) is None      # call never answered
    assert run(u, ev("user", [{"type": "tool_result", "tool_use_id": "zz", "content": "x"}]), a) is None                 # orphan result
    assert run(ev("assistant", [{"type": "text", "text": "no user"}], mid="q")) is None
    assert run(u) is None                                                                                               # ends on a user turn
    assert cs.session_to_row(["{not json"]) is None


def test_sidechain_events_are_left_out():
    row = run(ev("user", "do it"), json.dumps({"type": "assistant", "isSidechain": True, "message": {"role": "assistant", "id": "s", "content": [{"type": "text", "text": "hidden"}]}}),
              ev("assistant", [{"type": "text", "text": "done"}], mid="d"))
    assert [m["content"] for m in row["messages"]] == ["do it", "done"]


def test_rows_pass_the_chat_converter():
    import convert
    row = run(ev("user", "q"), ev("assistant", [{"type": "tool_use", "id": "t1", "name": "Read", "input": {"file_path": "/x"}}], mid="a"),
              ev("user", [{"type": "tool_result", "tool_use_id": "t1", "content": "text"}]), ev("assistant", [{"type": "text", "text": "ok"}], mid="b"))
    out = convert.nemotron_chat(row)
    assert [m["role"] for m in out] == ["user", "assistant", "tool", "assistant"]


def test_convert_folder_counts(tmp_path):
    (tmp_path / "a.jsonl").write_text(ev("user", "hi") + "\n" + ev("assistant", [{"type": "text", "text": "yo"}], mid="1") + "\n")
    (tmp_path / "b.jsonl").write_text(ev("user", "only user") + "\n")
    out = tmp_path / "o.jsonl"
    assert cs.convert_folder(tmp_path, out) == {"files": 2, "sessions_kept": 1, "dropped": 1}
