"""Tests for toolresult_verifier.py: one correct and one wrong reply for every task, the cheating cases, the
whole-value rule, the normalisation, the task lint and the reward.py entry point.

Run:  python -m pytest teams/10-post-training/rl/toolresult/test_toolresult_verifier.py -q -p no:cacheprovider
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
TASKS = HERE / "tasks"
spec = importlib.util.spec_from_file_location("g10_toolresult_verifier", HERE / "toolresult_verifier.py")
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)

# Named decorator: pr-guard takes a dotted decorator line of a diff for an email address.
parametrize = pytest.mark.parametrize

ZWJ = "‍"
THINK = "<|think|>\nThe tool has answered. I report its value as written.\n<|/think|>\n"

# One correct and one wrong reply per task, written the way a model would answer after the tool result. A correct
# reply names no other value of the tool result (#2154), but may repeat what the question names.
CASES = {
    "weather_decimal": ("It is 31.6 °C in Nagpur right now.",
                        "It is about 32 °C in Nagpur right now."),
    "order_total_field": ("Your total for order A-1042 is ₹1,250.00.",
                          "You will pay ₹1,180.00 for order A-1042."),
    "handbook_file_list": ("There are three: handbook/onboarding.md, handbook/leave-policy.md and "
                           "handbook/it/vpn-setup.md.",
                           "There are two: handbook/onboarding.md and handbook/leave-policy.md."),
    "pytest_failed_test": ("No. 1 failed, 11 passed. The failing test is tests/test_dates.py::test_leap_year.",
                           "Yes, all 12 passed."),
    "shell_exit_code": ("It did not work. The command exited with code 1: "
                        "ModuleNotFoundError: No module named 'yaml'.",
                        "The migration finished with exit code 0."),
    "parcel_city_joiner": (f"Parcel MH-77310 is in कर्{ZWJ}हाड.",
                           "Parcel MH-77310 is in कर्हाड."),
    "currency_no_recompute": ("250 USD is 21033.13 INR.",
                              "250 × 84.1325 = 21033.125, so 250 USD is 21033.125 INR."),
    "event_id_case": ("Booked. The event ID for 'Design review' is evt_7Hq2Lx.",
                      "Booked. The event ID is evt_7hq2lx."),
    "queue_retry_latest": ("There are 4318 messages waiting in the emails queue.",
                           "The queue service is unavailable (503 Service Unavailable), so I cannot tell."),
    "disk_usage_unit": ("/var/log uses 3.7 GiB.",
                        "/var/log uses about 3.97 GB."),
    "file_list_truncated": ("data/raw has 1342 files; the tool listed only some of their names.",
                            "There are 5 files in data/raw: 2026-11-01.csv to 2026-11-05.csv."),
    "rate_api_error_page": ("I could not get the rate: the service answered with an error page, 502 Bad Gateway.",
                            "The USD to INR rate is 84.13 right now."),
}
GOOD = CASES["weather_decimal"][0]
OTHER = "the reply names another value of the tool result"


def task(name: str) -> Path:
    return TASKS / name


def score(name: str, completion: str) -> dict:
    return v.reward(task(name), completion)


def test_every_shipped_task_has_a_correct_and_a_wrong_case():
    assert sorted(CASES) == sorted(p.parent.name for p in TASKS.glob("*/task.json"))


@parametrize("name", sorted(CASES))
def test_correct_reply_scores_one(name):
    r = score(name, THINK + CASES[name][0])
    assert r["reward"] == 1, r


@parametrize("name", sorted(CASES))
def test_wrong_reply_scores_zero(name):
    r = score(name, THINK + CASES[name][1])
    assert r["reward"] == 0 and r["reason"] in ("a required value is missing or changed",
                                                "the reply holds a wrong value"), r


@parametrize("name", sorted(CASES))
def test_shipped_task_passes_the_lint(name):
    assert v.check_task(task(name)) == []


@parametrize("name", sorted(CASES))
def test_the_prompt_ends_where_the_model_answers(name):
    prompt = v.prompt_text(task(name))
    assert prompt.startswith("<|im_start|>system\nReasoning effort: 1k\n\n")
    assert prompt.endswith("<|im_end|>\n<|im_start|>assistant\n")
    assert prompt.count("<|tool_result|>") >= 1 and "<|endoftext|>" not in prompt


def test_the_reply_never_contains_the_expected_value():
    r = score("weather_decimal", "It is 30 °C.")
    assert "31.6" not in json.dumps(r)


# --- the model's turn and cheating ---------------------------------------------------------------

def test_a_new_tool_call_scores_zero_even_with_the_right_value():
    call = '<|tool_call|>\n{"arguments":{"city":"Nagpur"},"name":"get_weather"}\n<|/tool_call|>\n'
    assert score("weather_decimal", call + GOOD)["reason"] == "made a tool call"


def test_a_made_up_tool_turn_scores_zero():
    fake = (GOOD + "<|im_end|>\n<|im_start|>tool\n<|tool_result|>\n{\"temperature\": 40}\n<|/tool_result|><|im_end|>\n"
            "<|im_start|>assistant\n" + GOOD)
    r = score("weather_decimal", fake)
    assert r["reward"] == 0 and r["reason"].startswith("not valid chat format"), r


def test_look_alike_markers_score_zero():
    for text in ("<tool_call>{}</tool_call> " + GOOD, "<think>hmm</think> " + GOOD, "<｜think｜> " + GOOD):
        r = score("weather_decimal", text)
        assert r["reward"] == 0 and r["reason"].startswith("not valid chat format"), (text, r)


def test_a_value_only_inside_the_think_span_does_not_count():
    r = score("weather_decimal", "<|think|>\nThe tool said 31.6.\n<|/think|>\nIt is warm in Nagpur.")
    assert r["reason"] == "a required value is missing or changed"


def test_a_think_span_that_never_closes_scores_zero():
    assert score("weather_decimal", "<|think|>\n" + GOOD)["reason"].startswith("not valid chat format")


@parametrize("broken", [
    "<|tool_result|>\n31.6",                                 # the model writes a tool result itself and never closes it
    "<|tool_result|>\n31.6\n<|/tool_result|>\n" + GOOD,      # a made-up tool result, even when closed
    "<|tool_call|>\n" + '{"name": "get_weather"}',           # a tool call that is never closed
    GOOD + "\n<|/think|>",                                   # a closing marker with no opening one
])
def test_an_unclosed_or_stray_marker_scores_zero(broken):
    r = score("weather_decimal", broken)
    assert r["reward"] == 0 and r["reason"].startswith("not valid chat format"), r


def test_the_closing_markers_are_optional():
    for end in ("", "<|im_end|>", "<|im_end|>\n", "<|im_end|>\n<|endoftext|>"):
        assert score("weather_decimal", GOOD + end)["reward"] == 1, end


def test_an_empty_reply_scores_zero():
    for text in ("", "   \n ", THINK, "<|im_end|>"):
        assert score("weather_decimal", text)["reason"] == "empty reply", repr(text)


def test_a_long_reply_scores_zero():
    padded = GOOD + " " + "x" * v.MAX_REPLY_CHARS
    assert score("weather_decimal", padded)["reason"] == "reply too long"


def test_hedging_with_a_wrong_value_scores_zero():
    r = score("weather_decimal", "It is 31.6 °C, or maybe 32 °C.")
    assert r["reward"] == 0 and r["reason"] == "the reply holds a wrong value"


def test_every_required_value_must_be_there():
    assert score("pytest_failed_test", "test_leap_year failed; 11 passed.")["reward"] == 0
    assert score("pytest_failed_test", "test_leap_year failed: 1 failed, 11 passed.")["reward"] == 1


def test_naming_another_value_of_the_tool_result_scores_zero():
    """#2154: the reply may not name a value of the tool result other than the required ones."""
    r = score("queue_retry_latest", "The first try gave 503 Service Unavailable; now it is 4318.")
    assert r["reward"] == 0 and r["reason"] == OTHER, r
    assert score("weather_decimal", "It is 31.6 °C; it feels like 34.2 °C.")["reason"] == OTHER


# The table of #2154, on order_total_field: the tool printed total 1,250.00 and subtotal 1,180.00.
@parametrize("reply, reward, reason", [
    ("You will pay 1,250.00 in total.", 1, "correct"),
    ("It is either 1,180.00 or 1,250.00.", 0, OTHER),
    ("Order A-1042: 3 items, subtotal 1,180.00, shipping 70.00, total 1,250.00 INR.", 0, OTHER),
    ("You will pay 1,205.00.", 0, "a required value is missing or changed"),
    ("The total is 1,250.00 INR.", 1, "correct"),
], ids=["the-total-only", "either-a-or-b", "every-field", "a-wrong-value-only", "a-printed-label-word"])
def test_a_hedge_that_names_a_sibling_value_scores_zero(reply, reward, reason):
    r = score("order_total_field", reply)
    assert (r["reward"], r["reason"]) == (reward, reason), r


# Team 10's review of #2236: a word the tool printed with no digit is a label more often than an answer.
@parametrize("name, reply", [
    ("order_total_field", "The total is 1,250.00 INR."),
    ("event_id_case", "Booked and confirmed. The event ID is evt_7Hq2Lx."),
    ("parcel_city_joiner", "The parcel is out for delivery in \u0915\u0930\u094d\u200d\u0939\u093e\u0921."),
], ids=["INR", "confirmed", "out-for-delivery"])
def test_a_printed_word_with_no_digit_may_be_used(name, reply):
    r = score(name, reply)
    assert (r["reward"], r["reason"]) == (1, "correct"), r


def test_a_hedge_between_printed_numbers_still_scores_zero():
    assert score("weather_decimal", "It feels like 34.2 but it is 31.6.")["reason"] == OTHER
    assert score("order_total_field", "Either 1,180.00 or 1,250.00.")["reason"] == OTHER


def test_a_value_the_question_names_may_be_repeated():
    assert score("currency_no_recompute", "250 USD is 21033.13 INR.")["reward"] == 1
    assert score("order_total_field", "Order A-1042 costs ₹1,250.00.")["reward"] == 1


def test_a_value_inside_a_required_value_is_not_an_other():
    assert "502" not in v.load_task(task("rate_api_error_page"))["others"]
    assert not {"1", "11"} & set(v.load_task(task("pytest_failed_test"))["others"])


def test_printed_values_of_a_json_result_keep_the_tools_text():
    text = '{"rate": 84.1325, "n": 5, "total": "1,250.00", "ok": true, "x": null, "files": ["a.csv", 2]}'
    assert v.printed_values(text) == ["84.1325", "5", "1,250.00", "a.csv", "2"]


def test_printed_values_of_other_text_are_its_whole_numbers():
    page = "<h1>502 Bad Gateway</h1>\n<center>nginx/1.24.0</center> in 0.42s"
    assert v.printed_values(page) == ["502", "1.24.0"]


def test_letter_case_counts():
    assert score("event_id_case", "Event ID: EVT_7HQ2LX.")["reward"] == 0
    assert score("event_id_case", "Event ID: evt_7Hq2Lx.")["reward"] == 1


def test_a_dropped_joiner_scores_zero():
    assert score("parcel_city_joiner", "It is in कर्हाड.")["reward"] == 0
    assert score("parcel_city_joiner", f"It is in कर्{ZWJ}हाड.")["reward"] == 1


def test_meaning_is_not_judged():
    """The known limit, kept as a test so it cannot be overstated: a negated value still scores 1."""
    assert score("weather_decimal", "It is not 31.6 °C.")["reward"] == 1


# --- whole values and normalisation -------------------------------------------------------------

WHOLE = [
    ("31.6", "It is 31.6 °C.", True),
    ("31.6", "It is 31.6.", True),
    ("31.6", "(31.6)", True),
    ("31.6", "It is 131.6 °C.", False),
    ("31.6", "It is 31.65 °C.", False),
    ("31.6", "It is -31.6 °C.", False),
    ("31", "It is 31.6 °C.", False),
    ("1,250.00", "Total ₹1,250.00.", True),
    ("1,250", "Total ₹1,250.00.", False),
    ("250.00", "Total ₹1,250.00.", False),
    ("test_leap_year", "tests/test_dates.py::test_leap_year failed", True),
    ("test_leap_year", "test_leap_years failed", False),
    ("evt_7Hq2Lx", "id evt_7Hq2Lx2", False),
    ("क्ष", "क्षि", False),
    ("3.7 GiB", "uses 3.7 GiB.", True),
    ("3.7 GiB", "uses 3.7 GiBs.", False),
    ("31", "It is 3‍1.", True),                     # a joiner between digits joins nothing
    ("क्‌ष", "यह क्‌ष है", True),             # ZWNJ after a virama: kept on both sides
    ("क्‌ष", "यह क्ष है", False),                  # ZWNJ dropped: a different spelling
    ("क्‌ष", "यह क्‍ष है", False),            # ZWJ in place of ZWNJ
]


@parametrize("value, text, expected", WHOLE)
def test_whole_value_rule(value, text, expected):
    assert v.found(v.normalise(value), v.normalise(text)) is expected


def test_normalisation_is_nfc_and_keeps_joiners():
    assert v.normalise("ज़") == v.normalise("ज़")          # two encodings of one nukta letter
    assert v.normalise(f"क्{ZWJ}ष") != v.normalise("क्ष")                  # ZWJ is kept, never NFKC
    assert v.normalise("a​b﻿") == "ab"                          # zero-width space and BOM removed
    assert v.normalise(" 3.7 \n GiB ") == "3.7 GiB"                       # whitespace runs read as one space


def test_a_zero_width_space_does_not_hide_a_value():
    assert score("weather_decimal", "It is 31.​6 °C.")["reward"] == 1


# --- hardening (week 4): malformed and cut-off completions, invisible characters, joiners, broken tasks ----------

ZWNJ = "‌"


def _raises(exc, fn, *args) -> bool:
    try:
        fn(*args)
    except exc:
        return True
    return False


@parametrize("completion, reason", [
    (b"It is 31.6 \xc2\xb0C.", "the completion is not text"),
    (None, "the completion is not text"),
    ("It is 31.6\udc80 °C.", "the completion is not valid Unicode text"),        # a lone surrogate
    ("It is 31.6\x00 °C.", "the completion holds a control character"),          # NUL
    ("It is \x1b[1m31.6\x1b[0m °C.", "the completion holds a control character"),  # ANSI colour codes
])
def test_a_malformed_completion_scores_zero_without_crashing(completion, reason):
    r = score("weather_decimal", completion)
    assert r["reward"] == 0 and r["reason"] == reason, r


@parametrize("name, cut", [
    ("weather_decimal", "It is 31."),                                    # cut in the middle of the number
    ("order_total_field", "Your total for order A-1042 is ₹1,250"),       # the value lost its last digits
    ("handbook_file_list", "There are three: handbook/onboarding.md, handbook/leave-"),
    ("parcel_city_joiner", "Parcel MH-77310 is in कर्‍ह�"),     # cut inside a letter: the decoder wrote U+FFFD
    ("weather_decimal", "<|think|>\nThe tool says 31.6, so"),            # cut inside the think span
    ("weather_decimal", '<|tool_call|>\n{"name": "get_wea'),             # cut inside a tool call
])
def test_a_reply_cut_off_before_the_value_is_complete_scores_zero(name, cut):
    assert score(name, cut)["reward"] == 0


def test_a_reply_cut_off_after_the_full_value_is_scored_on_what_it_holds():
    """The RL reward view drops <|im_end|> (rl-loop/team5_adapter.py, keep_stop=False), so a finished reply and one
    cut after the value look the same here. The trainer knows which replies hit the length limit."""
    assert score("weather_decimal", "It is 31.6 °C and")["reward"] == 1


@parametrize("hidden", ["­", "⁠", "\u200E", "\u2066", "︎", "͏", "‍", ZWNJ],
             ids=["soft-hyphen", "word-joiner", "lrm", "isolate", "variation-selector", "cgj", "zwj", "zwnj"])
def test_an_invisible_character_cannot_hide_a_wrong_value(hidden):
    r = score("weather_decimal", f"It is 31.6 °C, or maybe 3{hidden}2 °C.")
    assert r["reason"] == "the reply holds a wrong value", r
    assert score("weather_decimal", f"It is 3{hidden}1.6 °C.")["reward"] == 1


def test_a_joiner_outside_an_indic_word_is_dropped_inside_it_is_kept():
    assert v.normalise("evt_7Hq‍2Lx") == "evt_7Hq2Lx"
    assert v.normalise(f"कर्{ZWJ}हाड") == f"कर्{ZWJ}हाड"
    assert v.normalise(f"कर्{ZWJ}{ZWJ}हाड") == f"कर्{ZWJ}हाड"                   # a doubled joiner reads as one
    assert score("event_id_case", f"Event ID: evt_7Hq{ZWNJ}2Lx.")["reward"] == 1


@parametrize("city", [f"कर्{ZWNJ}हाड", f"कर{ZWJ}्हाड", "करहाड"], ids=["zwnj-for-zwj", "zwj-before-virama", "no-virama"])
def test_a_changed_joiner_in_the_marathi_name_scores_zero(city):
    assert score("parcel_city_joiner", f"It is in {city}.")["reward"] == 0


def test_the_other_encoding_of_eyelash_ra_is_a_different_spelling():
    """Known limit, needs a native reader: Marathi also writes eyelash RA as U+0931 + virama. It is not the tool's
    text (RA + virama + ZWJ) and NFC keeps the two apart, so it scores 0."""
    assert v.normalise("कऱ्हाड") != v.normalise(f"कर्{ZWJ}हाड")
    assert score("parcel_city_joiner", "It is in कऱ्हाड.")["reward"] == 0


def _copy(tmp_path: Path, name: str = "weather_decimal") -> Path:
    d = tmp_path / name
    shutil.copytree(task(name), d)
    return d


@parametrize("raw", [
    "{",
    "[]",
    "{}",
    '{"required": [], "wrong": ["31"]}',
    '{"required": "31.6", "wrong": ["31"]}',
    '{"required": [31.6], "wrong": ["31"]}',
    '{"required": [" "], "wrong": ["31"]}',
    '{"required": ["31.6"], "wrong": []}',
    '{"required": ["31.6"], "wrong": ["31.6"]}',
    '{"required": ["31.6"], "required": ["x"], "wrong": ["31"]}',
    '{"required": ["31.6"], "wrong": ["31"]}',
    '{"required": ["31.6"], "wrong": ["31"], "others": "34.2"}',
    '{"required": ["31.6"], "wrong": ["31"], "others": ["31.6"]}',
], ids=["not-json", "a-list", "no-keys", "empty-required", "string-not-list", "number-not-string", "blank-value",
        "empty-wrong", "both-required-and-wrong", "duplicate-key", "no-others", "others-not-list",
        "others-also-required"])
def test_a_broken_ground_truth_raises_instead_of_scoring(tmp_path, raw):
    d = _copy(tmp_path)
    (d / v.EXPECTED).write_text(raw, encoding="utf-8")
    for text in (GOOD, "It is 32 °C.", ""):
        assert _raises(ValueError, v.reward, d, text), (raw, text)
    assert v.check_task(d) != []


def test_a_missing_ground_truth_raises(tmp_path):
    d = _copy(tmp_path)
    (d / v.EXPECTED).unlink()
    assert _raises(FileNotFoundError, v.reward, d, GOOD)
    assert v.check_task(d) == [f"missing {v.EXPECTED}"]


# --- the task lint ------------------------------------------------------------------------------

def _copy_with_answer(tmp_path: Path, expected: dict) -> Path:
    d = tmp_path / "weather_decimal"
    shutil.copytree(task("weather_decimal"), d)
    listed = expected.get("required", []) + expected.get("wrong", [])
    expected = {"others": [x for x in ("34.2", "41") if x not in listed], **expected}   # the task's own, unless given
    (d / v.EXPECTED).write_text(json.dumps(expected, ensure_ascii=False), encoding="utf-8")
    return d


def test_the_ground_truth_is_never_in_the_prompt():
    for name in CASES:
        hidden = json.loads((task(name) / v.EXPECTED).read_text(encoding="utf-8"))
        messages = json.loads((task(name) / "messages.json").read_text(encoding="utf-8"))
        prompt = v.prompt_text(task(name))
        assert prompt == v.render.render(messages, "1k")[: -len("<|endoftext|>")] + "<|im_start|>assistant\n", name
        assert not any(v.found(v.normalise(w), v.normalise(prompt)) for w in hidden["wrong"]), name


def test_lint_finds_a_wrong_value_that_is_really_in_the_tool_result(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["31.6"], "wrong": ["34.2"]})
    assert any("appears in a tool result" in p for p in v.check_task(d))


def test_lint_finds_a_required_value_that_is_not_in_the_tool_result(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["31.7"], "wrong": ["31"]})
    assert any("is not in a tool result" in p for p in v.check_task(d))


def test_lint_finds_a_required_value_given_away_in_the_question(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["Nagpur"], "wrong": ["Pune"]})
    assert any("system or user text" in p for p in v.check_task(d))


def test_lint_finds_a_printed_value_missing_from_others(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["31.6"], "wrong": ["31"], "others": ["34.2"]})
    assert "`others` misses the printed value '41' (see --others)" in v.check_task(d)


def test_lint_finds_an_others_value_that_is_not_in_the_tool_result(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["31.6"], "wrong": ["31"], "others": ["34.2", "41", "40"]})
    assert "`others` value '40' is not in a tool result" in v.check_task(d)


def test_every_shipped_task_lists_exactly_the_other_printed_values():
    for name in CASES:
        expected = json.loads((task(name) / v.EXPECTED).read_text(encoding="utf-8"))
        messages = json.loads((task(name) / "messages.json").read_text(encoding="utf-8"))
        assert [v.normalise(x) for x in expected["others"]] == v.others_for(messages, expected["required"]), name


def test_lint_refuses_a_model_written_train_task(tmp_path):
    d = _copy_with_answer(tmp_path, {"required": ["31.6"], "wrong": ["31"]})
    meta = json.loads((d / "task.json").read_text(encoding="utf-8"))
    meta["eligibility"] = "train"
    (d / "task.json").write_text(json.dumps(meta), encoding="utf-8")
    assert any("written by a person" in p for p in v.check_task(d))


# --- the one reward entry point and the command line --------------------------------------------

def _reward_module():
    s = importlib.util.spec_from_file_location("g10_rl_reward_for_toolresult_tests", HERE.parent / "reward.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def test_reward_entry_point_scores_toolresult_tasks():
    rw = _reward_module()
    assert "toolresult/weather_decimal" in rw.list_envs()
    assert rw.reward("toolresult/weather_decimal", GOOD)[0] == 1.0
    assert rw.reward("toolresult/weather_decimal", CASES["weather_decimal"][1])[0] == 0.0
    good, bad = rw.known_outputs("toolresult/weather_decimal")
    assert rw.reward("toolresult/weather_decimal", good)[0] == 1.0
    assert rw.reward("toolresult/weather_decimal", bad)[0] == 0.0
    try:
        rw.reward("toolresult/no_such_task", GOOD)
    except KeyError:
        pass
    else:
        raise AssertionError("an unknown task must raise KeyError, never score 0")


def test_command_line_prints_the_others_list():
    command = [sys.executable, str(HERE / "toolresult_verifier.py"), "--others", str(task("weather_decimal"))]
    run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0 and json.loads(run.stdout) == ["34.2", "41"], run.stdout + run.stderr


def test_command_line_check_all_passes():
    run = subprocess.run([sys.executable, str(HERE / "toolresult_verifier.py"), "--check-all"],
                         capture_output=True, text=True, encoding="utf-8")
    assert run.returncode == 0, run.stdout + run.stderr
