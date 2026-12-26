"""Convert one candidate SFT set to chat-format v0 JSONL with loss masks and a manifest.

Every row goes through `chat-format/render.py` unchanged, so the text is exactly what
`render()` produces and `parse()` reads back. The loss mask is a list of half-open character
spans `[start, end)`: each assistant turn body (think span, tool calls, visible reply) and
its closing `<|im_end|>` are trained (1). System (with the effort line), user and tool turns,
the `<|im_start|>assistant` header, the newline after `<|im_end|>` and the final
`<|endoftext|>` are not (0). With `--tokenizer`, each row also gets `input_ids` and a 0/1
`loss_mask` per token; a token is trained only if it lies fully inside a span.

The effort level is the smallest budget (1k, 4k, 16k, 64k) that holds the row's trace: every
think span, tool call and tool result with their markers (`sft_mix_proposal.md` section 4).
Without `--tokenizer` the count is an estimate (UTF-8 bytes / 4), recorded in the manifest.

Licence, source, generator model and decision come from the Stage 1 table in
`licences/licence_table.md`. Sets marked `excluded`, or missing from the table, are refused.
Rows that do not fit the chat format are skipped and counted by reason, never patched.

Usage:
    python convert.py --set sft-code-codeforces-cots --hf-file 1000 --revisions-json results/sft_v1_hf_pins.json \
        --out out/codeforces.jsonl
    python convert.py --set sft-indic-aya-dataset --input aya_train.parquet --limit 1000 \
        --out out/aya.jsonl --tokenizer tokenizer.json --max-len N --revisions-json results/sft_v1_hf_pins.json

Writes `<out>` and `<out>.manifest.json`. Data files are never committed.
"""

from __future__ import annotations

import argparse
import bisect
import codecs
import csv
import hashlib
import http.client
import io
import importlib.util
import json
import os
import re
import sys
import time
import urllib.parse
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable, Iterator

TEAM = Path(__file__).resolve().parents[1]
LICENCE_TABLE = TEAM / "licences" / "licence_table.md"
BYTES_READ = 0  # bytes fetched from the Hub by this process (progress reporting)
REVISIONS: dict[str, str] = {  # Hub dataset id -> commit sha to read (--revisions-json adds to this); an unlisted id is an error, never `main`
    "nvidia/When2Call": "0582f7749df63a96fdc3070932e83e72396ace53",
}
SHA_RE = re.compile(r"[0-9a-f]{40}")


class UnpinnedSourceError(ValueError):
    """A source has no pinned Hub revision (PT-009): there is no default to main."""


def hub_revision(dataset: str) -> str:
    sha = REVISIONS.get(dataset)
    if sha is None or not SHA_RE.fullmatch(sha):
        raise UnpinnedSourceError(f"{dataset} has no pinned Hub revision (a 40-hex commit sha is required, not {sha!r}); there is no default to main")
    return sha


def _guard_bytes() -> None:
    """Stop a run that has fetched more than $G10_MAX_HUB_BYTES from the Hub (a disk and bandwidth guard)."""
    cap = os.environ.get("G10_MAX_HUB_BYTES")
    if cap and BYTES_READ > int(cap):
        raise SystemExit(f"read {BYTES_READ:,} bytes from the Hub, over the G10_MAX_HUB_BYTES cap of {int(cap):,}")


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


render = _load("g10_render", TEAM / "chat-format" / "render.py")
text_prep = _load("g10_text_prep", TEAM / "swe-task" / "hindi_text_prep.py")
env_identity = _load("g10_env_identity", Path(__file__).resolve().parent / "env_identity.py")
post_adapters = _load("g10_post_adapters", TEAM / "adapters" / "post_adapters.py")
FAMILY_RE = re.compile(r"pf:[0-9a-f]{20}|sha256:[0-9a-f]{64}")   # two registered key forms, see problem_family_keys_of
_NATIVE = None


def _native():
    """sft/native_codec.py, loaded once by path (the codec route's record contract: seal, validate, NativeCodec)."""
    global _NATIVE
    if _NATIVE is None:
        name = "g10_native_codec_for_convert"
        spec = importlib.util.spec_from_file_location(name, Path(__file__).resolve().parent / "native_codec.py")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module            # a dataclass in the module looks itself up here
        spec.loader.exec_module(module)
        _NATIVE = module
    return _NATIVE


source_index = _load("g10_source_index_for_convert", Path(__file__).resolve().parent / "source_index.py")
HELDOUT_FAMILY_REASON = "held-out problem family"
T = render.T
EFFORTS = sorted(render.EFFORT_BUDGETS, key=render.EFFORT_BUDGETS.get)
ASSISTANT_HEAD = f"{T['im_start']}assistant\n"
TRACE = re.compile(
    "|".join(
        f"{re.escape(T[a])}.*?{re.escape(T[b])}"
        for a, b in (("think", "think_end"), ("tool_call", "tool_call_end"), ("tool_result", "tool_result_end"))
    ),
    re.S,
)


class IdentityGateError(RuntimeError):
    """An environment-bound set lost too many rows to the environment-identity rule (see convert.ENV_SET_KINDS)."""


class Skip(Exception):
    """The row is left out; the message is the reason counted in the manifest."""


# --- adapters: one source row -> chat-format messages ----------------------------------------

def commitpackft(row: dict) -> list[dict]:
    if "instruction" in row and "response" in row:
        return [
            {"role": "user", "content": row["instruction"]},
            {"role": "assistant", "content": row["response"]},
        ]
    subject = row["subject"]
    old_contents = row["old_contents"]
    new_contents = row["new_contents"]
    user_prompt = f"{subject}\n\n{old_contents}".strip() if old_contents else subject
    return [
        {"role": "user", "content": user_prompt},
        {"role": "assistant", "content": new_contents},
    ]


def self_oss_instruct(row: dict) -> list[dict]:
    return [
        {"role": "user", "content": row["instruction"]},
        {"role": "assistant", "content": row["response"]},
    ]


_THINK = re.compile(r"\s*<think>(.*?)</think>\s*(.*)", re.S)


def codeforces_cots(row: dict) -> list[dict]:
    if row.get("finish_reason") != "stop":
        raise Skip("generation did not finish (finish_reason != stop)")
    messages = []
    for message in row["messages"]:
        if message["role"] != "assistant":
            messages.append({"role": message["role"], "content": message["content"]})
            continue
        hit = _THINK.fullmatch(message["content"])
        if not hit:
            raise Skip("assistant turn does not start with one <think>...</think> block")
        messages.append({"role": "assistant", "think": hit[1].strip(), "content": hit[2]})
    return messages


# TOOL-04: sets whose records are bound to an execution environment. Each record of these sets carries {image_digest, repo_commit,
# task_id, backend_kind} (env_identity.py); a row without a valid identity is skipped with a counted reason. All three are stored
# transcripts of past runs (their real columns hold no image and no commit: "unavailable" is recorded explicitly), so the flag is
# recorded_transcript; a set that a backend can re-run would be listed as runnable_backend and then needs a real digest and commit.
ENV_SET_KINDS = {
    "sft-code-swe-rebench-openhands": "recorded_transcript",
    "sft-code-swe-zero-openhands": "recorded_transcript",
    "sft-code-nemotron-terminal": "recorded_transcript",
}


def swe_rebench_openhands(row: dict) -> list[dict]:
    if row.get("resolved") != 1:
        raise Skip("trajectory did not resolve the issue (resolved != 1)")
    messages = []
    for index, message in enumerate(row["trajectory"]):
        role, content = message["role"], message.get("content") or ""
        if role == "system" and index == 0:
            # Tool schemas go in the system turn as plain JSON text (chat_format_v0.md, Tier 1).
            tools = tools_json(row["tools"])
            messages.append({"role": "system", "content": f"{content}\n\nTools:\n{tools}" if content else f"Tools:\n{tools}"})
        elif role == "assistant":
            calls = [{"function": c["function"], "id": c.get("id")} for c in message.get("tool_calls") or []]
            messages.append({"role": "assistant", "content": content, "tool_calls": calls})
        else:
            messages.append({"role": role, "content": content})
    return messages


# The 10 Indic languages of the proposal (hi, mr, ta, te, kn, bn, gu, ml, or, pa), as aya's ISO 639-3 codes.
AYA_INDIC = frozenset({"hin", "mar", "tam", "tel", "kan", "ben", "guj", "mal", "ory", "pan"})


def aya_dataset(row: dict) -> list[dict]:
    # G10 text-prep rule: strip U+200B and U+FEFF only; ZWJ/ZWNJ stay; no NFKC.
    return [
        {"role": "user", "content": text_prep.prepare_text(row["inputs"])},
        {"role": "assistant", "content": text_prep.prepare_text(row["targets"])},
    ]


# indic-align columns for the same 10 languages. Only native script: in the `_Latn` columns the
# turn order is not reliable (answer before question in Dolly_T).
INDIC_ALIGN_COLUMNS = ("ben_Beng", "guj_Gujr", "hin_Deva", "kan_Knda", "mal_Mlym",
                       "mar_Deva", "ory_Orya", "pan_Guru", "tam_Taml", "tel_Telu")


def indic_align_column(doc_id: str) -> str:
    """One language per source conversation, fixed by its doc_id.

    Every row holds the same conversation translated into each language; taking all of them
    would add ten near-copies of one conversation.
    """
    digest = hashlib.sha256(doc_id.encode("utf-8")).digest()
    return INDIC_ALIGN_COLUMNS[int.from_bytes(digest[:8], "big") % len(INDIC_ALIGN_COLUMNS)]


def indic_align_t(row: dict) -> list[dict]:
    # Each inner list alternates user, assistant, user, ... A thread that ends on a user turn
    # has no reply to train on, so that last turn is dropped.
    threads = row[indic_align_column(row["doc_id"])]
    if threads and len(threads[-1]) % 2:
        threads = [*threads[:-1], threads[-1][:-1]]
    if not threads or any(not thread or len(thread) % 2 for thread in threads):
        raise Skip("translated turns do not alternate user, assistant")
    return [{"role": ("user", "assistant")[i % 2], "content": text_prep.prepare_text(text)}
            for thread in threads for i, text in enumerate(thread)]


DOLLY_SOURCE = ("databricks/databricks-dolly-15k", "databricks-dolly-15k.jsonl")
_dolly_no_context: frozenset[str] | None = None


def dolly_no_context_questions() -> frozenset[str]:
    """English instructions of the Dolly rows that have no context passage (read once from the Hub file)."""
    global _dolly_no_context
    if _dolly_no_context is None:
        _dolly_no_context = frozenset(row["instruction"].strip() for row in hf_file_rows(*DOLLY_SOURCE, 0, 10**9)
                                      if not (row.get("context") or "").strip())
    return _dolly_no_context


def dolly_t_without_context(row: dict) -> bool:
    """Dolly_T drops Dolly's context passage, so a row whose question had one would ask about text that is
    not there. Keep a row only if its English question matches a Dolly row with no context."""
    eng = row.get("eng_Latn") or []
    return bool(eng and eng[0]) and eng[0][0].strip() in dolly_no_context_questions()


# --- adapters for the nvidia / open-r1 families (reasoning_content, tool_calls, tool turns) -----

def tools_json(tools) -> str:
    """Tool schemas for the first system turn: a JSON array of the function schemas, unwrapped from
    {"type": "function", "function": {...}}, keys sorted. chat_template.jinja renders the same bytes from an OpenAI
    `tools` list (tests/test_chat_template_parity.py)."""
    if not isinstance(tools, list):
        return json.dumps(tools, ensure_ascii=False, sort_keys=True)
    fns = [t["function"] if isinstance(t, dict) and isinstance(t.get("function"), dict) else t for t in tools]
    return json.dumps(fns, ensure_ascii=False, sort_keys=True)


def _text(value) -> str:
    """Message or tool content as text: JSON objects (some tool results) are written out as JSON."""
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    return json.dumps(value, ensure_ascii=False, sort_keys=True)


def _tool_message(message: dict, content: str) -> dict:
    """A tool result with its exact content (also empty or whitespace) and the id of the call it answers (PT-006)."""
    out = {"role": "tool", "content": content}
    tid = message.get("tool_call_id")
    if isinstance(tid, str) and tid:
        out["tool_call_id"] = tid
    return out


def nemotron_chat(row: dict) -> list[dict]:
    """Rows with `messages` of role/content plus optional reasoning_content, tool_calls and tool turns.

    Covers Nemotron CUDA, Agentic v1/v2 (tool calling), Math v2/v4/Proofs, Science and the
    Instruction-Following sets. An empty system turn is dropped.
    """
    messages: list[dict] = []
    for message in row["messages"]:
        role, content = message["role"], _text(message.get("content"))
        if role == "system" and not content.strip():
            continue
        if role == "assistant":
            out: dict = {"role": "assistant", "content": content}
            think = message.get("reasoning_content") or message.get("reasoning")
            if think:
                out["think"] = str(think).strip()
            calls = [{"function": c["function"], "id": c.get("id")} for c in message.get("tool_calls") or []]
            if calls:
                out["tool_calls"] = calls
            if not content.strip() and not calls and not think:
                raise Skip("assistant turn is empty")
            messages.append(out)
        elif role == "tool":
            # An empty observation stays empty (typed empty string); the tool_call_id of the call it answers is carried.
            messages.append(_tool_message(message, content))
        else:
            messages.append({"role": role, "content": content})
    if row.get("tools") and messages and messages[0]["role"] == "system":
        tools = tools_json(row["tools"])
        messages[0] = {"role": "system", "content": f"{messages[0]['content']}\n\nTools:\n{tools}"}
    elif row.get("tools"):
        tools = tools_json(row["tools"])
        messages.insert(0, {"role": "system", "content": f"Tools:\n{tools}"})
    return messages


def _literal_turn_mask(row: dict, n_turns: int, roles: list[str]) -> list[bool]:
    """metadata.train_turns_mask of a Chat-v4 row as booleans, one per ORIGINAL message. Fails closed (Skip): missing, not a list,
    wrong length, an entry that is not a literal boolean (True/False, or the integers 1/0), or a non-assistant turn marked as a target."""
    meta = row.get("metadata")
    mask = meta.get("train_turns_mask") if isinstance(meta, dict) else None
    if not isinstance(mask, list):
        raise Skip("train_turns_mask missing or not a list")
    if len(mask) != n_turns:
        raise Skip(f"train_turns_mask has {len(mask)} entries for {n_turns} messages")
    out = []
    for i, (m, role) in enumerate(zip(mask, roles)):
        if m is True or m is False:
            flag = m
        elif type(m) is int and m in (0, 1):
            flag = bool(m)
        else:
            raise Skip(f"train_turns_mask[{i}] is not a boolean ({m!r})")
        if flag and role != "assistant":
            raise Skip(f"train_turns_mask[{i}] marks a {role} turn as a target")
        out.append(flag)
    return out


def nemotron_chat_v4(row: dict) -> list[dict]:
    """Nemotron Chat-v4: nemotron_chat plus the source turn mask. Every message keeps `turn`, its ORIGINAL index in row["messages"]
    (None for a message the adapter injects: the tools system turn); every assistant message carries `train`, the source mask value.
    The empty-system drop and the tools insert shift the rendered position of a turn, never its identity."""
    source = row["messages"]
    flags = _literal_turn_mask(row, len(source), [m["role"] for m in source])
    kept: list[tuple[int, dict]] = []
    messages = nemotron_chat({**row, "messages": source, "tools": None})
    # nemotron_chat drops empty system turns only, so the kept originals are the others in order
    originals = [i for i, m in enumerate(source) if not (m["role"] == "system" and not _text(m.get("content")).strip())]
    if len(originals) != len(messages):
        raise Skip("adapter and source turns disagree")
    for i, m in zip(originals, messages):
        m["turn"] = i
        if m["role"] == "assistant":
            m["train"] = flags[i]
    if row.get("tools"):
        tools = tools_json(row["tools"])
        if messages and messages[0]["role"] == "system":
            messages[0] = {**messages[0], "content": f"{messages[0]['content']}\n\nTools:\n{tools}"}
        else:
            messages.insert(0, {"role": "system", "content": f"Tools:\n{tools}", "turn": None})
    return messages


_TOOLCALL_TEXT = re.compile(r"\s*<TOOLCALL>(.*)</TOOLCALL>\s*", re.S)


def when2call_sft(row: dict) -> list[dict]:
    """nvidia/When2Call train_sft: `tools` (each a JSON string with name, description, parameters, required) and `messages`.

    Keeps the full tool schemas in the system turn (not just names), turns an assistant `<TOOLCALL>[{"name", "arguments"}]</TOOLCALL>`
    text, or an already structured `tool_calls` list, into structured calls with empty text, and refuses (counted Skip) a tool schema or
    call that is not valid JSON, a call to a tool that was not offered, and an assistant turn with neither text nor a call."""
    tools: list[dict] = []
    for tool in row.get("tools") or []:
        if isinstance(tool, str):
            try:
                tool = json.loads(tool)
            except ValueError:
                raise Skip("tool schema is not valid JSON") from None
        if not isinstance(tool, dict) or not isinstance(tool.get("name"), str):
            raise Skip("tool schema has no name")
        tools.append(tool)
    offered = {t["name"] for t in tools}
    messages: list[dict] = []
    for message in row["messages"]:
        role, content = message["role"], _text(message.get("content"))
        if role != "assistant":
            messages.append({"role": role, "content": content})
            continue
        calls = [{"function": c["function"] if isinstance(c.get("function"), dict) else {"name": c.get("name"), "arguments": c.get("arguments", {})},
                  "id": c.get("id")} for c in message.get("tool_calls") or []]
        hit = _TOOLCALL_TEXT.fullmatch(content)
        if hit:
            try:
                parsed = json.loads(hit[1])
            except ValueError:
                raise Skip("tool call is not valid JSON") from None
            if not isinstance(parsed, list) or not parsed or not all(isinstance(c, dict) and isinstance(c.get("name"), str)
                                                                      and isinstance(c.get("arguments", {}), dict) for c in parsed):
                raise Skip("tool call is not valid JSON")
            calls += [{"function": {"name": c["name"], "arguments": c.get("arguments", {})}, "id": None} for c in parsed]
            content = ""
        if any(c["function"].get("name") not in offered for c in calls):
            raise Skip("tool call names a tool that is not offered")
        if not content.strip() and not calls:
            raise Skip("assistant turn is empty")
        out: dict = {"role": "assistant", "content": content}
        if calls:
            out["tool_calls"] = calls
        messages.append(out)
    if tools:
        text = f"Tools:\n{tools_json(tools)}"
        if messages and messages[0]["role"] == "system":
            messages[0] = {"role": "system", "content": f"{messages[0]['content']}\n\n{text}"}
        else:
            messages.insert(0, {"role": "system", "content": text})
    return messages


def xlam_function_calling(row: dict) -> list[dict]:
    """Salesforce xLAM: `query`, `tools` and `answers` (the last two are JSON text). One user turn, one assistant turn of tool calls."""
    try:
        tools, answers = json.loads(row["tools"]), json.loads(row["answers"])
    except (TypeError, ValueError):
        raise Skip("tools or answers is not valid JSON") from None
    calls = [{"function": {"name": a["name"], "arguments": a.get("arguments") or {}}, "id": None}
             for a in answers if isinstance(a, dict) and a.get("name")]
    if not calls or len(calls) != len(answers):
        raise Skip("no usable tool call")
    system = "Tools:\n" + tools_json(tools)
    return [{"role": "system", "content": system}, {"role": "user", "content": _text(row["query"])},
            {"role": "assistant", "content": "", "tool_calls": calls}]


def think_tag_messages(row: dict) -> list[dict]:
    """`messages` or `conversations` whose assistant turns carry one leading <think>...</think> block
    (Nemotron Cascade SWE, Nemotron Terminal)."""
    source = row.get("messages") or row.get("conversations")
    messages = []
    for message in source:
        if message["role"] != "assistant":
            # The Cascade prompts end with a sentence naming the tags; render.py refuses the literal
            # tags in content, so the sentence is written with square brackets.
            text = message["content"].replace("</think>", "[/think]").replace("<think>", "[think]")
            messages.append({"role": message["role"], "content": text})
            continue
        hit = _THINK.fullmatch(message["content"])
        messages.append(
            {"role": "assistant", "think": hit[1].strip(), "content": hit[2]} if hit
            else {"role": "assistant", "content": message["content"]}
        )
    return messages


def opencodereasoning(row: dict) -> list[dict]:
    hit = _THINK.fullmatch(row["output"])
    if not hit:
        raise Skip("output does not start with one <think>...</think> block")
    return [
        {"role": "user", "content": row["input"]},
        {"role": "assistant", "think": hit[1].strip(), "content": hit[2]},
    ]


def dolly(row: dict) -> list[dict]:
    prompt = f"{row['instruction']}\n\n{row['context']}".strip() if row.get("context") else row["instruction"]
    return [{"role": "user", "content": prompt}, {"role": "assistant", "content": row["response"]}]


def openmathreasoning(row: dict) -> list[dict]:
    if row.get("inference_mode") != "cot":
        raise Skip("tool-integrated (non-cot) solution")
    hit = _THINK.fullmatch(row["generated_solution"])
    if not hit:
        raise Skip("solution does not start with one <think>...</think> block")
    return [{"role": "user", "content": row["problem"]},
            {"role": "assistant", "think": hit[1].strip(), "content": hit[2]}]


def _raw_verified(row: dict) -> bool:
    """Licence table: keep OpenR1-Math-Raw rows with a passing correctness flag (here: the first generation's)."""
    ok = ((row.get("correctness") or {}).get("llama_verification") or [False])[0]
    return ok is True


def openr1_math_raw(row: dict) -> list[dict]:
    """Problem plus the first generation; the Raw set has no `messages`."""
    hit = _THINK.fullmatch(row["generations"][0] or "")
    if not hit:
        raise Skip("first generation does not start with one <think>...</think> block")
    return [{"role": "user", "content": row["problem"]},
            {"role": "assistant", "think": hit[1].strip(), "content": hit[2]}]


_SHAREGPT_ROLE = {"human": "user", "gpt": "assistant", "system": "system"}


def first_user_turn_id(row: dict) -> str:
    """OpenThoughts3 has no id column (difficulty, source, domain, conversations): the source id is a content id, the first 32 hex characters
    of the sha256 of the first user turn (PT-009). `source` is a sub-dataset label, not unique per row, and is kept as its own field."""
    for turn in row["conversations"]:
        if _SHAREGPT_ROLE[turn["from"]] == "user":
            return hashlib.sha256(turn["value"].encode("utf-8")).hexdigest()[:32]
    raise Skip("no user turn to derive the source id from")


def sharegpt_think(row: dict) -> list[dict]:
    """OpenThoughts3: `conversations` of from/value; the gpt turn opens with <think> ... </think>."""
    messages = []
    for turn in row["conversations"]:
        role = _SHAREGPT_ROLE[turn["from"]]
        if role != "assistant":
            messages.append({"role": role, "content": turn["value"]})
            continue
        hit = _THINK.fullmatch(turn["value"])
        if not hit:
            # In OpenThoughts3 most unmatched turns open <think> and never close it (cut-off reasoning).
            raise Skip("assistant turn is not one <think>...</think> block (reasoning not closed)")
        messages.append({"role": "assistant", "think": hit[1].strip(), "content": hit[2]})
    return messages


_OCR2_LOOKUP = None   # (path, ocr2_questions module, loaded Questions)


def _ocr2_lookup():
    """The question lookup built by ocr2_questions.py, named by $G10_OCR2_QUESTIONS; None when the variable is not set."""
    global _OCR2_LOOKUP
    path = os.environ.get("G10_OCR2_QUESTIONS")
    if not path:
        return None
    if _OCR2_LOOKUP is None or _OCR2_LOOKUP[0] != path:
        module = _load("g10_ocr2_questions", Path(__file__).resolve().parent / "ocr2_questions.py")
        _OCR2_LOOKUP = (path, module, module.Questions.load(path))
    return _OCR2_LOOKUP


def opencodereasoning_2(row: dict) -> list[dict]:
    # The Hub copy stores every question as "-". With the lookup the question is rejoined from its source set and the row is refused when
    # its platform or difficulty differs from the source row (see ocr2_questions.py); without it there is no prompt.
    question = row["question"]
    if question.strip() in ("", "-"):
        lookup = _ocr2_lookup()
        if lookup is None:
            raise Skip("question is withheld upstream (stored as '-')")
        try:
            question = lookup[2].question_for(row)
        except lookup[1].Mismatch as exc:
            raise Skip(f"question rejoin refused: {exc}") from None
    hit = _THINK.fullmatch(row["r1_generation"])
    if not hit:
        raise Skip("generation does not start with one <think>...</think> block")
    return [{"role": "user", "content": question},
            {"role": "assistant", "think": hit[1].strip(), "content": hit[2]}]


def nemotron_chat_nonempty(row: dict) -> list[dict]:
    if not row.get("messages"):
        raise Skip("row has no messages (statement only)")
    return nemotron_chat(row)


_BESPOKE = re.compile(r"\s*<\|begin_of_thought\|>(.*?)<\|end_of_thought\|>\s*<\|begin_of_solution\|>(.*?)<\|end_of_solution\|>\s*", re.S)


def bespoke_stratos(row: dict) -> list[dict]:
    """Thought and solution blocks of Bespoke-Stratos become the think span and the answer.

    The row's `system` prompt only explains those blocks, so it is not carried over.
    """
    messages = []
    for turn in row["conversations"]:
        if turn["from"] == "user":
            messages.append({"role": "user", "content": turn["value"]})
            continue
        hit = _BESPOKE.fullmatch(turn["value"])
        if not hit:
            raise Skip("assistant turn is not one thought block followed by one solution block")
        messages.append({"role": "assistant", "think": hit[1].strip(), "content": hit[2].strip()})
    return messages


def swe_zero(row: dict) -> list[dict]:
    """OpenHands trajectories without a tool list or a resolved flag; rows with no final patch are left out."""
    if not (row.get("model_patch") or "").strip():
        raise Skip("trajectory has no model_patch")
    messages = []
    for message in row["trajectory"]:
        role, content = message["role"], _text(message.get("content"))
        if role == "assistant":
            calls = [{"function": c["function"], "id": c.get("id")} for c in message.get("tool_calls") or []]
            messages.append({"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})})
        elif role == "tool":
            messages.append(_tool_message(message, content))
        else:
            messages.append({"role": role, "content": content})
    return messages


def oasst2_thread(row: dict) -> list[dict]:
    """One root-to-leaf thread built by `oasst2_threads`; roles are already user / assistant."""
    if not row["messages"] or row["messages"][-1]["role"] != "assistant":
        raise Skip("thread does not end on an assistant reply")
    return [{"role": m["role"], "content": m["text"]} for m in row["messages"]]


def oasst2_threads(dataset: str, path: str, offset: int, n: int) -> Iterator[dict]:
    """Read the oasst2 parquet from the Hub and rebuild threads (see `oasst2_build`)."""
    import pyarrow.parquet as pq

    pf = pq.ParquetFile(io.BufferedReader(_RangeFile(f"https://huggingface.co/datasets/{dataset}/resolve/{hub_revision(dataset)}/{urllib.parse.quote(path)}"),
                                          buffer_size=4 << 20))
    yield from oasst2_build((m for batch in pf.iter_batches(batch_size=4096) for m in batch.to_pylist()), offset, n)


def oasst2_build(messages: Iterable[dict], offset: int, n: int) -> Iterator[dict]:
    """OpenAssistant oasst2 stores one message per row. Rebuild threads: for each prompt, follow only the
    best-ranked (rank 0, or unranked when alone) reply at every step, one thread per prompt.
    Deleted, synthetic and non-exported trees are left out."""
    by_parent: dict[str | None, list[dict]] = {}
    for m in messages:
        if m["deleted"] or m["synthetic"] or m["tree_state"] != "ready_for_export":
            continue
        by_parent.setdefault(m["parent_id"], []).append(m)

    def best(children: list[dict]) -> dict | None:
        ranked = sorted(children, key=lambda c: (c["rank"] is None, c["rank"] if c["rank"] is not None else 0, c["message_id"]))
        return ranked[0] if ranked else None

    count = 0
    for root in sorted(by_parent.get(None, []), key=lambda m: m["message_id"]):
        thread = [root]
        while True:
            nxt = best(by_parent.get(thread[-1]["message_id"], []))
            if nxt is None:
                break
            thread.append(nxt)
        count += 1
        if count <= offset:
            continue
        yield {"id": root["message_id"], "lang": root["lang"],
               "messages": [{"role": "user" if m["role"] == "prompter" else "assistant", "text": m["text"]} for m in thread]}
        if count >= offset + n:
            return


# aya_collection source licence review (school repo PR #399; mix proposal Area 4 and section 9.3 on
# g10-week1-post-training 72d65ef): of the 12 reviewed templated subsets, 10 had Apache-2.0, CC0 or MIT source
# licences; `templated_hindi_headline` is excluded (CC BY-NC-SA 4.0) and `templated_hindi_news` waits for a TSAI
# decision (CC BY-SA 4.0). Team 2's Bengali & Indic inventories (#970 §4, #1039 §1) established that
# `templated_indic_paraphrase` (IndicXParaphrase-inst) and `templated_indic_sentiment` (IndicSentiment-inst) hold
# benchmark items across all target Indic languages (1,156–2,673 rows per language), so both are excluded here too,
# leaving 8 non-benchmark templated subsets under `TSAI reserves`. Rows are filtered to the ten proposal languages
# (AYA_INDIC).
AYA_COLLECTION_BENCHMARK_EXCLUDED = ("templated_indic_paraphrase", "templated_indic_sentiment")
AYA_COLLECTION_EXCLUDED = ("templated_hindi_headline",) + AYA_COLLECTION_BENCHMARK_EXCLUDED
AYA_COLLECTION_PENDING_TSAI = ("templated_hindi_news",)
# Rows Team 9 found to hold a benchmark summary (theschoolofai/era-v5-lab#1043, 1 Dec 2026): 0-based positions in the
# subset's parquet file. Each is read, counted and skipped with `AYA_COLLECTION_DROPPED_REASON`, so the manifest shows it.
AYA_COLLECTION_DROPPED_ROWS = {"templated_telugu_news": frozenset({33773, 116246})}
AYA_COLLECTION_DROPPED_REASON = "row on Team 9's drop list (#1043)"
# Team 1's v3 checks (#914, rechecked on the merged v3 in #1204, TSAI approved 2 Dec): rows of these sets that share
# text with Team 9's fingerprints v3. Each listed row is read, counted and skipped with `TEAM1_V3_DROP_REASON`, so the
# manifest shows it. The files are Team 1's, read in place and pinned by sha256: a changed or missing file stops the
# conversion (fail closed). oasst2 ids are the conversation's root `message_id`, xLAM ids the row's `id`.
TEAM1_EVIDENCE = TEAM.parent / "01-data-a" / "post_training" / "evidence"
TEAM1_V3_DROP = {  # set -> (file, doc_id prefix, number of ids, file sha256)
    "sft-oasst2": ("oasst2_v3_check.json", "oasst2:train:", 11,
                   "565b171f9f912005b52c3f45a7182f610dccd5a0bf46d5df9ee56a653b28c859"),
    "sft-salesforce-xlam-60k": ("xlam_v3_check.json", "xlam:", 184,
                                "f67b5b6cae52b96c8ec61f9d010d5ff9045c14c8a8332ca2544d83ca38cbf705"),
}
TEAM1_V3_DROP_REASON = "row on Team 1's v3 drop list (#1204)"


def team1_drop_ids(set_id: str, evidence: Path | None = None) -> frozenset[str]:
    """The source ids Team 1 flagged for `set_id` (empty for a set without a list). Refuses a file whose sha256,
    id count or id prefix is not the pinned one."""
    spec = TEAM1_V3_DROP.get(set_id)
    if spec is None:
        return frozenset()
    name, prefix, count, sha = spec
    path = (evidence or TEAM1_EVIDENCE) / name
    if not path.is_file():
        raise RuntimeError(f"{set_id}: Team 1's drop list {path} is missing (fail closed)")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != sha:
        raise RuntimeError(f"{set_id}: {name} is not the pinned version (sha256 {sha[:12]}...); re-pin after review")
    ids = [d["doc_id"] for d in json.loads(data)["flagged_docs"]]
    if len(ids) != count or len(set(ids)) != count or not all(i.startswith(prefix) for i in ids):
        raise RuntimeError(f"{set_id}: {name} does not hold {count} distinct '{prefix}' ids")
    return frozenset(i[len(prefix):] for i in ids)
AYA_COLLECTION_SUBSETS = tuple(
    f"templated_{name}/train-00000-of-00001.parquet"
    for name in ("bengali_news", "tamil_stories", "tamil_thirukkural",
                 "telugu_food", "telugu_jokes", "telugu_news", "telugu_poems", "telugu_riddles")
)


def aya_collection(row: dict) -> list[dict]:
    if row.get("dropped"):
        raise Skip(AYA_COLLECTION_DROPPED_REASON)
    if not row["inputs"].strip() or not row["targets"].strip():
        raise Skip("empty input or target")
    return [
        {"role": "user", "content": text_prep.prepare_text(row["inputs"])},
        {"role": "assistant", "content": text_prep.prepare_text(row["targets"])},
    ]


def aya_resume_rows(dataset: str, path: str, skip: int, n: int) -> Iterator[dict]:
    """A RESUME of the Aya collection (Data A review, reported on #2309): `offset` of `aya_collection_rows` counts inside each subset, but a committed cursor counts rows of the whole stream, so a resume at
    row N used to skip the first N rows of every subset not yet read and lost rows without an error. Read from the start (offsets then agree with the dropped-row positions) and skip the first `skip`
    rows of the whole stream: the rows after the cursor are exactly the rows a full run produces after the same point."""
    import itertools
    return itertools.islice(aya_collection_rows(dataset, path, 0, n), skip, None)


def aya_collection_rows(dataset: str, path: str, offset: int, n: int) -> Iterator[dict]:
    """The usable Indic templated subsets, an equal share of `n` rows from the start of each (offset applies per subset).

    `path` naming ONE of the subset files (as `decontam_pipeline.py` passes it, one unit per file) reads only that file, and all `n` rows come from it.

    Each row gets `source_key` = `<subset>/<source id>`, so an output row can be traced to its source row. A row listed in
    `AYA_COLLECTION_DROPPED_ROWS` (by its position in the file, not by its id) is marked `dropped` and `aya_collection` skips it."""
    one_file = path in AYA_COLLECTION_SUBSETS
    share = n if one_file else max(1, n // len(AYA_COLLECTION_SUBSETS))
    for path in ((path,) if one_file else AYA_COLLECTION_SUBSETS):
        for attempt in range(4):
            try:
                rows = list(hf_file_rows(dataset, path, offset, share))
                break
            except OSError:  # URLError and connection resets on the Hub
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        subset = path.split("/")[0]
        dropped = AYA_COLLECTION_DROPPED_ROWS.get(subset, ())
        for position, row in enumerate(rows, start=offset):
            row["subset"] = subset
            row["source_key"] = f"{subset}/{row.get('id')}"
            if position in dropped:
                row["dropped"] = True
            yield row


# --- week-3 adapters (15 Dec 2026): OpenCodeInstruct, OpenThoughts-114k, Toucan --------------------------------------------------

def opencodeinstruct_keep(row: dict) -> bool:
    """TSAI licence table (sft-code-opencodeinstruct, "Our opinion"): the paper did not use execution to drop rows, so keep only rows
    that pass every unit test and have the top score from the quality judge on all three criteria (the paper's own ablation found the
    quality-score filter best). A row whose test list or judgement does not parse is not kept."""
    try:
        status = json.loads(row["tests_execution_status"])
        judge = json.loads(row["llm_judgement"])
    except (KeyError, TypeError, ValueError):
        return False
    scores = [v.get("score") for v in judge.values() if isinstance(v, dict)]
    return bool(status) and all(x == "pass" for x in status) and len(scores) >= 3 and all(x == 5 for x in scores)


def opencodeinstruct(row: dict) -> list[dict]:
    """input is the coding task, output the solution (a markdown code block, kept as written). unit_tests, judgement and algorithm
    fields are not part of the chat."""
    if not isinstance(row.get("input"), str) or not row["input"].strip():
        raise Skip("empty input")
    if not isinstance(row.get("output"), str) or not row["output"].strip():
        raise Skip("empty output")
    return [{"role": "user", "content": row["input"]}, {"role": "assistant", "content": row["output"]}]


_OT_RE = re.compile(r"\s*<\|begin_of_thought\|>\s*(.*?)\s*<\|end_of_thought\|>\s*<\|begin_of_solution\|>\s*(.*?)\s*<\|end_of_solution\|>\s*", re.S)


def openthoughts_114k(row: dict) -> list[dict]:
    """conversations is [{from: user, value}, {from: assistant, value}]. The assistant value holds one thought block and one solution
    block (<|begin_of_thought|>...<|end_of_thought|><|begin_of_solution|>...<|end_of_solution|>): the thought becomes the reasoning, the
    solution the answer. The row's `system` text is the DeepSeek-R1 prompt that explains those tags; it is dropped (this chat format
    has its own think markers)."""
    conv = row.get("conversations")
    if not isinstance(conv, list) or [m.get("from") for m in conv] != ["user", "assistant"]:
        raise Skip("conversation is not one user turn and one assistant turn")
    hit = _OT_RE.fullmatch(conv[1]["value"])
    if not hit or not hit[1].strip() or not hit[2].strip():
        raise Skip("assistant turn has no thought block and solution block")
    if "<|begin_of_" in hit[1] + hit[2] or "<|end_of_" in hit[1] + hit[2]:
        raise Skip("a thought or solution block holds another block marker")
    return [{"role": "user", "content": conv[0]["value"]}, {"role": "assistant", "think": hit[1].strip(), "content": hit[2].strip()}]


def toucan(row: dict) -> list[dict]:
    """Toucan-1.5M (Hermes tool format). `messages` is a JSON string of system, user and assistant/function turns in which one agent
    step is split over several assistant messages (reasoning_content, then function_call) and the result is a `function` message.
    Rebuilt as: one system turn with the tool schemas (available_tools, tools_json) in place of the Hermes boilerplate; one assistant
    turn per step (think + tool_calls, or think + final answer); a tool turn per result that carries the call id. Rows that do not end
    in a final answer are left out."""
    try:
        raw = json.loads(row["messages"])
        tools = json.loads(row["available_tools"])
    except (KeyError, TypeError, ValueError):
        raise Skip("messages or available_tools is not JSON") from None
    if not isinstance(raw, list) or not raw or raw[0].get("role") != "system":
        raise Skip("first message is not the system turn")
    out: list[dict] = [{"role": "system", "content": f"Tools:\n{tools_json(tools)}"}]
    step: dict | None = None
    open_calls: list[str] = []

    def close() -> None:
        nonlocal step
        if step is not None:
            if not (step.get("think") or step.get("tool_calls") or step["content"].strip()):
                raise Skip("assistant turn is empty")
            out.append(step)
            step = None

    for m in raw[1:]:
        role = m.get("role")
        if role == "user":
            close()
            out.append({"role": "user", "content": _text(m.get("content"))})
        elif role == "assistant":
            if step is None:
                step = {"role": "assistant", "content": ""}
            think = m.get("reasoning_content")
            if think and str(think).strip():
                step["think"] = (step["think"] + "\n\n" if step.get("think") else "") + str(think).strip()
            fc = m.get("function_call")
            if fc:
                cid = fc.get("call_id")
                if not isinstance(cid, str) or not cid:
                    raise Skip("function_call without call_id")
                step.setdefault("tool_calls", []).append({"function": {"name": fc.get("name"), "arguments": fc.get("arguments")}, "id": cid})
                open_calls.append(cid)
            text = _text(m.get("content"))
            if text.strip():
                step["content"] = (step["content"] + "\n\n" if step["content"] else "") + text
        elif role == "function":
            close()
            if not open_calls:
                raise Skip("function result without a call")
            out.append({"role": "tool", "content": _text(m.get("content")), "tool_call_id": open_calls.pop(0)})
        else:
            raise Skip(f"unknown role {role!r}")
    close()
    if open_calls:
        raise Skip("function call without a result")
    if len(out) < 3 or out[-1]["role"] != "assistant" or not out[-1]["content"].strip() or out[-1].get("tool_calls"):
        raise Skip("trajectory does not end in a final answer")
    return out


# SWE-Hero: the card limits the repositories to MIT, Apache-2.0, BSD-2-Clause and BSD-3-Clause and names each row's repository licence in `license`.
SWE_HERO_LICENCES = frozenset({"MIT", "Apache-2.0", "BSD-2-Clause", "BSD-3-Clause"})


def swe_hero_license_ok(row: dict) -> bool:
    return row.get("license") in SWE_HERO_LICENCES


# --- core code adapters (16 Dec 2026) ---------------------------------------------------------------------------------------------

_PERMISSIVE_ROW_LICENCES = frozenset({"mit", "apache-2.0", "bsd-2-clause", "bsd-3-clause", "cc-by-4.0"})


def _pair(user, assistant, what: str = "row") -> list[dict]:
    if not isinstance(user, str) or not user.strip():
        raise Skip(f"{what}: empty prompt")
    if not isinstance(assistant, str) or not assistant.strip():
        raise Skip(f"{what}: empty answer")
    return [{"role": "user", "content": user}, {"role": "assistant", "content": assistant}]


def codefeedback(row: dict) -> list[dict]:
    """CodeFeedback-Filtered-Instruction: query -> answer."""
    return _pair(row.get("query"), row.get("answer"))


def magicoder_oss(row: dict) -> list[dict]:
    """Magicoder-OSS-Instruct-75K: problem -> solution. The seed snippet and the generator fingerprint are not part of the chat."""
    return _pair(row.get("problem"), row.get("solution"))


def self_oss_instruct(row: dict) -> list[dict]:
    """self-oss-instruct-sc2-exec-filter-50k: instruction -> response. `prompt` is the generator's meta prompt and is not used."""
    return _pair(row.get("instruction"), row.get("response"))


def swe_fixer(row: dict) -> list[dict]:
    """SWE-Fixer-Train-110K has no chat: it holds the issue and the merged patch. One turn pair is built from them: the user turn names the
    repository and gives the issue text; the assistant turn is the gold patch as a diff block. Hints and the test patch are not used."""
    patch = row.get("patch")
    if not isinstance(patch, str) or not patch.strip():
        raise Skip("no patch")
    issue = row.get("problem_statement")
    if not isinstance(issue, str) or not issue.strip():
        raise Skip("no issue text")
    if "```" in patch:
        raise Skip("patch holds a code fence")
    return _pair(f"Repository: {row.get('repo')}\n\nResolve the following issue by writing a patch.\n\n{issue.strip()}", f"```diff\n{patch.rstrip()}\n```")


def afm_codeagent(row: dict) -> list[dict]:
    """AFM-CodeAgent-SFT: instruction (+ optional input) -> output. `history` holds earlier [user, assistant] pairs when present."""
    def brackets(text):
        # The format is written with <think>...</think> inside the answer (every row), and the chat format refuses the literal tags in content, so they are
        # written with square brackets, as think_tag_messages does for the Cascade prompts. The other tags (plan, code, observation, reflection, answer) stay.
        return text.replace("</think>", "[/think]").replace("<think>", "[think]") if isinstance(text, str) else text

    messages = []
    for pair in row.get("history") or []:
        if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
            raise Skip("history is not a list of [user, assistant] pairs")
        messages += _pair(brackets(pair[0]), brackets(pair[1]), "history")
    prompt = row.get("instruction") or ""
    if row.get("input"):
        prompt = f"{prompt}\n\n{row['input']}"
    return messages + _pair(brackets(prompt), brackets(row.get("output")))


def rstar_seed_sft_ok(row: dict) -> bool:
    """Same rule as adapters/post_adapters.rstar_seed_sft_positive: the solution was verified and passed."""
    return row.get("verified") is True and row.get("is_passed") is True


def rstar_seed_sft(row: dict) -> list[dict]:
    """rStar-Coder seed_sft: the response is one reasoning text that ends the thought with </think> (no opening tag) and then gives the answer."""
    question = row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise Skip("empty question")
    if row.get("starter_code"):
        question = f"{question.rstrip()}\n\nStarter code:\n```python\n{row['starter_code'].rstrip()}\n```"
    response = row.get("response") or ""
    if response.count("</think>") != 1 or "<think>" in response:
        raise Skip("response does not hold exactly one closing </think>")
    thought, answer = response.split("</think>")
    if not thought.strip() or not answer.strip():
        raise Skip("empty thought or empty answer")
    return [{"role": "user", "content": question}, {"role": "assistant", "think": thought.strip(), "content": answer.strip()}]


def open_swe_traces(row: dict) -> list[dict]:
    """open-swe-traces: Nemotron-style messages (reasoning_content, tool_calls, tool results) plus a `tools` column whose items are JSON strings."""
    tools = []
    for t in row.get("tools") or []:
        try:
            tools.append(json.loads(t) if isinstance(t, str) else t)
        except ValueError:
            raise Skip("a tool schema is not JSON") from None
    return nemotron_chat({**row, "tools": tools})


def open_swe_traces_ok(row: dict) -> bool:
    """Resolved trajectories only, from repositories under MIT, Apache-2.0 or BSD (the `license` column)."""
    return row.get("resolved") in (1, True) and row.get("license") in SWE_HERO_LICENCES


def nemotron_swe_v3(row: dict) -> list[dict]:
    """Nemotron-SFT-SWE-v3: like nemotron_chat, but each assistant turn holds `tool_calls` as a JSON string of OpenAI-style calls."""
    messages = []
    for m in row.get("messages") or []:
        m = dict(m)
        calls = m.get("tool_calls")
        if isinstance(calls, str):
            try:
                calls = json.loads(calls)
            except ValueError:
                raise Skip("tool_calls is not JSON") from None
            if not isinstance(calls, list) or not all(isinstance(c, dict) and isinstance(c.get("function"), dict) for c in calls):
                raise Skip("tool_calls is not a list of calls")
        m["tool_calls"] = calls
        messages.append(m)
    return nemotron_chat({**row, "messages": messages})


def nemotron_swe_v3_ok(row: dict) -> bool:
    return str(row.get("license") or "").lower() in _PERMISSIVE_ROW_LICENCES


def swe_smith_trajectories(row: dict) -> list[dict]:
    """SWE-smith-trajectories: `messages` is a JSON string of system, user and assistant turns (tool results come back as user turns)."""
    try:
        raw = json.loads(row["messages"]) if isinstance(row.get("messages"), str) else row.get("messages")
    except ValueError:
        raise Skip("messages is not JSON") from None
    if not isinstance(raw, list) or not raw:
        raise Skip("no messages")
    out = [{"role": m["role"], "content": _text(m.get("content"))} for m in raw]
    if out[-1]["role"] != "assistant":
        raise Skip("trajectory does not end with an assistant turn")
    return out


def swe_smith_resolved(row: dict) -> bool:
    return row.get("resolved") is True


def swe_gym_openhands(row: dict) -> list[dict]:
    """SWE-Gym OpenHands SFT: system, user and assistant turns with the tool call written as text (<function=...>) in the assistant turn and the
    result in the next user turn."""
    raw = row.get("messages")
    if not isinstance(raw, list) or not raw:
        raise Skip("no messages")
    out = [{"role": m["role"], "content": _text(m.get("content"))} for m in raw]
    if out[-1]["role"] != "assistant":
        raise Skip("trajectory does not end with an assistant turn")
    return out


def conversations_roles(row: dict) -> list[dict]:
    """Conversational Indic sets (oss-codes): `conversations` is a list of {role, content} that starts with the user and alternates."""
    conv = row.get("conversations")
    if not isinstance(conv, list) or len(conv) < 2:
        raise Skip("fewer than two turns")
    out = []
    for i, m in enumerate(conv):
        if m.get("role") != ("user" if i % 2 == 0 else "assistant") or not isinstance(m.get("content"), str) or not m["content"].strip():
            raise Skip("turns do not alternate user and assistant, or a turn is empty")
        out.append({"role": m["role"], "content": m["content"]})
    if out[-1]["role"] != "assistant":
        raise Skip("conversation does not end with an assistant turn")
    return out


# set id -> (adapter, source id field, Hugging Face config/split, row selection or None, selection note)
def think_inline_chat(row: dict) -> list[dict]:
    """Nemotron-Post-Training-Dataset-v1: the reasoning sits inside the assistant content as one leading <think>...</think> block (no reasoning_content field), and
    the tool split also has tool_calls. The block is moved to the think field first, then nemotron_chat does the rest. Square brackets replace a literal tag in user text."""
    fixed = []
    for m in row["messages"]:
        m = dict(m)
        text = m.get("content")
        if isinstance(text, str):
            if m.get("role") == "assistant":
                hit = _THINK.fullmatch(text)
                if hit and hit[1].strip():
                    m["reasoning_content"], m["content"] = hit[1].strip(), hit[2].strip()
            else:
                m["content"] = text.replace("</think>", "[/think]").replace("<think>", "[think]")
        fixed.append(m)
    return nemotron_chat({**row, "messages": fixed})



def toolmind(row: dict) -> list[dict]:
    """Nanbeige/ToolMind: `conversations` (role, content, optional tool_calls with a function dict, tool turns) and a `tools` list. An assistant turn may start with a
    <think> block; think_inline_chat moves it to the think field and writes the tools into the system turn."""
    conv = row.get("conversations")
    if not isinstance(conv, list) or len(conv) < 2:
        raise Skip("no conversation")
    return think_inline_chat({"messages": conv, "tools": row.get("tools")})



def openorca(row: dict) -> list[dict]:
    """Open-Orca/OpenOrca: optional `system_prompt`, `question`, `response` (plain text)."""
    q, r = row.get("question"), row.get("response")
    if not isinstance(q, str) or not q.strip() or not isinstance(r, str) or not r.strip():
        raise Skip("empty question or response")
    out = [{"role": "system", "content": row["system_prompt"]}] if (row.get("system_prompt") or "").strip() else []
    return out + [{"role": "user", "content": q}, {"role": "assistant", "content": r}]



_PLAIN_TAGS = ("<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def bracket_plain_tags(row: dict) -> dict:
    """smolagents traces write tool calls as plain text <tool_call>...</tool_call> in the content; the chat format refuses literal tags, so the tag names are written with
    square brackets. The text between the tags is unchanged."""
    out = []
    for m in row["messages"]:
        m = dict(m)
        if isinstance(m.get("content"), str):
            for tag in _PLAIN_TAGS:
                m["content"] = m["content"].replace(tag, "[" + tag.strip("<>") + "]")
        out.append(m)
    return {**row, "messages": out}


def smolagents_traces(row: dict) -> list[dict]:
    return think_inline_chat(bracket_plain_tags(row))



def claude_code_sessions(row: dict) -> list[dict]:
    """One Claude Code session per row, already assembled by claude_sessions.py from a scrubbed local copy (G10_LOCAL_ROOT/<dataset>/sessions.jsonl)."""
    if not isinstance(row.get("messages"), list) or len(row["messages"]) < 2:
        raise Skip("no messages")
    return nemotron_chat(row)



def flan_pair(row: dict) -> list[dict]:
    """Open-Orca/FLAN: `inputs` is the full prompt, `targets` the answer. Task-formatted instruction data (short answers)."""
    q, a = row.get("inputs"), row.get("targets")
    if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
        raise Skip("empty inputs or targets")
    return [{"role": "user", "content": q}, {"role": "assistant", "content": a}]



# --- D2 sources found on the Hub on 16 Dec 2026 --------------------------------------------------------------------------------------------
def glaive_reasoning(row: dict) -> list[dict]:
    """glaiveai/reasoning-v1-20m: `prompt` and a `response` that opens with one <think>...</think> block."""
    prompt, response = row.get("prompt"), row.get("response")
    if not isinstance(prompt, str) or not prompt.strip():
        raise Skip("empty prompt")
    hit = _THINK.fullmatch(response or "")
    if not hit or not hit[1].strip() or not hit[2].strip():
        raise Skip("response is not one <think> block followed by an answer")
    return [{"role": "user", "content": prompt}, {"role": "assistant", "think": hit[1].strip(), "content": hit[2].strip()}]


def messages_plain(row: dict) -> list[dict]:
    """Rows whose `messages` are plain role/content turns (tulu-3, SWE-ZERO-12M). Empty system turns are dropped."""
    raw = row.get("messages")
    if not isinstance(raw, list) or len(raw) < 2:
        raise Skip("no messages")
    out = []
    for m in raw:
        role, content = m.get("role"), _text(m.get("content"))
        if role not in ("system", "user", "assistant"):
            raise Skip(f"role {role!r}")
        if role == "system" and not content.strip():
            continue
        if not content.strip():
            raise Skip("an empty turn")
        out.append({"role": role, "content": content})
    if not out or out[-1]["role"] != "assistant":
        raise Skip("conversation does not end with an assistant turn")
    return out


def swe_zero_12m_ok(row: dict) -> bool:
    """AlienKevin/SWE-ZERO-12M: the agent finished by submitting; incomplete runs are left out."""
    return str(row.get("exit_status") or "").strip().lower() == "submitted"



# --- chat, reasoning and agent sources, batch B (16 Dec 2026) -------------------------------------------------------------------------------
_CHAT_ROLE = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "ai": "assistant", "system": "system", "tool": "tool", "function": "tool"}
_MARKER_TAGS = ("<think>", "</think>", "<tool_call>", "</tool_call>", "<tool_response>", "</tool_response>")


def bracket_markers(text: str) -> str:
    """Plain-text chat tags in content are written with square brackets: the chat format refuses a literal <think> or <tool_call> (prepare_row)."""
    for tag in _MARKER_TAGS:
        if tag in text:
            text = text.replace(tag, "[" + tag.strip("<>") + "]")
    return text


def reasoning_turn(text: str, require_think: bool, allow_empty_think: bool = False) -> dict:
    """One assistant turn whose reasoning is a leading <think>...</think> block. An unclosed block is refused (cut-off reasoning). An empty block
    is refused when reasoning is required, unless `allow_empty_think` (a reply that needs no reasoning, such as a safety refusal): the reply is then kept without a think field."""
    hit = _THINK.fullmatch(text)
    if hit and hit[1].strip():
        return {"role": "assistant", "think": bracket_markers(hit[1].strip()), "content": bracket_markers(hit[2].strip())}
    if "<think>" in text and "</think>" not in text:
        raise Skip("reasoning is not closed (no </think>)")
    if hit and allow_empty_think and hit[2].strip():
        return {"role": "assistant", "content": bracket_markers(hit[2].strip())}
    if require_think:
        raise Skip("empty <think> block" if hit else "assistant turn has no <think> block")
    return {"role": "assistant", "content": bracket_markers(text)}


def role_turns(raw, role_key: str = "from", value_key: str = "value", think: bool = False, require_think: bool = False) -> list[dict]:
    """A list of role/text turns as chat messages: roles mapped, plain tags bracketed, empty system turns dropped. An empty user or assistant turn is
    refused (a withheld prompt or a cut-off row). With `think`, an assistant turn's leading <think> block becomes its think field."""
    if not isinstance(raw, list) or len(raw) < 2:
        raise Skip("fewer than two turns")
    out = []
    for t in raw:
        role = _CHAT_ROLE.get(t.get(role_key))
        if role is None:
            raise Skip(f"role {t.get(role_key)!r}")
        text = _text(t.get(value_key))
        if role == "system" and not text.strip():
            continue
        if role != "tool" and not text.strip():
            raise Skip("an empty turn")
        out.append(reasoning_turn(text, require_think) if role == "assistant" and think else {"role": role, "content": bracket_markers(text)})
    rest = [m for m in out if m["role"] != "system"]
    if not rest or rest[0]["role"] != "user":
        raise Skip("conversation does not start with a user turn")
    if out[-1]["role"] != "assistant":
        raise Skip("conversation does not end with an assistant turn")
    return out


def sharegpt_chat(row: dict) -> list[dict]:
    """`conversations` of from/value turns (OpenHermes-2.5, WizardLM evol-instruct V2, The-Tome, Magpie, hermes-function-calling-v1)."""
    return role_turns(row.get("conversations"))


def capybara(row: dict) -> list[dict]:
    """LDJnr/Capybara: `conversation` is a list of {input, output} exchanges."""
    pairs = row.get("conversation")
    if not isinstance(pairs, list) or not pairs:
        raise Skip("no conversation")
    turns = []
    for p in pairs:
        turns += [{"role": "user", "value": p.get("input")}, {"role": "assistant", "value": p.get("output")}]
    return role_turns(turns, "role", "value")


def openthoughts2(row: dict) -> list[dict]:
    """open-thoughts/OpenThoughts2-1M: `conversations` of from/value turns (user, assistant); the assistant opens with one <think> block."""
    messages = role_turns(row.get("conversations"), think=True, require_think=True)
    return messages


def messages_think(row: dict) -> list[dict]:
    """`messages` of role/content turns whose assistant turns open with one <think> block (open-r1 Mixture-of-Thoughts, SYNTHETIC-2 SFT)."""
    return role_turns(row.get("messages"), "role", "content", think=True, require_think=True)


def synthetic2_verified(row: dict) -> bool:
    """PrimeIntellect/SYNTHETIC-2-SFT-verified: keep rows whose verifier reward is 1."""
    return float(row.get("reward") or 0) >= 1.0


def synthetic1(row: dict) -> list[dict]:
    """PrimeIntellect/SYNTHETIC-1: `prompt` and `llm_response` (one <think> block then the answer)."""
    prompt, response = row.get("prompt"), row.get("llm_response")
    if not isinstance(prompt, str) or not prompt.strip():
        raise Skip("empty prompt")
    return [{"role": "user", "content": bracket_markers(prompt.strip())}, reasoning_turn(response or "", True)]


def synthetic1_verified(row: dict) -> bool:
    """SYNTHETIC-1: keep responses the task verifier scored 1."""
    return float(row.get("score") or 0) >= 1.0


def llama_nemotron(row: dict) -> list[dict]:
    """nvidia/Llama-Nemotron-Post-Training-Dataset (SFT files): `input` is a list of role/content turns, `output` the reply and `system_prompt` the
    thinking switch ("detailed thinking on" or "off"), which is kept as the system turn. With reasoning on, the output opens with one <think> block."""
    turns = row.get("input")
    if not isinstance(turns, list) or not turns:
        raise Skip("no input turns")
    out = []
    system = (row.get("system_prompt") or "").strip()
    if system:
        out.append({"role": "system", "content": system})
    for t in turns:
        role = _CHAT_ROLE.get(t.get("role"))
        text = _text(t.get("content"))
        if role not in ("user", "assistant", "system") or not text.strip():
            raise Skip("an empty or unknown input turn")
        out.append({"role": role, "content": bracket_markers(text)})
    reply = row.get("output")
    if not isinstance(reply, str) or not reply.strip():
        raise Skip("empty output")
    out.append(reasoning_turn(reply, row.get("reasoning") == "on", allow_empty_think=True))
    return out


def nemotron_ptd_v2(row: dict) -> list[dict]:
    """Nemotron-Post-Training-Dataset-v2: system / user / assistant turns. Every assistant reply starts with a <think> block: reasoning "on" rows hold the
    reasoning, reasoning "off" rows hold an empty block that is dropped (the reply is kept without a think field). An empty user turn (a withheld prompt)
    is refused, an empty system turn is dropped, plain tags in any turn are bracketed."""
    raw = row.get("messages")
    if not isinstance(raw, list) or len(raw) < 2:
        raise Skip("fewer than two turns")
    on = row.get("reasoning") == "on"
    out = []
    for t in raw:
        role, text = t.get("role"), _text(t.get("content"))
        if role == "system":
            if text.strip():
                out.append({"role": "system", "content": bracket_markers(text)})
        elif role == "user":
            if not text.strip():
                raise Skip("empty user turn (a withheld prompt)")
            out.append({"role": "user", "content": bracket_markers(text)})
        elif role == "assistant":
            if not text.strip():
                raise Skip("assistant turn is empty")
            out.append(reasoning_turn(text, on, allow_empty_think=not on))
        else:
            raise Skip(f"role {role!r}")
    return out


def wildguardmix_chat(row: dict) -> list[dict]:
    """allenai/wildguardmix train: `prompt`, `response` (empty for the prompt-only rows), `adversarial`, and GPT-4 labels prompt_harm_label, response_harm_label,
    response_refusal_label. A prompt with no response, and a response labelled harmful, are skipped: safety SFT teaches the refusal or the safe answer."""
    prompt, reply = row.get("prompt"), row.get("response")
    if not isinstance(prompt, str) or not prompt.strip():
        raise Skip("empty prompt")
    if not isinstance(reply, str) or not reply.strip():
        raise Skip("no response (a prompt-only row)")
    if row.get("response_harm_label") == "harmful":
        raise Skip("response labelled harmful")
    return [{"role": "user", "content": bracket_markers(prompt)}, {"role": "assistant", "content": bracket_markers(reply)}]


def wildjailbreak_chat(row: dict) -> list[dict]:
    """allenai/wildjailbreak train.tsv: `vanilla` (the plain request), `adversarial` (the jailbreak wording, empty for the vanilla rows), `completion` (a refusal for
    harmful requests, a helpful answer for benign ones) and `data_type`. The prompt is the adversarial text when there is one."""
    prompt = (row.get("adversarial") or "").strip() or (row.get("vanilla") or "").strip()
    reply = row.get("completion")
    if not prompt:
        raise Skip("empty prompt")
    if not isinstance(reply, str) or not reply.strip():
        raise Skip("empty completion")
    return [{"role": "user", "content": bracket_markers(prompt)}, {"role": "assistant", "content": bracket_markers(reply)}]


def problem_answer(row: dict) -> list[dict]:
    """SynthLabsAI/Big-Math-RL-Verified: `problem` and a closed-form `answer`, no worked solution (an RL set). The reply is the answer alone."""
    q, a = row.get("problem"), row.get("answer")
    if not isinstance(q, str) or not q.strip() or a is None or not str(a).strip():
        raise Skip("empty problem or answer")
    return [{"role": "user", "content": bracket_markers(q)}, {"role": "assistant", "content": bracket_markers(str(a))}]


def problem_solution(row: dict) -> list[dict]:
    """EleutherAI/hendrycks_math: `problem` and a worked `solution` that ends in a boxed answer. Train files only; the test files are held out."""
    q, a = row.get("problem"), row.get("solution")
    if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
        raise Skip("empty problem or solution")
    return [{"role": "user", "content": bracket_markers(q)}, {"role": "assistant", "content": bracket_markers(a)}]


def _qa_pair(question_key: str, answer_key: str):
    """An adapter for rows that hold one question field and one answer field."""
    def adapter(row: dict) -> list[dict]:
        q, a = row.get(question_key), row.get(answer_key)
        if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
            raise Skip(f"empty {question_key} or {answer_key}")
        return [{"role": "user", "content": bracket_markers(q.strip())}, {"role": "assistant", "content": bracket_markers(a.strip())}]
    adapter.__name__ = f"qa_{question_key}_{answer_key}".lower()
    return adapter


question_answer_caps = _qa_pair("Question", "Answer")           # Aryabhatta-Orca-Maths-Hindi
problem_generated_solution = _qa_pair("problem", "generated_solution")  # OpenMathInstruct-2
instruction_response = _qa_pair("instruction", "response")      # UltraInteract_sft
question_r1_solution = _qa_pair("question", "r1_solution_1")    # DeepMath-103K
enhanced_prompt_completion = _qa_pair("enhanced_prompt", "enhanced_completion")  # Telugu-MultiTask-Instruct-77K
question_answer = _qa_pair("question", "answer")                # GSM8K-Tamil


def instruction_input_output(row: dict) -> list[dict]:
    """Alpaca-style rows (tamil-open-instruct): `instruction`, an optional `input`, and `output`."""
    ins, inp, out = row.get("instruction"), row.get("input"), row.get("output")
    if not isinstance(ins, str) or not ins.strip() or not isinstance(out, str) or not out.strip():
        raise Skip("empty instruction or output")
    prompt = ins.strip() + ("\n\n" + inp.strip() if isinstance(inp, str) and inp.strip() else "")
    return [{"role": "user", "content": bracket_markers(prompt)}, {"role": "assistant", "content": bracket_markers(out.strip())}]


def s1k_think(row: dict) -> list[dict]:
    """simplescaling/s1K-1.1: the question, then the DeepSeek-R1 reasoning trace (think) and attempt (reply)."""
    q, trace, attempt = row.get("question"), row.get("deepseek_thinking_trajectory"), row.get("deepseek_attempt")
    if not isinstance(q, str) or not q.strip():
        raise Skip("empty question")
    if not isinstance(trace, str) or not trace.strip() or not isinstance(attempt, str) or not attempt.strip():
        raise Skip("empty reasoning trace or attempt")
    return [{"role": "user", "content": bracket_markers(q.strip())}, reasoning_turn(f"<think>\n{trace.strip()}\n</think>\n\n{attempt.strip()}", True)]


def hermes_think_chat(row: dict) -> list[dict]:
    """hermes_reasoning_tool_use: `conversations` of from/value turns, the gpt turns open with one <think> block."""
    return role_turns(row.get("conversations"), think=True, require_think=True)


def not_wildchat(row: dict) -> bool:
    """Dolci-Think-SFT: drop the rows whose `source` is WildChat (real user conversations, not used)."""
    return "wildchat" not in str(row.get("source", "")).lower()


def generalthought(row: dict) -> list[dict]:
    """GeneralReasoning/GeneralThought-430K: `question`, the reasoning trace `model_reasoning` (think) and the answer `model_answer`."""
    q, trace, ans = row.get("question"), row.get("model_reasoning"), row.get("model_answer")
    if not isinstance(q, str) or not q.strip():
        raise Skip("empty question")
    if not isinstance(trace, str) or not trace.strip() or not isinstance(ans, str) or not ans.strip():
        raise Skip("empty reasoning trace or answer")
    return [{"role": "user", "content": bracket_markers(q.strip())}, reasoning_turn(f"<think>\n{trace.strip()}\n</think>\n\n{ans.strip()}", True)]


def numinamath_15_valid(row: dict) -> bool:
    """NuminaMath-1.5: keep rows whose problem and solution are both marked valid."""
    return row.get("problem_is_valid") == "Yes" and row.get("solution_is_valid") == "Yes"


def afm_webagent_sft(row: dict) -> list[dict]:
    """PersonalAILab/AFM-WebAgent-SFT-Dataset: `instruction` (the agent rules, as the system turn), `input` (the question) and `output` (the agent trace)."""
    ins, q, out = row.get("instruction"), row.get("input"), row.get("output")
    if not isinstance(q, str) or not q.strip() or not isinstance(out, str) or not out.strip():
        raise Skip("empty input or output")
    msgs = [{"role": "system", "content": bracket_markers(ins.strip())}] if isinstance(ins, str) and ins.strip() else []
    return msgs + [{"role": "user", "content": bracket_markers(q.strip())}, {"role": "assistant", "content": bracket_markers(out.strip())}]


def aya_inputs_targets(row: dict) -> list[dict]:
    """Cognitive-Lab/Aya_Tamil: `inputs` (the prompt) and `targets` (the completion), with `split` train or test; only the train rows are used."""
    q, a = row.get("inputs"), row.get("targets")
    if not isinstance(q, str) or not q.strip() or not isinstance(a, str) or not a.strip():
        raise Skip("empty inputs or targets")
    return [{"role": "user", "content": bracket_markers(q)}, {"role": "assistant", "content": bracket_markers(a)}]


def legoflow_swe(row: dict) -> list[dict]:
    """Lego-X/LegoFlow-SWE trajectories: `messages` (with reasoning_content, tool_calls whose arguments are JSON strings, tool turns) and `tools`."""
    fixed = []
    for m in row["messages"]:
        m = dict(m)
        if isinstance(m.get("content"), str):
            m["content"] = bracket_markers(m["content"])
        fixed.append(m)
    return nemotron_chat({**row, "messages": fixed})


def legoflow_reward_one(row: dict) -> bool:
    """LegoFlow-SWE: keep rollouts the verifier passed (reward 1); the file also holds failed and unscored runs."""
    return row.get("reward") == 1


_HERMES_CALL = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.S)
_HERMES_RESPONSE = re.compile(r"<tool_response>\s*(.*?)\s*</tool_response>", re.S)


def _hermes_call(block: str) -> dict | None:
    """One <tool_call> body, {"name": ..., "arguments": {...}} as JSON or as a Python dict literal (the glaive-5k file), as a structured call."""
    import ast

    for parse in (json.loads, ast.literal_eval):
        try:
            obj = parse(block)
        except (ValueError, SyntaxError):
            continue
        if isinstance(obj, dict) and isinstance(obj.get("name"), str) and obj["name"] and isinstance(obj.get("arguments", {}), (dict, str)):
            return {"function": {"name": obj["name"], "arguments": obj.get("arguments", {})}}
    return None


def hermes_function_calling(row: dict) -> list[dict]:
    """NousResearch/hermes-function-calling-v1: sharegpt turns where an assistant turn holds <tool_call>{json}</tool_call> blocks and the tool turn
    holds one <tool_response> block per call. Blocks that parse become structured tool calls with ids and results that name their call; a turn that
    does not parse stays text with its tags in brackets."""
    turns = role_turns(row.get("conversations"))        # roles, empty turns and the end of the chat are checked here; tags are bracketed
    raw = [t for t in row["conversations"] if _CHAT_ROLE.get(t.get("from")) != "system" or _text(t.get("value")).strip()]
    out, pending, made = [], [], 0
    for message, source in zip(turns, raw):
        text = _text(source.get("value"))
        if message["role"] == "assistant" and "<tool_call>" in text:
            blocks = _HERMES_CALL.findall(text)
            calls = [_hermes_call(b) for b in blocks]
            if blocks and all(calls) and text.count("<tool_call>") == len(blocks):
                for call in calls:
                    made += 1
                    call["id"] = f"call_{made}"
                pending = [c["id"] for c in calls]
                out.append({"role": "assistant", "content": bracket_markers(_HERMES_CALL.sub("", text).strip()), "tool_calls": calls})
                continue
        if message["role"] == "tool" and pending and "<tool_response>" in text:
            results = _HERMES_RESPONSE.findall(text)
            if len(results) == len(pending) and text.count("<tool_response>") == len(results):
                out += [{"role": "tool", "content": r, "tool_call_id": pid} for r, pid in zip(results, pending)]
                pending = []
                continue
        pending = []
        out.append(message)
    return out


_GLAIVE_TURN = re.compile(r"(?:^|\n\n+)(USER|ASSISTANT|FUNCTION RESPONSE): ", re.S)   # turns are separated by two or three line breaks


def _glaive_call(text: str) -> dict | None:
    """`<functioncall> {"name": "f", "arguments": '{"a": 1}'}` -> {"function": {"name", "arguments"}}; None when the text is not that shape."""
    body = text.strip()
    if not body.startswith("<functioncall>"):
        return None
    body = body[len("<functioncall>"):].strip()
    name = re.search(r'"name":\s*"([^"]+)"', body)
    if not name:
        return None
    args = re.search(r'"arguments":\s*(.*)\}\s*$', body, re.S)
    raw = args[1].strip() if args else "{}"
    if len(raw) >= 2 and raw[0] == "'" and raw[-1] == "'":
        raw = raw[1:-1]
    try:
        parsed = json.loads(raw)
    except ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    return {"function": {"name": name[1], "arguments": parsed}}


def glaive_function_calling(row: dict) -> list[dict]:
    """glaiveai/glaive-function-calling-v2: one `system` string and one `chat` string of USER / ASSISTANT / FUNCTION RESPONSE turns, each assistant
    turn closed by the end-of-text marker. A `<functioncall>` turn becomes a structured tool call when it parses and stays text (tags in brackets) when
    it does not."""
    system, chat = row.get("system"), row.get("chat")
    if not isinstance(chat, str) or not chat.strip():
        raise Skip("no chat")
    messages = []
    system = (system or "").replace("SYSTEM: ", "", 1).strip() if isinstance(system, str) else ""
    if system:
        messages.append({"role": "system", "content": bracket_markers(system)})
    parts = _GLAIVE_TURN.split(chat.strip())
    if len(parts) < 3 or parts[0].strip():
        raise Skip("chat does not start with a USER turn")
    pending = 0
    for kind, body in zip(parts[1::2], parts[2::2]):
        body = body.replace("<|endoftext|>", "").strip()
        if kind == "USER":
            if not body:
                raise Skip("an empty turn")
            messages.append({"role": "user", "content": bracket_markers(body)})
        elif kind == "ASSISTANT":
            call = _glaive_call(body)
            if call is not None:
                pending += 1
                call["id"] = f"call_{pending}"
                messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
            elif not body:
                raise Skip("an empty turn")
            else:
                messages.append({"role": "assistant", "content": bracket_markers(body)})
        else:
            tool = {"role": "tool", "content": body}
            if pending and messages[-1].get("tool_calls"):
                tool["tool_call_id"] = messages[-1]["tool_calls"][0]["id"]
            messages.append(tool)
    if messages[-1]["role"] != "assistant":
        raise Skip("chat does not end with an assistant turn")   # a chat may end on the assistant's function call: that is the turn to learn
    return messages


def toolace(row: dict) -> list[dict]:
    """Team-ACE/ToolACE: `system` (the function list and format rules) and `conversations` of user, assistant (a bracketed call list or a reply) and tool turns."""
    turns = role_turns(row.get("conversations"), "from", "value")
    system = row.get("system")
    if isinstance(system, str) and system.strip():
        turns.insert(0, {"role": "system", "content": bracket_markers(system.strip())})
    return turns


def swe_agent_trajectory(row: dict) -> list[dict]:
    """nebius/SWE-agent-trajectories: `trajectory` of {role: system|user|ai, text, system_prompt}. The system turn holds its text in `system_prompt`. The
    last observation (a user turn) after the final action is dropped."""
    raw = row.get("trajectory")
    if not isinstance(raw, list) or len(raw) < 3:
        raise Skip("trajectory has fewer than three turns")
    out = []
    for t in raw:
        role = _CHAT_ROLE.get(t.get("role"))
        text = t.get("system_prompt") if role == "system" else t.get("text")
        text = text if isinstance(text, str) else ""
        if role is None:
            raise Skip(f"role {t.get('role')!r}")
        if role == "system" and not text.strip():
            continue
        if not text.strip():
            raise Skip("an empty turn")
        out.append({"role": role, "content": bracket_markers(text)})
    while out and out[-1]["role"] != "assistant":
        out.pop()
    if not any(m["role"] == "assistant" for m in out) or not any(m["role"] == "user" for m in out):
        raise Skip("no user and assistant turns")
    return out


def swe_agent_resolved(row: dict) -> bool:
    """SWE-agent-trajectories: `target` is true when the patch resolved the issue."""
    return row.get("target") is True


ADAPTERS: dict[str, tuple[Callable[[dict], list[dict]], str, tuple[str, str], Callable[[dict], bool] | None, str]] = {
    "sft-code-commitpackft": (commitpackft, "commit", ("file", "glob:data/*/data.jsonl"), None, "all 277 language files (data/<language>/data.jsonl)"),
    "sft-code-codeforces-cots": (codeforces_cots, "id", ("file", "glob:solutions/"), None, "solutions config"),
    "sft-code-swe-rebench-openhands": (swe_rebench_openhands, "trajectory_id", ("file", "trajectories.parquet"), None, ""),
    "sft-indic-aya-dataset": (
        aya_dataset, "", ("file", "data/train-00000-of-00001.parquet"),
        lambda row: row["language_code"] in AYA_INDIC, "language_code in " + ",".join(sorted(AYA_INDIC)),
    ),
    "sft-indic-indic-align-oasst-t": (
        indic_align_t, "doc_id", ("file", "indicalign-instruct/oasst/oasst.parquet"), None,
        "one native-script column per row by sha256(doc_id) from " + ",".join(INDIC_ALIGN_COLUMNS),
    ),
    "sft-code-nemotron-cuda": (nemotron_chat, "", ("file", "data/train.jsonl"), None, ""),
    "sft-agentic-nemotron-agentic-v1": (nemotron_chat, "uuid", ("file", "data/tool_calling.jsonl"), None, "tool_calling file"),
    "sft-agentic-nemotron-sft-agentic-v2-tool-calling": (nemotron_chat, "", ("file", "data/tool_calling.jsonl"), None, ""),
    "sft-math-nemotron-math-v2": (nemotron_chat, "uuid", ("file", "glob:data/*.parquet"), None,
        "all 5 parquet files (high x3, medium, low); the jsonl copies of the same data are not read"),
    "sft-code-nemotron-cascade-swe": (think_tag_messages, "", ("file", "swe_localization.jsonl|swe_repair.jsonl|swe_testgen.jsonl"), None,
        "all three files (localization, repair, testgen)"),
    "sft-code-opencodereasoning": (opencodereasoning, "id", ("file", "glob:split_0/"), None,
        "split_0, all 30 shards (split_1 withholds the questions)"),
    "sft-math-nemotron-sft-math-v4": (nemotron_chat, "uuid", ("file", "glob:data/"), None, "all 12 shards"),
    "sft-rl-math-openmathreasoning": (openmathreasoning, "", ("file", "glob:data/cot-"), None, "all 144 cot shards"),
    "sft-math-openr1-math": (think_tag_messages, "uuid", ("file", "glob:all/train-"), None, "config all, 20 shards"),
    "sft-math-openr1-math-raw": (openr1_math_raw, "", ("file", "glob:data/"), _raw_verified,
        "all 39 shards; first generation, rows whose first generation passes llama_verification"),
    "sft-stem-code-openthoughts3": (sharegpt_think, first_user_turn_id, ("file", "glob:data/*.parquet"), None, "all 120 parquet shards"),
    "sft-code-opencodereasoning-2": (opencodereasoning_2, "id", ("file", "glob:train/"), None,
        "python and cpp, all 129 shards (cpp first); the questions are rejoined from a lookup built by ocr2_questions.py (G10_OCR2_QUESTIONS), without it every row is skipped"),
    "sft-science-nemotron-science": (nemotron_chat, "uuid", ("file", "data/MCQ.jsonl"), None, "MCQ file"),
    "sft-agentic-when2call": (when2call_sft, "", ("file", "train/when2call_train_sft.jsonl"), None, "train_sft config (15,000 rows at the pinned revision)"),
    "sft-chat-nemotron-if-v1": (nemotron_chat, "uuid", ("file", "data/structured_outputs.jsonl"), None, "structured_outputs file"),
    "sft-chat-nemotron-if-v2": (nemotron_chat, "uuid", ("file", "data/reasoning_on.jsonl"), None, "reasoning_on file"),
    "sft-math-nemotron-proofs": (nemotron_chat_nonempty, "uuid", ("file", "data/lean.jsonl"), None, "whole lean file"),
    "sft-bespoke-stratos-17k": (bespoke_stratos, "", ("file", "data/train-00000-of-00001.parquet"), None, ""),
    "sft-code-swe-zero-openhands": (swe_zero, "trajectory_id", ("file", "glob:data/"), None, "all 64 shards"),
    "sft-code-nemotron-terminal": (think_tag_messages, "", ("file", "dataset_adapters/code.parquet"), None, "code adapter file"),
    "sft-science-nemotron-science-v2": (nemotron_chat, "uuid", ("file", "syn_mcq.jsonl"), None, "syn_mcq file"),
    "sft-code-nemotron-opencode": (nemotron_chat, "uuid", ("file", "agent_skills/data.jsonl"), None, "agent_skills file"),
    "sft-indic-indic-align-dolly-t": (
        indic_align_t, "doc_id", ("file", "indicalign-instruct/dolly/Dolly.parquet"), dolly_t_without_context,
        "rows whose English question has no context passage in databricks-dolly-15k; one native-script column "
        "per row by sha256(doc_id) from " + ",".join(INDIC_ALIGN_COLUMNS),
    ),
    "sft-science-glm51-phd": (sharegpt_think, "id", ("file", "PHD-Science.jsonl"), None, "PHD-Science config"),
    "sft-salesforce-xlam-60k": (xlam_function_calling, "id", ("file", "xlam_function_calling_60k.json"), None, "all rows"),
    "sft-math-nemotron-proofs-v3-sft": (nemotron_chat, "uuid", ("file", "glob:data/*.jsonl"), None, "all 10 jsonl files"),
    "sft-oasst2": (oasst2_thread, "id", ("oasst2", "data/train-00000-of-00001-88ba0162028a73fc.parquet"), None,
                   "best-ranked reply at each step; not deleted, not synthetic, ready_for_export trees"),
    "sft-indic-aya-collection": (aya_collection, "source_key", ("aya", ""), lambda row: row.get("language") in AYA_INDIC,
                                 "8 non-benchmark templated Indic subsets with permissive source licences (PR #399; "
                                 "hindi_headline, indic_paraphrase, indic_sentiment excluded; hindi_news pending TSAI), "
                                 "language in " + ",".join(sorted(AYA_INDIC)) + ", equal share of rows from the start of each"),
    "sft-dolly-15k": (dolly, "", ("file", "databricks-dolly-15k.jsonl"), None, ""),
    "sft-code-opencodeinstruct": (opencodeinstruct, "id", ("file", "glob:data/"), opencodeinstruct_keep,
                                  "all 50 shards; rows that pass every unit test and score 5 on all three judge criteria (licence table opinion)"),
    "sft-reasoning-openthoughts-114k": (openthoughts_114k, "", ("file", "glob:data/"), None, "data config, 6 shards (the metadata config is not read)"),
    "sft-code-swe-hero-openhands": (swe_zero, "trajectory_id", ("file", "glob:data/"), swe_hero_license_ok,
                                    "all 14 shards; repository licence in MIT, Apache-2.0, BSD-2-Clause, BSD-3-Clause (the card's own limit); rows with no model_patch are skipped; de-duplicate by instance_id against the other SWE sets"),
    "sft-agentic-toucan": (toucan, "uuid", ("file", "glob:OSS/"), None, "OSS config (GPT-OSS-120B trajectories), all 47 shards; Qwen3, Kimi-K2 and SFT configs are not read"),
    "sft-code-codefeedback": (codefeedback, "", ("file", "CodeFeedback-Filtered-Instruction.jsonl"), None, "the one file"),
    "sft-code-magicoder-oss": (magicoder_oss, "index", ("file", "data-oss_instruct-decontaminated.jsonl"), None, "the decontaminated file"),
    "sft-code-self-oss-instruct": (self_oss_instruct, "id", ("file", "data/train-00000-of-00001.parquet"), None, "the one shard"),
    "sft-code-swe-fixer": (swe_fixer, "instance_id", ("file", "swe-fixer-train-110k.jsonl"), None, "issue -> gold patch; no chat in the source"),
    "sft-code-afm-codeagent": (afm_codeagent, "", ("file", "CodeAgentSFTDataset.json"), None, "one JSON array of 539 MB: read from a local copy (G10_LOCAL_ROOT)"),
    "sft-rl-code-rstar-coder": (rstar_seed_sft, "question_id", ("file", "glob:seed_sft/"), rstar_seed_sft_ok, "seed_sft config, 20 shards; verified and passed rows only"),
    "sft-code-open-swe-traces": (open_swe_traces, "trajectory_id", ("file", "glob:data/"), open_swe_traces_ok, "all 484 files; resolved rows from MIT, Apache-2.0 or BSD repositories"),
    "sft-code-nemotron-swe-v3": (nemotron_swe_v3, "uuid", ("file", "glob:data/"), nemotron_swe_v3_ok, "all 96 shards; rows whose licence column is permissive"),
    "sft-agentic-swe-smith-trajectories": (swe_smith_trajectories, "traj_id", ("file", "glob:data/"), swe_smith_resolved, "all 8 shards; resolved trajectories only"),
    "sft-code-swe-gym-trajectories": (swe_gym_openhands, "", ("file", "data/train.success.oss-00000-of-00001.parquet"), None, "the success file (491 trajectories)"),
    "sft-indic-code-oss-codes-cs": (conversations_roles, "", ("file", "glob:*_sharegpt_conversations.jsonl"), None, "all language folders"),
    "sft-agentic-toolmind": (toolmind, "", ("file", "graph_syn_datasets/graphsyn.jsonl|open_datasets/APIGen-MT-5k-query.jsonl|open_datasets/BUTTONInstruct-query.jsonl|open_datasets/ToolACE-query.jsonl|open_datasets/When2Call-query.jsonl|open_datasets/glaive-function-calling-v2-query.jsonl|open_datasets/tau-train-query.jsonl|open_datasets/xlam-function-calling-60k-query.jsonl"), None, "graphsyn and the 7 open_datasets query files"),
    "sft-agentic-claude-code-mimo": (claude_code_sessions, "id", ("file", "sessions.jsonl"), None, "scrubbed local copy only (claude_sessions.py after full/scrub_traces.py); one session per row"),
    "sft-agentic-claude-code-fable": (claude_code_sessions, "id", ("file", "sessions.jsonl"), None, "scrubbed local copy only (claude_sessions.py after full/scrub_traces.py); one session per row"),
    "sft-chat-openorca": (openorca, "id", ("file", "1M-GPT4-Augmented.parquet|3_5M-GPT3_5-Augmented.parquet"), None, "both augmented files"),
    "sft-chat-smoltalk2-smoltalk": (think_inline_chat, "", ("file", "glob:SFT/smoltalk_*.parquet"), None, "the smoltalk_* SFT subsets (everyday, multilingual, smollm3 rewriting, summarize, magpie-ultra, systemchats)"),
    "sft-longctx-smoltalk2-longalign": (think_inline_chat, "", ("file", "glob:SFT/LongAlign*.parquet"), None, "LongAlign 64k long-context subsets (think and no-think)"),
    "sft-agentic-smoltalk2-smolagents": (smolagents_traces, "", ("file", "glob:SFT/smolagents_toolcalling_traces_think*.parquet"), None, "smolagents tool-calling traces"),
    "sft-chat-flan-flan-zs": (flan_pair, "", ("file", "glob:flan_zs"), None, "FLAN-v2 zero-shot, with and without options (flan_zsopt_data, flan_zsnoopt_data); few-shot copies are the same tasks again and are not read"),
    "sft-chat-flan-t0-zs": (flan_pair, "", ("file", "glob:t0_zs"), None, "T0 zero-shot (t0_zsopt_data, t0_zsnoopt_data)"),
    "sft-chat-flan-niv2-zs": (flan_pair, "", ("file", "glob:niv2_zs"), None, "Natural Instructions v2 zero-shot (niv2_zsopt_data)"),
    "sft-reasoning-glaive-reasoning-v1": (glaive_reasoning, "", ("file", "glob:data/"), None, "all 709 shards"),
    "sft-chat-nemotron-ptd-v1-code": (think_inline_chat, "uuid", ("file", "glob:data/code-*.parquet"), None, "the code split (183 files); the chat split is not read: its user prompts are withheld"),
    "sft-chat-nemotron-ptd-v1-math": (think_inline_chat, "uuid", ("file", "glob:data/math-*.parquet"), None, "the math split (159 files); the chat split is not read: its user prompts are withheld"),
    "sft-chat-nemotron-ptd-v1-stem": (think_inline_chat, "uuid", ("file", "glob:data/stem-*.parquet"), None, "the stem split (660 files); the chat split is not read: its user prompts are withheld"),
    "sft-chat-nemotron-ptd-v1-tool": (think_inline_chat, "uuid", ("file", "data/tool-00000-of-00013.parquet|data/tool-00001-of-00013.parquet|data/tool-00002-of-00013.parquet|data/tool-00003-of-00013.parquet|data/tool-00004-of-00013.parquet|data/tool-00005-of-00013.parquet|data/tool-00006-of-00013.parquet|data/tool-00007-of-00013.parquet|data/tool-00008-of-00013.parquet|data/tool-00009-of-00013.parquet|data/tool-00010-of-00013.parquet|data/tool-00011-of-00013.parquet|data/tool-00012-of-00013.parquet"), None, "the tool split (13 files); the chat split is not read: its user prompts are withheld"),
    "sft-chat-nemotron-ptd-v2-math": (nemotron_ptd_v2, "uuid", ("file", "glob:data/math-"), None, "the math split (2 files)"),
    "sft-chat-nemotron-ptd-v2-code": (nemotron_ptd_v2, "uuid", ("file", "glob:data/code-"), None, "the code split (2 files)"),
    "sft-chat-nemotron-ptd-v2-stem": (nemotron_ptd_v2, "uuid", ("file", "glob:data/stem-"), None, "the stem split (2 files)"),
    "sft-chat-nemotron-ptd-v2-chat": (nemotron_ptd_v2, "uuid", ("file", "glob:data/chat-"), None, "the chat split (12 files); rows with an empty user turn are skipped"),
    "sft-chat-nemotron-ptd-v2-ja": (nemotron_ptd_v2, "uuid", ("file", "glob:data/multilingual_ja-"), None, "Japanese (37 files)"),
    "sft-chat-nemotron-ptd-v2-de": (nemotron_ptd_v2, "uuid", ("file", "glob:data/multilingual_de-"), None, "German (38 files)"),
    "sft-chat-nemotron-ptd-v2-it": (nemotron_ptd_v2, "uuid", ("file", "glob:data/multilingual_it-"), None, "Italian (38 files)"),
    "sft-chat-nemotron-ptd-v2-es": (nemotron_ptd_v2, "uuid", ("file", "glob:data/multilingual_es-"), None, "Spanish (33 files)"),
    "sft-chat-nemotron-ptd-v2-fr": (nemotron_ptd_v2, "uuid", ("file", "glob:data/multilingual_fr-"), None, "French (37 files)"),
    "sft-safety-wildguardmix-train": (wildguardmix_chat, "", ("file", "train/wildguard_train.parquet"), None, "the train file (86,759 rows; the 48,783 prompt-only rows and the rows with a harmful response are skipped)"),
    "sft-safety-wildjailbreak-train": (wildjailbreak_chat, "", ("file", "train/train.tsv"), None, "the train file (262K rows, tab-separated)"),
    "sft-math-big-math-verified": (problem_answer, "", ("file", "data/train-00000-of-00001.parquet"), None, "the one file (251,122 problems with a closed-form answer, no worked solution)"),
    "sft-math-hendrycks-math-train": (problem_solution, "", ("file", "algebra/train-00000-of-00001.parquet|counting_and_probability/train-00000-of-00001.parquet|geometry/train-00000-of-00001.parquet|intermediate_algebra/train-00000-of-00001.parquet|number_theory/train-00000-of-00001.parquet|prealgebra/train-00000-of-00001.parquet|precalculus/train-00000-of-00001.parquet"), None, "the 7 train files (7,500 problems); the 7 test files are not read"),
    "sft-indic-samvaad-hi-all": (messages_plain, "", ("file", "data/train-00000-of-00001.parquet"), None, "the one file (101,476 rows)"),
    "sft-indic-math-aryabhatta-orca-hi-all": (question_answer_caps, "", ("file", "data/train-00000-of-00001.parquet"), None, "the one file (200,000 rows)"),
    "sft-math-openmathinstruct-2-all": (problem_generated_solution, "", ("file", "glob:data/train-"), None, "the train shards"),
    "sft-math-numinamath-cot-all": (messages_plain, "", ("file", "glob:data/train-"), None, "the 5 train files; the test file is not read"),
    "sft-math-numinamath-tir-all": (messages_plain, "", ("file", "data/train-00000-of-00001.parquet"), None, "the train file; the test file is not read"),
    "sft-code-ultrainteract-sft-all": (instruction_response, "id", ("file", "0000_sft.parquet"), None, "the one file (288,579 rows)"),
    "sft-chat-dolci-think-sft-no-wildchat": (messages_think, "id", ("file", "glob:data/train-"), not_wildchat, "all train shards except the rows whose source is WildChat"),
    "sft-indic-tamil-open-instruct-all": (instruction_input_output, "", ("file", "glob:data/train-"), None, "the 4 train files"),
    "sft-tool-hermes-reasoning-tool-use-all": (hermes_think_chat, "", ("file", "data/train-00000-of-00001.parquet"), None, "the one file (51,004 rows)"),
    "sft-math-s1k-1-1-all": (s1k_think, "", ("file", "data/train-00000-of-00001.parquet"), None, "the one file (1,000 rows); the DeepSeek trace"),
    "sft-math-deepmath-103k-all": (question_r1_solution, "", ("file", "glob:data/train-"), None, "the 10 train files; the first R1 solution"),
    "sft-indic-math-orca-math-hi-all": (question_answer_caps, "", ("file", "math_hi.jsonl"), None, "the one file"),
    "sft-math-numinamath-1-5-all": (problem_solution, "", ("file", "glob:data/train-"), numinamath_15_valid, "the 3 train files; rows with a valid problem and solution"),
    "sft-chat-puffin-all": (sharegpt_chat, "id", ("file", "Puffin.jsonl"), None, "the one file"),
    "sft-reasoning-sky-t1-all": (sharegpt_chat, "", ("file", "Sky-T1_data_17k.json"), None, "the one file; the long-thought markers stay in the text, not a think block"),
    "sft-reasoning-generalthought-430k-all": (generalthought, "question_id", ("file", "glob:traces_"), None, "all 18 part files"),
    "sft-tool-apigen-function-calling-all": (xlam_function_calling, "id", ("file", "data/train-00000-of-00001.parquet"), None, "the one file"),
    "sft-agentic-afm-webagent-sft-all": (afm_webagent_sft, "", ("file", "WebAgentSFTDataset.json"), None, "the one file; the agent trace stays plain text"),
    "sft-indic-telugu-multitask-77k-all": (enhanced_prompt_completion, "", ("file", "Telugu-MultiTask-Instruct-77K.jsonl"), None, "the one file; the enhanced prompt and completion"),
    "sft-indic-gsm8k-tamil-all": (question_answer, "", ("file", "gsm8k_tamil.json"), None, "the one file"),
    "sft-safety-nemotron-sft-v2-all": (nemotron_chat_nonempty, "uuid", ("file", "data/train.jsonl"), None, "the one file"),
    "sft-code-nemotron-cp-v2-all": (nemotron_chat_nonempty, "uuid", ("file", "glob:data/"), None, "the 6 files"),
    "sft-indic-aya-tamil-complete": (aya_inputs_targets, "id", ("file", "glob:complete_dataset/"), lambda row: row.get("split") == "train", "complete_dataset, 10 files (3.58M rows); train rows only"),
    "sft-chat-nemotron-if-v3": (nemotron_chat, "uuid", ("file", "data/instruction_following.jsonl"), None, "the instruction_following file; the chat file withholds its user prompts"),
    "sft-chat-tulu-3-sft-mixture": (messages_plain, "id", ("file", "glob:data/"), None, "all 6 shards"),
    "sft-code-swe-zero-12m": (messages_plain, "instance_id", ("file", "glob:data/"), swe_zero_12m_ok, "all 1,230 shards; submitted runs only"),
    "sft-indic-code-oss-codes-coding": (conversations_roles, "", ("file", "glob:*_sharegpt_conversations.jsonl"), None, "all language folders"),
    "sft-chat-openhermes-2-5": (sharegpt_chat, "", ("file", "openhermes2_5.json"), None, "the whole file (one JSON array of 1.0M rows, streamed)"),
    "sft-chat-wizardlm-evol-v2": (sharegpt_chat, "idx", ("file", "WizardLM_evol_instruct_V2_143k.json"), None, "the whole file (one JSON array, streamed)"),
    "sft-chat-capybara": (capybara, "", ("file", "CapybaraPure_Decontaminated.jsonl"), None, "the whole file"),
    "sft-chat-the-tome": (sharegpt_chat, "", ("file", "the_tome.jsonl"), None, "the whole file"),
    "sft-chat-magpie-qwen25-pro-300k": (sharegpt_chat, "uuid", ("file", "glob:data/"), None, "all 5 shards"),
    "sft-chat-magpie-llama33-pro-1m": (sharegpt_chat, "uuid", ("file", "glob:data/"), None, "all 13 shards"),
    "sft-reasoning-openthoughts2-1m-all": (openthoughts2, "", ("file", "glob:data/"), None, "all 38 shards"),
    "sft-reasoning-mixture-of-thoughts-all": (messages_think, "", ("file", "glob:all/"), None, "config all (math, code, science), 15 shards"),
    "sft-reasoning-synthetic-1": (synthetic1, "response_id", ("file", "glob:data/"), synthetic1_verified, "all 111 shards; responses with verifier score 1"),
    "sft-reasoning-synthetic-2-sft-verified": (messages_think, "problem_id", ("file", "glob:data/"), synthetic2_verified, "all 6 shards; reward 1"),
    "sft-chat-llama-nemotron-chat": (llama_nemotron, "", ("file", "SFT/chat/chat.jsonl"), None, "the chat file (reasoning off)"),
    "sft-code-llama-nemotron-code": (llama_nemotron, "", ("file", "SFT/code/code_v1.jsonl|SFT/code/code_v1.1.jsonl"), None, "both code files"),
    "sft-math-llama-nemotron-math": (llama_nemotron, "", ("file", "SFT/math/math_v1.jsonl|SFT/math/math_v1.1.jsonl"), None, "both math files"),
    "sft-science-llama-nemotron-science": (llama_nemotron, "", ("file", "SFT/science/science.jsonl"), None, "the science file"),
    "sft-chat-llama-nemotron-safety": (llama_nemotron, "", ("file", "SFT/safety/safety.jsonl"), None, "the safety file"),
    "sft-agentic-hermes-function-calling-v1": (hermes_function_calling, "id", ("file", "func-calling-singleturn.json|func-calling.json|glaive-function-calling-5k.json|json-mode-agentic.json|json-mode-singleturn.json"), None, "all 5 files (streamed JSON arrays)"),
    "sft-agentic-glaive-function-calling-v2": (glaive_function_calling, "", ("file", "glaive-function-calling-v2.json"), None, "the whole file (one JSON array, streamed)"),
    "sft-agentic-toolace": (toolace, "", ("file", "data.json"), None, "the whole file (one JSON array, streamed)"),
    "sft-code-nebius-swe-agent-trajectories": (swe_agent_trajectory, "instance_id", ("file", "glob:data/"), swe_agent_resolved, "all 12 shards; resolved rows (target true)"),
    "sft-code-legoflow-swe": (legoflow_swe, "", ("file", "trajectories/legoflow-swe-glm-5.2-opencode-5k.jsonl|trajectories/legoflow-swe-glm-5.2-openhands-sdk-5k.jsonl"), legoflow_reward_one, "both trajectory files; reward 1"),
    "sft-longctx-nemotron-long-context-transduction": (messages_plain, "", ("file", "data/train.jsonl"), None, "the whole file (10,000 synthetic long-input tasks: arithmetic, sorting, variable expansion, CSV)"),
}


CHAT_V4_SET = "sft-chat-nemotron-chat-v4"
CHAT_V4_ENTRY = (nemotron_chat_v4, "uuid", ("file", "data/train.jsonl"), None,
                 "rows with metadata.train_turns_mask only; a missing or malformed mask refuses the row")
if LICENCE_TABLE.exists() and f"| {CHAT_V4_SET} |" in LICENCE_TABLE.read_text(encoding="utf-8"):
    ADAPTERS[CHAT_V4_SET] = CHAT_V4_ENTRY   # registered only once its Stage 1 licence row exists (convert refuses a set without one)


# --- licence table ---------------------------------------------------------------------------



def licence_row(set_id: str, table: Path = LICENCE_TABLE) -> dict:
    """Read one set's row from the Stage 1 (SFT) table of licence_table.md."""
    stage1 = table.read_text(encoding="utf-8").split("### Stage 1", 1)[1].split("\n### ", 1)[0]
    for line in stage1.splitlines():
        cells = [c.strip() for c in re.split(r"(?<!\\)\|", line)[1:-1]]
        if len(cells) == 6 and cells[0] == set_id:
            source = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", cells[1]).split(" (")[0]
            return {"set": set_id, "source": source, "language": cells[2], "generator_model": cells[3],
                    "licence": cells[4], "decision": cells[5]}
    raise SystemExit(f"{set_id} is not in the Stage 1 table of {table}")


def check_allowed(row: dict) -> None:
    if not row["decision"].startswith(("TSAI reserves", "allowed")):
        raise SystemExit(f"{row['set']} has decision {row['decision']!r}; only TSAI reserves or allowed sets convert")


# --- one row -> one sample -------------------------------------------------------------------

def train_spans(text: str, messages: list[dict] | None = None) -> list[tuple[int, int]]:
    """Character spans SFT trains on: each assistant body plus its <|im_end|>.

    Content can never hold a chat marker (render rejects it), so the markers are unambiguous. With `messages`, an assistant message
    whose `train` is False (a Chat-v4 source turn the mask excludes) stays in the text as context and gets no span; the i-th span
    belongs to the i-th assistant message, whatever the system turns the adapter dropped or injected.
    """
    spans, pos = [], 0
    while (start := text.find(ASSISTANT_HEAD, pos)) >= 0:
        start += len(ASSISTANT_HEAD)
        end = text.index(T["im_end"], start) + len(T["im_end"])
        spans.append((start, end))
        pos = end
    if messages is not None:
        owners = [m for m in messages if m.get("role") == "assistant"]
        if len(owners) != len(spans):
            raise Skip("assistant spans do not match the assistant messages")
        spans = [sp for sp, m in zip(spans, owners) if m.get("train", True)]
    return spans


def token_mask(spans: list[tuple[int, int]], offsets: list[tuple[int, int]]) -> list[int]:
    """0/1 per token: 1 only if the token's (start, end) lies fully inside one span.

    A token that straddles a span edge, or a zero-width token the tokenizer adds itself, is 0,
    so no prompt character is ever a target. `spans` must be sorted and must not overlap.
    """
    starts = [start for start, _ in spans]
    mask = []
    for start, end in offsets:
        i = bisect.bisect_right(starts, start) - 1
        mask.append(int(start < end and i >= 0 and end <= spans[i][1]))
    return mask


OVERLENGTH = "overlength: more tokens than the profile"


def admit_structure(messages: list[dict], spans: list[tuple[int, int]]) -> None:
    """Admission before encoding (PT-010): the row must have an assistant turn, at least one selected target, and every selected
    assistant turn must be complete: a body, or tool calls (a closed reasoning block alone, with an empty final answer, is not an answer).
    Raises Skip with one stable reason per case, so the manifest counts them."""
    assistants = [m for m in messages if m.get("role") == "assistant"]
    if not assistants:
        raise Skip("no assistant turn")
    if not spans:
        raise Skip("no eligible target")
    if any(end - start == len(T["im_end"]) for start, end in spans):
        raise Skip("empty assistant turn")
    for m in assistants:
        if m.get("train", True) and not (str(m.get("content") or "").strip() or m.get("tool_calls")):
            raise Skip("reasoning without a final answer" if m.get("think") else "empty assistant turn")


def admit_encoded(n_tokens: int, n_target: int, max_len: int | None) -> None:
    """Admission after final encoding (PT-010): positive target tokens, and the whole sequence inside the profile length. An
    overlength example is refused whole, never cut. max_len None means the caller declared no profile (no length gate)."""
    if n_target <= 0:
        raise Skip("no target tokens after encoding")
    if max_len is not None and n_tokens > max_len:
        raise Skip(OVERLENGTH)


def pick_effort(trace_tokens: int) -> str:
    for effort in EFFORTS:
        if trace_tokens <= render.EFFORT_BUDGETS[effort]:
            return effort
    raise Skip("trace over the 64k effort budget")


def prepare_row(messages: list[dict]) -> list[str]:
    """Stage 1 of one row: its checks and a probe render. Returns the trace segments whose tokens set the effort
    tier. Raises Skip if the row does not fit."""
    if any(m.get("role") == "user" and not m.get("content") for m in messages):
        raise Skip("empty user turn")
    try:
        probe = render.render(messages, EFFORTS[0])  # the trace does not depend on the effort line
    except render.RenderError as exc:
        raise Skip(re.sub(r"^message \d+ ", "", str(exc))) from None
    return [m.group() for m in TRACE.finditer(probe)]


def finish_row(messages: list[dict], segment_tokens: Iterable[int]) -> tuple[str, str, list[tuple[int, int]]]:
    """Stage 2: the effort tier from the segments' token counts, the final render and its checks."""
    effort = pick_effort(sum(segment_tokens))
    try:
        text = render.render(messages, effort)
    except render.RenderError as exc:
        raise Skip(re.sub(r"^message \d+ ", "", str(exc))) from None
    if render.parse(text)["effort"] != effort:  # every written row must read back
        raise AssertionError("render/parse disagree")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError:
        raise Skip("text has a lone surrogate (not valid UTF-8)") from None
    spans = train_spans(text, messages)
    admit_structure(messages, spans)
    return effort, text, spans


def problem_family_of(messages: list[dict]) -> str:
    """The problem family of a transcript: post_adapters.problem_family of its first user message (the question), never an invented parent id."""
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    return post_adapters.problem_family(first if isinstance(first, str) else json.dumps(first, ensure_ascii=False, sort_keys=True))


def problem_family_keys_of(messages: list[dict]) -> list[str]:
    """Every registered key of a transcript's problem family: the converter's pf:<20 hex> (problem_family_of) and the OCR2 handoff's
    sha256:<64 hex> (source_index.family_sha256 of the same question text). A heldout registry may hold either form (PT-006).
    Near duplicates and paraphrases are NOT found by either key; that needs a reviewed mapping, not a hash."""
    first = next((m["content"] for m in messages if m["role"] == "user"), "")
    text = first if isinstance(first, str) else json.dumps(first, ensure_ascii=False, sort_keys=True)
    return [problem_family_of(messages), "sha256:" + source_index.family_sha256(text)]


def convert_row(messages: list[dict], count: Callable[[str], int]) -> tuple[str, str, list[tuple[int, int]]]:
    """Render one transcript; return (effort, text, train spans). Raises Skip if it does not fit."""
    return finish_row(messages, [count(segment) for segment in prepare_row(messages)])


CHUNK_ROWS = 32  # rows tokenised per `encode_batch` call (the Rust tokenizer spreads a batch over its threads)


def convert(
    set_id: str, rows: Iterable[dict], limit: int | None, tokenizer_path: str | None, first_index: int = 0, sink=None, progress=None,
    max_len: int | None = None, no_length_gate: bool = False, codec=None, allow_identity_skips: int | None = None,
    heldout_families=None, no_heldout_registry: bool = False, heldout_registry_sha256: str | None = None,
    carry: dict | None = None, carry_parts=(),
) -> tuple[list[str], dict]:
    """Convert up to `limit` selected rows. Returns (JSONL lines, manifest).

    With `sink` (a text file open for writing) the lines are written there as they are made and the returned
    list is empty, so a large set does not have to fit in memory; the manifest is the same.

    A row's id is `<set>/<row index in the source split>` (`first_index` is the index of the first
    row given), so ids stay unique when a source repeats its own ids (codeforces-cots has several
    generations per problem). The source's own id, if it has one, is kept as `source_id`.

    Rows are handled in chunks of `CHUNK_ROWS`: the trace segments of a chunk are counted in one batch call, then
    the final texts are encoded in one batch call. Output, counters and their order are those of row-by-row
    processing (the tokenizer's batch call returns what its single call returns); only the call pattern differs.
    """
    meta = licence_row(set_id)
    check_allowed(meta)
    try:
        revision = hub_revision(meta["source"])
    except UnpinnedSourceError as exc:
        raise UnpinnedSourceError(f"{set_id}: {exc}; pass --revisions-json (datasets.<hub id>.sha, see sft_v1_worklist.py fetch-hf)") from None
    adapter, id_field, _, select, select_note = ADAPTERS[set_id]
    heldout = frozenset(heldout_families or ())
    for fam in heldout:
        if not isinstance(fam, str) or not FAMILY_RE.fullmatch(fam):
            raise ValueError(f"held-out family {fam!r} is not a problem family (pf:<20 lowercase hex> or sha256:<64 lowercase hex>, see problem_family_keys_of)")
    if codec is not None and not heldout and not no_heldout_registry:
        raise ValueError("the native codec route needs a heldout family registry (heldout_families, CLI --heldout-families); "
                         "no_heldout_registry=True (CLI --no-heldout-registry) declares that none applies")
    heldout_hash = hashlib.sha256("\n".join(sorted(heldout)).encode("utf-8")).hexdigest() if heldout else None
    heldout_excluded = 0
    drop = team1_drop_ids(set_id)
    if codec is not None and tokenizer_path:
        raise SystemExit("give either a native codec or a legacy tokenizer file, not both")
    encoding_route = bool(tokenizer_path) or codec is not None
    if no_length_gate and max_len is not None:
        raise ValueError("give max_len or no_length_gate, not both")
    if no_length_gate and not encoding_route:
        raise ValueError("no_length_gate has no meaning without a tokenizer or a codec")
    if max_len is not None and not encoding_route:
        raise ValueError("max_len needs a tokenizer or a codec to count tokens (admission runs on the final ids)")
    if encoding_route and max_len is None and not no_length_gate:
        raise ValueError("max_len is required when ids are produced: give the profile length, or no_length_gate=True to declare none")
    if codec is not None:
        tok = None

        def count_many(texts: list[str]) -> list[int]:
            return codec.count_many(texts)

        counter = "native codec " + json.dumps(codec.provenance, sort_keys=True)
    elif tokenizer_path:
        from tokenizers import Tokenizer

        tok = Tokenizer.from_file(tokenizer_path)

        def count_many(texts: list[str]) -> list[int]:
            return [len(e.ids) for e in tok.encode_batch(texts, add_special_tokens=False)] if texts else []

        counter = "tokenizer sha256 " + hashlib.sha256(Path(tokenizer_path).read_bytes()).hexdigest()
    else:
        tok = None

        def count_many(texts: list[str]) -> list[int]:
            return [(len(t.encode("utf-8")) + 3) // 4 for t in texts]

        counter = "estimate: UTF-8 bytes / 4 (no tokenizer given)"

    lines: list[str] = []
    written = 0
    digest = hashlib.sha256()
    skipped: Counter = Counter()
    efforts: Counter = Counter()
    scanned = taken = tokens = trained = 0
    if carry:   # a resumed run (POST-004): the counters and the content hash of the parts already committed, so the manifest equals an uninterrupted run's
        scanned, taken, written, tokens, trained = (int(carry[k]) for k in ("scanned", "taken", "written", "tokens", "trained"))
        skipped.update(carry["skipped"])
        efforts.update(carry["effort"])
        for part in carry_parts:   # the plain bytes of the committed parts, in order (a .gz part is read through gzip)
            import gzip as _gz
            with (_gz.open(part, "rb") if str(part).endswith(".gz") else open(part, "rb")) as f:
                for block in iter(lambda: f.read(1 << 22), b""):
                    digest.update(block)
    last_report = time.monotonic()
    source = iter(enumerate(rows))
    finished = False
    last_idx = -1   # the source index of the last row read: a restart continues right after it
    while not finished:
        msgs_of: dict[int, list] = {}              # PT-009: adapted state lives for one chunk only (CHUNK_ROWS rows), never the whole source
        source_ids: dict[int, str] = {}
        turn_ids: dict[int, list | None] = {}      # row index -> ORIGINAL source indices of the assistant turns that are targets (Chat-v4)
        chunk: list[tuple[int, dict]] = []
        while len(chunk) < CHUNK_ROWS:
            try:
                index, row = next(source)
            except StopIteration:
                finished = True
                break
            last_idx = index
            scanned += 1
            if progress and scanned % 500 == 0 and time.monotonic() - last_report >= 2:
                last_report = time.monotonic()
                progress(scanned, written)
            if select and not select(row):
                continue
            taken += 1
            chunk.append((index, row))
            if limit and taken >= limit:
                finished = True
                break
        # stage 1: adapter, checks, probe render (per row); one batch call counts every trace segment of the chunk
        prepared: list[tuple[int, dict, list[dict] | None, list[str], str | None]] = []
        for index, row in chunk:
            try:
                if drop and isinstance(id_field, str) and str(row.get(id_field)) in drop:
                    raise Skip(TEAM1_V3_DROP_REASON)
                try:
                    messages = adapter(row)
                except (KeyError, TypeError, AttributeError) as exc:
                    raise Skip(f"missing or malformed field ({type(exc).__name__})") from None
                turn_ids[index] = [m.get("turn") for m in messages if m["role"] == "assistant" and m.get("train", True)] if any("turn" in m for m in messages) else None
                msgs_of[index] = messages
                if callable(id_field):
                    source_ids[index] = id_field(row)
                prepared.append((index, row, messages, prepare_row(messages), None))
            except Skip as exc:
                prepared.append((index, row, None, [], str(exc)))
        counts = iter(count_many([seg for p in prepared for seg in p[3]]))
        # stage 2: effort tier, final render, spans
        outcomes: list[tuple[int, dict, tuple[str, str, list] | None, str | None]] = []
        for index, row, messages, segments, reason in prepared:
            if reason is not None:
                outcomes.append((index, row, None, reason))
                continue
            try:
                outcomes.append((index, row, finish_row(messages, [next(counts) for _ in segments]), None))
            except Skip as exc:
                outcomes.append((index, row, None, str(exc)))
        if codec is not None:
            todo = [o for o in outcomes if o[2]]
            encodings = iter(codec.encode_many([(o[2][1], o[2][2], msgs_of[o[0]]) for o in todo]))      # one encoder call for the chunk
        else:
            encodings = iter(count_encodings(tok, [o[2][1] for o in outcomes if o[2]]) if tok else [])
        for index, row, done, reason in outcomes:
            if reason is not None:
                skipped[reason] += 1
                continue
            effort, text, spans = done
            env = None
            if set_id in ENV_SET_KINDS:
                try:
                    env = env_identity.from_row(row, set_id, meta["source"], ENV_SET_KINDS[set_id])
                except env_identity.EnvIdentityError as exc:
                    if tok or codec is not None:
                        next(encodings)                  # keep the encodings aligned with the rows
                    skipped[f"environment identity: {exc}"] += 1
                    continue
            keys = problem_family_keys_of(msgs_of[index])
            family = keys[0]
            if heldout and any(post_adapters.exclude_families([{"family": k}], heldout)[1] for k in keys):   # DATA-04, the existing helper, per key form
                if tok or codec is not None:
                    next(encodings)                      # keep the encodings aligned with the rows
                skipped[HELDOUT_FAMILY_REASON] += 1
                heldout_excluded += 1
                continue
            enc = next(encodings) if (tok or codec is not None) else None
            if isinstance(enc, str):
                skipped[enc] += 1
                continue
            if enc is not None:                      # final encoding first, then admission (PT-010)
                row_mask = enc.mask if codec is not None else token_mask(spans, enc.offsets)
                try:
                    admit_encoded(len(enc.ids), sum(row_mask), max_len)
                except Skip as exc:
                    skipped[str(exc)] += 1
                    continue
            efforts[effort] += 1
            sample = {"id": f"{set_id}/{first_index + index}", "set": set_id}
            if callable(id_field):
                sample["source_id"] = source_ids[index]
            elif id_field:
                sample["source_id"] = row.get(id_field)
            if set_id == "sft-stem-code-openthoughts3":
                sample["source"] = row.get("source")
            sample.update(effort=effort, text=text, train_spans=[list(s) for s in spans], problem_family=family)
            if env is not None:
                sample["environment"] = env
            if turn_ids.get(index) is not None:
                sample["train_turns"] = turn_ids[index]
            if tok or codec is not None:
                sample["input_ids"] = enc.ids
                sample["loss_mask"] = row_mask
                if codec is not None:
                    sample["turns"] = enc.turns
                tokens += len(enc.ids)
                trained += sum(sample["loss_mask"])
            if codec is not None:
                codec.seal(sample)                   # a converter row IS an sft-record-v1 record (PT-001)
            line = json.dumps(sample, ensure_ascii=False) + "\n"
            written += 1
            digest.update(line.encode("utf-8"))
            if sink is not None:
                sink.write(line)
            else:
                lines.append(line)
        if sink is not None and hasattr(sink, "chunk_done"):
            # a part ends only at a chunk boundary: here the counters are exact for every row before `next_index`, so a restart can begin there (POST-004)
            sink.chunk_done({"next_index": first_index + last_idx + 1, "scanned": scanned, "taken": taken,
                             "written": written, "tokens": tokens, "trained": trained, "skipped": dict(skipped), "effort": {e: efforts[e] for e in EFFORTS}, "finished": finished})

    if set_id in ENV_SET_KINDS:
        identity_skips = sum(n for reason, n in skipped.items() if reason.startswith("environment identity:"))
        allowed = allow_identity_skips if allow_identity_skips is not None else int(0.05 * taken)
        if identity_skips > allowed:
            raise IdentityGateError(
                f"{set_id}: {identity_skips} of {taken} rows were skipped for the environment-identity rule "
                + (f"(allowance {allowed})" if allow_identity_skips is not None else "(more than 5%)")
                + f"; the source columns are probably not the ones env_identity.COLUMNS looks for. Counted reasons: "
                + "; ".join(f"{r} x{n}" for r, n in skipped.items() if r.startswith("environment identity:"))
                + ". Pin the right columns, or pass allow_identity_skips=N (CLI --allow-identity-skips N) to accept N such rows on purpose.")
        if taken > 0 and written == 0 and allow_identity_skips is None:
            raise IdentityGateError(f"{set_id}: no row converted out of {taken}; pass allow_identity_skips=N (CLI --allow-identity-skips N) only if that is intended")

    manifest = {
        **meta,
        "hub_revision": revision,
        "rows_scanned": scanned,
        "rows_in": taken,
        "rows": written,
        "skipped": dict(skipped.most_common()),
        "effort": {e: efforts[e] for e in EFFORTS},
        "content_sha256": digest.hexdigest(),
        "effort_counter": counter,
        "selection": select_note or "all rows",
        "max_len": max_len,
    }
    if tok or codec is not None:
        manifest["tokens"], manifest["trained_tokens"] = tokens, trained
    manifest["route"] = "native" if codec is not None else ("legacy-tokenizer" if tok else "estimate")
    if codec is not None:
        manifest["codec"] = codec.provenance
    if heldout:
        manifest["heldout_registry"] = {"keys": len(heldout), "sha256": heldout_hash, "excluded": heldout_excluded,
                                        **({"registry_sha256": heldout_registry_sha256} if heldout_registry_sha256 else {})}
    elif codec is not None:
        manifest["heldout_registry"] = {"keys": 0, "sha256": None, "excluded": 0, "opt_out": True}
    return lines, manifest


def count_encodings(tok, texts: list[str]) -> list:
    """Encodings of the final texts in one batch call (offsets are kept for the loss mask)."""
    return tok.encode_batch(texts, add_special_tokens=False) if texts else []


# --- input -----------------------------------------------------------------------------------

def read_rows(path: Path) -> Iterator[dict]:
    if path.suffix == ".parquet":
        import pyarrow.parquet as pq

        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            yield from batch.to_pylist()
    else:
        with path.open(encoding="utf-8") as f:
            for line in f:
                yield json.loads(line)


def hf_rows(dataset: str, config: str, split: str, offset: int, n: int) -> Iterator[dict]:
    """First rows of a public Hugging Face set through the datasets-server API (100 per call)."""
    for start in range(offset, offset + n, 100):
        query = urllib.parse.urlencode({"dataset": dataset, "config": config, "split": split,
                                        "offset": start, "length": min(100, offset + n - start)})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(f"https://datasets-server.huggingface.co/rows?{query}", timeout=120) as r:
                    page = json.load(r)["rows"]
                break
            except (OSError, ValueError, KeyError, http.client.HTTPException):
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        if not page:
            return
        for want, item in enumerate(page, start):
            # never convert a truncated cell or a row from the wrong offset
            if item["row_idx"] != want or item.get("truncated_cells"):
                raise RuntimeError(f"datasets-server row {want}: got row_idx {item['row_idx']}, "
                                   f"truncated {item.get('truncated_cells')}")
            yield item["row"]


class _RangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file through HTTP range requests (for parquet footers and row groups)."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        request = urllib.request.Request(url, headers={"Range": "bytes=0-0"})
        with hub_urlopen(request, timeout=120) as r:
            self.size = int(r.headers["Content-Range"].rsplit("/", 1)[1])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = 0) -> int:
        self.pos = (offset, self.pos + offset, self.size + offset)[whence]
        return self.pos

    def readinto(self, buffer) -> int:
        want = min(len(buffer), self.size - self.pos)
        if want <= 0:
            return 0
        for attempt in range(5):
            try:
                request = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + want - 1}"})
                with hub_urlopen(request, timeout=120) as r:
                    data = r.read()
                break
            except (OSError, http.client.HTTPException):
                if attempt == 4:
                    raise
                time.sleep(5 * (attempt + 1))
        global BYTES_READ
        buffer[: len(data)] = data
        self.pos += len(data)
        BYTES_READ += len(data)
        _guard_bytes()
        return len(data)


_ACQ_CACHE: dict = {}


def acquisition(dataset: str):
    """The acquisition-receipt entry of `dataset` when local mode is on (G10_LOCAL_ROOT), else None. Local mode REQUIRES G10_ACQ_RECEIPT (POST-011)."""
    root = os.environ.get("G10_LOCAL_ROOT")
    if not root:
        return None
    rp = os.environ.get("G10_ACQ_RECEIPT")
    if not rp:
        raise SystemExit("G10_LOCAL_ROOT is set but G10_ACQ_RECEIPT is not: a local copy must come with its acquisition receipt (acquisition.py make): exact commit, file list, size and sha256 of every file")
    if rp not in _ACQ_CACHE:
        _ACQ_CACHE[rp] = _load("g10_acquisition", Path(__file__).resolve().parent / "acquisition.py").load(rp)
    entry = _ACQ_CACHE[rp]["datasets"].get(dataset)
    if entry is None:
        raise SystemExit(f"local mode: {dataset} is not in the acquisition receipt {rp}; local mode never reads the Hub")
    if entry["commit"] != hub_revision(dataset):
        raise SystemExit(f"local mode: the receipt's commit {entry['commit'][:12]} for {dataset} is not the pinned commit {hub_revision(dataset)[:12]}")
    return entry


def raw_local_path(dataset: str, path: str) -> Path | None:
    """The unverified path of a staged file (a downloader's work area, where a file may still be incomplete). Never use it to READ source rows: `local_path` does that."""
    root = os.environ.get("G10_LOCAL_ROOT")
    if not root:
        return None
    p = Path(root) / dataset / path
    return p if p.exists() else None


def local_path(dataset: str, path: str) -> Path | None:
    """`$G10_LOCAL_ROOT/<dataset>/<path>` in local mode: only a file of the acquisition receipt, verified against its size and sha256 before it is read. A path that is not in the
    receipt is refused, never fetched from the Hub and never taken from whatever else is in the folder."""
    entry = acquisition(dataset)
    if entry is None:
        return None
    root = Path(os.environ["G10_LOCAL_ROOT"])
    if path in (".", ""):
        return root / dataset
    if path in entry["files"]:
        _load("g10_acquisition", Path(__file__).resolve().parent / "acquisition.py").verify_file(root, dataset, path, entry)
        return root / dataset / path
    if any(f.startswith(path.rstrip("/") + "/") for f in entry["files"]):
        return root / dataset / path
    raise SystemExit(f"local mode: {dataset}/{path} is not in the acquisition receipt; local mode never falls back to the network")


class _DropAuthOnRedirect(urllib.request.HTTPRedirectHandler):
    """The Hub answers a file request with a redirect to a signed storage URL. The login token goes to huggingface.co only, never along the redirect."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and urllib.parse.urlsplit(newurl).hostname != urllib.parse.urlsplit(req.full_url).hostname:
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


_HUB_OPENER = urllib.request.build_opener(_DropAuthOnRedirect)


def hub_urlopen(url, timeout=120, headers=None):
    """urlopen for a Hub URL. When the environment has HF_TOKEN, a request to huggingface.co carries it (a gated dataset the user has accepted reads with it); without it
    the request is anonymous, as before. The token is never printed or stored."""
    request = url if isinstance(url, urllib.request.Request) else urllib.request.Request(url)
    for k, v in (headers or {}).items():
        request.add_header(k, v)
    token = os.environ.get("HF_TOKEN")
    if token and urllib.parse.urlsplit(request.full_url).hostname == "huggingface.co":
        request.add_header("Authorization", f"Bearer {token.strip()}")
        return _HUB_OPENER.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def hub_tree(dataset: str, opener=hub_urlopen) -> list[dict]:
    """Every entry of the dataset repo at its pinned revision. The Hub returns about 1,000 entries a page and names the next page in the Link header; a listing that stops at
    the first page would silently drop the files of a repo with more than 1,000 (Nemotron-Post-Training, SWE-ZERO-12M, FLAN)."""
    url = f"https://huggingface.co/api/datasets/{dataset}/tree/{hub_revision(dataset)}?recursive=1"
    out: list[dict] = []
    while url:
        for attempt in range(4):
            try:
                with opener(url, timeout=60) as r:
                    out += json.load(r)
                    link = r.headers.get("Link", "") if getattr(r, "headers", None) else ""
                break
            except OSError:
                if attempt == 3:
                    raise
                time.sleep(5 * (attempt + 1))
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return out


def expand_paths(dataset: str, spec: str) -> list[str]:
    """`a|b` is a list of files; `glob:dir/` is every .parquet or .jsonl file directly under that prefix."""
    if spec.startswith("glob:"):
        prefix, _, suffix = spec[5:].partition("*")  # `glob:data/*.parquet` keeps one file type
        entry = acquisition(dataset)
        if entry is not None:   # local mode: the selection is the RECEIPT's file list, not whatever the folder holds
            names = sorted(f for f in entry["files"] if f.startswith(prefix) and f.endswith(suffix or (".parquet", ".jsonl")))
            if not names:
                raise SystemExit(f"no data files under {prefix} in the acquisition receipt of {dataset}")
            return names
        tree = hub_tree(dataset)
        names = sorted(x["path"] for x in tree if x["path"].startswith(prefix)
                       and x["path"].endswith(suffix or (".parquet", ".jsonl")))
        if not names:
            raise SystemExit(f"no data files under {prefix} in {dataset}")
        return names
    return spec.split("|")


def hf_file_rows(dataset: str, path: str, offset: int, n: int) -> Iterator[dict]:
    """Rows of one or several data files (see `expand_paths`), counted across the files in order.

    A connection reset in the middle of a file is retried from the row where it stopped.
    """
    skipped = left = 0
    for each in expand_paths(dataset, path):
        done = 0
        if skipped < offset and each.endswith(".parquet"):   # a resume: the rows before the cursor are counted from the Parquet footer, not read one by one
            rows_in = parquet_num_rows(dataset, each)
            done = min(rows_in, offset - skipped)
            skipped += done
            if done == rows_in:   # the whole file lies before the cursor: not opened again
                continue
        for attempt in range(8):
            try:
                for row in _one_file_rows(dataset, each, done, n):
                    done += 1
                    if skipped < offset:
                        skipped += 1
                        continue
                    yield row
                    left += 1
                    if left >= n:
                        return
                break
            except (OSError, http.client.HTTPException):  # URLError, connection reset, short read, IncompleteRead
                if attempt == 7:
                    raise
                time.sleep(10 * (attempt + 1))


def parquet_num_rows(dataset: str, path: str) -> int:
    """The row count in the footer of one Parquet data file: the local copy in local mode, else a few range requests to the Hub (the footer only)."""
    import pyarrow.parquet as pq

    local = local_path(dataset, path)
    if local is not None and local.is_file():
        return pq.ParquetFile(local).metadata.num_rows
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{hub_revision(dataset)}/{urllib.parse.quote(path)}"
    for attempt in range(8):
        try:
            return pq.ParquetFile(io.BufferedReader(_RangeFile(url), buffer_size=1 << 16)).metadata.num_rows
        except (OSError, http.client.HTTPException):
            if attempt == 7:
                raise
            time.sleep(10 * (attempt + 1))


def _row_groups_from(pf, offset: int) -> tuple[list[int], int]:
    """The row groups of a Parquet file from the one that holds row `offset` on, and the number of the first row of that group. The groups before it are neither
    fetched nor decoded (a resume starts at its cursor)."""
    first = 0
    for i in range(pf.metadata.num_row_groups):
        rows = pf.metadata.row_group(i).num_rows
        if first + rows > offset:
            return list(range(i, pf.metadata.num_row_groups)), first
        first += rows
    return [], first


def _local_file_rows(file: Path, offset: int, n: int) -> Iterator[dict]:
    """The same rows as `_one_file_rows`, from a file on disk."""
    global BYTES_READ
    taken = 0
    if file.suffix == ".parquet":
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(file)
        per_row = file.stat().st_size / max(pf.metadata.num_rows, 1)
        groups, taken = _row_groups_from(pf, offset)
        for batch in pf.iter_batches(batch_size=64, row_groups=groups) if groups else ():
            BYTES_READ += int(per_row * batch.num_rows)
            if taken + batch.num_rows <= offset:   # before the cursor, in its row group: counted, not turned into Python objects
                taken += batch.num_rows
                continue
            for row in batch.to_pylist():
                if taken >= offset + n:
                    return
                if taken >= offset:
                    yield row
                taken += 1
        return
    if file.suffix == ".tsv":
        with open(file, "rb") as f:
            yield from tsv_rows(iter(lambda: f.read(1 << 20), b""), offset, n)
        return
    if file.suffix == ".json":  # one JSON array (xLAM, 96 MB): read whole
        BYTES_READ += file.stat().st_size
        yield from json.loads(file.read_text(encoding="utf-8"))[offset:offset + n]
        return
    with open(file, "rb") as f:
        for line in f:
            BYTES_READ += len(line)
            if taken >= offset + n:
                return
            if taken >= offset:
                yield json.loads(line)  # the file was checked against the Hub sha256 when it was downloaded
            taken += 1


def tsv_rows(chunks: Iterable[bytes], offset: int, n: int) -> Iterator[dict]:
    """Rows `offset` to `offset + n` of a tab-separated file with a header line (WildJailbreak train.tsv), read as the bytes arrive. Fields may be quoted and may hold line
    breaks, as pandas reads them. A field longer than the csv module's default limit is allowed. A download that ends mid-record is the caller's retry (OSError)."""
    global BYTES_READ
    csv.field_size_limit(1 << 27)
    decode = codecs.getincrementaldecoder("utf-8")()

    def lines():
        global BYTES_READ
        tail = ""
        for chunk in chunks:
            BYTES_READ += len(chunk)
            tail += decode.decode(chunk)
            parts = tail.split("\n")
            tail = parts.pop()
            for part in parts:
                yield part + "\n"
        tail += decode.decode(b"", final=True)
        if tail:
            yield tail

    for taken, row in enumerate(csv.DictReader(lines(), delimiter="\t")):
        if taken >= offset + n:
            return
        if taken >= offset:
            yield row


def json_array_rows(chunks: Iterable[bytes], offset: int, n: int, what: str = "file") -> Iterator[dict]:
    """Rows `offset` to `offset + n` of one top-level JSON array of objects, parsed while the bytes arrive.

    A single .json file (OpenHermes-2.5, WizardLM, glaive-function-calling-v2, ToolACE) has no line breaks to stream by, so the
    array is decoded one element at a time from a growing buffer and the read stops after the last row that is needed.
    A download that ends before the closing bracket raises OSError (hf_file_rows retries it); an element that is not an object or a
    file that is not an array raises ValueError.
    """
    global BYTES_READ
    decoder, text = json.JSONDecoder(), codecs.getincrementaldecoder("utf-8")()
    source = iter(chunks)
    buf, pos, taken, opened, eof = "", 0, 0, False, False
    while True:
        while pos < len(buf) and buf[pos] in " \t\r\n,":
            pos += 1
        obj = end = None
        if pos < len(buf):
            if not opened:
                if buf[pos] != "[":
                    raise ValueError(f"{what} is not a JSON array")
                opened, pos = True, pos + 1
                continue
            if buf[pos] == "]":
                return
            try:
                obj, end = decoder.raw_decode(buf, pos)
            except json.JSONDecodeError:
                obj = None                      # the element is cut by the end of the buffer: read more
        if obj is None:
            if eof:
                raise OSError(f"truncated JSON array in {what} at row {taken}")
            raw = next(source, None)
            if raw is None:
                eof = True
                buf += text.decode(b"", final=True)
            else:
                BYTES_READ += len(raw)
                _guard_bytes()
                if pos > (1 << 20):
                    buf, pos = buf[pos:], 0
                buf += text.decode(raw)
            continue
        if not isinstance(obj, dict):
            raise ValueError(f"{what} row {taken} is not an object")
        pos = end
        if taken >= offset + n:
            return
        if taken >= offset:
            yield obj
        taken += 1


def _one_file_rows(dataset: str, path: str, offset: int, n: int) -> Iterator[dict]:
    """First rows of one data file in a public Hugging Face dataset repo (.jsonl or .parquet), read from the start.

    Only the bytes needed are fetched: a .jsonl is streamed and closed after the last row, a .parquet is read
    row group by row group through range requests. Rows are never truncated, unlike the datasets-server API.
    """
    url = f"https://huggingface.co/datasets/{dataset}/resolve/{hub_revision(dataset)}/{urllib.parse.quote(path)}"
    taken = 0
    local = local_path(dataset, path)
    if local is not None and local.is_file():
        yield from _local_file_rows(local, offset, n)
        return
    if path.endswith(".json"):  # one JSON array, not lines: streamed and closed after the last row that is needed
        with hub_urlopen(url, timeout=120) as r:
            yield from json_array_rows(iter(lambda: r.read(1 << 20), b""), offset, n, f"{dataset}/{path}")
        return
    if path.endswith(".tsv"):  # a tab-separated file with a header (WildJailbreak): streamed and closed after the last row that is needed
        with hub_urlopen(url, timeout=120) as r:
            yield from tsv_rows(iter(lambda: r.read(1 << 20), b""), offset, n)
        return
    if path.endswith(".parquet"):
        import pyarrow.parquet as pq

        pf = pq.ParquetFile(io.BufferedReader(_RangeFile(url), buffer_size=4 << 20))
        groups, taken = _row_groups_from(pf, offset)
        for batch in pf.iter_batches(batch_size=64, row_groups=groups) if groups else ():
            if taken + batch.num_rows <= offset:   # before the cursor, in its row group: counted, not turned into Python objects
                taken += batch.num_rows
                continue
            for row in batch.to_pylist():
                if taken >= offset + n:
                    return
                if taken >= offset:
                    yield row
                taken += 1
        return
    with hub_urlopen(url, timeout=120) as r:
        global BYTES_READ
        for line in r:
            BYTES_READ += len(line)
            _guard_bytes()
            if taken >= offset + n:
                return
            if taken >= offset:
                try:
                    if not line.endswith(b"\n") and not r.isclosed():
                        raise ValueError("line cut short")
                    yield json.loads(line)
                except ValueError as exc:  # a connection that drops mid-line gives a cut-off last line: retry
                    raise OSError(f"truncated download in {path} at row {taken}: {exc}") from None
            taken += 1


class RollingSink:
    """Write JSONL lines into `<prefix>.partNNNN.jsonl` files of about `mb` MB each.

    A part is written under a `.tmp` name, fsynced and renamed when it is complete, so a reader that looks for `*.jsonl` only ever sees whole parts. A part
    ends only at a chunk boundary (convert() calls chunk_done), where its counters are exact: the sidecar `<part>.cursor.json` holds the cumulative state and
    the source index at which a restart continues (POST-004). `start_part` numbers the first part of a resumed run.
    """

    def __init__(self, prefix: Path, mb: float, start_part: int = 0):
        self.prefix, self.limit, self.n, self.size, self.f = Path(prefix), int(mb * 1e6), start_part, 0, None
        self.parts: list[Path] = []
        self.snapshot = None

    def _open(self):
        self.f = open(f"{self.prefix}.part{self.n:04d}.jsonl.tmp", "w", encoding="utf-8", newline="")
        self.size = 0

    def _close(self):
        if self.f:
            self.f.flush()
            os.fsync(self.f.fileno())
            self.f.close()
            final = Path(f"{self.prefix}.part{self.n:04d}.jsonl")
            side = Path(f"{final}.cursor.json")       # the sidecar first: the rename of the part is the signal a reader acts on, and it must find the cursor already there
            Path(f"{side}.tmp").write_text(json.dumps(self.snapshot or {}, sort_keys=True), encoding="utf-8")
            Path(f"{side}.tmp").rename(side)
            Path(f"{final}.tmp").rename(final)
            self.parts.append(final)
            self.f, self.n = None, self.n + 1

    def write(self, line: str) -> None:
        if self.f is None:
            self._open()
        self.f.write(line)
        self.size += len(line.encode("utf-8"))

    def chunk_done(self, snapshot: dict) -> None:
        self.snapshot = snapshot
        if self.f is not None and (self.size >= self.limit or snapshot.get("finished")):
            self._close()

    def close(self) -> None:
        self._close()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", required=True, choices=sorted(ADAPTERS))
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", type=Path, help="local .parquet or .jsonl with the set's own columns")
    src.add_argument("--hf-rows", type=int, help="refused: the datasets-server serves main, not a pinned commit (use --hf-file with --revisions-json)")
    src.add_argument("--hf-file", type=int, metavar="N",
                     help="read N rows from the set's own file in the Hub repo (ranged download, no row-size limit)")
    ap.add_argument("--hf-offset", type=int, default=0)
    ap.add_argument("--limit", type=int, help="stop after this many selected rows")
    ap.add_argument("--dictionary-dir", type=Path,
                    help="PRODUCTION route: the final dictionary folder (verified in full before any row is read); with --encoder. Rows are persisted as sft-record-v1 records")
    ap.add_argument("--encoder", type=Path, help="PRODUCTION route: the encoder binary that goes with --dictionary-dir")
    ap.add_argument("--expect-dictionary-sha", help="the dictionary_sha256 this run is pinned to; a different dictionary is refused")
    ap.add_argument("--no-heldout-registry", action="store_true",
                    help="native route only: declare that no heldout registry applies (recorded in the manifest); otherwise --heldout-families is required")
    ap.add_argument("--tokenizer", help="LEGACY route: tokenizer.json for token counts, input_ids and loss_mask (tokenizers file, not the final dictionary; its rows are not sft-record-v1)")
    ap.add_argument("--max-len", type=int, default=None, help="profile length: a row with more tokens after final encoding is refused whole (required with --tokenizer unless --no-length-gate; refused without one)")
    ap.add_argument("--allow-identity-skips", type=int, default=None, metavar="N",
                    help="environment-bound sets (SWE, terminal): accept up to N rows skipped for a missing/malformed environment identity; "
                         "without it more than 5%% skipped, or no row converted, is an error")
    ap.add_argument("--no-length-gate", action="store_true", help="declare that no profile length applies (with --tokenizer)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--file-spec", help="with --hf-file: read this file (or `a|b` list) instead of the set's whole source")
    ap.add_argument("--index-base", type=int, help="ids start at <set>/<this number> (for parallel runs on file groups)")
    ap.add_argument("--roll-mb", type=float, help="write <out>.partNNNN.jsonl parts of about this size instead of one file")
    ap.add_argument("--part-start", type=int, default=0, help="resume (POST-004): number the first new part from this (with --carry, --hf-offset and --index-base at the cursor)")
    ap.add_argument("--carry", type=Path, help="resume: the cursor sidecar of the last committed part (its cumulative counters)")
    ap.add_argument("--carry-parts", nargs="*", default=[], type=Path, help="resume: the committed parts, in order, whose bytes go into content_sha256")
    ap.add_argument("--progress", type=Path, help="rewrite this JSON file every few seconds with rows and bytes read")
    ap.add_argument("--heldout-families", type=Path,
                    help="file with one held-out problem family key per line, pf:<20 hex> (post_adapters.problem_family) or sha256:<64 hex> (the OCR2 handoff's problem_family_key): their rows are skipped and counted")
    ap.add_argument("--heldout-registry", type=Path,
                    help="a reviewed held-out family registry built by heldout_registry.py (OCR2 sha256 keys mapped to the converter's pf: keys); needs --heldout-registry-sha256")
    ap.add_argument("--heldout-registry-sha256", help="the sha256 of --heldout-registry that a reviewer pinned; a different file is refused")
    ap.add_argument("--revisions-json", type=Path,
                    help="JSON with datasets.<hub id>.sha (see sft_v1_worklist.py fetch-hf): Hub reads use these commits, not main")
    a = ap.parse_args()
    if a.hf_rows is not None:   # PT-009: an unpinned read has no default to main, and the datasets-server cannot be pinned
        ap.error("--hf-rows is refused: the datasets-server serves main, not a pinned commit; "
                 "use --hf-file N with --revisions-json, or --input with a local copy")
    if a.revisions_json:
        REVISIONS.update({repo: v["sha"] for repo, v in json.loads(a.revisions_json.read_text(encoding="utf-8"))["datasets"].items()
                          if v.get("sha")})

    heldout = ([l.strip() for l in a.heldout_families.read_text(encoding="utf-8").splitlines() if l.strip()] if a.heldout_families else None)
    if a.heldout_registry_sha256 and not a.heldout_registry:
        raise SystemExit("--heldout-registry-sha256 needs --heldout-registry")
    if a.heldout_registry:
        registry = _load("g10_heldout_registry", Path(__file__).resolve().parent / "heldout_registry.py")
        try:
            heldout = sorted(set(heldout or ()) | registry.load(a.heldout_registry, a.heldout_registry_sha256))
        except registry.RegistryError as exc:
            raise SystemExit(f"--heldout-registry: {exc}" + ("" if a.heldout_registry_sha256 else " (give --heldout-registry-sha256)")) from None
    meta = licence_row(a.set)
    check_allowed(meta)
    codec = None
    if a.dictionary_dir or a.encoder:
        if not (a.dictionary_dir and a.encoder):
            raise SystemExit("the native route needs both --dictionary-dir and --encoder" + ("" if a.encoder else " (--encoder is missing)") + ("" if a.dictionary_dir else " (--dictionary-dir is missing)"))
        if a.tokenizer:
            raise SystemExit("give either the native route (--dictionary-dir and --encoder) or the legacy --tokenizer, not both")
        if not heldout and not a.no_heldout_registry:
            raise SystemExit("the native route needs a heldout registry (--heldout-families FILE), or --no-heldout-registry to declare that none applies")
        if a.max_len is None and not a.no_length_gate:
            raise SystemExit("--max-len is required on the native route (or --no-length-gate)")
        try:   # verified here, before any row is read
            codec = _native().NativeCodec.from_dirs(str(a.dictionary_dir), str(a.encoder), expect_sha=a.expect_dictionary_sha)
        except (FileNotFoundError, ImportError, RuntimeError, ValueError) as exc:     # RuntimeError: tokenize_stage.DictionaryError
            raise SystemExit(f"native route refused: {type(exc).__name__}: {exc}") from None
    elif a.no_heldout_registry or a.expect_dictionary_sha:
        raise SystemExit("--no-heldout-registry and --expect-dictionary-sha belong to the native route (--dictionary-dir and --encoder)")
    if a.input:
        rows, where = read_rows(a.input), f"file {a.input.name}"
    elif a.hf_file:
        kind, path = ADAPTERS[a.set][2]
        path = a.file_spec or path
        reader = {"oasst2": oasst2_threads, "aya": aya_collection_rows}.get(kind, hf_file_rows)
        if kind == "aya" and a.part_start:     # a resume: the cursor counts stream rows, not rows per subset
            rows = aya_resume_rows(meta["source"], path, a.hf_offset, a.hf_file)
        else:
            rows = reader(meta["source"], path, a.hf_offset, a.hf_file)
        where = f"hub file {meta['source']} {path} rows {a.hf_offset}..{a.hf_offset + a.hf_file - 1}"
    else:
        config, split = ADAPTERS[a.set][2]
        rows = hf_rows(meta["source"], config, split, a.hf_offset, a.hf_rows)
        where = f"datasets-server {meta['source']} {config}/{split} rows {a.hf_offset}..{a.hf_offset + a.hf_rows - 1}"
    a.out.parent.mkdir(parents=True, exist_ok=True)
    first = a.index_base if a.index_base is not None else (a.hf_offset if (a.hf_rows or a.hf_file) else 0)

    def report(scanned: int, written: int) -> None:
        if a.progress:
            tmp = Path(f"{a.progress}.tmp")
            tmp.write_text(json.dumps({"rows_scanned": scanned, "rows": written, "bytes_read": BYTES_READ,
                                       "at": time.time()}), encoding="utf-8")
            tmp.replace(a.progress)

    carry = json.loads(a.carry.read_text(encoding="utf-8")) if a.carry else None
    if carry and not a.roll_mb:
        raise SystemExit("--carry belongs to a rolling run (--roll-mb)")
    if a.roll_mb:
        sink = RollingSink(a.out, a.roll_mb, a.part_start)
        _, manifest = convert(a.set, rows, a.limit, a.tokenizer, first, sink, report, max_len=a.max_len, no_length_gate=a.no_length_gate, codec=codec,
                               allow_identity_skips=a.allow_identity_skips, heldout_families=heldout, no_heldout_registry=a.no_heldout_registry,
                               heldout_registry_sha256=a.heldout_registry_sha256, carry=carry, carry_parts=a.carry_parts)
        sink.close()
        manifest["parts"] = [p.name for p in sink.parts]
        manifest_path = Path(f"{a.out}.manifest.json")
    else:
        with open(a.out, "w", encoding="utf-8", newline="") as sink:
            _, manifest = convert(a.set, rows, a.limit, a.tokenizer, first, sink, report, max_len=a.max_len, no_length_gate=a.no_length_gate, codec=codec,
                               allow_identity_skips=a.allow_identity_skips, heldout_families=heldout, no_heldout_registry=a.no_heldout_registry,
                               heldout_registry_sha256=a.heldout_registry_sha256)
        manifest_path = Path(f"{a.out}.manifest.json")
    report(manifest["rows_scanned"], manifest["rows"])
    manifest["input"] = where
    manifest["index_base"] = first
    if a.hf_file:
        manifest["hub_revision"] = hub_revision(meta["source"])
    manifest_path.write_text(json.dumps(manifest, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({k: manifest[k] for k in ("set", "rows_in", "rows", "skipped", "effort", "content_sha256")}, ensure_ascii=False))


if __name__ == "__main__":
    main()
