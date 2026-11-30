# Chat format and vLLM marker check on the frozen tokenizer (p1536)

**Question.** On the frozen tokenizer, is every G10 chat marker exactly one special token with its agreed id, in Team 10's chat format (training) and as vLLM loads it (serving)? And do vLLM's parsers find those markers?

**Answer (v1, 16 Nov).** Yes for the tokenizer: 0 failures. All 9 chat markers are one special token with the id in G10's spec, in `tokenizers` and in vLLM, and G10's `render.py` and `chat_template.jinja` give identical ids. **No for vLLM's stock parsers:** every stock parser that loads binds to other tokens (the baseline's `<think>`, `</think>`, `<tool_call>`, `</tool_call>`, or `<|unk|>`), never to a G10 marker. Serving needs a G10 parser and the `<|im_end|>` stop id (findings 1 and 2).

| | |
|---|---|
| Tokenizer | p1536, `tokenizer.json` sha256 `e6b93a93a60520d7b1af2e9242485f443b5596a1e116b8f8798d83bbad25a64b` (frozen 16 Nov, `release/README.md`); `release/verify_release.py`: PASS |
| Run (v1) | 16 Nov 2026, hosted notebook (Linux, T4 runtime; no GPU work is done) |
| Versions | Python 3.13.18, tokenizers 0.23.3, transformers 5.20.2, jinja2 3.1.6, vllm 0.33.0 |
| Script | `harness/chat_format_check.py` |
| Result (v1) | **PASS: 0 failed, 5 notes**. v2 (30 Nov): **PASS, 0 failed, 9 notes**. v3 (30 Nov, after #1072): **PASS, 0 failed, 8 notes**, see below |

## v3 (30 Nov 2026): re-run after Team 10's #1072

**Why a re-run.** Team 10's #1072 (merged 30 Nov 18:29 IST) changed `chat_template.jinja` so an assistant turn's think span is read from `think`, else `reasoning_content`, else `reasoning` (finding 7). `release/tokenizer_config.json` now embeds that template, byte for byte.

**Answer (v3).** Still 0 failures. Finding 7 is fixed: the C2 `reasoning_content` request now gives exactly G10's training text (it was a NOTE in v2). Every other row gives the v2 result.

| | |
|---|---|
| Tokenizer | p1536, sha256 `e6b93a93…a64b` (A0); `verify_release.py`: PASS |
| Template | `chat_template.jinja` sha256 `b50f38045320…` (bf8be27, #1072) = `release/tokenizer_config.json` `chat_template` (C0 PASS) |
| `release/tokenizer_config.json` | sha256 `f0f13443fbbe…` (was `cd0ac46513f3…`); only `chat_template` changed; `SHA256SUMS` updated |
| Run | 30 Nov 2026, Linux; repo `main` at b1e4771 plus this change; script sha256 `94b7dc21…` (unchanged), G10 `render.py` `84770ad2c8b1…`, `sft/convert.py` `6d92d1dce1fb…` |
| Versions | Python 3.13.18, tokenizers 0.23.3, transformers 5.20.2, jinja2 3.1.6, vllm 0.33.0 (same as v2) |
| Command | `python teams/03-tokenizer/harness/chat_format_check.py --vllm --out chat_format_check.json` |
| Result | **PASS: 0 failed, 8 notes** (v2: 9; the C2 `reasoning_content` NOTE is now PASS) |

| Check | v2 | v3 |
|---|---|---|
| C0 embedded template == G10 `chat_template.jinja` | PASS (`b00137fe…`) | PASS (`b50f3804…`) |
| C1 release template via `transformers` == `render.py`, 35 conversations | PASS | PASS |
| C2 `reasoning_content` on an earlier assistant turn | NOTE (finding 7) | **PASS**: served text and ids == G10 training text |
| C2 other 4 requests, C3, C4, C5, C6 | 3 PASS, 1 NOTE (finding 6); NOTE; NOTE; PASS; PASS + 2 INFO | same |
| A0–A7, B0–B6 | 0 failed | same |

Under vLLM 0.33.0, which passes earlier-turn reasoning on as `reasoning` and `reasoning_content` (source check below), the template now reads it too, so finding 7 is also gone for vLLM serving. `teams/12-quantization/tokenizer/chat_template.jinja` is still the v2 template (`b00137fe…`); Team 12 servers that pass `--chat-template` with that file keep finding 7 until it is updated, while servers that use the template in `release/` get the fix.

## v2 (30 Nov 2026): the serving path on the updated release

**Why a re-run.** Finding 5 asked for one once G10's week-3 template was in `release/`. Since v1: G10's template changed (#524, 17 Nov: tool schemas in the system turn, OpenAI-shaped tool calls), it is embedded in `release/tokenizer_config.json`, and `release/generation_config.json` was added (#686, 20 Nov).

**Answer (v2, 30 Nov).** Still 0 failures. Parts A and B give the same results on the new template and spec. The new Part C shows the release's own template, as `transformers` and vLLM load it from `release/`, gives the same text and ids as G10's `render.py`, and both `transformers` and vLLM stop on `<|im_end|>` and eos from `generation_config.json`. Through `transformers`, three OpenAI request shapes match G10's training text exactly; two do not (findings 6 and 7), and list-of-parts content fails (finding 8). **Under vLLM 0.33.0 only finding 7 remains:** vLLM parses argument strings into objects and joins text parts before the template (C6 in the run, and vLLM's source, see below). Markers inside tool schemas and tool results pass through like markers in user content (finding 3).

| | |
|---|---|
| Tokenizer | p1536, sha256 `e6b93a93…a64b` (A0), from the public link in `release/README.md`; `verify_release.py`: PASS |
| Template | `chat_template.jinja` sha256 `b00137fe4d86…` (380376c8, 17 Nov) = `release/tokenizer_config.json` `chat_template` |
| Run | 30 Nov 2026, hosted notebook (Linux); repo `main` of 30 Nov |
| Versions | Python 3.13.18, tokenizers 0.23.3, transformers 5.20.2, jinja2 3.1.6, vllm 0.33.0 (unchanged from v1) |
| Result | **PASS: 0 failed, 9 notes** (final run 30 Nov 13:20 IST, script sha256 `94b7dc21…`) |

New inputs read at run time (in addition to v1's): `release/tokenizer_config.json` (sha256 `cd0ac46513f3…`, cd07f93f), `release/generation_config.json` (`5dc28dc77c74…`, cd07f93f), G10 `sft/convert.py` (`565e8b920323…`, 7c4c9b43) for the training text of OpenAI-shaped rows. `convert.py` changed again after the run (390181e7, 30 Nov) in an adapter description string only; `nemotron_chat` is unchanged. `special_tokens_v1.md` is now `4840671992cd…` (4c0a8fe3, 28 Nov); `SHA256SUMS` and `SPECIAL_TOKENS.md` are `138235ae26d3…` / `5b002c0675fe…` (c6251863, 28 Nov).

### Part C: the serving path on the release

| Check | Result | Detail |
|---|---|---|
| C0 embedded `chat_template` == G10 `chat_template.jinja` | PASS | both sha256 `b00137fe4d86…` |
| C1 release template via `transformers` `apply_chat_template` == `render.py`, text and ids | PASS | 35 of 35 conversations (the A2 set, incl. 28 Indic) |
| C2 OpenAI: tools, arguments as objects | PASS | served text and ids == G10 training text (`convert.nemotron_chat` + `render.py`) |
| C2 OpenAI: two calls, Indic arguments, highest effort | PASS | identical |
| C2 OpenAI: arguments as compact, sorted JSON string | PASS | identical |
| C2 OpenAI: arguments as a client JSON string (spaces, unsorted keys) | NOTE | differ from token 132: served `"text": "வணக்கம் உலகம்", "…` vs trained `"lang":"ta","text":"…` (finding 6) |
| C2 OpenAI: `reasoning_content` on an earlier assistant turn | NOTE | differ from token 30: the template drops it; training writes it as `<\|think\|>` (finding 7) |
| C3 user content as an OpenAI list of parts | NOTE | the template raises `TypeError` under `transformers` (finding 8) |
| C4 markers inside a tool description / a tool result | NOTE | 1 extra `<\|im_end\|>` each; copied verbatim like user content (finding 3) |
| C5 `generation_config.json` stop ids, `transformers` | PASS | `eos_token_id [130816, 130822]` = `<\|im_end\|>` (spec) + eos (`SPECIAL_TOKENS.md`) |
| C6 `generation_config.json` stop ids, vLLM | PASS | vLLM's `try_get_generation_config` reads `[130816, 130822]` |
| C6 vLLM parses tool-call `arguments` before the template | INFO | all 4 tool-call requests, incl. the client JSON string, reach the template as objects (`['dict']`); finding 6 does not occur under vLLM |
| C6 vLLM content format for the release template | INFO | `'string'`: vLLM joins OpenAI text parts into one string first; finding 8 does not occur under vLLM |

### vLLM 0.33.0 source check (30 Nov)

vLLM tag `v0.33.0` (commit `4ba787e`), read and replayed against the C2 requests:

| What vLLM does before the template | Where | Effect here |
|---|---|---|
| Parses tool-call `arguments` strings into objects | `vllm/renderers/chat_utils/chat_message.py` `_postprocess_messages` (line 699) | Replaying this function on the 5 C2 requests, then the release template: the 4 tool-call requests (incl. the client JSON string) give **exactly** G10's training text. Finding 6 does not occur under vLLM |
| Picks the content format by looking for a loop over `content` in the template | `vllm/renderers/hf.py` `_detect_content_format` (line 579) | Run on the release template: `"string"` (a control template that loops over `content` gives `"openai"`). vLLM then joins text parts into one string, so finding 8 does not occur under vLLM |
| Passes an assistant turn's `reasoning` on as `reasoning` and `reasoning_content` | `chat_message.py` line 619 onwards | The template reads only `think`, so earlier-turn reasoning is still dropped: **finding 7 holds under vLLM** |

The final run reports the same through vLLM itself (C6): arguments reach the template as objects for all 4 tool-call requests, and the content format is `'string'`.

### Differences from v1

| Check | v1 (16 Nov) | v2 (30 Nov) | Why |
|---|---|---|---|
| Template under test | 128405b | 380376c8 (`b00137fe…`), embedded in `release/` | G10 week 3 (#524), G3 #686 |
| A0–A7, B0–B6 | 0 failed, 5 notes | same results | new template and spec change nothing at the tokenizer level |
| B3 `<\|im_end\|>` stop | NOTE: tokenizer eos is 130822 only | NOTE unchanged (it checks the tokenizer), but **superseded by C5/C6**: both runtimes read `[130816, 130822]` from `generation_config.json` | `release/generation_config.json` (#686) |
| Template tested as served | no (plain Jinja, A2) | yes: release template through `transformers` (C1) | new in v2 |
| OpenAI-shaped requests | not tested (v1 limit) | 3 shapes identical, 2 differ, 1 fails (C2, C3) | new in v2 |
| Markers in tool schemas / results | not tested | pass through (C4) | new in v2 |
| Notes | 5 | 9 | the 4 new notes are C2 ×2, C3, C4; under vLLM, C2 (client string) and C3 do not occur (C6) |

**Normalizer (TheAdmin, 28 Nov).** p1536's normalizer (NFC, Malayalam chillu, re-joining Bengali ড় ঢ় য় and Gurmukhi ਲ਼ ਸ਼ ਖ਼ ਗ਼ ਜ਼ ਫ਼) is part of the frozen tokenizer. The round trips here (A4, A5) compare `decode(encode(x))` with that normalized text, as in v1. Stored text stays NFC; this check quotes no bits per byte.

**Command (v2).**

```bash
curl -L -o teams/03-tokenizer/release/tokenizer.json 'https://drive.usercontent.google.com/download?id=1CoAWJ18ujjnDY3_wdQNO1-2fB_9jUCbI&export=download&confirm=t'
cd teams/03-tokenizer && sha256sum -c --ignore-missing release/SHA256SUMS && cd ../..
pip install tokenizers transformers jinja2 vllm==0.33.0
python teams/03-tokenizer/harness/chat_format_check.py --vllm --out chat_format_check_v2.json
```

## v1 (16 Nov 2026)

## How it checks

The script contains no expected values. It reads each one, at run time, from the file that owns it, and compares the tokenizer only against those files:

| Expected value | Read from | sha256 at run time | Last commit |
|---|---|---|---|
| frozen sha256 | `release/SHA256SUMS` (G3) | `a91205462b1b…` | 85639f0 2026-11-16 |
| eos / bos / pad / unk ids | `release/SPECIAL_TOKENS.md` (G3) | `76520be44fc4…` | 85639f0 2026-11-16 |
| marker → id table | `teams/10-post-training/special-tokens/special_tokens_v1.md`, section 3 (G10) | `5c62c0a2d16b…` | 128405b 2026-11-03 |
| the 9 markers chat v0 uses, look-alikes, effort levels | `teams/10-post-training/chat-format/render.py` (G10) | `c51fd23a7d09…` | 183394c 2026-11-16 |
| serving template | `teams/10-post-training/chat-format/chat_template.jinja` (G10) | `1b9c0eded4c3…` | 128405b 2026-11-03 |
| test sentences (11 Indic, En, code) | `release/verify_release.py` `SAMPLES` (G3) | `0a92f2427c4b…` | 85639f0 2026-11-16 |
| chillu / nukta stress text | `v1/normalizer_experiment_v2.py` (G3) | `1e1665980033…` | 4b931f9 2026-10-29 |

Test conversations: 7 in English and code (single turn, system + multi turn, think + tool call + tool result, each effort 1k/4k/16k/64k), and 28 Indic ones. The Indic ones put the text in the user turn, the think block, a tool call, the answer and a tool result. They cover each of the 11 samples, plus forms derived from them: NFD (Bn, As, Ml), a ZWJ and a ZWNJ conjunct in each sample's own script, Malayalam old-style chillu, and split nukta letters (Bn, Pa).

## Commands

```bash
# repo root, tokenizer.json from the Kaggle dataset sohiyiy/p1536-sample-v0 at teams/03-tokenizer/release/
cd teams/03-tokenizer && sha256sum -c release/SHA256SUMS && cd ../..
python teams/03-tokenizer/release/verify_release.py teams/03-tokenizer/release/tokenizer.json
pip install tokenizers transformers jinja2 vllm==0.33.0
python teams/03-tokenizer/harness/chat_format_check.py --vllm --out chat_format_check.json
```

## Part A: chat format (with Team 10)

| Check | Result | Detail |
|---|---|---|
| A0 frozen sha256 | PASS | `e6b93a93…`, as `release/SHA256SUMS` |
| A1 each chat marker: one id, the spec id, `special: true` | PASS | `<\|im_start\|>` 129994, `<\|tool_call\|>` 130773, `<\|tool_result\|>` 130774, `<\|im_end\|>` 130816, `<\|endoftext\|>` 130822, `<\|think\|>` 130823, `<\|/think\|>` 130824, `<\|/tool_call\|>` 130825, `<\|/tool_result\|>` 130826 |
| A2 `render.py` == `chat_template.jinja`, text and ids | PASS | 35 of 35 conversations identical |
| A3 generation prompt and default effort | PASS | ends with `<\|im_start\|>assistant\n`; default `Reasoning effort: 4k` |
| A4 round trip, one id per marker, `render.parse()` | PASS | 7 English / code conversations |
| A5 the same next to Indic text | PASS | 28 Indic conversations; the normalizer never touches a marker |
| A6 look-alikes never become marker ids | PASS | all 18 of `render.py`'s look-alikes stay plain text |
| A6 `render.py` rejects a marker typed in content | PASS | `RenderError` |
| A6 look-alikes that are a single token | NOTE | `<think>` 128512, `</think>` 128601, `<tool_call>` 130174, `</tool_call>` 130226 are **special** tokens kept from the baseline. They are not G10 markers (finding 1) |
| A6 template with a marker typed in content | NOTE | `<\|im_end\|>` ids: 2 without, 3 with. The template does not reject it (finding 3) |
| A7 other markers in `special_tokens_v1.md` | NOTE | FIM (130801–130804), `<\|file_sep\|>` 130817, `<\|repo_name\|>` 130818 present; 130827 holds `<\|g10_slot_05\|>`, not `<\|subagent_call\|>`; 130828 holds `<\|g10_slot_06\|>`, not `<\|subagent_return\|>` (finding 4) |

## Part B: vLLM 0.33.0 (with Team 12)

The tokenizer folder (`tokenizer.json` + `tokenizer_config.json` + `special_tokens_map.json`) loaded with vLLM's own `get_tokenizer`, as `vllm serve` does.

| Check | Result | Detail |
|---|---|---|
| B1 each chat marker is one special id in vLLM's tokenizer | PASS | all 9 |
| B2 eos | PASS | 130822, as `SPECIAL_TOKENS.md` |
| B3 end of a chat turn stops generation | NOTE | turns end with `<\|im_end\|>` 130816, eos is 130822 (finding 2) |
| B4 decode keeps / drops markers | PASS | `skip_special_tokens=False` keeps all; `True` removes all. Parsers need `False` |
| B5 stock vLLM parsers | NOTE | see the table below (finding 1) |
| B6 split an assistant turn on the G10 marker ids | PASS | think, tool call (`run_python`) and answer come back exactly |

**B5: every registered vLLM parser on this tokenizer.** 10 load; none uses a G10 marker.

| Parser | Token ids it binds | What those ids are |
|---|---|---|
| reasoning `deepseek_r1`, `ernie45`, `hy_v3`, `minimax_m2_append_think`, `step5` | 128512 / 128601 | baseline `<think>` / `</think>`, not `<\|think\|>` 130823 / `<\|/think\|>` 130824 |
| reasoning `step3` | end 128601 | baseline `</think>` |
| tool `ernie45` | 130174 / 130226 (think end 128601) | baseline `<tool_call>` / `</tool_call>`, not `<\|tool_call\|>` 130773 / `<\|/tool_call\|>` 130825 |
| tool `poolside_v1` | 130174 / 130226 | baseline `<tool_call>` / `</tool_call>` |
| reasoning `cohere_command3`, `cohere_command4` | 130727 for every marker | `<\|unk\|>`: their marker strings are not in the vocab, and the lookup fell back to unk silently |
| 13 others | do not load | they raise `RuntimeError` / `ValueError` because their marker strings are missing |

A stock parser therefore either refuses to load, binds silently to `<|unk|>`, or, worst, loads cleanly on the baseline's `<think>` / `<tool_call>` specials and never sees what the model emits.

## Findings

| # | Finding | Effect | Action | Owner | Status (30 Nov) |
|---|---|---|---|---|---|
| 1 | No stock vLLM parser uses the G10 markers (B5). Several bind to the baseline specials `<think>` 128512, `</think>` 128601, `<tool_call>` 130174, `</tool_call>` 130226 | With `--reasoning-parser deepseek_r1` or a stock tool parser, reasoning and tool calls are not extracted, and no error is raised | Use G10 reasoning and tool-call parsers on ids 130823/130824 and 130773/130825, with `skip_special_tokens=False`; never the stock parsers. B6 shows the id-level split works | G12 | **Done**: G12's `g10` reasoning and tool parsers (`teams/12-quantization/serving/g10_parsers.py`, from G12 PR SreekanthZipsy/era-v5-lab#15, on `main` via #538) read the G10 markers, with `skip_special_tokens: false`. 64 unit tests; serve check 100/100 HTTP 200 on vLLM 0.33.0 (stand-in model) |
| 2 | `<\|im_end\|>` 130816 is not eos (B3) | Generation runs past the end of the assistant turn | Serve with `stop_token_ids=[130816, 130822]`, and add `generation_config.json` with `eos_token_id: [130816, 130822]` to `release/` | G12 (serving); G3 (`generation_config.json`) | **Done**: `release/generation_config.json` (20 Nov); v2 C5/C6 show `transformers` and vLLM 0.33.0 both read `[130816, 130822]` from it |
| 3 | The template passes a marker typed in user content through as a real marker (A6); v2: the same for tool descriptions and tool results (C4) | A user, a tool schema or a tool output can close a turn or fake a role | The API gateway or serving layer rejects or sanitises marker strings in user content, tool schemas and tool results before the template; `render.py` already rejects them at training intake | G12 | Open: G10 and G12 confirm (user content); tool schemas / results new in v2 |
| 4 | 130827 / 130828 are still `<\|g10_slot_05\|>` / `<\|g10_slot_06\|>`; G10's spec lists `<\|subagent_call\|>` / `<\|subagent_return\|>` (A7) | None: chat format v0 and SFT/RL data v1 use only the 9 assigned markers | No rename for v0 | G10 | **Closed**: G10 confirms the slots stay as they are |
| 5 | `release/tokenizer_config.json` has no `chat_template` | Every server must pass `--chat-template` by hand | Embed G10's template in `release/tokenizer_config.json` once G10's week-3 template is on `main`, then re-run this check | G3, after G10 | **Done**: embedded 20 Nov (`b00137fe…`); re-run in v2: C0, C1 PASS. Updated 30 Nov to #1072's template (`b50f3804…`); v3: C0, C1 PASS |
| 6 | Tool-call `arguments` sent as a JSON **string** are spliced in as written by the template (C2). A client string with spaces or another key order gives different text and ids from the training text, which `render.py` writes compact and sorted | **`transformers` path only.** vLLM 0.33.0 parses the strings into objects first (`_postprocess_messages`), and then the served text equals the training text | Callers that render with plain `transformers` pass `arguments` as objects. No change needed for vLLM serving | G10 (note for `transformers` users) | **New in v2**; does not affect vLLM serving |
| 7 | `reasoning_content` / `reasoning` on an earlier assistant turn is dropped by the template (it reads only `think`), while G10's converter keeps it as `<\|think\|>` in training (C2) | Multi-turn prompts at serving time differ from the SFT text from the first earlier reasoning turn on, **under `transformers` and vLLM 0.33.0** (vLLM passes the field on as `reasoning` / `reasoning_content`) | G10 decides one rule for both sides: the template also reads `reasoning_content` / `reasoning` as the think span, or training drops earlier-turn reasoning | G10 | **Done** (v3): G10's #1072 template reads them; embedded in `release/` (`b50f3804…`); C2 PASS. Team 12's copy of the template is still `b00137fe…` |
| 8 | OpenAI `content` as a list of parts makes the template raise `TypeError` (C3) | **`transformers` path only.** vLLM 0.33.0 detects the "string" content format for this template and joins text parts first | Callers that render with plain `transformers` pass content as a string. No change needed for vLLM serving | G10 (note for `transformers` users) | **New in v2**; does not affect vLLM serving |

## Scope and limits

- **Tokenizer level.** No model was served. Nothing here shows that a running `vllm serve` applies the template, stops on time or returns `reasoning_content` / `tool_calls`; that needs a model. v2 adds the template and stop ids as vLLM loads them (C6), not vLLM's request handling.
- **Template version.** v1 tested `chat_template.jinja` at 128405b; v2 tests the week-3 template (380376c8, `b00137fe…`) as embedded in `release/`. G10's `tests/test_chat_template_parity.py` checks the same parity as text; v2 adds token ids on p1536 and the release copy as `transformers` loads it.
- **A2 compares the chat format, not JSON formatting.** Tool calls are passed to the template as `render.py`'s JSON string. v2's C1–C4 cover OpenAI-format requests through `transformers`' `apply_chat_template`; vLLM's own request rewrite was not visible on 0.33.0 (C6).
- **Streaming** parser behaviour was not tested; B6 splits a complete turn.
- **Indic text** is G3's one-line samples and forms derived from them, not a corpus.
- **llama.cpp** is G12's check (#427): all 356 specials exact in GGUF; the dropped normalizer and pre-tokenizer differences are tracked there.

## Earlier checks this builds on

- G10 `chat-format/verify_frozen_tokenizer.py` and `results/render_frozen_tokenizer.txt`: the same marker checks on tokenizer v0.1 (`a33c9907…`). This run repeats them on p1536, which adds the normalizer, and in vLLM.
- G12 #427: special tokens on the frozen tokenizer in llama.cpp.

## Confirmed by

- Team 10 (chat format, all 5 findings): confirmed on 16 Nov 2026. Tested versions are current on `main`; findings 1–3 confirmed; finding 4 closed (no rename for v0); finding 5 agreed once the week-3 template lands.
- Team 12 (vLLM, findings 1, 2 and 3): confirmed on 18 Nov 2026. Finding 1 is fixed by G12's `g10` parsers (SreekanthZipsy/era-v5-lab#15, merged to `main` in #538).
- v2 findings 6–8 and the C4 part of finding 3: sent to Team 10 and Team 12 on 30 Nov; confirmation pending. Finding 7 was settled by G10's #1072 (v3).
