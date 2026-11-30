#!/usr/bin/env python3
"""Hugging Face export -> GGUF files that Ollama runs straight from Hugging Face (G12 week 4, TSAI ask of 26 Nov).

    python teams/12-quantization/ollama/package_ollama.py --hf-dir <export_hf.py output> \
        --tokenizer tokenizer.json --tokenizer-sha256 <64 hex> --llama-cpp <b11669 checkout> \
        --convert-python <converter venv python> --quantize llama-quantize --out <release dir> \
        --name era-v5 --repo <hf org>/<repo> [--formats BF16 Q8_0] [--smoke] \
        [--card teams/11-release/model_card/model_card_v0.md [--draft-card]]

The model needs no custom code in Ollama: export_hf.py has already folded the Kronecker (KE2/KAS) embedding and head
into a standard Granite MoE Shared model, which llama.cpp and Ollama run as arch `granitemoe`. This script:
  1. converts the export to a BF16 GGUF with the frozen tokenizer and its forced pre-tokenizer (convert_frozen());
  2. quantizes the other formats (Q8_0 default; the output layer stays Q8_0 or better);
  3. writes <name>-<FORMAT>.gguf (Ollama picks a file by the `:FORMAT` tag of `ollama run hf.co/<repo>:FORMAT`),
     a Modelfile per format (for `ollama create` from a local file), README.md (the Hugging Face model card) and
     release.json (sizes, sha256, source export, tool versions, the card used);
  4. --smoke: `ollama create` each format, generate greedily on fixed prompts through Ollama's API and through
     llama.cpp (`llama-completion`) on the same file, and write smoke.json. The two must give the same text.

--card <file>: README.md is the approved model card (teams/11-release/model_card/model_card_v0.md) instead of this
script's own draft card. The script removes the card's review record and adds only the file table (file, format, size,
full sha256) at the end of its "What is released" section (before a closing `---` rule of that section, if any); no other
character changes, and no Unicode normalization is applied. The metadata header (license, language, pipeline_tag, tags)
is the card's own: TSAI decides it. The script refuses (exit 1, before it creates --out) a card that is missing, empty,
not UTF-8, has none, or more than one, "## What is released" heading, has a review record that is not the last section
or a "Review record" heading left after the cut, has no metadata header (opened and closed by exactly `---`) with those
four keys, each with a value, or still has a `[... waiting for ...]` placeholder or a whole-word, upper-case `TBD` or
`TODO` (outside code fences and comments; the message names the token and the first line numbers).
--draft-card (needs --card) turns the last three refusals (header, placeholders, TBD/TODO) into warnings, to try a draft of the
card; its README.md is not for upload.
Headings are ATX (`## Title`) outside code fences and `<!-- -->` comments. Setext headings (a text line over `---` or
`===`) are not recognised, and a `---` line is a rule only after a blank line.

Without --card the packager's own draft card is written and a note says so: printed first, and again as the last line
of the run (stdout) and on stderr, so that a long --smoke output does not bury it.

Nothing is uploaded: TSAI uploads the release folder to its Hugging Face org.
"""
from __future__ import annotations

import argparse, datetime, hashlib, json, re, shutil, subprocess, sys, urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO_ROOT = next((p for p in HERE.parents if (p / ".git").exists()), None)   # the git repository this script is in
sys.path.insert(0, str(HERE.parent / "tokenizer"))
FORMATS = ("BF16", "Q8_0", "Q6_K", "Q5_K_M", "Q4_K_M")
SMOKE_PROMPTS = ["The capital of France is", "def fibonacci(n):", "\u092d\u093e\u0930\u0924 \u0915\u0940 \u0930\u093e\u091c\u0927\u093e\u0928\u0940",
                 "\u0c95\u0cb0\u0ccd\u0ca8\u0cbe\u0c9f\u0c95\u0ca6 \u0cb0\u0cbe\u0c9c\u0ca7\u0cbe\u0ca8\u0cbf",
                 # Gurmukhi with SHA and ZA (remapped letters), typed precomposed and decomposed; Bengali with YA+NUKTA
                 "\u0a2a\u0a70\u0a1c\u0a3e\u0a2c \u0a26\u0a40 \u0a2d\u0a3e\u0a36\u0a3e \u0a2c\u0a3e\u0a30\u0a47 \u0a1c\u0a3c\u0a30\u0a42\u0a30\u0a40 \u0a17\u0a71\u0a32",
                 "\u0a2a\u0a70\u0a1c\u0a3e\u0a2c \u0a26\u0a40 \u0a2d\u0a3e\u0a38\u0a3c\u0a3e \u0a2c\u0a3e\u0a30\u0a47 \u0a1c\u0a3c\u0a30\u0a42\u0a30\u0a40 \u0a17\u0a71\u0a32",
                 "\u0986\u09ae\u09be\u09b0 \u09a8\u09be\u09ae \u099c\u09af\u09bc \u098f\u09ac\u0982 \u0986\u09ae\u09bf \u09ac\u09be\u0982\u09b2\u09be\u09af\u09bc \u0995\u09a5\u09be \u09ac\u09b2\u09bf"]
# llama.cpp ids on the remapped GGUF must equal the training ids for Gurmukhi as web text stores it (split letter +
# nukta, the NFC form). Ollama 0.40.18 and llama.cpp 10050 apply no NFC, so precomposed input is recorded, not required.
GURMUKHI_ID_CHECK = SMOKE_PROMPTS[5:6]
GURMUKHI_INFO = SMOKE_PROMPTS[4:5]
OLLAMA = "http://localhost:11434"
# a placeholder of the model card, whatever its label: "[text: waiting for Release]", "[sha256: waiting for TSAI]",
# "[text: still waiting for X]"; may wrap over lines. [^\[\]]*? keeps it inside one pair of brackets.
PLACEHOLDER = re.compile(r"\[[^\[\]]*?\bwaiting\s+for\b[^\]]*\]", re.IGNORECASE)
# a second kind of placeholder (TSAI, #1014): the words TBD and TODO, whole word, upper case only ("TODOS", "todo" and
# "to do" are not). \b: letters, digits and "_" around it make it part of a longer word; brackets, colons, "-" do not.
OTHER_PLACEHOLDER = re.compile(r"\b(TBD|TODO)\b")
NO_CARD_NOTE = "note: README.md is the packager's own draft card, not for upload; pass --card (publish_plan.md)"
RELEASED_TITLE = "What is released"
RELEASED_HEADING = "## " + RELEASED_TITLE
REVIEW_TITLE = re.compile(r"Review record\b")
CARD_HEADER_KEYS = ("license", "language", "pipeline_tag", "tags")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 24), b""):
            h.update(block)
    return h.hexdigest()


def run(cmd: list[str]) -> str:
    print("$", " ".join(cmd), flush=True)
    # errors="replace": generation can stop in the middle of a multi-byte character
    p = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if p.returncode:
        sys.exit(f"failed (exit {p.returncode}): {' '.join(cmd)}\n{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return p.stdout


def modelfile(gguf_name: str, ctx: int) -> str:
    # Base (pretrained) model: the prompt goes in as it is; generation stops at the tokenizer's EOS (in the GGUF).
    return (f"FROM ./{gguf_name}\n"
            'TEMPLATE """{{ .Prompt }}"""\n'
            'PARAMETER stop "<|endoftext|>"\n'
            f"PARAMETER num_ctx {ctx}\n")


def ollama_generate(model: str, prompt: str, n: int) -> tuple[str, int]:
    """Greedy text and the number of prompt tokens Ollama counted (its own tokenization)."""
    body = json.dumps({"model": model, "prompt": prompt, "stream": False, "raw": True,
                       "options": {"num_predict": n, "temperature": 0, "top_k": 1, "seed": 0}}).encode()
    req = urllib.request.Request(f"{OLLAMA}/api/generate", data=body, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=600) as r:
        d = json.loads(r.read())
        return d["response"].rstrip("\ufffd"), d.get("prompt_eval_count", -1)


def llamacpp_generate(binary: str, gguf: Path, prompt: str, n: int) -> str:
    out = run([binary, "-m", str(gguf), "-p", prompt, "-n", str(n), "--temp", "0", "--top-k", "1", "-no-cnv",
               "--no-warmup", "--seed", "0", "--no-display-prompt"])
    out = out[:-2] if out.endswith("\n\n") else out   # llama-completion ends its output with exactly "\n\n"
    return out.rstrip("\ufffd")   # an incomplete last character (Ollama holds those bytes back)


def llamacpp_ids(binary: str, gguf: Path, text: str) -> list[int]:
    out = run([binary, "-m", str(gguf), "-p", text, "--ids", "--log-disable", "--no-bos"])
    return json.loads(out.strip().splitlines()[-1])


def card(a, release: dict) -> str:
    q4note = ("; the Q4_K_M file here is for small machines only." if any(f["format"] == "Q4_K_M" for f in release["files"])
              else ", so Q4_K_M is not provided.")
    rows = "\n".join(f"| `{f['file']}` | {f['format']} | {f['bytes'] / 1e9:.2f} GB | `{f['sha256'][:16]}…` |"
                     for f in release["files"])
    default = "Q8_0" if any(f["format"] == "Q8_0" for f in release["files"]) else release["files"][0]["format"]
    return f"""---
license: other
tags: [gguf, ollama, llama.cpp, granitemoe]
---

# {a.name}

ERA V5 lab model, as GGUF files that run in [Ollama](https://ollama.com) and llama.cpp with no custom code.

## Run

```
ollama run hf.co/{a.repo}:{default}
```

This is a **base (pretrained) model**: it continues the text you give it; it is not a chat model.

| File | Format | Size | sha256 |
|---|---|---:|---|
{rows}

**{default}** is the default: in G12's wide benchmark pass (three public models) Q8_0 showed no measurable loss
against BF16, while Q4_K_M lost 1.5 to 2.9 points on MMLU and up to 7.6 points on Indic reading (sarvam-1){q4note}

`ollama run hf.co/...` reads everything it needs from the GGUF (architecture, tokenizer, end-of-text token). The
`Modelfile.<FORMAT>` files are only for a local `ollama create` from a downloaded file.

## What is different from the training checkpoint

- The Kronecker (KE2/KAS) embedding and head are **folded exactly** into ordinary token-embedding and output matrices
  (Granite MoE Shared layout, llama.cpp arch `granitemoe`).
- Parts this layout cannot carry, and what dropping them costs, are listed in `release.json` (`export_report`).
- The tokenizer's normalizer cannot be stored in GGUF beyond NFC; plain-text prompts in some scripts can therefore be
  tokenized differently from training (see `release.json`, `tokenizer`).

Built by `teams/12-quantization/ollama/package_ollama.py` (theschoolofai/era-v5-lab) on {release['built']}.
"""


def _header_end(lines: list[str]) -> int | None:
    """Index of the line that closes the metadata header, or None. Opener and closer are exactly `---` (no trailing
    space), as huggingface_hub reads the YAML block."""
    if not lines or lines[0] != "---":
        return None
    return next((i for i in range(1, len(lines)) if lines[i] == "---"), None)


_FENCE = re.compile(r" {0,3}(`{3,}|~{3,})(.*)$")
_ATX = re.compile(r" {0,3}(#{1,6})(?:[ \t]+(.*))?$")
_RULE = re.compile(r" {0,3}([-*_])(?:[ \t]*\1){2,}[ \t]*$")


def _visible(lines: list[str], first: int = 0):
    """(index, text) of the lines from line `first` on that are neither inside a fenced code block nor inside a
    `<!-- ... -->` comment (also over several lines); the fence lines themselves are left out, and a comment is cut out of
    its line."""
    fence, comment = None, False
    for i in range(first, len(lines)):
        line = lines[i]
        m = _FENCE.match(line)
        if fence is not None:
            # closes only with the same character, at least as long, and nothing else on the line
            if m and m.group(1)[0] == fence[0] and len(m.group(1)) >= fence[1] and not m.group(2).strip():
                fence = None
            continue
        if comment:
            comment = "-->" not in line
            continue
        line = re.sub(r"<!--.*?-->", "", line)
        if "<!--" in line:
            line, comment = line[:line.index("<!--")], True
        m = _FENCE.match(line)
        if m and not (m.group(1)[0] == "`" and "`" in m.group(2)):    # a backtick fence has no backtick in its info
            fence = (m.group(1)[0], len(m.group(1)))
        else:
            yield i, line


def _scan(lines: list[str], first: int = 0) -> list[dict]:
    """The ATX headings (`#` to `######`, up to 3 leading spaces, closing hashes and trailing spaces dropped) from line
    `first` on, outside fenced code blocks and outside `<!-- ... -->` comments (also over several lines). Each is
    {start, end, level, text} (line indexes). Setext headings (a text line over `===` or `---`) are not recognised: the
    card uses ATX headings."""
    found = []
    for i, line in _visible(lines, first):
        if (a := _ATX.match(line)):
            text = re.sub(r"(^|[ \t]+)#+$", "", (a.group(2) or "").rstrip()).strip()
            found.append({"start": i, "end": i, "level": len(a.group(1)), "text": text})
    return found


def _other_placeholders(lines: list[str]) -> list[tuple[int, str]]:
    """(line number from 1, token) of every whole-word upper-case TBD or TODO outside code fences and comments, in the
    whole text (the metadata header too: `license: TBD` is published)."""
    return [(i + 1, m.group(1)) for i, line in _visible(lines) for m in OTHER_PLACEHOLDER.finditer(line)]


def _is_rule(lines: list[str], i: int) -> bool:
    """A thematic break (`---`, `***`, `___`, `- - -`) counts only after a blank line: then it can never be the
    underline of a text line above it."""
    return i > 0 and not lines[i - 1].strip() and bool(_RULE.match(lines[i]))


def _scan_card(lines: list[str]) -> list[dict]:
    """_scan after the metadata header (a `#` comment line in it is not a heading)."""
    end = _header_end(lines)
    return _scan(lines, 0 if end is None else end + 1)


def _header_problems(text: str) -> list[str]:
    """What is wrong with the metadata header (the `---` block at the top), as short phrases."""
    lines = text.split("\n")
    if not lines or lines[0] != "---":
        return ["no metadata header (a block opened and closed by exactly `---` with license, language, pipeline_tag, "
                "tags at the top)"]
    end = _header_end(lines)
    if end is None:
        return ["the metadata header is not closed by a line of exactly `---`"]
    body = lines[1:end]
    keys = {}
    for n, line in enumerate(body):
        m = re.match(r"([A-Za-z_]+):(.*)$", line)
        if m:
            keys[m.group(1)] = (n, m.group(2).split(" #")[0].strip())
    problems = []
    for k in CARD_HEADER_KEYS:
        if k not in keys:
            problems.append(f"the metadata header has no `{k}:`")
            continue
        n, value = keys[k]
        # a value on the next lines (a list or a block) counts: indented, or `- item`
        nested = next((x for x in body[n + 1:] if x.strip()), "")
        if value.lower() in ("", '""', "''", "~", "null", "[]", "{}") and not (nested[:1] in (" ", "\t") or nested.startswith("- ")):
            problems.append(f"the metadata header has `{k}:` with no value")
    return problems


def _cut_review_record(lines: list[str], path: Path) -> tuple[list[str], bool]:
    """Remove the review record (its heading to the end of the file, and the rule before it, if a blank line precedes
    the rule). Refuses if it is not the last section, or if a heading that starts with "Review record" is left."""
    heads = _scan_card(lines)
    review = next((h for h in heads if h["level"] == 2 and REVIEW_TITLE.match(h["text"])), None)
    if review is not None:
        dropped = [h for h in heads if h["start"] > review["end"] and h["level"] <= 2]
        if dropped:
            sys.exit(f"refusing: card {path}: the review record is not the last section, the packager would also drop "
                     f"the heading '{lines[dropped[0]['start']].strip()}' after it; move the review record to the end")
        cut, floor = review["start"], (_header_end(lines) or 0)
        j = cut - 1
        while j > 0 and not lines[j].strip():
            j -= 1
        if j > floor and _is_rule(lines, j):    # a thematic break (after a blank line) goes with the review record
            cut = j
        lines = ("\n".join(lines[:cut]).rstrip("\n") + "\n").split("\n")
    left = [h for h in _scan_card(lines) if h["text"].lower().startswith("review record")]
    if left:
        sys.exit(f"refusing: card {path}: a heading with 'Review record' is left after the cut ('{left[0]['text']}'); "
                 "the review record must be a '## Review record' heading at the end of the card")
    return lines, review is not None


def _released(lines: list[str]) -> list[dict]:
    return [h for h in _scan_card(lines) if h["level"] == 2 and h["text"] == RELEASED_TITLE]


def load_card(path: Path, draft: bool) -> dict:
    """Read and check the approved model card. Refuses with sys.exit("refusing: ...") (exit 1).

    Returns text (LF newlines, no byte order mark, review record removed; nothing else changed), source (the card's
    file name, or its path inside this repository: never a path outside it), sha256 (of the file as given),
    placeholders (how many `[... waiting for ...]` remain), other_placeholders (how many whole-word `TBD` or `TODO`),
    review_record_removed, draft, warnings.
    """
    if not path.exists():
        sys.exit(f"refusing: card {path} is missing")
    if not path.is_file():
        sys.exit(f"refusing: card {path} is not a file")
    raw = path.read_bytes()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as e:
        sys.exit(f"refusing: card {path} is not valid UTF-8 ({e})")
    if not text.strip():
        sys.exit(f"refusing: card {path} is empty")
    # only the line endings and a leading byte order mark change; the text is never normalized (no NFC, no NFKC)
    text = text.removeprefix("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
    lines, removed = _cut_review_record(text.split("\n"), path)
    text = "\n".join(lines)
    released = _released(lines)
    if len(released) != 1:
        sys.exit(f"refusing: card {path} has {len(released)} '{RELEASED_HEADING}' headings, it needs exactly one")
    placeholders = PLACEHOLDER.findall(text)
    others = _other_placeholders(lines)
    warnings = _header_problems(text)
    if placeholders:
        warnings.append(f"{len(placeholders)} placeholder(s) `[... waiting for ...]` remain, the first is "
                        + " ".join(placeholders[0].split()))
    if others:
        warnings.append(f"{len(others)} `TBD`/`TODO` marker(s) remain (outside code and comments), first "
                        + ", ".join(f"`{t}` at line {n}" for n, t in others[:3]))
    if warnings and not draft:
        sys.exit(f"refusing: card {path}: " + "; ".join(warnings) + " (--draft-card only warns about these)")
    for w in warnings:
        print(f"warning: card {path}: {w}", file=sys.stderr)
    return {"text": text, "source": _source_label(path), "sha256": hashlib.sha256(raw).hexdigest(), "draft": draft,
            "placeholders": len(placeholders), "other_placeholders": len(others),
            "review_record_removed": removed, "warnings": warnings}


def _source_label(path: Path) -> str:
    """What release.json says about where the card came from: the path inside this repository, else only the file
    name. release.json is uploaded, so it must not carry the path of somebody's home folder."""
    if REPO_ROOT is not None:
        try:
            return path.resolve().relative_to(REPO_ROOT).as_posix()
        except ValueError:
            pass
    return path.name


def file_table(files: list[dict]) -> str:
    rows = "\n".join(f"| `{f['file']}` | {f['format']} | {f['bytes'] / 1e9:.2f} GB | `{f['sha256']}` |" for f in files)
    return f"| File | Format | Size | sha256 |\n|---|---|---:|---|\n{rows}"


def card_readme(text: str, files: list[dict]) -> str:
    """The card with the file table after the last line of its "What is released" section (before the section's closing
    `---` rule, if it has one: a rule line after a blank line); nothing else changes. The section ends at the next ATX
    heading of level 1 or 2."""
    lines = text.split("\n")
    released = _released(lines)
    if len(released) != 1:
        raise ValueError(f"the card has {len(released)} '{RELEASED_HEADING}' headings, it needs exactly one")
    heads = _scan_card(lines)
    first = released[0]["end"]
    end = next((h["start"] for h in heads if h["start"] > first and h["level"] <= 2), len(lines))
    last = max(i for i in range(first, end) if i == first or lines[i].strip())
    stop = end                                                      # the table goes before lines[stop:]
    if last > first and _is_rule(lines, last):
        stop, last = last, max(i for i in range(first, last) if i == first or lines[i].strip())
    gap = lines[last + 1:stop] or ([""] if stop < len(lines) else [])    # keep a blank line before what follows
    out = lines[:last + 1] + [""] + file_table(files).split("\n") + gap + lines[stop:]
    return "\n".join(out if out[-1] == "" else out + [""])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-dir", required=True, type=Path, help="export_hf.py output (config.json, model.safetensors)")
    ap.add_argument("--tokenizer", required=True, type=Path)
    ap.add_argument("--tokenizer-sha256", required=True)
    ap.add_argument("--llama-cpp", required=True, type=Path, help="llama.cpp b11669 checkout (the converter)")
    ap.add_argument("--convert-python", required=True, help="python of the converter venv")
    ap.add_argument("--quantize", default="llama-quantize")
    ap.add_argument("--formats", nargs="+", default=["BF16", "Q8_0"], choices=FORMATS)
    ap.add_argument("--out", required=True, type=Path, help="release folder (GGUFs, Modelfiles, README.md)")
    ap.add_argument("--name", default="era-v5")
    ap.add_argument("--repo", default="theschoolofai/era-v5", help="Hugging Face repo the README points to")
    ap.add_argument("--ctx", type=int, help="num_ctx in the Modelfiles (default: the model's context length)")
    ap.add_argument("--remap", nargs="*", default=["gurmukhi"], metavar="SCRIPT",
                    help="remap_vocab.py scripts applied to the GGUF vocabulary (default gurmukhi; none: --remap)")
    ap.add_argument("--card", type=Path, help="the approved model card (teams/11-release/model_card/model_card_v0.md): "
                    "written as README.md without its review record, plus the file table in 'What is released'")
    ap.add_argument("--draft-card", action="store_true", help="with --card: only warn about a missing metadata header, "
                    "placeholders `[... waiting for ...]` or TBD/TODO, to try a draft of the card (its README.md is not for upload)")
    ap.add_argument("--smoke", action="store_true", help="ollama create + generate, compared with llama.cpp")
    ap.add_argument("--smoke-tokens", type=int, default=8)
    ap.add_argument("--llama-completion", default="llama-completion")
    ap.add_argument("--llama-tokenize", default="llama-tokenize")
    a = ap.parse_args()
    if a.draft_card and not a.card:
        ap.error("--draft-card needs --card")
    card_info = load_card(a.card, a.draft_card) if a.card else None   # before anything is created

    from convert_frozen import convert_frozen
    sys.path.insert(0, str(HERE))
    from remap_vocab import remap
    a.out.mkdir(parents=True, exist_ok=True)
    tok_file, tok_sha, remap_report = a.tokenizer, a.tokenizer_sha256, None
    if a.remap:
        if sha256(a.tokenizer) != a.tokenizer_sha256.lower():
            sys.exit(f"refusing: {a.tokenizer} is not the tokenizer asked for")
        tok, remap_report = remap(json.loads(a.tokenizer.read_text(encoding="utf-8")), tuple(a.remap))
        tok_file = a.out / "_tokenizer_gguf.json"
        tok_file.write_text(json.dumps(tok, ensure_ascii=False), encoding="utf-8")
        tok_sha = sha256(tok_file)
    cfg = json.loads((a.hf_dir / "config.json").read_text())
    ctx = a.ctx or int(cfg.get("max_position_embeddings", 2048))
    bf16 = a.out / f"{a.name}-BF16.gguf"
    # a rerun must not ship GGUFs made from another export or tokenizer: compare a stamp of the sources
    stamp = {"hf_model_sha256": sha256(a.hf_dir / "model.safetensors"), "gguf_tokenizer_sha256": tok_sha}
    stamp_file = a.out / "_sources.json"
    if stamp_file.exists() and json.loads(stamp_file.read_text()) != stamp:
        for old in a.out.glob(f"{a.name}-*.gguf"):
            old.unlink()
        print("sources changed since the last run: old GGUF files removed", flush=True)
    stamp_file.write_text(json.dumps(stamp))
    if not bf16.exists():
        part = bf16.with_name(bf16.name + ".part")
        convert_frozen(a.hf_dir, tok_file, tok_sha, a.llama_cpp, part, a.out / "_work", python=a.convert_python)
        part.rename(bf16)
        shutil.rmtree(a.out / "_work", ignore_errors=True)
    if tok_file != a.tokenizer:
        tok_file.unlink(missing_ok=True)
    files = []
    for fmt in a.formats:
        gguf = bf16 if fmt == "BF16" else a.out / f"{a.name}-{fmt}.gguf"
        if not gguf.exists():
            part = gguf.with_name(gguf.name + ".part")
            extra = [] if fmt == "Q8_0" else ["--output-tensor-type", "q8_0"]
            run([a.quantize, *extra, str(bf16), str(part), fmt])
            part.rename(gguf)
        (a.out / f"Modelfile.{fmt}").write_text(modelfile(gguf.name, ctx))
        files.append({"format": fmt, "file": gguf.name, "bytes": gguf.stat().st_size, "sha256": sha256(gguf)})
    if "BF16" not in a.formats:
        bf16.unlink()
    report = a.hf_dir / "export_report.json"
    release = {"name": a.name, "repo": a.repo, "built": datetime.date.today().isoformat(), "files": files,
               "hf_export": str(a.hf_dir), "context_length": ctx,
               "card": ({k: card_info[k] for k in ("source", "sha256", "draft", "placeholders", "other_placeholders",
                                          "review_record_removed")}
                        if card_info else None),
               "export_report": json.loads(report.read_text()) if report.exists() else None,
               "tokenizer": {"sha256": a.tokenizer_sha256, "pre_tokenizer": "granite-embed-multi-97m",
                             "normalizer_in_gguf": "NFC only (tokenizer.ggml.normalizer.nfc)",
                             "gguf_vocab_remap": ({"scripts": a.remap, "gguf_tokenizer_sha256": tok_sha,
                                                   **{k: v for k, v in remap_report.items() if k != "retired"},
                                                   "retired_ids": remap_report["retired"]} if a.remap else None)}}
    (a.out / "release.json").write_text(json.dumps(release, indent=1))
    readme = a.out / "README.md"
    if card_info:
        readme.write_text(card_readme(card_info["text"], files), encoding="utf-8", newline="\n")
        other = f" and {card_info['other_placeholders']} TBD/TODO" if card_info["other_placeholders"] else ""
        print(f"README.md: card {card_info['source']} (sha256 {card_info['sha256']}), {card_info['placeholders']} "
              f"placeholder(s){other} left{' (draft, not for upload)' if card_info['draft'] else ''}, file table in What is released")
    else:
        readme.write_text(card(a, release), encoding="utf-8", newline="\n")
        print(NO_CARD_NOTE)

    if a.smoke:
        results = []
        for f in files:
            model = f"{a.name.lower()}-smoke:{f['format'].lower()}"
            run(["ollama", "create", model, "-f", str(a.out / f"Modelfile.{f['format']}")])
            for p in SMOKE_PROMPTS:
                o, n_prompt = ollama_generate(model, p, a.smoke_tokens)
                l = llamacpp_generate(a.llama_completion, a.out / f["file"], p, a.smoke_tokens)
                n_lc = len(llamacpp_ids(a.llama_tokenize, a.out / f["file"], p))
                # the token count is independent of the weights; the text can diverge on random (flat) weights
                results.append({"format": f["format"], "prompt": p, "ollama": o, "llama_cpp": l,
                                "same": bool(o) and o == l, "prompt_tokens_ollama": n_prompt,
                                "prompt_tokens_llama_cpp": n_lc, "same_tokenization": n_prompt == n_lc})
            run(["ollama", "rm", model])
        # the Gurmukhi remap, in llama.cpp's own tokenizer: plain text must give the training ids
        from tokenizers import Tokenizer
        train = Tokenizer.from_file(str(a.tokenizer))
        id_checks = []
        if "gurmukhi" in (a.remap or []):
            for p in GURMUKHI_ID_CHECK:
                got, want = llamacpp_ids(a.llama_tokenize, bf16 if bf16.exists() else a.out / files[0]["file"], p), \
                    train.encode(p, add_special_tokens=False).ids
                id_checks.append({"text_sha256": hashlib.sha256(p.encode()).hexdigest()[:16], "same_ids": got == want,
                                  "tokens": len(want)})
        info = [{"text_sha256": hashlib.sha256(p.encode()).hexdigest()[:16], "form": "precomposed",
                 "same_ids": llamacpp_ids(a.llama_tokenize, a.out / files[0]["file"], p)
                 == train.encode(p, add_special_tokens=False).ids} for p in GURMUKHI_INFO if id_checks]
        ok = (all(r["same"] for r in results) and all(r["same_tokenization"] for r in results)
              and all(c["same_ids"] for c in id_checks))
        ver = subprocess.run(["ollama", "--version"], capture_output=True, text=True).stdout.strip()
        (a.out / "smoke.json").write_text(json.dumps({"ollama": ver, "all_same": ok, "results": results,
                                                      "gurmukhi_id_check": id_checks, "gurmukhi_precomposed_info": info},
                                                     indent=1, ensure_ascii=False))
        print(f"smoke ({ver}): same tokenization {sum(r['same_tokenization'] for r in results)}/{len(results)}, "
              f"same text {sum(r['same'] for r in results)}/{len(results)}, Gurmukhi (split form) ids = training ids "
              f"{sum(c['same_ids'] for c in id_checks)}/{len(id_checks)}")
        if not ok:
            sys.exit(1)
    print("release folder:", a.out)
    if not card_info:       # the note again as the last line, and on stderr like the warnings: a long smoke run buries the first
        print(NO_CARD_NOTE)
        print(NO_CARD_NOTE, file=sys.stderr)


if __name__ == "__main__":
    main()
