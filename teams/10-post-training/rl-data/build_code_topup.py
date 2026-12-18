"""RL code top-up, proposed: verified Python stdin/stdout tasks from the Codeforces rows of deepmind/code_contests.

NOT FOR TRAINING until the team lead lifts the v1 pool's Codeforces exclusion ("Team 9 pool confirmation open",
rebuild_v1/build_v1.py) and Team 9 has checked the pool file. The v1 code pool (#564) is below the 3,500 tasks the data
request asks for once the free-reward ids are removed; this prepares tasks beside it and changes no v1 file.

Steps, in order (data and outputs stay outside Git; CC is the folder with the 39 pinned train parquets):

    python build_code_topup.py screen --code-contests CC --out W/candidates.jsonl --report W/screen.json
    python build_code_topup.py dedup --candidates W/candidates.jsonl --code-contests CC --skip-judge codeforces \
        --out W/deduped.jsonl --report W/dedup.json
    python ../sft/decontam_run.py --set rl-code-code-contests --input W/deduped.jsonl --text-field statement --out-dir W/audit
    python build_code_topup.py verify --record W/audit/rl-code-code-contests.record.json --target 1000 --workers 8 \
        --screen-report W/screen.json --dedup-report W/dedup.json --out-dir W/out --manifest manifests/rl_code_topup_cf_v1.json
    python build_code_topup.py build --code-contests CC --ids W/out/rl-code-topup-cf-v1.ids.txt \
        --manifest manifests/rl_code_topup_cf_v1.json --out-dir W/rebuilt

`screen` builds records with the v1 builder (build.other_judge_rows), drops rows the reward would treat badly (and the
ids in code_topup_read_exclusions.txt) and puts the rest in order of Codeforces rating (easiest first, unrated last).
`dedup` drops problems that are also in the rows of the judges it compares with (here every non-Codeforces row: the v1
pool, the RL held-out set and the effort suite's code tasks come from those). `verify` keeps the first `--target` tasks in
that order where one reference passes twice within half the time limit, no other reference gives a wrong answer and the
empty program scores 0. `build` remakes the same bytes from the parquets and the id list, without Docker. The ids of the
chosen tasks are private (the manifest holds their sha256), like the v1 pool's.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
for _p in (HERE, HERE.parent / "sft"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import build  # noqa: E402
import build_deepcoder as deepcoder  # noqa: E402
import cross_stage_overlap as overlap  # noqa: E402
import free_reward_ids  # noqa: E402
import statement_check  # noqa: E402
import stdio_check  # noqa: E402

NAME = "rl-code-topup-cf-v1"
STATUS = ("proposed: not to be trained on until the team lead lifts the v1 Codeforces exclusion "
          "and Team 9 has checked the pool file")
SET_ID = build.SOURCES["code_contests"]["licence_table_set"]
REVISION = "802411c3010cb00d1b05bad57ca77365a3c699d6"
CODEFORCES = build.JUDGES["codeforces"]
PYTHON3 = 3  # code_contests solution language code
MIN_TESTS = 5
MAX_REFERENCES = 3
TIME_MARGIN = 0.5  # a reference must pass within this share of the task's time limit (headroom on a loaded machine)
MIN_SHARED_INPUT_CHARS = 20  # a shared test counts only when its input is at least this long
SHARED_TESTS = 2             # this many such shared tests with one code_contests row make a duplicate ...
SHARED_ANY, SHARED_PART = 4, 0.5  # ... and so do 4 shared tests of any length that are at least half the candidate's
OCR2_POLICY = HERE.parent / "sft" / "ocr2_policy.json"  # the SFT held-out rule (salt and fraction)
PINS = HERE / "rebuild_v1" / "pins_v1.json"
JUDGE_NAMES = {code: name for name, code in build.JUDGES.items()}
PREFIX = re.compile(r"^\s*solve the following coding problem using the programming language python[.:]?\s*", re.IGNORECASE)
SUFFIX = re.compile(r"\s*the input will be stdin and you should print your (solution|output) to stdout\s*"
                    r"now solve the problem and return the code\.?\s*$", re.IGNORECASE)
# The scorer compares output tokens exactly, so a task with several right answers would score a right program 0.
MANY_ANSWERS = re.compile(
    r"any of (them|these|those|the (possible|valid|correct))|any (valid|suitable|correct|possible|such|one of)\b|"
    r"(print|output|find|return|report) any\b|any (answer|solution|order|permutation)\b|in any order|"
    r"(multiple|several|more than one) (possible |valid |correct )?(answers?|solutions?|outputs?)\b|"
    r"there (may|might|can|could) be (many|multiple|several)|special judge|will be accepted|use any (way|of|one)\b|"
    r"(print|output) (just )?one of them|(print|output|answer)[^.\n]{0,100}\barbitrary order|"
    r"(is|are) also (a )?(correct|valid|accepted|possible answer)|other (correct|valid|possible) (answers?|outputs?|solutions?)",
    re.IGNORECASE)
TOLERANCE = re.compile(
    r"(absolute|relative)[^.\n]{0,60}error|error[^.\n]{0,60}(10\s*\^|10\*\*|1e-|10\^\{)|precision (of|up to)|"
    r"(considered|judged) (as )?correct if|differs? (from [^.\n]{0,60})?by (at most|no more than|less than)|"
    r"any number of (digits|decimal)|within an error", re.IGNORECASE)
LONG_FLOAT = re.compile(r"[-+]?\d*\.\d{5,}([eE][-+]?\d+)?")  # an expected token that is judged with a tolerance
IMAGE = re.compile(r"<image>|\[image\]|!\[|(figure|picture|diagram) (below|above)|shown in (the )?(figure|fig\.|picture)|"
                   r"\b(figure|fig\.) ?\d", re.IGNORECASE)
INTERACTIVE = re.compile(r"interactive (problem|task)|(problem|task) is interactive|flush (the |your )?(output|answer)|"
                         r"fflush|idleness limit", re.IGNORECASE)


# "Print YES in any case" accepts outputs that the scorer's exact comparison would score 0.
LETTER_CASE = re.compile(r"(any|arbitrary) (letter )?(case|register)\b|either (upper|lower)|case[- ]insensitive|"
                         r"(upper|lower)(-| ?case)? (or|and/or) (in )?(upper|lower)|upper of lower|"
                         r"case (doesn't|does not|isn't|is not) (matter|important)|recogni[sz]ed as (a )?(positive|negative)",
                         re.IGNORECASE)
# In the part that says what to print, any "any" or a remark on other answers drops the row. This is strict on purpose:
# there are far more candidates than the target needs.
LOOSE_ANSWER = re.compile(r"\bany\b|possible answers?|other (correct |possible |valid )?answers|\(not all\)|"
                          r"one of the (possible|correct|valid)|will be (considered )?(valid|correct)", re.IGNORECASE)
# The source drops some exponents, so 10^9 + 7 reads "109 + 7": the statement then asks for another modulus.
LOST_MODULUS = re.compile(r"\b10[789]\s*\+\s*[79]\b")
# Dropped exponents in constraints and formulas: 10^5 -> "105", 2*10^5 -> "2*105", -10^9 -> "-109", 10^18 -> "1018",
# 10^-6 -> "10-6", 2^31 - 1 -> "231 - 1". Require bound/operator/multiplier/sign context so plain prose counts stay.
BROKEN_EXPONENT = re.compile(
    r"(?:<=|>=|≤|≥|<|>|=|\bup\s+to\b|\bat\s+most\b|\bnot\s+exceed(?:ing)?\b|\bmod(?:ulo)?\b|[*×·⋅]|-)"
    r"\s*10(?:[3-9]|1[0-8])\b"
    r"|\b10(?:[3-9]|1[0-8])\s*(?:<=|>=|≤|≥|<|>)"
    r"|\b10(?:−[1-9]|-[4-9])\b"
    r"|\b23[01]\s*-\s*1\b",
    re.IGNORECASE,
)
# The bound is often given in words ("does not exceed 105"), which no operator marks. So before the examples a power of
# ten from 103 to 109 or 1010 to 1018 standing on its own counts as lost; the few literal ones go too. After the
# examples such numbers are mostly values from the sample tests. Powers of two count only in their bound forms.
LOST_POWER = re.compile(
    r"(?<![\w.,])10(?:[3-9]|1[0-8])(?!\w|[.,]\d)"
    r"|\b2(?:3[0-2]|6[34])\s*[-\u2212\u2013]\s*1\b"
    r"|\b(?:less than|smaller than|below|exceed(?:s|ing)?)\s+2(?:3[0-2]|6[34])(?!\w|[.,]\d)"
    r"|(?:<=?|\u2264|\bgoogol,)\s*10(?:100|105|1000|10000|100000)(?:\s?000)?(?!\w|[.,]\d)",  # 10^100, 10^100000
    re.IGNORECASE,
)
_HEADING = re.IGNORECASE | re.MULTILINE
OUTPUT_HEADING = re.compile(r"^[ \t]*-*[ \t]*output(?: format| specification)?[ \t]*-*[ \t]*:?[ \t]*$", _HEADING)
EXAMPLE_HEADING = re.compile(r"^[ \t]*-*[ \t]*(?:examples?|sample[ -]?(?:inputs?|tests?)|sample \d+)\b", _HEADING)
NOTE_HEADING = re.compile(r"^[ \t]*-*[ \t]*(?:notes?|explanations?)[ \t]*-*[ \t]*:?[ \t]*$", _HEADING)
# Rows dropped after reading them: several right answers in wording the patterns miss, or a statement that does not
# define the answer.
READ_LIST = HERE / "code_topup_read_exclusions.txt"


def body(statement: str) -> str:
    """A statement without the sentences DeepCoder puts before and after every problem (code_contests statements have
    none), so that `dedup` also reads build_deepcoder.py candidates."""
    return SUFFIX.sub("", PREFIX.sub("", statement, count=1))


def heldout_rule(policy_path: Path = OCR2_POLICY):
    """The SFT held-out split's rule (pack_admission.heldout_selector over prepare_ocr2's family key) applied to a
    statement: held out when the first 8 bytes of sha256(salt, family) fall under the fraction. The key is the sha256 of the
    statement after NFC and whitespace collapse, so only a text equal to the source dataset's falls with its family."""
    spec = json.loads(Path(policy_path).read_text(encoding="utf-8"))["pack"]["heldout_eval_v1"]
    threshold = int(spec["fraction"] * 2**64)

    def held(statement: str) -> bool:
        digest = hashlib.sha256(f"{spec['salt']}\nsha256:{overlap.exact_key(statement)}".encode()).digest()
        return int.from_bytes(digest[:8], "big") < threshold
    return held


def _squash(text: str) -> str:
    return " ".join(str(text).split())


def fenced(solution: str) -> str | None:
    """A raw solution as the completion the scorer reads, or None when the scorer could not read it back."""
    if "```" in solution:
        return None
    completion = f"```python\n{solution}\n```"
    return completion if stdio_check.extract_code(completion)[0] is not None else None


def _numbers(text: str) -> list[int]:
    return [int(x) for x in text.split() if re.fullmatch(r"-?\d{1,18}", x)]


# Programs a model could write without reading the problem; a task that one of them solves pays reward for nothing.
TRIVIAL = {
    "echo": lambda text: text,
    "first_line": lambda text: (text.strip().splitlines() or [""])[0],
    "last_line": lambda text: (text.strip().splitlines() or [""])[-1],
    "first_token": lambda text: (text.split() or [""])[0],
    "last_token": lambda text: (text.split() or [""])[-1],
    "token_count": lambda text: str(len(text.split())),
    "sum": lambda text: str(sum(_numbers(text))),
    "max": lambda text: str(max(_numbers(text), default=0)),
    "min": lambda text: str(min(_numbers(text), default=0)),
}


def trivial_solver(tests: list[dict]) -> str | None:
    return next((name for name, fn in TRIVIAL.items()
                 if all(stdio_check.same_output(fn(t["input"]), t["output"]) for t in tests)), None)


def examples_then_constant(statement: str, tests: list[dict]) -> bool:
    """True when the tests whose input is not printed in the statement all expect one output (or there are none): a
    program that copies the shown examples and otherwise prints that output passes."""
    shown = f" {_squash(statement)} "
    hidden = [t for t in tests if f" {_squash(t['input'])} " not in shown]
    return len({tuple(t["output"].split()) for t in hidden}) < 2


def description(text: str) -> str:
    """The part of a problem body before its first ruled heading (-----Input----- and the like)."""
    return re.split(r"-{3,}", text, maxsplit=1)[0]


def before_examples(text: str) -> str:
    """The statement up to its examples or notes. A picture after that point illustrates; one before it may carry part of
    the problem, which the text-only prompt does not have."""
    return re.split(r"-{3,}\s*(?:examples?|sample|note)|\n\s*(?:examples?|sample input)\s*\n", text, maxsplit=1,
                    flags=re.IGNORECASE)[0]


def output_and_notes(text: str) -> str:
    """What follows the output heading up to the examples, plus the notes; the whole text without such a heading."""
    heading = OUTPUT_HEADING.search(text)
    if not heading:
        return text
    rest = text[heading.end():]
    return " ".join([EXAMPLE_HEADING.split(rest, maxsplit=1)[0], *NOTE_HEADING.split(rest)[1:]])


def _problem_keys(task: dict) -> set[str]:
    """Task id and Codeforces contest/index keys (e.g. '1234A', '1234/A', '1234_A') for Condition-2 ID exclusion."""
    keys = {str(task.get("id") or "")}
    prov = task.get("provenance") or {}
    cid, idx = prov.get("cf_contest_id"), str(prov.get("cf_index") or "").strip().upper()
    if cid and idx:
        keys.update({f"{cid}{idx}", f"{cid}/{idx}", f"{cid}_{idx}"})
    keys.discard("")
    return keys


def screen_reason(task: dict, held, listed: frozenset = frozenset(),
                  benchmark_ids: frozenset = frozenset()) -> str | None:
    """Why a converted task is left out (None = keep). The first matching rule names the row."""
    text, tests = body(task["statement"]), task["tests"]
    if benchmark_ids and (_problem_keys(task) & benchmark_ids):
        return "excluded_benchmark_id"
    if not statement_check.has_description(description(text)):
        return "statement_less"
    if IMAGE.search(before_examples(text)):
        return "needs_an_image"
    if INTERACTIVE.search(text):
        return "interactive"
    if not task["references"]:
        return "no_python3_reference"
    if len(tests) < MIN_TESTS:
        return "fewer_than_5_tests"
    if not any(t["output"].strip() for t in tests) or any(len(t["output"]) > stdio_check.MAX_OUTPUT_CHARS for t in tests):
        return "unscorable_outputs"
    if MANY_ANSWERS.search(text) or LOOSE_ANSWER.search(output_and_notes(text)):
        return "several_right_answers"
    if TOLERANCE.search(text) or any(LONG_FLOAT.fullmatch(x) for t in tests for x in t["output"].split()):
        return "needs_numeric_tolerance"
    if LETTER_CASE.search(text):
        return "any_letter_case"
    if LOST_MODULUS.search(text):
        return "damaged_formula"
    if BROKEN_EXPONENT.search(text) or LOST_POWER.search(before_examples(text)):
        return "broken_exponent"
    if task.get("id") in listed:
        return "excluded_after_reading"
    if free_reward_ids.audit([task])[0]["reason"]:
        return "free_reward_constant"
    if trivial_solver(tests):
        return "free_reward_trivial_program"
    if examples_then_constant(text, tests):
        return "free_reward_after_examples"
    if held(text):
        return "sft_heldout_rule"
    return None


def screen_rows(tasks, held, listed: frozenset = frozenset(),
                benchmark_ids: frozenset = frozenset()) -> tuple[list[dict], collections.Counter]:
    """(kept tasks, easiest Codeforces rating first and unrated last, removal counts)."""
    kept, reasons, seen_text, seen_tests = [], collections.Counter(), set(), set()
    for task in tasks:
        why = screen_reason(task, held, listed, benchmark_ids)
        text_key = overlap.norm_key(body(task["statement"]))
        tests_key = hashlib.sha256(json.dumps(sorted((t["input"].split(), t["output"].split())
                                                     for t in task["tests"])).encode()).hexdigest()
        if why is None and (text_key in seen_text or tests_key in seen_tests):
            why = "duplicate_in_candidates"
        if why is not None:
            reasons[why] += 1
            if why in ("excluded_after_reading", "excluded_benchmark_id"):  # a later copy has the same fault
                seen_text.add(text_key)
                seen_tests.add(tests_key)
            continue
        seen_text.add(text_key)
        seen_tests.add(tests_key)
        kept.append(task)
    kept.sort(key=lambda t: (not t["rating"], t["rating"]))  # stable: file order inside one rating
    return kept, reasons


def _test_key(inp: str, out: str) -> str:
    return hashlib.sha256(f"{_squash(inp)}\x00{_squash(out)}".encode()).hexdigest()


def find_duplicates(candidates: list[dict], cc_rows, held=lambda statement: False):
    """(candidate id -> signals that tie it to a code_contests row, id -> judges of the matched rows, near-miss count).

    cc_rows yields (key, statement, [(input, output), ...]) with the judge's name before the first "/" of the key.
    Signals: the matcher of sft/cross_stage_overlap.py (equal statement, or at least 20% of the candidate's 13-word runs in
    one row), or equal tests with one row (SHARED_*). `sft_heldout_family` is added when a matched row's own statement is in
    the SFT held-out split by `held`, which finds a held-out problem even where DeepCoder reworded it."""
    statements = {c["id"]: body(c["statement"]) for c in candidates}
    by_test: dict[str, set[str]] = collections.defaultdict(set)
    size: dict[str, int] = {}
    for c in candidates:
        keys = {_test_key(t["input"], t["output"]) for t in c["tests"]}
        size[c["id"]] = len(keys)
        for k in keys:
            by_test[k].add(c["id"])
    shared: dict[str, set[str]] = collections.defaultdict(set)  # candidate id -> keys of rows with equal tests
    held_rows: set[str] = set()

    def texts():
        for key, statement, tests in cc_rows:
            if statement and held(statement):
                held_rows.add(key)
            hits: dict[str, set[tuple[str, bool]]] = collections.defaultdict(set)
            for inp, out in tests:
                k = _test_key(inp, out)
                for cid in by_test.get(k, ()):
                    hits[cid].add((k, len(_squash(inp)) >= MIN_SHARED_INPUT_CHARS))
            for cid, ks in hits.items():
                if (sum(long for _, long in ks) >= SHARED_TESTS
                        or (len(ks) >= SHARED_ANY and len(ks) >= SHARED_PART * size[cid])):
                    shared[cid].add(key)
            yield key, statement

    matches = overlap.match(statements, _Pairs(texts()), floor=0.10)
    found: dict[str, list[str]] = collections.defaultdict(list)
    rows_of: dict[str, set[str]] = collections.defaultdict(set)
    near = collections.Counter()
    for cid, ms in matches.items():
        real = [m for m in ms if m.tier != "near"]
        if real:
            found[cid].append(f"statement:{overlap.best_tier(real)}")
            rows_of[cid].update(m.pack_key for m in real)
        else:
            near["near_0.10_to_0.20"] += 1
    for cid, keys in shared.items():
        found[cid].append("shared_tests")
        rows_of[cid].update(keys)
    for cid, keys in rows_of.items():
        if keys & held_rows:
            found[cid].append("sft_heldout_family")
    return dict(found), {cid: {k.split("/", 1)[0] for k in keys} for cid, keys in rows_of.items()}, near


class _Pairs:
    """cross_stage_overlap.match reads its second argument with .items() once; this streams the rows instead of a dict."""

    def __init__(self, pairs):
        self._pairs = pairs

    def items(self):
        return self._pairs


def read_jsonl(path: Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as f:
        return [json.loads(x) for x in f if x.strip()]


def write_jsonl(path: Path, rows: list[dict]) -> str:
    deepcoder.write_tasks(Path(path), rows)
    return deepcoder.sha256_file(Path(path))


def pinned_files(folder: Path):
    """The pinned train parquets of code_contests, in name order, each checked against its sha256."""
    pins = {n["file"]: n for n in _pin_nodes(json.loads(PINS.read_text(encoding="utf-8")))}
    if not pins:
        raise ValueError("no code_contests pins found")
    for name, pin in sorted(pins.items()):
        if deepcoder.sha256_file(folder / name) != pin["sha256"]:
            raise ValueError(f"{name} does not match its pin")
        yield folder / name, pin["sha256"]


def _references(column, i: int) -> list[str]:
    """Up to MAX_REFERENCES Python 3 solutions of row i, converting only those."""
    languages, solutions = column.field("language")[i].values, column.field("solution")[i].values
    found: list[str] = []
    if languages is None:
        return found
    for n, language in enumerate(languages.to_pylist()):
        if language == PYTHON3:
            completion = fenced(solutions[n].as_py())
            if completion is not None:
                found.append(completion)
                if len(found) == MAX_REFERENCES:
                    break
    return found


def codeforces_tasks(folder: Path, counts: collections.Counter):
    """Every Codeforces row the v1 builder accepts, as its task record plus provenance, rating and references."""
    import pyarrow.parquet as pq

    meta = build.SOURCES["code_contests"]
    scalar = ["name", "description", "source", "cf_rating", "cf_contest_id", "cf_index", "input_file", "output_file",
              "difficulty"]
    groups = ("public_tests", "private_tests", "generated_tests")
    seen: set[str] = set()
    for path, sha in pinned_files(folder):
        with pq.ParquetFile(path) as source:
            ordinal = -1
            for batch in source.iter_batches(batch_size=16, columns=[*scalar, *groups, "solutions"]):
                columns = {k: batch.column(k).to_pylist() for k in scalar}
                for i in range(batch.num_rows):
                    ordinal += 1
                    row = {k: columns[k][i] for k in scalar}
                    if row["source"] != CODEFORCES:
                        continue
                    counts["codeforces_rows"] += 1
                    available = 0
                    for key in groups:  # the builder keeps the first MAX_TESTS of the three lists in this order
                        pairs = _pairs_of(batch.column(key), i, stdio_check.MAX_TESTS)
                        values = batch.column(key).field("input")[i].values
                        available += 0 if values is None else len(values)
                        row[key] = {"input": [a for a, _ in pairs], "output": [b for _, b in pairs]}
                    got = build.other_judge_rows([row], {CODEFORCES}, stdio_check.MAX_TESTS, seen)
                    if not got:
                        counts["refused_by_v1_builder"] += 1  # file IO, no statement or fewer than 3 tests
                        continue
                    task = got[0]
                    task["rating"] = row["cf_rating"] or 0
                    task["provenance"] = {
                        "dataset": meta["dataset"], "revision": REVISION, "split": "train", "file": path.name,
                        "file_sha256": sha, "source_ordinal": ordinal, "licence": meta["licence"],
                        "generator": meta["generator"], "tests_available": available, "tests_kept": len(task["tests"]),
                        "cf_contest_id": row["cf_contest_id"], "cf_index": row["cf_index"]}
                    yield {**task, "references": _references(batch.column("solutions"), i)}


def code_contests_rows(folder: Path, counts: dict, skip: frozenset = frozenset()):
    """Train rows of the pinned code_contests files, except the judges in `skip`, as (judge/key, statement, tests): all
    public and private tests and the first MAX_TESTS generated ones, so every test a v1 task can hold is covered."""
    import pyarrow.parquet as pq

    for path, _ in pinned_files(folder):
        counts["files"] = counts.get("files", 0) + 1
        with pq.ParquetFile(path) as source:
            ordinal = -1
            columns = ["description", "source", "public_tests", "private_tests", "generated_tests"]
            for batch in source.iter_batches(batch_size=16, columns=columns):
                sources = batch.column("source").to_pylist()
                for i, statement in enumerate(batch.column("description").to_pylist()):
                    ordinal += 1
                    judge = JUDGE_NAMES.get(sources[i], "unknown")
                    if judge in skip:
                        continue
                    tests = []
                    for key, limit in (("public_tests", None), ("private_tests", None),
                                       ("generated_tests", stdio_check.MAX_TESTS)):
                        tests += _pairs_of(batch.column(key), i, limit)
                    counts["rows"] = counts.get("rows", 0) + 1
                    counts["tests"] = counts.get("tests", 0) + len(tests)
                    yield f"{judge}/{path.name}#{ordinal}", statement or "", tests


def _pairs_of(column, i: int, limit: int | None) -> list[tuple[str, str]]:
    """The (input, output) pairs of row i of a struct<input: list, output: list> column, without converting the rest."""
    sides = []
    for side in ("input", "output"):
        values = column.field(side)[i].values
        if values is None:
            return []
        sides.append((values if limit is None else values.slice(0, limit)).to_pylist())
    return list(zip(*sides))


def _pin_nodes(node):
    if isinstance(node, dict):
        file = str(node.get("file", ""))
        if file.startswith("train-") and "-of-00039-" in file and "sha256" in node:
            yield node
        for v in node.values():
            yield from _pin_nodes(v)
    elif isinstance(node, list):
        for v in node:
            yield from _pin_nodes(v)


def check_task(candidate: dict, score) -> tuple[dict | None, str | None]:
    """(task without references, None) when one reference scores 1 twice under TIME_MARGIN of the time limit, no other
    reference gives a wrong answer (a sign of several right answers) and the empty program scores 0."""
    task = strip_references(candidate)
    tight = {**task, "time_limit_s": task.get("time_limit_s", 4) * TIME_MARGIN}

    def run(on: dict, completion: str) -> dict:
        result = score(on, completion)
        if result["reason"] == "runner exited with 125":  # Docker itself could not start the container
            raise RuntimeError(f"Docker failed for {task['id']}: {result['reason']}")
        return result

    passed, differs, last = False, False, "no reference"
    for ref in candidate.get("references") or []:
        first = run(task if passed else tight, ref)
        differs = differs or first["reason"] == "wrong answer on a test"
        if passed:
            continue
        if first["reward"] != 1:
            last = first["reason"]
        elif run(tight, ref)["reward"] != 1:
            last = "reference not stable"
        else:
            passed = True
    if not passed:
        return None, last
    if differs:
        return None, "references disagree"
    wrong = run(task, deepcoder.WRONG)
    if wrong["reward"] != 0 or wrong["reason"] != "wrong answer on a test":
        return None, "empty program not rejected: " + wrong["reason"]
    return task, None


def select(candidates: list[dict], target: int, workers: int, score, progress=print) -> tuple[list[dict], dict]:
    """The first `target` candidates in file order that pass check_task (all of them when target is 0)."""
    kept, skipped, checked = [], collections.Counter(), 0
    step = max(1, workers) * 8
    with ThreadPoolExecutor(max(1, workers)) as pool:
        for start in range(0, len(candidates), step):
            for task, why in pool.map(lambda c: check_task(c, score), candidates[start:start + step]):
                if target and len(kept) >= target:
                    break
                checked += 1
                if task is None:
                    skipped[why] += 1
                else:
                    kept.append(task)
            broken = sum(n for why, n in skipped.items() if why.startswith(("runner exited", "no readable output")))
            if broken > max(10, checked // 20):
                raise RuntimeError(f"the runner failed on {broken} of {checked} tasks; check Docker before going on")
            progress(f"checked {checked}, kept {len(kept)}")
            if target and len(kept) >= target:
                break
    return kept, {"checked": checked, "kept": len(kept), "skipped": dict(skipped.most_common())}


def write_outputs(tasks: list[dict], out_dir: Path) -> dict:
    """The task file and Team 9's pool file ({id, text} with the statement, as for the v1 pool)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pool = [{"id": t["id"], "text": t["statement"]} for t in tasks]
    return {f"{NAME}.tasks.jsonl": write_jsonl(out_dir / f"{NAME}.tasks.jsonl", tasks),
            f"{NAME}.pool.jsonl": write_jsonl(out_dir / f"{NAME}.pool.jsonl", pool)}


def summary(tasks: list[dict]) -> dict:
    """Public facts about the chosen tasks (no ids, no text)."""
    ratings = collections.Counter(t["rating"] for t in tasks)
    chars = sorted(len(t["statement"]) for t in tasks)
    contests = [int(t["provenance"]["cf_contest_id"]) for t in tasks if t["provenance"].get("cf_contest_id")]
    return {"by_rating": {str(r or "unrated"): ratings[r] for r in sorted(ratings, key=lambda r: (not r, r))},
            "statement_chars": {"median": chars[len(chars) // 2], "p95": chars[int(len(chars) * 0.95)], "max": chars[-1]},
            "contest_ids": {"min": min(contests, default=None), "max": max(contests, default=None),
                            "tasks_without_one": len(tasks) - len(contests)}}


def strip_references(task: dict) -> dict:
    return {k: v for k, v in task.items() if k != "references"}


def rebuild(tasks, ids: list[str]) -> list[dict]:
    """The listed tasks, in the list's order."""
    want = set(ids)
    found = {t["id"]: strip_references(t) for t in tasks if t["id"] in want}
    if len(found) != len(ids):
        raise ValueError(f"{len(ids) - len(found)} listed ids are not in the source")
    return [found[i] for i in ids]


def cmd_screen(a) -> int:
    t0, counts = time.time(), collections.Counter()
    listed = frozenset(overlap.read_ids(READ_LIST))
    bench = frozenset(overlap.read_ids(a.exclude_problem_ids)) if getattr(a, "exclude_problem_ids", None) else frozenset()
    kept, reasons = screen_rows(codeforces_tasks(a.code_contests, counts), heldout_rule(), listed, bench)
    rec = {**counts, "read_list_ids": len(listed), "read_list_sha256": deepcoder.sha256_file(READ_LIST),
           "benchmark_exclude_ids": len(bench),
           "benchmark_exclude_sha256": deepcoder.sha256_file(a.exclude_problem_ids) if bench else None,
           "records": len(kept) + sum(reasons.values()), "candidates": len(kept), "removed": dict(reasons.most_common()),
           "candidates_sha256": write_jsonl(a.out, kept), "seconds": round(time.time() - t0, 1)}
    a.report.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec))
    return 0


def cmd_dedup(a) -> int:
    t0, counts = time.time(), {}
    candidates = read_jsonl(a.candidates)
    skip = frozenset(x for x in a.skip_judge.split(",") if x)
    if not skip <= set(build.JUDGES):
        raise ValueError(f"unknown judge in {sorted(skip)}")
    found, judges, near = find_duplicates(candidates, code_contests_rows(a.code_contests, counts, skip), heldout_rule())
    kept = [c for c in candidates if c["id"] not in found]

    def tally(values) -> dict:
        return dict(collections.Counter("+".join(sorted(v)) for v in values).most_common())

    rec = {"candidates": len(candidates), "candidates_sha256": deepcoder.sha256_file(a.candidates),
           "compared_without_judges": sorted(skip), "code_contests": counts,
           "removed": len(found), "removed_by_signals": tally(found.values()),
           "removed_by_matched_judges": tally(judges.values()),
           "near_misses_kept": dict(near), "kept": len(kept), "deduped_sha256": write_jsonl(a.out, kept),
           "seconds": round(time.time() - t0, 1)}
    a.report.write_text(json.dumps(rec, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(rec))
    return 0


def cmd_verify(a) -> int:
    screen = json.loads(a.screen_report.read_text(encoding="utf-8"))
    dedup = json.loads(a.dedup_report.read_text(encoding="utf-8"))
    if dedup["candidates_sha256"] != screen["candidates_sha256"]:
        raise ValueError("the deduplication report is not for the screened file")
    if not set(dedup["compared_without_judges"]) <= {"codeforces"}:
        raise ValueError("the deduplication left out judges the v1 pool is built from")
    if bool(a.record) == bool(a.deduped):
        raise ValueError("give exactly one of --record (Team 9 decontamination record) or --deduped (no decontamination, TSAI decision of 16 Dec 2026)")
    if a.record:
        record = json.loads(a.record.read_text(encoding="utf-8"))
        if (record.get("set") != SET_ID or record.get("ok") is not True or record.get("scope") != "full set"
                or record.get("set_sha256") != deepcoder.FINGERPRINT_SHA256 or record.get("rows_canary") != 0
                or record.get("checks", {}).get("clean_file_flags_0") is not True or len(record.get("clean", [])) != 1):
            raise ValueError("expected a successful full Team 9 v2 decontamination record")
        if record["inputs"][0]["sha256"] != dedup["deduped_sha256"]:
            raise ValueError("the decontamination record is not for the deduplicated file")
        clean = a.record.parent / record["clean"][0]["name"]
        if deepcoder.sha256_file(clean) != record["clean"][0]["sha256"]:
            raise ValueError("the clean file does not match the decontamination record")
        decontam = {"fingerprints": record.get("fingerprints"), "set_sha256": record["set_sha256"],
                    "scope": record["scope"], "benchmarks": record.get("benchmarks"), "tools": record.get("tools"),
                    "rows_in": record["rows_in"], "flagged": record["rows_flagged"],
                    "flagged_by_benchmark": record.get("by_benchmark"), "canary": record["rows_canary"],
                    "kept": record["rows_kept"], "clean_sha256": record["clean"][0]["sha256"]}
    else:
        clean = a.deduped
        if deepcoder.sha256_file(clean) != dedup["deduped_sha256"]:
            raise ValueError("the deduplicated file does not match the deduplication report")
        decontam = {"skipped": "TSAI decision: no decontamination filter (15 and 16 Dec 2026)", "clean_sha256": dedup["deduped_sha256"]}
    if stdio_check.RUNNER_KIND != "docker" or "@sha256:" not in stdio_check.IMAGE:
        raise ValueError("score with the Docker runner and G10_RL_IMAGE pinned by digest")
    t0 = time.time()
    tasks, counts = select(read_jsonl(clean), a.target, a.workers, stdio_check.score)
    if not tasks or len(tasks) < a.target:
        print(f"only {len(tasks)} tasks passed; target {a.target} not reached", file=sys.stderr)
        return 1
    outputs = write_outputs(tasks, a.out_dir)
    ids = [t["id"] for t in tasks]
    ids_path = a.out_dir / f"{NAME}.ids.txt"
    ids_path.write_text("\n".join(ids) + "\n", encoding="utf-8", newline="\n")
    manifest = {
        "name": NAME, "status": STATUS, "dataset": build.SOURCES["code_contests"]["dataset"], "revision": REVISION,
        "split": "train", "licence_table_set": SET_ID, "screen": screen, "dedup": dedup,
        "decontam": decontam,
        "verify": {**counts, "target": a.target, "workers": a.workers, "image": stdio_check.IMAGE,
                   "max_tests": stdio_check.MAX_TESTS, "reference_time_margin": TIME_MARGIN,
                   "seconds": round(time.time() - t0, 1)},
        "selected": summary(tasks), "tasks": len(tasks), "ids_sha256": overlap.ids_sha256(ids),
        "ids_file_sha256": deepcoder.sha256_file(ids_path), "outputs": outputs,
    }
    a.manifest.parent.mkdir(parents=True, exist_ok=True)
    a.manifest.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8", newline="\n")
    print(json.dumps({"kept": len(tasks), **manifest["verify"], "outputs": outputs}))
    return 0


def cmd_build(a) -> int:
    manifest = json.loads(a.manifest.read_text(encoding="utf-8"))
    if not manifest.get("ids_file_sha256"):
        raise ValueError("the manifest has no ids_file_sha256")
    if deepcoder.sha256_file(a.ids) != manifest["ids_file_sha256"]:
        raise ValueError("the id file does not match the manifest")
    ids = a.ids.read_text(encoding="utf-8").split()
    if overlap.ids_sha256(ids) != manifest["ids_sha256"]:
        raise ValueError("the id list does not match the manifest")
    tasks = rebuild(codeforces_tasks(a.code_contests, collections.Counter()), ids)
    outputs = write_outputs(tasks, a.out_dir)
    ok = outputs == manifest["outputs"]
    print(json.dumps({"tasks": len(ids), "outputs": outputs, "ok": ok}))
    return 0 if ok else 1


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="command", required=True)
    for name, fn, paths in (("screen", cmd_screen, ("code-contests", "out", "report")),
                            ("dedup", cmd_dedup, ("candidates", "code-contests", "out", "report")),
                            ("verify", cmd_verify, ("screen-report", "dedup-report", "out-dir", "manifest")),
                            ("build", cmd_build, ("code-contests", "ids", "manifest", "out-dir"))):
        p = sub.add_parser(name)
        p.set_defaults(fn=fn)
        for arg in paths:
            p.add_argument(f"--{arg}", type=Path, required=True)
        if name == "screen":
            p.add_argument("--exclude-problem-ids", type=Path,
                           help="Team 9 benchmark problem-ID exclusion list (e.g. 1234A or cc-codeforces-...)")
        if name == "dedup":
            p.add_argument("--skip-judge", default="", help="judges whose rows are not compared (comma list)")
        if name == "verify":
            p.add_argument("--record", type=Path, help="Team 9 decontamination record of the deduplicated file")
            p.add_argument("--deduped", type=Path, help="the deduplicated file itself; verifies without decontamination (TSAI decision)")
            p.add_argument("--target", type=int, default=1000)
            p.add_argument("--workers", type=int, default=8)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    raise SystemExit(main())
