#!/usr/bin/env python3
"""Cross-set prompt deduplication for the SFT mix (G10-C, part 1).

Several sets of the mix hold the same task (the same competitive-programming statement or the same maths
problem reached through two sources). Training on both copies spends GPU hours twice on one prompt. This tool
finds the prompts that appear in more than one set and writes, for every set, the ids of the rows to drop.

    python prompt_dedup.py run --out-dir out --set sft-a=rows_a/ --set sft-b=rows_b.jsonl.gz [--set ...]

The sets are given in priority order: the FIRST set that holds a prompt owns it; every row of a later set with
the same prompt is listed in `<set>.prompt_dup_ids.txt` (one id per line, in file order).

Which rows are checked (lead decision on #2007, option 1)
  * Only a row with exactly ONE `user` turn and NO tool list in its system turn is checked. Its prompt is the content of
    that user turn in the rendered transcript (`text`).
  * Every other row is counted as `rows_not_checked` (reason: `no_user_turn`, `multi_user_turn` or `tool_list`) and
    kept, never dropped: a tool list or a later turn can make two rows with the same first user turn two different tasks.
    A tool list is a line `Tools:` in the system turn, as `convert.py` writes it.

What counts as the same prompt
  * Two prompts are the same when `source_index.family_sha256` gives the same value: Unicode NFC, runs of
    whitespace collapsed, ends stripped. Nothing else is changed: no NFKC, no case folding, ZWJ and ZWNJ stay,
    so two Indic prompts that differ in a joiner are two prompts. Near duplicates are NOT found (they need a review).

What is NOT dropped
  * Rows of the owning set that share one prompt (several solutions or answers to one problem stay: more than one
    response to a prompt is useful SFT data). They are counted as `rows_in_set_repeats`, as information only.
  * Anything inside a set: this is a cross-set tool.

Without the rows (`--keys`): the v3.2 run deletes the clean rows after each part (`--drop-clean`). `decontam_run.py
--keep-prompt-keys` (on by default in `decontam_pipeline.py`) writes `<set>.prompt_keys.jsonl` first: one line per clean row,
`{"id", "key"}` for a checked row or `{"id", "skip": reason}` for one that is not, by the same rule as `checked_prompt`. Give
those files instead of rows and add `--keys`; the drop lists and counts are the ones the rows would give.

The report holds counts, hashes and file digests only, never prompt text. A 64-bit key is used (the first 16 hex
digits of the family sha256); the report states the expected number of accidental collisions for the run.

Memory: one uint64 per row and one flag per row (about 9 bytes), no text is kept. Two passes over the inputs:
pass 1 reads `text`, pass 2 reads only the row ids that the drop decision needs.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import sys
from array import array
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import source_index  # noqa: E402  (the one prompt-identity rule of the SFT pipeline)

IM_START_USER = "<|im_start|>user\n"
IM_END = "<|im_end|>"
KEY_BITS = 64
REPORT_VERSION = 1


NOT_CHECKED_REASONS = ("no_user_turn", "multi_user_turn", "tool_list")
TOOL_LIST_LINE = "\nTools:\n"


def checked_prompt(text) -> tuple[str | None, str | None]:
    """(prompt, None) for a row that is checked, or (None, reason) for one that is not.

    A checked row has exactly one user turn and no tool list before it. That text is the system turn, which `render` always
    writes first; it is read whether or not it starts with the system marker, so a row of another shape is not let through.
    The system turn cannot hold special tokens (`render` refuses them), so the first `<|im_start|>user` in the text is a real turn start, and counting the
    marker counts the user turns. The check against `render.parse` is in the tests."""
    if not isinstance(text, str):
        return None, "no_user_turn"
    users = text.count(IM_START_USER)
    if users == 0:
        return None, "no_user_turn"
    if users > 1:
        return None, "multi_user_turn"
    head = text[:text.find(IM_START_USER)]     # everything before the user turn: the system turn of every row `render` writes
    if ("\n" + head).find(TOOL_LIST_LINE) >= 0:
        return None, "tool_list"
    start = text.find(IM_START_USER) + len(IM_START_USER)
    end = text.find(IM_END, start)
    if end < 0:
        return None, "no_user_turn"
    return text[start:end], None


def first_user_prompt(text) -> str | None:
    """Content of the first user turn of a rendered transcript, or None when there is none (no check on tools or turn count)."""
    if not isinstance(text, str):
        return None
    start = text.find(IM_START_USER)
    if start < 0:
        return None
    start += len(IM_START_USER)
    end = text.find(IM_END, start)
    return None if end < 0 else text[start:end]


def prompt_key(prompt: str) -> int:
    """64-bit key of a prompt: the first 16 hex digits of `source_index.family_sha256`."""
    return int(source_index.family_sha256(prompt)[:16], 16)


def input_files(path: Path) -> list[Path]:
    """A file, or the `*.jsonl` and `*.jsonl.gz` files of a folder in name order (unfinished `.tmp` parts are not read)."""
    path = Path(path)
    if path.is_file():
        if path.name.endswith(".tmp"):
            raise SystemExit(f"{path} is an unfinished part (.tmp); give a finished .jsonl or .jsonl.gz file")
        return [path]
    if not path.is_dir():
        raise SystemExit(f"{path} is not a file or a folder")
    files = sorted(p for p in path.iterdir() if p.is_file() and (p.name.endswith(".jsonl") or p.name.endswith(".jsonl.gz")))
    if not files:
        raise SystemExit(f"{path} holds no .jsonl or .jsonl.gz file")
    return files


def _lines(path: Path):
    opener = gzip.open if path.name.endswith(".gz") else open
    with opener(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                yield line


def _row(line: str, path: Path) -> dict:
    row = json.loads(line)
    if not isinstance(row, dict):
        raise SystemExit(f"{path}: a line is JSON but not a row object ({type(row).__name__}); is this a manifest and not a rows file?")
    return row


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def scan_set(files: list[Path], from_keys: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """(keys, status) with one entry per row, in file order. status 0: checked (the key is meaningful); otherwise
    1 + the index of the reason in NOT_CHECKED_REASONS. With `from_keys` the files are prompt-key files written by
    `decontam_run.py --keep-prompt-keys` (`{"id", "key"}` or `{"id", "skip"}` per row) and no text is read."""
    keys = array("Q")
    status = bytearray()
    for path in files:
        for line in _lines(path):
            row = _row(line, path)
            if from_keys:
                if "key" in row:
                    try:
                        value = int(row["key"], 16)
                    except (TypeError, ValueError):
                        raise SystemExit(f"{path}: a row has a key that is not hexadecimal")
                    if not 0 <= value < 1 << KEY_BITS:
                        raise SystemExit(f"{path}: a key does not fit in {KEY_BITS} bits")
                    keys.append(value)
                    status.append(0)
                elif row.get("skip") in NOT_CHECKED_REASONS:
                    keys.append(0)
                    status.append(1 + NOT_CHECKED_REASONS.index(row["skip"]))
                else:
                    raise SystemExit(f"{path}: a row has neither a key nor a known skip reason; is this a prompt-key file?")
                continue
            prompt, reason = checked_prompt(row.get("text"))
            if reason is not None:
                keys.append(0)
                status.append(1 + NOT_CHECKED_REASONS.index(reason))
            else:
                keys.append(prompt_key(prompt))
                status.append(0)
    return np.frombuffer(keys, dtype=np.uint64).copy(), np.frombuffer(status, dtype=np.uint8).copy()


def plan(scanned: list[tuple[str, np.ndarray, np.ndarray]]) -> tuple[list[np.ndarray], list[dict], list[dict]]:
    """Drop masks per set (priority = list order), per-set counts, and the shared-prompt count of every pair of sets."""
    claimed = np.empty(0, dtype=np.uint64)
    masks: list[np.ndarray] = []
    stats: list[dict] = []
    uniques: list[np.ndarray] = []
    for name, keys, status in scanned:
        has = status == 0
        valid = keys[has]
        unique = np.unique(valid)
        lost = unique[np.isin(unique, claimed)]
        drop = has & np.isin(keys, lost)
        masks.append(drop)
        uniques.append(unique)
        stats.append({
            "set": name,
            "rows": int(len(keys)),
            "rows_not_checked": int((~has).sum()),
            "rows_not_checked_by_reason": {r: int((status == 1 + i).sum()) for i, r in enumerate(NOT_CHECKED_REASONS)},
            "unique_prompts": int(len(unique)),
            "rows_in_set_repeats": int(len(valid) - len(unique)),
            "prompts_owned_elsewhere": int(len(lost)),
            "rows_dropped": int(drop.sum()),
            "rows_kept": int(len(keys) - drop.sum()),
        })
        claimed = np.union1d(claimed, unique)
    pairs = []
    for i in range(len(scanned)):
        for j in range(i + 1, len(scanned)):
            shared = int(len(np.intersect1d(uniques[i], uniques[j], assume_unique=True)))
            if shared:
                pairs.append({"owner": scanned[i][0], "other": scanned[j][0], "shared_prompts": shared})
    pairs.sort(key=lambda p: (-p["shared_prompts"], p["owner"], p["other"]))
    return masks, stats, pairs


def write_drop_ids(files: list[Path], mask: np.ndarray, out_path: Path) -> tuple[int, str]:
    """Write the ids of the masked rows; returns (count, sha256 of the file). Refuses when the row count changed since pass 1."""
    at = 0
    written = 0
    digest = hashlib.sha256()
    with open(out_path, "w", encoding="utf-8") as out:
        for path in files:
            for line in _lines(path):
                if at >= len(mask):
                    raise SystemExit(f"{path}: more rows than in pass 1 ({len(mask)}); the input changed while running")
                if mask[at]:
                    row_id = _row(line, path).get("id")
                    if not isinstance(row_id, str) or not row_id:
                        raise SystemExit(f"{path}: row {at} has no string id")
                    entry = row_id + "\n"
                    out.write(entry)
                    digest.update(entry.encode("utf-8"))
                    written += 1
                at += 1
    if at != len(mask):
        raise SystemExit(f"fewer rows than in pass 1 ({at} against {len(mask)}); the input changed while running")
    return written, digest.hexdigest()


def run(sets: list[tuple[str, Path]], out_dir: Path, from_keys: bool = False) -> dict:
    names = [n for n, _ in sets]
    if len(set(names)) != len(names):
        raise SystemExit("set names must be unique")
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {name: input_files(path) for name, path in sets}
    scanned = [(name, *scan_set(files[name], from_keys)) for name in names]
    masks, stats, pairs = plan(scanned)
    total_unique = sum(s["unique_prompts"] for s in stats)
    for name, mask, stat in zip(names, masks, stats):
        ids_path = out_dir / f"{name}.prompt_dup_ids.txt"
        count, digest = write_drop_ids(files[name], mask, ids_path)
        if count != stat["rows_dropped"]:
            raise SystemExit(f"{name}: wrote {count} ids, planned {stat['rows_dropped']}")
        stat["drop_ids_file"] = ids_path.name
        stat["drop_ids_sha256"] = digest
        stat["input_files"] = [{"name": p.name, "bytes": p.stat().st_size, "sha256": sha256_file(p)} for p in files[name]]
    report = {
        "report_version": REPORT_VERSION,
        "rule": "rows with one user turn and no tool list in the system turn; that user turn; source_index.family_sha256 (NFC, whitespace collapsed); 64-bit key; first set listed owns a prompt",
        "key_bits": KEY_BITS,
        "input_kind": "prompt_keys" if from_keys else "rows",
        "expected_accidental_key_collisions": (total_unique ** 2) / 2.0 ** (KEY_BITS + 1),
        "source_index_sha256": sha256_file(HERE / "source_index.py"),
        "set_order": names,
        "totals": {**{k: sum(s[k] for s in stats) for k in ("rows", "rows_not_checked", "rows_dropped", "rows_kept", "rows_in_set_repeats")},
                   "rows_not_checked_by_reason": {r: sum(s["rows_not_checked_by_reason"][r] for s in stats) for r in NOT_CHECKED_REASONS}},
        "sets": stats,
        "shared_prompt_pairs": pairs,
    }
    (out_dir / "prompt_dedup_report.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="find cross-set duplicate prompts and write the ids to drop")
    p.add_argument("--set", action="append", required=True, metavar="NAME=PATH",
                   help="a set and its rows (a .jsonl or .jsonl.gz file, or a folder of them); repeat in priority order")
    p.add_argument("--keys", action="store_true",
                   help="the --set files are prompt-key files (<set>.prompt_keys.jsonl from decontam_run.py --keep-prompt-keys), not rows")
    p.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    sets = []
    for item in args.set:
        name, sep, path = item.partition("=")
        if not sep or not name or not path:
            parser.error(f"--set needs NAME=PATH, got {item!r}")
        sets.append((name, Path(path)))
    report = run(sets, Path(args.out_dir), args.keys)
    t = report["totals"]
    print(f"rows {t['rows']}, dropped {t['rows_dropped']}, kept {t['rows_kept']}, not checked {t['rows_not_checked']} {t['rows_not_checked_by_reason']}, "
          f"in-set repeats kept {t['rows_in_set_repeats']}")
    for s in report["sets"]:
        print(f"  {s['set']}: rows {s['rows']} dropped {s['rows_dropped']} (prompts owned elsewhere {s['prompts_owned_elsewhere']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
