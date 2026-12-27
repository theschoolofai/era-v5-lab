#!/usr/bin/env python3
"""The post-training data chain in one command: download, convert, tokenise, check and cut shards (G10).

    python post_pipeline.py --sets sft-dolly-15k,sft-oasst2 --work W --revisions-json hf_pins.json \\
        --dictionary-dir D --encoder E --expect-dictionary-sha HEX --expect-encoder-sha HEX [--max-tokens N] [--name post]

Each stage is a command that already exists; this file only runs them in order, checks what each one left behind, and stops with a reason.

  1. per set: `sft_v1_records.py full` streams the pinned Hub files, converts them with the set's adapter, tokenises with the final
     dictionary and encoder (the native route), checks every row and writes `W/records/<set>.full.record.json` and the gzipped parts
     under `W/converted/<set>/`.
  2. all sets together: `post_shard_cut.cut_records` cuts the parts into shards under `W/shards/<name>/` with a `release.manifest`.
     Ids are unique across the sets. Anything left out is listed there with its reason.

A rerun does only what is missing. A set is not converted again when its record is for the same dictionary and encoder, its row
checks passed, its rerun was deterministic, every part file still has the sha256 the record names, and the record's decision,
generator model, licence and source still equal the set's row in the licence table (a set that is `excluded` or gone from the table now is
not reused). A record with no pipeline note was made outside this command and its row limit is unknown: it is converted again unless
`--adopt-records` says to take it as a full conversion. A shard folder that already holds
exactly these inputs under these pins is kept; a shard folder that holds anything else stops the run, and nothing in it is deleted.
A set that fails is named in the manifest and no shards are cut that run: a release that silently lacks a set is worse than no release.

Clean here means the adapter's own filters and the record's row checks. There is no decontamination step (TSAI, 16 Dec) and no
cross-set prompt dedup (`prompt_dedup.py` reads the parts if that is wanted). Shards follow the order of `--sets`; mixing is a later step.

`W/pipeline.manifest` holds the pins, each set's status, counts and hashes, and the release summary. Ids, counts and hashes only, no text.
One run at a time per work folder: nothing locks it. A run with `--max-rows` is a test run: its records are never reused by a run without it
(and the manifest says `max_rows`). Run it first with `--max-rows` over the whole set list and the final dictionary, read the manifest, and only
then convert in full. Only the `sft` role is handled: RL prompts and DPO pairs are other record formats (spec section 3).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import post_shard as ps  # noqa: E402
import post_shard_cut as cut  # noqa: E402

MANIFEST_FILE = "pipeline.manifest"
SET_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class PipelineError(SystemExit):
    """A refusal that stops the run (the message is the whole explanation)."""


def _hex(value, what: str) -> str:
    if not (isinstance(value, str) and len(value) == 64 and set(value) <= cut.HEX64):
        raise PipelineError(f"{what} must be a lower-case hex sha256")
    return value


def parse_sets(text: str) -> list[str]:
    sets = [s.strip() for s in text.split(",") if s.strip()]
    if not sets:
        raise PipelineError("--sets names no set")
    bad = [s for s in sets if not SET_ID.match(s)]
    if bad:
        raise PipelineError(f"not a set id: {bad}")
    dup = sorted({s for s in sets if sets.count(s) > 1})
    if dup:
        raise PipelineError(f"a set is named twice: {dup}")
    return sets


def record_path(work: Path, set_id: str) -> Path:
    return work / "records" / f"{set_id}.full.record.json"


def limit_path(work: Path, set_id: str) -> Path:
    """What this pipeline knew about the conversion when it made it: the row limit. The converter's own record does not say whether
    `--max-rows` was used, so a test run's record must not be taken for a full one."""
    return work / "records" / f"{set_id}.pipeline.json"


def parts_dir(work: Path, set_id: str) -> Path:
    return work / "converted" / set_id


LICENCE_KEYS = ("decision", "generator_model", "licence", "source")
_CONVERT = None


def _convert():
    """`convert.py`, loaded once and only when a record is checked: the licence rule has one home, and this file does not copy it."""
    global _CONVERT
    if _CONVERT is None:
        import importlib.util
        spec = importlib.util.spec_from_file_location("g10_convert_pipeline", HERE / "convert.py")
        mod = importlib.util.module_from_spec(spec)
        sys.modules["g10_convert_pipeline"] = mod
        spec.loader.exec_module(mod)
        _CONVERT = mod
    return _CONVERT


def current_licence(set_id: str) -> dict:
    """The set's Stage 1 row of `licences/licence_table.md` as `convert.py` reads it now; a set that is not in the table raises KeyError."""
    try:
        return _convert().licence_row(set_id)
    except SystemExit:
        raise KeyError(set_id) from None


def licence_problems(rec: dict, set_id: str) -> list[str]:
    """Why a stored record no longer matches the licence table: the converter refuses a set that is not `allowed` or `TSAI reserves`, and so must a reuse."""
    try:
        row = current_licence(set_id)
    except KeyError:
        return ["the set is not in the Stage 1 licence table now"]
    try:
        _convert().check_allowed(row)
    except SystemExit:
        return [f"the licence table now says decision {row['decision']!r}"]
    return [f"the record's {k} differs from the licence table now" for k in LICENCE_KEYS if rec.get(k) != row.get(k)]


def record_problems(work: Path, set_id: str, dictionary_sha: str, encoder_sha: str, max_rows=None, adopt: bool = False) -> list[str]:
    """Why the stored full record of `set_id` cannot be reused (empty list: it can). Reads the part files to check their sha256.
    A record with no `.pipeline.json` next to it was made outside this command (by hand with `sft_v1_records.py full`): the converter's record
    does not carry the row limit, so it is reused only when `adopt` says to take it as a full conversion."""
    try:
        return _record_problems(work, set_id, dictionary_sha, encoder_sha, max_rows, adopt)
    except (OSError, RecursionError, TypeError, AttributeError, KeyError, ValueError, IndexError, OverflowError) as e:
        # the record, its note and its parts are other programs' files: whatever else they do to the reader is a reason not to reuse them, never an exception out of `run` (Data A's re-review of #2382)
        return [f"the record cannot be checked ({type(e).__name__})"]


def _record_problems(work: Path, set_id: str, dictionary_sha: str, encoder_sha: str, max_rows=None, adopt: bool = False) -> list[str]:
    path = record_path(work, set_id)
    if not path.is_file():
        return ["no record"]
    try:
        rec = json.loads(path.read_text(encoding="utf-8"))
    except (ValueError, RecursionError):
        return ["the record is not JSON"]
    except OSError:
        return ["the record cannot be read"]
    if not isinstance(rec, dict):
        return ["the record is not an object"]
    problems = []
    stored = None
    if not limit_path(work, set_id).is_file() and not adopt:
        problems.append("no pipeline note: made outside this command, so its row limit is unknown (--adopt-records takes it as a full conversion)")
    if limit_path(work, set_id).is_file():
        try:
            note = json.loads(limit_path(work, set_id).read_text(encoding="utf-8"))
            if note.get("record_sha256") != ps.sha256_file(path):
                problems.append("the record changed after this pipeline wrote it")
            stored = note.get("max_rows")
        except (OSError, ValueError, AttributeError, RecursionError):
            problems.append("the pipeline note is unreadable")
    if stored != max_rows:
        problems.append(f"made with max_rows={stored}, now {max_rows}")
    if rec.get("set") != set_id:
        problems.append(f"the record is for {rec.get('set')!r}")
    if rec.get("route") != "native":
        problems.append(f"route is {rec.get('route')!r}, not native")
    if rec.get("dictionary_sha256") != dictionary_sha:
        problems.append("another dictionary")
    if rec.get("encoder_sha256") != encoder_sha:
        problems.append("another encoder")
    if not (isinstance(rec.get("checks"), dict) and rec["checks"].get("checks_ok") is True):
        problems.append("the row checks did not pass")
    if rec.get("deterministic_rerun") is False:
        problems.append("the rerun was not deterministic")
    problems += licence_problems(rec, set_id)
    if not (isinstance(rec.get("rows_out"), int) and not isinstance(rec["rows_out"], bool) and rec["rows_out"] > 0):
        problems.append("no rows_out")
    if not (isinstance(rec.get("tokenizer_sha256"), str) and len(rec["tokenizer_sha256"]) == 64):
        problems.append("no tokenizer_sha256")
    parts = rec.get("parts")
    if not (isinstance(parts, list) and parts and all(isinstance(p, dict) and isinstance(p.get("name"), str) and isinstance(p.get("gz_sha256"), str) for p in parts)):
        return problems + ["no parts"]
    for p in parts:
        file = parts_dir(work, set_id) / p["name"]
        shown = p["name"] if len(p["name"]) <= 80 else p["name"][:77] + "..."
        try:                                  # a name the file system cannot hold raises OSError here, which is a record that names a file that cannot exist
            present = file.is_file()
            differs = present and ps.sha256_file(file) != p["gz_sha256"]
        except OSError as e:
            problems.append(f"{shown} cannot be read ({type(e).__name__})")
            continue
        if not present:
            problems.append(f"{shown} is missing")
        elif differs:
            problems.append(f"{shown} differs from the record")
    return problems


def convert_command(set_id: str, a, work: Path) -> list[str]:
    cmd = [sys.executable, str(HERE / "sft_v1_records.py"), "full", "--set", set_id,
           "--dictionary-dir", str(a.dictionary_dir), "--encoder", str(a.encoder),
           "--expect-dictionary-sha", a.expect_dictionary_sha, "--expect-encoder-sha", a.expect_encoder_sha,
           "--out-dir", str(work / "converted"), "--record-dir", str(work / "records")]
    if a.revisions_json:
        cmd += ["--revisions-json", str(a.revisions_json)]
    if a.local_root:
        cmd += ["--local-root", str(a.local_root)]
    if a.max_rows:
        cmd += ["--max-rows", str(a.max_rows)]
    if a.budget_gb is not None:
        cmd += ["--budget-gb", str(a.budget_gb)]
    if a.global_budget_gb is not None:
        cmd += ["--global-budget-gb", str(a.global_budget_gb)]
    return cmd


def do_set(set_id: str, a, work: Path, runner=None) -> dict:
    """Stage 1 for one set. Returns its manifest entry; never raises for a failed conversion (the entry says what failed). The files it reads and writes are other programs'
    (the converter's record, the parts, this pipeline's note): a file that cannot be read, hashed or written, or is nested beyond what the JSON reader holds, is a failed entry with
    the name of the exception, so `run` still writes its manifest and names the set (Data A's re-review of #2382: six such cases left a traceback and no manifest)."""
    entry = {"set": set_id}
    where = ["record_check"]
    try:
        return _do_set(set_id, a, work, runner, entry, where)
    except (OSError, RecursionError, TypeError, AttributeError, KeyError, ValueError, IndexError, OverflowError) as e:
        for key in ("rows_out", "tokenizer_sha256", "record_sha256", "parts"):
            entry.pop(key, None)
        entry.update(status="failed", failed_at=where[0], detail=f"{type(e).__name__}: {str(e)[:160]}")
        return entry


def _do_set(set_id: str, a, work: Path, runner, entry: dict, where: list) -> dict:
    adopt = bool(getattr(a, "adopt_records", False))
    problems = record_problems(work, set_id, a.expect_dictionary_sha, a.expect_encoder_sha, a.max_rows, adopt)
    if not problems:
        entry["status"] = "reused"
    else:
        entry["converted_because"] = problems
        started = time.monotonic()
        where[0] = "convert"
        done = (runner or subprocess.run)(convert_command(set_id, a, work), stdin=subprocess.DEVNULL, capture_output=True, text=True)
        entry["convert_s"] = round(time.monotonic() - started, 1)
        if done.returncode:
            tail = ((done.stderr or "") + (done.stdout or "")).strip().splitlines()[-3:]
            entry.update(status="failed", failed_at="convert", exit_code=done.returncode, detail=" | ".join(tail)[:400])
            return entry
        where[0] = "record_check"
        if record_path(work, set_id).is_file():                 # the converter wrote a new record: the note is rewritten for it
            note = {"max_rows": a.max_rows, "record_sha256": ps.sha256_file(record_path(work, set_id))}
            limit_path(work, set_id).write_text(json.dumps(note, sort_keys=True) + "\n", encoding="utf-8")
        problems = record_problems(work, set_id, a.expect_dictionary_sha, a.expect_encoder_sha, a.max_rows, adopt)
        if problems:
            entry.update(status="failed", failed_at="record_check", detail="; ".join(problems)[:400])
            return entry
        entry["status"] = "converted"
    rec = json.loads(record_path(work, set_id).read_text(encoding="utf-8"))
    entry.update(rows_out=rec["rows_out"], tokenizer_sha256=rec["tokenizer_sha256"], record_sha256=ps.sha256_file(record_path(work, set_id)),
                 parts=[{"name": p["name"], "gz_sha256": p["gz_sha256"]} for p in rec["parts"]])
    return entry


def stage_files(work: Path, entries: list[dict]) -> list[Path]:
    """The part files of the sets in ONE canonical order, by (set id, file name), whatever order the sets were named in: which row of an id the cutter keeps depends on the order it reads
    the files, so a cut, its reuse and the reconciliation of its release (`post_validate.input_binding_problem`) all read in this order (Data A's re-review of #2333 at a65c79f2)."""
    return [parts_dir(work, e["set"]) / p["name"] for e in sorted(entries, key=lambda e: e["set"]) for p in sorted(e["parts"], key=lambda p: p["name"])]


def _set_ids_of(final: Path, shard_id) -> set | None:
    """The `set_id` values of a shard's `.docs.parquet`, or None when they cannot be read (the caller reports it)."""
    try:
        import pyarrow.parquet as pq
        return set(pq.read_table(final / f"{shard_id}.docs.parquet", columns=["set_id"]).column("set_id").to_pylist())
    except Exception:  # noqa: BLE001  (an unreadable table is a reason to refuse the reuse, not a crash)
        return None


def attribution_problems(final: Path, have: dict, files: list[Path], file_sets: dict[str, str], pins: dict, *, expected_markers: dict | None = None) -> list[str]:
    """Whether an existing cut IS the cut its INPUT ROWS give (Data A's re-reviews of #2330 at 791ca1a7, b8c63e2c, a726431a and e65923ac): the release's own `inputs` and the conversion
    records can be rewritten together, so the rows themselves are read and the cut that a fresh run would write is worked out (`post_shard_cut.release_binding_problem`, the same
    comparison the release's shard stage makes): the same refusals, the same rows left out with the writer's reasons, every written row in exactly one shard as the same document under
    the split the rows give it, and the codec (vocabulary size, the named markers and the dictionary's own ids) of the records in the release and in every shard manifest. By-set and
    mixed-sets cuts alike; `description_problems` has already shown the release's description is the one this run asks for."""
    try:
        import pyarrow.parquet  # noqa: F401
    except ImportError:
        return ["pyarrow is not available, so the documents of the existing cut cannot be checked against the input rows"]
    wrong = cut.release_binding_problem(have, final, files, pins, file_sets, expected_markers=expected_markers)
    return [wrong] if wrong else []


def release_shape_problem(have) -> str | None:
    """None when `have` (a release manifest read from disk) has the shape every later check of a reused cut relies on: an object whose `shards` and `inputs` are lists, each shard an object
    with a text `shard_id`. What the manifest SAYS is judged by the comparison with the input rows; this only keeps a damaged file from reaching it as an exception."""
    if not isinstance(have, dict):
        return f"a {type(have).__name__}, not an object"
    for key in ("shards", "inputs"):
        if not isinstance(have.get(key), list):
            return f"`{key}` is {'missing' if key not in have else type(have[key]).__name__}, not a list"
    if any(not isinstance(e, dict) for e in have["shards"]) or any(not isinstance(e, dict) for e in have["inputs"]):
        return "a shard or input entry is not an object"
    if any(not isinstance(e.get("shard_id"), str) for e in have["shards"]):
        return "a shard entry has no text shard_id"
    return None


def description_problems(final: Path, have: dict, described: dict, table: dict, by_set: bool, require_table: bool = False, planned_sets=()) -> list[str]:
    """What a cut that already exists would have to say to be the cut this run asks for: the release's own description, set table and set mode, and for
    every shard its release entry and its manifest on disk (Data A's review of #2330: a resumed cut was reused without looking at its description).
    The split of a shard is bound to the REQUESTED one (the set's row of the table, else the cut's `description`), not to what the release entry says; the
    source set is bound everywhere it is written (the release's `sets`, the entry's `set` and `pack_id`, the manifest, and the `set_id` column of the shard);
    `require_table` (--require-set-descriptions) holds on a resume as on a fresh cut: every PLANNED set (`planned_sets`, also one whose records were all left out,
    so it has no shard) must be stated, and a mixed-sets cut is refused, as a fresh cut refuses both."""
    out = []
    if have.get("description") != described:
        out.append("the release's description is not the one given")
    if have.get("one_set_per_shard") != by_set:
        out.append(f"the release was cut with one_set_per_shard={have.get('one_set_per_shard')!r}")
    if have.get("set_descriptions") != table:
        out.append("the release's set descriptions are not the ones given")
    shards = have.get("shards", [])
    entry_sets = sorted({sh.get("set") for sh in shards if isinstance(sh, dict) and sh.get("set") is not None}, key=str)
    if have.get("sets") != entry_sets:
        out.append(f"the release's `sets` {have.get('sets')!r} are not the sets of its shards {entry_sets!r}")
    if require_table:
        if not by_set:
            out.append("--require-set-descriptions: a mixed-sets cut has no source set to describe (a fresh cut with the flag refuses it too)")
        unstated = sorted({x for x in (*entry_sets, *planned_sets) if isinstance(x, str) and x not in table})
        if unstated:
            out.append(f"--require-set-descriptions: the sets {unstated} are not stated by the set descriptions given")
    for sh in shards:
        sid = sh.get("shard_id")
        mpath = final / f"{sid}.json"
        try:
            on_disk = {k: json.loads(mpath.read_text(encoding="utf-8")).get(k, KeyError) for k in ps.DESCRIPTION_KEYS}
        except (OSError, ValueError):
            out.append(f"{sid}: its manifest cannot be read")
            continue
        want = dict(table.get(sh.get("set"), described))
        if by_set:
            want["pack_id"] = sh.get("set")
        if want.get("split") is None:                         # no split requested for this set: the records' own label decided it, and the entry must still say what the manifest says
            want["split"] = sh.get("split")
        if by_set and not (isinstance(sh.get("set"), str) and sh["set"]):
            out.append(f"{sid}: a one-set-per-shard cut whose entry names no source set")
            continue
        if sh.get("split") != want["split"]:
            out.append(f"{sid}: the release entry's split {sh.get('split')!r} is not the {want['split']!r} this run asks for")
        if sh.get("pack_id") != want["pack_id"]:
            out.append(f"{sid}: the release entry's pack_id {sh.get('pack_id')!r} is not {want['pack_id']!r}" + (" (the source set)" if by_set else ""))
        if sh.get("description") != want:
            out.append(f"{sid}: the release entry's description is not what this run states for set {sh.get('set')!r}")
        elif on_disk != want:
            out.append(f"{sid}: the manifest on disk differs from the release entry in " + ", ".join(k for k in ps.DESCRIPTION_KEYS if on_disk[k] != want[k]))
        if by_set:
            in_shard = _set_ids_of(final, sid)
            if in_shard is None:
                out.append(f"{sid}: its .docs.parquet cannot be read, so the source set of its documents is not checked")
            elif in_shard != {sh["set"]}:
                out.append(f"{sid}: the documents are of sets {sorted(map(str, in_shard))}, the release entry says {sh['set']!r}")
    return out


def cut_release(entries: list[dict], a, work: Path) -> dict:
    """Stage 2. Returns the release summary for the manifest. `cut_records` stages the cut in `<final>.tmp` and renames it, so an interrupted cut leaves no half folder."""
    tokenizers = {e["tokenizer_sha256"] for e in entries}
    if len(tokenizers) != 1:
        raise PipelineError(f"the sets' records carry {len(tokenizers)} different tokenizer_sha256 values; every set must use one dictionary")
    tokenizer = tokenizers.pop()
    for e in entries:
        for part in e["parts"]:
            name = part.get("name") if isinstance(part, dict) else None
            if not isinstance(name, str) or not name or name != Path(name).name or name in (".", ".."):
                raise PipelineError(f"set {e['set']}: the conversion record lists a part named {name!r}, which is not a plain file name; the parts are read from the set's own folder only")
    files = stage_files(work, entries)
    file_sets: dict[str, str] = {}
    for e in entries:
        for part in e["parts"]:
            if file_sets.setdefault(part["name"], e["set"]) != e["set"]:
                raise PipelineError(f"the part name {part['name']!r} is used by sets {file_sets[part['name']]} and {e['set']}: a file name must name one set, "
                                    "because each record's set is checked against the set of the file it is in")
    final = work / "shards" / a.name
    pins = {"dictionary_sha256": a.expect_dictionary_sha, "encoder_sha256": a.expect_encoder_sha, "tokenizer_sha256": tokenizer}
    wanted = [{"file": f.name, "sha256": ps.sha256_file(f), "set": file_sets[f.name]} for f in files]      # a cut made before this binding has no `set` here and is not reused
    release_file = final / cut.RELEASE_FILE
    described = ps.shard_description({"split": getattr(a, "split", None)} if getattr(a, "split", None) else None)
    raw_table = cut.load_set_descriptions(getattr(a, "set_descriptions", None))
    table = cut.set_description_table(described, raw_table)
    by_set = not getattr(a, "mixed_sets", False)
    if final.exists():
        try:
            have = json.loads(release_file.read_text(encoding="utf-8"))
            shape = release_shape_problem(have)
            if shape:                                         # a release that is not the shape of one is a refusal that names it (Data A's re-review of #2382 at 8a8ce32d), never an AttributeError
                raise PipelineError(f"{final} holds a release manifest that is not a release ({shape}); move it away or give another --name (nothing was deleted)")
            same = have.get("pins") == pins and have.get("max_tokens") == a.max_tokens and have.get("inputs") == wanted
        except (OSError, ValueError, RecursionError):
            same = False
        if not same:
            raise PipelineError(f"{final} exists and does not hold exactly these inputs under these pins; move it away or give another --name (nothing was deleted)")
        problems = description_problems(final, have, described, table, by_set, require_table=getattr(a, "require_set_descriptions", False),
                                       planned_sets=[e["set"] for e in entries])
        if problems:
            raise PipelineError(f"{final} holds these inputs but not this description ({problems[0]}" + (f", and {len(problems) - 1} more" if len(problems) > 1 else "")
                                + "); move it away or give another --name (nothing was deleted)")
        try:
            markers = (cut._dictionary_marker_ids(a.dictionary_dir, tokenizer_sha256=tokenizer, dictionary_sha256=a.expect_dictionary_sha)
                       if a.dictionary_dir is not None else None)
        except cut.CutError as exc:
            raise PipelineError(f"{final} cannot be checked against the dictionary ({exc}); move it away or give another --name (nothing was deleted)") from None
        wrong = attribution_problems(final, have, files, file_sets, {"dictionary_sha256": a.expect_dictionary_sha, "encoder_sha256": a.expect_encoder_sha},
                                     expected_markers=markers)      # by-set and mixed-sets alike
        if wrong:
            raise PipelineError(f"{final} is not what these inputs give ({wrong[0]}); move it away or give another --name (nothing was deleted)")
        release, reused = have, True
    else:
        if by_set and getattr(a, "require_set_descriptions", False):
            # The cutter sees only the sets of the records it keeps, so a planned set whose records were all left out (invalid_record, bad_set) was not
            # checked here while a rerun refuses it (`description_problems`): the same plan gets the same answer fresh or resumed (Data A's review of #2330).
            unstated = sorted({e["set"] for e in entries if e["set"] not in table})
            if unstated:
                raise PipelineError(f"--require-set-descriptions: set_descriptions does not state the planned sets {unstated}; nothing was cut")
        final.parent.mkdir(parents=True, exist_ok=True)
        release = cut.cut_records(files, final, tokenizer_sha256=tokenizer, dictionary_sha256=a.expect_dictionary_sha,
                                  encoder_sha256=a.expect_encoder_sha, name=a.name, max_tokens=a.max_tokens, dictionary_dir=a.dictionary_dir,
                                  description={"split": a.split} if getattr(a, "split", None) else None, one_set_per_shard=by_set,
                                  set_descriptions=raw_table, require_set_descriptions=getattr(a, "require_set_descriptions", False), file_sets=file_sets)
        reused = False
    expected = sum(e["rows_out"] for e in entries)
    if release["records_in"] != expected:
        raise PipelineError(f"the cut read {release['records_in']} records but the sets' records say {expected} rows_out; the parts do not match their records")
    return {"folder": str(final), "reused": reused, "release_manifest_sha256": ps.sha256_file(final / cut.RELEASE_FILE),
            "records_in": release["records_in"], "documents": release["documents"], "tokens": release["tokens"],
            "trained_tokens": release["trained_tokens"], "left_out_by_reason": release["left_out_by_reason"], "shards": len(release["shards"])}


def run(a) -> int:
    sets = parse_sets(a.sets)
    _hex(a.expect_dictionary_sha, "--expect-dictionary-sha")
    _hex(a.expect_encoder_sha, "--expect-encoder-sha")
    if a.max_tokens < 1:
        raise PipelineError("--max-tokens must be at least 1")
    if not re.match(r"^[A-Za-z0-9][A-Za-z0-9_-]*$", a.name):
        raise PipelineError("--name may hold letters, digits, - and _")
    work = Path(a.work)
    work.mkdir(parents=True, exist_ok=True)
    entries = [do_set(s, a, work) for s in sets]
    manifest = {"pipeline_version": 1, "role": "sft", "sets": entries,
                "pins": {"dictionary_sha256": a.expect_dictionary_sha, "encoder_sha256": a.expect_encoder_sha}, "max_tokens": a.max_tokens, "name": a.name,
                "max_rows": a.max_rows}
    failed = [e for e in entries if e["status"] == "failed"]
    if failed:
        manifest["release"] = None
        manifest["result"] = f"not cut: {len(failed)} set(s) failed: " + ", ".join(e["set"] for e in failed)
    else:
        try:
            manifest["release"] = cut_release(entries, a, work)
            manifest["result"] = "cut"
        except (cut.CutError, PipelineError) as exc:
            manifest["release"], manifest["result"] = None, f"not cut: {exc}"
        except (OSError, RecursionError) as exc:                 # a file the cut reads or writes gives way: the manifest still says so
            manifest["release"], manifest["result"] = None, f"not cut: {type(exc).__name__}: {str(exc)[:160]}"
        except (TypeError, AttributeError, KeyError, ValueError, IndexError) as exc:      # an existing cut whose files are damaged in a way no check named: a refusal, with the manifest written
            manifest["release"], manifest["result"] = None, f"not cut: an existing cut cannot be checked ({type(exc).__name__}: {str(exc)[:160]}); move it away or give another --name (nothing was deleted)"
    tmp = work / (MANIFEST_FILE + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, work / MANIFEST_FILE)
    print(json.dumps({"result": manifest["result"], "sets": {e["set"]: e["status"] for e in entries},
                      "documents": (manifest["release"] or {}).get("documents")}))
    return 0 if manifest["result"] == "cut" else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sets", required=True, help="comma-separated set ids, in the order the shards follow")
    ap.add_argument("--work", required=True, help="the work folder: records/, converted/, shards/ and pipeline.manifest")
    ap.add_argument("--dictionary-dir", required=True)
    ap.add_argument("--encoder", required=True)
    ap.add_argument("--expect-dictionary-sha", required=True)
    ap.add_argument("--expect-encoder-sha", required=True)
    ap.add_argument("--revisions-json", help="the pinned Hub revisions (sft_v1_worklist.py fetch-hf)")
    ap.add_argument("--local-root", help="read a staged copy of the Hub repos instead of the Hub")
    ap.add_argument("--max-rows", type=int, help="stop each set after this many selected rows (a test run of the whole chain)")
    ap.add_argument("--budget-gb", type=float, help="per-set output budget of the converter (its default applies when not given)")
    ap.add_argument("--global-budget-gb", type=float, help="budget over every set under the work folder (its default applies when not given)")
    ap.add_argument("--adopt-records", action="store_true", help="reuse a record that has no pipeline note (made by hand with sft_v1_records.py full) as a full conversion; its row limit is unknown")
    ap.add_argument("--max-tokens", type=int, default=cut.DEFAULT_MAX_TOKENS, help="tokens per shard (default %(default)s)")
    ap.add_argument("--name", default="post", help="shard folder and shard name prefix (default %(default)s)")
    ap.add_argument("--split", choices=ps.SPLITS, help="the split of the cut (a record's own split label must agree); not given: each shard takes its records' label, or null")
    ap.add_argument("--set-descriptions", type=Path, metavar="JSON", help='{"<set>": {"language": ..., "domain": ...}}: the descriptive fields of each set\'s shards '
                    "(post_shard_cut.py --set-descriptions). A cut that already exists is reused only if it holds this description.")
    ap.add_argument("--require-set-descriptions", action="store_true", help="refuse a cut whose sets are not all stated in --set-descriptions (a production cut)")
    ap.add_argument("--mixed-sets", action="store_true", help="let a shard hold several sets (post_shard_cut.py --mixed-sets); not for a published cut")
    return run(ap.parse_args(argv))


if __name__ == "__main__":
    sys.exit(main())
