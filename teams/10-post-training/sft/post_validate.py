"""post_validate.py - one validator per post-training stage (review a91c74fc POST-001/002: any non-empty file used to count as COMPLETE).

Each validator takes the plan's set entry and the artifact's path and returns (status, why, evidence). COMPLETE needs the artifact's CONTENT to say so, for THIS plan:
  preference  the converter's manifest (schema, set id, the plan's revision, a pair count that equals its shards, every shard present with its sha256, the pinned dictionary in its codec);
  rl tasks    a task file: every row has a unique id, and the row count is the plan's `expected`;
  rl graded   the filter manifest: published, zero unresolved, the plan's immutable model id and k, row ids unique, rows == `expected` (a failed run's diagnostic manifest says published=false);
  swe         the environment journal: every expected id's LAST record is approved, none failed or refused;
  shard       the cutter's release.manifest (post_shard_cut.py): the plan's dictionary, tokenizer and vocabulary pins (and encoder pin when given) equal the release's, and every
              shard opens under post_shard.open_shard with the PLAN's pins, never the release's own (so every file hash, header, mask binding and id range is checked); the
              folder holds exactly the listed shards (the trainer reads every manifest of the folder, so one more is refused); the release's `inputs` are exactly the
              published parts of the SFT sets the plan names in `from_sets` (a cut from older records, from some of the parts, or from another file is refused); every listed
              shard present with its manifest sha256, the shard-v1 base fields present, the counts reconciling (documents + left out = records in; the shards' documents and
              tokens add up to the release's), and at least `expected` documents;
and, for all of them, the file is newer than the plan's `frozen_at` (a file from an earlier run is never this run's) and its path is used by no other set.
`evidence` is the sha256 of the artifact (and of what it lists), so the post receipt binds the release to bytes, not to a word.
"""
import hashlib
import json
from pathlib import Path


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def _is_file(path) -> bool:
    """`Path.is_file()` that is False also for a name the file system cannot hold (a 4,096-character name raises OSError ENAMETOOLONG, which `is_file` does not catch):
    a referenced file that cannot exist is a missing file, a finding about that set (Data A's review of #2382)."""
    try:
        return Path(path).is_file()
    except OSError:
        return False


def _fresh(path, plan):
    t = plan.get("frozen_at")
    if not isinstance(t, (int, float)):
        return "the plan has no frozen_at: an artifact cannot be tied to this plan"
    if Path(path).stat().st_mtime < t:
        return "the artifact is older than the plan (a file of an earlier run)"
    return None


def preference(s, path, plan):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INVALID", "not a readable manifest", None
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
    import preference_record as pr   # the converter's own schema constant
    if m.get("schema") != pr.SHARD_SCHEMA or m.get("set") != s["id"]:
        return "INVALID", f"manifest schema/set is {m.get('schema')!r}/{m.get('set')!r}, not {pr.SHARD_SCHEMA}/{s['id']}", None
    if m.get("revision") != s.get("revision"):
        return "INVALID", f"revision {str(m.get('revision'))[:12]} is not the plan's {str(s.get('revision'))[:12]}", None
    if not s.get("dictionary_sha256") or s["dictionary_sha256"] not in json.dumps(m.get("codec", {})):
        return "INVALID", "the codec in the manifest does not name the pinned dictionary", None
    shards = m.get("shards") or []
    if not isinstance(m.get("pairs"), int) or m["pairs"] <= 0 or not shards:
        return "INVALID", "no pairs or no shards", None
    base, total, seen_pairs = Path(path).parent, 0, set()
    for sh in shards:
        f = base / sh.get("name", "")
        if not _is_file(f) or sha256_file(f) != sh.get("sha256"):
            return "CORRUPT", f"shard {sh.get('name')} is missing or does not match its sha256", None
        total += int(sh.get("pairs", 0))
        # review a5f5dc8f: the SHARD CONTENT decides, not its declared count. Every row is decoded and validated by the converter's own schema (chosen and rejected differ, the one stop id, masks,
        # provenance), the pair id is unique across the set, and the decoded count equals the declared count.
        n_rows = 0
        try:
            with open(f, encoding="utf-8") as fh:
                for line in fh:
                    if not line.strip():
                        continue
                    rec = json.loads(line)
                    pr.validate(rec)
                    if rec["pair_id"] in seen_pairs:
                        return "INVALID", f"pair id {rec['pair_id']!r} appears twice in the set", None
                    seen_pairs.add(rec["pair_id"])
                    if len(rec["chosen_actions"]) < 2 or len(rec["rejected_actions"]) < 2:
                        return "INVALID", f"pair {rec['pair_id']!r}: a response has no content before its stop id", None
                    n_rows += 1
        except (ValueError, pr.PreferenceRecordError) as e:
            return "INVALID", f"shard {sh.get('name')} holds an invalid row: {e}", None
        if n_rows != int(sh.get("pairs", 0)):
            return "INVALID", f"shard {sh.get('name')} holds {n_rows} decodable pairs, its entry says {sh.get('pairs')}", None
    if total != m["pairs"]:
        return "INVALID", f"shards hold {total} pairs, the manifest says {m['pairs']}", None
    if s.get("expected") and m["pairs"] < s["expected"]:
        return "INCOMPLETE", f"{m['pairs']} pairs, the plan expects at least {s['expected']}", None
    minimum = s.get("expected_pairs_min")
    if plan.get("mode") == "production" and type(minimum) is int and minimum > 0 and m["pairs"] < minimum:
        return "INCOMPLETE", "below approved pair minimum", None
    if plan.get("mode") == "production" and (type(minimum) is not int or minimum <= 0):
        return "INVALID", "a production preference set needs an approved `expected_pairs_min` in the frozen plan (a placeholder of 1 is not a production threshold)", None
    return "COMPLETE", f"{m['pairs']} pairs in {len(shards)} shards", {"manifest_sha256": sha256_file(path), "pairs": m["pairs"]}


import sys as _sys
_sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "rl-data"))
import task_schema as ts  # noqa: E402  (the ONE task contract, shared with the builders and the filter)

def rl_tasks(s, path, plan):
    ids, contents = set(), {}
    n = 0
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                if not isinstance(r, dict) or not r.get("id"):
                    return "INVALID", f"row {n}: not an object with an id", None
                try:
                    ts.validate_record(r)
                except ts.SchemaError as e:
                    return "INVALID", f"row {n}: {e}", None
                if r["id"] in ids:
                    return "INVALID", f"duplicate task id {r['id']}", None
                ids.add(r["id"])
                ch = ts.content_sha256(r)
                if ch in contents:
                    return "INVALID", f"task {r['id']!r} repeats the content of {contents[ch]!r} (same problem, tests and answer under another id)", None
                contents[ch] = r["id"]
                n += 1
    except (OSError, ValueError) as e:
        return "INVALID", f"unreadable task file: {e}", None
    if n != s.get("expected"):
        return "INCOMPLETE", f"{n} tasks, the plan expects {s.get('expected')}", None
    want = s.get("expected_ids_sha256")
    got = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if want and want != got:
        return "INVALID", "the task id set is not the planned id set (expected_ids_sha256)", None
    root = ts.content_root(contents)
    if plan.get("mode") == "production" and not (want and s.get("expected_content_sha256")):
        return "INVALID", "a production RL task set needs expected_ids_sha256 AND expected_content_sha256 in the frozen plan (the immutable membership and content roots)", None
    if s.get("expected_content_sha256") and s["expected_content_sha256"] != root:
        return "INVALID", "the task content is not the planned content (expected_content_sha256): a task was edited, swapped or substituted", None
    return "COMPLETE", f"{n} tasks", {"sha256": sha256_file(path), "tasks": n, "ids_sha256": got, "content_sha256": root}


def rl_graded(s, path, plan):
    try:
        m = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INVALID", "not a readable filter manifest", None
    if m.get("published") is not True or m.get("unresolved_ids") or m.get("unresolved"):
        return "INCOMPLETE", f"not published or unresolved tasks remain ({len(m.get('unresolved_ids') or [])} listed)", None
    if not s.get("model_id") or s["model_id"] == "unknown" or m.get("model_id") != s["model_id"] or m.get("k") != s.get("k"):
        return "INVALID", f"graded by model {m.get('model_id')!r} k {m.get('k')!r}, the plan needs {s.get('model_id')!r} k {s.get('k')!r} (an unknown model identity cannot be a release)", None
    rows = m.get("rows") or []
    k = s.get("k")
    if not (isinstance(k, int) and not isinstance(k, bool) and k >= 2):
        return "INVALID", "the plan needs an integer k of at least 2 (at k = 1 no task can be kept)", None
    ids = []
    for r in rows:
        if not isinstance(r, dict) or not isinstance(r.get("id"), str) or not r["id"]:
            return "INVALID", f"graded row without a string id: {r!r}"[:200], None
        ids.append(r["id"])
        if r.get("decision") == "unresolved":
            return "INCOMPLETE", f"task {r['id']} is unresolved: it is neither zero nor evidence of difficulty; retry or quarantine it", None
        try:
            want = ts.decide_counts(r.get("scored"), r.get("solved"), k)
        except ts.SchemaError as e:
            return "INVALID", f"graded row {r['id']!r}: {e}", None
        if r.get("decision") != want or r.get("pass_rate") not in (None, round(r["solved"] / k, 3)):
            return "INVALID", f"graded row {r['id']!r}: decision {r.get('decision')!r} / pass_rate {r.get('pass_rate')!r} is not what scored {r['scored']} solved {r['solved']} of k {k} gives ({want})", None
    if len(set(ids)) != len(ids) or m.get("tasks") != len(rows) or len(rows) != s.get("expected"):
        return "INCOMPLETE", f"{len(rows)} graded rows, the plan expects {s.get('expected')} unique", None
    got = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    if s.get("expected_ids_sha256") and s["expected_ids_sha256"] != got:
        return "INVALID", "the graded task id set is not the planned id set (expected_ids_sha256)", None
    return "COMPLETE", f"{len(rows)} graded tasks", {"sha256": sha256_file(path), "model_id": m["model_id"], "tasks": len(rows), "ids_sha256": got, "kept": sum(1 for r in rows if r["decision"] == "keep"),
                                                   "too_hard": sum(1 for r in rows if r["decision"] == "too_hard"), "too_easy": sum(1 for r in rows if r["decision"] == "too_easy")}


def swe(s, path, plan):
    last = {}
    try:
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    r = json.loads(line)
                    if isinstance(r, dict) and r.get("id"):
                        last[r["id"]] = r
    except (OSError, ValueError) as e:
        return "INVALID", f"unreadable journal: {e}", None
    if len(last) != s.get("expected"):
        return "INCOMPLETE", f"{len(last)} environments, the plan expects {s.get('expected')}", None
    bad = sorted(i for i, r in last.items() if r.get("status") != "approved")
    if bad:
        return "INCOMPLETE", f"{len(bad)} environments are not approved (first: {bad[0]} {last[bad[0]].get('status')})", None
    got = hashlib.sha256("\n".join(sorted(last)).encode()).hexdigest()
    want = s.get("expected_ids_sha256")
    if plan.get("mode") == "production" and not want:
        return "INVALID", "a production SWE set needs expected_ids_sha256 in the frozen plan (the immutable membership root)", None
    if want and want != got:
        return "INVALID", "the environment id set is not the planned id set (expected_ids_sha256): approved environments of other ids do not stand in for the planned ones", None
    return "COMPLETE", f"{len(last)} approved environments", {"sha256": sha256_file(path), "environments": len(last), "ids_sha256": got}


def inventory_name_ok(name) -> bool:
    """A name the publication inventory can carry: non-empty text that is one plain file name (no folder part, no backslash) with no control character (the inventory is one name per
    line, so a newline would make two entries of one and a tab or a NUL would break the script's reader). Data A's re-review of #2384."""
    return isinstance(name, str) and name not in ("", ".", "..") and name == Path(name).name and "\\" not in name and all(ord(c) >= 32 and ord(c) != 127 for c in name)


def read_dependencies(s, path):
    """(names, malformed): the relative names (to the artifact's folder) of every file the artifact REFERENCES and a remote reader needs, payloads first, and how many entries of its
    shard list are unusable (not an object, a name or shard_id that is not an inventory name, or one that repeats an earlier entry). One read and one parse of the artifact: the
    names and the count come from the same snapshot, so a manifest that changes between two reads cannot give an inventory that its own validation did not see. A preference
    manifest names its shards; a cut is its release plus the five files of every shard it lists (the release goes last, the caller appends it); every other stage is one file,
    and its artifact (an RL or SWE file may be large) is not opened at all. A manifest that cannot be read lists none (the `files` command refuses such a set, see post_plan.py)."""
    stage = s.get("stage")
    if stage not in ("preference", "shard"):
        return [], 0
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return [], 0
    entries = doc.get("shards") if isinstance(doc, dict) else None
    if not isinstance(entries, list):
        return [], 0
    names, bad = [], 0
    for e in entries:
        if stage == "preference":
            got = [e.get("name")] if isinstance(e, dict) else [None]
        else:
            i = e.get("shard_id") if isinstance(e, dict) else None
            got = [f"{i}.{ext}" for ext in ("bin", "idx.npy", "docs.parquet", "mask", "json")] if inventory_name_ok(i) else [None]
        if all(inventory_name_ok(n) for n in got) and not set(got) & set(names):
            names += got
        else:
            bad += 1
    return names, bad


def dependencies(s, path):
    return read_dependencies(s, path)[0]


def malformed_dependencies(s, path) -> int:
    return read_dependencies(s, path)[1]


def attribution_problem(s, rel, shards, folder, production, ps):
    """Source-set and split attribution of a cut (Data A's decisions on #2101, #2328 and #2330, and the re-review of #2333 at 1425fa12): one source set and one split per
    production shard, the set is the shard's pack_id, and the release, the entry, the manifest and the documents say the same. What the cutter writes is not trusted:
    each shard's manifest and `set_id` column are read here. A folder is one split (the trainer reads a folder as one role, train or eval, and refuses a shard of the
    other split), and in production it is the split the plan states for the cut. A rehearsal accepts a mixed-sets cut, an unstated split and a source set that is not one
    of the plan's (the cut is tied to the plan's SFT sets by the hashes of its inputs, whatever the records call their set); a production reconcile accepts none of these,
    needs the release to state every planned source set in `set_descriptions` as an object of the nine fields (a null or missing row is not a description; a null
    VALUE passes the key-presence checks of the lab but does not make a shard ready, see the spec), and needs each shard's entry and manifest to say what that row says."""
    import pyarrow.parquet as pq
    plan_sets = set(s.get("from_sets") or [])
    by_set = rel.get("one_set_per_shard")
    if production and by_set is not True:
        return "a production cut is one source set and one split per shard: the release was cut with --mixed-sets (one_set_per_shard is not true)"
    if production and s.get("split") not in ("train", "validation"):
        return f"a production cut is bound to the split the plan states for it (train or validation); the plan states {s.get('split')!r}"
    table = rel.get("set_descriptions") if isinstance(rel.get("set_descriptions"), dict) else {}
    cut_sets, splits = set(), set()
    for entry in shards:
        sid = entry["shard_id"]
        m = json.loads((folder / f"{sid}.json").read_text(encoding="utf-8"))
        try:
            in_docs = set(pq.read_table(folder / f"{sid}.docs.parquet", columns=["set_id"]).column("set_id").to_pylist())
        except (OSError, ValueError, KeyError, TypeError) as e:          # TypeError: a list-valued set_id cannot be put in a set
            return f"{sid}: .docs.parquet has no readable set_id column: {e}"
        if by_set is True:
            if len(in_docs) != 1 or None in in_docs:
                return f"{sid}: a one-set-per-shard cut whose documents are of sets {sorted(map(str, in_docs))}"
            only = next(iter(in_docs))
            if entry.get("set") != only:
                return f"{sid}: the release entry says set {entry.get('set')!r}, the documents are of set {only!r}"
            if m.get("pack_id") != only or entry.get("pack_id") != only:
                return f"{sid}: the shard's pack_id (manifest {m.get('pack_id')!r}, release {entry.get('pack_id')!r}) is not its source set {only!r}"
            if production and only not in plan_sets:
                return f"{sid}: its source set {only!r} is not one of the SFT sets the plan cuts from ({sorted(plan_sets)})"
            cut_sets.add(only)
        if entry.get("split") != m.get("split"):
            return f"{sid}: the release entry's split {entry.get('split')!r} is not the manifest's {m.get('split')!r}"
        if production and m.get("split") not in ("train", "validation"):
            return f"{sid}: a production shard states its split (train or validation), the manifest says {m.get('split')!r}"
        if m.get("split") is not None:                  # a shard that states no split passes the trainer's read (unless it asks for the label); a production cut is refused above
            splits.add(m["split"])
        if production and by_set is True:
            row = table.get(only)
            if row is None:
                return f"a production release states the descriptive fields of every planned source set (set_descriptions); not stated: {[only]}"
            if not isinstance(row, dict) or not set(ps.DESCRIPTION_KEYS) <= set(row):
                return f"{sid}: the release's set_descriptions row for its source set {only!r} is not an object with the nine descriptive fields (it is {row!r})"
            want = dict(row, pack_id=only)
            if want.get("split") is None:
                want["split"] = m.get("split")
            if {k: m.get(k, KeyError) for k in ps.DESCRIPTION_KEYS} != {k: want[k] for k in ps.DESCRIPTION_KEYS}:
                diff = [k for k in ps.DESCRIPTION_KEYS if m.get(k, KeyError) != want[k]]
                return f"{sid}: the manifest differs from the release's description of set {only!r} in {', '.join(diff)}"
            if entry.get("description") != {k: want[k] for k in ps.DESCRIPTION_KEYS}:
                return f"{sid}: the release entry's description is not the release's description of set {only!r}"
    if len(splits) > 1:
        return (f"the folder holds shards of more than one split ({sorted(splits)}): the trainer reads a folder as one role, train or eval, and refuses a shard of "
                "the other split; cut each split into its own folder")
    if production and splits and splits != {s.get("split")}:
        return f"the cut's shards are split {sorted(splits)}, the plan states {s.get('split')!r} for it"
    if by_set is True and rel.get("sets") != sorted(cut_sets):
        return f"the release's sets {rel.get('sets')!r} are not the sets of its shards {sorted(cut_sets)!r}"
    if production and by_set is True:
        unstated = sorted((plan_sets | cut_sets) - set(table))
        if unstated:
            return f"a production release states the descriptive fields of every planned source set (set_descriptions); not stated: {unstated}"
        for planned in sorted(plan_sets | cut_sets):          # every planned set, whether or not it contributed a shard (one whose records were all left out has no shard to check the row against)
            row = table[planned]
            if not isinstance(row, dict) or not set(ps.DESCRIPTION_KEYS) <= set(row):
                return f"the release's set_descriptions row for the planned source set {planned!r} is not an object with the nine descriptive fields (it is {row!r})"
    return None


def input_binding_problem(rel, published, shards, folder, pins, expected_markers=None):
    """Whether the release is what its published inputs give (Data A's re-reviews of #2333 at a5a431a8 and a65c79f2, and of #2330). `published` maps the sha256 of every published part
    of the plan's SFT sets to {"file", "set", "path"} (post_plan.shard_inputs); `pins` is the release's dictionary and encoder (equal to the plan's, checked by the caller).
    1. The release's `inputs` are those parts, each once (no duplicate declaration), by file name, hash and source set, in the ONE canonical order of the cutter, by (set id, file name).
    2. The release IS the cut those rows give, in both directions (`post_shard_cut.release_binding_problem`, the comparison a resumed cut also gets): the rows are read with the
       cutter's own reading (its refusals, the rows it leaves out and the writer's reasons, the first row of an id wins); the release's `left_out`, `records_in` and `documents` are what the
       rows give; every row that is written is in exactly one shard, as the same document (set, `content_sha256`, ids and mask bits) and under the split the rows give it (the record's own
       label, else the described split of its set); and the vocabulary size, EOS id and the NAMED ids of the nine markers are the records' in the release and in every shard manifest, and
       the dictionary's own (`expected_markers`, from the pinned dictionary folder).
    So a relabelling, a reordering of the input declarations, a row replaced by another, or metadata rewritten consistently with it, is refused whatever hashes were rewritten with it."""
    import post_shard_cut as cut
    inputs = rel.get("inputs") or []
    hashes = [i.get("sha256") for i in inputs]
    if len(set(hashes)) != len(hashes):
        return "the release declares the same input more than once"
    for i in inputs:
        pub = published.get(i.get("sha256"))
        if pub is None:
            continue                                          # the caller has refused an input that is not published
        if i.get("file") != pub["file"]:
            return f"the release's input {i.get('file')!r} is published as {pub['file']!r}"
        if i.get("set") != pub["set"]:
            return f"the release's input {pub['file']!r} says set {i.get('set')!r}; it is a published part of set {pub['set']!r}"
    canonical = sorted(published.values(), key=lambda pub: (pub["set"], pub["file"]))
    if [(i.get("set"), i.get("file")) for i in inputs] != [(pub["set"], pub["file"]) for pub in canonical]:
        return "the release's inputs are not in the canonical order (set id, then file name) the cutter reads them in, which decides which row of a shared id is kept"
    try:
        files = [pub["path"] for pub in canonical]
        return cut.release_binding_problem(rel, folder, files, pins, {Path(pub["path"]).name: pub["set"] for pub in canonical}, expected_markers=expected_markers)
    except (OSError, EOFError, UnicodeDecodeError, KeyError, TypeError, AttributeError, ValueError) as e:
        return f"a published part cannot be read to check the shards against it: {type(e).__name__}"


def cut_documents(path) -> tuple[set, set]:
    """(document ids, source content hashes) of a cut that verified, read from the `.docs.parquet` of the shards its release lists. Only the two columns are read."""
    import pyarrow.parquet as pq
    folder = Path(path).parent
    rel = json.loads(Path(path).read_text(encoding="utf-8"))
    ids, hashes = set(), set()
    for entry in rel["shards"]:
        table = pq.read_table(folder / f"{entry['shard_id']}.docs.parquet", columns=["record_id", "content_sha256"])
        ids.update(table.column("record_id").to_pylist())
        hashes.update(h for h in table.column("content_sha256").to_pylist() if h)
    return ids, hashes


# the writer's own reasons for leaving a document out (post_shard.check_document and write_shard), and the cutter's for a row it never gave the writer
WRITER_REASONS = ("bad_record", "id_out_of_range", "disallowed_special_id", "eos_inside", "zero_targets", "prompt_has_targets", "too_long_for_a_shard", "does_not_fit", "duplicate_id")
CUT_REASONS = WRITER_REASONS + ("invalid_record", "bad_set")


def _count(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _same_count(have, want) -> bool:
    """`have` is a count (a whole number, not a boolean, not negative: `3.0` and `True` are not) and equals `want`. ONE rule for every count compared at the release, entry and manifest level
    (Data A's and Team 10's re-review of #2381 at 86a2b574: a float `trained_tokens` passed because `3.0 == 3`)."""
    return _count(have) and _count(want) and have == want


def shard_count_problem(sid, m, entry, table):
    """The counts of one shard at every level it is written: the manifest's `trained_tokens` is the mask bits of its documents (which `.docs.parquet`'s `n_trained` was already
    checked against, one by one), the release's entry for the shard says the same, and `records_in` is the documents written plus the documents the manifest leaves out, each of
    which is `{id, index, reason}` with one of the writer's reasons (Data A's re-review of #2381). None when they agree."""
    if not _same_count(m.get("trained_tokens"), sum(table["n_trained"])):
        return f"{sid}: the manifest says {m.get('trained_tokens')!r} trained tokens, the documents hold {sum(table['n_trained'])}"
    if not _same_count(entry.get("trained_tokens"), m["trained_tokens"]):
        return f"{sid}: the release says {entry.get('trained_tokens')!r} trained tokens, the shard has {m['trained_tokens']}"
    left = m.get("left_out")
    if not isinstance(left, list) or any(not isinstance(e, dict) or "id" not in e or not (e["id"] is None or isinstance(e["id"], str)) or not _count(e.get("index"))
                                         or e.get("reason") not in WRITER_REASONS for e in left):
        return f"{sid}: the manifest's left_out is not a list of {{id, index, reason}} entries with the writer's reasons"
    if not _same_count(m.get("records_in"), m["documents"] + len(left)):
        return f"{sid}: the manifest says {m.get('records_in')!r} records in, but {m['documents']} documents and {len(left)} left out make {m['documents'] + len(left)}"
    return None


def left_out_problem(rel, shard_left, doc_ids):
    """The release's `left_out` and `left_out_by_reason`: each entry is `{id, reason}` (id text or null) with a reason the cutter gives, the totals by reason are the entries
    counted, the entries of a listed shard are the ones its manifest lists (a left-out document that `does_not_fit` is carried to the next shard, so it is in none), and no
    document that was written is also refused by the writer. None when they agree."""
    entries = rel["left_out"]
    if not isinstance(entries, list) or any(not isinstance(e, dict) or "id" not in e or not (e["id"] is None or isinstance(e["id"], str)) or e.get("reason") not in CUT_REASONS
                                            or ("shard" in e and not isinstance(e["shard"], str)) for e in entries):
        return "the release's left_out is not a list of {id, reason} entries (both present, an id that is text or null, a shard that is text when given) with the cutter's reasons"
    unknown = sorted({e["shard"] for e in entries if "shard" in e} - {sid for sid, _ in shard_left})
    if unknown:
        return f"the release's left_out names a shard the release does not have: {unknown[0]!r}"
    counted: dict = {}
    for e in entries:
        counted[e["reason"]] = counted.get(e["reason"], 0) + 1
    by_reason = rel.get("left_out_by_reason")
    if not isinstance(by_reason, dict) or set(by_reason) != set(counted) or any(not _same_count(by_reason[k], v) for k, v in counted.items()):
        return (f"the release's left_out_by_reason is {by_reason!r}, its left_out entries count {dict(sorted(counted.items()))} "
                "(each count a whole number: `True` and `1.0` are not counts, though they equal 1)")
    for sid, listed in shard_left:
        have = sorted((json.dumps(e["id"]), e["reason"]) for e in entries if e.get("shard") == sid)
        want = sorted((json.dumps(e["id"]), e["reason"]) for e in listed if e["reason"] != "does_not_fit")
        if have != want:
            return f"{sid}: the release's left_out entries for the shard are not the ones its manifest lists"
    refused = {e["id"] for e in entries if e["reason"] in WRITER_REASONS and e["reason"] != "duplicate_id" and e["id"] is not None}      # the writer's refusal takes the id; an invalid row or a bad set does not
    if refused & doc_ids:
        return f"documents are both written and left out: {sorted(refused & doc_ids)[:3]}"
    other = {e["id"] for e in entries if e["reason"] != "duplicate_id"}
    if any(e["reason"] == "duplicate_id" and e["id"] not in doc_ids and e["id"] not in other for e in entries):
        return "the release lists a duplicate of an id that is neither a document nor left out"
    return None



def shard_release(s, path, plan, sft_inputs=None, bind_inputs=True):
    """The `shard` stage: a cut of trainer shards is COMPLETE only when the release and every shard it lists verify (see the module docstring).
    `sft_inputs` is the set of sha256 of every published part of the plan's SFT sets the cut is made from; the release's `inputs` must be exactly those files.
    Without it the check refuses: a cut that is not tied to the selected SFT artifacts is not complete. `bind_inputs=False` (reconcile --only --alone) skips only that
    comparison, for re-opening one published cut when the SFT sets are not at hand; the release must still record well-formed inputs, and the run's receipt always binds."""
    try:
        rel = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return "INVALID", "not a readable release manifest", None
    if not isinstance(rel, dict) or rel.get("release_version") != 1:
        return "INVALID", f"release_version is {rel.get('release_version') if isinstance(rel, dict) else None!r}, not 1", None
    want_role = s.get("role", "sft")
    if want_role != "sft":
        return "INVALID", f"the plan's role {want_role!r}: this stage cuts the shards of the SFT trainer, which trains the `sft` role only", None
    if rel.get("role") != want_role:
        return "INVALID", f"the release's role is {rel.get('role')!r}, not {want_role!r}: the SFT trainer cannot consume this cut", None
    if plan.get("mode") == "production" and s.get("encoder_sha256") is None:
        return "INVALID", "a production reconcile needs the plan to state encoder_sha256 for the cut: without it the shards' encoder is not compared with the trainer's", None
    pins = rel.get("pins") if rel.get("pins") is not None else {}
    if not isinstance(pins, dict):
        return "INVALID", f"the release's pins are a {type(pins).__name__}, not an object", None
    if pins.get("dictionary_sha256") != s.get("dictionary_sha256"):
        return "INVALID", "the release's dictionary_sha256 is not the plan's", None
    if s.get("encoder_sha256") is not None and pins.get("encoder_sha256") != s["encoder_sha256"]:
        return "INVALID", "the release's encoder_sha256 is not the plan's", None
    if pins.get("tokenizer_sha256") != s.get("tokenizer_sha256"):
        return "INVALID", "the release's tokenizer_sha256 is not the plan's", None
    if rel.get("vocab_size") != s.get("vocab_size") or isinstance(rel.get("vocab_size"), bool):
        return "INVALID", f"the release's vocab_size {rel.get('vocab_size')!r} is not the plan's {s.get('vocab_size')!r}", None
    if bind_inputs and sft_inputs is None:
        return "INVALID", "the cut is not tied to SFT sets: no input hashes were given to bind the release's inputs to", None
    if bind_inputs and plan.get("mode") == "production" and not isinstance(sft_inputs, dict):
        return "INVALID", ("a production check of a cut is given the published parts by file, hash and set (`post_plan.shard_inputs`) and the dictionary folder, so that every document is bound to its input "
                           "row; the hash-only form is for a rehearsal"), None
    inputs = rel.get("inputs")
    if not isinstance(inputs, list) or not inputs or not all(isinstance(i, dict) and isinstance(i.get("sha256"), str) for i in inputs):
        return "INVALID", "the release records no inputs with a sha256", None
    got = {i["sha256"] for i in inputs}
    published = set(sft_inputs) if sft_inputs is not None else set()      # a set of hashes, or (from post_plan.shard_inputs) a dict of hash -> {file, set, path}
    if bind_inputs and got - published:
        return "INVALID", f"the release was cut from file(s) that are not a published part of the plan's SFT sets: {sorted(i['file'] for i in inputs if i['sha256'] in got - published and 'file' in i)}", None
    if bind_inputs and published - got:
        return "INVALID", f"{len(published - got)} published part(s) of the plan's SFT sets are not among the release's inputs (a cut from older records or from some of the sets)", None
    shards = rel.get("shards")
    if not isinstance(shards, list) or not shards:
        return "INVALID", "the release lists no shard", None
    if not isinstance(rel.get("left_out"), list):           # the cutter always writes it (empty when nothing is left out): a missing or null one hides the records that were
        return "INVALID", f"the release's left_out is {rel.get('left_out', 'missing')!r}, not a list", None
    import sys
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import post_shard as ps                         # numpy and pyarrow are needed only by this stage
    folder, docs, tokens, trained, seen, digests, shard_left = Path(path).parent, 0, 0, 0, set(), [], []
    for entry in shards:
        sid = entry.get("shard_id") if isinstance(entry, dict) else None
        if not isinstance(sid, str) or sid in seen:
            return "INVALID", f"a shard entry without a unique shard_id ({sid!r})", None
        seen.add(sid)
    try:
        on_disk = set(ps.list_shards(folder))        # the trainer reads every manifest of the folder (sft_g5 -> list_shards), not only the listed ones
    except (ps.ShardError, OSError) as e:
        return "CORRUPT", f"the shard folder cannot be listed: {e}", None
    if on_disk - seen:
        return "INVALID", f"the folder holds shard(s) the release does not list, which the trainer would read: {sorted(on_disk - seen)}", None
    import post_shard_docs as docs_check             # the document-level conditions of the SFT trainer (sft_g5 reads rows with the same function)
    import pyarrow.parquet as pq
    seen_ids: set = set()
    for entry in shards:
        sid = entry["shard_id"]
        mpath = folder / f"{sid}.json"
        if not _is_file(mpath) or sha256_file(mpath) != entry.get("manifest_sha256"):
            return "CORRUPT", f"{sid}: the manifest is missing or does not match the release's manifest_sha256", None
        try:
            shard = ps.open_shard(folder, sid, expect_tokenizer_sha256=s["tokenizer_sha256"], expect_dictionary_sha256=s["dictionary_sha256"],
                                  expect_vocab_size=s["vocab_size"])
        except (ps.ShardError, OSError, ValueError, KeyError) as e:
            return "CORRUPT", f"{sid}: {e}", None
        m = shard.manifest
        if m.get("schema_version") != ps.BASE_SCHEMA:
            return "INVALID", f"{sid}: the manifest has no shard-v1 base fields (schema_version {m.get('schema_version')!r})", None
        try:
            table = pq.read_table(folder / f"{sid}.docs.parquet").to_pydict()
        except (OSError, ValueError, KeyError) as e:
            return "CORRUPT", f"{sid}: .docs.parquet cannot be read: {e}", None
        why = docs_check.shard_problem(shard, table, sid, seen_ids)
        if why:
            return "INVALID", f"{why}: the SFT trainer would refuse this cut", None
        if m.get("role") != want_role:
            return "INVALID", f"{sid}: role {m.get('role')!r} is not {want_role!r}: the SFT trainer cannot consume this shard", None
        if m.get("role") != rel.get("role"):
            return "INVALID", f"{sid}: role {m.get('role')!r} is not the release's {rel.get('role')!r}", None
        if s.get("encoder_sha256") is not None and m.get("encoder_sha256") != s["encoder_sha256"]:
            return "INVALID", f"{sid}: the shard's encoder_sha256 is not the plan's", None
        if not (_same_count(entry.get("documents"), m["documents"]) and _same_count(entry.get("token_count"), m["token_count"])):
            return "INVALID", f"{sid}: the release says {entry.get('documents')} documents and {entry.get('token_count')} tokens, the shard has {m['documents']} and {m['token_count']}", None
        bad = shard_count_problem(sid, m, entry, table)
        if bad:
            return "INVALID", bad, None
        docs, tokens, trained = docs + m["documents"], tokens + m["token_count"], trained + m["trained_tokens"]
        digests.append(entry["manifest_sha256"])
        shard_left.append((sid, m["left_out"]))
    bad = attribution_problem(s, rel, shards, folder, plan.get("mode") == "production", ps)
    if bad:
        return "INVALID", bad, None
    if isinstance(sft_inputs, dict) and plan.get("mode") == "production":          # the inputs are the published parts by name, hash and set, and every document is of its input row's set
        ddir = plan.get("dictionary_dir")
        if ddir is None:
            return "INVALID", "a production reconcile of a shard set needs the pinned dictionary folder (--dictionary-dir): the marker ids of the cut cannot be checked without it", None
        try:
            import post_shard_cut as cut_
            markers = cut_._dictionary_marker_ids(ddir, tokenizer_sha256=s.get("tokenizer_sha256"), dictionary_sha256=s.get("dictionary_sha256"),
                                                 require_verified=True)
        except cut_.CutError as e:
            return "INVALID", f"the pinned dictionary's marker ids cannot be read: {e}", None
        wrong = input_binding_problem(rel, sft_inputs, shards, folder, {"dictionary_sha256": pins.get("dictionary_sha256"), "encoder_sha256": pins.get("encoder_sha256"),
                                                                          "tokenizer_sha256": pins.get("tokenizer_sha256")}, markers)
        if wrong:
            return "INVALID", wrong, None
    if not (_same_count(rel.get("documents"), docs) and _same_count(rel.get("tokens"), tokens)):
        return "INVALID", f"the shards hold {docs} documents and {tokens} tokens, the release says {rel.get('documents')} and {rel.get('tokens')}", None
    if not _same_count(rel.get("trained_tokens"), trained):
        return "INVALID", f"the shards hold {trained} trained tokens, the release says {rel.get('trained_tokens')!r}", None
    bad = left_out_problem(rel, shard_left, seen_ids)
    if bad:
        return "INVALID", bad, None
    if not _same_count(rel.get("records_in"), docs + len(rel.get("left_out") or [])):
        return "INVALID", f"{docs} documents and {len(rel.get('left_out') or [])} left out do not make the {rel.get('records_in')} records in", None
    if docs < s["expected"]:
        return "INCOMPLETE", f"{docs} documents, the plan expects at least {s['expected']}", None
    return "COMPLETE", f"{docs} documents, {tokens} tokens in {len(shards)} shards", {
        "release_sha256": sha256_file(path), "documents": docs, "tokens": tokens, "shards": len(shards),
        "shard_manifests_sha256": hashlib.sha256("\n".join(digests).encode()).hexdigest()}


VALIDATORS = {"preference": preference, "rl": None, "swe": swe, "shard": shard_release}


MALFORMED = (TypeError, AttributeError, KeyError, ValueError, IndexError, OverflowError, RecursionError)     # what a wrong type, a missing key or a pathological file raises


def validate(s, path, plan, sft_inputs=None, bind_inputs=True):
    """(status, why, evidence) of one non-SFT set. `sft_inputs` is, for a shard set, the sha256 of every published part of the SFT sets it is cut from. Everything it does with the
    artifact, the existence, size and age checks included, is inside the handler: a path the file system cannot answer for (a name too long, no permission, a file that vanishes
    between two calls) is a verdict about this set and never stops the reconcile of the others (Data A's re-review of #2382)."""
    try:
        f = Path(path)
        try:
            if not f.is_file() or f.stat().st_size == 0:
                return "MISSING", f"{s['output']} is not there", None
            old = _fresh(f, plan)
        except FileNotFoundError:    # it was there a moment ago: the same verdict as a file that is not there (a file the artifact NAMES that is missing is not this: it is INVALID below)
            return "MISSING", f"{s['output']} is not there", None
        if old:
            return "STALE", old, None
        if s["stage"] == "rl":
            return (rl_graded if s.get("artifact") == "graded" else rl_tasks)(s, f, plan)
        if s["stage"] == "shard":
            return shard_release(s, f, plan, sft_inputs, bind_inputs)
        return VALIDATORS[s["stage"]](s, f, plan)
    except MALFORMED as e:       # the artifact is another program's file: a value of the wrong type is a finding about the file, and must not stop the reconcile of every other set
        return "INVALID", f"the {s['stage']} artifact is not what its validator reads ({type(e).__name__}: {str(e)[:120]})", None
    except OSError as e:         # a file the artifact names cannot be read (permission, a name too long, a vanished file): a finding about this set, not a stop for the others
        return "INVALID", f"the {s['stage']} artifact or a file it names cannot be read ({type(e).__name__}: {str(e)[:120]})", None
