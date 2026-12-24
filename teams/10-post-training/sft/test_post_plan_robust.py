"""`post_plan.py` gives an exit code and a reason for any plan file, never a traceback (G10; the validators were held to this on #2382, the shard stage on #2381).

The frozen plan is a JSON file a person edits (`production_ready`, the sets, their pins and limits). Every command of the run reads it first: `check` before any work, `limits`
for each budget, `files` to know what to publish, `reconcile` at the end and for the receipt. A damaged plan (a hand edit, a merge, a truncated write) must stop a command
with a refusal that names the problem. A traceback names a line of Python, leaves the run script with an exit code it does not read, and in `reconcile` leaves no receipt.

The test writes one valid plan (an SFT set, a SWE set, an RL tasks set, a shard set) with its artifacts, damages one thing at a time (every key at every depth to eleven
wrong values and a deletion; the whole file to a list, a string, a number, null, an empty object, empty, NULs and not JSON) and runs every command on each damaged plan.
The property: the command returns an exit code or exits with a message (SystemExit, the refusals of the run script), and nothing else is raised.

    python -m pytest sft/test_post_plan_robust.py -q"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "rl-data"))
sys.path.insert(0, str(HERE.parent / "adapters"))
import post_plan as pp  # noqa: E402
from test_post_plan import LIM, SET, published, write as write_plan  # noqa: E402
from test_post_validate_robust import WHOLE, mutations  # noqa: E402

PINS = {"dictionary_sha256": "d" * 64, "tokenizer_sha256": "ab" * 32}
SETS = [
    {"id": SET, "stage": "sft"},
    {"id": "swe-1", "stage": "swe", "expected": 2, "output": "j.jsonl"},
    {"id": "rl-x", "stage": "rl", "artifact": "tasks", "expected": 3, "output": "t.jsonl"},
    {"id": "shards-1", "stage": "shard", "expected": 2, "output": "cut/release.manifest", "dictionary_sha256": PINS["dictionary_sha256"], "tokenizer_sha256": PINS["tokenizer_sha256"],
     "vocab_size": 1000, "from_sets": [SET], "split": "train", "encoder_sha256": "e" * 64},
]
RAW = (b"", b"\x00" * 16, b"\xff\xfe{", b"{not json", b"[" * 5000)


class Plan:
    """A valid plan file, its pin file and its artifacts under `out`; `damage()` writes a damaged plan, `run()` runs every command on it."""

    def __init__(self, tmp_path):
        self.out = tmp_path / "out"
        self.out.mkdir()
        published(self.out, SET)
        (self.out / "j.jsonl").write_text('{"id": "a", "status": "approved"}\n{"id": "b", "status": "approved"}\n')
        (self.out / "t.jsonl").write_text("".join(json.dumps({"id": f"t{i}", "kind": "math", "problem": f"p{i}", "answer": str(i)}) + "\n" for i in range(3)))
        (self.out / "cut").mkdir()
        (self.out / "cut" / "release.manifest").write_text(json.dumps({"release_version": 1, "shards": [{"shard_id": "post-000000"}]}))
        self.path, self.rev = write_plan(tmp_path, SETS)
        self.doc = json.loads(self.path.read_text(encoding="utf-8"))
        self.tmp = tmp_path
        self.pub = tmp_path / "PUBLISHED.tsv"
        self.pub.write_text(f"{SET}\ts3://b/sft/{SET}\t1\nswe-1\ts3://b/swe/swe-1\t1\nshards-1\ts3://b/shard/x\t1\tzz\n")

    def damage(self, doc):
        self.path.write_text(doc if isinstance(doc, str) else json.dumps(doc), encoding="utf-8")

    def damage_bytes(self, raw):
        self.path.write_bytes(raw)

    def commands(self):
        p, o = str(self.path), str(self.out)
        yield "check", ["check", "--plan", p, "--revisions", str(self.rev)]
        yield "check production", ["check", "--plan", p, "--revisions", str(self.rev), "--mode", "production"]
        for key in pp.LIMITS:
            yield f"limits {key}", ["limits", "--plan", p, "--key", key]
        yield "files swe", ["files", "--plan", p, "--rl-dir", o, "--set", "swe-1"]
        yield "files shard", ["files", "--plan", p, "--rl-dir", o, "--set", "shards-1"]
        yield "reconcile", ["reconcile", "--plan", p, "--out-dir", o]
        yield "reconcile only", ["reconcile", "--plan", p, "--out-dir", o, "--only", "swe-1"]
        yield "reconcile production receipt", ["reconcile", "--plan", p, "--out-dir", o, "--mode", "production", "--receipt", str(self.tmp / "rc.json"), "--publication", str(self.pub),
                                               "--out", str(self.tmp / "res.json")]

    def run(self, seen, label):
        for name, argv in self.commands():
            try:
                code = pp.main(argv)
            except SystemExit as exc:                                         # a refusal with a message (or an exit code): the run script reads it
                code = exc.code if isinstance(exc.code, int) else 2
            except BaseException as exc:
                seen.problems.append(f"{label} / {name}: {type(exc).__name__}: {str(exc)[:110]}")
                continue
            seen.n += 1
            seen.refused += 1 if code else 0


class Seen:
    def __init__(self):
        self.n, self.refused, self.problems = 0, 0, []

    def done(self, floor, refused_share=0.2):
        distinct = sorted({p.split(": ", 1)[1][:60] if ": " in p else p for p in self.problems})
        assert not self.problems, f"{len(self.problems)} of {self.n} commands raised ({len(distinct)} kinds): " + " | ".join(self.problems[:14])
        assert self.n >= floor and self.refused >= self.n * refused_share, f"{self.n} commands, {self.refused} refused: the harness is not exercising the commands"


@pytest.fixture
def plan(tmp_path):
    return Plan(tmp_path)


def test_the_undamaged_plan_passes_every_command(plan, capsys):
    for name, argv in plan.commands():
        try:
            code = pp.main(argv)
        except SystemExit as exc:
            code = exc.code
        capsys.readouterr()
        assert code in (0, 1, None) or isinstance(code, str), (name, code)                 # reconcile may say 1 (an artifact that is not complete here); it must not crash
    assert pp.main(["check", "--plan", str(plan.path), "--revisions", str(plan.rev)]) == 0


def test_a_plan_with_any_key_damaged_gets_an_exit_code_from_every_command(plan, capsys):
    seen = Seen()
    for label, doc in mutations(plan.doc, depth=3, max_index=4):
        plan.damage(doc)
        plan.run(seen, label)
    capsys.readouterr()
    seen.done(2000)


@pytest.mark.parametrize("label, doc", WHOLE)
def test_a_plan_that_is_not_an_object_gets_an_exit_code_from_every_command(plan, capsys, label, doc):
    seen = Seen()
    plan.damage(doc)
    plan.run(seen, f"plan as {label}")
    capsys.readouterr()
    seen.done(10, refused_share=0.5)


@pytest.mark.parametrize("raw", RAW)
def test_a_plan_file_that_is_not_text_gets_an_exit_code_from_every_command(plan, capsys, raw):
    seen = Seen()
    plan.damage_bytes(raw)
    plan.run(seen, f"plan bytes {raw[:6]!r}")
    capsys.readouterr()
    seen.done(10, refused_share=0.5)


def test_a_missing_plan_and_a_missing_pin_file_get_an_exit_code(plan, capsys):
    seen = Seen()
    plan.path.unlink()
    plan.run(seen, "no plan file")
    plan.damage(plan.doc)
    plan.rev.unlink()
    plan.run(seen, "no pin file")
    capsys.readouterr()
    seen.done(10, refused_share=0.2)


@pytest.mark.parametrize("what", ["preference", "shard"])
def test_files_gives_an_exit_code_for_any_artifact_it_lists_from(tmp_path, capsys, what):
    """`files` reads the artifact itself (a preference manifest names its shards, a shard release its shard ids) to say what to publish."""
    seen = Seen()
    sets = [{"id": SET, "stage": "sft"}, {"id": "pref-1", "stage": "preference", "expected": 1, "output": "m.json", "revision": "a" * 40, "dictionary_sha256": "d" * 64},
            SETS[3]]
    p, rev = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    (out / "cut").mkdir(parents=True)
    docs = {"preference": ("pref-1", out / "m.json", {"shards": [{"name": "s0.jsonl"}, {"name": "s1.jsonl"}]}),
            "shard": ("shards-1", out / "cut" / "release.manifest", {"release_version": 1, "shards": [{"shard_id": "post-000000"}, {"shard_id": "post-000001"}]})}
    set_id, path, doc = docs[what]
    for label, damaged in [*mutations(doc, depth=3, max_index=2), *WHOLE]:
        path.write_text(damaged if isinstance(damaged, str) else json.dumps(damaged), encoding="utf-8")
        try:
            pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id])
        except SystemExit:
            pass
        except BaseException as exc:
            seen.problems.append(f"{what} artifact {label}: {type(exc).__name__}: {str(exc)[:110]}")
        seen.n += 1
    path.write_bytes(b"\xff\x00{")
    try:
        pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id])
    except SystemExit:
        pass
    except BaseException as exc:
        seen.problems.append(f"{what} artifact not text: {type(exc).__name__}: {str(exc)[:110]}")
    capsys.readouterr()
    seen.done(10, refused_share=0)
    del rev


def test_every_limit_key_is_read_or_refused_never_a_traceback(plan, capsys):
    for key in pp.LIMITS:
        for value in (None, "", 0, -1, True, [], {}, "zz", 10 ** 30, float("inf"), float("nan")):
            doc = json.loads(json.dumps(plan.doc))
            doc["limits"][key] = value if value == value else 0                         # json has no nan
            plan.damage(doc)
            try:
                pp.main(["limits", "--plan", str(plan.path), "--key", key])
            except SystemExit:
                pass
    capsys.readouterr()
    assert LIM and pp.LIMITS


@pytest.mark.parametrize("literal", ["NaN", "Infinity", "-Infinity", "true", "1e999", "1" + "0" * 400])
def test_a_limit_that_is_not_a_finite_number_is_refused_by_name(plan, literal):
    """json.loads accepts NaN and Infinity (and 1e999 is inf): `nan <= 0` is False, so these used to pass as a budget. An integer of 10**400 made math.isfinite raise
    OverflowError in every command (Data A's review of #2384): a budget no float can hold is refused like infinity."""
    text = plan.path.read_text(encoding="utf-8").replace('"threads": 4', f'"threads": {literal}')
    plan.damage(text)
    with pytest.raises(pp.PlanRefused, match="limits missing or not positive: \\['threads'\\]"):
        pp.load(plan.path)


@pytest.mark.parametrize("revisions", ["[1]", "null", '{"datasets": 3}', '{"datasets": {"x": 4}}', "[" * 5000, "\x00", ""])
def test_a_damaged_pin_file_is_a_finding_of_check_not_a_traceback(plan, revisions):
    plan.rev.write_text(revisions)
    with pytest.raises((pp.PlanRefused, ValueError)) as info:                   # ValueError: the file is not JSON, as before; what must not happen is a TypeError or an AttributeError
        pp.check(pp.load(plan.path), plan.rev)
    assert not isinstance(info.value, (TypeError, AttributeError))


def test_reconcile_gives_a_verdict_to_a_set_without_an_output_and_the_others_are_unchanged(plan):
    sets = [dict(x) for x in SETS]
    del sets[1]["output"]
    path, _ = write_plan(plan.tmp, sets)
    res = pp.reconcile(pp.load(path), plan.out, evidence={})
    assert res["swe-1"][0] == "INVALID" and "names no output file" in res["swe-1"][1], res["swe-1"]
    assert res["rl-x"][0] == "COMPLETE", res["rl-x"]


@pytest.mark.parametrize("bad, why", [(None, "has no id"), ("", "has no id"), (3, "not text"), ([], "not text")])
def test_a_set_id_that_is_not_text_is_refused_by_load_with_its_position(plan, bad, why):
    doc = json.loads(json.dumps(plan.doc))
    doc["sets"][2]["id"] = bad
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match=f"set 2 of the plan.*{why}"):
        pp.load(plan.path)


@pytest.mark.parametrize("what", ["preference", "shard"])
def test_files_refuses_a_manifest_nested_deeper_than_json_can_read_without_a_traceback(tmp_path, capsys, what):
    """Data A's review of #2384: a balanced, deeply nested manifest made json.loads raise RecursionError out of `files`."""
    sets = [{"id": SET, "stage": "sft"}, {"id": "pref-1", "stage": "preference", "expected": 1, "output": "m.json", "revision": "a" * 40, "dictionary_sha256": "d" * 64}, SETS[3]]
    p, _ = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    (out / "cut").mkdir(parents=True)
    path, set_id = (out / "m.json", "pref-1") if what == "preference" else (out / "cut" / "release.manifest", "shards-1")
    deep = "[" * 100000 + "]" * 100000
    path.write_text('{"shards": ' + deep + "}", encoding="utf-8")
    with pytest.raises(SystemExit, match="POST_TRAINING_REFUSED: .* names no shard files"):
        pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id])      # a refusal that names the file, not a list of only the manifest and not a RecursionError
    assert capsys.readouterr().out == "", "nothing is printed for the caller to publish"


@pytest.mark.parametrize("bad", [[SET, 7], [SET, None], [SET, ["x"]], [SET, SET], [], "x", 5, None])
def test_a_malformed_from_sets_is_refused_by_reconcile_as_check_refuses_it(plan, bad):
    """Data A's review of #2384: `from_sets` with a valid source plus an integer or null was refused by `check` but dropped to the valid source by `reconcile`."""
    doc = json.loads(json.dumps(plan.doc))
    next(x for x in doc["sets"] if x["id"] == "shards-1")["from_sets"] = bad
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match="from_sets|cut from"):
        pp.check(pp.load(plan.path), plan.rev)                                           # check refuses it
    res = pp.reconcile(pp.load(plan.path), plan.out, evidence={})
    status, why = res["shards-1"][:2]
    assert status == "INVALID" and "from_sets" in why, (status, why)                       # and so does reconcile, by name


# ---- Data A's re-review of #2384 at 6d5fd09a ----

@pytest.mark.parametrize("value", [float("nan"), float("-inf"), float("inf"), True, False, 0, -1, "1", [1], {"a": 1}])
def test_a_frozen_at_that_is_not_a_finite_positive_number_is_refused_by_load_check_and_reconcile(plan, capsys, value):
    doc = json.loads(json.dumps(plan.doc))
    doc["frozen_at"] = value
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match="frozen_at"):
        pp.load(plan.path)
    capsys.readouterr()
    for argv in (["check", "--plan", str(plan.path), "--revisions", str(plan.rev), "--mode", "production"], ["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out)]):
        try:
            code = pp.main(argv)
        except SystemExit as exc:
            code = exc.code
        assert code not in (0, None), (argv[0], code)


def test_the_control_a_positive_finite_frozen_at_is_accepted(plan):
    assert pp.load(plan.path)["frozen_at"] > 0 and pp.main(["check", "--plan", str(plan.path), "--revisions", str(plan.rev)]) == 0


def test_a_shard_set_cut_from_a_published_sft_set_that_the_plan_does_not_select_is_invalid_also_under_only(plan, capsys):
    published(plan.out, "sft-not-in-the-plan")
    doc = json.loads(json.dumps(plan.doc))
    next(x for x in doc["sets"] if x["id"] == "shards-1")["from_sets"] = ["sft-not-in-the-plan"]
    plan.damage(doc)
    res = pp.reconcile(pp.load(plan.path), plan.out, evidence={})
    assert res["shards-1"][0] == "INVALID" and "not sft sets of this plan" in res["shards-1"][1], res["shards-1"]
    full = pp.load(plan.path)
    narrowed = dict(full, sets=[x for x in full["sets"] if x["id"] == "shards-1"])
    assert pp.reconcile(narrowed, plan.out, evidence={}, full_plan=full)["shards-1"][0] == "INVALID"              # --only keeps the whole-plan check
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--only", "shards-1"]) == 1


def test_a_repeated_set_id_is_invalid_for_both_sets_because_a_later_verdict_would_overwrite_an_earlier_one(plan):
    doc = json.loads(json.dumps(plan.doc))
    twin = dict(next(x for x in doc["sets"] if x["id"] == "swe-1"), output="missing-twin.json")      # the first is complete, the twin's artifact is absent
    doc["sets"].append(twin)
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match="repeated"):
        pp.check(pp.load(plan.path), plan.rev)
    res = pp.reconcile(pp.load(plan.path), plan.out, evidence={})
    assert res["swe-1"][0] == "INVALID" and "repeated" in res["swe-1"][1], res["swe-1"]
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--only", "swe-1"]) == 1


@pytest.mark.parametrize("what, entries", [("preference", [{"name": "s0.jsonl"}, 7]), ("preference", [{"name": "s0.jsonl"}, {"name": ""}]), ("preference", [{"name": "s0.jsonl"}, {"x": 1}]),
                                           ("shard", [{"shard_id": "post-000000"}, None]), ("shard", [{"shard_id": "post-000000"}, {"shard_id": 3}]), ("shard", [{"shard_id": "post-000000"}, "x"])])
def test_files_refuses_a_manifest_with_a_malformed_entry_beside_valid_ones(tmp_path, capsys, what, entries):
    """Data A's re-review of #2384: the malformed entries were dropped while one valid entry remained, and an incomplete inventory was printed."""
    sets = [{"id": SET, "stage": "sft"}, {"id": "pref-1", "stage": "preference", "expected": 1, "output": "m.json", "revision": "a" * 40, "dictionary_sha256": "d" * 64}, SETS[3]]
    p, _ = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    (out / "cut").mkdir(parents=True)
    path, set_id = (out / "m.json", "pref-1") if what == "preference" else (out / "cut" / "release.manifest", "shards-1")
    path.write_text(json.dumps({"release_version": 1, "shards": entries}), encoding="utf-8")
    with pytest.raises(SystemExit, match="malformed shard entr"):
        pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id])
    assert capsys.readouterr().out == ""
    good = [e for e in entries if isinstance(e, dict) and any(isinstance(e.get(k), str) and e[k] for k in ("name", "shard_id"))][:1]
    path.write_text(json.dumps({"release_version": 1, "shards": good}), encoding="utf-8")
    assert pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id]) == 0                    # the control: the same manifest with only the valid entry is listed
    assert capsys.readouterr().out.split()[-1] == path.name


# ---- Data A's re-review of #2384 at c7304d0c: the structure that `check` refuses is refused by `reconcile`, and `files` reads the manifest once ----

def _production(plan_obj):
    return dict(plan_obj, mode="production")


@pytest.mark.parametrize("how", ["missing", "null"])
def test_a_plan_without_frozen_at_gets_no_complete_production_verdict_for_any_stage(plan, capsys, how):
    doc = json.loads(json.dumps(plan.doc))
    if how == "missing":
        doc.pop("frozen_at")
    else:
        doc["frozen_at"] = None
    plan.damage(doc)
    loaded = pp.load(plan.path)                                                       # load accepts it (a rehearsal plan may be unfrozen); check and a production reconcile do not
    with pytest.raises(pp.PlanRefused, match="frozen_at"):
        pp.check(loaded, plan.rev)
    res = pp.reconcile(_production(loaded), plan.out, evidence={})
    assert res and all(v[0] == "INVALID" and "frozen_at" in v[1] for v in res.values()), res
    sft_only = dict(loaded, sets=[x for x in loaded["sets"] if x["stage"] == "sft"])                # the case reproduced: an SFT-only plan, which has no artifact whose age could say it
    res = pp.reconcile(_production(sft_only), plan.out, evidence={})
    assert res[SET][0] == "INVALID" and "frozen_at" in res[SET][1], res
    capsys.readouterr()
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--only", SET, "--mode", "production"]) == 1
    receipt = plan.tmp / "rc.json"
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--mode", "production", "--receipt", str(receipt), "--publication", str(plan.pub)]) == 1
    assert json.loads(receipt.read_text(encoding="utf-8"))["complete"] is False


def test_the_control_a_frozen_plan_is_not_refused_for_its_frozen_at_in_production(plan):
    res = pp.reconcile(_production(pp.load(plan.path)), plan.out, evidence={})
    assert not any("frozen_at" in v[1] for v in res.values()), res


@pytest.mark.parametrize("second", ["j.jsonl", "./j.jsonl", "sub/../j.jsonl"])
def test_aliased_outputs_are_invalid_for_both_sets_in_reconcile_as_check_refuses_them(plan, second):
    doc = json.loads(json.dumps(plan.doc))
    doc["sets"].append(dict(next(x for x in doc["sets"] if x["id"] == "swe-1"), id="swe-2", output=second))
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match="aliased"):
        pp.check(pp.load(plan.path), plan.rev)
    res = pp.reconcile(pp.load(plan.path), plan.out, evidence={})
    assert all(res[i][0] == "INVALID" and "named by more than one set" in res[i][1] for i in ("swe-1", "swe-2")), res
    assert res["rl-x"][0] != "INVALID" or "more than one set" not in res["rl-x"][1]                         # the other sets are judged as before
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--only", "swe-2"]) == 1       # --only keeps the whole-plan check


def test_a_set_that_is_selected_and_excluded_is_invalid_in_reconcile_also_under_only(plan):
    doc = json.loads(json.dumps(plan.doc))
    doc["excluded"] = {"swe-1": "licence row refused"}
    plan.damage(doc)
    with pytest.raises(pp.PlanRefused, match="both selected and excluded"):
        pp.check(pp.load(plan.path), plan.rev)
    res = pp.reconcile(pp.load(plan.path), plan.out, evidence={})
    assert res["swe-1"][0] == "INVALID" and "both selected and excluded" in res["swe-1"][1], res
    assert "both selected and excluded" not in res["rl-x"][1]
    assert pp.main(["reconcile", "--plan", str(plan.path), "--out-dir", str(plan.out), "--only", "swe-1"]) == 1


def _count_reads(monkeypatch, target):
    """The opens of `target` (Path.read_text and Path.read_bytes open the file through Path.open, so each read counts once)."""
    reads = []
    real_open = Path.open
    def opened(self, *a, **k):
        if self == target:
            reads.append(str(self))
        return real_open(self, *a, **k)
    monkeypatch.setattr(Path, "open", opened)
    return reads


@pytest.mark.parametrize("set_id, rel", [("shards-1", "cut/release.manifest")])
def test_files_reads_the_manifest_once_and_lists_what_it_validated(plan, monkeypatch, capsys, set_id, rel):
    target = plan.out / rel
    reads = _count_reads(monkeypatch, target)
    assert pp.main(["files", "--plan", str(plan.path), "--rl-dir", str(plan.out), "--set", set_id]) == 0
    assert len(reads) == 1, reads                                                    # one read: the names and the count of unusable entries are of the same snapshot
    assert capsys.readouterr().out.split() == [f"post-000000.{e}" for e in ("bin", "idx.npy", "docs.parquet", "mask", "json")] + ["release.manifest"]


def test_files_does_not_open_an_rl_or_swe_artifact(plan, monkeypatch, capsys):
    for set_id, name in (("swe-1", "j.jsonl"), ("rl-x", "t.jsonl")):
        reads = _count_reads(monkeypatch, plan.out / name)
        assert pp.main(["files", "--plan", str(plan.path), "--rl-dir", str(plan.out), "--set", set_id]) == 0
        assert reads == [] and capsys.readouterr().out.split() == [name], (set_id, reads)


@pytest.mark.parametrize("name", ["a\nb.jsonl", "a\rb.jsonl", "a\tb.jsonl", "a\x00b.jsonl", "../a.jsonl", "sub/a.jsonl", "/a.jsonl", "a\\b.jsonl", ".", "..", ""])
def test_files_refuses_a_shard_name_the_inventory_cannot_carry(tmp_path, capsys, name):
    sets = [{"id": SET, "stage": "sft"}, {"id": "pref-1", "stage": "preference", "expected": 1, "output": "m.json", "revision": "a" * 40, "dictionary_sha256": "d" * 64}]
    p, _ = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    out.mkdir()
    (out / "m.json").write_text(json.dumps({"shards": [{"name": "s0.jsonl"}, {"name": name}]}), encoding="utf-8")
    with pytest.raises(SystemExit, match="malformed shard entr"):
        pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", "pref-1"])
    assert capsys.readouterr().out == ""                                             # nothing was printed: an entry with a newline would have printed as two names


def test_files_refuses_a_repeated_shard_name_and_a_shard_id_the_inventory_cannot_carry(tmp_path, capsys):
    sets = [{"id": SET, "stage": "sft"}, SETS[3]]
    p, _ = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    (out / "cut").mkdir(parents=True)
    for shards in ([{"shard_id": "post-000000"}, {"shard_id": "post-000000"}], [{"shard_id": "post-000000"}, {"shard_id": "a\nb"}], [{"shard_id": "post-000000"}, {"shard_id": "x/y"}]):
        (out / "cut" / "release.manifest").write_text(json.dumps({"release_version": 1, "shards": shards}), encoding="utf-8")
        with pytest.raises(SystemExit, match="malformed shard entr"):
            pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", "shards-1"])
        assert capsys.readouterr().out == ""


def test_files_refuses_an_output_name_the_inventory_cannot_carry(tmp_path, capsys):
    sets = [{"id": SET, "stage": "sft"}, {"id": "swe-1", "stage": "swe", "expected": 2, "output": "j\n.jsonl"}]
    p, _ = write_plan(tmp_path, sets)
    with pytest.raises(SystemExit, match="cannot be carried"):
        pp.main(["files", "--plan", str(p), "--rl-dir", str(tmp_path), "--set", "swe-1"])
    assert capsys.readouterr().out == ""


# ---- Data A's re-review of #2384 at fc8226ba ----

def test_files_refuses_a_dependency_named_like_the_artifact_itself(tmp_path, capsys, name_of="preference"):
    """Finding 1: the artifact is one of the files of the inventory too, so a dependency with its own name printed the same file name twice."""
    sets = [{"id": SET, "stage": "sft"}, {"id": "pref-1", "stage": "preference", "expected": 1, "output": "m.json", "revision": "a" * 40, "dictionary_sha256": "d" * 64}, SETS[3]]
    p, _ = write_plan(tmp_path, sets)
    out = tmp_path / "out"
    (out / "cut").mkdir(parents=True)
    path, set_id, key = ((out / "cut" / "release.manifest", "shards-1", "shard_id") if name_of == "shard" else (out / "m.json", "pref-1", "name"))
    for entries in ([{key: path.name}], [{key: "post-000000"}, {key: path.name}], [{key: path.name}, {key: "post-000000"}]):
        path.write_text(json.dumps({"release_version": 1, "shards": entries}), encoding="utf-8")
        with pytest.raises(SystemExit, match="more than once"):
            pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id])
        assert capsys.readouterr().out == ""
    path.write_text(json.dumps({"release_version": 1, "shards": [{key: "post-000000"}]}), encoding="utf-8")
    assert pp.main(["files", "--plan", str(p), "--rl-dir", str(out), "--set", set_id]) == 0              # the control: distinct names
    assert capsys.readouterr().out.split() == ["post-000000", path.name]


BAD_COUNTS = [True, False, 0, -1, 3.0, 2.5, float("nan"), float("inf"), "3", None, [3], {"n": 3}]


@pytest.mark.parametrize("set_id", ["swe-1", "rl-x", "shards-1"])
@pytest.mark.parametrize("bad", BAD_COUNTS, ids=repr)
def test_an_expected_count_that_is_not_a_positive_whole_number_is_refused_by_check_and_by_every_reconcile(plan, set_id, bad):
    """Finding 2: `True` passed both `check` and the production reconcile; `3.0` was refused by `check` but accepted by the production reconcile, where it equals 3. One rule for both."""
    doc = json.loads(json.dumps(plan.doc))
    next(x for x in doc["sets"] if x["id"] == set_id)["expected"] = bad
    plan.damage(json.dumps(doc, allow_nan=True))
    with pytest.raises(pp.PlanRefused, match="expects"):
        pp.check(pp.load(plan.path), plan.rev)
    for mode in ("rehearsal", "production"):
        for only in (None, set_id):
            loaded = dict(pp.load(plan.path), mode=mode)
            res = pp.reconcile(loaded if only is None else dict(loaded, sets=[x for x in loaded["sets"] if x["id"] == only]), plan.out, evidence={}, full_plan=loaded)
            status, why = res[set_id][:2]
            assert status == "INVALID" and "expected" in why, (mode, only, status, why)


@pytest.mark.parametrize("set_id", ["swe-1", "rl-x", "shards-1"])
def test_the_control_a_positive_whole_expected_is_accepted_by_check(plan, set_id):
    doc = json.loads(json.dumps(plan.doc))
    next(x for x in doc["sets"] if x["id"] == set_id)["expected"] = 3
    plan.damage(doc)
    pp.check(pp.load(plan.path), plan.rev)

