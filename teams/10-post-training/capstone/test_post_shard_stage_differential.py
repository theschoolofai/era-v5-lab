"""A differential test of the plan's shard stage against the SFT trainer's own reader (G10; the class of gap Data A found by hand on #2330, #2333 and #2354).

The stage (`post_validate.shard_release`, run by `post_plan.py reconcile --mode production`) says a cut is COMPLETE. The consumer of that cut is
`capstone/sft_g5.read_shard_rows`. The one property that matters: **a cut the stage calls COMPLETE is a cut the trainer reads.** A counter-example is a
cut that goes through the plan and then stops a training run (or, worse, trains on something the plan never looked at).

The test takes a production-shaped cut, damages ONE thing at a time in a copy (every key of a shard manifest, of the release and of a release entry, every
column of the `.docs.parquet`, every one of the five files of a shard), with the hashes made consistent again where the damage is meant to be a consistent
edit (a damaged file whose hash was left alone is caught by the hash checks, which is the less interesting case and is also run), and asks both sides. It
does not say what the verdict should be, only that COMPLETE implies the trainer accepts, and that the harness is not vacuous (many damages are refused).

    python -m pytest capstone/test_post_shard_stage_differential.py -q

Needs Team 5's stand-in harness (as test_post_shard_stage.py does) and pyarrow. Not covered: what the trainer should accept (that is sft_g5's own tests)."""
from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("pyarrow")
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "sft"))
try:
    import test_post_shard_stage as st_mod
    from test_post_shard_stage import SHARD_EXT, SID, base, entry, plan_of, prod_cut, tp  # noqa: F401
    from test_post_shard_stage import _a_production_reconcile_is_given_the_dictionary_folder  # noqa: F401  (autouse fixture: the pinned dictionary folder of a production reconcile)
    from test_post_shard_cut import native_standin, recs  # noqa: F401  (fixtures)
    from test_sft_g5_resume import deterministic, standin  # noqa: F401  (fixtures)
except ImportError as exc:
    pytest.skip(f"Team 5 harness not available: {exc}", allow_module_level=True)
import post_plan as pp  # noqa: E402
import post_shard as ps  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
import sft_g5  # noqa: E402

VALUES = (None, "", 0, -1, True, [], {}, "zz", 10 ** 9)           # what a damaged JSON value may be; a value equal to the original is skipped


class Cut:
    """One production-shaped cut under `base`, kept pristine; `damage()` gives a fresh copy to hurt, `ask()` gives both verdicts."""

    def __init__(self, tmp_path, recs_, codec):
        prod_cut(tmp_path, recs_)
        self.pristine = tmp_path / "pristine"
        self.pristine.mkdir()
        shutil.copytree(tmp_path / "cut", self.pristine / "cut")
        shutil.copytree(tmp_path / tp.SET, self.pristine / tp.SET)
        self.root = tmp_path / "work"
        self.proto = st_mod.base.nat.npr.NativeProtocol(codec, st_mod.base.nat.VALID, st_mod.base.nat.PINS)
        self.plan = None

    def fresh(self):
        if self.root.exists():
            shutil.rmtree(self.root)
        shutil.copytree(self.pristine, self.root)
        if self.plan is None:
            self.plan, _, _ = plan_of(self.root, entry(encoder_sha256=base.E))
        return self.root

    @property
    def folder(self):
        return self.root / "cut"

    def release(self):
        return json.loads((self.folder / "release.manifest").read_text(encoding="utf-8"))

    def write_release(self, rel):
        (self.folder / "release.manifest").write_text(json.dumps(rel, indent=1, sort_keys=True) + "\n", encoding="utf-8")

    def manifest(self, i=0):
        sid = self.release()["shards"][i]["shard_id"]
        return sid, json.loads((self.folder / f"{sid}.json").read_text(encoding="utf-8"))

    def write_manifest(self, i, m):
        rel = self.release()
        sid = rel["shards"][i]["shard_id"]
        path = self.folder / f"{sid}.json"
        path.write_text(json.dumps(m, indent=1, sort_keys=True) + "\n", encoding="utf-8")
        rel["shards"][i]["manifest_sha256"] = ps.sha256_file(path)            # a consistent edit: the release knows the new manifest
        self.write_release(rel)

    def docs(self, i=0):
        sid = self.release()["shards"][i]["shard_id"]
        return sid, pq.read_table(self.folder / f"{sid}.docs.parquet").to_pydict()

    def write_docs(self, i, table):
        sid, m = self.manifest(i)
        path = self.folder / f"{sid}.docs.parquet"
        pq.write_table(pa.table(table), path)
        m["docs_sha256"] = ps.sha256_file(path)                              # a consistent edit: the manifest and the release follow
        self.write_manifest(i, m)

    def stage(self):
        try:
            return pp.reconcile(dict(self.plan, mode="production"), self.root, evidence={})[SID]
        except BaseException as exc:                                        # a verdict is the stage's whole job: a traceback is not one
            return "CRASH", f"{type(exc).__name__}: {str(exc)[:160]}"

    def trainer(self):
        try:
            rows, _ = sft_g5.read_shard_rows(self.folder, "train", self.proto, True)
        except BaseException as exc:                                        # SystemExit is the trainer's refusal; any other exception is a crash it would die of
            return False, f"{type(exc).__name__}: {str(exc)[:160]}"
        return True, len(rows)

    def ask(self):
        verdict = self.stage()
        accepted, detail = self.trainer()
        return verdict, accepted, detail


@pytest.fixture
def cut(tmp_path, recs, native_standin):
    return Cut(tmp_path, recs, native_standin[1])


def _check(cut, label, results):
    """Record one damage. Two things are held: the stage always gives a verdict (never a traceback), and COMPLETE implies the trainer accepts."""
    verdict, accepted, detail = cut.ask()
    results.append((label, verdict[0], accepted))
    if verdict[0] == "CRASH":
        results.problems.append(f"{label}: the stage crashed instead of giving a verdict ({verdict[1]})")
    elif verdict[0] == "COMPLETE" and not accepted:
        results.problems.append(f"{label}: the stage says COMPLETE but the trainer refuses it ({detail})")


class Results(list):
    def __init__(self):
        super().__init__()
        self.problems = []


def _vacuity(results, floor):
    refused = sum(1 for _, status, _ in results if status not in ("COMPLETE",))
    assert not results.problems, f"{len(results.problems)} of {len(results)} damages: " + " | ".join(results.problems[:12])
    assert len(results) >= floor and refused > len(results) // 3, f"{len(results)} damages, {refused} refused by the stage: the harness is not exercising the checks"


def test_the_undamaged_cut_is_complete_and_the_trainer_reads_it(cut):
    cut.fresh()
    verdict, accepted, detail = cut.ask()
    assert verdict[0] == "COMPLETE" and accepted and detail == 8, (verdict, accepted, detail)


def test_no_damage_to_a_shard_manifest_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    results = Results()
    cut.fresh()
    _, m = cut.manifest()
    for key in sorted(m):
        for value in (*VALUES, "<delete>"):
            if value == m[key] and not isinstance(value, bool):
                continue
            cut.fresh()
            _, m2 = cut.manifest()
            if value == "<delete>":
                del m2[key]
            else:
                m2[key] = value
            cut.write_manifest(0, m2)
            _check(cut, f"manifest[{key}] = {value!r}", results)
    _vacuity(results, 200)


def test_no_damage_to_the_release_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    results = Results()
    cut.fresh()
    rel = cut.release()
    for key in sorted(rel):
        for value in (*VALUES, "<delete>"):
            if value == rel[key] and not isinstance(value, bool):
                continue
            cut.fresh()
            rel2 = cut.release()
            if value == "<delete>":
                del rel2[key]
            else:
                rel2[key] = value
            cut.write_release(rel2)
            _check(cut, f"release[{key}] = {value!r}", results)
        if isinstance(rel[key], dict):                                       # a sub-key of an object (pins, set_descriptions, ...)
            for sub in sorted(rel[key]):
                for value in (None, "zz", "<delete>"):
                    cut.fresh()
                    rel2 = cut.release()
                    if value == "<delete>":
                        del rel2[key][sub]
                    else:
                        rel2[key][sub] = value
                    cut.write_release(rel2)
                    _check(cut, f"release[{key}][{sub}] = {value!r}", results)
    _vacuity(results, 100)


def test_no_damage_to_a_release_entry_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    results = Results()
    cut.fresh()
    entry0 = cut.release()["shards"][0]
    for key in sorted(entry0):
        for value in (*VALUES, "<delete>"):
            if value == entry0[key] and not isinstance(value, bool):
                continue
            cut.fresh()
            rel = cut.release()
            if value == "<delete>":
                del rel["shards"][0][key]
            else:
                rel["shards"][0][key] = value
            cut.write_release(rel)
            _check(cut, f"entry[{key}] = {value!r}", results)
    _vacuity(results, 60)


def test_no_damage_to_a_docs_column_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    results = Results()
    cut.fresh()
    _, table = cut.docs()
    for column in sorted(table):
        for how in ("drop", "all None", "first None", "first other", "swap first two", "reverse", "all equal", "empty strings"):
            cut.fresh()
            _, t = cut.docs()
            col = list(t[column])
            if how == "drop":
                del t[column]
            elif how == "all None":
                t[column] = [None] * len(col)
            elif how == "first None":
                col[0] = None
                t[column] = col
            elif how == "first other":
                col[0] = 0 if not isinstance(col[0], int) else "other"
                t[column] = [x if i else col[0] for i, x in enumerate(col)] if not isinstance(col[0], int) else col
            elif how == "swap first two":
                col[0], col[1] = col[1], col[0]
                t[column] = col
            elif how == "reverse":
                t[column] = col[::-1]
            elif how == "all equal":
                t[column] = [col[0]] * len(col)
            elif how == "empty strings":
                t[column] = [""] * len(col)
            try:
                cut.write_docs(0, t)
            except (pa.ArrowInvalid, pa.ArrowTypeError, ValueError):          # a table pyarrow will not write cannot be on disk
                continue
            _check(cut, f".docs.parquet[{column}]: {how}", results)
    _vacuity(results, 30)


@pytest.mark.parametrize("hash_fixed", [True, False])
def test_no_damage_to_a_file_of_a_shard_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut, hash_fixed):
    results = Results()
    cut.fresh()
    sid = cut.release()["shards"][0]["shard_id"]
    for ext in SHARD_EXT:
        for how in ("delete", "flip first byte", "flip last byte", "append a byte", "truncate by one", "empty"):
            cut.fresh()
            path = cut.folder / f"{sid}.{ext}"
            data = path.read_bytes()
            if how == "delete":
                path.unlink()
            elif not data and how != "empty":
                continue
            elif how == "flip first byte":
                path.write_bytes(bytes([data[0] ^ 0xFF]) + data[1:])
            elif how == "flip last byte":
                path.write_bytes(data[:-1] + bytes([data[-1] ^ 0xFF]))
            elif how == "append a byte":
                path.write_bytes(data + b"\x00")
            elif how == "truncate by one":
                path.write_bytes(data[:-1])
            elif how == "empty":
                path.write_bytes(b"")
            if hash_fixed and ext != "json" and path.exists():                # make the manifest's hash of this file agree with the damaged file
                _, m = cut.manifest()
                for key in {"bin": ("bin_sha256", "payload_sha256"), "mask": ("mask_sha256",), "idx.npy": ("idx_sha256", "index_sha256"), "docs.parquet": ("docs_sha256",)}[ext]:
                    m[key] = ps.sha256_file(path)          # both pairs: the manifest's own hash and the base field that repeats it (Data A's re-review of #2381)
                cut.write_manifest(0, m)
            _check(cut, f"{sid}.{ext}: {how} (hash {'fixed' if hash_fixed else 'left'})", results)
    _vacuity(results, 20)


def test_no_change_to_the_shards_of_the_folder_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    results = Results()
    cut.fresh()
    rel = cut.release()
    first = rel["shards"][0]["shard_id"]
    for how in ("drop the last shard from the release", "list a shard twice", "an extra shard in the folder", "an extra shard with a stray manifest", "reorder the shards",
                "a foreign file in the folder", "an empty shard list"):
        cut.fresh()
        rel = cut.release()
        if how == "drop the last shard from the release":
            rel["shards"].pop()
        elif how == "list a shard twice":
            rel["shards"].append(dict(rel["shards"][0]))
        elif how == "an extra shard in the folder":
            for ext in SHARD_EXT:
                shutil.copy2(cut.folder / f"{first}.{ext}", cut.folder / f"post-999999.{ext}")
        elif how == "an extra shard with a stray manifest":
            shutil.copy2(cut.folder / f"{first}.json", cut.folder / "post-999999.json")
        elif how == "reorder the shards":
            rel["shards"].reverse()
        elif how == "a foreign file in the folder":
            (cut.folder / "notes.txt").write_text("hello", encoding="utf-8")
        elif how == "an empty shard list":
            rel["shards"] = []
        cut.write_release(rel)
        _check(cut, how, results)
    _vacuity(results, 7)


def test_the_counter_examples_this_test_found_are_refused_with_a_reason(cut):
    """Found by the damages above on the first run (before they were fixed): a count that is not an integer crashed `open_shard` and with it the stage and the trainer
    (TypeError), a manifest without `trained_tokens` was COMPLETE and then crashed the trainer's shard identity (KeyError), and a release whose `left_out` is not a list crashed the stage."""
    cases = [("token_count", None, "token_count is None, not a count"), ("token_count", "zz", "token_count is 'zz', not a count"), ("token_count", True, "token_count is True, not a count"),
             ("token_count", -5, "token_count is -5, not a count"), ("documents", [], "documents is [], not a count"),
             ("trained_tokens", "<delete>", "trained_tokens is 'missing', not a count"), ("left_out", 3, "left_out is 3, not a list"), ("left_out", "<delete>", "left_out is 'missing', not a list")]
    for key, value, why in cases:
        cut.fresh()
        _, m = cut.manifest()
        if value == "<delete>":
            del m[key]
        else:
            m[key] = value
        cut.write_manifest(0, m)
        verdict = cut.stage()
        assert verdict[0] in ("CORRUPT", "INVALID") and why in verdict[1], (key, value, verdict)
        accepted, detail = cut.trainer()
        assert not accepted and why in detail, (key, value, detail)


@pytest.mark.parametrize("value", [1, "zz", True, {}, 7.5])
def test_a_release_whose_left_out_is_not_a_list_is_invalid(cut, value):
    cut.fresh()
    rel = cut.release()
    rel["left_out"] = value
    cut.write_release(rel)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out" in verdict[1] and "not a list" in verdict[1], verdict


def test_no_damage_to_one_documents_row_makes_a_cut_the_stage_completes_and_the_trainer_refuses(cut):
    """Row-level damage, hash-consistent, to every document of every shard: its role, its count of trained tokens, its content hash, its id (also another document's id,
    in the same shard and in the other one), its set, its pair id and its effort."""
    results = Results()
    cut.fresh()
    n_shards = len(cut.release()["shards"])
    other_id = cut.docs(n_shards - 1)[1]["record_id"][0]
    for shard in range(n_shards):
        _, base_table = cut.docs(shard)
        for row in range(len(base_table["record_id"])):
            for column, value in (("role", "rl_prompt"), ("role", None), ("n_trained", base_table["n_trained"][row] + 1), ("n_trained", 0), ("n_trained", -1),
                                  ("content_sha256", None), ("content_sha256", ""), ("content_sha256", base_table["content_sha256"][row - 1]),
                                  ("record_id", None), ("record_id", ""), ("record_id", base_table["record_id"][row - 1]), ("record_id", other_id),
                                  ("set_id", "another"), ("set_id", None), ("pair_id", "p"), ("effort", "9k")):
                if base_table[column][row] == value:
                    continue
                cut.fresh()
                _, t = cut.docs(shard)
                t[column] = list(t[column])
                t[column][row] = value
                cut.write_docs(shard, t)
                _check(cut, f"shard {shard} row {row} {column} = {value!r}", results)
    _vacuity(results, 100)


# ---- explicit verdicts, alongside the differential property (Data A's re-review of #2381 at a17272fa) ----

def _fix_hashes(cut, ext):
    """Make the manifest's two records of one file's hash agree with the file (`<x>_sha256` and the base field that repeats it)."""
    sid, m = cut.manifest()
    path = cut.folder / f"{sid}.{ext}"
    for key in {"bin": ("bin_sha256", "payload_sha256"), "idx.npy": ("idx_sha256", "index_sha256")}[ext]:
        m[key] = ps.sha256_file(path)
    cut.write_manifest(0, m)


def _refused(cut, words):
    verdict = cut.stage()
    assert verdict[0] in ("INVALID", "CORRUPT") and words in verdict[1], verdict
    accepted, detail = cut.trainer()
    assert not accepted and detail.startswith("SystemExit") and words in detail, detail                 # a refusal with the same words, never an exception


@pytest.mark.parametrize("what", ["empty", "scalar", "two-dimensional", "float", "one value", "negative"])
def test_a_hash_consistent_index_that_is_not_a_document_index_is_refused_not_an_exception(cut, what):
    cut.fresh()
    sid, m = cut.manifest()
    count = m["token_count"]
    index = {"empty": np.array([], dtype=np.int64), "scalar": np.array(count, dtype=np.int64), "two-dimensional": np.array([[0, count]], dtype=np.int64),
             "float": np.array([0.0, float(count)]), "one value": np.array([0], dtype=np.int64), "negative": np.array([0, -1, count], dtype=np.int64)}[what]
    with open(cut.folder / f"{sid}.idx.npy", "wb") as handle:
        np.save(handle, index)
    _fix_hashes(cut, "idx.npy")
    verdict = cut.stage()
    assert verdict[0] in ("INVALID", "CORRUPT") and "idx.npy" in verdict[1], verdict
    accepted, detail = cut.trainer()
    assert not accepted and detail.startswith("SystemExit") and "idx.npy" in detail, detail


@pytest.mark.parametrize("column, words", [("record_id", "not text"), ("content_sha256", "not text"), ("set_id", "not text"), ("n_trained", "mask bits set")])
def test_a_docs_column_of_lists_is_refused_by_the_stage_and_the_trainer_not_an_exception(cut, column, words):
    cut.fresh()
    _, t = cut.docs(0)
    t[column] = [[v] for v in t[column]]
    cut.write_docs(0, t)
    _refused(cut, words)


def _first_token_only(cut):
    """One document of the first shard supervised on its first token and nowhere else, every hash and count made consistent (the release's, the manifest's, `.docs.parquet`)."""
    sid, m = cut.manifest()
    mask = cut.folder / f"{sid}.mask"
    raw = mask.read_bytes()
    head, data = raw[:ps.HEADER_BYTES], raw[ps.HEADER_BYTES:]
    bits = ps.unpack_bits(data, 0, m["token_count"]).copy()
    starts = np.load(cut.folder / f"{sid}.idx.npy")
    a, b = int(starts[0]), int(starts[1])
    bits[a:b] = 0
    bits[a] = 1
    mask.write_bytes(head + ps.pack_bits(bits))
    m["mask_sha256"], m["trained_tokens"] = ps.sha256_file(mask), int(bits.sum())
    cut.write_manifest(0, m)
    _, t = cut.docs(0)
    t["n_trained"] = [1] + list(t["n_trained"][1:])
    cut.write_docs(0, t)
    rel = cut.release()
    rel["shards"][0]["trained_tokens"] = m["trained_tokens"]
    rel["trained_tokens"] = sum(e["trained_tokens"] for e in rel["shards"])
    cut.write_release(rel)


def test_supervision_only_on_a_documents_first_token_is_refused_by_the_stage_and_the_trainer(cut):
    cut.fresh()
    _first_token_only(cut)
    _refused(cut, "first token")


def _release_with(cut, **changes):
    rel = cut.release()
    rel.update(changes)
    cut.write_release(rel)


def test_a_wrong_count_of_trained_tokens_is_refused_at_every_level(cut):
    cut.fresh()
    _, m = cut.manifest()
    m["trained_tokens"] += 1                                                   # the shard manifest
    cut.write_manifest(0, m)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "trained tokens" in verdict[1], verdict
    cut.fresh()
    rel = cut.release()
    rel["shards"][0]["trained_tokens"] += 1                                    # the release's entry for the shard
    cut.write_release(rel)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "trained tokens" in verdict[1], verdict
    cut.fresh()
    _release_with(cut, trained_tokens=cut.release()["trained_tokens"] + 1)     # the release's total
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and ("trained tokens" in verdict[1] or "trained_tokens" in verdict[1]), verdict      # the stage's own total, or the comparison of the cut with its files


@pytest.mark.parametrize("value", [None, "<delete>"])
def test_a_release_without_left_out_is_invalid(cut, value):
    cut.fresh()
    rel = cut.release()
    if value == "<delete>":
        del rel["left_out"]
    else:
        rel["left_out"] = None
    cut.write_release(rel)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out" in verdict[1] and "not a list" in verdict[1], verdict


def test_a_fabricated_left_out_entry_is_never_complete(cut, monkeypatch):
    for entry in ({"id": "ghost", "reason": "zero_targets"}, {"id": "ghost", "reason": "zero_targets", "shard": "x"}, {"id": 7, "reason": "bad_record"}, {"id": "ghost", "reason": "invented"},
                  {"id": "ghost"}, "ghost"):
        cut.fresh()
        rel = cut.release()
        rel["left_out"] = [*rel["left_out"], entry]
        rel["records_in"] += 1
        if isinstance(entry, dict) and isinstance(entry.get("reason"), str):
            rel["left_out_by_reason"] = {**rel["left_out_by_reason"], entry["reason"]: rel["left_out_by_reason"].get(entry["reason"], 0) + 1}
        cut.write_release(rel)
        verdict = cut.stage()
        assert verdict[0] != "COMPLETE", (entry, verdict)
    cut.fresh()                                                                # an entry that blames a listed shard for a document its manifest does not list
    monkeypatch.setattr(st_mod.pv, "input_binding_problem", lambda *a, **k: None)       # the stage's own checks, without the comparison with the inputs that would refuse it first
    rel = cut.release()
    sid = rel["shards"][0]["shard_id"]
    rel["left_out"] = [*rel["left_out"], {"id": "ghost", "reason": "zero_targets", "shard": sid}]
    rel["records_in"] += 1
    rel["left_out_by_reason"] = {**rel["left_out_by_reason"], "zero_targets": rel["left_out_by_reason"].get("zero_targets", 0) + 1}
    cut.write_release(rel)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "manifest lists" in verdict[1], verdict


@pytest.mark.parametrize("bad", [True, 1.0], ids=["bool", "float"])
def test_a_reason_count_that_equals_the_true_one_but_is_not_a_whole_number_is_refused(cut, standalone, bad):
    """Data A's re-review of #2381 at e00cedc3: `left_out_by_reason` was compared with the counted entries by dictionary equality, so `True` and `1.0` passed for a count of 1."""
    cut.fresh()
    rel = cut.release()
    rel["left_out"] = [*rel["left_out"], {"id": None, "reason": "bad_record"}]
    rel["records_in"] += 1
    counted = {**rel["left_out_by_reason"], "bad_record": rel["left_out_by_reason"].get("bad_record", 0) + 1}
    cut.write_release({**rel, "left_out_by_reason": counted})
    assert cut.stage()[0] == "COMPLETE", cut.stage()                                          # control: the same counts as whole numbers are accepted
    key = "bad_record"
    cut.write_release({**rel, "left_out_by_reason": {**counted, key: bad if counted[key] == 1 else float(counted[key])}})
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out_by_reason" in verdict[1] and "whole number" in verdict[1], verdict


def test_the_reason_totals_of_the_release_must_be_its_entries_counted(cut):
    cut.fresh()
    rel = cut.release()
    _release_with(cut, left_out_by_reason={**rel["left_out_by_reason"], "zero_targets": rel["left_out_by_reason"].get("zero_targets", 0) + 1})
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out_by_reason" in verdict[1], verdict
    cut.fresh()
    _release_with(cut, left_out_by_reason=None)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out_by_reason" in verdict[1], verdict


def test_a_manifest_whose_records_in_or_left_out_do_not_add_up_is_refused(cut):
    for change in ({"records_in": 10 ** 6}, {"records_in": None}, {"left_out": [{"id": "ghost", "index": 0, "reason": "zero_targets"}]},
                   {"left_out": [{"id": "ghost", "index": "0", "reason": "zero_targets"}]}, {"left_out": ["ghost"]}, {"left_out": [{"id": "ghost", "index": 0, "reason": "invented"}]}):
        cut.fresh()
        _, m = cut.manifest()
        m.update(change)
        cut.write_manifest(0, m)
        verdict = cut.stage()
        assert verdict[0] == "INVALID" and ("records in" in verdict[1] or "left_out" in verdict[1]), (change, verdict)


# ---- Data A's re-review of #2381 at 86a2b574 (and Team 10's question: one count rule at the release, entry and manifest level) ----

@pytest.fixture
def standalone(monkeypatch):
    """The stage's own checks, without the comparison with the inputs (`reconcile --only --alone` skips it, and it would refuse these edits first)."""
    monkeypatch.setattr(st_mod.pv, "input_binding_problem", lambda *a, **k: None)


@pytest.mark.parametrize("where, key", [("release", "trained_tokens"), ("release", "documents"), ("release", "tokens"), ("release", "records_in"), ("entry", "trained_tokens"),
                                        ("entry", "documents"), ("entry", "token_count"), ("manifest", "trained_tokens"), ("manifest", "records_in")])
@pytest.mark.parametrize("bad", ["float", "bool"])
def test_a_count_that_is_a_float_or_a_boolean_equal_to_the_real_one_is_not_a_count_at_any_level(cut, standalone, where, key, bad):
    """Finding 1: `3.0 != 3` is False in Python, so a float `trained_tokens` (and `True` for 1) passed wherever the check compared with `!=`. Every level now goes through one rule."""
    cut.fresh()
    if where == "release":
        rel = cut.release()
        real = rel[key]
        rel[key] = float(real) if bad == "float" else (True if real == 1 else float(real))
        cut.write_release(rel)
    elif where == "entry":
        rel = cut.release()
        real = rel["shards"][0][key]
        rel["shards"][0][key] = float(real) if bad == "float" else (True if real == 1 else float(real))
        cut.write_release(rel)
    else:
        _, m = cut.manifest()
        real = m[key]
        m[key] = float(real) if bad == "float" else (True if real == 1 else float(real))
        cut.write_manifest(0, m)
    verdict = cut.stage()
    assert verdict[0] in ("INVALID", "CORRUPT"), (where, key, bad, verdict)


@pytest.mark.parametrize("where", ["release", "manifest"])
def test_a_left_out_entry_without_its_id_is_a_refusal_not_a_keyerror(cut, standalone, where):
    """Finding 2: an entry with no `id` key raised KeyError when the entries were compared; it is refused for what it is."""
    cut.fresh()
    if where == "release":
        rel = cut.release()
        rel["left_out"] = [*rel["left_out"], {"reason": "bad_record"}]
        rel["records_in"] += 1
        rel["left_out_by_reason"] = {**rel["left_out_by_reason"], "bad_record": rel["left_out_by_reason"].get("bad_record", 0) + 1}
        cut.write_release(rel)
    else:
        _, m = cut.manifest()
        m["left_out"] = [*m["left_out"], {"index": 0, "reason": "bad_record"}]
        m["records_in"] += 1
        cut.write_manifest(0, m)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out" in verdict[1], verdict


@pytest.mark.parametrize("shard", ["no-such-shard", 7, ["x"]])
def test_a_left_out_entry_that_names_a_shard_the_release_does_not_have_is_refused(cut, standalone, shard):
    """Finding 3: an entry whose `shard` is not one of the release's shards was never compared with any manifest, so it was accepted."""
    cut.fresh()
    rel = cut.release()
    rel["left_out"] = [*rel["left_out"], {"id": None, "reason": "bad_record", "shard": shard}]
    rel["records_in"] += 1
    rel["left_out_by_reason"] = {**rel["left_out_by_reason"], "bad_record": rel["left_out_by_reason"].get("bad_record", 0) + 1}
    cut.write_release(rel)
    verdict = cut.stage()
    assert verdict[0] == "INVALID" and "left_out" in verdict[1] and ("shard" in verdict[1]), verdict

