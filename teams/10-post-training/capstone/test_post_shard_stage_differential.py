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
                key = {"bin": "payload_sha256", "mask": "mask_sha256", "idx.npy": "index_sha256", "docs.parquet": "docs_sha256"}[ext]
                m[key] = ps.sha256_file(path)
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
