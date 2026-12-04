"""Team 1's tests of the shard-number blocks (#1422, TSAI's decision of 4 Dec): run_shards.py and shard_writer.py with
--first-shard and --max-shards. The full-chain cases use one synthetic pipeline run (synthetic_run.py) for the whole module;
the streamed cases use test_streaming_provenance.py's streamed parts, sharded in the production shape (--no-f2). Every run
writes in this process (--in-process) with test_streaming_provenance.py's small dictionary, so the file runs in seconds; the
writer's child process and G6's baseline tokenizer are covered by test_run_shards.py. New file: no existing test is changed.

The gaps raised in the #1422 review are strict xfails (the last section, and the stage files #1422 leaves without the block):
each fails today, and a fix turns it into a failure that asks for its marker to be removed.

  python -m pytest teams/01-data-a/shards/tests/test_shard_blocks.py
"""
import functools
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pytest.importorskip("pyarrow")

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import synthetic_run  # noqa: E402  (puts shards/ and pipeline/ on the path)
import test_run_shards as trs  # noqa: E402  (its helpers only: its tests are not collected here)
import test_streaming_provenance as sp  # noqa: E402
import provenance  # noqa: E402
import reconcile_drop_list as rdl  # noqa: E402
import run_shards as rs  # noqa: E402
from test_streaming_provenance import cfg, dictionary, run, table  # noqa: E402,F401  (fixtures)

REPO = HERE.parents[3]
PIPELINE = REPO / "teams/02-data-b/pipeline"  # Team 2's stream_v1.py and its stages files
PK_A = ("train/pk-a/part-00000.parquet", "train/pk-a/part-00001.parquet")
PK_B = "train/pk-b/part-00000.parquet"


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """One finished full-chain run for the module (the runs below only read it): pk-a part-00000 and part-00001, pk-b
    part-00000, three docs each."""
    parts = {("train", p[len("train/"):]): sp.rows(p.split("/")[1], f"{p.split('/')[1]}{k}_")
             for k, p in enumerate((*PK_A, PK_B))}
    with pytest.MonkeyPatch.context() as m:  # make_run sets the stand-in F2's environment for its own run only
        return synthetic_run.make_run(tmp_path_factory.mktemp("chain"), m, parts)


@pytest.fixture(scope="module")
def one_doc_a_shard(dictionary):
    """--tokens that gives every doc a shard of its own: the longest doc with its EOS fits, two docs never do."""
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(dictionary))
    return ("--tokens", str(max(len(tok.encode(t, add_special_tokens=False).ids) for t in sp.TEXTS) + 1))


def shards(chain, table, dictionary, out, *extra):
    """run_shards.py on the full-chain run, in this process; returns (exit code, summary)."""
    code = rs.main(["--input", str(chain / "final"), "--manifest", str(chain / "pipeline_manifest.json"),
                    "--tokenizer", str(dictionary), *sp.spec_argv(dictionary), "--dataset-version", "corpus-v1",
                    "--pack-table", str(table), "--out", str(out), "--in-process", *extra])
    return code, json.loads((out / "shards_summary.json").read_text(encoding="utf-8"))


def ids(summary, *parts):
    return [x["shard_id"] for p in parts for x in summary["parts"][p]["shards"]]


@functools.cache
def stream_v1():
    """Team 2's stream_v1.py (standard library only at import), loaded from its file once."""
    spec = importlib.util.spec_from_file_location("stream_v1", PIPELINE / "stream_v1.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


# --- the writer -------------------------------------------------------------------------------------------------------

def test_each_part_fills_its_block_exactly_and_one_more_shard_is_refused(chain, table, dictionary, one_doc_a_shard, tmp_path):
    """--max-shards counts a part's shards, not the pack's: pk-a's two parts need 3 each and are written from 32 (32-37);
    pk-b, which needs 3, is refused a block of 2, and the reason names the block."""
    code, s = shards(chain, table, dictionary, tmp_path / "fits", "--pack", "pk-a", *one_doc_a_shard, "--first-shard", "32",
                     "--max-shards", "3")
    assert code == 0 and s["verified"] is True and ids(s, *PK_A) == [f"pk-a-train-{k:06d}" for k in range(32, 38)]
    code, s = shards(chain, table, dictionary, tmp_path / "over", "--pack", "pk-b", *one_doc_a_shard, "--first-shard", "16",
                     "--max-shards", "2")
    e = s["parts"][PK_B]
    assert code == 1 and e["status"] == "failed" and "--max-shards 2" in e["reason"] and "16 to 17" in e["reason"]


@pytest.mark.parametrize("where", ["payload", "publish"])
def test_a_run_stopped_inside_a_block_is_run_again_from_the_block(chain, table, dictionary, one_doc_a_shard, tmp_path,
                                                                  monkeypatch, where):
    """test_run_shards.py's stopped run, numbered from 32: stopped in pk-a's 4th shard (the first of its second part), the rerun
    keeps 32-34 as they are and ends as the clean run."""
    args = ("--pack", "pk-a", *one_doc_a_shard, "--first-shard", "32")
    _, want = shards(chain, table, dictionary, tmp_path / "clean", *args)
    out = tmp_path / "again"
    with monkeypatch.context() as m:
        trs.stop_at(m, where, 4)
        with pytest.raises(KeyboardInterrupt):
            shards(chain, table, dictionary, out, *args)
    kept = {p.name: p.stat().st_mtime_ns for p in out.glob("pk-a-train-00003[2-4].bin")}
    code, got = shards(chain, table, dictionary, out, *args)
    assert code == 0 and trs.without_times(got["parts"]) == trs.without_times(want["parts"]) and got["counts"] == want["counts"]
    assert {p.name: p.stat().st_mtime_ns for p in out.glob("pk-a-train-00003[2-4].bin")} == kept and len(kept) == 3
    assert not list(out.glob("pk-a-train-00000*"))


def test_the_last_block_of_six_digit_numbers_is_written_and_verified(chain, table, dictionary, one_doc_a_shard, tmp_path):
    first = 10 ** 6 - 16
    code, s = shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *one_doc_a_shard,
                     "--first-shard", str(first), "--max-shards", "16")
    assert code == 0 and s["verified"] is True and ids(s, PK_B) == [f"pk-b-train-{k}" for k in range(first, first + 3)]


# --- streamed parts: two workers, one pack ----------------------------------------------------------------------------

def test_two_workers_with_their_blocks_reconcile_without_renaming(tmp_path, cfg, table, dictionary):
    """test_streaming_provenance.py's two workers with two parts of one pack had to rename the second worker's shards by
    hand. With the blocks the queue gives (0 and 16) and the production stage (--no-f2), each folder verifies, the shard ids
    differ, and the drop-list reconcile passes as they are."""
    store, cleaned = tmp_path / "store", {}
    for worker, part, raw, first in (("w1", "pk-a/part-00000.parquet", "src-1.parquet", 0),
                                     ("w2", "pk-a/part-00001.parquet", "src-2.parquet", 16)):
        work = tmp_path / worker
        sp.stream_part(work, cfg, "train", part, sp.rows("pk-a", worker), raw=raw)
        assert sp.shards_no_f2(work, cfg, table, store / worker, dictionary, "--first-shard", str(first), "--max-shards", "16") == 0
        s = json.loads((store / worker / "shards_summary.json").read_text(encoding="utf-8"))
        assert s["verified"] is True and s["settings"]["f2"] == provenance.F2_NOT_RUN
        cleaned[f"train/{part}"] = sp.sha(work / f"00-clean/train/{part}")
    assert {p.name for p in store.rglob("pk-a-train-*.json") if not p.name.endswith(".quality_report.json")} == \
        {"pk-a-train-000000.json", "pk-a-train-000016.json"}
    dl, gs = sp.global_dedup(tmp_path / "gd", cleaned, [("train", "pk-a/part-00001.parquet", 0, "w20")])
    r = rdl.reconcile(store, dl, gs, stamp=True)
    assert r["ok"], r["problems"]
    assert {e["part"]: e["drop_list_rows"] for e in r["parts"]} == {"train/pk-a/part-00000.parquet": 0,
                                                                    "train/pk-a/part-00001.parquet": 1}


def shard_stages(name):
    """The commands of a stages file's stages that run run_shards.py."""
    stages = json.loads((PIPELINE / name).read_text(encoding="utf-8"))["stages"]
    return [st["cmd"] for st in stages if any(arg.endswith("/run_shards.py") for arg in st["cmd"])]


# #1410's production stage files (on main): #1422 updated stages_team1_template.json only
WITHOUT_THE_BLOCK = {"stages_fw2_part_nof2.json", "stages_fw2_part_f2.json"}


@pytest.mark.parametrize("name", [
    pytest.param(p.name, marks=pytest.mark.xfail(strict=True, reason="#1422 does not add the block to #1410's stage files"))
    if p.name in WITHOUT_THE_BLOCK else p.name
    for p in sorted(PIPELINE.glob("stages*.json")) if shard_stages(p.name)])
def test_every_stage_file_that_shards_passes_the_queues_block(name):
    """The queue gives each part SHARD_BLOCK numbers from first_shard (stream_v1.py); a shards stage without
    --first-shard {first_shard} numbers every part from 000000, and its --max-shards must be the same SHARD_BLOCK."""
    block = str(stream_v1().SHARD_BLOCK)
    for cmd in shard_stages(name):
        assert "--first-shard" in cmd and cmd[cmd.index("--first-shard") + 1] == "{first_shard}"
        assert "--max-shards" in cmd and cmd[cmd.index("--max-shards") + 1] == block


# --- gaps raised in the #1422 review: strict xfails -------------------------------------------------------------------

@pytest.mark.xfail(strict=True, reason="#1422 review, point 2: the writer exits after it has published the part's earlier shards")
def test_a_refused_part_leaves_no_finished_shard(chain, table, dictionary, one_doc_a_shard, tmp_path):
    """pk-b is the pack's only part, as every streamed part is: no later part's clear_from() removes what it left."""
    code, s = shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *one_doc_a_shard, "--max-shards", "2")
    assert code == 1 and s["parts"][PK_B]["status"] == "failed"
    assert not list((tmp_path / "shards").glob("pk-b-train-*"))


@pytest.mark.xfail(strict=True, reason="#1422 review, point 3: --first-shard and --max-shards are not in the summary's settings")
def test_a_rerun_with_another_block_is_refused(chain, table, dictionary, tmp_path):
    shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", "--first-shard", "0", "--max-shards", "16")
    with pytest.raises(SystemExit, match="was made with"):
        shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", "--first-shard", "16", "--max-shards", "16")


@pytest.mark.xfail(strict=True, reason="#1422 review, point 4: the block is not checked before anything is written")
@pytest.mark.parametrize("block", [("--first-shard", "-16"), ("--max-shards", "-1"),
                                   ("--first-shard", str(10 ** 6 - 8), "--max-shards", "16")])
def test_a_block_outside_six_digit_shard_numbers_is_refused_before_anything_is_written(chain, table, dictionary, tmp_path, block):
    with pytest.raises(SystemExit):
        shards(chain, table, dictionary, tmp_path / "shards", "--pack", "pk-b", *block)
    assert not (tmp_path / "shards").exists()
