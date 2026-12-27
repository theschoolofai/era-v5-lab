"""Tests for check_shard.py's lineage rows (lineage_rows, --require-lineage): the release profile of verify_shards.py
--require-lineage, checked by the independent auditor. Shards from test_check_shard.write_shard with a lineage sidecar added,
the writer's own check (verify_shards.lineage_problems) on the same sidecars, which must agree, and shards the real
shard writer wrote from real converter output (test_streaming_provenance's stack-v3 rows).

    python -m pytest teams/01-data-a/tests/audit/test_check_shard_lineage.py -q
"""
import importlib.util
import json
import sys
from pathlib import Path

import pytest

pa = pytest.importorskip("pyarrow")
import pyarrow.parquet as pq  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import test_check_shard as tcs  # noqa: E402  (write_shard, and the auditor loaded from its path)

cs = tcs.cs
SHARDS = tcs.TEAM / "shards"
spec = importlib.util.spec_from_file_location("check_dictionary_shard_for_lineage", tcs.TEAM / "audit" / "check_dictionary_shard.py")
cds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(cds)

OPC = "OpenCoder-LLM/opc-annealing-corpus"  # REQUIRED_ATTRS: ("lang",)
N = len(tcs.DOCS)
TYPES = {"source_row": pa.int64(), "source_element": pa.int64(), "source_id": pa.string(), "source_attrs": pa.string(),
         "source_family": pa.string(), "lineage_version": pa.int32()}  # as shard_writer.py casts them
ROWS = (cs.LINEAGE_ROW, cs.SOURCE_ROW, cs.ATTRS_ROW)


def lineage(**change):
    """The lineage columns of N documents of OPC, each with its required attribute; `change` replaces a column (its values keep their
    own type), and a value of None drops the column."""
    cols = {"source_file": [f"data/f.parquet#rg{i:04d}-{i:04d}" for i in range(N)], "source_row": list(range(N)),
            "source_element": [None] * N, "source_id": [f"x{i}" for i in range(N)],
            "source_attrs": ['{"lang": "go", "license": "mit"}'] * N, "source_family": [OPC] * N, "lineage_version": [1] * N}
    cols.update(change)
    return {k: pa.array(v) if k in change else pa.array(v, TYPES.get(k)) for k, v in cols.items() if v is not None}


def sidecar(**change):
    return pa.table({"doc_id": [f"d{i}" for i in range(N)], **lineage(**change)})


def shard(d, **change):
    """A shard of write_shard whose .docs.parquet also has lineage(**change), with the manifest's sample_metadata_sha256 sealed again."""
    tcs.write_shard(d)
    side = d / f"{tcs.SID}.docs.parquet"
    t = pq.read_table(side)
    for name, values in lineage(**change).items():
        t = t.append_column(name, values)
    pq.write_table(t, side)
    man = json.loads((d / f"{tcs.SID}.json").read_text())
    man["sample_metadata_sha256"] = tcs._sha(side)
    (d / f"{tcs.SID}.json").write_text(json.dumps(man))
    return tcs.SID


def rows_of(d, required=False):
    return {r["check"]: r for r in cs.run_checks(d, tcs.SID, require_lineage=required)}


def test_good_lineage_passes_with_and_without_the_release_profile(tmp_path):
    shard(tmp_path)
    rows = rows_of(tmp_path)
    assert rows[cs.LINEAGE_ROW]["status"] == cs.PASS and cs.SOURCE_ROW not in rows and cs.ATTRS_ROW not in rows
    rows = rows_of(tmp_path, required=True)
    assert {k: rows[k]["status"] for k in ROWS} == dict.fromkeys(ROWS, cs.PASS)
    assert rows[cs.ATTRS_ROW]["observed"] == "1 listed source(s), every document"
    assert tcs.by_status(list(rows.values()), cs.FAIL) == []


def test_a_legacy_sidecar_passes_unless_the_release_profile_asks(tmp_path):
    tcs.write_shard(tmp_path)  # no lineage columns: the rows are what they were
    assert not set(ROWS) & set(rows_of(tmp_path))
    row = rows_of(tmp_path, required=True)[cs.LINEAGE_ROW]
    assert row["status"] == cs.FAIL and "legacy" in row["observed"]


@pytest.mark.parametrize("change,text", [
    ({"lineage_version": [2] * N}, "lineage_version is not 1"),
    ({"source_file": ["", "b", "c"]}, "source_file"),
    ({"source_row": [0, -1, 2]}, "source_row"),
    ({"source_element": [None, -3, None]}, "source_element"),
    ({"source_id": [5, 6, 7]}, "source_id is not null or a text"),
    ({"source_attrs": ["[1]", "{}", "{}"]}, "not the JSON of an object in 1"),
    ({"source_attrs": ["{nope", "{}", "{}"]}, "not the JSON of an object in 1"),
    ({"source_family": None}, "no source_family"),
], ids=["version", "file", "row", "element", "id", "attrs-list", "attrs-json", "no-family-column"])
def test_a_malformed_lineage_column_fails_with_or_without_the_profile(tmp_path, change, text):
    shard(tmp_path, **change)
    for required in (False, True):
        row = rows_of(tmp_path, required)[cs.LINEAGE_ROW]
        assert row["status"] == cs.FAIL and text in row["observed"], row


@pytest.mark.parametrize("change,check,text", [
    ({"source_row": [0, None, 2]}, cs.SOURCE_ROW, "1 without one"),
    ({"source_family": [OPC, None, OPC]}, cs.SOURCE_ROW, "1 without one"),
    ({"source_attrs": ['{"license": "mit"}'] * N}, cs.ATTRS_ROW, f"{OPC}: 3 document(s)"),
    ({"source_attrs": [None, '{"lang": "go"}', None]}, cs.ATTRS_ROW, f"{OPC}: 2 document(s)"),
], ids=["no-row", "no-family", "attribute-missing", "no-attrs"])
def test_the_release_profile_needs_the_source_and_its_attributes(tmp_path, change, check, text):
    shard(tmp_path, **change)
    rows = rows_of(tmp_path)  # without the profile: well formed, and nothing more is asked
    assert rows[cs.LINEAGE_ROW]["status"] == cs.PASS and check not in rows
    row = rows_of(tmp_path, required=True)[check]
    assert row["status"] == cs.FAIL and text in row["observed"], row


def test_a_source_the_profile_does_not_list_needs_no_attributes(tmp_path):
    shard(tmp_path, source_family=["o/d"] * N, source_attrs=[None] * N)
    row = rows_of(tmp_path, required=True)[cs.ATTRS_ROW]
    assert row["status"] == cs.PASS and row["observed"] == "no document of a source the profile lists"


@pytest.fixture(scope="module")
def vs():
    sys.path.insert(0, str(SHARDS))
    import verify_shards
    return verify_shards


def test_the_profile_is_verify_shards_own(vs):
    assert cs.release_profile() == {"LINEAGE_VERSION": vs.LINEAGE_VERSION, "LINEAGE_COLUMNS": vs.LINEAGE_COLUMNS,
                                    "REQUIRED_ATTRS": vs.REQUIRED_ATTRS}


CASES = [{}, {"lineage_version": [2] * N}, {"source_file": ["", "b", "c"]}, {"source_row": [0, -1, 2]}, {"source_id": [5, 6, 7]},
         {"source_attrs": ["[1]", "{}", "{}"]}, {"source_attrs": ["{nope", "{}", "{}"]}, {"source_family": None},
         {"source_row": [0, None, 2]}, {"source_attrs": ['{"license": "mit"}'] * N}, {"source_attrs": [None] * N},
         {"source_family": ["o/d"] * N, "source_attrs": [None] * N}, {"lineage_version": None, "source_file": None, "source_row": None,
         "source_element": None, "source_id": None, "source_attrs": None, "source_family": None}]


@pytest.mark.parametrize("required", [False, True])
@pytest.mark.parametrize("change", CASES, ids=[f"case{i}" for i in range(len(CASES))])
def test_the_auditor_and_the_writers_check_agree(vs, change, required):
    """verify_shards.lineage_problems finds a problem exactly when one of the auditor's lineage rows fails."""
    t = sidecar(**change)
    writer = vs.lineage_problems(t, required) == []
    auditor = all(ok for _, ok, _, _ in cs.lineage_rows(t, required))
    assert writer == auditor, (vs.lineage_problems(t, required), cs.lineage_rows(t, required))


@pytest.mark.parametrize("source,text", [
    ("LINEAGE_VERSION = 1\nLINEAGE_COLUMNS = ('a',)\n", "assigns no REQUIRED_ATTRS"),
    ("LINEAGE_VERSION = 1\nLINEAGE_COLUMNS = ('a',)\nREQUIRED_ATTRS = dict(a=1)\n", "REQUIRED_ATTRS in verify_shards.py is not a literal"),
    ("LINEAGE_VERSION = (\n", "cannot read the release profile"),
])
def test_a_profile_that_cannot_be_read_fails_the_row(tmp_path, source, text):
    profile = tmp_path / "verify_shards.py"
    profile.write_text(source, encoding="utf-8")
    ((name, ok, _, observed),) = cs.lineage_rows(sidecar(), False, profile)
    assert name == cs.LINEAGE_ROW and ok is False and text in observed, observed


@pytest.mark.parametrize("main", [cs.main, cds.main], ids=["check_shard", "check_dictionary_shard"])
def test_the_command_line_takes_require_lineage(tmp_path, main):
    good, legacy = tmp_path / "good", tmp_path / "legacy"
    good.mkdir()
    legacy.mkdir()
    shard(good)
    tcs.write_shard(legacy)
    assert main([str(good), tcs.SID, "--require-lineage"]) == 0
    assert main([str(legacy), tcs.SID]) == 0
    assert main([str(legacy), tcs.SID, "--require-lineage"]) == 1


# --- the real writer: shards of general_to_part_v1's stack-v3 rows, as test_streaming_provenance writes them ------------------------
sys.path.insert(0, str(SHARDS / "tests"))
tsp = pytest.importorskip("test_streaming_provenance")
from test_streaming_provenance import cfg, dictionary, run, table  # noqa: E402,F401  (fixtures; `table` writes its pack table)


@pytest.mark.parametrize("drop", [(), ("license_type",)], ids=["whole", "license_type-dropped"])
def test_the_writers_shards_pass_or_fail_as_its_own_check_does(tmp_path, cfg, table, dictionary, drop):
    """The writer without --require-lineage writes the shard either way; the auditor with --require-lineage then fails exactly the
    shard that the writer's own --require-lineage refuses (stack-v3's REQUIRED_ATTRS include license_type)."""
    docs = tsp.convert_stack(tmp_path, drop=drop)
    work = tmp_path / "work" / "pk-b-00000"
    tsp.stream_part(work, cfg, "train", "pk-b/part-00000.parquet", docs)
    out = tmp_path / "02-shards"
    assert tsp.shards(work, cfg, table, out, dictionary) == 0
    rows = {r["check"]: r for r in cs.run_checks(out, "pk-b-train-000000", require_lineage=True)}
    assert rows[cs.LINEAGE_ROW]["status"] == rows[cs.SOURCE_ROW]["status"] == cs.PASS
    if drop:
        assert rows[cs.ATTRS_ROW]["status"] == cs.FAIL and rows[cs.ATTRS_ROW]["observed"] == f"{tsp.STACK}: 2 document(s)"
        again = tmp_path / "02-shards-profile"
        assert tsp.shards(work, cfg, table, again, dictionary, "--require-lineage") != 0
    else:
        assert rows[cs.ATTRS_ROW]["status"] == cs.PASS and rows[cs.ATTRS_ROW]["observed"] == "1 listed source(s), every document"
