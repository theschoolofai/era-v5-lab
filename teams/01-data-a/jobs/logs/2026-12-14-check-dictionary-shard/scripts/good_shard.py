"""Audit a good dictionary shard from the tests (test_check_dictionary_shard.write_dictionary_shard) and print the counts
of its rows and its FAIL rows. Run from the root of a tree, e.g. a copy of #2002's head with this change's files:
    python3 -I <this folder>/good_shard.py
"""
import importlib.util
import tempfile
from pathlib import Path

spec = importlib.util.spec_from_file_location("t", Path("teams/01-data-a/tests/audit/test_check_dictionary_shard.py"))
t = importlib.util.module_from_spec(spec)
spec.loader.exec_module(t)
shard = t.write_dictionary_shard(Path(tempfile.mkdtemp()) / "shard")
rows = t.cds.run_checks(shard, t.SID, special_ids=t.LOW_SPECIALS, expect_dataset_version="test")
print(t.cs.tally(rows), "FAIL:", t.by_status(rows, t.cs.FAIL))
