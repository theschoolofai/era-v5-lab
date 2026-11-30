"""Tests of reproduce.py.

    python -m pytest test_reproduce.py -q
"""
import json, sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import reproduce as r  # noqa: E402


def write(folder: Path, fmt: str, task: str, accs, key="acc", filters=("none",)):
    d = folder / fmt
    d.mkdir(parents=True, exist_ok=True)
    lines = [json.dumps({"task": task, "doc_id": f"{task}/{i}", "filter": f, key: a})
             for f in filters for i, a in enumerate(accs)]
    (d / f"{task}.samples.jsonl").write_text("\n".join(lines) + "\n")
    return d / f"{task}.samples.jsonl"


def run(tmp_path, fmt="bf16", out=None):
    args = ["--this", str(tmp_path / "run"), "--committed", str(tmp_path / "repo"), "--formats", fmt, "--what", "test"]
    return r.main(args + (["--out", str(out)] if out else []))


def test_identical_files(tmp_path):
    for side in ("run", "repo"):
        write(tmp_path / side, "bf16", "belebele_hin_Deva", [1.0, 0.0])
        write(tmp_path / side, "bf16", "arc_challenge", [0.0, 1.0], key="acc_norm")
        write(tmp_path / side, "bf16", "mmlu", [1.0, 0.0, 1.0])
    out = tmp_path / "rep.json"
    assert run(tmp_path, out=out) == 0
    rec = json.loads(out.read_text())
    assert rec["what"] == "test"
    assert [x["task"] for x in rec["rows"]] == ["mmlu", "arc_challenge", "belebele_hin_Deva"]   # paired.py's order
    assert all(x["identical"] == x["items_this_run"] == x["items_committed"] and x["same_bytes"] for x in rec["rows"])
    assert not any("duplicated_keys" in x for x in rec["rows"])


def test_one_changed_item_and_one_missing(tmp_path):
    write(tmp_path / "run", "Q8_0", "mmlu", [1.0, 1.0, 1.0])
    write(tmp_path / "repo", "Q8_0", "mmlu", [1.0, 0.0, 1.0, 0.0])
    (row,) = r.compare(tmp_path / "run", tmp_path / "repo", ["Q8_0"])
    assert (row["items_this_run"], row["items_committed"], row["identical"], row["same_bytes"]) == (3, 4, 2, False)
    assert run(tmp_path, "Q8_0") == 1


def test_a_rerun_that_is_a_subset_of_the_committed_rows_fails(tmp_path):
    write(tmp_path / "run", "bf16", "mmlu", [1.0, 0.0])
    write(tmp_path / "repo", "bf16", "mmlu", [1.0, 0.0, 1.0])
    assert run(tmp_path) == 1


def test_same_rows_different_bytes_is_still_identical(tmp_path):
    write(tmp_path / "run", "bf16", "mmlu", [1.0, 0.0])
    p = write(tmp_path / "repo", "bf16", "mmlu", [1.0, 0.0])
    p.write_text("\n".join(reversed(p.read_text().splitlines())) + "\n")          # same rows, other order
    (row,) = r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])
    assert row["identical"] == 2 and not row["same_bytes"]
    assert run(tmp_path) == 0


def test_a_duplicated_line_fails(tmp_path):
    write(tmp_path / "repo", "bf16", "mmlu", [1.0, 0.0])
    p = write(tmp_path / "run", "bf16", "mmlu", [1.0, 0.0])
    p.write_text(p.read_text() + json.dumps({"task": "mmlu", "doc_id": "mmlu/0", "filter": "none", "acc": 1.0}) + "\n")
    (row,) = r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])
    assert row["items_this_run"] == 3 and row["duplicated_keys"] == 1
    assert run(tmp_path) == 1


def test_the_filter_is_part_of_the_key(tmp_path):
    write(tmp_path / "run", "bf16", "gsm8k", [1.0, 0.0], filters=("strict", "flexible"))
    p = write(tmp_path / "repo", "bf16", "gsm8k", [1.0, 0.0], filters=("strict", "flexible"))
    lines = p.read_text().splitlines()
    lines[2] = lines[2].replace('"acc": 1.0', '"acc": 0.0')                         # flexible/0 differs
    p.write_text("\n".join(lines) + "\n")
    (row,) = r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])
    assert (row["items_this_run"], row["identical"]) == (4, 3)


def test_a_task_on_one_side_only_fails(tmp_path):
    for side in ("run", "repo"):
        write(tmp_path / side, "bf16", "mmlu", [1.0])
    write(tmp_path / "repo", "bf16", "arc_challenge", [1.0], key="acc_norm")
    rows = r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])
    arc = next(x for x in rows if x["task"] == "arc_challenge")
    assert (arc["items_this_run"], arc["items_committed"], arc["sha256_this_run"]) == (0, 1, None)
    assert run(tmp_path) == 1
    (tmp_path / "repo" / "bf16" / "arc_challenge.samples.jsonl").unlink()            # now on the rerun's side only
    write(tmp_path / "run", "bf16", "arc_challenge", [1.0], key="acc_norm")
    arc = next(x for x in r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"]) if x["task"] == "arc_challenge")
    assert (arc["items_this_run"], arc["items_committed"], arc["sha256_committed"], arc["same_bytes"]) == (1, 0, None, False)
    assert run(tmp_path) == 1


def test_a_task_outside_the_order_on_one_side_and_a_committed_duplicate(tmp_path):
    for side in ("run", "repo"):
        write(tmp_path / side, "bf16", "mmlu", [1.0])
    write(tmp_path / "run", "bf16", "hellaswag", [1.0], key="acc_norm")             # not in ORDER, rerun side only
    p = write(tmp_path / "repo", "bf16", "arc_challenge", [1.0, 0.0], key="acc_norm")
    write(tmp_path / "run", "bf16", "arc_challenge", [1.0, 0.0], key="acc_norm")
    p.write_text(p.read_text() + p.read_text().splitlines()[0] + "\n")               # duplicate on the committed side
    rows = {x["task"]: x for x in r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])}
    assert list(rows) == ["mmlu", "arc_challenge", "hellaswag"]
    assert (rows["hellaswag"]["items_this_run"], rows["hellaswag"]["items_committed"]) == (1, 0)
    assert rows["arc_challenge"]["duplicated_keys"] == 1 and rows["arc_challenge"]["items_committed"] == 3
    assert run(tmp_path) == 1


def test_milu_comes_before_belebele_in_paired_py_order():
    assert r.ORDER.index("milu_Bengali") < r.ORDER.index("belebele_kan_Knda")
    assert r.ORDER[-5:] == [f"belebele_{x}" for x in ("kan_Knda", "hin_Deva", "tel_Telu", "tam_Taml", "ben_Beng")]


def test_no_shared_task_or_no_format_is_an_error(tmp_path):
    write(tmp_path / "run", "bf16", "mmlu", [1.0])
    write(tmp_path / "repo", "bf16", "arc_challenge", [1.0])
    with pytest.raises(SystemExit, match="no task file"):
        r.compare(tmp_path / "run", tmp_path / "repo", ["bf16"])
    with pytest.raises(SystemExit, match="no format"):
        run(tmp_path, ",")
