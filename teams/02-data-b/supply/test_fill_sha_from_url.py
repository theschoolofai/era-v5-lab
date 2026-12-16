import hashlib, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import fill_sha_from_url as f

DATA = b"hello hplt"
SHA = hashlib.sha256(DATA).hexdigest()


def row(**kw):
    r = {"pack_id": "p", "path": "a.zst", "bytes": str(len(DATA)), "sha256": "", "url": "https://data.hplt-project.org/x/a.zst"}
    r.update(kw)
    return r


def test_fills_a_blank_off_hub_row_from_the_hasher():
    rows = [row()]
    assert f.fill(rows, None, lambda url: (SHA, len(DATA))) == (1, []) and rows[0]["sha256"] == SHA


def test_fills_from_a_results_table():
    rows = [row()]
    assert f.fill(rows, {"a.zst": (SHA, str(len(DATA)))})[0] == 1 and rows[0]["sha256"] == SHA


def test_a_size_mismatch_leaves_the_row_blank():
    rows = [row()]
    changed, notes = f.fill(rows, {"a.zst": (SHA, "999")})
    assert changed == 0 and rows[0]["sha256"] == "" and "left blank" in notes[0]


def test_hub_rows_and_filled_rows_are_never_touched():
    hub, done = row(url="https://huggingface.co/datasets/x/resolve/r/a"), row(sha256="b" * 64)
    assert f.fill([hub, done], None, lambda u: (SHA, len(DATA)))[0] == 0 and hub["sha256"] == "" and done["sha256"] == "b" * 64
