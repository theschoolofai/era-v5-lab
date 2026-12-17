import json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import scrub_traces as s

AT = chr(64)   # built at run time so no address-shaped text sits in this file
import trace_privacy_scan as scan


def run(tmp_path, rows):
    src = tmp_path / "in.jsonl"; src.write_text("".join(json.dumps(r) + "\n" for r in rows))
    out = tmp_path / "out.jsonl"
    return s.scrub_file(src, out), [json.loads(l) for l in out.read_text().splitlines()], out


def test_replaces_emails_and_home_names_keeps_the_rest(tmp_path):
    st, rows, out = run(tmp_path, [{"t": "mail jane" + AT + "corp.com cd /Users/jane/proj and C:\\Users\\Bob Lee\\x run ls"}])
    assert rows[0]["t"] == "mail user@example.com cd /Users/user/proj and C:\\Users\\user\\x run ls"
    assert st["emails_replaced"] == 1 and st["paths_replaced"] == 2 and st["rows_kept"] == 1


def test_a_row_with_a_secret_is_dropped_whole(tmp_path):
    st, rows, _ = run(tmp_path, [{"t": "key sk-ant-" + "a" * 40}, {"t": "fine"}])
    assert st["dropped_secret"] == 1 and st["rows_kept"] == 1 and rows == [{"t": "fine"}]


def test_output_rescans_clean(tmp_path):
    _, _, out = run(tmp_path, [{"t": "a" + AT + "b.org /home/maria/x 8.8.8.8"}, {"t": "/Users/john/p x" + AT + "y.io"}])
    c = scan.scan_file(out)["counts"]
    assert c.get("email", 0) == 0 and c.get("home_path", 0) == 0     # only the public IP is left; the scrub does not touch it
