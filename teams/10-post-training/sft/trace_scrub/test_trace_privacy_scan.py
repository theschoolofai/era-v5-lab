import gzip, json, pathlib, sys
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import trace_privacy_scan as t

AT = chr(64)   # the e-mail separator is built at run time so no address-shaped text sits in this file


def counts(text):
    c = {}; t.scan_text(text, c); return c


def test_finds_emails_keys_paths_and_ips_without_returning_the_text():
    c = counts('mail a.b' + AT + 'corp.example.io key sk-ant-' + "x" * 30 + ' path /Users/jane/project/x.py ip 8.8.8.8 token ghp_' + "A" * 36)
    assert c["email"] == 1 and c["key_sk"] == 1 and c["home_path"] == 1 and c["public_ipv4"] == 1 and c["key_github"] == 1
    assert all(isinstance(v, int) for v in c.values())


def test_ignores_service_accounts_private_ips_and_short_tokens():
    c = counts("/home/runner/work /home/user/x 192.168.1.4 10.0.0.2 127.0.0.1 sk-short bearer abc")
    assert c == {}


def test_scan_file_reads_jsonl_and_gz(tmp_path):
    p = tmp_path / "a.jsonl"; p.write_text(json.dumps({"x": "me" + AT + "site.org"}) + "\n" + json.dumps({"x": "clean"}) + "\n")
    g = tmp_path / "b.jsonl.gz"; g.write_bytes(gzip.compress(p.read_bytes()))
    assert t.scan_file(p) == {"file": "a.jsonl", "rows": 2, "counts": {"email": 1}}
    assert t.scan_file(g)["counts"] == {"email": 1}


def test_json_escapes_do_not_make_decorators_look_like_emails(tmp_path):
    p = tmp_path / "d.jsonl"
    p.write_text(json.dumps({"t": "line\n@app.command\n@pytest.fixture\nmail me jo" + AT + "site.org"}) + "\n")
    assert t.scan_file(p)["counts"] == {"email": 1}
