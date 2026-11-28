"""Tests for ke2/names_en.py (R4, English names): the name filter, the queries, one type per item, the retry, the csv.
No network: fetch() is tested with a stand-in for urlopen."""
import csv
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import names_en as ne  # noqa: E402


def binding(qid, label, sl):
    return {"item": {"value": f"http://www.wikidata.org/entity/{qid}"}, "label": {"value": label}, "sl": {"value": str(sl)}}


@pytest.mark.parametrize("label, kept", [
    ("Barack Obama", "Barack Obama"),
    ("  Real   Madrid Club de Fútbol ", "Real Madrid Club de Fútbol"),
    ("Écija", "Écija"),
    ("eBay", "eBay"),
    ("Washington, D.C.", "Washington, D.C."),
    ("investment bank", None),   # a class label, not a name
    ("東京", None),               # not Latin script
    ("Москва", None),
    ("X", None),                 # too short
    ("A" * 81, None),            # too long
    ("Foo; Bar", None),          # a character outside the allowed set
    ("Łódź", "Łódź"),            # capitals and letters from Latin Extended-A
    ("Žilina", "Žilina"),
    ("Ōita", "Ōita"),
    ("Ştefan", "Ştefan"),
    ("Lập Thạch", "Lập Thạch"),  # Latin Extended Additional
    ("Ərəb", "Ərəb"),            # schwa (IPA block)
    ("Kaʻu", "Kaʻu"),            # okina
    ("Café Rouge", "Café Rouge"),  # NFC
    ("1. FC Köln", "1. FC Köln"),
    ("history of Solidarity", None),     # the first word is not a name
    ("x × y", None),
    ("Wikipedia:List of articles", None),
    ("Ra\u094dm", None),              # a combining mark from another script (Devanagari virama)
    ("Fi\ufb01 Lake", None),          # a compatibility character (the fi ligature)
    ("\u01c5ubrovnik", None),       # a compatibility digraph (NFKC would fold it)
    ("Bara\u0301k", "Bar\u00e1k"),      # a Latin combining accent, composed by NFC
])
def test_keep_name(label, kept):
    assert ne.keep_name(label) == kept


def test_rows_from_gives_the_columns_r4_asks_for_and_drops_non_latin_labels():
    rows = ne.rows_from([binding("Q76", "Barack Obama", 343), binding("Q1490", "東京", 300)], "person", "well-known")
    assert rows == [{"name": "Barack Obama", "lang": "en", "script": "Latn", "type": "person", "source": "wikidata:Q76",
                     "licence": "CC0-1.0", "sitelinks": 343, "tier": "well-known"}]


def test_an_item_two_types_return_is_kept_under_the_first_type():
    place = ne.rows_from([binding("Q90", "Paris", 400)], "place", "well-known")
    org = ne.rows_from([binding("Q90", "Paris", 400), binding("Q7159", "African Union", 181)], "organisation", "well-known")
    for rows in (org + place, place + org):
        out = ne.dedupe_and_sort(rows)
        assert [(r["name"], r["type"]) for r in out] == [("African Union", "organisation"), ("Paris", "place")]


def test_one_row_per_name_and_type_the_most_sitelinks_then_the_lower_qid_wins():
    rows = ne.rows_from([binding("Q500", "Springfield", 20), binding("Q400", "Springfield", 90),
                         binding("Q300", "Springfield", 90)], "place", "well-known")
    for order in (rows, rows[::-1], rows[1:] + rows[:1]):
        out = ne.dedupe_and_sort(order)
        assert len(out) == 1 and out[0]["source"] == "wikidata:Q300" and out[0]["sitelinks"] == 90


def test_sorted_by_type_tier_sitelinks_then_name():
    rows = (ne.rows_from([binding("Q1", "Bea", 9), binding("Q2", "Abe", 9)], "person", "less-known")
            + ne.rows_from([binding("Q3", "Cy", 50), binding("Q4", "Di", 70)], "person", "well-known")
            + ne.rows_from([binding("Q5", "Ed", 99)], "organisation", "well-known"))
    assert [r["name"] for r in ne.dedupe_and_sort(rows)] == ["Ed", "Di", "Cy", "Abe", "Bea"]


def test_queries():
    person = ne.query(ne.TYPES["person"], "well-known", 10)
    assert "?item wdt:P31 ?class" in person and "wd:Q5" in person and "FILTER NOT EXISTS" not in person
    assert "ORDER BY DESC(?sl) ?item LIMIT 10" in person
    org = ne.query(ne.TYPES["organisation"], "less-known", 7)
    assert "?item wdt:P31/wdt:P279* ?class" in org and "wd:Q43229" not in org
    assert "FILTER NOT EXISTS" in org and all(f"wd:{c}" in org.split("FILTER NOT EXISTS")[1] for c in ("Q5",) + ne.PLACE_CLASSES)
    assert "FILTER(?sl >= 5 && ?sl <= 10)" in org and "ORDER BY MD5(STR(?item)) ?item LIMIT 7" in org
    assert all(f"wd:{c}" in org for c in ("Q811979", "Q3917681", "Q640506", "Q17524420")) and "wd:Q2003221" not in org
    place = ne.query(ne.TYPES["place"], "well-known", 3)
    assert "FILTER NOT EXISTS { VALUES ?not { wd:Q5 wd:Q192350 wd:Q15217609 wd:Q245016 }" in place


class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


def fake_urlopen(script):
    """urlopen that answers from script: an int is that HTTP error, a list is the result rows."""
    calls = []

    def urlopen(req, timeout):
        calls.append(req.full_url)
        step = script[len(calls) - 1]
        if isinstance(step, int):
            raise urllib.error.HTTPError(req.full_url, step, "error", {}, None)
        return FakeResponse(json.dumps({"results": {"bindings": step}}).encode())
    return urlopen, calls


def test_fetch_retries_a_busy_endpoint(monkeypatch):
    urlopen, calls = fake_urlopen([429, 504, [binding("Q76", "Barack Obama", 343)]])
    monkeypatch.setattr(ne.urllib.request, "urlopen", urlopen)
    waits = []
    rows = ne.fetch("SELECT 1", tries=4, wait=5, sleep=waits.append)
    assert len(rows) == 1 and len(calls) == 3 and waits == [5, 10]


def test_fetch_does_not_retry_a_bad_query_and_stops_after_the_last_try(monkeypatch):
    urlopen, calls = fake_urlopen([400])
    monkeypatch.setattr(ne.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        ne.fetch("bad", sleep=lambda s: None)
    assert len(calls) == 1
    urlopen, calls = fake_urlopen([429, 429, 429])
    monkeypatch.setattr(ne.urllib.request, "urlopen", urlopen)
    with pytest.raises(urllib.error.HTTPError):
        ne.fetch("busy", tries=3, sleep=lambda s: None)
    assert len(calls) == 3


def test_endpoint_snapshot_records_the_copy_or_the_error(monkeypatch):
    def ok(req, timeout):
        assert req.full_url.endswith("?cmd=stats")
        return FakeResponse(json.dumps({"name-index": "Complete Wikidata, dump of 10.08.2026", "git-hash-index": "ed5"}).encode())
    monkeypatch.setattr(ne.urllib.request, "urlopen", ok)
    assert ne.endpoint_snapshot() == {"name_index": "Complete Wikidata, dump of 10.08.2026", "git_hash_index": "ed5"}

    def down(req, timeout):
        raise urllib.error.URLError("no route")
    monkeypatch.setattr(ne.urllib.request, "urlopen", down)
    assert ne.endpoint_snapshot() == {"error": "URLError: <urlopen error no route>"}


def test_csv_quotes_a_name_with_a_comma_and_reads_back():
    rows = ne.dedupe_and_sort(ne.rows_from([binding("Q61", "Washington, D.C.", 300)], "place", "well-known"))
    text = ne.to_csv(rows)
    assert text.splitlines()[0] == "name,lang,script,type,source,licence,sitelinks,tier"
    back = list(csv.DictReader(io.StringIO(text)))
    assert back[0]["name"] == "Washington, D.C." and back[0]["licence"] == "CC0-1.0"


def test_out_must_be_inside_the_repository_out_folder(tmp_path):
    with pytest.raises(SystemExit, match="inside the repository's out/"):
        ne.main(["--out", str(tmp_path / "elsewhere")])


def test_main_writes_the_csv_and_summary(monkeypatch):
    answers = {"person": [binding("Q76", "Barack Obama", 343)],
               "place": [binding("Q90", "Paris", 400), binding("Q1490", "東京", 300)],
               "organisation": [binding("Q7159", "African Union", 181)]}

    def fake_fetch(q):
        for typ, spec in ne.TYPES.items():
            if "VALUES ?class { " + " ".join("wd:" + c for c in spec["classes"]) + " }" in q:
                return answers[typ] if "DESC(?sl)" in q else []
        raise AssertionError("unknown query")
    monkeypatch.setattr(ne, "fetch", fake_fetch)
    monkeypatch.setattr(ne, "endpoint_snapshot", lambda: {"name_index": "test"})
    monkeypatch.setattr(ne.time, "sleep", lambda s: None)
    out_root = ne.REPO / "out"
    made_root = not out_root.exists()
    out = out_root / "test_names_en_main"
    try:
        ne.main(["--out", str(out), "--per-tier", "5"])
        back = list(csv.DictReader(io.StringIO((out / "names_en.csv").read_text(encoding="utf-8"))))
        assert [(r["name"], r["type"]) for r in back] == [("African Union", "organisation"), ("Barack Obama", "person"),
                                                         ("Paris", "place")]
        summary = json.loads((out / "r4_summary.json").read_text(encoding="utf-8"))
        assert summary["rows"] == 3 and summary["endpoint_snapshot"] == {"name_index": "test"}
        assert len(summary["queries"]) == 6
        assert (summary["queries"][2]["rows_returned"], summary["queries"][2]["rows_kept"]) == (2, 1)
    finally:
        for f in out.glob("*"):
            f.unlink()
        if out.exists():
            out.rmdir()
        if made_root and out_root.exists() and not any(out_root.iterdir()):
            out_root.rmdir()
