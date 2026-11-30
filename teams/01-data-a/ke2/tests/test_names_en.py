"""Tests for ke2/names_en.py (R4, English names): the name filter, the queries, one type per item, the retry, the csv.
No network: fetch() is tested with a stand-in for urlopen."""
import csv
import hashlib
import io
import json
import re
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
    assert "FILTER NOT EXISTS { VALUES ?not { wd:Q5 wd:Q192350 wd:Q15217609 wd:Q245016 " in place


def test_built_structure_is_not_a_place_class_and_structure_classes_are_excluded_from_places():
    place = ne.query(ne.TYPES["place"], "well-known", 3)
    values = place.split("VALUES ?class { ")[1].split(" }")[0]
    excluded = place.split("VALUES ?not { ")[1].split(" }")[0]
    assert "Q811979" not in values and values == "wd:Q486972 wd:Q6256 wd:Q56061"
    # TSAI's classes on #1013 (building, road, dam, museum, railway station) and rjvim's list (airport, station,
    # mosque, abbey, highway, religious building, monument, tower)
    for qid in ("Q41176", "Q34442", "Q12323", "Q33506", "Q55488", "Q12819564", "Q1248784", "Q24398318", "Q32815",
                "Q160742", "Q269949", "Q4989906", "Q12518"):
        assert f"wd:{qid}" in excluded, qid
    assert "wd:Q1492823" in excluded and ne.ECCLESIASTICAL_DISTRICT == "Q1492823"   # dioceses and eparchies
    assert set(ne.STRUCTURE_CLASSES) <= set(ne.NOT_PLACE) and len(set(ne.NOT_PLACE)) == len(ne.NOT_PLACE)


def test_organisation_query_still_excludes_built_structure_so_the_list_does_not_change():
    org = ne.query(ne.TYPES["organisation"], "well-known", 3)
    assert "wd:Q811979" in org.split("VALUES ?not { ")[1].split(" }")[0]
    assert ne.NOT_ORG[:5] == ("Q5", "Q486972", "Q6256", "Q56061", "Q811979")


def test_only_the_person_query_asks_for_the_english_description():
    person = ne.query(ne.TYPES["person"], "less-known", 5)
    assert "SELECT DISTINCT ?item ?label ?sl ?desc" in person
    assert 'OPTIONAL { ?item schema:description ?desc . FILTER(LANG(?desc) = "en") }' in person
    for typ in ("place", "organisation"):
        assert "schema:" not in ne.query(ne.TYPES[typ], "less-known", 5)


@pytest.mark.parametrize("description, hit", [
    ("American gangster", True), ("Italian-American mobster and crime boss", True), ("Serial killer", True),
    ("murder victim", True), ("victims of crime", True), ("Colombian drug lord and convicted criminal", True),
    ("Russian terrorist", True), ("Sicilian Mafia boss", True), ("assassin of a king", True),
    ("Convicted rapist", True), ("American murderers", True),                 # any case, plural s
    ("American singer", False), ("footballer", False), ("Dutch diarist", False),
    ("killers' lawyer", True),
    ("Colombian politician and drug lord", True), ("Mexican drug lords", True), ("DRUG  TRAFFICKER", True),   # phrases
    ("Drug kingpin (1950-2000)", True), ("Peruvian drug-lord", False),
    ("Hungarian thief", True), ("Thieves' guild leader", True), ("cat thieves", True), ("sex offender", True),
    ("registered Sex Offenders", True), ("American politician and sex  offender", True), ("sex worker", False),
    ("offender", False), ("thievery expert", False), ("thiefdom", False),
    ("drug", False), ("lord of the manor", False), ("anti-drug campaigner", False), ("drug traffickers' lawyer", True),
    ("drugs lord", False), ("kingpin of bowling", False), ("pharmacist who developed a drug", False),
    ("mafiosi", False), ("criminology professor", False), ("victimless crime researcher", False),   # whole words only
    ("assassination of a prime minister", False), ("antiterrorist unit", False), ("overkill designer", False),
    ("", False), (None, False),
])
def test_screen_person_matches_whole_words_case_insensitively(description, hit):
    assert ne.screen_person(description) is hit


def test_crime_words_are_the_list_of_1013():
    assert set(ne.CRIME_WORDS) == {"terrorist", "gangster", "mobster", "mafia", "murderer", "killer", "assassin", "rapist",
                                   "convicted", "criminal", "victim", "drug lord", "drug trafficker", "drug kingpin", "thief",
                                   "sex offender"}


def with_desc(b, desc):
    return {**b, "desc": {"value": desc}}


def test_people_are_screened_in_both_tiers_and_logged_by_id_and_reason_only():
    for tier in ("well-known", "less-known"):
        log = ne.new_log()
        got = ne.rows_from([with_desc(binding("Q1", "Al Example", 99), "American gangster"),
                            with_desc(binding("Q2", "Bea Example", 98), "American singer"),
                            binding("Q3", "Cy Example", 97),                                  # no description: stays
                            with_desc(binding("Q4", "Di Example", 96), "victim of a murder")], "person", tier, log)
        assert [r["source"] for r in got] == ["wikidata:Q2", "wikidata:Q3"]
        assert log["dropped"] == [{"source": "wikidata:Q1", "type": "person", "tier": tier, "reason": ne.REASON_CRIME},
                                  {"source": "wikidata:Q4", "type": "person", "tier": tier, "reason": ne.REASON_CRIME}]
        key = f"person/{tier}"
        assert log["screened"] == {key: 4} and log["no_description"] == {key: 1}


def test_an_item_with_two_descriptions_is_dropped_if_either_matches_and_logged_once():
    """QLever's live copy can return one item twice (two English descriptions, two sitelink counts)."""
    log = ne.new_log()
    got = ne.rows_from([with_desc(binding("Q1", "Al Example", 99), "American actor"),
                        with_desc(binding("Q1", "Al Example", 97), "American gangster"),
                        with_desc(binding("Q2", "Bea Example", 98), "American singer"),
                        with_desc(binding("Q2", "Bea Example", 98), "singer (1950-)")], "person", "well-known", log)
    assert [r["source"] for r in got] == ["wikidata:Q2", "wikidata:Q2"]
    assert log["dropped"] == [{"source": "wikidata:Q1", "type": "person", "tier": "well-known", "reason": ne.REASON_CRIME}]
    assert log["screened"] == {"person/well-known": 2} and log["no_description"] == {"person/well-known": 0}
    assert len(ne.dedupe_and_sort(got)) == 1


def test_a_description_is_not_screened_for_places_and_organisations():
    log = ne.new_log()
    got = ne.rows_from([with_desc(binding("Q9", "Murder Hill", 50), "victim of a hill")], "place", "well-known", log)
    assert len(got) == 1 and log["dropped"] == [] and log["screened"] == {}


@pytest.mark.parametrize("label", ["S.L. Benfica (roller hockey)", "Citibank (Hong Kong)", "Lishuiqiao Nan (S) station",
                                   "Persian embassy to Europe (1599\u20131602)", "Cocos (Keeling) Islands",
                                   "Halle (Saale)", "Communist Party of India (Marxist)", "Broken )", "(Broken"])
def test_a_label_with_a_bracket_is_dropped_not_stripped(label):
    assert ne.keep_name(label) is None
    log = ne.new_log()
    got = ne.rows_from([binding("Q7", label, 20)], "organisation", "less-known", log)
    assert got == []
    assert log["dropped"] == [{"source": "wikidata:Q7", "type": "organisation", "tier": "less-known",
                               "reason": ne.REASON_BRACKET}]
    assert "(" not in ne.PUNCT and ")" not in ne.PUNCT


def test_a_label_that_fails_the_name_filter_anyway_is_not_logged_as_bracketed():
    log = ne.new_log()
    assert ne.rows_from([binding("Q8", "\u6771\u4eac (Tokyo)", 20), binding("Q6", "investment bank (a)", 20)],
                        "organisation", "well-known", log) == []
    assert log["dropped"] == []


def test_the_drop_log_has_no_name_or_description_column_and_sorts_by_type_tier_id():
    dropped = [{"source": "wikidata:Q20", "type": "place", "tier": "less-known", "reason": ne.REASON_BRACKET},
               {"source": "wikidata:Q3", "type": "person", "tier": "less-known", "reason": ne.REASON_CRIME},
               {"source": "wikidata:Q100", "type": "person", "tier": "well-known", "reason": ne.REASON_CRIME},
               {"source": "wikidata:Q2", "type": "person", "tier": "less-known", "reason": ne.REASON_BRACKET}]
    text = ne.dropped_to_csv(dropped)
    assert text.splitlines()[0] == "source,type,tier,reason"
    assert [r["source"] for r in csv.DictReader(io.StringIO(text))] == ["wikidata:Q100", "wikidata:Q2", "wikidata:Q3",
                                                                       "wikidata:Q20"]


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
        assert (out / "names_en_dropped.csv").read_text(encoding="utf-8") == "source,type,tier,reason\n"
        assert summary["dropped"]["rows"] == 0 and summary["people_screen"]["patterns"] == list(ne.CRIME_WORDS)
        assert (summary["queries"][2]["rows_returned"], summary["queries"][2]["rows_kept"]) == (2, 1)
    finally:
        for f in out.glob("*"):
            f.unlink()
        if out.exists():
            out.rmdir()
        if made_root and out_root.exists() and not any(out_root.iterdir()):
            out_root.rmdir()


RESULTS = Path(__file__).resolve().parents[1] / "results" / "r4"


def committed():
    names = list(csv.DictReader(io.StringIO((RESULTS / "names_en.csv").read_text(encoding="utf-8"))))
    dropped = list(csv.DictReader(io.StringIO((RESULTS / "names_en_dropped.csv").read_text(encoding="utf-8"))))
    return names, dropped, json.loads((RESULTS / "r4_summary.json").read_text(encoding="utf-8"))


def test_committed_names_have_no_brackets_and_no_dropped_item():
    names, dropped, _ = committed()
    assert names and not [r["name"] for r in names if "(" in r["name"] or ")" in r["name"]]
    assert dropped and not {r["source"] for r in dropped} & {r["source"] for r in names}


def test_committed_drop_log_has_only_id_type_tier_and_reason():
    _, dropped, _ = committed()
    assert (RESULTS / "names_en_dropped.csv").read_text(encoding="utf-8").splitlines()[0] == "source,type,tier,reason"
    assert set(dropped[0]) == {"source", "type", "tier", "reason"}
    assert all(re.fullmatch(r"wikidata:Q[0-9]+", r["source"]) for r in dropped)
    assert {r["reason"] for r in dropped} <= {ne.REASON_CRIME, ne.REASON_BRACKET}
    assert {r["type"] for r in dropped if r["reason"] == ne.REASON_CRIME} == {"person"}
    assert len({r["source"] for r in dropped}) == len(dropped)


def test_committed_summary_matches_the_files():
    names, dropped, summary = committed()
    assert summary["rows"] == len(names) and summary["dropped"]["rows"] == len(dropped)
    per_reason = {}
    for r in dropped:
        by = per_reason.setdefault(r["reason"], {}).setdefault(r["type"], {})
        by[r["tier"]] = by.get(r["tier"], 0) + 1
    assert summary["dropped"]["per_reason"] == per_reason
    counts = {}
    for r in names:
        counts.setdefault(r["type"], {}).setdefault(r["tier"], 0)
        counts[r["type"]][r["tier"]] += 1
    assert summary["counts"] == counts
    assert summary["people_screen"]["patterns"] == list(ne.CRIME_WORDS)
    assert hashlib.sha256((RESULTS / "names_en.csv").read_bytes()).hexdigest() == summary["csv_sha256"]
    assert hashlib.sha256((RESULTS / "names_en_dropped.csv").read_bytes()).hexdigest() == summary["dropped"]["csv_sha256"]


def test_committed_place_query_has_no_built_structure_class():
    _, _, summary = committed()
    place = [q["query"] for q in summary["queries"] if q["type"] == "place"]
    assert len(place) == 2 and all("Q811979" not in q.split("VALUES ?class { ")[1].split(" }")[0] for q in place)
    assert all("VALUES ?class { wd:Q486972 wd:Q6256 wd:Q56061 }" in q for q in place)
