"""T03 Lab 6: dict_checks.py on a small synthetic dictionary (no data, no KE2 files). Each check must pass on a good
dictionary and fail on the broken one it is for. Run: python -m pytest -q teams/03-tokenizer/encoder_checks/test_dict_checks.py"""
import importlib.util
import sys
import textwrap
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("tokenizers")
HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("t03_dict_checks", HERE / "dict_checks.py")
dc = importlib.util.module_from_spec(_spec)
sys.modules["t03_dict_checks"] = dc
_spec.loader.exec_module(dc)
ec = dc.ec
TEXTS = [t for n, t in ec.FIXTURE if n != "specials_in_text"]
IN_TEXT = ["Write to <EMAIL> or call <PHONE>.", "x<ID>y", "two spaces  <NAME> here", "<SECRET><SECRET>",
           "not forced: <KEY> <PASSWORD> <email> < EMAIL>", "नाम: <NAME>, पता: <ADDRESS>"]


@pytest.fixture(scope="module")
def base():
    return ec.Encoder(ec.RELEASE / "tokenizer.json")


@pytest.fixture(scope="module")
def small(base):
    """Units: every adjacent pair and triple of p1536 ids in the fixture of at most 32 bytes (the build rule); placeholders: TSAI's 12 forced rows."""
    groups = []
    for t in TEXTS:
        ids = base.encode(t)
        for k in (3, 2):
            groups += [tuple(ids[i:i + k]) for i in range(len(ids) - k + 1)]
    sp = dc.special_ids(base)
    groups = list(dict.fromkeys(g for g in groups if not set(g) & sp and sum(len(base.table[i]) for i in g) <= dc.MAX_ROW_BYTES))
    units = {dc.BASE + n: g for n, g in enumerate(groups)}
    ph = {dc.BASE + len(units) + j: t for j, t in enumerate(dc.FORCED_ROWS)}
    return units, ph


@pytest.fixture
def rows(small, monkeypatch):
    units, ph = small
    monkeypatch.setattr(dc, "ROWS", dc.BASE + len(units) + len(ph))


def by(res):
    return {k[:2]: ok for k, (ok, _) in res.items() if ok is not None}


def table_npz(path, want):
    ln = np.array([len(want[i]) for i in range(len(want))], dtype=np.int16)
    b = np.zeros((len(want), int(ln.max())), dtype=np.uint8)
    for i in range(len(want)):
        b[i, :ln[i]] = np.frombuffer(want[i], dtype=np.uint8)
    np.savez(path, bytes=b, lengths=ln)
    return path


def test_dictionary_file_round_trips(tmp_path, small):
    p = tmp_path / "d.tsv"
    dc.write_dictionary(p, *small)
    assert dc.load_dictionary(p) == small


def test_good_dictionary_and_reference_encoder_pass(tmp_path, base, small, rows):
    units, ph = small
    res, want = dc.check_dictionary(units, ph, base, table_npz(tmp_path / "t.npz", dc.row_bytes(base.table, units, ph)))
    enc = dc.ReferenceEncoder(base, units, ph)
    r, per, _ = dc.check_encoder(enc, base, units, ph, want, {"fixture": TEXTS + IN_TEXT + dc.FORCED_ROWS})
    res.update(r)
    assert all(by(res).values()), res
    assert per["fixture"]["tokens"] < per["fixture"]["p1536_tokens"]               # the units are used
    first = min(ph)
    assert enc.encode("<EMAIL>") == [first] and enc.encode(" <EMAIL>") == [first + 6]   # TSAI's two examples
    ids = enc.encode("Write to <EMAIL> or call <PHONE>.")
    assert first + 6 in ids and first + 7 in ids and first not in ids             # the leading space goes with the tag
    assert enc.encode("<SECRET><SECRET>") == [first + 5, first + 5]
    assert not set(enc.encode("not forced: <KEY> <PASSWORD> <email> < EMAIL>")) & set(ph)   # case and brackets are exact


def test_a_broken_byte_table_row_is_named(tmp_path, base, small, rows):
    units, ph = small
    want = dc.row_bytes(base.table, units, ph)
    bad = dict(want)
    u = min(units)
    bad[u] = want[u][:-1] + b"?"                                                     # one unit row, last byte wrong
    res, _ = dc.check_dictionary(units, ph, base, table_npz(tmp_path / "t.npz", bad))
    d5 = next(d for k, (_, d) in res.items() if k.startswith("D5"))
    assert by(res)["D5"] is False and f"first [{u}]" in d5


@pytest.mark.parametrize("edit, check", [
    (lambda u, p: u.pop(min(u)), "D2"),                                             # a gap at the first unit id
    (lambda u, p: u.update({min(u): (ec.EOS, 5)}), "D3"),                            # a unit that holds EOS
    (lambda u, p: u.update({min(u): (5,)}), "D4"),                                   # a unit of one base id
    (lambda u, p: u.update({min(u): u[min(u) + 1]}), "D4"),                          # the same group twice
    (lambda u, p: u.update({min(u): (37,) * 33}), "D6"),                             # a unit of 33 bytes ("E" x 33)
    (lambda u, p: p.update({min(p): "x" * 33}), "D6"),                               # a placeholder of 33 bytes
    (lambda u, p: p.update({min(p): ""}), "D6"),                                     # an empty row (head_v5 refuses it)
    (lambda u, p: p.update({min(p): "<PASSWORD>"}), "D7"),                           # not one of TSAI's forced strings
    (lambda u, p: p.update({min(p): p[min(p) + 1], min(p) + 1: p[min(p)]}), "D7"),   # right strings, wrong order
])
def test_each_dictionary_defect_fails_its_check(base, small, rows, edit, check):
    units, ph = dict(small[0]), dict(small[1])
    edit(units, ph)
    res, _ = dc.check_dictionary(units, ph, base)
    assert by(res)[check] is False


def test_an_encoder_that_writes_a_wrong_or_special_id_fails(base, small, rows):
    units, ph = small
    _, want = dc.check_dictionary(units, ph, base)

    class Bad(dc.ReferenceEncoder):
        def encode_batch(self, texts):
            out = super().encode_batch(texts)
            if len(texts) == 1:                                                      # encode() goes through here too
                return out
            out[0] = out[0][:1] + [ec.EOS] + out[0][1:]                              # a special id inside a document
            out[1] = [len(want) + 5] + out[1]                                         # an id past the last row
            return out
    res, _, _ = dc.check_encoder(Bad(base, units, ph), base, units, ph, want, {"fixture": TEXTS})
    assert by(res)["E1"] is False and by(res)["E3"] is False                          # encode and encode_batch differ too


def test_an_encoder_that_merges_a_forced_string_fails_e4(base, small, rows):
    units, ph = small
    _, want = dc.check_dictionary(units, ph, base)

    class Merges(dc.ReferenceEncoder):                                               # writes p1536's ids for the tag
        def encode_batch(self, texts):
            return [self.merge(ids) for ids in self.base.encode_batch(texts)]
    res, _, _ = dc.check_encoder(Merges(base, units, ph), base, units, ph, want, {"t": IN_TEXT})
    assert by(res)["E4"] is False


def test_encoder_v2_seam_speaks_the_worker_protocol(tmp_path, base, small, rows):
    """CmdEncoder with a stand-in worker: JSON lines in, batch ended by an empty line, binary out, EOS after each doc."""
    units, ph = small
    d = tmp_path / "d.tsv"
    dc.write_dictionary(d, units, ph)
    prog = tmp_path / "fake_supertok_enc.py"
    prog.write_text(textwrap.dedent(f"""
        import importlib.util, json, struct, sys
        s = importlib.util.spec_from_file_location("dc", {str(HERE / "dict_checks.py")!r}); dc = importlib.util.module_from_spec(s)
        sys.modules["dc"] = dc; s.loader.exec_module(dc)
        base = dc.ec.Encoder(dc.ec.RELEASE / "tokenizer.json"); enc = dc.ReferenceEncoder(base, *dc.load_dictionary({str(d)!r}))
        eos, field, batch = int(sys.argv[1]), sys.argv[2], []
        for line in sys.stdin.buffer:
            if line.strip():
                batch.append(json.loads(line)[field])
                continue
            out = [ids + [eos] for ids in enc.encode_batch(batch)]
            flat = [i for ids in out for i in ids]
            sys.stdout.buffer.write(struct.pack(f"<{{1 + len(out) + len(flat)}}I", 0x53544B32, *map(len, out), *flat))
            sys.stdout.buffer.flush()
            batch = []
    """))
    enc = dc.CmdEncoder(f"{sys.executable} {prog} {ec.EOS} body", base, eos=ec.EOS, field="body")
    _, want = dc.check_dictionary(units, ph, base)
    res, _, _ = dc.check_encoder(enc, base, units, ph, want, {"fixture": TEXTS + IN_TEXT})
    assert all(by(res).values()), res
    assert enc.encode(" <EMAIL>") == [min(ph) + 6]
    enc.p.stdin.close()
