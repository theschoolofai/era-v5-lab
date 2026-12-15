"""src/unigram_counts.py: the counts file for the final dictionary's unigram prior (#1989). CPU only, no download.

On main, a head at the final dictionary's row count gets no prior: Team 3's p1536 counts file has 131,072 entries,
and Team 5's ``load_counts`` refuses it ("Unigram counts vocabulary mismatch"). Team 5's
``test_kas_prior_dictionary_vocab.py`` is an expected failure for that reason. The builder writes a counts file from
shard-v1 shards; these tests build one from small stand-in shards and check:

* the counts equal a plain count of the ids the shards were written with, and every receipt adds up;
* Team 5's ``load_counts`` reads the file at the dictionary's row count, where it refuses the p1536 file, and
  ``additive_log_prior`` gives finite values with ``add_eos_per_document`` false (it refuses true, as Team 5 noted);
* the refusals: another shard set, a changed .bin, an id past the vocab, a shard of another dictionary, a missing
  pin, an EOS that is not special, an existing output file;
* with a duplicate_rows.tsv (Team 12 on #2012): the summary reports the listed ids and their first ids, how many have
  counts and how many tokens, and ``total`` is the same as without the list. The dictionary's encoder writes the listed
  id for a unit that has a row (Team 1's audit, #1519), so a listed id with a count is reported, not refused. The list
  here is a stand-in: two listed ids that the shards hold, fifty that they do not, and a first id that repeats.

Every test runs with two sets of pins:

* ``stand-in``: a made-up dictionary sha256, 140,000 ids and a small tokenizer.json with four special ids. It needs
  only files that the public repository keeps, so it runs everywhere.
* ``stage``: the run's pins as the loader reads them: the dictionary's sha256, EOS and the base tokenizer's sha256
  from Team 6's stage config, the row count (1,287,967) from Team 6's byte table pins, and the special ids from
  Team 3's frozen p1536 tokenizer.json. The public repository leaves Team 6's configs out, so there these tests skip.

The stand-in shards hold random ids, so their counts say nothing about real text.

    cd teams/04-ke2/tests && python -m pytest test_unigram_counts.py -q
"""

import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest
import yaml

TEAMS = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(TEAMS / "06-performance"))
sys.path.insert(0, str(TEAMS / "05-architecture" / "harness"))

import unigram_counts as uc  # noqa: E402
from dataio.mixture.shards import manifest_sha256, read_shards  # noqa: E402
from dataio.prepare_fineweb import write_shard  # noqa: E402
from week2.unigram import additive_log_prior, load_counts  # noqa: E402

pytestmark = pytest.mark.no_kronecker

MIXTURE = TEAMS / "06-performance" / "configs" / "mixture"
P1536_TOKENIZER = TEAMS / "03-tokenizer" / "release" / "tokenizer.json"
P1536_COUNTS = TEAMS / "03-tokenizer" / "counts" / "p1536_counts.json"
ENCODER = hashlib.sha256(b"KE2 test shards: no encoder binary").hexdigest()
STAND_IN_SPECIALS = (3, 7, 130_900, 131_000)  # EOS is 7


@dataclass(frozen=True)
class Pins:
    name: str
    dictionary: str
    rows: int
    eos: int
    tokenizer: Path
    tokenizer_sha256: str


def _sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def stand_in_pins(folder):
    tok = folder / "tokenizer.json"
    added = [{"id": i, "content": f"<|s{i}|>", "special": True} for i in STAND_IN_SPECIALS]
    tok.write_text(json.dumps({"added_tokens": [*added, {"id": 9, "content": "x", "special": False}]}))
    dictionary = hashlib.sha256(b"KE2 test: a stand-in dictionary").hexdigest()
    return Pins("stand-in", dictionary, 140_000, 7, tok, _sha(tok))


def stage_pins(folder):
    config, byte_pins = MIXTURE / "stage1_placeholder.yaml", MIXTURE / "byte_table_pins.json"
    if not (config.is_file() and byte_pins.is_file()):
        pytest.skip("Team 6's stage config is not here (the public repository leaves Team 6's configs folder out)")
    shards = yaml.safe_load(config.read_text(encoding="utf8"))["shards"]
    rows = json.loads(byte_pins.read_text(encoding="utf8"))[shards["dictionary_sha256"]]["rows"]
    tok = folder / "tokenizer.json"
    tok.write_bytes(P1536_TOKENIZER.read_bytes().replace(b"\r\n", b"\n"))  # LF, as the shards' sha256 names it
    assert _sha(tok) == shards["tokenizer_sha256"]
    return Pins("stage", shards["dictionary_sha256"], rows, shards["eos_id"], tok, shards["tokenizer_sha256"])


@pytest.fixture(scope="module", params=["stand-in", "stage"])
def pins(request, tmp_path_factory):
    folder = tmp_path_factory.mktemp("pins")
    return stand_in_pins(folder) if request.param == "stand-in" else stage_pins(folder)


def write_one(p, root, sid, docs, *, dictionary=None, vocab=None):
    """One shard-v1 shard (manifest, .bin, .idx.npy) holding `docs`, each a list of ids; EOS is appended to each."""
    root.mkdir(parents=True, exist_ok=True)
    dictionary = dictionary or p.dictionary
    toks = [i for d in docs for i in [*d, p.eos]]
    ends = np.cumsum([len(d) + 1 for d in docs])
    write_shard(root / f"{sid}.bin", toks, header_sha256=dictionary, vocab_size=vocab or p.rows)
    np.save(root / f"{sid}.idx.npy", np.concatenate([[0], ends]).astype(np.int64))
    pack = sid.rsplit("-", 2)[0]
    m = {
        "schema_version": "shard-v1",
        "shard_id": sid,
        "token_dtype": "uint32",
        "payload_uri": f"{sid}.bin",
        "payload_sha256": _sha(root / f"{sid}.bin"),
        "payload_bytes": 1024 + 4 * len(toks),
        "index_uri": f"{sid}.idx.npy",
        "index_sha256": _sha(root / f"{sid}.idx.npy"),
        "doc_count": len(docs),
        "token_count": len(toks),
        "eos_token_id": p.eos,
        "tokenizer_sha256": p.tokenizer_sha256,
        "dictionary_sha256": dictionary,
        "encoder_sha256": ENCODER,
        "pack_id": pack,
        "language": pack.split("-")[1],
        "capability_lane": "indic" if pack.startswith("ind") else "english",
        "split": "train",
    }
    (root / f"{sid}.json").write_text(json.dumps(m))
    return toks


def stand_in_set(p, root, seed=0):
    """Three shards in two packs. Their ids: 0, the last id, the last non-special p1536 id and the first id after
    p1536 (131,072), repeats, and random non-special ids; every document ends with EOS, the only special id written.
    Returns every id written, in order."""
    rng = np.random.default_rng(seed)
    specials = set(uc.special_ids(p.tokenizer, p.tokenizer_sha256))
    last = p.rows - 1
    p1536_last = max(set(range(131072)) - specials)
    pool = np.array([i for i in rng.integers(0, p.rows, 4000).tolist() if i not in specials])
    written = []
    for n, (sid, fixed) in enumerate(
        [
            ("ind-hi-test-train-000000", [0, last, p1536_last, 131072, 131072]),
            ("ind-hi-test-train-000001", [last, last, 1]),
            ("en-web-test-train-000000", [5, 5, 5]),
        ]
    ):
        docs = [fixed] + [rng.choice(pool, int(rng.integers(1, 40))).tolist() for _ in range(20 + n)]
        written += write_one(p, root, sid, docs)
    return written


def shard_list_sha(p, root):
    return manifest_sha256(read_shards(root, p.tokenizer_sha256, p.eos, "train", dictionary_sha256=p.dictionary))


def args(p, root, out, **over):
    a = {
        "--roots": str(root),
        "--split": "train",
        "--dictionary-sha256": p.dictionary,
        "--tokenizer": str(p.tokenizer),
        "--tokenizer-sha256": p.tokenizer_sha256,
        "--eos-id": str(p.eos),
        "--vocab-size": str(p.rows),
        "--shard-list-sha256": shard_list_sha(p, root),
        "--out": str(out),
    }
    a.update(over)
    return [x for k, v in a.items() if v is not None for x in (k, v)]


@pytest.fixture(scope="module")
def built(pins, tmp_path_factory):
    root = tmp_path_factory.mktemp("shards")
    written = stand_in_set(pins, root)
    out = tmp_path_factory.mktemp("out") / "counts.json"
    sha = uc.main(args(pins, root, out))
    return {"p": pins, "root": root, "written": written, "out": out, "sha": sha, "spec": json.loads(out.read_text())}


def test_counts_equal_a_plain_count_of_the_ids_written(built):
    p, spec, plain = built["p"], built["spec"], Counter(built["written"])
    total = spec["total"]
    assert len(total) == p.rows == spec["vocab_size"]
    assert {i: n for i, n in enumerate(total) if n} == dict(plain)
    docs = sum(spec["sources"][s]["docs"] for s in spec["sources"])
    assert total[p.eos] == docs == spec["summary"]["docs"] == 21 + 22 + 23  # one EOS per document, no other
    assert spec["summary"] == {
        "tokens": len(built["written"]),
        "ids_seen": len(plain),
        "ids_zero": p.rows - len(plain),
        "special_ids_seen": 1,
        "docs": docs,
    }
    assert sum(s["tokens"] for s in spec["sources"].values()) == len(built["written"])
    for sid, s in spec["sources"].items():
        assert s["sha256"] == _sha(built["root"] / f"{sid}.bin")
        assert s["bytes"] == (built["root"] / f"{sid}.bin").stat().st_size
    assert spec["tokenizer_sha256"] == p.dictionary
    assert spec["shards"]["shard_list_sha256"] == shard_list_sha(p, built["root"])
    assert spec["eos_id"] == p.eos and p.eos in spec["special_ids"]
    assert "duplicate_rows" not in spec  # not checked without the option


def test_the_file_is_one_line_of_compact_json_with_lf(built):
    raw = built["out"].read_bytes()
    assert raw.count(b"\n") == 1 and raw.endswith(b"\n") and b"\r" not in raw
    assert hashlib.sha256(raw).hexdigest() == built["sha"]


def test_load_counts_reads_it_at_the_dictionary_vocab(built):
    p = built["p"]
    counts = load_counts(
        built["out"],
        expected_sha256=built["sha"],
        expected_tokenizer_sha256=p.dictionary,
        expected_vocab_size=p.rows,
        checksum_mode="lf",
    )
    values, identity = additive_log_prior(counts, smoothing=1.0, add_eos_per_document=False)
    assert len(values) == p.rows and all(np.isfinite(values))
    assert np.std(values) > 0 and identity["source_weighting"] == "raw_total"
    with pytest.raises(ValueError, match="already contains EOS counts"):
        additive_log_prior(counts, smoothing=1.0, add_eos_per_document=True)


def test_load_counts_refuses_the_p1536_file_at_the_dictionary_vocab(pins):
    """Main's state, which the builder's file fixes: the only counts file has 131,072 entries."""
    with pytest.raises(ValueError, match="vocabulary mismatch"):
        load_counts(
            P1536_COUNTS,
            expected_sha256=uc.lf_sha256(P1536_COUNTS),
            expected_tokenizer_sha256=json.loads(P1536_COUNTS.read_bytes())["tokenizer_sha256"],
            expected_vocab_size=pins.rows,
            checksum_mode="lf",
        )


def test_load_counts_refuses_the_file_for_the_base_tokenizer(built):
    p = built["p"]
    with pytest.raises(ValueError, match="tokenizer mismatch"):
        load_counts(
            built["out"],
            expected_sha256=built["sha"],
            expected_tokenizer_sha256=p.tokenizer_sha256,
            expected_vocab_size=p.rows,
            checksum_mode="lf",
        )


def test_another_shard_set_is_refused(pins, tmp_path):
    stand_in_set(pins, tmp_path / "s")
    a = args(pins, tmp_path / "s", tmp_path / "c.json")
    write_one(pins, tmp_path / "s", "en-web-test-train-000001", [[8, 10]])
    with pytest.raises(ValueError, match="another shard set"):
        uc.main(a)
    assert not (tmp_path / "c.json").exists()


def test_a_changed_bin_is_refused(pins, tmp_path):
    stand_in_set(pins, tmp_path / "s")
    a = args(pins, tmp_path / "s", tmp_path / "c.json")
    path = tmp_path / "s" / "en-web-test-train-000000.bin"
    data = bytearray(path.read_bytes())
    data[1024:1028] = np.array([6], dtype="<u4").tobytes()  # the first id 5 becomes 6: a valid id
    path.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="differs from payload_sha256"):
        uc.main(a)


def test_an_id_past_the_vocab_is_refused(pins, tmp_path):
    write_one(pins, tmp_path / "s", "ind-hi-test-train-000000", [[1, pins.rows]], vocab=pins.rows + 1)
    with pytest.raises(ValueError, match="not below the vocab size"):
        uc.main(args(pins, tmp_path / "s", tmp_path / "c.json"))


def test_a_shard_of_another_dictionary_is_refused(pins, tmp_path):
    stand_in_set(pins, tmp_path / "s")
    a = args(pins, tmp_path / "s", tmp_path / "c.json")
    other = hashlib.sha256(b"other").hexdigest()
    write_one(pins, tmp_path / "s", "en-web-test-train-000000", [[5, 5]], dictionary=other)
    with pytest.raises(ValueError, match="made with dictionary"):
        uc.main(a)


@pytest.mark.parametrize(
    "pin",
    [
        "--roots",
        "--split",
        "--dictionary-sha256",
        "--tokenizer",
        "--tokenizer-sha256",
        "--eos-id",
        "--vocab-size",
        "--shard-list-sha256",
        "--out",
    ],
)
def test_every_pin_is_required(pins, tmp_path, pin, capsys):
    stand_in_set(pins, tmp_path / "s")
    with pytest.raises(SystemExit) as e:
        uc.parse_args(args(pins, tmp_path / "s", tmp_path / "c.json", **{pin: None}))
    assert e.value.code == 2 and pin in capsys.readouterr().err


def test_an_eos_that_is_not_special_is_refused(pins, tmp_path):
    stand_in_set(pins, tmp_path / "s")
    with pytest.raises(ValueError, match="is not a special token"):
        uc.main(args(pins, tmp_path / "s", tmp_path / "c.json", **{"--eos-id": "5"}))


def test_an_existing_file_is_not_overwritten(built):
    before = built["out"].read_bytes()
    with pytest.raises(FileExistsError):
        uc.main(args(built["p"], built["root"], built["out"]))
    assert built["out"].read_bytes() == before


def test_main_prints_the_run_config_entry(pins, tmp_path, capsys):
    stand_in_set(pins, tmp_path / "s")
    sha = uc.main(args(pins, tmp_path / "s", tmp_path / "c.json"))
    entry = json.loads(capsys.readouterr().out.strip().splitlines()[-1])["model.kas_prior"]
    assert entry == {"path": str(tmp_path / "c.json"), "sha256": sha, "tokenizer_sha256": pins.dictionary}


def write_duplicates(path, pairs, header="id\tfirst_id_with_same_bytes"):
    """A duplicate_rows.tsv with (later id, first id) pairs, as #1510 writes it. Returns its sha256."""
    path.write_text("".join(f"{line}\n" for line in [header, *(f"{a}\t{b}" for a, b in pairs)]), encoding="utf-8")
    return _sha(path)


def duplicate_pairs(p, written):
    """52 (listed id, first id) pairs. The shards hold two listed ids: 131,072 (twice, a repeat of 5, which they hold
    three times) and the last id (a repeat of 1). The other 50 listed ids are after p1536 and not in the shards. Their
    first ids are 20,000 and up, except two that also repeat 5, so the first ids are fewer than the listed ids."""
    unused = sorted(set(range(131073, p.rows - 1)) - set(written))[:50]
    pairs = [
        (131072, 5),
        (p.rows - 1, 1),
        *((i, 5) for i in unused[:2]),
        *((i, 20000 + k) for k, i in enumerate(unused[2:])),
    ]
    return sorted(pairs)


def test_duplicate_rows_are_reported_not_refused(pins, tmp_path):
    written = stand_in_set(pins, tmp_path / "s")
    tsv = tmp_path / "duplicate_rows.tsv"
    pairs = duplicate_pairs(pins, written)
    dup_sha = write_duplicates(tsv, pairs)
    plain, out = tmp_path / "plain.json", tmp_path / "c.json"
    uc.main(args(pins, tmp_path / "s", plain))
    sha = uc.main(args(pins, tmp_path / "s", out, **{"--duplicate-rows": str(tsv), "--duplicate-rows-sha256": dup_sha}))
    spec, base = json.loads(out.read_text()), json.loads(plain.read_text())
    seen, firsts = Counter(written), {b for _, b in pairs}
    assert seen[131072] == 2 and seen[5] == 3 and seen[pins.rows - 1] > 0  # listed ids that the encoder wrote
    s = spec["summary"]
    assert s["duplicate_ids"] == 52 and s["duplicate_ids_seen"] == sum(seen[a] > 0 for a, _ in pairs) >= 2
    assert s["duplicate_tokens"] == sum(seen[a] for a, _ in pairs)
    assert s["duplicate_first_ids"] == len(firsts) == 50
    assert s["duplicate_first_ids_seen"] == sum(seen[b] > 0 for b in firsts) >= 2
    assert s["duplicate_first_tokens"] == sum(seen[b] for b in firsts)
    assert spec["duplicate_rows"] == {"sha256": dup_sha, "ids": 52}
    # reported only: every count, and the rest of the summary, is as without the list
    assert spec["total"] == base["total"] and spec["sources"] == base["sources"]
    assert {k: v for k, v in s.items() if not k.startswith("duplicate_")} == base["summary"]
    load_counts(
        out,
        expected_sha256=sha,
        expected_tokenizer_sha256=pins.dictionary,
        expected_vocab_size=pins.rows,
        checksum_mode="lf",
    )  # Team 5's reader takes the added summary keys


def test_the_duplicate_rows_file_needs_its_sha256(pins, tmp_path):
    written = stand_in_set(pins, tmp_path / "s")
    tsv = tmp_path / "duplicate_rows.tsv"
    write_duplicates(tsv, duplicate_pairs(pins, written))
    with pytest.raises(ValueError, match="given together"):
        uc.main(args(pins, tmp_path / "s", tmp_path / "c.json", **{"--duplicate-rows": str(tsv)}))
    other = hashlib.sha256(b"another list").hexdigest()
    with pytest.raises(ValueError, match="expected " + other):
        uc.main(
            args(
                pins,
                tmp_path / "s",
                tmp_path / "c.json",
                **{"--duplicate-rows": str(tsv), "--duplicate-rows-sha256": other},
            )
        )


@pytest.mark.parametrize(
    ("pairs", "header", "message"),
    [
        ([(131080, 1)], "id\tfirst", "not a duplicate_rows.tsv"),
        ([(131080, 131080)], None, "is not a new id after its first id"),
        ([(131080, 1), (131080, 2)], None, "is not a new id after its first id"),
        ([("rows", 1)], None, "is not a new id after its first id"),
    ],
    ids=["header", "first id not before", "listed twice", "past the vocab"],
)
def test_a_bad_duplicate_rows_file_is_refused(pins, tmp_path, pairs, header, message):
    stand_in_set(pins, tmp_path / "s")
    pairs = [(pins.rows if a == "rows" else a, b) for a, b in pairs]
    tsv = tmp_path / "duplicate_rows.tsv"
    dup_sha = write_duplicates(tsv, pairs, **({"header": header} if header else {}))
    with pytest.raises(ValueError, match=message):
        uc.main(
            args(
                pins,
                tmp_path / "s",
                tmp_path / "c.json",
                **{"--duplicate-rows": str(tsv), "--duplicate-rows-sha256": dup_sha},
            )
        )
