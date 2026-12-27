"""#2433: lm_eval_lab.py and minibench_lab.py score the final dictionary from the production encoder's ids.

The dictionary is ../../val_bpb/tests/plain_table_fixture.py's (p1536, learned units, the 12 forced rows, four of them
repeating a learned row, extra rows), read by Team 5's real Artifacts. The same rows are also a Data A stand-in package
(teams/01-data-a/shards/tests/dictionary_stand_in.py) whose encoder is fake_supertok_enc.py, started through KE2's real
client (tokenize_stage.UnitTokenizer on supertok_serve.ServeWorker), as Team 12's #2271 tests do. The fake writes the
LAST id of a repeated row, as encoder v2 does (#1519): " monsoon" is a learned unit twice, so it writes the later id.

The fake normalizes with NFC only; p1536's normalizer also rewrites Bengali, Gurmukhi and Malayalam letters. So the
held-out documents here are the fixture's English, code and Kannada texts, which both leave as they are: the real bn,
pa and as held-out documents need the real encoder (a Colab check).

Cases: setup above p1536 with the pins (no lift of P1536_VOCAB), and each refusal; the ids LabLM scores (the encoder's,
no EOS, repeated ids as first ids once week2.repeated_ids exists, #2285); one encoder batch per call; the encoder's
round-trip flag and an id outside the dictionary stop the run; boundary merges are counted, not a stop, with the
encoder; minibench's MC, code, gold text and held-out paths; the run manifest's dictionary pin; minibench_compare.py
and rollout_scorer.py.

CPU only, about a minute. On Windows the fake runs from a .cmd file.

    python -m pytest -q teams/09-evaluation/harness_lab/tests/test_production_encoder.py
"""
import hashlib
import importlib.util
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("tokenizers")
pytest.importorskip("pyarrow")
pytest.importorskip("lm_eval")

HERE = Path(__file__).resolve().parent
HARNESS = HERE.parent
TEAM = HARNESS.parent
VAL_BPB_TESTS = TEAM / "val_bpb" / "tests"
DATA_A_TESTS = TEAM.parent / "01-data-a" / "shards" / "tests"
for folder in (HARNESS, VAL_BPB_TESTS.parent, VAL_BPB_TESTS, DATA_A_TESTS):
    if str(folder) not in sys.path:
        sys.path.insert(0, str(folder))

import dictionary_stand_in as si  # noqa: E402
import lm_eval_lab  # noqa: E402
import minibench_lab as ml  # noqa: E402
from minibench_items import Item  # noqa: E402
from plain_table_fixture import (  # noqa: E402
    FORCED_ROWS, POS, TEXTS_PLAIN, counts_prior, dictionary_rows, export, sha256_bytes, write_config)
from test_val_bpb import EOS, TINY  # noqa: E402

pe = lm_eval_lab.production_encoder()
GOLDEN = ["plain text, <NAME> and <EMAIL>.", "ಬೆಂಗಳೂರು ನಗರ"]   # the package's golden texts (no word another test uses)
FORCED_TEXT = [r.decode() for r in FORCED_ROWS]                   # meta.json and the manifest hold str, not bytes
# Team 5's evaluate() needs every slice. A slice is a label: the other Indic slices get a short text that both
# normalizers leave as it is.
HELDOUT_SLICES = ["en", "code", "kn", "hi", "bn", "ta", "te", "ml", "mr", "gu", "pa", "or", "as"]
HELDOUT_TEXTS = ([TEXTS_PLAIN["en-dclm"][0], TEXTS_PLAIN["code-python"][0], TEXTS_PLAIN["ind-kn-sangraha-v"][0]]
                 + [f"The {s} slice: ಬೆಂಗಳೂರು ನಗರ and rivers." for s in HELDOUT_SLICES[3:]])


def encoder_program(folder: Path) -> Path:
    """The fake encoder as a program: Data A's shell script on POSIX, a .cmd file on Windows (as #2271's tests)."""
    if os.name != "nt":
        return si.executable_encoder(folder)
    path = folder / "supertok_enc.cmd"
    path.write_text(f'@"{sys.executable}" "{si.FAKE_ENCODER}" %*\r\n', encoding="utf-8")
    return path


def make_package(folder: Path, rows, forced_start: int, golden=GOLDEN) -> str:
    """Data A's stand-in package of these rows with golden ids; returns its dictionary_sha256."""
    si.write_package(folder, rows, EOS, forced_start, FORCED_TEXT)
    stand_in = si.StandIn(rows, EOS, forced_start, FORCED_TEXT, folder.parent, folder, None, None, None)
    si.add_golden(stand_in, golden)
    return stand_in.dictionary_sha256


@pytest.fixture(scope="module")
def e(tmp_path_factory):
    """The dictionary (table, tokenizer.json, config), its package and fake encoder, Team 5's Artifacts and a model."""
    root = tmp_path_factory.mktemp("dictionary")
    rows, forced = dictionary_rows()
    tok, dups = export(root / "table", rows)
    sha = sha256_bytes(tok.read_bytes())
    config = write_config(root / "manifest.json", vocab_size=len(rows), kas_prior=counts_prior(root, len(rows), sha))
    forced_start = min(forced.values())
    program = encoder_program(root)
    d = SimpleNamespace(root=root, rows=rows, forced_start=forced_start, tok=tok, sha=sha, config=config,
                        table=root / "table", duplicates=root / "table" / "duplicate_rows.tsv", program=program,
                        encoder_sha=hashlib.sha256(program.read_bytes()).hexdigest(), package=root / "package")
    d.dictionary_sha = make_package(d.package, rows, forced_start)
    d.model = lm_eval_lab.load_model_config(config)
    Artifacts, LanguageModel = lm_eval_lab.week2()
    d.art = Artifacts(tok, d.table, expected_tokenizer_sha=sha, expected_vocab=len(rows), duplicate_rows=d.duplicates,
                      pos_dim=POS)
    torch.manual_seed(0)
    d.lm_model = LanguageModel(d.model, d.art.bytes, d.art.lengths).eval()
    first = {}
    for i, r in enumerate(rows):
        first.setdefault(r, i)
    d.first_of = first
    return d


@pytest.fixture(autouse=True)
def clean_env(monkeypatch):
    monkeypatch.delenv("FAKE_ENC", raising=False)
    monkeypatch.delenv("SUPERTOK_ENC", raising=False)


@pytest.fixture
def opened():
    """Encoders a test opened: closed after it (atexit would keep them all running until the session ends)."""
    encoders = []
    yield encoders
    for enc in encoders:
        pe._close_quietly(enc)


def table_flags(d):
    return ["--byte-table", str(d.table), "--duplicate-rows", str(d.duplicates), "--pos-dim", str(POS)]


def encoder_flags(d, **change):
    flags = {"--dictionary": str(d.package), "--dictionary-sha256": d.dictionary_sha, "--encoder-sha256": d.encoder_sha,
             "--encoder": str(d.program), "--encoder-threads": "1"}
    flags.update(change)
    return [word for flag, value in flags.items() if value is not None for word in (flag, value)]


def namespace(d, **change):
    """What argparse gives for encoder_flags(d, **change), for open_encoder directly."""
    values = {"dictionary": d.package, "dictionary_sha256": d.dictionary_sha, "encoder_sha256": d.encoder_sha,
              "encoder": str(d.program), "encoder_threads": 1}
    values.update(change)
    return SimpleNamespace(**values)


def open_encoder(d, opened, **change):
    enc = pe.open_encoder(namespace(d, **change), d.art, "test")
    opened.append(enc)
    return enc


def has_repeated_ids_module() -> bool:
    lm_eval_lab.week2()   # Team 5's harness on sys.path
    return importlib.util.find_spec("week2.repeated_ids") is not None


def expected_ids(d, enc, text):
    """The fake encoder's own ids for `text` (KE2's client, no LabLM), written as first ids when #2285 is in."""
    raw = [int(i) for i in enc.encode_batch([text])[0].ids]
    mapped = has_repeated_ids_module() and getattr(d.art, "first_ids", None) is not None
    return raw, ([d.first_of[d.rows[i]] for i in raw] if mapped else raw)


def lab_lm(d, enc):
    return lm_eval_lab.LabLM(d.lm_model, d.art, block_size=TINY["block_size"], device="cpu", bf16=False,
                             max_batch_tokens=64, encoder=enc)


def reqs(pairs):
    return [SimpleNamespace(args=p) for p in pairs]


# --- setup: the pins, and the stop for anything else --------------------------------------------------------------------

def lm_eval(d, *flags):
    return lm_eval_lab.team5(["--model-config", str(d.config), "--tokenizer", str(d.tok), "--tokenizer-sha256", d.sha,
                              "--max-batch-tokens", "64", *table_flags(d), *flags])


def test_lm_eval_scores_the_final_dictionary_with_the_pinned_encoder(e, opened, capsys):
    assert lm_eval_lab.P1536_VOCAB == 131072 < len(e.rows)   # no lift: the stop itself lets it through
    scorer = lm_eval(e, *encoder_flags(e))
    opened.append(scorer.encoder)
    assert scorer.encoder.identity == {"dictionary_sha256": e.dictionary_sha, "dictionary_version": "stand-in",
                                       "vocab_size": len(e.rows), "encoder_sha256": e.encoder_sha}
    assert "rows equal the byte table's, golden ids checked" in capsys.readouterr().out


def test_without_the_encoder_flags_the_stop_names_them(e):
    with pytest.raises(SystemExit, match="Give --dictionary, --dictionary-sha256 and --encoder-sha256"):
        lm_eval(e)


@pytest.mark.parametrize("change, message", [
    ({"encoder_sha256": None}, "missing --encoder-sha256"),
    ({"dictionary": None, "dictionary_sha256": None}, "missing --dictionary, --dictionary-sha256"),
    ({"dictionary_sha256": "ABC"}, "--dictionary-sha256 'ABC' is not 64 lowercase hex digits"),
    ({"dictionary_sha256": "0" * 64}, "dictionary refused: dictionary sha256 .* expected 0000"),
    ({"encoder_sha256": "1" * 64}, "has sha256 .* --encoder-sha256 is 1111.*not the pinned encoder"),
    ({"encoder": "no-such-supertok-enc"}, "encoder 'no-such-supertok-enc' not found"),
], ids=["no-encoder-pin", "no-package", "bad-hex", "other-dictionary", "other-encoder", "no-binary"])
def test_anything_but_the_pinned_dictionary_and_encoder_stops(e, opened, change, message):
    with pytest.raises(SystemExit, match=message):
        open_encoder(e, opened, **change)


def test_only_the_binary_flag_given_still_needs_the_pins(e):
    args = SimpleNamespace(encoder=str(e.program))
    with pytest.raises(SystemExit, match="missing --dictionary, --dictionary-sha256, --encoder-sha256"):
        pe.open_encoder(args, e.art, "test")


def test_no_flag_at_all_is_no_encoder(e):
    """minibench_gguf.py and minibench_vllm.py hand over a Namespace with none of the attributes."""
    assert pe.open_encoder(SimpleNamespace(), e.art, "test") is None


@pytest.fixture(scope="module")
def other_packages(e):
    """Packages that do not belong to the byte table: a changed row, a longer row, one row more, wrong golden ids."""
    out = {}
    changed = list(e.rows)
    k = 131072 + 7                                    # the learned unit " return"
    changed[k] = changed[k][:-1] + b"x"
    out["changed"] = (make_package(e.root / "pkg_changed", changed, e.forced_start), f"row {k} differs")
    longer = list(e.rows)
    longer[k] = longer[k] + b"x"
    out["longer"] = (make_package(e.root / "pkg_longer", longer, e.forced_start), f"row {k} has 8 bytes, the byte table's 7")
    out["bigger"] = (make_package(e.root / "pkg_bigger", e.rows + [b"zz"], e.forced_start),
                     f"has {len(e.rows) + 1:,} rows, the byte table {len(e.rows):,}")
    golden = e.root / "pkg_golden"
    make_package(golden, e.rows, e.forced_start)
    (golden / "golden" / "golden_ids.sha256").write_text("0" * 64 + "\n", encoding="utf-8")
    files = (*si.PACKAGE_FILES, "golden/golden_in.jsonl", "golden/golden_ids.sha256")
    manifest = si.manifest_of(golden, files, len(e.rows), EOS, FORCED_TEXT)
    (golden / "MANIFEST.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    out["golden"] = (manifest["dictionary_sha256"], "did not start: .*not a conformant encoder")
    return out


@pytest.mark.parametrize("name", ["changed", "longer", "bigger", "golden"])
def test_a_package_that_is_not_this_byte_tables_dictionary_stops(e, opened, other_packages, name):
    sha, message = other_packages[name]
    with pytest.raises(SystemExit, match=message):
        open_encoder(e, opened, dictionary=e.root / f"pkg_{name}", dictionary_sha256=sha)


def test_the_stop_comes_from_the_scorer_before_any_export(e):
    """run_lab_ckpt.py builds the scorer first: a wrong pin stops there, before the checkpoint is exported."""
    with pytest.raises(SystemExit, match="not the pinned encoder"):
        lm_eval(e, *encoder_flags(e, **{"--encoder-sha256": "2" * 64}))


# --- the ids LabLM scores -------------------------------------------------------------------------------------------------

def test_labs_ids_are_the_encoders_without_eos_and_repeated_ids_as_first_ids(e, opened):
    enc = open_encoder(e, opened)
    text = "The monsoon reached Kerala early"
    raw, want = expected_ids(e, enc, text)
    same = [i for i, r in enumerate(e.rows) if r == b" monsoon"]            # LEARNED holds " monsoon" twice
    later, earlier = max(same), min(same)
    assert later != earlier and later in raw                                  # the fake writes the repeated id
    lm = lab_lm(e, enc)
    got = lm.token_ids([text])[0].tolist()
    assert got == want and EOS not in got
    if has_repeated_ids_module() and getattr(e.art, "first_ids", None) is not None:   # #2285 is in
        assert earlier in got and later not in got
    else:                                                                             # before #2285: unchanged
        assert later in got
    assert lm.exact_ids([text]) == [want]
    assert b"".join(e.rows[i] for i in got) == text.encode("utf-8") and lm.encode_fallbacks == 0


def test_a_score_from_the_encoders_ids_equals_scoring_those_ids_directly(e, opened):
    enc = open_encoder(e, opened)
    lm = lab_lm(e, enc)
    context, continuation = "The monsoon reached", " Kerala early this year"
    got = lm.loglikelihood(reqs([(context, continuation)]))
    ctx, cont = expected_ids(e, enc, context)[1], expected_ids(e, enc, continuation)[1]
    import numpy as np

    direct = lm_eval_lab.LabLM(e.lm_model, e.art, block_size=TINY["block_size"], device="cpu", bf16=False,
                               max_batch_tokens=64).loglikelihood_tokens([(np.array(ctx), np.array(cont))])
    assert got == direct and math.isfinite(got[0][0]) and lm.boundary_merges == 0


def test_one_encoder_batch_per_call_and_none_for_texts_already_encoded(e, opened):
    enc = open_encoder(e, opened)
    lm = lab_lm(e, enc)
    pairs = [("Question: The monsoon reached", f" {c}") for c in ("Kerala", "farmers", "roads")]
    pairs += [("A short second document", " about rivers")]
    before = enc.calls
    lm.loglikelihood(reqs(pairs))
    assert enc.calls == before + 1                    # contexts and joint texts together, no merge
    lm.loglikelihood(reqs(pairs))
    assert enc.calls == before + 1                    # all cached
    lm.exact_ids(["def add(a, b):\n", "    return a + b\n", "print(add(2, 3))\n"])
    assert enc.calls == before + 2                    # exact_ids: one batch for all its texts


def test_a_boundary_merge_is_scored_with_the_continuations_own_ids_and_counted(e, opened):
    """" monsoon" is one unit, so the joint text's ids do not start with the ids of the context "The monsoo"."""
    enc = open_encoder(e, opened)
    lm = lab_lm(e, enc)
    before = enc.calls
    got = lm.loglikelihood(reqs([("The monsoo", "n")]))
    assert lm.boundary_merges == 1 and enc.calls == before + 2   # the merged continuation alone, in a second batch
    import numpy as np

    ctx, cont = expected_ids(e, enc, "The monsoo")[1], expected_ids(e, enc, "n")[1]
    direct = lm_eval_lab.LabLM(e.lm_model, e.art, block_size=TINY["block_size"], device="cpu", bf16=False,
                               max_batch_tokens=64).loglikelihood_tokens([(np.array(ctx), np.array(cont))])
    assert got == direct


def test_the_freeze_set_merge_stop_holds_only_without_the_encoder(capsys):
    lm_eval_lab.check_boundary_merges(3, "A", encoder=object())          # counted, scored
    lm_eval_lab.check_boundary_merges(3, "AB", encoder=object())
    assert "production encoder, scored with the continuation's own tokens" in capsys.readouterr().out
    lm_eval_lab.check_boundary_merges(3, "B")                           # Tier B never stopped
    lm_eval_lab.check_boundary_merges(0, "A")
    for tier in ("A", "AB"):
        with pytest.raises(SystemExit, match="merged across the context-continuation boundary in a freeze-set run"):
            lm_eval_lab.check_boundary_merges(3, tier)


def test_the_encoders_round_trip_flag_stops_the_run(e, opened, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"flag0": "monsoon"}))   # read when the encoder process starts
    lm = lab_lm(e, open_encoder(e, opened))
    with pytest.raises(SystemExit, match="do not rebuild the normalized text of 1 of 2 texts"):
        lm.token_ids(["The monsoon", "rivers"])
    with pytest.raises(SystemExit, match="round-trip check"):
        lm.exact_ids(["The monsoon"])


def test_an_id_outside_the_dictionary_stops_the_run(e, opened, monkeypatch):
    monkeypatch.setenv("FAKE_ENC", json.dumps({"big": "Kerala"}))
    lm = lab_lm(e, open_encoder(e, opened))
    with pytest.raises(SystemExit, match="production encoder failed: .*outside the vocabulary"):
        lm.token_ids(["Kerala"])


# --- the run manifest's dictionary --------------------------------------------------------------------------------------

def run_with(d, batch_source):
    run = json.loads(d.config.read_text(encoding="utf-8"))
    return run if batch_source is None else {**run, "batch_source": batch_source}


def test_lm_eval_checks_the_runs_dictionary_pin(e, opened, capsys):
    scorer = lm_eval(e, *encoder_flags(e))
    opened.append(scorer.encoder)
    ident = scorer.art.identity()
    scorer.check({**run_with(e, {"byte_table": {"dictionary_sha256": e.dictionary_sha}}), "artifacts": ident})
    assert f"dictionary {e.dictionary_sha[:12]}" in capsys.readouterr().out
    assert not any("dictionary pin" in note for note in scorer.unchecked)
    with pytest.raises(SystemExit, match="batch_source.byte_table.dictionary_sha256: run 333333333333"):
        scorer.check({**run_with(e, {"byte_table": {"dictionary_sha256": "3" * 64}}), "artifacts": ident})
    for source in (None, "train_data", {"byte_table": None}):        # not recorded: a note, never a crash
        scorer.check({**run_with(e, source), "artifacts": ident})
        assert "dictionary pin not checked: the run's manifest.json records no batch_source.byte_table.dictionary_sha256" \
            in scorer.unchecked


# --- minibench_lab.py ---------------------------------------------------------------------------------------------------

TASKS = {
    "mmlu_cloze": [Item("q1", "Question: The monsoon reached", (" Kerala", " farmers", " roads"), 0)],
    "humaneval_gold": [Item("c1", "add(2,", (" 3)\n",), 0)],                                # code: exact ids
    "igb_xquad_hi_gen": [Item("g1", "The monsoon reached", (" Kerala early",), 0)],          # gold text: LabLM's ids
}


def heldout_files():
    docs = [{"id": f"d{k}", "text": t} for k, t in enumerate(HELDOUT_TEXTS)]
    sources = [{"id": doc["id"], "slice": s, "text_sha256": hashlib.sha256(doc["text"].encode("utf-8")).hexdigest()}
               for doc, s in zip(docs, HELDOUT_SLICES)]
    lines = lambda rows: "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows).encode("utf-8")  # noqa: E731
    return lines(docs), lines(sources), {s: 1 for s in HELDOUT_SLICES}


def minibench(d, monkeypatch, *flags, rule="production", config=None):
    monkeypatch.setattr(ml, "load_items", lambda cfg, profile, cache, spec: TASKS)
    monkeypatch.setattr(ml, "heldout_inputs", lambda cfg, profile, root: heldout_files())
    args = ml.team5_parser().parse_args(
        ["--model-config", str(config or d.config), "--tokenizer", str(d.tok), "--tokenizer-sha256", d.sha,
         "--profile", "smoke", "--cache", str(d.root), "--max-batch-tokens", "64", "--rule", rule,
         *table_flags(d), *flags])
    return ml.MiniBenchmark(args)


def test_minibench_scores_every_path_from_the_encoder_in_one_batch_each(e, opened, monkeypatch):
    bench = minibench(e, monkeypatch, *encoder_flags(e))
    opened.append(bench.encoder)
    before = bench.encoder.calls
    records = bench.score(e.lm_model, "cpu")
    # held-out documents 1, then one per task: MC (no merge), code rows (exact_ids), gold text (token_ids)
    assert bench.encoder.calls == before + 4
    ev = bench.evidence
    assert {k: ev[k] for k in ("dictionary_sha256", "dictionary_version", "encoder_sha256")} == {
        "dictionary_sha256": e.dictionary_sha, "dictionary_version": "stand-in", "encoder_sha256": e.encoder_sha}
    assert ev["boundary_merges"] == 0 and math.isfinite(ev["heldout"]["val/bpb"])
    assert {r["task"] for r in records} == {"mmlu_cloze", "igb_xquad_hi_gen"}   # code is bpb only
    assert all(math.isfinite(row["gold_nll_nats"]) for rows in ev["items"].values() for row in rows)


@pytest.mark.parametrize("rule", ["production", "lab"])
def test_minibench_heldout_windows_hold_the_encoders_ids(e, opened, monkeypatch, rule):
    """The pre-encoded ids reach Team 5's DocumentWindows as lists: under the lab rule (no eos_id) its
    `[previous] + target[:-1]` would add the numbers of an array instead of joining the lists."""
    bench = minibench(e, monkeypatch, *encoder_flags(e), rule=rule)
    opened.append(bench.encoder)
    ds = bench.heldout_dataset()
    for inputs, target, lengths in ds.windows:
        assert len(inputs) == len(target) == len(lengths) and all(isinstance(i, int) for i in inputs)
    per_doc = sum(1 + (len(expected_ids(e, bench.encoder, t)[1]) - 1) // TINY["block_size"] for t in HELDOUT_TEXTS)
    first_doc = expected_ids(e, bench.encoder, HELDOUT_TEXTS[0])[1]
    assert ds.windows[0][1] == first_doc[:TINY["block_size"]]
    assert ds.windows[0][0][0] == (bench.start if rule == "production" else e.art.bos_id)
    if rule == "lab":
        assert len(ds.windows) == per_doc
    assert ds.encoded_bytes == ds.raw_bytes == sum(len(t.encode("utf-8")) for t in HELDOUT_TEXTS)


def test_minibench_code_rows_use_exact_ids_or_artifacts_encode(e, opened):
    """score_items: LabLM's exact_ids with the encoder; a backend without it (minibench_gguf) keeps Artifacts.encode."""
    enc = open_encoder(e, opened)
    seen = []

    class Backend:
        art = SimpleNamespace(encode=lambda text: seen.append(text) or e.art.encode(text))

        def loglikelihood_tokens(self, pairs, allow_truncation=True):
            return [(-1.0, False) for _ in list(pairs)]

    ml.score_items(Backend(), {"humaneval_gold": TASKS["humaneval_gold"]})
    assert seen == ["add(2,", " 3)\n"]
    lm = lab_lm(e, enc)
    before = enc.calls
    out = ml.score_items(lm, {"humaneval_gold": TASKS["humaneval_gold"]})
    assert enc.calls == before + 1 and math.isfinite(out["humaneval_gold"][0]["gold_nll_nats"])


def test_minibench_checks_the_runs_dictionary_pin(e, opened, monkeypatch, tmp_path):
    bench = minibench(e, monkeypatch, *encoder_flags(e))
    opened.append(bench.encoder)
    bench.check(run_with(e, {"byte_table": {"dictionary_sha256": e.dictionary_sha}}))
    bench.check(run_with(e, "train_data"))                              # not recorded: nothing to compare
    with pytest.raises(ValueError, match="dictionary_sha256 .* differs from --dictionary-sha256"):
        bench.check(run_with(e, {"byte_table": {"dictionary_sha256": "4" * 64}}))
    # run_lab_ckpt.py --run-dir hands over Team 7's MANIFEST.json: the pin is read from --model-config
    other = tmp_path / "run_manifest.json"
    other.write_text(json.dumps(run_with(e, {"byte_table": {"dictionary_sha256": "5" * 64}})), encoding="utf-8")
    bench.a.model_config = other
    with pytest.raises(ValueError, match="differs from --dictionary-sha256"):
        bench.check({"run_id": "r", "env": {}})


def test_minibench_writes_a_note_when_the_run_records_no_dictionary_pin(e, opened, monkeypatch, capsys):
    """As lm_eval_lab.py: a run manifest without the pin is scored, and the record says the pin was not checked."""
    note = "dictionary pin not checked: the run's manifest.json records no batch_source.byte_table.dictionary_sha256"
    bench = minibench(e, monkeypatch, *encoder_flags(e))
    opened.append(bench.encoder)
    bench.check(run_with(e, {"byte_table": {"dictionary_sha256": e.dictionary_sha}}))
    assert bench.unchecked == [] and "NOT CHECKED" not in capsys.readouterr().out
    for source in (None, "train_data", {"byte_table": None}):        # not recorded: a note, never a crash
        bench.check(run_with(e, source))
        assert bench.unchecked == [note] and f"NOT CHECKED: {note}" in capsys.readouterr().out
    records = bench.score(e.lm_model, "cpu")
    assert bench.evidence["unchecked"] == [note]
    assert records and all(r["notes"][-1] == note for r in records)


def test_the_gguf_and_vllm_parser_has_no_encoder_flags():
    """They encode with their own tokenizers, so they must keep the stop above p1536."""
    options = lambda parser: {s for action in parser._actions for s in action.option_strings}  # noqa: E731
    assert not {"--dictionary", "--dictionary-sha256", "--encoder-sha256", "--encoder"} & options(ml.scorer_parser())
    assert {"--dictionary", "--dictionary-sha256", "--encoder-sha256", "--encoder"} <= options(ml.team5_parser())


# --- minibench_compare.py and rollout_scorer.py ---------------------------------------------------------------------

def sidecar(**extra):
    return {"schema_version": "minibench_cont_v1", "suite": "minibench_v1", "suite_sha256": "a", "profile": "smoke",
            "items_sha256": "b", "heldout_sha256": "c", "heldout_sources_sha256": "d", "tokenizer_sha256": "e",
            "rule": "production", "continuation_ids": "joint_tail_or_own", "items": {}, "heldout": {"val/bpb": 1.0},
            "device": "cpu", "hardware": "x", **extra}


def test_minibench_compare_pairs_only_the_same_dictionary_and_encoder():
    import minibench_compare

    pins = {"dictionary_sha256": "f" * 64, "encoder_sha256": "9" * 64}
    minibench_compare.compare(sidecar(), sidecar())                    # both before #2433: still paired
    minibench_compare.compare(sidecar(**pins), sidecar(**pins))
    for other in (sidecar(), sidecar(**{**pins, "encoder_sha256": "8" * 64})):
        with pytest.raises(ValueError, match="the ids came from another dictionary or encoder"):
            minibench_compare.compare(sidecar(**pins), other)


def test_rollout_scorer_passes_the_encoder_flags_on_only_when_given(tmp_path):
    import rollout_scorer as rs

    base = ["--check-dir", str(tmp_path), "--tokenizer", "t.json", "--tokenizer-sha256", "ab" * 32, "--cache", "c",
            "--max-batch-tokens", "64", "--slot-lock", str(tmp_path / "gpu_slot.lock"), "--byte-table", "byte_table"]
    job = rs.Job(check_dir=tmp_path, order=0, step=10, role="learner", step_dir=tmp_path, model_config=tmp_path / "m.json",
                 weights=tmp_path / "w.safetensors", sha256="cd" * 32, out=tmp_path / "learner.score.json")
    plain = rs.minibench_argv(job, rs.parser().parse_args(base))
    assert not {"--dictionary", "--dictionary-sha256", "--encoder-sha256", "--encoder", "--encoder-threads"} & set(plain)
    flags = ["--dictionary", "pkg", "--dictionary-sha256", "a" * 64, "--encoder-sha256", "b" * 64, "--encoder", "enc"]
    with_encoder = rs.minibench_argv(job, rs.parser().parse_args([*base, *flags]))
    k = with_encoder.index("--dictionary")
    assert with_encoder[k: k + 10] == flags + ["--encoder-threads", "4"]
    assert with_encoder[:k] + with_encoder[k + 10:] == plain                  # nothing else moves


def test_rollout_scorer_rescores_a_file_made_with_another_encoder(tmp_path):
    """A restart skips a score file only if it was made with the same dictionary and encoder (or neither)."""
    import rollout_scorer as rs

    path, key = tmp_path / "learner.score.json", ("cd" * 32, 10, "lab", "quick", "ab" * 32)
    done = {"model_revision": key[0], "step": key[1], "rule": key[2], "profile": key[3], "tokenizer_sha256": key[4]}
    path.write_text(json.dumps(done), encoding="utf-8")
    assert rs.scores(path, *key)                                              # before #2433: still done
    assert not rs.scores(path, *key, "a" * 64, "b" * 64)                     # now scored with the encoder
    path.write_text(json.dumps({**done, "dictionary_sha256": "a" * 64, "encoder_sha256": "b" * 64}), encoding="utf-8")
    assert rs.scores(path, *key, "a" * 64, "b" * 64)
    assert not rs.scores(path, *key, "a" * 64, "c" * 64)                     # another encoder
    assert not rs.scores(path, *key)                                         # back to the tokenizer.json
