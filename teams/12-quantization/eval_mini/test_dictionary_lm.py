"""Tests of dictionary_lm.py: a dictionary-size GGUF scored from the production encoder's ids (#2066 follow-up), on CPU, with no
GGUF, no llama-cpp-python and no lm_eval.

    python -m pytest teams/12-quantization/eval_mini/test_dictionary_lm.py -q

A stand-in Llama computes its logits from the ids it is given (row j depends only on ids[:j+1], as a causal model's do), so a
test can compute the right log-probability by hand. A small in-process encoder gives ids above p1536's 131,072, as the final
dictionary does. The last test runs KE2's encoder client (UnitTokenizer) on Data A's stand-in dictionary and fake encoder.
"""
import importlib, math, os, sys, types
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
TEAMS = HERE.parents[1]
LAB = "granite-embed-multi-97m"
V = 1_288_064            # indic3's head (1,287,967 rows padded)
ROWS = 1_287_967
EOS = 130_822            # the lab EOS (tokenizer/gguf_vocab_rows.py)
HIGH = 1_131_072         # first id above p1536 that the toy encoder writes (indic3's forced rows start here)


class Req:
    def __init__(self, *args):
        self.args = args


class ToyEncoder:
    """Longest match over a few rows, some of them far above p1536; any other character is one id per UTF-8 byte (ids 0..255)."""

    def __init__(self, rows):
        self.rows = dict(rows)                          # id -> bytes
        self.by_bytes = {b: i for i, b in self.rows.items()}
        self.calls = 0

    def encode_batch(self, texts):
        self.calls += 1
        out = []
        for text in texts:
            data, ids, i = text.encode("utf-8"), [], 0
            while i < len(data):
                for j in range(len(data), i, -1):
                    if data[i:j] in self.by_bytes:
                        ids.append(self.by_bytes[data[i:j]]); i = j; break
                else:
                    ids.append(data[i]); i += 1
            out.append(types.SimpleNamespace(ids=np.asarray(ids, dtype=np.uint32)))
        return out

    def decode(self, ids):
        return b"".join(self.rows[i] if i in self.rows else bytes([i]) for i in ids)


TOY_ROWS = {HIGH + 0: b" w1", HIGH + 1: b" w2", HIGH + 2: b" w3", HIGH + 3: b"Answer", HIGH + 4: b":(",
            HIGH + 5: b" Paris", 1_287_966: b" last"}


def toy_logits(prefix):
    """Logits after `prefix`: a fixed next id for a few ids, so every test knows what the model prefers."""
    nxt = {HIGH + 0: HIGH + 1, HIGH + 1: HIGH + 2, HIGH + 2: HIGH + 5, HIGH + 5: EOS}
    row = np.zeros(V, dtype=np.float32)
    row[nxt.get(prefix[-1], HIGH + 0)] = 6.0
    row[ROWS:] = 50.0 if prefix[-1] == 1_287_966 else 0.0     # a padding row wins after " last": generation must skip it
    row[prefix[-1] % 97] += 1.0                                 # some spread, so not every row is equal
    return row


class Scores:
    """llm.scores, computed on demand: row j is the logits after input_ids[:j+1]."""

    def __init__(self, llm):
        self.llm = llm

    def __getitem__(self, key):
        if isinstance(key, slice):
            rows = range(*key.indices(self.llm.n_tokens))
            return np.stack([self[j] for j in rows]) if len(rows) else np.zeros((0, V), np.float32)
        return toy_logits(self.llm.input_ids[: key + 1])


@pytest.fixture()
def mods(monkeypatch):
    """llamacpp_lm and dictionary_lm imported with stand-ins for llama_cpp and lm_eval."""
    class Llama:
        n_vocab_, pre, eos = V, LAB, EOS
        instances = []

        def __init__(self, model_path, n_ctx=2048, **kw):
            self.metadata = {"tokenizer.ggml.add_bos_token": "false", "tokenizer.ggml.pre": Llama.pre}
            self.n_ctx, self.input_ids, self.n_tokens, self.evals = n_ctx, [], 0, []
            self.scores = Scores(self)
            Llama.instances.append(self)

        def n_vocab(self):
            return Llama.n_vocab_

        def token_bos(self):
            return EOS                                              # the lab GGUF's BOS id is its EOS, and add_bos is off

        def token_eos(self):
            return Llama.eos

        def tokenize(self, *a, **k):
            raise AssertionError("llama.cpp's text tokenizer must not be used on the dictionary path")

        def create_completion(self, *a, **k):
            raise AssertionError("llama.cpp's detokenizer must not be used on the dictionary path")

        def eval(self, tokens):
            self.evals.append(list(tokens))
            self.input_ids = self.input_ids[: self.n_tokens] + list(tokens)
            self.n_tokens = len(self.input_ids)
            assert self.n_tokens <= self.n_ctx

        def reset(self):
            self.n_tokens = 0

    llama_cpp = types.ModuleType("llama_cpp")
    llama_cpp.Llama = Llama
    model = types.ModuleType("lm_eval.api.model")
    model.LM = type("LM", (), {"__init__": lambda self: None})
    monkeypatch.setitem(sys.modules, "llama_cpp", llama_cpp)
    monkeypatch.setitem(sys.modules, "lm_eval", types.ModuleType("lm_eval"))
    monkeypatch.setitem(sys.modules, "lm_eval.api", types.ModuleType("lm_eval.api"))
    monkeypatch.setitem(sys.modules, "lm_eval.api.model", model)
    monkeypatch.setitem(sys.modules, "tqdm", types.SimpleNamespace(tqdm=lambda it, **k: it))
    monkeypatch.syspath_prepend(str(HERE))
    for name in ("llamacpp_lm", "dictionary_lm"):
        sys.modules.pop(name, None)
    base, dic = importlib.import_module("llamacpp_lm"), importlib.import_module("dictionary_lm")
    yield base, dic, Llama
    for name in ("llamacpp_lm", "dictionary_lm"):
        sys.modules.pop(name, None)


def make(mods, encoder=None, **kw):
    base, dic, _ = mods
    kw.setdefault("vocab_size", ROWS)
    kw.setdefault("eos_id", EOS)
    return dic.with_dictionary(base.LlamaCppLM)("indic3-Q4_K_M.gguf", encoder=encoder or ToyEncoder(TOY_ROWS), n_ctx=64, **kw)


def logp_by_hand(context_ids, continuation_ids, masked=()):
    """The log-probability with the padding rows (and any `masked` ids) left out of the log-softmax, as the scorer does."""
    ids, total = list(context_ids) + list(continuation_ids), 0.0
    for k in range(len(context_ids), len(ids)):
        row = toy_logits(ids[:k]).astype(np.float64)
        row[ROWS:] = -np.inf
        row[list(masked)] = -np.inf
        total += row[ids[k]] - np.logaddexp.reduce(row)
    return total


def test_the_text_path_still_refuses_the_dictionary_model(mods):
    base, _, _ = mods
    with pytest.raises(SystemExit, match="1,288,064 ids"):
        base.LlamaCppLM("indic3-Q4_K_M.gguf")                 # #2098's refusal holds for text scoring


def test_the_encoders_ids_reach_the_model_unchanged(mods):
    lm = make(mods)
    enc = lm.encoder
    (score, greedy), = lm.loglikelihood([Req("Q: w1 w2", " w3")])
    ctx = [int(i) for i in enc.encode_batch(["Q: w1 w2"])[0].ids]
    cont = [HIGH + 2]
    assert ctx[-2:] == [HIGH + 0, HIGH + 1]                    # ids far above p1536, as the encoder wrote them
    assert lm.llm.input_ids[: lm.llm.n_tokens] == ctx + cont   # no BOS (add_bos is off), nothing re-tokenized
    assert math.isclose(score, logp_by_hand(ctx, cont), rel_tol=0, abs_tol=1e-9)
    assert greedy                                              # the toy model prefers " w3" after " w2"


def test_one_encoder_batch_per_lm_eval_call(mods):
    lm = make(mods)
    reqs = [Req("Q: w1 w2", ans) for ans in (" w3", " Paris", " w1")]
    lm.loglikelihood(reqs)
    assert lm.encode_calls == 1 and lm.encoder.calls == 1
    lm.loglikelihood(reqs)                                     # all texts known: no second encoder call
    assert lm.encoder.calls == 1


def test_scores_equal_scoring_each_request_from_scratch(mods):
    reqs = [Req("Q: w1 w2", ans) for ans in (" w3", " Paris", " w1 w2")] + [Req("other w3", " Paris")]
    together = make(mods).loglikelihood(reqs)
    alone = [make(mods).loglikelihood([r])[0] for r in reqs]
    for (a, ga), (b, gb) in zip(together, alone):
        assert math.isclose(a, b, abs_tol=1e-9) and ga == gb


def test_a_token_across_the_boundary_scores_the_continuations_own_ids(mods):
    lm = make(mods)
    if not hasattr(lm, "boundary_merges"):
        pytest.skip("LlamaCppLM's boundary rule comes with #2190")
    (score, _), = lm.loglikelihood([Req("Answer:", "(A)")])     # ":(" is one row: the joint ids do not start with the context's
    assert lm.boundary_merges == 1
    ctx = [HIGH + 3, ord(":")]          # "Answer" + ":" alone; joint: "Answer" + ":(" + "A" + ")"
    cont = list(b"(A)")
    assert math.isclose(score, logp_by_hand(ctx, cont), abs_tol=1e-9)


def test_refuses_a_gguf_of_another_size_or_eos(mods):
    _, dic, Llama = mods
    Llama.n_vocab_ = 131_072
    with pytest.raises(dic.DictionaryMismatch, match="131,072 ids"):
        make(mods)
    Llama.n_vocab_, Llama.eos = V, 2
    with pytest.raises(dic.DictionaryMismatch, match="EOS 2"):
        make(mods)
    Llama.eos = EOS
    assert make(mods).padding_ids == V - ROWS                   # padding above the dictionary is allowed


def test_refuses_an_id_outside_the_dictionary(mods):
    _, dic, _ = mods
    lm = make(mods, encoder=ToyEncoder({**TOY_ROWS, ROWS + 3: b" pad"}))
    with pytest.raises(dic.DictionaryMismatch, match=f"id {ROWS + 3}"):
        lm.loglikelihood([Req("Q: pad", " w1")])


def test_generation_decodes_with_the_dictionarys_rows(mods):
    lm = make(mods)
    out = lm.generate_until([Req("Q: w1", {"until": ["\n"], "max_gen_toks": 8}),
                             Req("Q: w1", {"until": [" w3"], "max_gen_toks": 8}),
                             Req("Q: last", {"until": [], "max_gen_toks": 2})])
    assert out[0] == " w2 w3 Paris"          # " w1" -> " w2" -> " w3" -> " Paris" -> EOS: stops at EOS
    assert out[1] == " w2"                   # cut at the stop string
    assert out[2] == " w1 w2"                # a padding row has the highest logit after " last": never generated


def test_generation_stops_at_a_stop_string_across_rows_and_decodes_each_row_once(mods):
    lm = make(mods)
    decoded, decode = [], lm.encoder.decode
    lm.encoder.decode = lambda ids: decoded.extend(ids) or decode(ids)
    assert lm.generate_until([Req("Q: w1", {"until": ["2 w"], "max_gen_toks": 8})]) == [" w"]   # " w2" + " w3"
    assert decoded == [HIGH + 1, HIGH + 2]                     # stopped there (not at EOS), each row decoded once


def test_generation_refuses_max_gen_toks_that_leaves_no_prompt(mods):
    lm = make(mods)                                            # n_ctx 64
    for n in (64, 65):
        with pytest.raises(ValueError, match=f"max_gen_toks {n} .* n_ctx 64"):
            lm.generate_until([Req("Q: w1", {"until": [], "max_gen_toks": n})])
    assert lm.llm.evals == []
    assert lm.generate_until([Req("Q: w1", {"until": [], "max_gen_toks": 63})]) == [" w2 w3 Paris"]


def test_generation_refuses_sampling(mods):
    lm = make(mods)
    with pytest.raises(ValueError, match="greedy"):
        lm.generate_until([Req("Q: w1", {"until": [], "do_sample": True})])


def test_counting_subclass_keeps_its_own_override(mods):
    base, dic, _ = mods

    class CountingLM(base.LlamaCppLM):                  # as run_wide_gguf.py defines it
        truncated = 0

        def _score(self, context_tokens, continuation_tokens):
            self.truncated += len(context_tokens) + len(continuation_tokens) > self.n_ctx
            return super()._score(context_tokens, continuation_tokens)

    lm = dic.with_dictionary(CountingLM)("indic3.gguf", encoder=ToyEncoder(TOY_ROWS), vocab_size=ROWS, eos_id=EOS, n_ctx=4)
    lm.loglikelihood([Req("Q: w1 w2", " w3")])
    assert lm.truncated == 1


# ---------------------------------------------------------------------- KE2's encoder client on Data A's stand-in dictionary
DATA_A_TESTS = TEAMS / "01-data-a" / "shards" / "tests"


def encoder_program(tmp_path):
    """The fake encoder as a program: a shell script on POSIX (Data A's helper), a .cmd file on Windows."""
    sys.path.insert(0, str(DATA_A_TESTS))
    import dictionary_stand_in as si
    if os.name != "nt":
        return si.executable_encoder(tmp_path)
    path = tmp_path / "supertok_enc.cmd"
    path.write_text(f'@"{sys.executable}" "{si.FAKE_ENCODER}" %*\r\n', encoding="utf-8")
    return path


def test_open_dictionary_with_kes_encoder_client(mods, tmp_path, monkeypatch):
    pytest.importorskip("tokenizers")
    pytest.importorskip("pyarrow")
    monkeypatch.delenv("FAKE_ENC", raising=False)
    sys.path.insert(0, str(DATA_A_TESTS))
    import dictionary_stand_in as si
    base, dic, Llama = mods
    stand_in = si.make(tmp_path / "dictionary")
    si.add_golden(stand_in, [" w1 w2 <EMAIL>", "plain text"])
    encoder, identity = dic.open_dictionary(stand_in.package, stand_in.dictionary_sha256, binary=encoder_program(tmp_path), threads=1)
    try:
        assert identity["dictionary_sha256"] == stand_in.dictionary_sha256 and identity["eos_id"] == stand_in.eos_id
        Llama.n_vocab_, Llama.eos = identity["vocab_size"], identity["eos_id"]
        lm = dic.with_dictionary(base.LlamaCppLM)("stand-in.gguf", encoder=encoder, vocab_size=identity["vocab_size"],
                                                  eos_id=identity["eos_id"], n_ctx=64)
        ids = lm._tok(" w1 w2", bos=False)
        assert stand_in.eos_id not in ids                       # started without EOS
        assert encoder.decode(ids) == b" w1 w2"
        # the runners get first_ids from the encoder that open_dictionary built: it must reach the scorer
        last = stand_in.rows[-3:]                               # the stand-in's 3 repeated rows
        assert identity["repeated_ids"] == 3 and lm.first_ids[-3:].tolist() == [stand_in.rows.index(r) for r in last]
    finally:
        encoder.close()
    with pytest.raises(Exception, match="expected"):
        dic.open_dictionary(stand_in.package, "0" * 64, binary=encoder_program(tmp_path))


# ---------------------------------------------------------------------- the runners' options
def test_make_lm_without_dictionary_is_the_class_as_before(mods):
    import argparse
    base, dic, Llama = mods
    ap = argparse.ArgumentParser()
    dic.add_dictionary_args(ap)
    Llama.n_vocab_, Llama.pre = 131_072, LAB                   # a p1536 model: the text path, unchanged
    lm, identity = dic.make_lm(base.LlamaCppLM, "p1536.gguf", ap.parse_args([]), n_ctx=64)
    assert type(lm) is base.LlamaCppLM and identity is None
    with pytest.raises(SystemExit, match="--dictionary-sha256"):
        dic.make_lm(base.LlamaCppLM, "indic3.gguf", ap.parse_args(["--dictionary", "pkg"]), n_ctx=64)


def test_make_lm_refuses_logits_larger_than_the_ram_before_the_model_loads(mods, monkeypatch, capsys):
    import argparse
    base, dic, Llama = mods
    ap = argparse.ArgumentParser()
    dic.add_dictionary_args(ap)
    args = ap.parse_args(["--dictionary", "pkg", "--dictionary-sha256", "0" * 64])
    monkeypatch.setattr(dic, "open_dictionary", lambda *a, **k: (ToyEncoder(TOY_ROWS), {"vocab_size": ROWS, "eos_id": EOS}))
    monkeypatch.setattr(dic, "machine_ram", lambda: 12_000_000_000)
    with pytest.raises(SystemExit, match=r"21.1 GB .* 12.0 GB of RAM. Use --n-ctx 2329 or less"):
        dic.make_lm(base.LlamaCppLM, "indic3.gguf", args, n_ctx=4096)
    assert Llama.instances == []                               # refused before llama.cpp allocates anything
    lm, identity = dic.make_lm(base.LlamaCppLM, "indic3.gguf", args, n_ctx=2048)
    assert identity["logits_bytes"] == 2048 * ROWS * 4 and "10.6 GB of RAM" in capsys.readouterr().out
    monkeypatch.setattr(dic, "machine_ram", lambda: None)      # the size is unknown: printed, not refused
    dic.make_lm(base.LlamaCppLM, "indic3.gguf", args, n_ctx=4096)
    assert "21.1 GB of RAM" in capsys.readouterr().out


def test_machine_ram_is_the_physical_memory_or_none(mods, monkeypatch):
    _, dic, _ = mods
    monkeypatch.setattr(os, "sysconf", {"SC_PHYS_PAGES": 3_000_000, "SC_PAGE_SIZE": 4096}.__getitem__, raising=False)
    assert dic.machine_ram() == 3_000_000 * 4096
    monkeypatch.delattr(os, "sysconf")                         # as on Windows
    assert dic.machine_ram() is None


@pytest.mark.parametrize("folder, runners", [("eval_mini", ["run_mini_gguf.py"]),
                                             ("eval_wide", ["run_mini_gguf.py", "run_wide_gguf.py"]),
                                             ("eval_code_indic", ["run_mini_gguf.py"])])
def test_runners_start_from_the_files_each_notebook_embeds(tmp_path, folder, runners):
    """A notebook has only the files in its build_notebook.py's SOURCES: each runner must start with those alone."""
    import importlib.util, subprocess
    spec = importlib.util.spec_from_file_location(f"build_{folder}", HERE.parent / folder / "build_notebook.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    sources = builder.SOURCES if isinstance(builder.SOURCES, dict) else {n: builder.HERE / n for n in builder.SOURCES}
    for name, path in sources.items():
        (tmp_path / name).write_bytes(Path(path).read_bytes())
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    for runner in runners:
        run = subprocess.run([sys.executable, runner, "--help"], cwd=tmp_path, env=env, capture_output=True, text=True)
        assert run.returncode == 0, run.stderr


@pytest.mark.parametrize("script", ["eval_mini/run_mini_gguf.py", "eval_wide/run_wide_gguf.py"])
def test_runners_offer_the_dictionary_options(script):
    import subprocess
    out = subprocess.run([sys.executable, str(HERE.parent / script), "--help"], capture_output=True, text=True, check=True).stdout
    for option in ("--dictionary", "--dictionary-sha256", "--encoder", "--encoder-threads"):
        assert option in out


# ---------------------------------------------------------------------- repeated ids (#2055, #2285)
LOW_PARIS = 1_000   # a lower id with the same bytes as HIGH + 5 (" Paris"): HIGH + 5 is then a repeated id


def repeated_rows():
    rows = {LOW_PARIS: b" Paris", **TOY_ROWS}        # the encoder writes the later id for these bytes, as the real one does
    first = np.arange(ROWS, dtype=np.int64)
    first[HIGH + 5] = LOW_PARIS
    return rows, first


def test_first_ids_are_the_first_row_with_the_same_bytes(mods):
    _, dic, _ = mods
    assert dic.first_ids_of([b"a", b"b", b"a", b"c", b"b"]).tolist() == [0, 1, 0, 3, 1]
    assert dic.first_ids_of([b"a", b"b", b"c"]) is None        # nothing repeats: nothing to map


def test_a_repeated_id_from_the_encoder_is_scored_as_its_first_id(mods):
    rows, first = repeated_rows()
    encoder = ToyEncoder(rows)
    assert encoder.encode_batch([" Paris"])[0].ids.tolist() == [HIGH + 5]     # the encoder writes the repeated id
    lm = make(mods, encoder=encoder, first_ids=first)
    (lp, _), = lm.loglikelihood([Req(" w1 w2 w3", " Paris")])
    ctx = [HIGH + 0, HIGH + 1, HIGH + 2]
    assert math.isclose(lp, logp_by_hand(ctx, [LOW_PARIS], masked=[HIGH + 5]), rel_tol=0, abs_tol=1e-9)
    assert lm._ids[" Paris"] == [LOW_PARIS]


def test_repeated_ids_and_padding_get_no_probability(mods):
    rows, first = repeated_rows()
    lm = make(mods, encoder=ToyEncoder(rows), first_ids=first)
    lm.llm.eval([HIGH + 2])
    row = lm._logit_rows(0, 1)[0]
    assert row[HIGH + 5] == -np.inf and np.isneginf(row[ROWS:]).all() and np.isfinite(row[LOW_PARIS])


def test_generation_never_writes_a_repeated_id(mods):
    rows, first = repeated_rows()
    lm = make(mods, encoder=ToyEncoder(rows), first_ids=first)
    decoded = []
    decode = lm.encoder.decode
    lm.encoder.decode = lambda ids: decoded.extend(ids) or decode(ids)
    lm.generate_until([Req(" w1 w2 w3", {"until": [], "max_gen_toks": 4})])   # the toy model prefers HIGH + 5 here
    assert decoded and HIGH + 5 not in decoded


def test_first_ids_of_the_wrong_size_are_refused(mods):
    with pytest.raises(SystemExit, match="first_ids has 3 entries"):
        make(mods, first_ids=np.arange(3))
